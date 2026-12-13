// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/fp_quant_bits.cuh"
#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>
namespace basalt::prefill::fp4_dense {
namespace {
constexpr int kBT = 256, kScaleTileBytes = 4096;
int64_t padded(int64_t rows) {
    return (rows + 255) / 256 * 256;
}
void ck(cudaError_t e, const char *what) {
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "fp4 dense: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
// One warp per token row (and per padding row of the last scale tile).  Token scale g = amax / (6 * 448); per 16 values
// a UE4M3 scale of block amax / (6 g); codes round to nearest even on x / (scale * g), value 2b in byte b's low nibble.
// NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the normed row optionally written to xn (Xn:
// FP32, or rounded to BF16). AMAX: each row's largest |value| is given (rowmax), so the row is read once.  In: float or
// __nv_bfloat16 rows.
template <bool NORM, bool AMAX = false, class In = float, class Xn = float>
__device__ void quantize_stage(const In *__restrict__ x, uint8_t *__restrict__ codes, uint8_t *__restrict__ scales,
                               float *__restrict__ gs, int cols, int64_t ld, int64_t rows, int block, int thread,
                               const float *__restrict__ nw = nullptr, float eps = 0.0f, Xn *__restrict__ xn = nullptr,
                               const float *__restrict__ rowmax = nullptr) {
    const int lane = thread & 31;
    const int64_t r = (int64_t)block * (256 >> 5) + (thread >> 5);
    const int nb = cols / 16, ktiles = cols / 256;
    const int64_t tile_base = (r / kBT) * ktiles;
    uint8_t *srow = scales + (r % kBT) * 16;
    if (r >= rows) { // padding of the last token tile: its scales are defined (zero), no codes are read
        for (int kt = lane; kt < ktiles; kt += 32)
            *reinterpret_cast<uint4 *>(srow + (tile_base + kt) * kScaleTileBytes) = make_uint4(0, 0, 0, 0);
        return;
    }
    const In *xr = x + r * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v;
                if constexpr (std::is_same_v<In, float>) {
                    v = *(const float4 *)(xr + 16 * b + 4 * i);
                } else {
                    const uint2 u = *(const uint2 *)(xr + 16 * b + 4 * i);
                    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
                    const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
                    v = make_float4(a.x, a.y, c.x, c.y);
                }
                ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            ss += __shfl_xor_sync(0xffffffffu, ss, o);
        inv_rms = rsqrtf(ss / (float)cols + eps);
    }
    // value c of the row as the quantizer sees it
    auto val4 = [&](int c) -> float4 {
        float4 v;
        if constexpr (std::is_same_v<In, float>) {
            v = *(const float4 *)(xr + c);
        } else {
            const uint2 u = *(const uint2 *)(xr + c);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
            v = make_float4(a.x, a.y, b.x, b.y);
        }
        if (NORM) {
            const float4 w = *(const float4 *)(nw + c);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float amax = 0.0f;
    if (AMAX) {
        amax = rowmax[r];
    } else {
        for (int b = lane; b < nb; b += 32) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 v = val4(16 * b + 4 * i);
                if (NORM && xn) {
                    if constexpr (std::is_same_v<Xn, float>) {
                        *(float4 *)(xn + r * cols + 16 * b + 4 * i) = v;
                    } else {
                        const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 c = __floats2bfloat162_rn(v.z, v.w);
                        *reinterpret_cast<uint2 *>(xn + r * cols + 16 * b + 4 * i) = make_uint2(
                            *reinterpret_cast<const unsigned *>(&a), *reinterpret_cast<const unsigned *>(&c));
                    }
                }
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    }
    const float g = amax * (1.0f / (6.0f * 448.0f));
    if (lane == 0)
        gs[r] = g;
    const float raw_inv_g = g > 0.0f ? 1.0f / g : 0.0f;
    const float inv_g = isfinite(raw_inv_g) ? raw_inv_g : 0.0f;
    for (int b = lane; b < nb; b += 32) {
        float v[16];
        float m = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 t = val4(16 * b + 4 * i);
            v[4 * i] = t.x;
            v[4 * i + 1] = t.y;
            v[4 * i + 2] = t.z;
            v[4 * i + 3] = t.w;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(t.x), fabsf(t.y)), fmaxf(fabsf(t.z), fabsf(t.w))));
        }
        const __nv_fp8_storage_t sb = __nv_cvt_float_to_fp8(m * inv_g * (1.0f / 6.0f), __NV_SATFINITE, __NV_E4M3);
        const float sd = __half2float(__half(__nv_cvt_fp8_to_halfraw(sb, __NV_E4M3)));
        const float sd_g = sd * g;
        const float raw_inv = sd_g > 0.0f ? 1.0f / sd_g : 0.0f;
        const float inv = isfinite(raw_inv) ? raw_inv : 0.0f;
        uint32_t w[2] = {0, 0};
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            unsigned short c;
#if BASALT_CUDA_CC == 75
            c = (unsigned short)(kernels::quant_bits::e2m1_rne(v[2 * j] * inv) |
                                 (kernels::quant_bits::e2m1_rne(v[2 * j + 1] * inv) << 4));
#else
            asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u16.u8 %0, t; }"
                : "=h"(c)
                : "f"(v[2 * j] * inv), "f"(v[2 * j + 1] * inv)); // the first source is the high nibble
#endif
            w[j >> 2] |= (uint32_t)(c & 0xff) << (8 * (j & 3));
        }
        *reinterpret_cast<uint2 *>(codes + r * (cols / 2) + 8 * b) = make_uint2(w[0], w[1]);
        srow[(tile_base + b / 16) * kScaleTileBytes + (b & 15)] = (uint8_t)sb;
    }
}

template <bool NORM, bool AMAX = false, class In = float, class Xn = float>
__global__ void quantize_kernel(const In *x, uint8_t *codes, uint8_t *scales, float *gs, int cols, int64_t ld,
                                int64_t rows, const float *nw = nullptr, float eps = 0.0f, Xn *xn = nullptr,
                                const float *rowmax = nullptr) {
    quantize_stage<NORM, AMAX, In, Xn>(x, codes, scales, gs, cols, ld, rows, blockIdx.x, threadIdx.x, nw, eps, xn,
                                       rowmax);
}
} // namespace
size_t act_bytes(int64_t rows, int64_t cols) {
    return (size_t)rows * (size_t)(cols / 2) + (size_t)padded(rows) * (size_t)(cols / 16);
}

void quantize(const float *x, int64_t rows, int64_t cols, int64_t ld, void *act, float *gs, void *stream) {
    if (rows <= 0)
        return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long)cols, (long long)ld);
        std::exit(1);
    }
    uint8_t *codes = (uint8_t *)act;
    uint8_t *scales = codes + (size_t)rows * (size_t)(cols / 2);
    const unsigned grid = (unsigned)((padded(rows) + 7) / 8);
    quantize_kernel<false><<<grid, 256, 0, (cudaStream_t)stream>>>(x, codes, scales, gs, (int)cols, ld, rows);
    ck(cudaGetLastError(), "quantize");
}

void quantize_amax(const uint16_t *x, const float *rowmax, int64_t rows, int64_t cols, int64_t ld, void *act, float *gs,
                   void *stream) {
    if (rows <= 0)
        return;
    if (cols % 256 || (ld & 3) || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: quantize %lld columns, ld %lld", (long long)cols, (long long)ld);
        std::exit(1);
    }
    uint8_t *codes = (uint8_t *)act;
    uint8_t *scales = codes + (size_t)rows * (size_t)(cols / 2);
    const unsigned grid = (unsigned)((padded(rows) + 7) / 8);
    quantize_kernel<false, true, __nv_bfloat16><<<grid, 256, 0, (cudaStream_t)stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x), codes, scales, gs, (int)cols, ld, rows, nullptr, 0.0f,
        static_cast<float *>(nullptr), rowmax);
    ck(cudaGetLastError(), "quantize_amax");
}

void rms_norm_quantize(const float *x, const float *w, float eps, int64_t rows, int64_t cols, void *act, float *gs,
                       float *xn, void *stream) {
    if (rows <= 0)
        return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15)) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long)cols);
        std::exit(1);
    }
    uint8_t *codes = (uint8_t *)act;
    uint8_t *scales = codes + (size_t)rows * (size_t)(cols / 2);
    const unsigned grid = (unsigned)((padded(rows) + 7) / 8);
    quantize_kernel<true>
        <<<grid, 256, 0, (cudaStream_t)stream>>>(x, codes, scales, gs, (int)cols, cols, rows, w, eps, xn);
    ck(cudaGetLastError(), "rms_norm_quantize");
}

void rms_norm_quantize(const uint16_t *x, const float *w, float eps, int64_t rows, int64_t cols, void *act, float *gs,
                       uint16_t *xn, void *stream) {
    if (rows <= 0)
        return;
    if (cols % 256 || (reinterpret_cast<uintptr_t>(x) & 15) || (reinterpret_cast<uintptr_t>(act) & 15) ||
        (xn && (reinterpret_cast<uintptr_t>(xn) & 15))) {
        basalt::log::error("basalt", "fp4 dense: rms_norm_quantize %lld columns", (long long)cols);
        std::exit(1);
    }
    uint8_t *codes = (uint8_t *)act;
    uint8_t *scales = codes + (size_t)rows * (size_t)(cols / 2);
    const unsigned grid = (unsigned)((padded(rows) + 7) / 8);
    quantize_kernel<true, false, __nv_bfloat16, __nv_bfloat16>
        <<<grid, 256, 0, (cudaStream_t)stream>>>(reinterpret_cast<const __nv_bfloat16 *>(x), codes, scales, gs,
                                                 (int)cols, cols, rows, w, eps, reinterpret_cast<__nv_bfloat16 *>(xn));
    ck(cudaGetLastError(), "rms_norm_quantize");
}

} // namespace basalt::prefill::fp4_dense
