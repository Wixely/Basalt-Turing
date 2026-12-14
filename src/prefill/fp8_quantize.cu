// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/log.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include <cstdlib>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
namespace basalt::prefill::fp8 {
namespace {
void ck(const char *what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill fp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}
size_t scale_off(int64_t rows, int64_t cols) {
    return ((size_t)rows * (size_t)cols + 15) & ~(size_t)15;
}

// One block per row: amax over the row, then E4M3 codes of x * 448 / amax (saturating, round to nearest even).
// NORM: the row is RMSNorm'd first (x * rsqrt(mean(x^2) + eps) * nw), the normed row optionally written to xn.
// In: float or __nv_bfloat16 rows (xn, when written, in the same type).
__device__ __forceinline__ float4 load4(const float *p) {
    return *reinterpret_cast<const float4 *>(p);
}
__device__ __forceinline__ float4 load4(const __nv_bfloat16 *p) {
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.x));
    const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&u.y));
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void store4(float *p, float4 v) {
    *reinterpret_cast<float4 *>(p) = v;
}
__device__ __forceinline__ void store4(__nv_bfloat16 *p, float4 v) {
    const __nv_bfloat162 a = __floats2bfloat162_rn(v.x, v.y), b = __floats2bfloat162_rn(v.z, v.w);
    *reinterpret_cast<uint2 *>(p) =
        make_uint2(*reinterpret_cast<const unsigned *>(&a), *reinterpret_cast<const unsigned *>(&b));
}
struct QuantShared {
    float red[8], inv_s, inv_rms_s;
};
template <bool NORM, class In = float>
__device__ void quantize_stage(const In *__restrict__ x, int64_t cols, int64_t ld, uint8_t *__restrict__ codes,
                               float *__restrict__ scale, int block, int thread, QuantShared &shared,
                               const float *__restrict__ nw = nullptr, float eps = 0.0f,
                               In *__restrict__ xn = nullptr) {
    float *red = shared.red;
    float &inv_s = shared.inv_s;
    float &inv_rms_s = shared.inv_rms_s;
    const In *xr = x + (int64_t)block * ld;
    float inv_rms = 1.0f;
    if (NORM) {
        float ss = 0.0f;
        for (int64_t i = thread * 4; i < cols; i += 1024) {
            const float4 v = load4(xr + i);
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if ((thread & 31) == 0)
            red[thread >> 5] = ss;
        __syncthreads();
        if (thread == 0) {
            float t = 0.0f;
            for (int i = 0; i < 8; ++i)
                t += red[i];
            inv_rms_s = rsqrtf(t / (float)cols + eps);
        }
        __syncthreads();
        inv_rms = inv_rms_s;
    }
    auto val4 = [&](int64_t i) -> float4 {
        float4 v = load4(xr + i);
        if (NORM) {
            const float4 w = *reinterpret_cast<const float4 *>(nw + i);
            v = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y, v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
        return v;
    };
    float m = 0.0f;
    for (int64_t i = thread * 4; i < cols; i += 1024) {
        const float4 v = val4(i);
        if (NORM && xn)
            store4(xn + (int64_t)block * cols + i, v);
        m = fmaxf(m, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if ((thread & 31) == 0)
        red[thread >> 5] = m;
    __syncthreads();
    if (thread == 0) {
        float t = 0.0f;
        for (int i = 0; i < 8; ++i)
            t = fmaxf(t, red[i]);
        scale[block] = t / 448.0f;
        const float raw_inv = t > 0.0f ? 448.0f / t : 0.0f;
        inv_s = isfinite(raw_inv) ? raw_inv : 0.0f;
    }
    __syncthreads();
    const float inv = inv_s;
    uint8_t *cr = codes + (int64_t)block * cols;
    for (int64_t i = thread * 4; i < cols; i += 1024) {
        const float4 v = val4(i);
        const __nv_fp8x2_storage_t lo =
            __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
        const __nv_fp8x2_storage_t hi =
            __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
        *reinterpret_cast<uint32_t *>(cr + i) = (uint32_t)lo | ((uint32_t)hi << 16);
    }
}

template <bool NORM, class In = float>
__global__ void __launch_bounds__(256)
    quantize_kernel(const In *x, int64_t cols, int64_t ld, uint8_t *codes, float *scale, const float *nw = nullptr,
                    float eps = 0, In *xn = nullptr) {
    __shared__ QuantShared shared;
    quantize_stage<NORM, In>(x, cols, ld, codes, scale, blockIdx.x, threadIdx.x, shared, nw, eps, xn);
}
} // namespace
size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t)rows * sizeof(float) + 16;
}
float *act_scales(void *act, int64_t rows, int64_t cols) {
    return (float *)((uint8_t *)act + scale_off(rows, cols));
}

void quantize(const float *x, int64_t rows, int64_t cols, int64_t ld, void *act, void *stream) {
    if (rows <= 0)
        return;
    if (cols % 64 != 0 || ld % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (ld %lld)", (long long)cols, (long long)ld);
        std::exit(1);
    }
    uint8_t *codes = (uint8_t *)act;
    float *scale = (float *)(codes + scale_off(rows, cols));
    quantize_kernel<false><<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(x, cols, ld, codes, scale);
    ck("quantize");
}

void rms_norm_quantize(const float *x, const float *w, float eps, int64_t rows, int64_t cols, void *act, float *xn,
                       void *stream) {
    if (rows <= 0)
        return;
    if (cols % 64 != 0 || cols % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (norm)", (long long)cols);
        std::exit(1);
    }
    uint8_t *codes = (uint8_t *)act;
    float *scale = (float *)(codes + scale_off(rows, cols));
    quantize_kernel<true><<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(x, cols, cols, codes, scale, w, eps, xn);
    ck("quantize");
}

void rms_norm_quantize(const uint16_t *x, const float *w, float eps, int64_t rows, int64_t cols, void *act,
                       uint16_t *xn, void *stream) {
    if (rows <= 0)
        return;
    if (cols % 64 != 0 || cols % 4 != 0) {
        basalt::log::error("basalt", "prefill fp8: rows of %lld values (norm)", (long long)cols);
        std::exit(1);
    }
    uint8_t *codes = (uint8_t *)act;
    float *scale = (float *)(codes + scale_off(rows, cols));
    quantize_kernel<true, __nv_bfloat16>
        <<<(unsigned)rows, 256, 0, (cudaStream_t)stream>>>(reinterpret_cast<const __nv_bfloat16 *>(x), cols, cols,
                                                           codes, scale, w, eps, reinterpret_cast<__nv_bfloat16 *>(xn));
    ck("quantize");
}

} // namespace basalt::prefill::fp8
