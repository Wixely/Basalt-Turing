#include "compact.cuh"
#include "basalt/kernels/nvfp4_blocks.hpp"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"

// Block layouts and dot-product conventions follow the llama.cpp-derived
// kernels in iq_kernels.cu (MIT; see THIRD_PARTY_LICENSES).
namespace basalt::kernels::nvfp4b {
namespace {
using WBlock = block_nvfp4;
using XBlock = block_q8_1;

__device__ __forceinline__ float scale(uint32_t x) {
    const uint32_t v = x & 127u, e = v >> 3, m = v & 7;
    const float r = e == 0 ? float(m) * (1.0f / 1024.0f) : __uint_as_float(((e + 119) << 23) | (m << 20));
    return v == 127 ? 0.0f : r;
}

struct DecodedWeight {
    int q[4];
    float scale;
};
__device__ __forceinline__ DecodedWeight decode_weight(const WBlock& b, int sb) {
    DecodedWeight r;
    r.scale = scale(b.d[sb]);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t q = reinterpret_cast<const uint32_t*>(b.qs)[2 * sb + i];
        const int2 v = decode_eight(q);
        r.q[2 * i] = (int)__byte_perm(v.x, v.y, 0x6420);
        r.q[2 * i + 1] = (int)__byte_perm(v.x, v.y, 0x7531);
    }
    return r;
}
__device__ __forceinline__ float dot_decoded(const DecodedWeight& w, const XBlock& a, int sb) {
    const int* aq = (const int*)a.qs;
    const int off = 4 * (sb & 1);
    int dot = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        dot = __dp4a(w.q[2 * i], aq[off + i], dot);
        dot = __dp4a(w.q[2 * i + 1], aq[off + i + 2], dot);
    }
    return __low2float(a.ds) * w.scale * (float)dot;
}

// Separate the codes from the scales across the whole window. Even at K=64
// each row of codes starts on a 16-byte boundary.
__global__ void split_q8(const int* src, int* dst, int blocks) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < 8 * blocks) dst[i] = src[9 * (i / 8) + 1 + i % 8];
    if (i < blocks) dst[8 * blocks + i] = src[9 * i];
}

const void* split_rows(const void* x, void* scratch, int K, int T, void* stream) {
    if (x == scratch) return x;
    const int blocks = T * (K / 32);
    split_q8<<<(8 * blocks + 127) / 128, 128, 0, (cudaStream_t)stream>>>((const int*)x, (int*)scratch, blocks);
    return scratch;
}

template <int Rows>
__device__ __forceinline__ float split_dot(const DecodedWeight& w, const XBlock* x, int row, int K, int kb, int sb) {
    const int block = row * (K / 32) + 2 * kb + sb / 2;
    const int4 a = reinterpret_cast<const int4*>(x)[2 * block + (sb & 1)];
    const auto* scales = reinterpret_cast<const half2*>(reinterpret_cast<const uint8_t*>(x) + Rows * K);
    int dot = __dp4a(w.q[0], a.x, 0);
    dot = __dp4a(w.q[1], a.z, dot);
    dot = __dp4a(w.q[2], a.y, dot);
    dot = __dp4a(w.q[3], a.w, dot);
    return __low2float(scales[block]) * w.scale * (float)dot;
}

struct Blocks {
    const WBlock* data;
    __device__ DecodedWeight get(size_t block, int sb) const {
        return decode_weight(data[block], sb);
    }
};

struct Compact {
    const uint2* codes;
    const uint8_t* scales;
    int base;
    __device__ DecodedWeight get(size_t block, int sb) const {
        const size_t group = block * 4 + sb;
        const uint2 q = codes[group];
        const int2 lo = decode_eight(q.x), hi = decode_eight(q.y);
        return {{lo.x, hi.x, lo.y, hi.y}, scale(compact_scale(scales, group, base))};
    }
};

Compact compact(const void* w, int K, int O, int base) {
    return {static_cast<const uint2*>(w), static_cast<const uint8_t*>(w) + size_t(K) * O / 2, base};
}

template <int EPI, int Rows, int Outputs, class Matrix>
__device__ void product_stage(Matrix w, const XBlock* __restrict__ x, float* y,
                              uint16_t* residual, const float* tensor_scale, int K, int O,
                              int row, int lane, int token, float* parts, int warp) {
    const bool valid = row < O;
    float sum[Rows * Outputs] = {};
    const int sb = lane & 3;
    constexpr int unroll = Rows == 4 ? 4 : 1;
#pragma unroll unroll
    for (int kb = lane >> 2; valid && kb < K / 64; kb += 32) {
        // Adjacent outputs use the same Q8 rows. Keep their reduction chains independent.
#pragma unroll
        for (int j = 0; j < Outputs; ++j) {
            const auto weight = w.get(size_t(row + j) * (K / 64) + kb, sb);
#pragma unroll
            for (int t = 0; t < Rows; ++t) {
                if constexpr (Rows >= 2) {
                    const int i = j * Rows + t;
                    sum[i] = __fadd_rn(sum[i], split_dot<Rows>(weight, x, t, K, kb, sb));
                } else {
                    const XBlock& a = x[(size_t)token * (K / 32) + kb * 2 + sb / 2];
                    sum[j] = __fadd_rn(sum[j], dot_decoded(weight, a, sb));
                }
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
#pragma unroll
        for (int t = 0; t < Rows * Outputs; ++t) sum[t] += __shfl_xor_sync(0xffffffffu, sum[t], off);
#pragma unroll
    for (int t = 0; t < Rows * Outputs; ++t)
        if ((lane & 31) == 0) parts[t * 4 + warp] = sum[t];
    __syncthreads();
    if (lane < Rows * Outputs && valid) {
        const int t = lane;
        float v = parts[t * 4];
        for (int i = 1; i < 4; ++i) v += parts[t * 4 + i];
        const size_t at = (size_t)(token + t % Rows) * O + row + t / Rows;
        if constexpr (EPI == 2) {
            auto* r = (__nv_bfloat16*)residual;
            // Round the scaled product before adding the residual.
            const float base = __bfloat162float(r[at]);
            r[at] = __float2bfloat16_rn(tensor_scale ? __fadd_rn(base, __fmul_rn(v, *tensor_scale)) : __fadd_rn(base, v));
        } else if constexpr (EPI == 1) y[at] = tensor_scale ? v * *tensor_scale : v;
        else y[at] = v;
    }
}
template <int EPI, int Rows, int Outputs = 1, class Matrix>
__global__ void product_kernel(Matrix w, const XBlock* x, float* y, uint16_t* residual,
                               const float* tensor_scale, int K, int O) {
    __shared__ float parts[4 * Rows * Outputs];
    product_stage<EPI, Rows, Outputs>(w, x, y, residual, tensor_scale, K, O, blockIdx.x * Outputs,
                             threadIdx.x + threadIdx.y * 32, blockIdx.y * Rows, parts, threadIdx.y);
}
template <int Rows, class Matrix>
__device__ void swiglu_stage(Matrix gate, Matrix up,
                             const XBlock* __restrict__ x, float* y, const float* sg, const float* su,
                             int K, int O, int row, int lane, int token, float* parts, int warp) {
    const bool valid = row < O;
    float g[Rows] = {}, u[Rows] = {};
    const int sb = lane & 3;
    constexpr int unroll = Rows == 4 ? 3 : 1;
#pragma unroll unroll
    for (int kb = lane >> 2; valid && kb < K / 64; kb += 32) {
        const size_t block = size_t(row) * (K / 64) + kb;
        const auto gw = gate.get(block, sb), uw = up.get(block, sb);
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            if constexpr (Rows >= 3) {
                g[t] = __fadd_rn(g[t], split_dot<Rows>(gw, x, t, K, kb, sb));
                u[t] = __fadd_rn(u[t], split_dot<Rows>(uw, x, t, K, kb, sb));
            } else {
                const XBlock& a = x[(size_t)(token + t) * (K / 32) + kb * 2 + sb / 2];
                g[t] = __fadd_rn(g[t], dot_decoded(gw, a, sb));
                u[t] = __fadd_rn(u[t], dot_decoded(uw, a, sb));
            }
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            g[t] += __shfl_xor_sync(0xffffffffu, g[t], off);
            u[t] += __shfl_xor_sync(0xffffffffu, u[t], off);
        }
    }
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
        if ((lane & 31) == 0) {
            parts[t * 8 + 2 * warp] = g[t];
            parts[t * 8 + 2 * warp + 1] = u[t];
        }
    }
    __syncthreads();
    if (lane < Rows && valid) {
        const int t = lane;
        float gv = parts[t * 8], uv = parts[t * 8 + 1];
        for (int i = 1; i < 4; ++i) { gv += parts[t * 8 + 2 * i]; uv += parts[t * 8 + 2 * i + 1]; }
        gv *= sg ? *sg : 1.0f; uv *= su ? *su : 1.0f;
        y[(size_t)(token + t) * O + row] = gv / (1.0f + expf(-gv)) * uv;
    }
}
template <int Rows, class Matrix>
__global__ void swiglu_product_kernel(Matrix gate, Matrix up, const XBlock* x,
                                      float* y, const float* sg, const float* su, int K, int O) {
    __shared__ float parts[8 * Rows];
    swiglu_stage<Rows>(gate, up, x, y, sg, su, K, O, blockIdx.x,
                       threadIdx.x + threadIdx.y * 32, blockIdx.y * Rows, parts, threadIdx.y);
}
template <int EPI, class Matrix>
void launch(Matrix w, const void* x, float* y, uint16_t* residual, const float* scale,
                     int K, int O, int T, void* scratch, void* stream) {
    if (T >= 2 && T <= 4) x = split_rows(x, scratch, K, T, stream);
    if (T == 4 && O % 2 == 0) product_kernel<EPI, 4, 2><<<dim3(O / 2), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        w, (const XBlock*)x, y, residual, scale, K, O);
    else if (T == 3 && O % 2 == 0) product_kernel<EPI, 3, 2><<<dim3(O / 2), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        w, (const XBlock*)x, y, residual, scale, K, O);
    else if (T == 4) product_kernel<EPI, 4><<<dim3(O), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        w, (const XBlock*)x, y, residual, scale, K, O);
    else if (T == 3) product_kernel<EPI, 3><<<dim3(O), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        w, (const XBlock*)x, y, residual, scale, K, O);
    else if (T == 2) product_kernel<EPI, 2><<<dim3(O), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        w, (const XBlock*)x, y, residual, scale, K, O);
    else product_kernel<EPI, 1><<<dim3(O, T), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        w, (const XBlock*)x, y, residual, scale, K, O);
}

template <int EPI>
void launch_product(const void* w, const void* x, float* y, uint16_t* residual, const float* scale,
                    int K, int O, int T, void* scratch, void* stream, int base) {
    if (base < 0) launch<EPI>(Blocks{static_cast<const WBlock*>(w)}, x, y, residual, scale, K, O, T, scratch, stream);
    else launch<EPI>(compact(w, K, O, base), x, y, residual, scale, K, O, T, scratch, stream);
}

template <class Matrix>
void launch_swiglu(Matrix gate, Matrix up, const void* x, float* y, const float* sg, const float* su,
            int K, int O, int T, void* scratch, void* stream) {
    if (T == 3 || T == 4) x = split_rows(x, scratch, K, T, stream);
    if (T == 4) swiglu_product_kernel<4><<<dim3(O), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        gate, up, (const XBlock*)x, y, sg, su, K, O);
    else if (T == 3) swiglu_product_kernel<3><<<dim3(O), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        gate, up, (const XBlock*)x, y, sg, su, K, O);
    else if (T == 2) swiglu_product_kernel<2><<<dim3(O), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        gate, up, (const XBlock*)x, y, sg, su, K, O);
    else swiglu_product_kernel<1><<<dim3(O, T), dim3(32, 4), 0, (cudaStream_t)stream>>>(
        gate, up, (const XBlock*)x, y, sg, su, K, O);
}
} // namespace
void product(const void* w, const void* x, float* y, int K, int O, int T, void* scratch, void* stream, int base) {
    launch_product<0>(w, x, y, nullptr, nullptr, K, O, T, scratch, stream, base);
}
void scaled(const void* w, const void* x, float* y, uint16_t* residual, const float* scale, int K, int O, int T, void* scratch, void* stream, int base) {
    if (residual) launch_product<2>(w, x, y, residual, scale, K, O, T, scratch, stream, base);
    else launch_product<1>(w, x, y, nullptr, scale, K, O, T, scratch, stream, base);
}
void swiglu(const void* gate, const void* up, const void* x, float* y, const float* sg, const float* su,
            int K, int O, int T, void* scratch, void* stream, int gate_base, int up_base) {
    if (gate_base < 0)
        launch_swiglu(Blocks{static_cast<const WBlock*>(gate)}, Blocks{static_cast<const WBlock*>(up)},
                       x, y, sg, su, K, O, T, scratch, stream);
    else
        launch_swiglu(compact(gate, K, O, gate_base), compact(up, K, O, up_base),
                       x, y, sg, su, K, O, T, scratch, stream);
}
} // namespace basalt::kernels::nvfp4b
