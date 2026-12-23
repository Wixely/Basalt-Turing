#include "basalt/kernels/nvfp4_blocks.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#include "basalt/ggml/ggml_common.h"

namespace basalt::kernels::nvfp4b {
namespace {
__device__ __forceinline__ float widen(float x) { return x; }
__device__ __forceinline__ float widen(uint16_t x) { return __bfloat162float(__ushort_as_bfloat16(x)); }

template <bool Split, class X>
__device__ void norm_stage(const X* x, const float* w, float eps, int64_t K, block_q8_1* q, float* xn, int row,
                           int tid, float* red) {
    const X* xr = x + (int64_t)row * K;
    float ss = 0;
    for (int64_t c = tid; c < K; c += 512) {
        const float v = widen(xr[c]);
        ss = fmaf(v, v, ss);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, off);
    __syncthreads();
    if ((tid & 31) == 0) red[tid / 32] = ss;
    __syncthreads();
    float total = 0;
    for (int warp = 0; warp < 16; ++warp) total += red[warp];
    const float inv = rsqrtf(total / (float)K + eps);
    const int lane = tid & 7;
    const unsigned mask = 0xffu << ((tid & 31) & ~7);
    for (int64_t block = tid / 8; block < K / 32; block += 64) {
        float value[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t c = block * 32 + lane + 8 * j;
            value[j] = widen(xr[c]) * inv * w[c];
            if (xn) xn[(int64_t)row * K + c] = value[j];
        }
        float amax = fmaxf(fmaxf(fabsf(value[0]), fabsf(value[2])), fmaxf(fabsf(value[1]), fabsf(value[3])));
        // Four values fold the first two levels of the 32-value sum.
        float sum = (value[0] + value[2]) + (value[1] + value[3]);
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(mask, amax, off));
            sum += __shfl_xor_sync(mask, sum, off);
        }
        const float d = q8_1_finite(amax / 127.0f);
        const int64_t index = (int64_t)row * (K / 32) + block;
        auto* codes = Split ? reinterpret_cast<int8_t*>(q) + index * 32 : q[index].qs;
        auto* ds = Split ? reinterpret_cast<half2*>(reinterpret_cast<int8_t*>(q) + gridDim.x * K) + index
                         : &q[index].ds;
#pragma unroll
        for (int j = 0; j < 4; ++j) codes[lane + 8 * j] = q8_1_quant(value[j], d, amax);
        if (lane == 0) *ds = q8_1_ds(d, sum);
    }
}

template <bool Split, class X>
__global__ void norm_kernel(const X* x, const float* w, float eps, int64_t K, block_q8_1* q, float* xn) {
    __shared__ float red[32];
    norm_stage<Split>(x, w, eps, K, q, xn, blockIdx.x, threadIdx.x, red);
}
} // namespace

void norm_pack(const float* x, const float* w, float eps, int64_t K, int T, void* q, float* xn, void* stream, bool split) {
    if (T <= 0) return;
    if (split) norm_kernel<true><<<T, 512, 0, (cudaStream_t)stream>>>(x, w, eps, K, (block_q8_1*)q, xn);
    else norm_kernel<false><<<T, 512, 0, (cudaStream_t)stream>>>(x, w, eps, K, (block_q8_1*)q, xn);
}

void norm_pack(const uint16_t* x, const float* w, float eps, int64_t K, int T, void* q, float* xn, void* stream, bool split) {
    if (T <= 0) return;
    if (split) norm_kernel<true><<<T, 512, 0, (cudaStream_t)stream>>>(x, w, eps, K, (block_q8_1*)q, xn);
    else norm_kernel<false><<<T, 512, 0, (cudaStream_t)stream>>>(x, w, eps, K, (block_q8_1*)q, xn);
}
} // namespace basalt::kernels::nvfp4b
