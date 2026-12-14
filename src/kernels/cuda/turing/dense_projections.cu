#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/log.hpp"
#include <cstdlib>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {
__device__ __forceinline__ float widen(float value) {
    return value;
}
__device__ __forceinline__ float widen(uint16_t value) {
    return f32_from_bf16(value);
}
template <typename X, bool Paired>
__device__ void projection_stage(const X *x, const uint16_t *weights, float *y, const float *dt, const float *ssm_a,
                                 float *beta, int64_t T, int64_t N, int64_t K, int block, int thread) {
    constexpr int warps = Paired ? 8 : 4;
    const int64_t index = (int64_t)block * warps + thread / 32;
    if (index >= T * N)
        return;
    const int64_t t = index / N, n = index % N;
    const int lane = thread % 32;
    float a = 0, b = 0;
    for (int64_t k = lane; k < K; k += 32) {
        const float value = widen(x[t * K + k]);
        a = fmaf(value, f32_from_bf16(weights[n * K + k]), a);
        if constexpr (Paired)
            b = fmaf(value, f32_from_bf16(weights[(n + N) * K + k]), b);
    }
    for (int d = 16; d; d >>= 1) {
        a += __shfl_xor_sync(0xffffffffu, a, d);
        if constexpr (Paired)
            b += __shfl_xor_sync(0xffffffffu, b, d);
    }
    if (lane != 0)
        return;
    if constexpr (Paired) {
        const float value = a + dt[n];
        y[index] = (value > 20 ? value : log1pf(__expf(value))) * ssm_a[n];
        beta[index] = 1 / (1 + __expf(-b));
    } else
        y[index] = a;
}
template <typename X, bool Paired>
__global__ void projection_kernel(const X *x, const uint16_t *weights, float *y, const float *dt, const float *ssm_a,
                                  float *beta, int64_t T, int64_t N, int64_t K) {
    projection_stage<X, Paired>(x, weights, y, dt, ssm_a, beta, T, N, K, blockIdx.x, threadIdx.x);
}
template <typename X, bool Paired>
void launch(const X *x, const uint16_t *weights, float *y, const float *dt, const float *ssm_a, float *beta, int64_t T,
            int64_t N, int64_t K, void *stream) {
    if (T <= 0)
        return;
    if (!x || !weights || !y || N <= 0 || K <= 0 || K % 8 ||
        (Paired && (!dt || !ssm_a || !beta || (N != 48 && N != 32) || K % 256))) {
        log::error("basalt", "dense projection: invalid arguments");
        std::exit(1);
    }
    constexpr int warps = Paired ? 8 : 4;
    projection_kernel<X, Paired>
        <<<(unsigned)((T * N + warps - 1) / warps), warps * 32, 0, (cudaStream_t)stream>>>(x, weights, y, dt, ssm_a,
                                                                                          beta, T, N, K);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        log::error("basalt", "dense projection: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}
} // namespace
void bf16_rows_dot(const float *x, const uint16_t *weights, float *y, int64_t T, int64_t N, int64_t K, void *stream,
                   bool tiles) {
    (void)tiles;
    launch<float, false>(x, weights, y, nullptr, nullptr, nullptr, T, N, K, stream);
}
void gdn_gating_proj(const float *x, const uint16_t *weights, const float *dt, const float *ssm_a, float *gate,
                     float *beta, int64_t T, int64_t HV, int64_t K, void *stream) {
    launch<float, true>(x, weights, gate, dt, ssm_a, beta, T, HV, K, stream);
}
void gdn_gating_proj(const uint16_t *x, const uint16_t *weights, const float *dt, const float *ssm_a, float *gate,
                     float *beta, int64_t T, int64_t HV, int64_t K, void *stream) {
    launch<uint16_t, true>(x, weights, gate, dt, ssm_a, beta, T, HV, K, stream);
}
} // namespace basalt::kernels
