// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/gdn_prompt_output.hpp"
#include "basalt/log.hpp"
#include <cstdlib>
#include <limits>

namespace basalt::kernels {
namespace {
constexpr int S = 128, HK = 16;
__device__ float load(const float *p) {
    return *p;
}
__device__ float load(const uint16_t *p) {
    return f32_from_bf16(*p);
}
__device__ float round_input(float v, const float *) {
    return v;
}
__device__ float round_input(float v, const uint16_t *) {
    return f32_from_bf16(bf16_from_f32(v));
}
__device__ float warp_sum(float v) {
    for (int d = 16; d; d >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, d);
    return v;
}
template <typename In>
__device__ void prepare_stage(const float *hist, const In *qkv, const float *weights, float *h, int HV, float eps,
                              int block, int thread, float *partial) {
    const int C = (2 * HK + HV) * S, head = block % (2 * HK + HV);
    const int64_t t = block / (2 * HK + HV);
    const int ch = head * S + thread;
    float v[4];
    for (int i = 0; i < 4; ++i) {
        const int64_t row = t - 3 + i;
        v[i] = row < 0 ? hist[ch * 3 + row + 3] : load(qkv + row * C + ch);
    }
    const float a = __fmaf_rn(
        v[3], weights[ch * 4 + 3],
        __fmaf_rn(v[2], weights[ch * 4 + 2], __fmaf_rn(v[1], weights[ch * 4 + 1], __fmul_rn(v[0], weights[ch * 4]))));
    float value = round_input(a / (1 + __expf(-a)), qkv);
    if (head < 2 * HK) {
        const float sq = warp_sum(value * value);
        if (thread % 32 == 0)
            partial[thread / 32] = sq;
        __syncthreads();
        const float inv = rsqrtf(partial[0] + partial[1] + partial[2] + partial[3] + eps);
        value = f32_from_bf16(bf16_from_f32(value * inv));
    }
    h[t * C + ch] = value;
}
template <typename In>
__global__ void prepare_kernel(const float *hist, const In *qkv, const float *weights, float *h, int HV, float eps) {
    __shared__ float partial[4];
    prepare_stage(hist, qkv, weights, h, HV, eps, blockIdx.x, threadIdx.x, partial);
}
struct RecShared {
    float q[S], k[S], kv[4][32], out[4][32];
};
__device__ void recurrence_stage(float *state, const float *h, const float *gate, const float *beta, uint16_t *raw,
                                 int64_t T, int HV, int block, int thread, RecShared &sm) {
    const int head = block / 4, stripe = block % 4, rg = thread / 32, lane = thread % 32;
    const int col = stripe * 32 + lane, C = (2 * HK + HV) * S;
    const size_t stride = HV * S, off = (size_t)head * S + col;
    float st[32];
#pragma unroll
    for (int k = 0; k < 32; ++k)
        st[k] = state[(rg * 32 + k) * stride + off];
    for (int64_t t = 0; t < T; ++t) {
        sm.q[thread] = h[t * C + (head % HK) * S + thread];
        sm.k[thread] = h[t * C + (HK + head % HK) * S + thread];
        __syncthreads();
        float kv = 0;
#pragma unroll
        for (int k = 0; k < 32; ++k)
            kv = fmaf(st[k], sm.k[rg * 32 + k], kv);
        sm.kv[rg][lane] = kv;
        __syncthreads();
        const float decay = __expf(gate[t * HV + head]);
        const float sum = sm.kv[0][lane] + sm.kv[1][lane] + sm.kv[2][lane] + sm.kv[3][lane];
        const float delta = (h[t * C + 2 * HK * S + head * S + col] - decay * sum) * beta[t * HV + head];
        float out = 0;
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            st[k] = fmaf(decay, st[k], sm.k[rg * 32 + k] * delta);
            out = fmaf(st[k], sm.q[rg * 32 + k], out);
        }
        sm.out[rg][lane] = out;
        __syncthreads();
        if (rg == 0)
            raw[t * stride + off] = bf16_from_f32(
                (sm.out[0][lane] + sm.out[1][lane] + sm.out[2][lane] + sm.out[3][lane]) * rsqrtf((float)S));
        __syncthreads();
    }
#pragma unroll
    for (int k = 0; k < 32; ++k)
        state[(rg * 32 + k) * stride + off] = st[k];
}
__global__ void recurrence_kernel(float *state, const float *h, const float *gate, const float *beta, uint16_t *raw,
                                  int64_t T, int HV) {
    __shared__ RecShared sm;
    recurrence_stage(state, h, gate, beta, raw, T, HV, blockIdx.x, threadIdx.x, sm);
}
template <typename In> __device__ void history_stage(float *hist, const In *qkv, int64_t T, int C, int thread) {
    if (thread >= C)
        return;
    float v[3];
    for (int i = 0; i < 3; ++i) {
        const int64_t t = T - 3 + i;
        v[i] = t < 0 ? hist[thread * 3 + t + 3] : load(qkv + t * C + thread);
    }
    for (int i = 0; i < 3; ++i)
        hist[thread * 3 + i] = v[i];
}
template <typename In> __global__ void history_kernel(float *hist, const In *qkv, int64_t T, int C) {
    history_stage(hist, qkv, T, C, blockIdx.x * blockDim.x + threadIdx.x);
}
template <typename In>
void run(float *state, float *history, const In *qkv, const float *weights, const float *gate, const float *beta,
         const In *z, const float *gamma, float eps, void *work, void *raw, uint16_t *y16, int64_t T, void *stream,
         GdnGate act, float *yn, uint8_t *y8, float *y8_scale, uint16_t *yn16, float *rowmax, int HV, int8_t *yq,
         float *yq_scale) {
    if (T <= 0)
        return;
    if (!gdn_work_bytes(T, HV) || !state || !history || !qkv || !weights || !gate || !beta || !work || !raw ||
        ((y16 || yn || y8 || yn16 || yq) && (!z || !gamma)) || (y8 && !y8_scale) || (yq && !yq_scale)) {
        log::error("basalt", "gdn_recurrence: invalid arguments");
        std::exit(1);
    }
    auto s = static_cast<cudaStream_t>(stream);
    auto *h = static_cast<float *>(work);
    const int C = (2 * HK + HV) * S;
    prepare_kernel<<<(unsigned)(T * (2 * HK + HV)), S, 0, s>>>(history, qkv, weights, h, HV, eps);
    recurrence_kernel<<<HV * 4, S, 0, s>>>(state, h, gate, beta, static_cast<uint16_t *>(raw), T, HV);
    history_kernel<<<(C + 127) / 128, 128, 0, s>>>(history, qkv, T, C);
    gdn_prompt_output(z, gamma, eps, raw, y16, T, stream, act, yn, y8, y8_scale, yn16, rowmax, HV, yq, yq_scale);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) {
        log::error("basalt", "gdn_recurrence: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}
} // namespace
bool gdn_prompt_supported(int state, int k_heads, int v_heads, int conv_taps) {
    return state == S && k_heads == HK && (v_heads == 32 || v_heads == 48) && conv_taps == 4;
}
uint64_t gdn_work_bytes(int64_t T, int v_heads) {
    if (v_heads != 32 && v_heads != 48)
        return 0;
    const uint64_t row = (uint64_t)(2 * HK + v_heads) * S * sizeof(float);
    if (T <= 0 || (v_heads != 32 && v_heads != 48) || T > std::numeric_limits<int>::max() / (2 * HK + v_heads) ||
        (uint64_t)T > std::numeric_limits<uint64_t>::max() / row)
        return 0;
    return (uint64_t)T * row;
}
void gdn_recurrence(float *state, float *history, const float *qkv, const float *weights, const float *gate,
                    const float *beta, const float *z, const float *gamma, float eps, void *work, void *raw,
                    uint16_t *y16, int64_t T, void *stream, GdnGate act, float *yn, uint8_t *y8, float *y8_scale,
                    int v_heads, int8_t *yq, float *yq_scale) {
    run(state, history, qkv, weights, gate, beta, z, gamma, eps, work, raw, y16, T, stream, act, yn, y8, y8_scale,
        nullptr, nullptr, v_heads, yq, yq_scale);
}
void gdn_recurrence_bf16(float *state, float *history, const uint16_t *qkv, const float *weights, const float *gate,
                         const float *beta, const uint16_t *z, const float *gamma, float eps, void *work, void *raw,
                         int64_t T, void *stream, GdnGate act, uint8_t *y8, float *y8_scale, uint16_t *yn16,
                         float *rowmax, int v_heads, int8_t *yq, float *yq_scale, uint16_t *yh) {
    run(state, history, qkv, weights, gate, beta, z, gamma, eps, work, raw, yh, T, stream, act, nullptr, y8,
        y8_scale, yn16, rowmax, v_heads, yq, yq_scale);
}
} // namespace basalt::kernels
