// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/gdn_prompt_output.hpp"
#include "basalt/prefill/i8_rows.cuh"
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <type_traits>
namespace basalt::kernels {
namespace {
constexpr int S = 128;
__device__ __forceinline__ float ld1(const float *p) {
    return *p;
}
__device__ __forceinline__ float ld1(const __nv_bfloat16 *p) {
    return __bfloat162float(*p);
}
__device__ __forceinline__ float sigm(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// The output norm rmsnorm(o) * gamma * act(z) over each head's 128 columns, a block per token over all its heads, for
// the out projection.  A warp takes a head at a time, lane l holding columns l, l + 32, l + 64 and l + 96; the sum of
// squares adds the four 32-column warp sums in order.  E4M3: rounded straight to E4M3, scale amax / 448 per token,
// codes v * (448 / amax) rounded to nearest even and saturated (prefill::fp8::quantize's rows, bitwise).  Bf16: rounded
// to BF16 (yn16) with the token's largest |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).  Half:
// into the FP16 copy (y16) and the FP32 rows (yn), either may be null.  I8: the token's row of an i8_gemm plane
// (prefill/i8_rows.cuh), the codes at codes + t * HV * S and the scale at scales[t].
enum class NormOut { E4M3, I8, Bf16, Half };
constexpr int kNormWarps = 16;
template <class In, NormOut Out, int HV>
__device__ void gdn_out_norm_token_stage(const In *__restrict__ z, const float *__restrict__ gamma, float eps,
                                         const __nv_bfloat16 *__restrict__ y, uint8_t *__restrict__ codes,
                                         float *__restrict__ scales, __nv_bfloat16 *__restrict__ yn16,
                                         float *__restrict__ rowmax, uint16_t *__restrict__ y16, float *__restrict__ yn,
                                         GdnGate act, int block, int thread, float *red) {
    constexpr bool Keep =
        Out == NormOut::E4M3 || Out == NormOut::I8; // the values kept for a rounding by the token amax
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t = block;
    const int warp = thread >> 5, lane = thread & 31;
    float v[kNormHeads][4];
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV)
            break;
        const size_t base = (size_t)t * HV * S + (size_t)head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float)S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = ld1(z + base + col);
            const float val = oc[k] * inv * gamma[col] * (act == GdnGate::Silu ? zv * sigm(zv) : sigm(zv));
            if constexpr (Out == NormOut::Half) {
                if (y16) {
                    float f = val;
                    if constexpr (std::is_same_v<In, __nv_bfloat16>) {
                        // The native projection consumes the BF16 norm row converted to finite FP16.
                        // Keep the intermediate rounding and the old conversion's NaN handling.
                        f = __bfloat162float(__float2bfloat16_rn(val));
                        if (!isnan(f)) f = fminf(fmaxf(f, -65504.0f), 65504.0f);
                    }
                    y16[base + col] = __half_as_ushort(__float2half_rn(f));
                }
                if (yn)
                    yn[base + col] = val;
            } else if constexpr (Keep) {
                v[i][k] = Out == NormOut::I8 ? prefill::i8::round_f16(val) : val; // I8: the FP16 rows' rounding
                m = fmaxf(m, fabsf(v[i][k]));
            } else {
                const __nv_bfloat16 bv = __float2bfloat16_rn(val);
                yn16[base + col] = bv;
                m = fmaxf(m, fabsf(__bfloat162float(bv)));
            }
        }
    }
    if constexpr (Out != NormOut::Half) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        if (lane == 0)
            red[warp] = m;
        __syncthreads();
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < kNormWarps; ++i)
            amax = fmaxf(amax, red[i]);
        if constexpr (Out == NormOut::I8) {
            if (thread == 0)
                scales[t] = prefill::i8::row_scale(amax);
            const float q = prefill::i8::row_inv(amax);
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV)
                    break;
                int8_t *row = reinterpret_cast<int8_t *>(codes) + (size_t)t * HV * S + (size_t)head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    row[lane + 32 * k] = prefill::i8::code(v[i][k], q);
            }
        } else if constexpr (Out == NormOut::E4M3) {
            if (thread == 0)
                scales[t] = amax / 448.0f;
            const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
            for (int i = 0; i < kNormHeads; ++i) {
                const int head = warp + i * kNormWarps;
                if (head >= HV)
                    break;
                uint8_t *row = codes + (size_t)t * HV * S + (size_t)head * S;
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    row[lane + 32 * k] = (uint8_t)__nv_cvt_float_to_fp8(v[i][k] * q, __NV_SATFINITE, __NV_E4M3);
            }
        } else {
            if (thread == 0 && rowmax)
                rowmax[t] = amax;
        }
    }
}

template <class In, NormOut Out, int HV>
__global__ void __launch_bounds__(kNormWarps * 32)
    gdn_out_norm_token_kernel(const In *z, const float *gamma, float eps, const __nv_bfloat16 *y, uint8_t *codes,
                              float *scales, __nv_bfloat16 *yn16, float *rowmax, uint16_t *y16, float *yn,
                              GdnGate act) {
    __shared__ float red[kNormWarps];
    gdn_out_norm_token_stage<In, Out, HV>(z, gamma, eps, y, codes, scales, yn16, rowmax, y16, yn, act, blockIdx.x,
                                          threadIdx.x, red);
}
template <class In, int HV>
void output_impl(const In *z, const float *gamma, float eps, const void *raw, uint16_t *y16, int64_t T, void *stream,
                 GdnGate act, float *yn, uint8_t *y8, float *y8_scale, uint16_t *yn16, float *rowmax, int8_t *yq,
                 float *yq_scale) {
    const auto *y = static_cast<const __nv_bfloat16 *>(raw);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr unsigned NT = kNormWarps * 32;
    if (yq)
        gdn_out_norm_token_kernel<In, NormOut::I8, HV><<<(unsigned)T, NT, 0, s>>>(
            z, gamma, eps, y, reinterpret_cast<uint8_t *>(yq), yq_scale, nullptr, nullptr, nullptr, nullptr, act);
    else if (y8)
        gdn_out_norm_token_kernel<In, NormOut::E4M3, HV>
            <<<(unsigned)T, NT, 0, s>>>(z, gamma, eps, y, y8, y8_scale, nullptr, nullptr, nullptr, nullptr, act);
    else if (yn16)
        gdn_out_norm_token_kernel<In, NormOut::Bf16, HV><<<(unsigned)T, NT, 0, s>>>(
            z, gamma, eps, y, nullptr, nullptr, reinterpret_cast<__nv_bfloat16 *>(yn16), rowmax, nullptr, nullptr, act);
    else if (y16 || yn)
        gdn_out_norm_token_kernel<In, NormOut::Half, HV>
            <<<(unsigned)T, NT, 0, s>>>(z, gamma, eps, y, nullptr, nullptr, nullptr, nullptr, y16, yn, act);
}
} // namespace
#define OUTPUT_ARGS                                                                                                    \
    const float *gamma, float eps, const void *raw, uint16_t *y16, int64_t T, void *stream, GdnGate act, float *yn,    \
        uint8_t *y8, float *y8_scale, uint16_t *yn16, float *rowmax, int v_heads, int8_t *yq, float *yq_scale
#define OUTPUT_CALL z, gamma, eps, raw, y16, T, stream, act, yn, y8, y8_scale, yn16, rowmax, yq, yq_scale
void gdn_prompt_output(const float *z, OUTPUT_ARGS) {
    if (v_heads == 32)
        output_impl<float, 32>(OUTPUT_CALL);
    else
        output_impl<float, 48>(OUTPUT_CALL);
}
void gdn_prompt_output(const uint16_t *zb, OUTPUT_ARGS) {
    const auto *z = reinterpret_cast<const __nv_bfloat16 *>(zb);
    if (v_heads == 32)
        output_impl<__nv_bfloat16, 32>(OUTPUT_CALL);
    else
        output_impl<__nv_bfloat16, 48>(OUTPUT_CALL);
}
void gdn_prompt_output(const __nv_bfloat16 *z, OUTPUT_ARGS) {
    gdn_prompt_output(reinterpret_cast<const uint16_t *>(z), gamma, eps, raw, y16, T, stream, act, yn, y8, y8_scale,
                      yn16, rowmax, v_heads, yq, yq_scale);
}
#undef OUTPUT_CALL
#undef OUTPUT_ARGS
} // namespace basalt::kernels