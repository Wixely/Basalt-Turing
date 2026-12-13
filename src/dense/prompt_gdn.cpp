#include "basalt/dense/prompt_gdn.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
namespace basalt::dense {
void prompt_gdn_fp4(const PromptGdn &a, int64_t T, void *stream) {
    const int64_t H = a.qkv_weight.cols, V = a.z_weight.rows;
    prefill::fp4_dense::rms_norm_quantize(a.residual, a.norm, a.eps, T, H, a.act, a.scales, a.xn, stream);
    prefill::fp4_dense::product_bf16(a.qkv_weight.w, a.qkv_weight.scale, a.qkv_weight.rows, H, a.act, a.scales, T,
                                     a.qkv, a.qkv_weight.rows, stream);
    prefill::fp4_dense::product_bf16(a.z_weight.w, a.z_weight.scale, V, H, a.act, a.scales, T, a.z, V, stream);
    kernels::gdn_gating_proj(a.xn, a.ab_weight, a.dt, a.ssm_a, a.gate, a.beta, T, a.value_heads, H, stream);
    kernels::gdn_recurrence_bf16(a.state, a.history, a.qkv, a.conv, a.gate, a.beta, a.z, a.gamma, a.eps, a.work, a.raw,
                                 T, stream, a.activation, nullptr, nullptr, a.yn, a.maxima, a.value_heads);
    prefill::fp4_dense::quantize_amax(a.yn, a.maxima, T, V, V, a.act, a.scales, stream);
    prefill::fp4_dense::product_add_bf16(a.out_weight.w, a.out_weight.scale, a.out_weight.rows, V, a.act, a.scales, T,
                                         a.residual, a.out_weight.rows, stream);
}
void prompt_gdn_fp8(const PromptGdn &a, int64_t T, void *stream) {
    const int64_t H = a.qkv_weight.cols, V = a.z_weight.rows;
    prefill::fp8::rms_norm_quantize(a.residual, a.norm, a.eps, T, H, a.act, a.xn, stream);
    const prefill::fp8::Segment seg[2] = {
        {static_cast<const uint8_t *>(a.qkv_weight.w), a.qkv_weight.rows, a.qkv_weight.scale, a.qkv, a.qkv_weight.rows},
        {static_cast<const uint8_t *>(a.z_weight.w), V, a.z_weight.scale, a.z, V}};
    prefill::fp8::gemm_segmented(seg, 2, H, a.act, T, prefill::fp8::Epilogue::StoreBf16, stream);
    kernels::gdn_gating_proj(a.xn, a.ab_weight, a.dt, a.ssm_a, a.gate, a.beta, T, a.value_heads, H, stream);
    kernels::gdn_recurrence_bf16(a.state, a.history, a.qkv, a.conv, a.gate, a.beta, a.z, a.gamma, a.eps, a.work, a.raw,
                                 T, stream, a.activation, static_cast<uint8_t *>(a.act),
                                 prefill::fp8::act_scales(a.act, T, V), nullptr, nullptr, a.value_heads);
    prefill::fp8::gemm(static_cast<const uint8_t *>(a.out_weight.w), a.out_weight.rows, V, a.out_weight.scale, a.act, T,
                       a.residual, a.out_weight.rows, prefill::fp8::Epilogue::AddBf16, stream);
}
} // namespace basalt::dense
