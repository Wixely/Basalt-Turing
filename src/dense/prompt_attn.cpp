#include "basalt/dense/prompt_attn.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
namespace basalt::dense {
namespace {
void prepare(const PromptAttn &a, int64_t T, int64_t position, uint16_t *kc, uint16_t *vc, void *stream,
             kernels::KvInt8 q8, kernels::KvFar far, bool cells_only) {
    kernels::attn_qk_prepare_bf16(cells_only ? nullptr : a.qfull, a.k, a.v, cells_only ? nullptr : a.q_norm, a.k_norm,
                                  a.eps, a.rope, a.positions, T, cells_only ? 0 : a.query_heads, a.kv_heads,
                                  cells_only ? nullptr : a.qout, position, stream, q8, kc, vc, far);
}
} // namespace
void prompt_attn_prepare_fp4(const PromptAttn &a, int64_t T, int64_t position, uint16_t *kc, uint16_t *vc, void *stream,
                             kernels::KvInt8 q8, kernels::KvFar far, bool cells_only) {
    const int64_t H = a.q_weight.cols;
    prefill::fp4_dense::rms_norm_quantize(a.residual, a.norm, a.eps, T, H, a.act, a.scales, nullptr, stream);
    const auto product = [&](const PromptMatrix &w, uint16_t *dst) {
        prefill::fp4_dense::product_bf16(w.w, w.scale, w.rows, H, a.act, a.scales, T, dst, w.rows, stream);
    };
    if (!cells_only)
        product(a.q_weight, a.qfull);
    product(a.k_weight, a.k);
    product(a.v_weight, a.v);
    prepare(a, T, position, kc, vc, stream, q8, far, cells_only);
}
void prompt_attn_prepare_fp8(const PromptAttn &a, int64_t T, int64_t position, uint16_t *kc, uint16_t *vc, void *stream,
                             kernels::KvInt8 q8, kernels::KvFar far, bool cells_only) {
    const int64_t H = a.q_weight.cols;
    prefill::fp8::rms_norm_quantize(a.residual, a.norm, a.eps, T, H, a.act, nullptr, stream);
    const prefill::fp8::Segment seg[3] = {
        {static_cast<const uint8_t *>(a.q_weight.w), a.q_weight.rows, a.q_weight.scale, a.qfull, a.q_weight.rows},
        {static_cast<const uint8_t *>(a.k_weight.w), a.k_weight.rows, a.k_weight.scale, a.k, a.k_weight.rows},
        {static_cast<const uint8_t *>(a.v_weight.w), a.v_weight.rows, a.v_weight.scale, a.v, a.v_weight.rows}};
    prefill::fp8::gemm_segmented(seg + (cells_only ? 1 : 0), cells_only ? 2 : 3, H, a.act, T,
                                 prefill::fp8::Epilogue::StoreBf16, stream);
    prepare(a, T, position, kc, vc, stream, q8, far, cells_only);
}
void prompt_attn_finish_fp4(const PromptAttn &a, int64_t T, const float *attention, const uint16_t *attention16,
                            void *stream) {
    const int64_t V = a.out_weight.cols;
    if (attention16)
        kernels::attn_gate_bf16(attention16, a.qfull, T, a.query_heads, a.gated, a.maxima, stream);
    else
        kernels::attn_gate_bf16(attention, a.qfull, T, a.query_heads, a.gated, a.maxima, stream);
    prefill::fp4_dense::quantize_amax(a.gated, a.maxima, T, V, V, a.act, a.scales, stream);
    prefill::fp4_dense::product_add_bf16(a.out_weight.w, a.out_weight.scale, a.out_weight.rows, V, a.act, a.scales, T,
                                         a.residual, a.out_weight.rows, stream);
}
void prompt_attn_finish_fp8(const PromptAttn &a, int64_t T, const float *attention, const uint16_t *attention16,
                            void *stream) {
    auto *codes = static_cast<uint8_t *>(a.act);
    auto *scales = prefill::fp8::act_scales(a.act, T, a.out_weight.cols);
    if (attention16)
        kernels::attn_gate_e4m3(attention16, a.qfull, T, a.query_heads, codes, scales, stream);
    else
        kernels::attn_gate_e4m3(attention, a.qfull, T, a.query_heads, codes, scales, stream);
    prefill::fp8::gemm(static_cast<const uint8_t *>(a.out_weight.w), a.out_weight.rows, a.out_weight.cols,
                       a.out_weight.scale, a.act, T, a.residual, a.out_weight.rows, prefill::fp8::Epilogue::AddBf16,
                       stream);
}
} // namespace basalt::dense
