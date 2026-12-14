#include "basalt/dense/prompt_ffn.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"

namespace basalt::dense {
void prompt_ffn_fp4(const PromptFfn &a, int64_t T, void *stream) {
    auto *h = reinterpret_cast<uint16_t *>(a.h);
    const int64_t H = a.gate.cols, F = a.gate.rows;
    prefill::fp4_dense::rms_norm_quantize(a.residual, a.norm, a.eps, T, H, a.act, a.scales, nullptr, stream);
    prefill::fp4_dense::swiglu(a.gate.w, a.up.w, a.gate.scale, a.up.scale, F, H, a.act, a.scales, T, h, F, stream,
                               a.maxima);
    prefill::fp4_dense::quantize_amax(h, a.maxima, T, F, F, a.act, a.scales, stream);
    prefill::fp4_dense::product_add_bf16(a.down.w, a.down.scale, a.down.rows, F, a.act, a.scales, T, a.residual, H,
                                         stream);
}
void prompt_ffn_fp8(const PromptFfn &a, int64_t T, void *stream) {
    const int64_t H = a.gate.cols, F = a.gate.rows;
    prefill::fp8::rms_norm_quantize(a.residual, a.norm, a.eps, T, H, a.act, nullptr, stream);
    const prefill::fp8::Segment seg[2] = {
        {static_cast<const uint8_t *>(a.gate.w), F, a.gate.scale, a.g, F},
        {static_cast<const uint8_t *>(a.up.w), a.up.rows, a.up.scale, a.u, a.up.rows}};
    prefill::fp8::gemm_segmented(seg, 2, H, a.act, T, prefill::fp8::Epilogue::Store, stream);
    kernels::swiglu_scaled(a.g, a.u, nullptr, nullptr, a.h, T, F, F, stream);
    prefill::fp8::quantize(a.h, T, F, F, a.act, stream);
    prefill::fp8::gemm(static_cast<const uint8_t *>(a.down.w), a.down.rows, F, a.down.scale, a.act, T, a.residual,
                       a.down.rows, prefill::fp8::Epilogue::AddBf16, stream);
}
} // namespace basalt::dense
