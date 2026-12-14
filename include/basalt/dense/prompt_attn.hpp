#pragma once
#include "basalt/dense/prompt_matrix.hpp"
#include "basalt/kernels/dense_ops.hpp"
namespace basalt::dense {
struct PromptAttn {
    PromptMatrix q_weight, k_weight, v_weight, out_weight;
    uint16_t *residual, *qfull, *k, *v, *qout, *gated;
    const float *norm, *q_norm, *k_norm;
    const int32_t *positions;
    kernels::RopeSpec rope;
    int query_heads, kv_heads;
    float eps;
    void *act;
    float *scales, *maxima;
};
void prompt_attn_prepare_fp4(const PromptAttn &a, int64_t T, int64_t position, uint16_t *kc, uint16_t *vc, void *stream,
                             kernels::KvInt8 q8 = {}, kernels::KvFar far = {}, bool cells_only = false);
void prompt_attn_prepare_fp8(const PromptAttn &a, int64_t T, int64_t position, uint16_t *kc, uint16_t *vc, void *stream,
                             kernels::KvInt8 q8 = {}, kernels::KvFar far = {}, bool cells_only = false);
void prompt_attn_finish_fp4(const PromptAttn &a, int64_t T, const float *attention, const uint16_t *attention16,
                            void *stream);
void prompt_attn_finish_fp8(const PromptAttn &a, int64_t T, const float *attention, const uint16_t *attention16,
                            void *stream);
} // namespace basalt::dense
