#pragma once
#include "basalt/dense/prompt_matrix.hpp"
#include "basalt/kernels/gdn_window.hpp"
namespace basalt::dense {
struct PromptGdn {
    PromptMatrix qkv_weight, z_weight, out_weight;
    uint16_t *residual, *xn, *qkv, *z, *raw, *yn;
    const float *norm;
    const uint16_t *ab_weight;
    const float *dt, *ssm_a, *conv, *gamma;
    float *state, *history, *gate, *beta;
    void *act, *work;
    float *scales, *maxima;
    int value_heads;
    float eps;
    kernels::GdnGate activation;
};
void prompt_gdn_fp4(const PromptGdn &a, int64_t T, void *stream);
void prompt_gdn_fp8(const PromptGdn &a, int64_t T, void *stream);
} // namespace basalt::dense
