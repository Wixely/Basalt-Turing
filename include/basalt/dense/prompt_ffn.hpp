#pragma once
#include "basalt/dense/prompt_matrix.hpp"

namespace basalt::dense {
struct PromptFfn {
    PromptMatrix gate, up, down;
    uint16_t *residual;
    const float *norm;
    float eps;
    void *act;
    float *scales, *maxima, *g, *u, *h;
};
void prompt_ffn_fp4(const PromptFfn &a, int64_t T, void *stream);
void prompt_ffn_fp8(const PromptFfn &a, int64_t T, void *stream);
} // namespace basalt::dense
