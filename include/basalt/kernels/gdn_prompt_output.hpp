#pragma once
#include "basalt/kernels/gdn_prompt.hpp"
#include <cuda_bf16.h>

namespace basalt::kernels {
// Shared closing norm and output packing for prompt recurrence implementations.
void gdn_prompt_output(const float *z, const float *gamma, float eps, const void *raw, uint16_t *y16, int64_t T,
                       void *stream, GdnGate act, float *yn, uint8_t *y8, float *y8_scale, uint16_t *yn16,
                       float *rowmax, int v_heads, int8_t *yq, float *yq_scale);
void gdn_prompt_output(const uint16_t *z, const float *gamma, float eps, const void *raw, uint16_t *y16, int64_t T,
                       void *stream, GdnGate act, float *yn, uint8_t *y8, float *y8_scale, uint16_t *yn16,
                       float *rowmax, int v_heads, int8_t *yq, float *yq_scale);
void gdn_prompt_output(const __nv_bfloat16 *z, const float *gamma, float eps, const void *raw, uint16_t *y16, int64_t T,
                       void *stream, GdnGate act, float *yn, uint8_t *y8, float *y8_scale, uint16_t *yn16,
                       float *rowmax, int v_heads, int8_t *yq, float *yq_scale);
} // namespace basalt::kernels
