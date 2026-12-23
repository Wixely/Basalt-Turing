#pragma once

#include "basalt/core/cuda_cc.hpp"
#include <cstdint>

namespace basalt::kernels::nvfp4b {

inline constexpr bool available = core::kCudaCC == 75;

/// Row RMS normalization and Q8_1 packing. K is a multiple of 64; normalized output is optional.
void norm_pack(const float* x, const float* weights, float eps, int64_t K, int tokens, void* packed, float* normalized,
               void* stream, bool split = false);
void norm_pack(const uint16_t* x, const float* weights, float eps, int64_t K, int tokens, void* packed, float* normalized,
               void* stream, bool split = false);

/// Products take a separate 16-byte aligned scratch buffer of tokens * K / 32 * 36 bytes.
/// For three or four tokens, norm_pack with split=true can write directly to scratch.
/// Pass that buffer as both activations and scratch to reuse the separated codes and scales.
/// NVFP4 blocks times Q8_1 activation rows, with FP32 output. K is a multiple of 64.
void product(const void* weights, const void* activations, float* output, int K, int rows, int tokens, void* scratch, void* stream, int base = -1);

/// Applies the device tensor scale, or adds the scaled product into a BF16 residual.
/// A null scale means one. With a residual, output is unused.
void scaled(const void* weights, const void* activations, float* output, uint16_t* residual, const float* scale, int K,
            int rows, int tokens, void* scratch, void* stream, int base = -1);

/// Two matrices of the same shape, followed by their scaled SwiGLU product.
void swiglu(const void* gate, const void* up, const void* activations, float* output, const float* gate_scale,
            const float* up_scale, int K, int rows, int tokens, void* scratch, void* stream,
            int gate_base = -1, int up_base = -1);

} // namespace basalt::kernels::nvfp4b
