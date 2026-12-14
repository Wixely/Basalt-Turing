#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace basalt::kernels::quant_bits {
__device__ __forceinline__ float e4m3(uint8_t code) {
    const unsigned mag = code & 127, exp = mag >> 3, mant = mag & 7;
    const float value = mag == 127 ? __int_as_float(0x7fffffff)
                        : exp == 0 ? mant * 0.001953125f
                                   : __uint_as_float(((exp + 120) << 23) | (mant << 20));
    return (code & 128) ? -value : value;
}
__device__ __forceinline__ float e2m1(unsigned code) {
    const unsigned mag = code & 7;
    const float value = mag < 2 ? mag * 0.5f : __uint_as_float(((mag / 2 + 126) << 23) | ((mag & 1) << 22));
    return (code & 8) ? -value : value;
}
__device__ __forceinline__ unsigned e2m1_rne(float value) {
    const float a = fabsf(value);
    const unsigned mag = a <= 0.25f   ? 0
                         : a < 0.75f  ? 1
                         : a <= 1.25f ? 2
                         : a < 1.75f  ? 3
                         : a <= 2.5f  ? 4
                         : a < 3.5f   ? 5
                         : a <= 5.0f  ? 6
                                      : 7;
    return mag | ((__float_as_uint(value) >> 28) & 8);
}
} // namespace basalt::kernels::quant_bits
