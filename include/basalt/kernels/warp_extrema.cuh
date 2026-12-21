#pragma once
#include <cuda_runtime.h>

namespace basalt::kernels {
template<bool Max>
__device__ __forceinline__ int warp_extrema(int value) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (Max) return __reduce_max_sync(0xffffffffu, value);
    return __reduce_min_sync(0xffffffffu, value);
#else
#pragma unroll
    for (int step = 16; step; step >>= 1) {
        const int other = __shfl_xor_sync(0xffffffffu, value, step);
        value = Max ? max(value, other) : min(value, other);
    }
    return value;
#endif
}
} // namespace basalt::kernels
