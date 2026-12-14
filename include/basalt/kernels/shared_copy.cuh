#pragma once
#include <cstring>
#include <cuda_runtime.h>

namespace basalt::kernels::shared_copy {

template <int Bytes> __device__ __forceinline__ void load(void *dst, const void *src) {
    static_assert(Bytes == 4 || Bytes == 8 || Bytes == 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned address = (unsigned)__cvta_generic_to_shared(dst);
    if constexpr (Bytes == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(address), "l"(src) : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], %2;" ::"r"(address), "l"(src), "n"(Bytes) : "memory");
#else
    if constexpr (Bytes == 16)
        *static_cast<uint4 *>(dst) = *static_cast<const uint4 *>(src);
    else
        std::memcpy(dst, src, Bytes);
#endif
}
template <int Bytes> __device__ __forceinline__ void load_zero(void *dst, const void *src, bool valid) {
    static_assert(Bytes == 8 || Bytes == 16);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const unsigned address = (unsigned)__cvta_generic_to_shared(dst);
    if constexpr (Bytes == 16)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(address), "l"(src), "r"(valid ? Bytes : 0)
                     : "memory");
    else
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(address), "l"(src), "r"(valid ? Bytes : 0)
                     : "memory");
#else
    if (valid)
        load<Bytes>(dst, src);
    else
        std::memset(dst, 0, Bytes);
#endif
}
__device__ __forceinline__ void commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
template <int Pending> __device__ __forceinline__ void wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;" :: "n"(Pending) : "memory");
#endif
}
__device__ __forceinline__ void wait_all() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;" ::: "memory");
#endif
}
} // namespace basalt::kernels::shared_copy
