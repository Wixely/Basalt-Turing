#pragma once
#include "basalt/kernels/half_mma.cuh"
#include "basalt/kernels/fp_quant_bits.cuh"
#include <cuda_fp16.h>

namespace basalt::kernels::turing_warp {
__device__ __forceinline__ void s8(int* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 750
    const auto tile = [](int* d, unsigned a, unsigned b) {
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};"
                     : "+r"(d[0]), "+r"(d[1]) : "r"(a), "r"(b));
    };
    tile(c, a0, b0);
    tile(c + 2, a1, b0);
    tile(c, a2, b1);
    tile(c + 2, a3, b1);
#endif
}
__device__ __forceinline__ unsigned pair(float x, float y) {
    return __half_as_ushort(__float2half_rn(fminf(65504.f, fmaxf(-65504.f, x)))) |
           (unsigned(__half_as_ushort(__float2half_rn(fminf(65504.f, fmaxf(-65504.f, y))))) << 16);
}
__device__ __forceinline__ unsigned bf(unsigned v) {
    return pair(__uint_as_float(v << 16), __uint_as_float(v & 0xffff0000u));
}
__device__ __forceinline__ void bf16(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    half_mma::f32(c, bf(a[0]), bf(a[1]), bf(a[2]), bf(a[3]), bf(b0), bf(b1));
}
__device__ __forceinline__ unsigned e4(unsigned v) {
    // Shift finite E4M3 magnitudes into half mantissas and compensate for the difference in exponent bias.
    // The packed multiply also handles subnormals without an exponent branch.
    const unsigned lanes = __byte_perm(v, 0, 0x4140);
    const unsigned bits = ((lanes & 0x007f007f) << 7) | ((lanes & 0x00800080) << 8);
    unsigned result;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(result) : "r"(bits), "r"(0x5c005c00u));
    return result;
}
__device__ __forceinline__ void fp8(float* c, const unsigned* a, unsigned b0, unsigned b1) {
    // Both operands use the same lane permutation when four bytes become two half pairs.
#pragma unroll
    for (int j = 0; j < 4; j += 2) {
        const unsigned b = j ? b1 : b0;
        half_mma::f32(c, e4(a[j]), e4(a[j + 1]), e4(a[j] >> 16), e4(a[j + 1] >> 16), e4(b), e4(b >> 16));
    }
}
} // namespace basalt::kernels::turing_warp

namespace basalt::kernels {
template <class T>
__device__ __forceinline__ T warp_add(T v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_add_sync(~0u, v);
#else
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        T other = __shfl_xor_sync(~0u, v, d);
        v = v + other;
    }
    return v;
#endif
}
template <class T>
__device__ __forceinline__ T warp_max(T v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_max_sync(~0u, v);
#else
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        T other = __shfl_xor_sync(~0u, v, d);
        v = max(v, other);
    }
    return v;
#endif
}
template <class T>
__device__ __forceinline__ T warp_or(T v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __reduce_or_sync(~0u, v);
#else
#pragma unroll
    for (int d = 16; d; d >>= 1) {
        T other = __shfl_xor_sync(~0u, v, d);
        v = v | other;
    }
    return v;
#endif
}
}
