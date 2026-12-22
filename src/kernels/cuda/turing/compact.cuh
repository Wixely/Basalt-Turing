#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace basalt::kernels::nvfp4b {
// As in get_int_from_table_16, each sign bit chooses between positive and
// negative table entries. Keep the eight codes in input order.
__device__ __forceinline__ int2 decode_eight(unsigned q) {
    const unsigned sel = 0x32103210u | ((q & 0x88888888u) >> 1);
    const unsigned a = __byte_perm(0x03020100u, 0x0c080604u, q);
    const unsigned b = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, q);
    const unsigned c = __byte_perm(0x03020100u, 0x0c080604u, q >> 16);
    const unsigned d = __byte_perm(0xfdfeff00u, 0xf4f8fafcu, q >> 16);
    return make_int2(__byte_perm(a, b, sel), __byte_perm(c, d, sel >> 16));
}

__device__ inline unsigned compact_scale(const uint8_t* scales, size_t i, int base) {
    const unsigned bits = base == 128 ? 7 : 6;
    const size_t bit = i * bits;
    const unsigned shift = bit & 7;
    unsigned word = scales[bit / 8];
    if (shift + bits > 8) word |= unsigned(scales[bit / 8 + 1]) << 8;
    return (base & 127) + ((word >> shift) & ((1u << bits) - 1));
}
} // namespace basalt::kernels::nvfp4b
