#pragma once
#include "basalt/kernels/nvfp4_planes.hpp"
#include <algorithm>
#include <vector>

namespace basalt::kernels::nvfp4p {
using Byte = std::uint8_t;
constexpr size_t group = 128;
constexpr Byte wide = 128;

template<int bits>
void pack_group(const Byte* src, Byte* dst, unsigned base) {
    for (size_t j = 0; j < group; j += 8) {
        uint64_t word = 0;
        for (int k = 0; k < 8; ++k)
            word |= uint64_t(src[j + k] - base) << (k * bits);
        for (int k = 0; k < bits; ++k) *dst++ = Byte(word >> (8 * k));
    }
}

template<int bits>
void unpack_group(const Byte* src, Byte* dst, unsigned base) {
    for (size_t j = 0; j < group; j += 8) {
        uint64_t word = 0;
        for (int k = 0; k < bits; ++k) word |= uint64_t(*src++) << (8 * k);
        for (int k = 0; k < 8; ++k)
            dst[j + k] = Byte(base + ((word >> (bits * k)) & ((1u << bits) - 1)));
    }
}

struct PackedScales {
    int base = -1;
    std::vector<Byte> bytes;
};

// One width per matrix lets a warp read any group without an offset table.
inline PackedScales compact(const Byte* tiled, int64_t rows, int64_t cols) {
    if (!fits(rows, cols)) return {};
    const size_t count = size_t(rows) * cols / 16;
    Byte lo = 255, hi = 0;
    for (size_t i = 0; i < count; ++i) {
        lo = std::min(lo, tiled[i]);
        hi = std::max(hi, tiled[i]);
    }
    if (hi >= wide) return {};
    const int bits = hi - lo < 64 ? 6 : 7;
    PackedScales result{bits == 6 ? int(lo) : int(wide), std::vector<Byte>(count / 8 * bits)};
    Byte row[group];
    size_t i = 0;
    for (int64_t r = 0; r < rows; ++r)
        for (int64_t g = 0; g < cols / 16; ++g) {
            row[i++ % group] = tiled[scale_index(r, g, cols)];
            if (i % group) continue;
            Byte* out = result.bytes.data() + (i - group) / 8 * bits;
            if (bits == 6) pack_group<6>(row, out, lo);
            else pack_group<7>(row, out, 0);
        }
    return result;
}

} // namespace basalt::kernels::nvfp4p
