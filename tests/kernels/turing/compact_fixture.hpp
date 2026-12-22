#pragma once
#include "basalt/kernels/nvfp4_repack.hpp"
#include <random>

struct CompactFixture {
    static constexpr int rows = 256, cols = 512;
    std::vector<uint8_t> blocks, packed;
    int base;

    explicit CompactFixture(bool wide) : blocks(rows * cols / 64 * 36), packed(rows * cols / 2) {
        namespace plane = basalt::kernels::nvfp4p;
        std::vector<uint8_t> tiled(rows * cols / 16);
        std::mt19937 rng(wide ? 173 : 421);
        for (size_t i = 0; i < tiled.size(); ++i) {
            auto* b = blocks.data() + i / 4 * 36;
            const uint8_t sc = wide ? i % 128 : 22 + i % 64;
            b[i % 4] = tiled[plane::scale_index(i / (cols / 16), i % (cols / 16), cols)] = sc;
            for (int j = 0; j < 16; ++j) {
                const uint8_t code = rng() % 16;
                packed[8 * i + j / 2] |= code << (4 * (j % 2));
                b[4 + (i % 4) * 8 + j % 8] |= code << (4 * (j / 8));
            }
        }
        auto scales = plane::compact(tiled.data(), rows, cols);
        base = scales.base;
        if (base != (wide ? 128 : 22)) std::abort();
        packed.insert(packed.end(), scales.bytes.begin(), scales.bytes.end());
        tiled.back() = 128;
        if (plane::compact(tiled.data(), rows, cols).base >= 0) std::abort();
    }
};
