#pragma once
#include "compact.cuh"

namespace basalt::kernels::nvfp4b {

// Keep the per-16 scale and int8 tile layout used by the NVFP4 MMQ dot product.
template<int J, bool fallback>
__device__ __forceinline__ void load_compact(const char* x, int* tile, int block, int last_row,
                                             int stride, int rows, int base) {
    constexpr int warp = ggml_cuda_get_physical_warp_size();
    constexpr int threads = ggml_cuda_mmq_get_nthreads(GGML_TYPE_NVFP4, J, fallback);
    constexpr int height = ggml_cuda_mmq_get_I(GGML_TYPE_NVFP4, J, fallback);
    constexpr int pitch = ggml_cuda_mmq_get_sram_stride(GGML_TYPE_NVFP4, J, fallback);
    constexpr int groups = MMQ_ITER_K / 16;
    const auto* scales = reinterpret_cast<const uint8_t*>(x) + size_t(rows) * stride * 32;
    auto* factors = reinterpret_cast<float*>(tile + MMQ_TILE_NE_K * 2);
    const int lane = threadIdx.x % groups;
    static_assert(groups == 16);
    // Each aligned set of 16 scales occupies 12 or 14 bytes. Move the last
    // lane's two-byte read back one byte to stay inside the plane.
    const int bits = base == 128 ? 7 : 6;
    const int byte = min((lane * bits) >> 3, 2 * bits - 2);
    const int shift = lane * bits - 8 * byte;
    const unsigned mask = (1u << bits) - 1;
#pragma unroll
    for (int r = 0; r < height; r += threads / groups) {
        int i = r + (threadIdx.y * warp + threadIdx.x) / groups;
        if constexpr (fallback) i = min(i, last_row);
        const size_t group = size_t(block + i * stride) * 4 + lane;
        const uint2 q = reinterpret_cast<const uint2*>(x)[group];
        int* out = tile + i * pitch + 4 * lane;
        const int2 lo = decode_eight(q.x), hi = decode_eight(q.y);
        out[0] = lo.x;
        out[1] = lo.y;
        out[2] = hi.x;
        out[3] = hi.y;
        const uint8_t* pair = scales + (group / groups) * (2 * bits) + byte;
        const unsigned word = pair[0] | (unsigned(pair[1]) << 8);
        // Shift E4M3 into the half exponent and mantissa. Scaling by 128
        // corrects the bias even for subnormals. Code 127 maps to zero.
        const unsigned sc = (base & 127) + ((word >> shift) & mask);
        factors[i * pitch + lane] = sc == 127 ? 0.0f : __half2float(__ushort_as_half(sc << 7)) * 128.0f;
    }
}
} // namespace basalt::kernels::nvfp4b
