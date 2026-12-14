#include "basalt/kernels/turing_tile.cuh"
#include "basalt/log.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include <cstdlib>

namespace basalt::prefill::fp8 {
namespace {
using namespace basalt::kernels::turing_tile;
struct Batch {
    Params segments[3];
    int begin[4];
    int count;
};
template <Out O> __global__ void product_kernel(Batch batch) {
    __shared__ Shared<false> sm;
    int segment = 0;
    while (segment + 1 < batch.count && (int)blockIdx.x >= batch.begin[segment + 1])
        ++segment;
    product_stage<O, Encoding::F8>(batch.segments[segment], blockIdx.x - batch.begin[segment], blockIdx.y, threadIdx.x,
                                   sm);
}
void require(bool valid) {
    if (!valid) {
        log::error("basalt", "prefill fp8: invalid product arguments");
        std::exit(1);
    }
}
template <Out O> void launch(const Batch &batch, int64_t rows, void *stream) {
    product_kernel<O><<<dim3(batch.begin[batch.count], (unsigned)((rows + Tile - 1) / Tile)), 128, 0,
                        static_cast<cudaStream_t>(stream)>>>(batch);
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) {
        log::error("basalt", "prefill fp8: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}
} // namespace
void gemm_segmented(const Segment *seg, int nseg, int64_t K, const void *act, int64_t rows, Epilogue epi,
                    void *stream) {
    if (rows <= 0 || nseg < 1)
        return;
    require(seg && nseg <= 3 && K > 0 && K % 64 == 0 && act && (rows + 31) / 32 <= 65535);
    const bool bf16 = epi == Epilogue::StoreBf16 || epi == Epilogue::AddBf16;
    Batch batch{};
    batch.count = nseg;
    for (int i = 0; i < nseg; ++i) {
        const auto &s = seg[i];
        require(s.w && s.dst && s.rows > 0 && s.rows % 128 == 0 && s.ld_dst >= s.rows &&
                s.ld_dst % (bf16 ? 8 : 2) == 0 && (reinterpret_cast<uintptr_t>(s.dst) & (bf16 ? 15 : 7)) == 0 &&
                s.rows / Tile <= 0x7fffffff - batch.begin[i]);
        batch.begin[i + 1] = batch.begin[i] + (int)(s.rows / Tile);
        batch.segments[i] = {s.w,       nullptr, static_cast<const uint8_t *>(act),
                             s.w_scale, nullptr, act_scales(const_cast<void *>(act), rows, K),
                             s.dst,     nullptr, s.rows,
                             K,         rows,    s.ld_dst};
    }
    switch (epi) {
    case Epilogue::Store:
        launch<Out::Store>(batch, rows, stream);
        break;
    case Epilogue::Add:
        launch<Out::Add>(batch, rows, stream);
        break;
    case Epilogue::StoreBf16:
        launch<Out::Bf16>(batch, rows, stream);
        break;
    case Epilogue::AddBf16:
        launch<Out::AddBf16>(batch, rows, stream);
        break;
    default:
        require(false);
    }
}
void gemm(const uint8_t *w, int64_t N, int64_t K, const float *scale, const void *act, int64_t rows, void *dst,
          int64_t ld, Epilogue epi, void *stream) {
    const Segment segment{w, N, scale, dst, ld};
    gemm_segmented(&segment, 1, K, act, rows, epi, stream);
}
} // namespace basalt::prefill::fp8
