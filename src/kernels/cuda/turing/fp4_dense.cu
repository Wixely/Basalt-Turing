#include "basalt/kernels/turing_tile.cuh"
#include "basalt/log.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include <cstdlib>

namespace basalt::prefill::fp4_dense {
namespace {
using namespace basalt::kernels::turing_tile;
template <Out O> __global__ void product_kernel(Params p) {
    __shared__ Shared<O == Out::SwiGLU> sm;
    product_stage<O, Encoding::Nvfp4>(p, blockIdx.x, blockIdx.y, threadIdx.x, sm);
}
void checked(cudaError_t e) {
    if (e != cudaSuccess) {
        log::error("basalt", "fp4 dense: %s", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <Out O>
void launch(const void *w, const void *up, const float *scale, const float *up_scale, int64_t N, int64_t K,
            const void *act, const float *gs, int64_t T, void *dst, int64_t ld, void *stream, float *amax = nullptr) {
    if (T <= 0)
        return;
    constexpr bool BF = O == Out::Bf16 || O == Out::AddBf16 || O == Out::SwiGLU;
    if (!w || !scale || !act || !gs || !dst || N <= 0 || K <= 0 || N % 128 || K % 256 || ld < N || ld % (BF ? 8 : 2) ||
        (reinterpret_cast<uintptr_t>(dst) & (BF ? 15 : 7)) || (O == Out::SwiGLU && (!up || !up_scale)) ||
        (T + 31) / 32 > 65535) {
        log::error("basalt", "fp4 dense: invalid product arguments");
        std::exit(1);
    }
    auto s = static_cast<cudaStream_t>(stream);
    if (amax)
        checked(cudaMemsetAsync(amax, 0, (size_t)T * sizeof(float), s));
    Params p{static_cast<const uint8_t *>(w),
             static_cast<const uint8_t *>(up),
             static_cast<const uint8_t *>(act),
             scale,
             up_scale,
             gs,
             dst,
             amax,
             N,
             K,
             T,
             ld};
    product_kernel<O><<<dim3((unsigned)(N / Tile), (unsigned)((T + Tile - 1) / Tile)), 128, 0, s>>>(p);
    checked(cudaGetLastError());
}
} // namespace
void product(const void *w, const float *scale, int64_t N, int64_t K, const void *act, const float *gs, int64_t T,
             float *dst, int64_t ld, bool add, void *stream) {
    if (add)
        launch<Out::Add>(w, nullptr, scale, nullptr, N, K, act, gs, T, dst, ld, stream);
    else
        launch<Out::Store>(w, nullptr, scale, nullptr, N, K, act, gs, T, dst, ld, stream);
}
void product_bf16(const void *w, const float *scale, int64_t N, int64_t K, const void *act, const float *gs, int64_t T,
                  uint16_t *dst, int64_t ld, void *stream) {
    launch<Out::Bf16>(w, nullptr, scale, nullptr, N, K, act, gs, T, dst, ld, stream);
}
void product_add_bf16(const void *w, const float *scale, int64_t N, int64_t K, const void *act, const float *gs,
                      int64_t T, uint16_t *dst, int64_t ld, void *stream) {
    launch<Out::AddBf16>(w, nullptr, scale, nullptr, N, K, act, gs, T, dst, ld, stream);
}
void swiglu(const void *gate, const void *up, const float *gs_gate, const float *gs_up, int64_t N, int64_t K,
            const void *act, const float *gs, int64_t T, uint16_t *dst, int64_t ld, void *stream, float *amax) {
    launch<Out::SwiGLU>(gate, up, gs_gate, gs_up, N, K, act, gs, T, dst, ld, stream, amax);
}
} // namespace basalt::prefill::fp4_dense
