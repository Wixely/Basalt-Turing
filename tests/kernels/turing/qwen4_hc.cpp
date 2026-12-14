#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {
template<class T> T* allocate(size_t count) {
    T* p = nullptr;
    if (cudaMallocManaged(&p, count * sizeof(T)) != cudaSuccess) std::abort();
    std::fill_n(p, count, T{});
    return p;
}
}

int main() {
    using namespace basalt::kernels;
    constexpr int width = 2048, streams = 4, total = streams * width, rank = 256, tokens = 33;
    auto* down = allocate<uint8_t>(total * rank);
    auto* up = allocate<uint8_t>(total * rank);
    auto* scale = allocate<uint16_t>(total);
    auto* norm = allocate<float>(total);
    auto* x = allocate<float>(tokens * total);
    auto* y = allocate<float>(tokens * width);
    // Every down row picks one entry. All SiLU outputs then have the same magnitude,
    // so the quantizer maps each one exactly to its largest code.
    for (int j = 0; j < rank; ++j) down[j * total + (j * 179 % total)] = 0x38;
    for (int j = 0; j < total; ++j) {
        scale[j] = 0x3f80;
        norm[j] = 1.f;
        up[j * rank + (j % rank)] = (j % 7 < 3) ? 0x38 : 0xb8;
    }
    for (int t = 0; t < tokens; ++t)
        std::fill_n(x + t * total, total, (t % 2 == 0) ? 1.f : -1.f);
    HcFusedArgs a;
    a.n_embd = width;
    a.R = a.R_out = x;
    a.mixed = y;
    a.w_norm = norm;
    a.w_down = reinterpret_cast<const uint16_t*>(down);
    a.w_up = reinterpret_cast<const uint16_t*>(up);
    hc_fp8_mix_register(a.w_down, down, scale);
    hc_fp8_mix_register(a.w_up, up, scale);
    for (int n : {1, 4, 16, 17, tokens}) {
        a.T = n;
        std::fill_n(y, n * width, NAN);
        if (!hc_fp8_mix_read(a, nullptr) || cudaDeviceSynchronize() != cudaSuccess) return 1;
        double worst = 0;
        for (int t = 0; t < n; ++t) {
            const double v = x[t * total], h = (v / 4) / (1 + std::exp(-v / 4));
            for (int j = 0; j < width; ++j) {
                double want = 0;
                for (int s = 0; s < streams; ++s) {
                    const double z = (s * width + j) % 7 < 3 ? h : -h;
                    want += v / (1 + std::exp(-z)) / streams;
                }
                const float got = y[t * width + j];
                if (!std::isfinite(got)) return 1;
                worst = std::max(worst, std::abs(got - want));
            }
        }
        std::printf("FP8 mix %d tokens, max absolute error %.6g\n", n, worst);
        if (worst > 1e-5) return 1;
    }
    for (void* p : std::initializer_list<void*>{down, up, scale, norm, x, y}) cudaFree(p);
    return 0;
}
