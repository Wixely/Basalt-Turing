#pragma once
#include "basalt/dense/prompt_matrix.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "device.hpp"
#include <algorithm>
#include <cmath>
namespace sparse_chain {
using namespace basalt;
void fill_sparse(uint8_t *w, int N, int K, int prime, bool fp4);
double e4(unsigned code) {
    const unsigned e = (code >> 3) & 15, m = code & 7;
    return e ? std::ldexp(1.0 + m / 8.0, (int)e - 7) : m / 512.0;
}
double e2(unsigned code) {
    constexpr double v[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return v[code];
}
unsigned nearest(float value, bool fp4) {
    unsigned best = 0;
    double err = 1e100;
    for (unsigned c = 0; c < (fp4 ? 8u : 127u); ++c) {
        const double e = std::abs(std::abs((double)value) - (fp4 ? e2(c) : e4(c)));
        if (e < err || (e == err && !(c & 1))) {
            err = e;
            best = c;
        }
    }
    return best;
}
struct Quant {
    std::vector<float> values, scales;
};
Quant quantize(const std::vector<float> &x, int rows, int K, bool fp4) {
    Quant q{std::vector<float>(x.size()), std::vector<float>(rows)};
    for (int t = 0; t < rows; ++t) {
        float m = 0;
        for (int k = 0; k < K; ++k)
            m = std::max(m, std::abs(x[(size_t)t * K + k]));
        const float g = fp4 ? m * (1.0f / 2688.0f) : m / 448.0f;
        q.scales[t] = g;
        for (int b = 0; b < K; b += 16) {
            float block_max = 0;
            for (int k = 0; k < 16; ++k)
                block_max = std::max(block_max, std::abs(x[(size_t)t * K + b + k]));
            const float s = fp4 ? (float)e4(nearest(block_max * (g ? 1 / g : 0) * (1.0f / 6), false)) : 1;
            const float inv = fp4 ? (s * g > 0 ? 1 / (s * g) : 0) : (m ? 448.0f / m : 0);
            for (int k = 0; k < 16; ++k) {
                const size_t i = (size_t)t * K + b + k;
                const unsigned c = nearest(x[i] * inv, fp4);
                q.values[i] = (float)((fp4 ? e2(c) : e4(c)) * s * (std::signbit(x[i]) ? -1 : 1));
            }
        }
    }
    return q;
}
std::vector<float> product(const Quant &q, int rows, int N, int K, int prime, float scale, bool fp4) {
    std::vector<float> y((size_t)rows * N);
    for (int t = 0; t < rows; ++t)
        for (int r = 0; r < N; ++r) {
            const float v = q.values[(size_t)t * K + ((int64_t)r * prime + 13) % K] * (r & 1 ? -1 : 1);
            y[(size_t)t * N + r] = fp4 ? v * (q.scales[t] * scale) : (v * q.scales[t]) * scale;
        }
    return y;
}
__device__ inline void sparse_weight_stage(uint8_t *w, int N, int K, int prime, bool fp4, int r) {
    if (r >= N)
        return;
    const int k = (int)(((int64_t)r * prime + 13) % K);
    if (fp4)
        w[(size_t)r * (K / 2) + k / 2] = (uint8_t)((r & 1 ? 10 : 2) << (4 * (k & 1)));
    else
        w[(size_t)r * K + k] = (uint8_t)(r & 1 ? 0xb8 : 0x38);
}
struct Matrix {
    DeviceBuffer<uint8_t> data;
    DeviceBuffer<float> scale{1};
    int rows, cols;
    Matrix(int N, int K, int prime, float s, bool fp4)
        : data(fp4 ? kernels::nvfp4p::bytes(N, K) : (size_t)N * K), rows(N), cols(K) {
        cuda_check(cudaMemset(data.p, 0, data.count));
        if (fp4)
            cuda_check(cudaMemset(data.p + (size_t)N * K / 2, 0x38, (size_t)N * K / 16));
        fill_sparse(data.p, N, K, prime, fp4);
        scale.put({s});
    }
    dense::PromptMatrix view() const { return {data.p, scale.p, rows, cols}; }
};
} // namespace sparse_chain
