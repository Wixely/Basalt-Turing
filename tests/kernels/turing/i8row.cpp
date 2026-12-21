#include "basalt/kernels/native_mmvq.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T> T* allocate(size_t n) {
    T* p = nullptr;
    check(cudaMallocManaged(&p, sizeof(T) * n));
    return p;
}

bool compare(int rows, int k, int count, cudaStream_t stream) {
    namespace bk = basalt::kernels;
    constexpr int width = 8;
    std::mt19937 rng(42);
    std::uniform_int_distribution<int> sample(-63, 63);
    // Each activation block has scale 1. The integer dots fit exactly in FP32.
    auto* x = allocate<float>(width * k);
    for (int i = 0; i < width * k; ++i) x[i] = i % 32 ? sample(rng) : 127;
    auto* q = allocate<unsigned char>(bk::native_q8_1_bytes(k, width));
    bk::native_quantize_q8_1(x, q, k, width, stream);
    check(cudaStreamSynchronize(stream));
    bk::I8RowMat mats[2]{};
    std::vector<double> ref(count * width * rows);
    for (int i = 0; i < count; ++i) {
        auto* w = allocate<int8_t>(rows * (k + sizeof(float)));
        mats[i] = {w, allocate<float>(width * rows), rows};
        for (int j = 0; j < rows * k; ++j) w[j] = static_cast<int8_t>(sample(rng));
        for (int r = 0; r < rows; ++r) {
            const float scale = (r % 2 ? 1.f : 2.f) / 128;
            std::memcpy(w + rows * k + r * sizeof(float), &scale, sizeof(float));
            for (int c = 0; c < width; ++c) {
                double sum = 0;
                for (int j = 0; j < k; ++j) sum += double(w[r * k + j]) * x[c * k + j];
                ref[(i * width + c) * rows + r] = sum * scale;
            }
        }
    }
    double absolute = 0, relative = 0;
    for (int n = 1; n <= width; ++n) {
        for (int i = 0; i < count; ++i) std::fill_n(mats[i].y, rows * width, NAN);
        bk::native_i8row_mmvq_tiles_multi(mats, count, q, k, n, stream);
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < count; ++i) {
            for (int j = 0; j < rows * width; ++j) {
                const double got = mats[i].y[j];
                if (j >= rows * n) {
                    if (!std::isnan(got)) return false;
                    continue;
                }
                if (!std::isfinite(got)) return false;
                const double want = ref[i * width * rows + j], delta = std::abs(got - want);
                absolute = std::max(absolute, delta);
                if (want != 0) relative = std::max(relative, delta / std::abs(want));
            }
        }
    }
    std::printf("%d x [%d,%d], windows 1..8, max absolute %.9g, relative %.9g\n", count, rows, k, absolute, relative);
    for (int i = 0; i < count; ++i) {
        check(cudaFree(const_cast<void*>(mats[i].w)));
        check(cudaFree(mats[i].y));
    }
    check(cudaFree(x));
    check(cudaFree(q));
    return absolute == 0;
}
}  // namespace

int main() {
    cudaStream_t stream{};
    check(cudaStreamCreate(&stream));
    const bool ok = compare(512, 2048, 2, stream) && compare(2048, 512, 1, stream) && compare(520, 768, 2, stream);
    check(cudaStreamDestroy(stream));
    return ok ? 0 : 1;
}
