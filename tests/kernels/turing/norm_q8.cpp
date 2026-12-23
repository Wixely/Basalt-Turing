#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_blocks.hpp"
#include "device.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace {
namespace k = basalt::kernels;
uint64_t output_hash = 14695981039346656037ull;

template <class T> void hash(const std::vector<T>& values) {
    const auto* p = reinterpret_cast<const unsigned char*>(values.data());
    for (size_t i = 0; i < values.size() * sizeof(T); ++i) {
        output_hash ^= p[i];
        output_hash *= 1099511628211ull;
    }
}

float widen(float x) { return x; }
float widen(uint16_t x) { return k::f32_from_bf16(x); }

template <class X> bool check(int K, int mode) {
    constexpr int rows = 9;
    std::mt19937 rng(761);
    std::vector<X> x(K * rows);
    std::vector<float> w(K);
    for (auto& v : x) {
        const float f = (int(rng() % 2049) - 1024) * (1.0f / 128) *
                        (mode == 0 ? 0 : mode == 1 ? .001f : mode == 2 ? 1 : 16);
        if constexpr (sizeof(X) == 4) v = f;
        else v = k::bf16_from_f32(f);
    }
    for (auto& v : w) v = (int(rng() % 2049) - 1024) * (1.0f / 512) * (mode == 3 ? 10000 : 1);
    DeviceBuffer<X> dx(x.size());
    DeviceBuffer<float> dw(K), oldx(x.size()), newx(x.size());
    DeviceBuffer<unsigned char> oldq((size_t)rows * (K / 32) * 36), newq(oldq.count);
    dx.put(x);
    dw.put(w);
    k::rms_norm_rows(dx.p, dw.p, oldx.p, rows, K, 1e-6f, nullptr);
    k::quantize_q8_1_rows(oldx.p, rows, K, oldq.p, nullptr);
    const auto reference = oldx.get();
    const auto qref = oldq.get();
    hash(reference);
    hash(qref);
    k::nvfp4b::norm_pack(dx.p, dw.p, 1e-6f, K, rows, newq.p, newx.p, nullptr);
    auto actual = newx.get();
    auto q = newq.get();
    bool same = std::memcmp(reference.data(), actual.data(), reference.size() * 4) == 0 && qref == q;
    double maxabs = 0, maxrel = 0;
    for (int r = 0; r < rows; ++r) {
        double ss = 0;
        for (int c = 0; c < K; ++c) {
            const double value = widen(x[r * K + c]);
            ss += value * value;
        }
        const double inv = 1 / std::sqrt(ss / K + 1e-6f);
        for (int c = 0; c < K; ++c) {
            const double cpu = widen(x[r * K + c]) * inv * w[c];
            const double error = std::abs(actual[r * K + c] - cpu);
            maxabs = std::max(maxabs, error);
            maxrel = std::max(maxrel, error / std::max(.01, std::abs(cpu)));
        }
    }
    for (int n : {1, 2, 4, 8}) {
        k::nvfp4b::norm_pack(dx.p, dw.p, 1e-6f, K, n, newq.p, newx.p, nullptr);
        actual = newx.get();
        q = newq.get();
        same &= std::memcmp(reference.data(), actual.data(), (size_t)n * K * 4) == 0 &&
                std::memcmp(qref.data(), q.data(), (size_t)n * (K / 32) * 36) == 0;
    }
    for (int n : {3, 4}) {
        k::nvfp4b::norm_pack(dx.p, dw.p, 1e-6f, K, n, newq.p, newx.p, nullptr, true);
        actual = newx.get();
        q = newq.get();
        same &= std::memcmp(reference.data(), actual.data(), (size_t)n * K * 4) == 0;
        for (int b = 0; b < n * K / 32; ++b) {
            same &= std::memcmp(qref.data() + b * 36 + 4, q.data() + b * 32, 32) == 0;
            same &= std::memcmp(qref.data() + b * 36, q.data() + n * K + b * 4, 4) == 0;
        }
    }
    auto moved = x;
    std::copy(x.begin(), x.begin() + K, moved.begin() + 8 * K);
    dx.put(moved);
    k::nvfp4b::norm_pack(dx.p, dw.p, 1e-6f, K, rows, newq.p, newx.p, nullptr);
    actual = newx.get();
    q = newq.get();
    same &= std::memcmp(reference.data(), actual.data() + 8 * K, K * 4) == 0 &&
            std::memcmp(qref.data(), q.data() + 8 * (K / 32) * 36, (K / 32) * 36) == 0;
    dx.put(x);
    cuda_check(cudaDeviceSynchronize());
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    k::nvfp4b::norm_pack(dx.p, dw.p, 1e-6f, K, rows, newq.p, newx.p, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    cuda_check(cudaGraphLaunch(executable, stream));
    cuda_check(cudaStreamSynchronize(stream));
    actual = newx.get();
    q = newq.get();
    same &= std::memcmp(reference.data(), actual.data(), reference.size() * 4) == 0 && qref == q;
    k::nvfp4b::norm_pack(dx.p, dw.p, 1e-6f, K, rows, newq.p, nullptr, stream);
    cuda_check(cudaStreamSynchronize(stream));
    same &= newq.get() == qref;
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(stream));
    std::printf("norm_q8 K=%d mode=%d input=%s same=%d cpu_max_abs=%.9g cpu_max_rel_floor_0.01=%.9g\n",
                K, mode, sizeof(X) == 4 ? "f32" : "bf16", same, maxabs, maxrel);
    return same && maxrel < 2e-6;
}

void bench(int rows) {
    constexpr int K = 5120;
    DeviceBuffer<uint16_t> x(rows * K);
    DeviceBuffer<float> w(K), out(rows * K);
    DeviceBuffer<unsigned char> q(rows * K / 32 * 36);
    x.put(std::vector<uint16_t>(rows * K, 0x3f80));
    w.put(std::vector<float>(K, .7f));
    cuda_check(cudaDeviceSynchronize());
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graphs[2];
    cudaGraphExec_t executable[2];
    for (int fused = 0; fused < 2; ++fused) {
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        for (int i = 0; i < 32; ++i) {
            if (fused || rows > 1)
                k::nvfp4b::norm_pack(x.p, w.p, 1e-6f, K, rows, q.p, out.p, stream, rows > 1 && fused);
            else {
                k::rms_norm_rows(x.p, w.p, out.p, 1, K, 1e-6f, stream);
                k::quantize_q8_1_rows(out.p, 1, K, q.p, stream);
            }
        }
        cuda_check(cudaStreamEndCapture(stream, &graphs[fused]));
        cuda_check(cudaGraphInstantiate(&executable[fused], graphs[fused], nullptr, nullptr, 0));
        for (int i = 0; i < 64; ++i) cuda_check(cudaGraphLaunch(executable[fused], stream));
    }
    cudaEvent_t start, end;
    cuda_check(cudaEventCreate(&start));
    cuda_check(cudaEventCreate(&end));
    for (int run = 0; run < 4; ++run) {
        const int fused = run == 1 || run == 2;
        cuda_check(cudaEventRecord(start, stream));
        for (int i = 0; i < 64; ++i) cuda_check(cudaGraphLaunch(executable[fused], stream));
        cuda_check(cudaEventRecord(end, stream));
        cuda_check(cudaEventSynchronize(end));
        float ms;
        cuda_check(cudaEventElapsedTime(&ms, start, end));
        const double us = ms * 1000 / (64 * 32);
        const size_t bytes = rows * (K * (12 + (fused || rows > 1 ? 0 : 4)) + K / 32 * 36);
        std::printf("norm_q8 run=%d fused=%d split=%d K=5120 rows=%d us=%.6f logical_GBps=%.6f\n",
                    run + 1, fused || rows > 1, rows > 1 && fused, rows, us, bytes / (us * 1000));
    }
    cuda_check(cudaEventDestroy(start));
    cuda_check(cudaEventDestroy(end));
    for (int fused = 0; fused < 2; ++fused) {
        cuda_check(cudaGraphExecDestroy(executable[fused]));
        cuda_check(cudaGraphDestroy(graphs[fused]));
    }
    cuda_check(cudaStreamDestroy(stream));
}
} // namespace

bool check_norm_q8() {
    output_hash = 14695981039346656037ull;
    bool ok = true;
    for (int K : {64, 192, 5120, 17408}) {
        for (int mode = 0; mode < 4; ++mode) {
            ok &= check<float>(K, mode);
            ok &= check<uint16_t>(K, mode);
        }
    }
    std::printf("norm_q8 reference_hash=%016llx\n", (unsigned long long)output_hash);
    ok &= output_hash == 0x12bfef70e65ddfe0ull;
    for (int rows : {1, 3, 4}) bench(rows);
    return ok;
}
