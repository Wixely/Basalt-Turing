#include "basalt/prefill/fp8_gemm.hpp"
#include "device.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_bf16.h>
#include <random>
namespace fp8 = basalt::prefill::fp8;
namespace {
int failures = 0;
std::mt19937 rng(9154);
double e4(uint8_t v) {
    const int e = (v >> 3) & 15, m = v & 7;
    const double mag = e ? std::ldexp(1.0 + m / 8.0, e - 7) : m / 512.0;
    return v & 128 ? -mag : mag;
}
double bf(uint16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v));
}
template <typename T> void identical(const std::vector<T> &a, const std::vector<T> &b) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)))
        ++failures;
}
void check(int N, int K, int T, bool bench = false) {
    const int ld = N + 8;
    std::vector<uint8_t> w((size_t)N * K);
    for (auto &v : w) {
        v = (uint8_t)rng();
        if ((v & 127) == 127)
            v = 0;
    }
    std::normal_distribution<float> d(0, 1);
    std::vector<uint16_t> x((size_t)T * K);
    std::vector<float> wide_x(x.size()), gamma(K, 1);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = __bfloat16_as_ushort(__float2bfloat16_rn(d(rng)));
        wide_x[i] = (float)bf(x[i]);
    }
    DeviceBuffer<uint8_t> dw(w.size()), act(fp8::act_bytes(T, K)), act2(fp8::act_bytes(T, K));
    DeviceBuffer<uint16_t> dx(x.size()), xn(x.size()), out((size_t)T * ld), separate((size_t)T * ld);
    DeviceBuffer<float> xf(x.size()), xn_f(x.size()), nw(K), scale(1), f32((size_t)T * ld);
    dw.put(w);
    dx.put(x);
    xf.put(wide_x);
    nw.put(gamma);
    scale.put({0.03f});
    fp8::rms_norm_quantize(dx.p, nw.p, 1e-6f, T, K, act.p, xn.p, nullptr);
    fp8::rms_norm_quantize(xf.p, nw.p, 1e-6f, T, K, act2.p, xn_f.p, nullptr);
    const auto packed = act.get(), packed2 = act2.get();
    const size_t active = (size_t)T * K + T * sizeof(float);
    if (std::memcmp(packed.data(), packed2.data(), active))
        ++failures;
    const auto normal = xn.get();
    const auto normal_f = xn_f.get();
    double norm_error = 0;
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int k = 0; k < K; ++k) {
            const double v = wide_x[(size_t)t * K + k];
            ss += v * v;
        }
        for (int k = 0; k < K; ++k) {
            const size_t i = (size_t)t * K + k;
            const double want = wide_x[i] / std::sqrt(ss / K + 1e-6f);
            norm_error = std::max(norm_error, std::abs(normal_f[i] - want));
            if (std::abs(normal_f[i] - want) > 2e-6 ||
                normal[i] != __bfloat16_as_ushort(__float2bfloat16_rn(normal_f[i])))
                ++failures;
        }
    }
    fp8::gemm(dw.p, N, K, scale.p, act.p, T, f32.p, ld, fp8::Epilogue::Store, nullptr);
    if (bench) {
        cudaEvent_t a, b;
        cuda_check(cudaEventCreate(&a));
        cuda_check(cudaEventCreate(&b));
        fp8::gemm(dw.p, N, K, scale.p, act.p, T, out.p, ld, fp8::Epilogue::StoreBf16, nullptr);
        cuda_check(cudaDeviceSynchronize());
        std::vector<float> times;
        for (int repeat = 0; repeat < 8; ++repeat) {
            cuda_check(cudaEventRecord(a));
            fp8::gemm(dw.p, N, K, scale.p, act.p, T, out.p, ld, fp8::Epilogue::StoreBf16, nullptr);
            cuda_check(cudaEventRecord(b));
            cuda_check(cudaEventSynchronize(b));
            float ms = 0;
            cuda_check(cudaEventElapsedTime(&ms, a, b));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const double ms = times[4];
        std::printf("fp8 N=%d K=%d T=%d median_us=%.3f TFLOP_per_s=%.4f\n", N, K, T, ms * 1e3,
                    2.0 * N * K * T / (ms * 1e-3) * 1e-12);
        cuda_check(cudaEventDestroy(a));
        cuda_check(cudaEventDestroy(b));
        return;
    }
    fp8::gemm(dw.p, N, K, nullptr, act.p, T, separate.p, ld, fp8::Epilogue::StoreBf16, nullptr);
    const auto unity = separate.get();
    const auto full_float = f32.get();
    out.put(std::vector<uint16_t>((size_t)T * ld, 0x3e80));
    fp8::gemm(dw.p, N, K, scale.p, act.p, T, out.p, ld, fp8::Epilogue::StoreBf16, nullptr);
    const auto stored = out.get();
    out.put(std::vector<uint16_t>((size_t)T * ld, 0x3e80));
    fp8::gemm(dw.p, N, K, scale.p, act.p, T, out.p, ld, fp8::Epilogue::AddBf16, nullptr);
    const auto added = out.get();
    double plain_abs = 0, plain_relative = 0, bf_abs = 0, bf_relative = 0, normalized_error = 0;
    const int step_r = N > 128 ? std::max(1, N / 17) : 1, step_t = N > 128 ? std::max(1, T / 5) : 1;
    for (int t = 0; t < T; t += step_t) {
        float row_scale;
        std::memcpy(&row_scale, packed.data() + (size_t)T * K + t * 4, 4);
        for (int r = 0; r < N; r += step_r) {
            double sum = 0, absolute_sum = 0;
            for (int k = 0; k < K; ++k) {
                const double v = e4(w[(size_t)r * K + k]) * e4(packed[(size_t)t * K + k]);
                sum += v;
                absolute_sum += std::abs(v);
            }
            const double want = sum * row_scale * 0.03f, bound = absolute_sum * row_scale * 0.03f * 1e-5;
            const size_t i = (size_t)t * ld + r;
            const double unity_want = sum * row_scale;
            if (!std::isfinite(bf(unity[i])) || std::abs(bf(unity[i]) - unity_want) > absolute_sum * row_scale * 1e-5 +
                                                                                          0.004 * std::abs(unity_want) +
                                                                                          1e-6)
                ++failures;
            const double p_err = std::abs(full_float[i] - want);
            plain_abs = std::max(plain_abs, p_err);
            plain_relative = std::max(plain_relative, p_err / std::max(0.01, std::abs(want)));
            normalized_error = std::max(normalized_error, p_err / std::max(1e-30, absolute_sum * row_scale * 0.03f));
            if (!std::isfinite(full_float[i]) || p_err > bound + 1e-6)
                ++failures;
            for (int add = 0; add < 2; ++add) {
                const double expected = want + (add ? 0.25 : 0), got = bf(add ? added[i] : stored[i]);
                const double err = std::abs(got - expected);
                bf_abs = std::max(bf_abs, err);
                bf_relative = std::max(bf_relative, err / std::max(0.01, std::abs(expected)));
                if (!std::isfinite(got) || err > bound + 0.004 * std::abs(expected) + 1e-6)
                    ++failures;
            }
        }
    }
    for (int t = 0; t < T; ++t)
        for (int r = N; r < ld; ++r)
            if (stored[(size_t)t * ld + r] != 0x3e80 || added[(size_t)t * ld + r] != 0x3e80)
                ++failures;
    if (N == 128) {
        for (int width : {1, 2, 8, 16, 33, 65})
            for (int start = 0; start < T; start += width) {
                const int count = std::min(width, T - start);
                fp8::rms_norm_quantize(dx.p + (size_t)start * K, nw.p, 1e-6f, count, K, act.p,
                                       static_cast<uint16_t *>(nullptr), nullptr);
                fp8::gemm(dw.p, N, K, scale.p, act.p, count, out.p, ld, fp8::Epilogue::StoreBf16, nullptr);
                const auto part = out.get();
                for (int t = 0; t < count; ++t)
                    if (std::memcmp(part.data() + (size_t)t * ld, stored.data() + (size_t)(start + t) * ld,
                                    N * sizeof(uint16_t)))
                        ++failures;
            }
        act.put(packed);
        for (auto epi : {fp8::Epilogue::StoreBf16, fp8::Epilogue::AddBf16}) {
            out.put(stored);
            separate.put(stored);
            fp8::Segment segments[3] = {
                {dw.p, N, scale.p, out.p, ld}, {dw.p, N, nullptr, separate.p, ld}, {dw.p, N, scale.p, f32.p, ld}};
            fp8::gemm_segmented(segments, 3, K, act.p, T, epi, nullptr);
            const auto a = out.get(), b = separate.get();
            out.put(stored);
            separate.put(stored);
            fp8::gemm(dw.p, N, K, scale.p, act.p, T, out.p, ld, epi, nullptr);
            fp8::gemm(dw.p, N, K, nullptr, act.p, T, separate.p, ld, epi, nullptr);
            identical(a, out.get());
            identical(b, separate.get());
        }
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        fp8::rms_norm_quantize(dx.p, nw.p, 1e-6f, T, K, act.p, static_cast<uint16_t *>(nullptr), stream);
        fp8::gemm(dw.p, N, K, scale.p, act.p, T, out.p, ld, fp8::Epilogue::StoreBf16, stream);
        cuda_check(cudaStreamEndCapture(stream, &graph));
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        cuda_check(cudaGraphLaunch(executable, stream));
        cuda_check(cudaStreamSynchronize(stream));
        identical(out.get(), stored);
        cuda_check(cudaGraphExecDestroy(executable));
        cuda_check(cudaGraphDestroy(graph));
        cuda_check(cudaStreamDestroy(stream));
        xf.put(std::vector<float>(x.size()));
        fp8::quantize(xf.p, T, K, K, act.p, nullptr);
        fp8::gemm(dw.p, N, K, nullptr, act.p, T, out.p, ld, fp8::Epilogue::StoreBf16, nullptr);
        const auto zero = out.get();
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < N; ++r)
                if (zero[(size_t)t * ld + r] != 0)
                    ++failures;
    }
    std::printf("N=%d K=%d T=%d norm_abs=%.9g plain_abs=%.9g plain_rel_floor_0.01=%.9g plain_normalized=%.9g "
                "bf16_abs=%.9g bf16_rel_floor_0.01=%.9g\n",
                N, K, T, norm_error, plain_abs, plain_relative, normalized_error, bf_abs, bf_relative);
}
} // namespace
int main(int argc, char **argv) {
    if (!turing_device())
        return 77;
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        for (int T : {16, 256})
            check(10240, 5120, T, true);
        return 0;
    }
    check(128, 64, 65);
    check(10240, 5120, 33);
    check(5120, 17408, 17);
    std::printf("%s failures=%d\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
