#include "basalt/kernels/fp_quant_bits.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "device.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_bf16.h>
#include <random>
namespace fd = basalt::prefill::fp4_dense;
namespace np = basalt::kernels::nvfp4p;
namespace {
int failures = 0;
std::mt19937 rng(1521);
double e4(uint8_t v) {
    const int e = (v >> 3) & 15, m = v & 7;
    const double mag = e ? std::ldexp(1.0 + m / 8.0, e - 7) : m / 512.0;
    return v & 128 ? -mag : mag;
}
double e2(unsigned v) {
    constexpr double mag[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    return v & 8 ? -mag[v & 7] : mag[v & 7];
}
double bf(uint16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v));
}
struct Error {
    double absolute = 0, relative = 0;
    void add(double got, double want, double tol) {
        const double err = std::abs(got - want);
        absolute = std::max(absolute, err);
        relative = std::max(relative, err / std::max(0.01, std::abs(want)));
        if (!std::isfinite(got) || err > tol)
            ++failures;
    }
    void print(const char *name) { std::printf("%s max_abs=%.9g max_rel_floor_0.01=%.9g\n", name, absolute, relative); }
};
template <typename T> void identical(const std::vector<T> &a, const std::vector<T> &b) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)))
        ++failures;
}
__global__ void encode_kernel(const float *x, unsigned *y, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        y[i] = basalt::kernels::quant_bits::e2m1_rne(x[i]);
}
void rounding() {
    std::vector<float> x{0.0f, -0.0f, 1000, -1000};
    for (float v : {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f})
        for (float a : {std::nextafter(v, 0.0f), v, std::nextafter(v, 10.0f)}) {
            x.push_back(a);
            x.push_back(-a);
        }
    DeviceBuffer<float> dx(x.size());
    DeviceBuffer<unsigned> dy(x.size());
    dx.put(x);
    encode_kernel<<<1, 128>>>(dx.p, dy.p, (int)x.size());
    const auto y = dy.get();
    for (size_t i = 0; i < x.size(); ++i) {
        unsigned best = 0;
        double err = 1e30;
        for (unsigned c = 0; c < 8; ++c) {
            const double e = std::abs(std::abs(x[i]) - e2(c));
            if (e < err || (e == err && !(c & 1))) {
                err = e;
                best = c;
            }
        }
        if (std::signbit(x[i]))
            best |= 8;
        if (y[i] != best)
            ++failures;
    }
}
void norm_inputs() {
    constexpr int T = 3, K = 5120;
    std::normal_distribution<float> d(0, 1);
    std::vector<uint16_t> x(T * K);
    std::vector<float> wide_x(T * K), gamma(K, 1);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = __bfloat16_as_ushort(__float2bfloat16_rn(d(rng)));
        wide_x[i] = (float)bf(x[i]);
    }
    DeviceBuffer<uint16_t> xb(x.size()), xn_b(x.size());
    DeviceBuffer<float> xf(x.size()), xn_f(x.size()), nw(K), gs_b(T), gs_f(T);
    DeviceBuffer<uint8_t> a_b(fd::act_bytes(T, K)), a_f(fd::act_bytes(T, K));
    xb.put(x);
    xf.put(wide_x);
    nw.put(gamma);
    fd::rms_norm_quantize(xb.p, nw.p, 1e-6f, T, K, a_b.p, gs_b.p, xn_b.p, nullptr);
    fd::rms_norm_quantize(xf.p, nw.p, 1e-6f, T, K, a_f.p, gs_f.p, xn_f.p, nullptr);
    identical(a_b.get(), a_f.get());
    identical(gs_b.get(), gs_f.get());
    const auto normalized = xn_f.get();
    const auto rounded = xn_b.get();
    Error error;
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int k = 0; k < K; ++k) {
            const double v = wide_x[t * K + k];
            ss += v * v;
        }
        for (int k = 0; k < K; ++k) {
            const size_t i = (size_t)t * K + k;
            const double want = wide_x[i] / std::sqrt(ss / K + 1e-6f);
            error.add(normalized[i], want, 2e-6);
            if (rounded[i] != __bfloat16_as_ushort(__float2bfloat16_rn(normalized[i])))
                ++failures;
        }
    }
    error.print("rms norm f32/bf16 input");
    xf.put(std::vector<float>(T * K));
    fd::rms_norm_quantize(xf.p, nw.p, 1e-6f, T, K, a_f.p, gs_f.p, xn_f.p, nullptr);
    identical(a_f.get(), std::vector<uint8_t>(fd::act_bytes(T, K)));
    identical(gs_f.get(), std::vector<float>(T));
    identical(xn_f.get(), std::vector<float>(T * K));
}
std::vector<uint8_t> weights(int N, int K) {
    std::vector<uint8_t> w(np::bytes(N, K));
    const size_t codes = np::scale_offset(N, K);
    for (size_t i = 0; i < codes; ++i)
        w[i] = (uint8_t)rng();
    for (size_t i = codes; i < w.size(); ++i)
        w[i] = (uint8_t)(0x28 + rng() % 32);
    return w;
}
double weight(const std::vector<uint8_t> &w, int N, int K, int r, int k) {
    const uint8_t c = w[(size_t)r * (K / 2) + k / 2];
    return e2(k & 1 ? c >> 4 : c & 15) * e4(w[np::scale_offset(N, K) + np::scale_index(r, k / 16, K)]);
}
double activation(const std::vector<uint8_t> &a, int T, int K, int t, int k) {
    const uint8_t c = a[(size_t)t * (K / 2) + k / 2];
    const int64_t tile = (t / 256) * (K / 256) + k / 256;
    return e2(k & 1 ? c >> 4 : c & 15) * e4(a[(size_t)T * (K / 2) + tile * 4096 + (t % 256) * 16 + (k / 16) % 16]);
}
void check(int N, int K, int T, bool bench = false) {
    const int ld = N + 8;
    auto w = weights(N, K), u = weights(N, K);
    std::normal_distribution<float> d(0, 1);
    std::vector<float> x((size_t)T * K);
    for (auto &v : x)
        v = d(rng);
    DeviceBuffer<uint8_t> dw(w.size()), du(u.size()), act(fd::act_bytes(T, K));
    DeviceBuffer<float> dx(x.size()), gs(T), scale(2), out((size_t)T * ld), amax(T);
    DeviceBuffer<uint16_t> out16((size_t)T * ld);
    dw.put(w);
    du.put(u);
    dx.put(x);
    scale.put({0.1f, 0.2f});
    fd::quantize(dx.p, T, K, K, act.p, gs.p, nullptr);
    fd::product(dw.p, scale.p, N, K, act.p, gs.p, T, out.p, ld, false, nullptr);
    if (bench) {
        cudaEvent_t a, b;
        cuda_check(cudaEventCreate(&a));
        cuda_check(cudaEventCreate(&b));
        fd::swiglu(dw.p, du.p, scale.p, scale.p + 1, N, K, act.p, gs.p, T, out16.p, ld, nullptr, amax.p);
        cuda_check(cudaDeviceSynchronize());
        std::vector<float> times;
        for (int repeat = 0; repeat < 8; ++repeat) {
            cuda_check(cudaEventRecord(a));
            fd::swiglu(dw.p, du.p, scale.p, scale.p + 1, N, K, act.p, gs.p, T, out16.p, ld, nullptr, amax.p);
            cuda_check(cudaEventRecord(b));
            cuda_check(cudaEventSynchronize(b));
            float ms = 0;
            cuda_check(cudaEventElapsedTime(&ms, a, b));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const double ms = times[4];
        std::printf("fp4 swiglu N=%d K=%d T=%d median_us=%.3f products_TFLOPs=%.4f\n", N, K, T, ms * 1e3,
                    4.0 * N * K * T / (ms * 1e-3) * 1e-12);
        cuda_check(cudaEventDestroy(a));
        cuda_check(cudaEventDestroy(b));
        return;
    }
    const auto packed = act.get(), initial = packed;
    const auto row_scale = gs.get(), full = out.get();
    std::vector<double> ref((size_t)T * N), ref_up(ref.size());
    const int row_step = N > 128 ? std::max(1, N / 17) : 1, token_step = N > 128 ? std::max(1, T / 5) : 1;
    for (int t = 0; t < T; t += token_step)
        for (int r = 0; r < N; r += row_step) {
            double a = 0, b = 0;
            for (int k = 0; k < K; ++k) {
                const double v = activation(packed, T, K, t, k);
                a += weight(w, N, K, r, k) * v;
                b += weight(u, N, K, r, k) * v;
            }
            ref[(size_t)t * N + r] = a * row_scale[t] * 0.1f;
            ref_up[(size_t)t * N + r] = b * row_scale[t] * 0.2f;
        }
    Error plain, add, stored, added, swiglu;
    out.put(std::vector<float>((size_t)T * ld, 0.25f));
    fd::product(dw.p, scale.p, N, K, act.p, gs.p, T, out.p, ld, true, nullptr);
    const auto sum = out.get();
    out16.put(std::vector<uint16_t>((size_t)T * ld, 0x3e80));
    fd::product_bf16(dw.p, scale.p, N, K, act.p, gs.p, T, out16.p, ld, nullptr);
    const auto bf_store = out16.get();
    out16.put(std::vector<uint16_t>((size_t)T * ld, 0x3e80));
    fd::product_add_bf16(dw.p, scale.p, N, K, act.p, gs.p, T, out16.p, ld, nullptr);
    const auto bf_add = out16.get();
    fd::swiglu(dw.p, du.p, scale.p, scale.p + 1, N, K, act.p, gs.p, T, out16.p, ld, nullptr, amax.p);
    const auto bf_sw = out16.get();
    const auto maxima = amax.get();
    for (int t = 0; t < T; ++t) {
        double m = 0;
        for (int r = 0; r < N; ++r)
            m = std::max(m, std::abs(bf(bf_sw[(size_t)t * ld + r])));
        if ((float)m != maxima[t])
            ++failures;
        for (int r = N; r < ld; ++r) {
            const size_t i = (size_t)t * ld + r;
            if (bf_store[i] != 0x3e80 || bf_add[i] != 0x3e80 || bf_sw[i] != 0x3e80 || sum[i] != 0.25f)
                ++failures;
        }
    }
    for (int t = 0; t < T; t += token_step)
        for (int r = 0; r < N; r += row_step) {
            const size_t i = (size_t)t * ld + r, j = (size_t)t * N + r;
            const double v = ref[j], s = v / (1 + std::exp(-v)) * ref_up[j];
            plain.add(full[i], v, 1e-4 + 2e-5 * std::abs(v));
            add.add(sum[i], v + 0.25, 1e-4 + 2e-5 * std::abs(v));
            stored.add(bf(bf_store[i]), v, 1e-4 + 0.004 * std::abs(v));
            added.add(bf(bf_add[i]), v + 0.25, 1e-4 + 0.004 * std::abs(v + 0.25));
            swiglu.add(bf(bf_sw[i]), s, 2e-3 + 0.005 * std::abs(s));
        }
    if (N == 128)
        for (int width : {1, 2, 8, 16, 33, 65}) {
            for (int start = 0; start < T; start += width) {
                const int count = std::min(width, T - start);
                fd::quantize(dx.p + (size_t)start * K, count, K, K, act.p, gs.p, nullptr);
                fd::product(dw.p, scale.p, N, K, act.p, gs.p, count, out.p, ld, false, nullptr);
                const auto chunk = out.get();
                fd::swiglu(dw.p, du.p, scale.p, scale.p + 1, N, K, act.p, gs.p, count, out16.p, ld, nullptr, amax.p);
                const auto chunk_sw = out16.get();
                const auto chunk_max = amax.get();
                for (int t = 0; t < count; ++t) {
                    if (std::memcmp(chunk.data() + (size_t)t * ld, full.data() + (size_t)(start + t) * ld,
                                    N * sizeof(float)))
                        ++failures;
                    if (std::memcmp(chunk_sw.data() + (size_t)t * ld, bf_sw.data() + (size_t)(start + t) * ld,
                                    N * sizeof(uint16_t)))
                        ++failures;
                    if (chunk_max[t] != maxima[start + t])
                        ++failures;
                }
            }
        }
    act.put(initial);
    gs.put(row_scale);
    if (N == 128) {
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        fd::quantize(dx.p, T, K, K, act.p, gs.p, stream);
        fd::product(dw.p, scale.p, N, K, act.p, gs.p, T, out.p, ld, false, stream);
        fd::swiglu(dw.p, du.p, scale.p, scale.p + 1, N, K, act.p, gs.p, T, out16.p, ld, stream, amax.p);
        cuda_check(cudaStreamEndCapture(stream, &graph));
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        cuda_check(cudaGraphLaunch(executable, stream));
        cuda_check(cudaStreamSynchronize(stream));
        const auto graphed = out.get();
        identical(out16.get(), bf_sw);
        identical(amax.get(), maxima);
        for (int t = 0; t < T; ++t)
            if (std::memcmp(graphed.data() + (size_t)t * ld, full.data() + (size_t)t * ld, N * sizeof(float)))
                ++failures;
        cuda_check(cudaGraphExecDestroy(executable));
        cuda_check(cudaGraphDestroy(graph));
        cuda_check(cudaStreamDestroy(stream));
    }
    std::printf("N=%d K=%d T=%d\n", N, K, T);
    plain.print("plain");
    add.print("add");
    stored.print("bf16 store");
    added.print("bf16 add");
    swiglu.print("swiglu");
}
} // namespace
int main(int argc, char **argv) {
    if (!turing_device())
        return 77;
    if (argc > 1 && !std::strcmp(argv[1], "--bench")) {
        for (int T : {16, 256})
            check(17408, 5120, T, true);
        return 0;
    }
    rounding();
    norm_inputs();
    check(128, 256, 65);
    check(17408, 5120, 33);
    check(5120, 17408, 17);
    std::printf("%s failures=%d\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
