#include "basalt/kernels/gdn_prompt.hpp"
#include "device.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <random>

using namespace basalt::kernels;
namespace {
constexpr int S = 128, HK = 16;
constexpr float Eps = 1e-6f;
int failures = 0;
std::mt19937 rng(5119);
uint16_t bf(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}
float wide(uint16_t x) {
    return __bfloat162float(__ushort_as_bfloat16(x));
}
std::vector<float> random_values(size_t n, float sd) {
    std::normal_distribution<float> d(0, sd);
    std::vector<float> v(n);
    for (auto &x : v)
        x = d(rng);
    return v;
}
struct Error {
    double absolute = 0, relative = 0;
    int bad = 0;
    void add(double got, double want, double tolerance) {
        const double e = std::abs(got - want);
        absolute = std::max(absolute, e);
        relative = std::max(relative, e / std::max(0.01, std::abs(want)));
        if (!std::isfinite(got) || e > tolerance) {
            ++bad;
            ++failures;
        }
    }
    void print(const char *name) const {
        std::printf("%s max_abs=%.9g max_rel_floor_0.01=%.9g bad=%d\n", name, absolute, relative, bad);
    }
};
template <typename T> void identical(const std::vector<T> &a, const std::vector<T> &b) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(T)))
        ++failures;
}
void check(int HV, int T, bool bf_input, GdnGate act, bool bench = false) {
    const int C = (2 * HK + HV) * S, V = HV * S;
    const size_t State = (size_t)S * V, Rows = (size_t)T * V;
    auto state = random_values(State, 0.03f), hist = random_values(C * 3, 0.1f);
    auto qkv = random_values((size_t)T * C, 0.3f), w = random_values(C * 4, 0.2f);
    auto z = random_values(Rows, 0.4f), gamma = random_values(S, 0.1f);
    auto gate = random_values((size_t)T * HV, 0.3f), beta = gate;
    for (auto &v : gamma)
        v += 1;
    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = i % HV % 10 == 0 ? -30.0f : i % HV % 10 == 1 ? -1e-6f : -std::abs(gate[i]) - 0.02f;
        beta[i] = 1 / (1 + std::exp(-beta[i]));
    }
    std::vector<uint16_t> qb(qkv.size()), zb(z.size());
    for (size_t i = 0; i < qkv.size(); ++i) {
        qb[i] = bf(qkv[i]);
        if (bf_input)
            qkv[i] = wide(qb[i]);
    }
    for (size_t i = 0; i < z.size(); ++i) {
        zb[i] = bf(z[i]);
        if (bf_input)
            z[i] = wide(zb[i]);
    }
    DeviceBuffer<float> ds(State), dh(C * 3), dq(qkv.size()), dw(w.size()), dz(Rows), dg(S), da(gate.size()),
        db(beta.size());
    DeviceBuffer<float> work(gdn_work_bytes(T, HV) / sizeof(float)), yn(Rows), scales(T);
    DeviceBuffer<uint16_t> dqb(qb.size()), dzb(zb.size()), raw(Rows), half(Rows), bnorm(Rows);
    DeviceBuffer<uint8_t> codes(Rows);
    dq.put(qkv);
    dw.put(w);
    dz.put(z);
    dg.put(gamma);
    da.put(gate);
    db.put(beta);
    dqb.put(qb);
    dzb.put(zb);
    cudaStream_t stream;
    cuda_check(cudaStreamCreate(&stream));
    auto run = [&](int start, int count, int mode) {
        const size_t off = (size_t)start * V;
        if (bf_input)
            gdn_recurrence_bf16(ds.p, dh.p, dqb.p + (size_t)start * C, dw.p, da.p + start * HV, db.p + start * HV,
                                dzb.p + off, dg.p, Eps, work.p, raw.p + off, count, stream, act,
                                mode == 2 ? codes.p + off : nullptr, mode == 2 ? scales.p + start : nullptr,
                                mode == 0 ? bnorm.p + off : nullptr, mode == 0 ? scales.p + start : nullptr, HV,
                                mode == 3 ? reinterpret_cast<int8_t *>(codes.p + off) : nullptr,
                                mode == 3 ? scales.p + start : nullptr);
        else
            gdn_recurrence(ds.p, dh.p, dq.p + (size_t)start * C, dw.p, da.p + start * HV, db.p + start * HV, dz.p + off,
                           dg.p, Eps, work.p, raw.p + off, mode == 0 ? half.p + off : nullptr, count, stream, act,
                           mode == 0 ? yn.p + off : nullptr, mode == 2 ? codes.p + off : nullptr,
                           mode == 2 ? scales.p + start : nullptr, HV,
                           mode == 3 ? reinterpret_cast<int8_t *>(codes.p + off) : nullptr,
                           mode == 3 ? scales.p + start : nullptr);
    };
    ds.put(state);
    dh.put(hist);
    run(0, T, 0);
    cuda_check(cudaDeviceSynchronize());
    if (bench) {
        cudaEvent_t begin, end;
        cuda_check(cudaEventCreate(&begin));
        cuda_check(cudaEventCreate(&end));
        std::vector<float> times;
        for (int repeat = 0; repeat < 8; ++repeat) {
            ds.put(state);
            dh.put(hist);
            cuda_check(cudaEventRecord(begin, stream));
            run(0, T, 0);
            cuda_check(cudaEventRecord(end, stream));
            cuda_check(cudaEventSynchronize(end));
            float ms = 0;
            cuda_check(cudaEventElapsedTime(&ms, begin, end));
            times.push_back(ms);
        }
        std::sort(times.begin(), times.end());
        const double seconds = times[times.size() / 2] * 1e-3;
        std::printf("prefill T=%d HV=%d bf16 median_us=%.3f state_products_TFLOPs=%.4f workspace_MiB=%.3f\n", T, HV,
                    seconds * 1e6, (6.0 * T * HV * S * S) / seconds * 1e-12, gdn_work_bytes(T, HV) / 1048576.0);
        cuda_check(cudaEventDestroy(begin));
        cuda_check(cudaEventDestroy(end));
        cuda_check(cudaStreamDestroy(stream));
        return;
    }
    const auto full_raw = raw.get(), full_norm = bf_input ? bnorm.get() : half.get();
    const auto full_state = ds.get(), full_hist = dh.get(), full_scale = scales.get();
    std::vector<double> ref_state(state.begin(), state.end()), h(C);
    const auto prepared = work.get();
    Error prepare_error, state_error, raw_error, norm_error;
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < 4; ++j) {
                const int r = t - 3 + j;
                a += (double)(r < 0 ? hist[c * 3 + r + 3] : qkv[(size_t)r * C + c]) * w[c * 4 + j];
            }
            h[c] = a / (1 + std::exp(-a));
            if (bf_input)
                h[c] = wide(bf((float)h[c]));
        }
        for (int head = 0; head < 2 * HK; ++head) {
            double ss = Eps;
            for (int c = 0; c < S; ++c)
                ss += h[head * S + c] * h[head * S + c];
            for (int c = 0; c < S; ++c)
                h[head * S + c] = wide(bf((float)(h[head * S + c] / std::sqrt(ss))));
        }
        for (int c = 0; c < C; ++c) {
            const double tolerance = (c < 2 * HK * S || bf_input) ? 0.016 * std::abs(h[c]) + 2e-6 : 2e-6;
            prepare_error.add(prepared[(size_t)t * C + c], h[c], tolerance);
            h[c] = prepared[(size_t)t * C + c];
        }
        for (int head = 0; head < HV; ++head) {
            const double decay = std::exp((double)gate[t * HV + head]);
            for (int col = 0; col < S; ++col) {
                double pred = 0, out = 0;
                for (int k = 0; k < S; ++k)
                    pred += ref_state[(size_t)k * V + head * S + col] * h[(HK + head % HK) * S + k];
                const double delta = (h[2 * HK * S + head * S + col] - decay * pred) * beta[t * HV + head];
                for (int k = 0; k < S; ++k) {
                    auto &s = ref_state[(size_t)k * V + head * S + col];
                    s = decay * s + h[(HK + head % HK) * S + k] * delta;
                    out += s * h[head % HK * S + k];
                }
                raw_error.add(wide(full_raw[(size_t)t * V + head * S + col]), out / std::sqrt((double)S),
                              0.004 * std::abs(out / std::sqrt((double)S)) + 2e-7);
            }
        }
    }
    for (size_t i = 0; i < State; ++i)
        state_error.add(full_state[i], ref_state[i], 2e-6 + 2e-5 * std::abs(ref_state[i]));
    for (int c = 0; c < C; ++c)
        for (int j = 0; j < 3; ++j) {
            const int r = T - 3 + j;
            if (full_hist[c * 3 + j] != (r < 0 ? hist[c * 3 + r + 3] : qkv[(size_t)r * C + c]))
                ++failures;
        }
    const auto full_float = bf_input ? std::vector<float>{} : yn.get();
    std::vector<double> normalized(Rows);
    for (int t = 0; t < T; ++t) {
        double amax = 0;
        for (int head = 0; head < HV; ++head) {
            double ss = 0;
            for (int c = 0; c < S; ++c) {
                const double x = wide(full_raw[(size_t)t * V + head * S + c]);
                ss += x * x;
            }
            for (int c = 0; c < S; ++c) {
                const size_t i = (size_t)t * V + head * S + c;
                const double zz = z[i], v = wide(full_raw[i]) / std::sqrt(ss / S + Eps) * gamma[c] *
                                            (act == GdnGate::Silu ? zz : 1) / (1 + std::exp(-zz));
                normalized[i] = v;
                const double decoded = bf_input ? wide(full_norm[i]) : __half2float(__ushort_as_half(full_norm[i]));
                norm_error.add(decoded, v, bf_input ? 0.004 * std::abs(v) + 1e-6 : 0.0005 * std::abs(v) + 1e-6);
                if (!bf_input)
                    norm_error.add(full_float[i], v, 2e-6);
                amax = std::max(amax, std::abs(decoded));
            }
        }
        if (bf_input && full_scale[t] != (float)amax)
            ++failures;
    }
    for (const int mode : {2, 3}) {
        ds.put(state);
        dh.put(hist);
        run(0, T, mode);
        const auto packed = codes.get();
        const auto scale = scales.get();
        identical(raw.get(), full_raw);
        Error quant_error;
        for (int t = 0; t < T; ++t) {
            double amax = 0;
            for (int c = 0; c < V; ++c) {
                const size_t i = (size_t)t * V + c;
                const double v = mode == 3 ? __half2float(__float2half_rn((float)normalized[i])) : normalized[i];
                amax = std::max(amax, std::abs(v));
            }
            quant_error.add(scale[t], amax / (mode == 3 ? 127 : 448), 2e-6);
            for (int c = 0; c < V; ++c) {
                const size_t i = (size_t)t * V + c;
                double decoded;
                if (mode == 3)
                    decoded = (int8_t)packed[i] * scale[t];
                else {
                    const uint8_t b = packed[i];
                    const double mag =
                        ((b >> 3) & 15) ? std::ldexp(1.0 + (b & 7) / 8.0, ((b >> 3) & 15) - 7) : (b & 7) / 512.0;
                    decoded = (b & 128 ? -mag : mag) * scale[t];
                }
                quant_error.add(decoded, normalized[i],
                                mode == 3 ? amax / 127 * 0.6 + 0.001 * amax : 0.036 * amax + 2e-6);
            }
        }
        quant_error.print(mode == 3 ? "i8 packing" : "e4m3 packing");
    }
    for (const int width : {1, 2, 8, 16, 33, 65}) {
        ds.put(state);
        dh.put(hist);
        for (int start = 0; start < T; start += width)
            run(start, std::min(width, T - start), 0);
        identical(raw.get(), full_raw);
        identical(ds.get(), full_state);
        identical(dh.get(), full_hist);
        identical(bf_input ? bnorm.get() : half.get(), full_norm);
    }
    ds.put(state);
    dh.put(hist);
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    run(0, T, 0);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    cuda_check(cudaGraphLaunch(executable, stream));
    cuda_check(cudaStreamSynchronize(stream));
    identical(raw.get(), full_raw);
    identical(ds.get(), full_state);
    identical(dh.get(), full_hist);
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    ds.put(state);
    dh.put(hist);
    run(0, T, 4);
    identical(raw.get(), full_raw);
    identical(ds.get(), full_state);
    for (const int mode : {2, 3}) {
        ds.put(std::vector<float>(State));
        dh.put(std::vector<float>(C * 3));
        dq.put(std::vector<float>(qkv.size()));
        dqb.put(std::vector<uint16_t>(qb.size()));
        run(0, T, mode);
        identical(raw.get(), std::vector<uint16_t>(Rows));
        identical(scales.get(), std::vector<float>(T));
        auto zero_codes = codes.get();
        if (mode == 2) for (auto& code : zero_codes) code &= 0x7f;
        identical(zero_codes, std::vector<uint8_t>(Rows));
        identical(ds.get(), std::vector<float>(State));
    }
    const auto before = ds.get();
    run(0, 0, 0);
    identical(ds.get(), before);
    std::printf("HV=%d T=%d input=%s gate=%s\n", HV, T, bf_input ? "bf16" : "f32",
                act == GdnGate::Silu ? "silu" : "sigmoid");
    prepare_error.print("prepare vs double");
    raw_error.print("raw vs double on prepared input");
    state_error.print("state vs double on prepared input");
    norm_error.print("norm vs double");
    cuda_check(cudaStreamDestroy(stream));
}
} // namespace
int main(int argc, char **argv) {
    if (!turing_device())
        return 77;
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        for (int T : {1, 16, 256, 1024})
            check(48, T, true, GdnGate::Sigmoid, true);
        return 0;
    }
    for (int HV : {32, 48}) {
        check(HV, 37, false, GdnGate::Sigmoid);
        check(HV, 37, true, GdnGate::Silu);
    }
    check(48, 257, true, GdnGate::Sigmoid);
    std::printf("%s failures=%d\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
