#include "basalt/dense/prompt_gdn.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "sparse_chain.cuh"
#include <cstring>
#include <random>
using namespace basalt;
using namespace sparse_chain;
__global__ void sparse_weights(uint8_t *w, int N, int K, int prime, bool fp4) {
    sparse_weight_stage(w, N, K, prime, fp4, blockIdx.x * blockDim.x + threadIdx.x);
}
void sparse_chain::fill_sparse(uint8_t *w, int N, int K, int prime, bool fp4) {
    sparse_weights<<<(N + 255) / 256, 256>>>(w, N, K, prime, fp4);
}
namespace {
constexpr int H = 5120, S = 128, HK = 16, HV = 48, V = HV * S, C = (2 * HK + HV) * S, T = 17;
constexpr size_t State = (size_t)S * V;
constexpr float Eps = 1e-6f;
int failures = 0;
double wide(uint16_t v) {
    return kernels::f32_from_bf16(v);
}
float rounded(double v) {
    return kernels::f32_from_bf16(kernels::bf16_from_f32((float)v));
}
struct Error {
    double absolute = 0, relative = 0;
    void add(double got, double want, double tol) {
        const double e = std::abs(got - want);
        absolute = std::max(absolute, e);
        relative = std::max(relative, e / std::max(0.01, std::abs(want)));
        if (!std::isfinite(got) || e > tol)
            ++failures;
    }
    void print(const char *label) {
        std::printf("%s max_abs=%.9g max_rel_floor_0.01=%.9g\n", label, absolute, relative);
    }
};
template <typename X> void identical(const std::vector<X> &a, const std::vector<X> &b) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(X)))
        ++failures;
}
void run(bool fp4, kernels::GdnGate activation) {
    Matrix qkv_w(C, H, 17, 0.25f, fp4), z_w(V, H, 29, 0.5f, fp4), out_w(H, V, 7, 0.25f, fp4);
    std::mt19937 rng(9571);
    std::normal_distribution<float> d(0, 0.02f);
    std::vector<uint16_t> input(T * H), ab(2 * HV * H);
    for (auto &x : input)
        x = kernels::bf16_from_f32((rng() & 1 ? -1 : 1) * (rng() & 1 ? 0.125f : 0.25f));
    for (int h = 0; h < 2 * HV; ++h)
        ab[(size_t)h * H + (h * 23 + 19) % H] = kernels::bf16_from_f32(h & 1 ? -0.03125f : 0.03125f);
    std::vector<float> state0(State), hist0(C * 3), dt(HV), sa(HV), conv(C * 4), gamma(S, 1);
    for (auto &x : state0)
        x = d(rng);
    for (auto &x : hist0)
        x = d(rng);
    for (int h = 0; h < HV; ++h) {
        dt[h] = (h % 7 - 3) * 0.125f;
        sa[h] = -1 - 0.03125f * h;
    }
    for (int c = 0; c < C; ++c) {
        conv[c * 4] = 0.125f;
        conv[c * 4 + 1] = -0.125f;
        conv[c * 4 + 2] = 0.25f;
        conv[c * 4 + 3] = 0.5f;
    }
    DeviceBuffer<uint16_t> residual(T * H), xn(T * H), qkv(T * C), z(T * V), raw(T * V), yn(T * V), dab(ab.size());
    DeviceBuffer<float> norm(H), state(State), hist(C * 3), ddt(HV), dsa(HV), dc(conv.size()), dg(S), gate(T * HV),
        beta(T * HV), scales(T), maxima(T);
    DeviceBuffer<float> work(kernels::gdn_work_bytes(T, HV) / sizeof(float));
    DeviceBuffer<uint8_t> act(fp4 ? prefill::fp4_dense::act_bytes(T, V) : prefill::fp8::act_bytes(T, V));
    norm.put(std::vector<float>(H, 1));
    dab.put(ab);
    ddt.put(dt);
    dsa.put(sa);
    dc.put(conv);
    dg.put(gamma);
    dense::PromptGdn args{qkv_w.view(), z_w.view(), out_w.view(), residual.p, xn.p,      qkv.p, z.p,
                          raw.p,        yn.p,       norm.p,       dab.p,      ddt.p,     dsa.p, dc.p,
                          dg.p,         state.p,    hist.p,       gate.p,     beta.p,    act.p, work.p,
                          scales.p,     maxima.p,   HV,           Eps,        activation};
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto reset = [&] {
        residual.put(input);
        state.put(state0);
        hist.put(hist0);
        cuda_check(cudaStreamSynchronize(nullptr));
    };
    auto call = [&](int start, int count) {
        auto a = args;
        a.residual += start * H;
        if (fp4)
            dense::prompt_gdn_fp4(a, count, stream);
        else
            dense::prompt_gdn_fp8(a, count, stream);
    };
    reset();
    call(0, T);
    cuda_check(cudaStreamSynchronize(stream));
    const auto full = residual.get(), q = qkv.get(), zz = z.get(), raw_bits = raw.get(), norm_bits = xn.get();
    const auto full_state = state.get(), full_hist = hist.get(), prepared = work.get(), gates = gate.get(),
               betas = beta.get();
    Error projection, gates_error, prepare_error, state_error, raw_error, norm_error;
    std::vector<float> normalized(T * H);
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int k = 0; k < H; ++k) {
            const double x = wide(input[t * H + k]);
            ss += x * x;
        }
        for (int k = 0; k < H; ++k) {
            const size_t i = (size_t)t * H + k;
            normalized[i] = (float)(wide(input[i]) / std::sqrt(ss / H + Eps));
            projection.add(wide(norm_bits[i]), normalized[i], 0.004 * std::abs(normalized[i]) + 1e-6);
        }
    }
    const auto input_q = quantize(normalized, T, H, fp4);
    const auto q_ref = product(input_q, T, C, H, 17, 0.25f, fp4), z_ref = product(input_q, T, V, H, 29, 0.5f, fp4);
    for (size_t i = 0; i < q.size(); ++i)
        projection.add(wide(q[i]), q_ref[i], 0.004 * std::abs(q_ref[i]) + 1e-6);
    for (size_t i = 0; i < zz.size(); ++i)
        projection.add(wide(zz[i]), z_ref[i], 0.004 * std::abs(z_ref[i]) + 1e-6);
    for (int t = 0; t < T; ++t)
        for (int h = 0; h < HV; ++h) {
            const double a =
                wide(norm_bits[t * H + (h * 23 + 19) % H]) * wide(ab[(size_t)h * H + (h * 23 + 19) % H]) + dt[h];
            const int row = h + HV;
            const double b =
                wide(norm_bits[t * H + (row * 23 + 19) % H]) * wide(ab[(size_t)row * H + (row * 23 + 19) % H]);
            gates_error.add(gates[t * HV + h], std::log1p(std::exp(a)) * sa[h], 2e-6);
            gates_error.add(betas[t * HV + h], 1 / (1 + std::exp(-b)), 2e-6);
        }
    std::vector<double> ref_state(state0.begin(), state0.end()), h(C);
    for (int t = 0; t < T; ++t) {
        for (int c = 0; c < C; ++c) {
            double a = 0;
            for (int j = 0; j < 4; ++j) {
                const int r = t - 3 + j;
                a += (r < 0 ? hist0[c * 3 + r + 3] : wide(q[(size_t)r * C + c])) * conv[c * 4 + j];
            }
            h[c] = rounded(a / (1 + std::exp(-a)));
        }
        for (int head = 0; head < 2 * HK; ++head) {
            double ss = Eps;
            for (int k = 0; k < S; ++k)
                ss += h[head * S + k] * h[head * S + k];
            for (int k = 0; k < S; ++k)
                h[head * S + k] = rounded(h[head * S + k] / std::sqrt(ss));
        }
        for (int c = 0; c < C; ++c)
            prepare_error.add(prepared[(size_t)t * C + c], h[c], 0.016 * std::abs(h[c]) + 2e-6);
        for (int head = 0; head < HV; ++head)
            for (int col = 0; col < S; ++col) {
                const double decay = std::exp((double)gates[t * HV + head]);
                double pred = 0, out = 0;
                for (int k = 0; k < S; ++k)
                    pred +=
                        ref_state[(size_t)k * V + head * S + col] * prepared[(size_t)t * C + (HK + head % HK) * S + k];
                const double delta =
                    (prepared[(size_t)t * C + 2 * HK * S + head * S + col] - decay * pred) * betas[t * HV + head];
                for (int k = 0; k < S; ++k) {
                    auto &s = ref_state[(size_t)k * V + head * S + col];
                    s = decay * s + prepared[(size_t)t * C + (HK + head % HK) * S + k] * delta;
                    out += s * prepared[(size_t)t * C + head % HK * S + k];
                }
                out /= std::sqrt((double)S);
                raw_error.add(wide(raw_bits[(size_t)t * V + head * S + col]), out, 0.004 * std::abs(out) + 2e-7);
            }
    }
    for (size_t i = 0; i < State; ++i)
        state_error.add(full_state[i], ref_state[i], 2e-6 + 2e-5 * std::abs(ref_state[i]));
    for (int c = 0; c < C; ++c)
        for (int j = 0; j < 3; ++j)
            if (full_hist[c * 3 + j] != (float)wide(q[(T - 3 + j) * C + c]))
                ++failures;
    const auto packed = act.get();
    const auto normed = yn.get();
    Quant packed_q{std::vector<float>(T * V), fp4 ? scales.get() : std::vector<float>(T)};
    if (!fp4)
        for (int t = 0; t < T; ++t)
            std::memcpy(&packed_q.scales[t], packed.data() + T * V + t * 4, 4);
    std::vector<float> norm_ref(T * V);
    for (int t = 0; t < T; ++t)
        for (int head = 0; head < HV; ++head) {
            double ss = 0;
            for (int c = 0; c < S; ++c) {
                const double x = wide(raw_bits[(size_t)t * V + head * S + c]);
                ss += x * x;
            }
            for (int c = 0; c < S; ++c) {
                const size_t i = (size_t)t * V + head * S + c;
                const double zv = wide(zz[i]);
                norm_ref[i] = (float)(wide(raw_bits[i]) / std::sqrt(ss / S + Eps) *
                                      (activation == kernels::GdnGate::Silu ? zv : 1) / (1 + std::exp(-zv)));
                if (fp4)
                    norm_error.add(wide(normed[i]), norm_ref[i], 0.004 * std::abs(norm_ref[i]) + 2e-6);
            }
        }
    for (int t = 0; t < T; ++t) {
        float m = 0;
        for (int k = 0; k < V; ++k)
            m = std::max(m, std::abs(norm_ref[t * V + k]));
        for (int k = 0; k < V; ++k) {
            const size_t i = (size_t)t * V + k;
            if (fp4) {
                const int code = k & 1 ? packed[i / 2] >> 4 : packed[i / 2] & 15;
                const int64_t tile = (t / 256) * (V / 256) + k / 256;
                const float s = (float)e4(packed[T * V / 2 + tile * 4096 + (t % 256) * 16 + (k / 16) % 16]);
                packed_q.values[i] = (float)e2(code & 7) * s * (code & 8 ? -1 : 1);
            } else {
                const uint8_t code = packed[i];
                packed_q.values[i] = (float)e4(code & 127) * (code & 128 ? -1 : 1);
                norm_error.add(packed_q.values[i] * packed_q.scales[t], norm_ref[i], 0.036 * m + 2e-6);
            }
        }
    }
    if (fp4) {
        std::vector<float> stored_norm(normed.size());
        for (size_t i = 0; i < normed.size(); ++i)
            stored_norm[i] = (float)wide(normed[i]);
        const auto expected_quant = quantize(stored_norm, T, V, true);
        identical(packed_q.scales, expected_quant.scales);
        identical(packed_q.values, expected_quant.values);
        const auto reported = maxima.get();
        for (int t = 0; t < T; ++t) {
            float m = 0;
            for (int k = 0; k < V; ++k)
                m = std::max(m, std::abs(stored_norm[t * V + k]));
            if (reported[t] != m)
                ++failures;
        }
    }
    const auto out_ref = product(packed_q, T, H, V, 7, 0.25f, fp4);
    std::vector<uint16_t> expected(input.size());
    for (size_t i = 0; i < expected.size(); ++i)
        expected[i] = kernels::bf16_from_f32((float)wide(input[i]) + out_ref[i]);
    identical(full, expected);
    for (int width : {1, 2, 8, 16, 33}) {
        reset();
        for (int start = 0; start < T; start += width)
            call(start, std::min(width, T - start));
        cuda_check(cudaStreamSynchronize(stream));
        identical(residual.get(), full);
        identical(state.get(), full_state);
        identical(hist.get(), full_hist);
    }
    reset();
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    call(0, T);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    cuda_check(cudaGraphLaunch(executable, stream));
    cuda_check(cudaStreamSynchronize(stream));
    identical(residual.get(), full);
    identical(state.get(), full_state);
    identical(hist.get(), full_hist);
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    cudaEvent_t begin, end;
    cuda_check(cudaEventCreate(&begin));
    cuda_check(cudaEventCreate(&end));
    std::vector<float> times;
    for (int repeat = 0; repeat < 8; ++repeat) {
        reset();
        cuda_check(cudaEventRecord(begin, stream));
        call(0, T);
        cuda_check(cudaEventRecord(end, stream));
        cuda_check(cudaEventSynchronize(end));
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, begin, end));
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    std::printf("chain median_us=%.3f repetitions=8\n", times[4] * 1000);
    cuda_check(cudaEventDestroy(begin));
    cuda_check(cudaEventDestroy(end));
    std::printf("%s GDN chain activation=%s H=%d HV=%d T=%d\n", fp4 ? "NVFP4" : "F8",
                activation == kernels::GdnGate::Silu ? "silu" : "sigmoid", H, HV, T);
    projection.print("norm/projections");
    gates_error.print("gates");
    prepare_error.print("prepare");
    state_error.print("state on prepared input");
    raw_error.print("raw on prepared input");
    norm_error.print("norm/packing");
    cuda_check(cudaStreamDestroy(stream));
}
} // namespace
int main(int argc, char** argv) {
    if (!turing_device())
        return 77;
    std::vector<kernels::GdnGate> order{kernels::GdnGate::Sigmoid, kernels::GdnGate::Silu};
    if (argc > 1 && std::strcmp(argv[1], "--reverse") == 0) std::reverse(order.begin(), order.end());
    for (auto activation : order) {
        run(true, activation);
        run(false, activation);
    }
    std::printf("%s failures=%d\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
