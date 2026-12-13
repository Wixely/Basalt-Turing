#include "basalt/dense/prompt_attn.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "sparse_chain.cuh"
#include <cstring>
#include <cuda_fp16.h>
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
constexpr int H = 5120, HD = 256, NH = 24, NK = 4, Q = NH * HD, KV = NK * HD, T = 17, Past = 5, Cells = Past + T;
constexpr float Eps = 1e-6f;
int failures = 0;
double wide(uint16_t v) {
    return kernels::f32_from_bf16(v);
}
double half(uint16_t v) {
    return __half2float(__ushort_as_half(v));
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
void run(bool fp4) {
    Matrix qw(2 * Q, H, 17, 0.25f, fp4), kw(KV, H, 29, 0.5f, fp4), vw(KV, H, 11, 0.125f, fp4), ow(H, Q, 7, 0.25f, fp4);
    std::mt19937 rng(915);
    std::normal_distribution<float> d(0, 0.1f);
    std::vector<uint16_t> input(T * H), k0(Cells * KV), v0(Cells * KV);
    for (auto &x : input)
        x = kernels::bf16_from_f32((rng() & 1 ? -1 : 1) * (rng() & 1 ? 0.125f : 0.25f));
    for (int i = 0; i < Past * KV; ++i) {
        k0[i] = __half_as_ushort(__float2half_rn(d(rng)));
        v0[i] = __half_as_ushort(__float2half_rn(d(rng)));
    }
    std::vector<int32_t> positions(T * 3);
    for (int t = 0; t < T; ++t)
        positions[t * 3] = Past + t;
    DeviceBuffer<uint16_t> residual(T * H), qfull(T * 2 * Q), k(T * KV), v(T * KV), qo(T * Q), kc(Cells * KV),
        vc(Cells * KV);
    DeviceBuffer<float> norm(H), qn(HD), kn(HD), scales(T), maxima(T), q32(T * Q), attention(T * Q);
    DeviceBuffer<int32_t> pos(positions.size());
    DeviceBuffer<uint8_t> act(fp4 ? prefill::fp4_dense::act_bytes(T, Q) : prefill::fp8::act_bytes(T, Q));
    norm.put(std::vector<float>(H, 1));
    qn.put(std::vector<float>(HD, 1));
    kn.put(std::vector<float>(HD, 1));
    pos.put(positions);
    kernels::RopeSpec rope{};
    rope.rot = 64;
    rope.theta = 1e7f;
    dense::PromptAttn args{qw.view(), kw.view(), vw.view(), ow.view(), residual.p,
                           qfull.p,   k.p,       v.p,       qo.p,      reinterpret_cast<uint16_t *>(q32.p),
                           norm.p,    qn.p,      kn.p,      pos.p,     rope,
                           NH,        NK,        Eps,       act.p,     scales.p,
                           maxima.p};
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto reset = [&] {
        residual.put(input);
        kc.put(k0);
        vc.put(v0);
        cuda_check(cudaStreamSynchronize(nullptr));
    };
    auto prepare = [&](int start, int count, bool cells_only) {
        auto a = args;
        a.residual += start * H;
        a.positions += start * 3;
        if (fp4)
            dense::prompt_attn_prepare_fp4(a, count, Past + start, kc.p, vc.p, stream, {}, {}, cells_only);
        else
            dense::prompt_attn_prepare_fp8(a, count, Past + start, kc.p, vc.p, stream, {}, {}, cells_only);
    };
    auto call = [&](int start, int count) {
        prepare(start, count, false);
        kernels::to_f32(qo.p, q32.p, (int64_t)count * Q, stream);
        kernels::gqa_prompt_attn(q32.p, kc.p, vc.p, NH, NK, Past + start, count, attention.p, stream);
        auto a = args;
        a.residual += start * H;
        if (fp4)
            dense::prompt_attn_finish_fp4(a, count, attention.p, nullptr, stream);
        else
            dense::prompt_attn_finish_fp8(a, count, attention.p, nullptr, stream);
    };
    reset();
    call(0, T);
    cuda_check(cudaStreamSynchronize(stream));
    const auto full = residual.get(), qf = qfull.get(), keys = k.get(), values = v.get(), queries = qo.get(),
               full_k = kc.get(), full_v = vc.get();
    std::vector<uint16_t> gated_bits(T * Q);
    cuda_check(cudaMemcpy(gated_bits.data(), q32.p, gated_bits.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    const auto raw = attention.get();
    const auto packed = act.get();
    Error projection, preparation, attn_error, gating;
    std::vector<float> norm_ref(T * H);
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int c = 0; c < H; ++c) {
            const double x = wide(input[t * H + c]);
            ss += x * x;
        }
        for (int c = 0; c < H; ++c)
            norm_ref[t * H + c] = (float)(wide(input[t * H + c]) / std::sqrt(ss / H + Eps));
    }
    const auto iq = quantize(norm_ref, T, H, fp4);
    const auto qref = product(iq, T, 2 * Q, H, 17, 0.25f, fp4), kref = product(iq, T, KV, H, 29, 0.5f, fp4),
               vref = product(iq, T, KV, H, 11, 0.125f, fp4);
    for (size_t i = 0; i < qf.size(); ++i)
        projection.add(wide(qf[i]), qref[i], 0.004 * std::abs(qref[i]) + 1e-6);
    for (size_t i = 0; i < keys.size(); ++i) {
        projection.add(wide(keys[i]), kref[i], 0.004 * std::abs(kref[i]) + 1e-6);
        projection.add(wide(values[i]), vref[i], 0.004 * std::abs(vref[i]) + 1e-6);
    }
    for (int t = 0; t < T; ++t)
        for (int head = 0; head < NH + NK; ++head) {
            const bool query = head < NH;
            const int h = query ? head : head - NH;
            const size_t base = query ? ((size_t)t * NH + h) * 2 * HD : ((size_t)t * NK + h) * HD;
            std::vector<double> x(HD);
            double ss = 0;
            for (int c = 0; c < HD; ++c) {
                x[c] = wide(query ? qf[base + c] : keys[base + c]);
                ss += x[c] * x[c];
            }
            for (auto &v : x)
                v /= std::sqrt(ss / HD + Eps);
            for (int c = 0; c < HD; ++c) {
                double y = x[c];
                if (c < 64) {
                    const int i = c % 32;
                    const double angle = (Past + t) * std::pow(1e7, -2.0 * i / 64);
                    y = x[c] * std::cos(angle) + (c < 32 ? -x[c + 32] : x[c - 32]) * std::sin(angle);
                }
                const double got = query ? wide(queries[((size_t)t * NH + h) * HD + c])
                                         : half(full_k[((size_t)(Past + t) * NK + h) * HD + c]);
                preparation.add(got, y, (query ? 0.004 : 0.0005) * std::abs(y) + 2e-6);
            }
        }
    for (int t = 0; t < T; ++t)
        for (int i = 0; i < KV; ++i)
            if (full_v[(Past + t) * KV + i] != __half_as_ushort(__float2half_rn((float)wide(values[t * KV + i]))))
                ++failures;
    for (int i = 0; i < Past * KV; ++i)
        if (full_k[i] != k0[i] || full_v[i] != v0[i])
            ++failures;
    for (int t = 0; t < T; ++t)
        for (int head = 0; head < NH; ++head) {
            std::vector<double> scores(Past + t + 1);
            double maximum = -1e100, sum = 0;
            const int kh = head / (NH / NK);
            for (size_t cell = 0; cell < scores.size(); ++cell) {
                double score = 0;
                for (int c = 0; c < HD; ++c)
                    score += wide(queries[((size_t)t * NH + head) * HD + c]) * half(full_k[(cell * NK + kh) * HD + c]);
                scores[cell] = score / 16;
                maximum = std::max(maximum, scores[cell]);
            }
            for (auto &score : scores) {
                score = std::exp(score - maximum);
                sum += score;
            }
            for (int c = 0; c < HD; ++c) {
                double y = 0;
                for (size_t cell = 0; cell < scores.size(); ++cell)
                    y += scores[cell] / sum * half(full_v[(cell * NK + kh) * HD + c]);
                const size_t i = ((size_t)t * NH + head) * HD + c;
                attn_error.add(raw[i], y, 1e-3);
            }
        }
    Quant oq{std::vector<float>(T * Q), fp4 ? scales.get() : std::vector<float>(T)};
    if (!fp4)
        for (int t = 0; t < T; ++t)
            std::memcpy(&oq.scales[t], packed.data() + T * Q + t * 4, 4);
    std::vector<float> gate_ref(T * Q), gate_stored(T * Q);
    for (int t = 0; t < T; ++t) {
        float m = 0;
        for (int h = 0; h < NH; ++h)
            for (int c = 0; c < HD; ++c) {
                const size_t i = ((size_t)t * NH + h) * HD + c;
                gate_ref[i] = (float)(raw[i] / (1 + std::exp(-wide(qf[((size_t)t * NH + h) * 2 * HD + HD + c]))));
                m = std::max(m, std::abs(gate_ref[i]));
                if (fp4) {
                    gate_stored[i] = (float)wide(gated_bits[i]);
                    gating.add(gate_stored[i], gate_ref[i], 0.004 * std::abs(gate_ref[i]) + 1e-6);
                }
            }
        for (int c = 0; c < Q; ++c) {
            const size_t i = (size_t)t * Q + c;
            if (fp4) {
                const uint8_t b = packed[i / 2], code = c & 1 ? b >> 4 : b & 15;
                const int64_t tile = (t / 256) * (Q / 256) + c / 256;
                oq.values[i] =
                    (float)(e2(code & 7) * e4(packed[T * Q / 2 + tile * 4096 + (t % 256) * 16 + (c / 16) % 16]) *
                            (code & 8 ? -1 : 1));
            } else {
                const uint8_t code = packed[i];
                oq.values[i] = (float)e4(code & 127) * (code & 128 ? -1 : 1);
                gating.add(oq.values[i] * oq.scales[t], gate_ref[i], 0.036 * m + 2e-6);
            }
        }
    }
    if (fp4) {
        const auto expected = quantize(gate_stored, T, Q, true);
        identical(oq.values, expected.values);
        identical(oq.scales, expected.scales);
    }
    const auto down = product(oq, T, H, Q, 7, 0.25f, fp4);
    std::vector<uint16_t> expected(input.size());
    for (size_t i = 0; i < input.size(); ++i)
        expected[i] = kernels::bf16_from_f32((float)wide(input[i]) + down[i]);
    identical(full, expected);
    for (int width : {1, 2, 8, 16, 33}) {
        reset();
        for (int start = 0; start < T; start += width)
            call(start, std::min(width, T - start));
        cuda_check(cudaStreamSynchronize(stream));
        identical(residual.get(), full);
        identical(kc.get(), full_k);
        identical(vc.get(), full_v);
    }
    reset();
    prepare(0, T, true);
    cuda_check(cudaStreamSynchronize(stream));
    identical(residual.get(), input);
    identical(kc.get(), full_k);
    identical(vc.get(), full_v);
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
    identical(kc.get(), full_k);
    identical(vc.get(), full_v);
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
    std::printf("%s attention H=%d NH=%d NK=%d T=%d past=%d median_us=%.3f\n", fp4 ? "NVFP4" : "F8", H, NH, NK, T, Past,
                times[4] * 1000);
    projection.print("projections");
    preparation.print("RMS/RoPE/cache");
    attn_error.print("attention on prepared inputs");
    gating.print("gate/packing");
    cuda_check(cudaEventDestroy(begin));
    cuda_check(cudaEventDestroy(end));
    cuda_check(cudaStreamDestroy(stream));
}
} // namespace
int main() {
    if (!turing_device())
        return 77;
    run(true);
    run(false);
    std::printf("%s failures=%d\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
