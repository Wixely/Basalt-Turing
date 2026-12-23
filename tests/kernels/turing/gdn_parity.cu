#include "basalt/kernels/gdn_window.hpp"
#include "device.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <random>

using namespace basalt::kernels;
namespace {
constexpr int S = 128, H = 5120, HK = 16, HV = 48, C = (2 * HK + HV) * S, V = HV * S, T = 16;
constexpr size_t State = (size_t)S * HV * S, StateAll = State + C * 3;
constexpr float Eps = 1e-6f;
int failures = 0;
int max_q8_code_error = 0;
double max_q8_sum_error = 0;
uint64_t output_hash = 14695981039346656037ull;
void q8_reference(const std::vector<uint8_t> &bytes, const std::vector<float> &y, int count) {
    for (int first = 0; first < count; first += 32) {
        uint16_t scale, sum;
        const uint8_t *block = bytes.data() + first / 32 * 36;
        std::memcpy(&scale, block, 2);
        std::memcpy(&sum, block + 2, 2);
        float amax = 0;
        double total = 0;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::abs(y[first + j]));
            total += y[first + j];
        }
        const float d = std::min(65504.0f, amax / 127.0f);
        std::array<float, 32> sums;
        std::copy(y.begin() + first, y.begin() + first + 32, sums.begin());
        for (int offset = 16; offset > 0; offset >>= 1) {
            const auto previous = sums;
            for (int lane = 0; lane < 32; ++lane) sums[lane] += previous[lane ^ offset];
        }
        const float finite_sum = std::clamp(sums[0], -65504.0f, 65504.0f);
        if (scale != __half_as_ushort(__float2half_rn(d)) ||
            sum != __half_as_ushort(__float2half_rn(finite_sum))) ++failures;
        const float decoded = __half2float(__ushort_as_half(scale));
        const float stored_sum = __half2float(__ushort_as_half(sum));
        if (std::abs(decoded - d) > 1e-7 + d * 0.001)
            ++failures;
        max_q8_sum_error = std::max(max_q8_sum_error, std::abs(stored_sum - total));
        if (std::abs(stored_sum - total) > 1e-6 + std::abs(total) * 0.001)
            ++failures;
        for (int j = 0; j < 32; ++j) {
            const float ratio = amax == 0 ? 0 : y[first + j] / d;
            const int expected = std::clamp((int)std::round(ratio), -127, 127);
            const int error = std::abs((int)(int8_t)block[4 + j] - expected);
            max_q8_code_error = std::max(max_q8_code_error, error);
            if (error) ++failures;
        }
    }
}
struct Error {
    double absolute = 0, relative = 0;
    void add(double got, double expected) {
        uint64_t bits;
        std::memcpy(&bits, &got, sizeof(bits));
        for (int byte = 0; byte < 8; ++byte) {
            output_hash ^= (bits >> (8 * byte)) & 255;
            output_hash *= 1099511628211ull;
        }
        const double e = std::abs(got - expected);
        absolute = std::max(absolute, e);
        relative = std::max(relative, e / std::max(1e-12, std::abs(expected)));
        if (!std::isfinite(got) || e > 2e-6 + 2e-5 * std::abs(expected))
            ++failures;
    }
    void print(const char *label) const { std::printf("%s max_abs=%.9g max_rel=%.9g\n", label, absolute, relative); }
};
std::mt19937 rng(914);
std::vector<float> random_values(size_t n, float sd) {
    std::normal_distribution<float> d(0, sd);
    std::vector<float> values(n);
    for (auto &v : values)
        v = d(rng);
    return values;
}
uint16_t bf16(float v) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(v));
}
double wide(uint16_t v) {
    return __bfloat162float(__ushort_as_bfloat16(v));
}
struct Fixture {
    std::vector<float> initial = random_values(StateAll, 0.03f), qkv = random_values(T * C, 0.3f);
    std::vector<float> conv = random_values(C * 4, 0.2f), x = random_values(T * H, 0.2f);
    std::vector<float> z = random_values(T * V, 0.3f), gamma = random_values(S, 0.1f);
    std::vector<float> dt = random_values(HV, 0.2f), sa = random_values(HV, 0.1f);
    std::vector<uint16_t> wa, wb;
    DeviceBuffer<float> state{StateAll}, state_out{StateAll}, dqkv{T * C}, dconv{C * 4}, dx{T * H};
    DeviceBuffer<float> dz{T * V}, dgamma{S}, ddt{HV}, dsa{HV}, h{T * C}, gate{T * HV}, beta{T * HV};
    DeviceBuffer<float> y{T * V}, raw{T * V}, gates{T * HV * 2};
    DeviceBuffer<uint16_t> y16{T * V}, dwa{HV * H}, dwb{HV * H};
    DeviceBuffer<uint8_t> yq{T * V / 32 * 36};
    DecRecArgs args;
    Fixture() {
        for (auto &v : gamma)
            v += 1;
        for (auto &v : sa)
            v = -std::exp(v);
        for (float v : random_values(HV * H, 0.01f))
            wa.push_back(bf16(v));
        for (float v : random_values(HV * H, 0.01f))
            wb.push_back(bf16(v));
        state.put(initial);
        dqkv.put(qkv);
        dconv.put(conv);
        dx.put(x);
        dz.put(z);
        dgamma.put(gamma);
        ddt.put(dt);
        dsa.put(sa);
        dwa.put(wa);
        dwb.put(wb);
        args.state = state.p;
        args.state_out = state_out.p;
        args.qkv = dqkv.p;
        args.conv_w = dconv.p;
        args.x = dx.p;
        args.w_alpha = dwa.p;
        args.w_beta = dwb.p;
        args.dt = ddt.p;
        args.ssm_a = dsa.p;
        args.z = dz.p;
        args.gamma = dgamma.p;
        args.h = h.p;
        args.gate = gate.p;
        args.beta = beta.p;
        args.y = y.p;
        args.y16 = y16.p;
        args.yq = yq.p;
        args.C = C;
        args.n_embd = H;
        args.h_k = HK;
        args.h_v = HV;
        args.eps = Eps;
    }
};
struct Reference {
    std::vector<double> h, gate, beta, y;
    std::vector<std::vector<double>> states;
    explicit Reference(const Fixture &f, GdnGate act, int first = 0)
        : h(T * C), gate(T * HV), beta(T * HV), y(T * V), states(T) {
        std::vector<double> state(f.initial.begin(), f.initial.end()), raw(V);
        for (int t = 0; t < T - first; ++t) {
            for (int c = 0; c < C; ++c) {
                double value = 0;
                for (int j = 0; j < 4; ++j) {
                    const int at = t + j - 3;
                    value += (at < 0 ? f.initial[State + c * 3 + at + 3] : f.qkv[(at + first) * C + c]) *
                             (double)f.conv[c * 4 + j];
                }
                h[t * C + c] = value / (1 + std::exp(-value));
            }
            for (int head = 0; head < 2 * HK; ++head) {
                double ss = 0;
                for (int j = 0; j < S; ++j) {
                    double v = h[t * C + head * S + j];
                    ss += v * v;
                }
                const double inv = 1 / std::sqrt(ss + Eps);
                for (int j = 0; j < S; ++j)
                    h[t * C + head * S + j] *= inv;
            }
            for (int head = 0; head < HV; ++head) {
                double a = 0, b = 0;
                for (int j = 0; j < H; ++j) {
                    a += wide(f.wa[head * H + j]) * f.x[(t + first) * H + j];
                    b += wide(f.wb[head * H + j]) * f.x[(t + first) * H + j];
                }
                a += f.dt[head];
                gate[t * HV + head] = (a > 20 ? a : std::log1p(std::exp(a))) * f.sa[head];
                beta[t * HV + head] = 1 / (1 + std::exp(-b));
                const double decay = std::exp(gate[t * HV + head]);
                for (int col = 0; col < S; ++col) {
                    double kv = 0;
                    for (int row = 0; row < S; ++row)
                        kv += state[((size_t)row * HV + head) * S + col] * h[t * C + HK * S + head % HK * S + row];
                    const double delta = (h[t * C + 2 * HK * S + head * S + col] - decay * kv) * beta[t * HV + head];
                    double sum = 0;
                    for (int row = 0; row < S; ++row) {
                        double &s = state[((size_t)row * HV + head) * S + col];
                        s = decay * s + h[t * C + HK * S + head % HK * S + row] * delta;
                        sum += s * h[t * C + head % HK * S + row];
                    }
                    raw[head * S + col] = sum / std::sqrt((double)S);
                }
                double ss = 0;
                for (int col = 0; col < S; ++col)
                    ss += raw[head * S + col] * raw[head * S + col];
                for (int col = 0; col < S; ++col) {
                    const int at = t * V + head * S + col;
                    const double zz = f.z[at + first * V];
                    y[at] = raw[head * S + col] / std::sqrt(ss / S + Eps) * f.gamma[col] *
                            (act == GdnGate::Silu ? zz / (1 + std::exp(-zz)) : 1 / (1 + std::exp(-zz)));
                }
            }
            for (int c = 0; c < C; ++c)
                for (int j = 0; j < 3; ++j) {
                    const int at = t + 1 + j - 3;
                    state[State + c * 3 + j] = at < 0 ? f.initial[State + c * 3 + at + 3] : f.qkv[(at + first) * C + c];
                }
            if (t == 0 || t == 1 || t == 3 || t == 7 || t == 15)
                states[t] = state;
        }
    }
};
void run(Fixture &f, GdnGate act) {
    f.args.gate_act = act;
    Reference ref(f, act);
    Error h_error, gates_error, y_error, state_error;
    std::vector<float> full_y;
    std::vector<uint8_t> full_q8;
    for (int n : {3, 4}) {
        f.state.put(f.initial);
        DecRecArgs split = f.args;
        split.o = f.raw.p;
        dec_gdn_rec(split, n, nullptr);
        auto y = f.y.get();
        auto q = f.yq.get();
        auto state = f.state_out.get();
        f.y.put(std::vector<float>(T * V, 0));
        f.yq.put(std::vector<uint8_t>(T * V / 32 * 36, 0));
        dec_gdn_rec(f.args, n, nullptr);
        if (!std::equal(y.begin(), y.begin() + n * V, f.y.get().begin()) ||
            !std::equal(q.begin(), q.begin() + n * V / 32 * 36, f.yq.get().begin()) ||
            state != f.state_out.get()) ++failures;
    }
    for (int n : {16, 8, 4, 2, 1}) {
        f.state.put(f.initial);
        dec_gdn_rec(f.args, n, nullptr);
        auto h = f.h.get(), g = f.gate.get(), b = f.beta.get(), y = f.y.get(), out = f.state_out.get();
        auto y16 = f.y16.get();
        auto yq = f.yq.get();
        q8_reference(yq, y, n * V);
        if (n == 16) {
            full_y = y;
            full_q8 = yq;
        }
        if (!std::equal(yq.begin(), yq.begin() + n * V / 32 * 36, full_q8.begin()))
            ++failures;
        if (f.state.get() != f.initial)
            ++failures;
        for (int i = 0; i < n * C; ++i)
            h_error.add(h[i], ref.h[i]);
        for (int i = 0; i < n * HV; ++i) {
            gates_error.add(g[i], ref.gate[i]);
            gates_error.add(b[i], ref.beta[i]);
        }
        for (int i = 0; i < n * V; ++i) {
            y_error.add(y[i], ref.y[i]);
            if (y[i] != full_y[i] || y16[i] != bf16(y[i]))
                ++failures;
        }
        for (size_t i = 0; i < StateAll; ++i)
            state_error.add(out[i], ref.states[n - 1][i]);
        DeviceBuffer<int32_t> keep(1);
        keep.put(std::vector<int32_t>{n});
        GdnCommitLayers commit;
        commit.state = f.state.p;
        commit.h = f.h.p;
        commit.qkv = f.dqkv.p;
        commit.gate = f.gate.p;
        commit.beta = f.beta.p;
        commit.state_stride = StateAll;
        commit.h_stride = T * C;
        commit.gb_stride = T * HV;
        commit.C = C;
        commit.h_k = HK;
        commit.h_v = HV;
        commit.n_layers = 1;
        commit.n_keep = keep.p;
        gdn_commit_layers(commit, nullptr, 32, 16);
        const auto committed = f.state.get();
        if (committed != out)
            ++failures;
    }
    std::printf("gate_activation=%d failures=%d\n", (int)act, failures);
    h_error.print("conv_l2");
    gates_error.print("alpha_beta");
    y_error.print("output");
    state_error.print("state_commit");
}
void segmented(Fixture &f) {
    constexpr size_t offset = 17, stride = offset + StateAll + 19;
    DeviceBuffer<float> states(stride * 2);
    std::vector<float> initial(stride * 2, -1234);
    for (int k = 0; k < 2; ++k)
        std::copy(f.initial.begin(), f.initial.end(), initial.begin() + k * stride + offset);
    states.put(initial);
    std::vector<SegRow> table{{states.p, 0, 0, 2, 2, 0, 0, nullptr},
                              {states.p, 0, 1, 2, 2, 0, 1, nullptr},
                              {states.p + stride, 2, 0, 1, 1, 1, 0, nullptr}};
    DeviceBuffer<SegRow> rows(table.size());
    rows.put(table);
    DecRecArgs args = f.args;
    args.state_out = nullptr;
    args.o = f.raw.p;
    args.gate_act = GdnGate::Silu;
    Reference first(f, args.gate_act), second(f, args.gate_act, 2);
    dec_gdn_rec_seg(args, rows.p, offset, 3, 2, nullptr);
    auto direct = f.y.get();
    Error error;
    for (int i = 0; i < 2 * V; ++i)
        error.add(direct[i], first.y[i]);
    for (int i = 0; i < V; ++i)
        error.add(direct[2 * V + i], second.y[i]);
    if (states.get() != initial)
        ++failures;
    dec_gdn_gates(args, 3, f.gates.p, nullptr);
    dec_gdn_rec_seg_split(args, rows.p, offset, 3, 2, 3, nullptr, nullptr, 0, 0, f.gates.p);
    auto split = f.y.get();
    if (!std::equal(direct.begin(), direct.begin() + 3 * V, split.begin()))
        ++failures;
    if (states.get() != initial)
        ++failures;
    DeviceBuffer<float> dh(2 * C + 11), dq(2 * C + 11), dg(2 * HV + 7), db(2 * HV + 7);
    DeviceBuffer<float> eh(C + 11), eq(C + 11), eg(HV + 7), eb(HV + 7);
    std::vector<SegDst> destinations{{dq.p, dh.p, dg.p, db.p}, {eq.p, eh.p, eg.p, eb.p}};
    DeviceBuffer<SegDst> dst(2);
    dst.put(destinations);
    rows.put(std::vector<SegRow>{table[0], table[2]});
    args.single_in_place = true;
    dec_gdn_rec_seg_split(args, rows.p, offset, 2, 2, 3, nullptr, dst.p, 11, 7, f.gates.p);
    auto placed = f.y.get();
    if (!std::equal(direct.begin(), direct.begin() + 3 * V, placed.begin()))
        ++failures;
    auto after = states.get();
    for (size_t i = 0; i < after.size(); ++i) {
        if (i >= stride + offset && i < stride + offset + State)
            error.add(after[i], second.states[0][i - stride - offset]);
        else if (after[i] != initial[i])
            ++failures;
    }
    const auto copied = eq.get();
    for (int i = 0; i < C; ++i)
        if (copied[11 + i] != f.qkv[2 * C + i])
            ++failures;
    states.put(initial);
    DecRecArgs lone = args;
    lone.single_in_place = false;
    lone.state = states.p + stride + offset;
    lone.qkv += 2 * C;
    lone.x += 2 * H;
    lone.z += 2 * V;
    dec_gdn_rec(lone, 1, nullptr);
    const auto relocated = f.y.get();
    if (!std::equal(direct.begin() + 2 * V, direct.begin() + 3 * V, relocated.begin()))
        ++failures;
    error.print("segmented");
    std::printf("segmented failures=%d\n", failures);
}
void bench(Fixture &f, int n) {
    f.args.state_out = nullptr;
    cudaEvent_t begin, end;
    cuda_check(cudaEventCreate(&begin));
    cuda_check(cudaEventCreate(&end));
    dec_gdn_rec(f.args, n, nullptr);
    cuda_check(cudaDeviceSynchronize());
    cuda_check(cudaEventRecord(begin));
    for (int i = 0; i < 8; ++i)
        dec_gdn_rec(f.args, n, nullptr);
    cuda_check(cudaEventRecord(end));
    cuda_check(cudaEventSynchronize(end));
    float ms;
    cuda_check(cudaEventElapsedTime(&ms, begin, end));
    const size_t bytes = StateAll * 4 + HV * H * 4 + C * 16 + n * (C + H + 2 * V) * 4;
    std::printf("GDN H=5120 HK=16 HV=48 T=%d us/call=%.3f logical_read_GB/s=%.3f repetitions=8\n", n, ms * 1000 / 8,
                bytes * 8 / (ms * 1e6));
    cuda_check(cudaEventDestroy(begin));
    cuda_check(cudaEventDestroy(end));
}
} // namespace
int main(int argc, char **argv) {
    if (!turing_device())
        return 77;
    Fixture f;
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        for (int n : {1, 3, 4}) bench(f, n);
        return 0;
    }
    run(f, GdnGate::Sigmoid);
    run(f, GdnGate::Silu);
    segmented(f);
    f.dgamma.put(std::vector<float>(S, 0));
    f.state.put(f.initial);
    dec_gdn_rec(f.args, 1, nullptr);
    const auto zeros = f.y.get();
    for (int i = 0; i < V; ++i)
        if (zeros[i] != 0)
            ++failures;
    q8_reference(f.yq.get(), zeros, V);
    std::printf("q8_1 max_code_error=%d max_sum_abs_error=%.9g\n", max_q8_code_error, max_q8_sum_error);
    std::printf("failures=%d\n", failures);
    std::printf("checked_float_hash=%016llx\n", (unsigned long long)output_hash);
    return failures ? 1 : 0;
}
