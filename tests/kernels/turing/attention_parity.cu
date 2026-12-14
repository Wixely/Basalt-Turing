#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "device.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cuda_fp16.h>
#include <random>

using namespace basalt::kernels;
namespace {
constexpr int NH = 24, NK = 4, D = 256, Width = NH * D, KV = NK * D, Rows = 16, Cells = 257, Position = 203;
int failures = 0;
struct Error {
    double absolute = 0, relative = 0;
    void add(double got, double expected, double tolerance) {
        const double e = std::abs(got - expected);
        absolute = std::max(absolute, e);
        relative = std::max(relative, e / std::max(1e-2, std::abs(expected)));
        if (!std::isfinite(got) || e > tolerance)
            ++failures;
    }
    void print(const char *label) const {
        std::printf("%s max_abs=%.9g max_rel_floor_0.01=%.9g\n", label, absolute, relative);
    }
};
uint16_t half_bits(float v) {
    return __half_as_ushort(__float2half_rn(v));
}
double half_value(uint16_t v) {
    return __half2float(__ushort_as_half(v));
}
std::vector<double> reference(const float *q, const std::vector<uint16_t> &k, const std::vector<uint16_t> &v,
                              int visible) {
    std::vector<double> result(Width), scores(visible);
    for (int h = 0; h < NH; ++h) {
        const int kh = h / (NH / NK);
        double maximum = -INFINITY;
        for (int cell = 0; cell < visible; ++cell) {
            double sum = 0;
            for (int d = 0; d < D; ++d)
                sum += q[h * D + d] * half_value(k[cell * KV + kh * D + d]);
            scores[cell] = sum / 16;
            maximum = std::max(maximum, scores[cell]);
        }
        double den = 0;
        for (auto &s : scores) {
            s = std::exp(s - maximum);
            den += s;
        }
        for (int d = 0; d < D; ++d) {
            double sum = 0;
            for (int cell = 0; cell < visible; ++cell)
                sum += scores[cell] * half_value(v[cell * KV + kh * D + d]);
            result[h * D + d] = sum / den;
        }
    }
    return result;
}
struct Fixture {
    std::vector<float> q, gates;
    std::vector<uint16_t> k, v;
    DeviceBuffer<float> dq{Rows * Width}, dg{Rows * Width * 2}, out{Rows * Width};
    DeviceBuffer<uint16_t> dk{Cells * KV}, dv{Cells * KV}, gated{Rows * Width};
    DeviceBuffer<float> scratch{gqa_decode_scratch_floats(Cells, Rows, NH)};
    Fixture() {
        std::mt19937 rng(761);
        std::normal_distribution<float> normal(0, 0.5f);
        q.resize(Rows * Width);
        gates.resize(Rows * Width * 2);
        k.resize(Cells * KV);
        v.resize(Cells * KV);
        for (auto &x : q)
            x = normal(rng);
        for (auto &x : gates)
            x = normal(rng);
        for (auto &x : k)
            x = half_bits(normal(rng));
        for (auto &x : v)
            x = half_bits(normal(rng));
        dq.put(q);
        dg.put(gates);
        dk.put(k);
        dv.put(v);
    }
};
void core(Fixture &f) {
    std::vector<double> expected(Rows * Width);
    for (int t = 0; t < Rows; ++t) {
        auto row = reference(f.q.data() + t * Width, f.k, f.v, Position + t + 1);
        std::copy(row.begin(), row.end(), expected.begin() + t * Width);
    }
    Error decode, prompt;
    std::vector<float> full;
    std::vector<uint16_t> full16;
    for (int n : {16, 8, 2, 1}) {
        gqa_decode_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, Position, n, f.scratch.p, Cells, f.out.p, nullptr, nullptr, {},
                        f.dg.p, f.gated.p);
        auto y = f.out.get();
        auto y16 = f.gated.get();
        if (n == 16) {
            full = y;
            full16 = y16;
        }
        for (int i = 0; i < n * Width; ++i) {
            decode.add(y[i], expected[i], 1e-3);
            if (y[i] != full[i] || y16[i] != full16[i])
                ++failures;
            const int gate = i / D * 2 * D + D + i % D;
            const float value = y[i] / (1.0f + std::exp(-f.gates[gate]));
            if (std::abs(f32_from_bf16(y16[i]) - value) > 1e-5 + std::abs(value) * 0.004)
                ++failures;
        }
    }
    for (int t : {1, 7, 15}) {
        gqa_decode_attn(f.dq.p + t * Width, f.dk.p, f.dv.p, NH, NK, Position + t, 1, f.scratch.p, Cells, f.out.p,
                        nullptr);
        auto y = f.out.get();
        if (!std::equal(full.begin() + t * Width, full.begin() + (t + 1) * Width, y.begin()))
            ++failures;
    }
    std::vector<float> full_prompt;
    for (int n : {16, 8, 2, 1}) {
        gqa_prompt_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, Position, n, f.out.p, nullptr);
        auto y = f.out.get();
        if (n == 16)
            full_prompt = y;
        for (int i = 0; i < n * Width; ++i) {
            prompt.add(y[i], expected[i], 5e-3);
            if (y[i] != full_prompt[i])
                ++failures;
        }
    }
    decode.print("decode");
    prompt.print("prompt");
    std::printf("core failures=%d\n", failures);
}
void layouts(Fixture &f) {
    gqa_decode_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, Position, 2, f.scratch.p, Cells, f.out.p, nullptr);
    const auto normal = f.out.get();
    constexpr int stride = KV + 64, split = 113;
    std::vector<uint16_t> ks(Cells * stride, 0x7e00), vs(Cells * stride, 0x7e00);
    for (int c = 0; c < Cells; ++c) {
        std::copy_n(f.k.begin() + c * KV, KV, ks.begin() + c * stride);
        std::copy_n(f.v.begin() + c * KV, KV, vs.begin() + c * stride);
    }
    DeviceBuffer<uint16_t> dk(ks.size()), dv(vs.size());
    dk.put(ks);
    dv.put(vs);
    KvInt8 pooled;
    pooled.cs = stride * 2;
    gqa_decode_attn(f.dq.p, dk.p, dv.p, NH, NK, Position, 2, f.scratch.p, Cells, f.out.p, nullptr, nullptr, pooled);
    auto strided = f.out.get();
    if (!std::equal(normal.begin(), normal.begin() + 2 * Width, strided.begin()))
        ++failures;
    DeviceBuffer<uint16_t> fk((Cells - split) * KV), fv((Cells - split) * KV);
    fk.put(std::vector<uint16_t>(f.k.begin() + split * KV, f.k.end()));
    fv.put(std::vector<uint16_t>(f.v.begin() + split * KV, f.v.end()));
    KvFar far;
    far.at = split;
    far.k = fk.p;
    far.v = fv.p;
    gqa_decode_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, Position, 2, f.scratch.p, Cells, f.out.p, nullptr, nullptr, {},
                    nullptr, nullptr, far);
    auto moved = f.out.get();
    if (!std::equal(normal.begin(), normal.begin() + 2 * Width, moved.begin()))
        ++failures;
    gqa_prompt_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, Position, 2, f.out.p, nullptr);
    auto prompt = f.out.get();
    gqa_prompt_attn(f.dq.p, dk.p, dv.p, NH, NK, Position, 2, f.out.p, nullptr, pooled);
    auto prompt_stride = f.out.get();
    if (!std::equal(prompt.begin(), prompt.begin() + 2 * Width, prompt_stride.begin()))
        ++failures;
    gqa_prompt_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, Position, 2, f.out.p, nullptr, {}, nullptr, 0, far);
    auto prompt_far = f.out.get();
    if (!std::equal(prompt.begin(), prompt.begin() + 2 * Width, prompt_far.begin()))
        ++failures;
    std::printf("cache_layouts failures=%d\n", failures);
}
void segmented(Fixture &f) {
    std::vector<uint16_t> other_k = f.k, other_v = f.v;
    for (auto &x : other_k)
        x = half_bits((float)half_value(x) * -0.75f);
    for (auto &x : other_v)
        x = half_bits((float)half_value(x) + 0.3f);
    DeviceBuffer<uint16_t> dk(other_k.size()), dv(other_v.size());
    dk.put(other_k);
    dv.put(other_v);
    GqaSeg segs[2];
    segs[0].T = 2;
    segs[0].pos0 = Position;
    segs[0].k_cache = f.dk.p;
    segs[0].v_cache = f.dv.p;
    segs[1].T = 1;
    segs[1].pos0 = 42;
    segs[1].k_cache = dk.p;
    segs[1].v_cache = dv.p;
    gqa_decode_attn_segs(f.dq.p, NH, NK, segs, 2, f.scratch.p, Cells, f.out.p, nullptr);
    auto host = f.out.get();
    Error error;
    auto expected = reference(f.q.data() + 2 * Width, other_k, other_v, 43);
    for (int i = 0; i < Width; ++i)
        error.add(host[2 * Width + i], expected[i], 1e-3);
    AttnBatchMeta meta;
    meta.n = 2;
    meta.row0[1] = 2;
    meta.row0[2] = 3;
    meta.tile0[1] = 1;
    meta.tile0[2] = 2;
    meta.pos0[0] = Position;
    meta.pos0[1] = 42;
    DeviceBuffer<AttnBatchMeta> dm(1);
    dm.put(std::vector<AttnBatchMeta>{meta});
    std::vector<AttnSegKv> caches(4);
    caches[0].kc = f.dk.p;
    caches[0].vc = f.dv.p;
    caches[2].kc = dk.p;
    caches[2].vc = dv.p;
    DeviceBuffer<AttnSegKv> dc(4);
    dc.put(caches);
    gqa_decode_attn_segs_dev(f.dq.p, NH, NK, 3, 2, dm.p, dc.p, 2, false, false, f.scratch.p, Cells, f.out.p, nullptr);
    auto device = f.out.get();
    if (!std::equal(host.begin(), host.begin() + 3 * Width, device.begin()))
        ++failures;
    gqa_decode_attn(f.dq.p + 2 * Width, dk.p, dv.p, NH, NK, 42, 1, f.scratch.p, Cells, f.out.p, nullptr);
    auto lone = f.out.get();
    if (!std::equal(host.begin() + 2 * Width, host.begin() + 3 * Width, lone.begin()))
        ++failures;
    error.print("segmented");
    std::printf("segmented failures=%d\n", failures);
}
void graph(Fixture &f) {
    DeviceBuffer<int32_t> pos(1);
    pos.put(std::vector<int32_t>{Position});
    cudaStream_t stream;
    cuda_check(cudaStreamCreate(&stream));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gqa_decode_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, 0, 1, f.scratch.p, Cells, f.out.p, stream, pos.p);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    Error error;
    for (int p : {Position, 41, 256}) {
        pos.put(std::vector<int32_t>{p});
        cuda_check(cudaGraphLaunch(executable, stream));
        cuda_check(cudaStreamSynchronize(stream));
        auto got = f.out.get();
        auto expected = reference(f.q.data(), f.k, f.v, p + 1);
        for (int i = 0; i < Width; ++i)
            error.add(got[i], expected[i], 1e-3);
    }
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(stream));
    error.print("captured_positions");
    std::printf("graph failures=%d\n", failures);
}
void boundaries(Fixture &f) {
    Error decode, prompt;
    for (int position : {0, 31, 32, 63, 64, 256}) {
        auto expected = reference(f.q.data(), f.k, f.v, position + 1);
        gqa_decode_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, position, 1, f.scratch.p, Cells, f.out.p, nullptr);
        auto got = f.out.get();
        for (int i = 0; i < Width; ++i)
            decode.add(got[i], expected[i], 1e-3);
        gqa_prompt_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, position, 1, f.out.p, nullptr);
        got = f.out.get();
        for (int i = 0; i < Width; ++i)
            prompt.add(got[i], expected[i], 5e-3);
    }
    for (float scale : {0.0f, 8.0f}) {
        std::vector<float> q = f.q;
        for (auto &x : q)
            x *= scale;
        f.dq.put(q);
        auto expected = reference(q.data(), f.k, f.v, Cells);
        gqa_decode_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, Cells - 1, 1, f.scratch.p, Cells, f.out.p, nullptr);
        auto got = f.out.get();
        for (int i = 0; i < Width; ++i)
            decode.add(got[i], expected[i], 1e-3);
        gqa_prompt_attn(f.dq.p, f.dk.p, f.dv.p, NH, NK, Cells - 1, 1, f.out.p, nullptr);
        got = f.out.get();
        for (int i = 0; i < Width; ++i)
            prompt.add(got[i], expected[i], 5e-3);
    }
    f.dq.put(f.q);
    decode.print("boundary_decode");
    prompt.print("boundary_prompt");
    std::printf("boundaries failures=%d\n", failures);
}
void long_decode() {
    constexpr int capacity = 4096, rows = 9;
    std::mt19937 rng(173);
    std::vector<float> q(rows * Width), gates(rows * Width * 2);
    std::vector<uint16_t> keys(capacity * KV), values(capacity * KV);
    for (auto& x : q) x = (int(rng() % 2049) - 1024) * (1.0f / 1024);
    for (auto& x : gates) x = (int(rng() % 2049) - 1024) * (1.0f / 1024);
    for (auto& x : keys) x = half_bits((int(rng() % 2049) - 1024) * (1.0f / 1024));
    for (auto& x : values) x = half_bits((int(rng() % 2049) - 1024) * (1.0f / 1024));
    DeviceBuffer<float> dq(q.size()), dg(gates.size()), out(rows * Width);
    DeviceBuffer<uint16_t> dk(keys.size()), dv(values.size()), gated(rows * Width);
    DeviceBuffer<float> scratch(gqa_decode_scratch_floats(capacity, rows, NH));
    dq.put(q);
    dg.put(gates);
    dk.put(keys);
    dv.put(values);
    uint64_t hash = 14695981039346656037ull;
    const auto hash_bytes = [&](const void* data, size_t count) {
        const auto* p = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < count; ++i) {
            hash ^= p[i];
            hash *= 1099511628211ull;
        }
    };
    Error error;
    for (int position : {1953, 2047, 2048, 2209, 4095}) {
        const int n = position == capacity - 1 ? 1 : rows;
        gqa_decode_attn(dq.p, dk.p, dv.p, NH, NK, position, n, scratch.p, capacity, out.p, nullptr,
                        nullptr, {}, dg.p, gated.p);
        const auto full = out.get();
        const auto full16 = gated.get();
        hash_bytes(full.data(), (size_t)n * Width * 4);
        hash_bytes(full16.data(), (size_t)n * Width * 2);
        for (int t = 0; t < n; ++t) {
            const auto cpu = reference(q.data() + t * Width, keys, values, position + t + 1);
            for (int i = 0; i < Width; ++i) error.add(full[t * Width + i], cpu[i], 1e-3);
        }
        for (int prefix : {1, 2, 4, 8}) {
            if (prefix > n) continue;
            gqa_decode_attn(dq.p, dk.p, dv.p, NH, NK, position, prefix, scratch.p, capacity, out.p,
                            nullptr, nullptr, {}, dg.p, gated.p);
            const auto part = out.get();
            const auto part16 = gated.get();
            if (std::memcmp(full.data(), part.data(), (size_t)prefix * Width * 4) ||
                std::memcmp(full16.data(), part16.data(), (size_t)prefix * Width * 2)) ++failures;
        }
        if (n > 1) {
            gqa_decode_attn(dq.p + 8 * Width, dk.p, dv.p, NH, NK, position + 8, 1, scratch.p,
                            capacity, out.p, nullptr, nullptr, {}, dg.p + 8 * Width * 2, gated.p);
            const auto moved = out.get();
            const auto moved16 = gated.get();
            if (std::memcmp(full.data() + 8 * Width, moved.data(), Width * 4) ||
                std::memcmp(full16.data() + 8 * Width, moved16.data(), Width * 2)) ++failures;
        }
    }
    DeviceBuffer<int32_t> pos(1);
    pos.put({1953});
    cuda_check(cudaDeviceSynchronize());
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gqa_decode_attn(dq.p, dk.p, dv.p, NH, NK, 0, 1, scratch.p, capacity, out.p, stream, pos.p, {}, dg.p, gated.p);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int position : {1953, 2048, 2209}) {
        gqa_decode_attn(dq.p, dk.p, dv.p, NH, NK, position, 1, scratch.p, capacity, out.p,
                        nullptr, nullptr, {}, dg.p, gated.p);
        const auto expected = out.get();
        const auto expected16 = gated.get();
        pos.put({position});
        cuda_check(cudaDeviceSynchronize());
        cuda_check(cudaGraphLaunch(executable, stream));
        cuda_check(cudaStreamSynchronize(stream));
        const auto actual = out.get();
        const auto actual16 = gated.get();
        if (std::memcmp(expected.data(), actual.data(), Width * 4) ||
            std::memcmp(expected16.data(), actual16.data(), Width * 2)) ++failures;
    }
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(stream));
    if (hash != 0x85c9f4867d13dd69ull) ++failures;
    error.print("long_decode");
    std::printf("long_decode_hash=%016llx failures=%d\n", (unsigned long long)hash, failures);
}

// Four rows at six queries per KV head cross the 16-query tile boundary.
void wide_decode() {
    constexpr int capacity = 16384, rows = 4, pos = capacity - rows;
    std::mt19937 rng(173);
    std::vector<float> q(rows * Width);
    std::vector<uint16_t> k(capacity * KV), v(capacity * KV);
    for (auto& x : q) x = (int(rng() % 2049) - 1024) / 1024.f;
    for (auto& x : k) x = half_bits((int(rng() % 2049) - 1024) / 1024.f);
    for (auto& x : v) x = half_bits((int(rng() % 2049) - 1024) / 1024.f);
    DeviceBuffer<float> dq(q.size() + 1), out(q.size()), scratch(gqa_decode_scratch_floats(capacity, rows, NH));
    DeviceBuffer<uint16_t> dk(k.size()), dv(v.size());
    dq.put(q);
    dk.put(k);
    dv.put(v);
    const auto run = [&](int start, int count, int offset) {
        gqa_decode_attn(dq.p + start * Width + offset, dk.p, dv.p, NH, NK, pos + start, count, scratch.p,
                        capacity, out.p, nullptr);
        return out.get();
    };
    // The first two-tile launch can occur during graph capture.
    cuda_check(cudaDeviceSynchronize());
    cudaStream_t stream;
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    gqa_decode_attn(dq.p, dk.p, dv.p, NH, NK, pos, rows, scratch.p, capacity, out.p, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    cuda_check(cudaGraphLaunch(executable, stream));
    cuda_check(cudaStreamSynchronize(stream));
    const auto full = out.get();
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    cuda_check(cudaStreamDestroy(stream));
    uint64_t hash = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(full.data());
    for (size_t i = 0; i < full.size() * sizeof(float); ++i) hash = (hash ^ bytes[i]) * 1099511628211ull;
    if (hash != 0xa9c9503e590eb1a3ull) ++failures;
    Error error;
    for (int i = 0; i < rows; ++i) {
        const auto cpu = reference(q.data() + i * Width, k, v, pos + i + 1);
        const auto single = run(i, 1, 0);
        for (int j = 0; j < Width; ++j) error.add(full[i * Width + j], cpu[j], 1e-3);
        if (std::memcmp(single.data(), full.data() + i * Width, Width * sizeof(float))) ++failures;
    }
    cuda_check(cudaMemcpy(dq.p + 1, q.data(), q.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int n : {1, 2, 3, 4}) {
        const auto shifted = run(0, n, 1);
        if (std::memcmp(shifted.data(), full.data(), n * Width * sizeof(float))) ++failures;
    }
    error.print("wide_decode");
    std::printf("wide_decode_hash=%016llx failures=%d\n", (unsigned long long)hash, failures);
}

void long_prompt() {
    constexpr int capacity = 32768, rows = 4096;
    std::mt19937 rng(1731);
    std::vector<float> q((size_t)rows * Width);
    std::vector<uint16_t> keys((size_t)capacity * KV), values(keys.size());
    for (auto& x : q) x = (int(rng() % 2049) - 1024) * (1.0f / 1024);
    for (auto& x : keys) x = half_bits((int(rng() % 2049) - 1024) * (1.0f / 1024));
    for (auto& x : values) x = half_bits((int(rng() % 2049) - 1024) * (1.0f / 1024));
    DeviceBuffer<float> dq(q.size()), out(q.size());
    DeviceBuffer<uint16_t> dk(keys.size()), dv(values.size());
    dq.put(q);
    dk.put(keys);
    dv.put(values);
    gqa_prompt_attn(dq.p, dk.p, dv.p, NH, NK, capacity - rows, rows, out.p, nullptr);
    const auto full = out.get();
    uint64_t hash = 14695981039346656037ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(full.data());
    for (size_t i = 0; i < full.size() * sizeof(float); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    Error error;
    for (int t : {0, rows - 1}) {
        const auto expected = reference(q.data() + (size_t)t * Width, keys, values, capacity - rows + t + 1);
        for (int i = 0; i < Width; ++i) error.add(full[(size_t)t * Width + i], expected[i], 5e-3);
    }
    for (int t : {0, 7, 8, 15, rows - 1}) {
        gqa_prompt_attn(dq.p + (size_t)t * Width, dk.p, dv.p, NH, NK, capacity - rows + t, 1, out.p, nullptr);
        const auto single = out.get();
        if (!std::equal(full.begin() + (size_t)t * Width, full.begin() + (size_t)(t + 1) * Width, single.begin()))
            ++failures;
    }
    error.print("long_prompt");
    std::printf("long_prompt hash=%016llx failures=%d\n", (unsigned long long)hash, failures);
    if (hash != 0x559369ee83285287ull) ++failures;
}

struct Int8Cache {
    int capacity, stride;
    std::vector<int8_t> k, v;
    std::vector<uint16_t> ks, vs, half_k, half_v;
    DeviceBuffer<int8_t> dk, dv;
    DeviceBuffer<uint16_t> dks, dvs;
    Int8Cache(int cells, int bytes, int first = 0)
        : capacity(cells), stride(bytes ? bytes : KV), k((size_t)cells * stride), v(k.size()),
          ks((size_t)cells * (bytes ? bytes / 2 : NK * 4)), vs(ks.size()),
          half_k((size_t)cells * KV), half_v(half_k.size()), dk(k.size()), dv(v.size()), dks(ks.size()), dvs(vs.size()) {
        std::mt19937 rng(1739 + first);
        for (int c = 0; c < cells; ++c) {
            for (int h = 0; h < NK; ++h) {
                for (int g = 0; g < 4; ++g) {
                    const size_t si = (size_t)c * (bytes ? bytes / 2 : NK * 4) + h * 4 + g;
                    ks[si] = half_bits((16 + rng() % 113) / 16384.0f);
                    vs[si] = half_bits((16 + rng() % 113) / 16384.0f);
                    if ((c + h + g) % 19 == 0) ks[si] = vs[si] = half_bits(0.0f);
                    for (int d = 0; d < 64; ++d) {
                        const int col = h * D + g * 64 + d;
                        const size_t i = (size_t)c * stride + col, hi = (size_t)c * KV + col;
                        k[i] = (int)(rng() % 255) - 127;
                        v[i] = (int)(rng() % 255) - 127;
                        half_k[hi] = half_bits(k[i] * (float)half_value(ks[si]));
                        half_v[hi] = half_bits(v[i] * (float)half_value(vs[si]));
                    }
                }
            }
        }
        upload();
    }
    void upload() { dk.put(k); dv.put(v); dks.put(ks); dvs.put(vs); }
    KvInt8 view(bool pooled) {
        KvInt8 q8;
        q8.k = dk.p; q8.v = dv.p; q8.ks = dks.p; q8.vs = dvs.p;
        q8.cs = pooled ? stride : 0;
        return q8;
    }
    void copy_rows(const Int8Cache& source, int first) {
        for (int c = 0; c < capacity; ++c) {
            std::copy_n(source.k.begin() + (size_t)(c + first) * source.stride, KV, k.begin() + (size_t)c * stride);
            std::copy_n(source.v.begin() + (size_t)(c + first) * source.stride, KV, v.begin() + (size_t)c * stride);
            const int ss = source.ks.size() / source.capacity, ds = ks.size() / capacity;
            std::copy_n(source.ks.begin() + (size_t)(c + first) * ss, NK * 4, ks.begin() + (size_t)c * ds);
            std::copy_n(source.vs.begin() + (size_t)(c + first) * ss, NK * 4, vs.begin() + (size_t)c * ds);
        }
        upload();
    }
};
void int8_conversion() {
    constexpr int cells = 7936;
    Int8Cache cache(cells, 0);
    for (int c = 0; c < cells; ++c) {
        for (int h = 0; h < NK; ++h) {
            const uint16_t scale = (uint16_t)(c * NK + h);
            for (int g = 0; g < 4; ++g) {
                cache.ks[(c * NK + h) * 4 + g] = scale;
                cache.vs[(c * NK + h) * 4 + g] = scale | 0x8000;
            }
            for (int d = 0; d < D; ++d) {
                const size_t i = ((size_t)c * NK + h) * D + d;
                cache.k[i] = (int8_t)(d - 128);
                cache.v[i] = (int8_t)(d ^ 0xa5);
                cache.half_k[i] = half_bits((float)(double(cache.k[i]) * half_value(scale)));
                cache.half_v[i] = half_bits((float)(double(cache.v[i]) * half_value(scale | 0x8000)));
            }
        }
    }
    cache.upload();
    DeviceBuffer<float> q(Width), out(Width), workspace(gqa_prompt_workspace_floats(1, NH, NK, cells, 3));
    // Inspect the unpacked cache; large finite scales can overflow the half product.
    q.put(std::vector<float>(Width, 0));
    gqa_prompt_attn(q.p, nullptr, nullptr, NH, NK, cells - 1, 1, out.p, nullptr, cache.view(false), workspace.p, workspace.count);
    const auto raw = workspace.get();
    std::vector<uint16_t> unpacked(raw.size() * 2);
    std::memcpy(unpacked.data(), raw.data(), raw.size() * sizeof(float));
    if (!std::equal(cache.half_k.begin(), cache.half_k.end(), unpacked.begin()) ||
        !std::equal(cache.half_v.begin(), cache.half_v.end(), unpacked.begin() + cache.half_k.size())) ++failures;
    std::printf("int8_conversion finite_signed_scales=63488 codes=256 values=16252928 CPU_half_bits failures=%d\n", failures);
}
void int8_attention() {
    Error prompt, decode;
    for (int capacity : {1024, 32768}) {
        constexpr int rows = 259;
        Int8Cache plain(capacity, 0), pooled(capacity, KV + 64);
        pooled.copy_rows(plain, 0);
        const int split = capacity - 131;
        Int8Cache far(capacity - split, KV + 128);
        far.copy_rows(plain, split);
        DeviceBuffer<uint16_t> dk(plain.half_k.size()), dv(plain.half_v.size());
        dk.put(plain.half_k); dv.put(plain.half_v);
        std::mt19937 rng(719);
        std::vector<float> q((size_t)rows * Width);
        std::vector<uint16_t> qb(q.size());
        for (size_t i = 0; i < q.size(); ++i) {
            qb[i] = bf16_from_f32((int(rng() % 2049) - 1024) / 1024.0f);
            q[i] = f32_from_bf16(qb[i]);
        }
        DeviceBuffer<float> dq(q.size()), out(q.size()), scratch(gqa_decode_scratch_floats(capacity, 17, NH));
        DeviceBuffer<float> workspace(gqa_prompt_workspace_floats(rows, NH, NK, capacity, 3));
        DeviceBuffer<uint16_t> dqb(q.size()), outb(q.size());
        dq.put(q); dqb.put(qb);
        const int position = capacity - rows;
        gqa_prompt_attn(dq.p, dk.p, dv.p, NH, NK, position, rows, out.p, nullptr);
        const auto expected = out.get();
        for (int t : {0, rows - 1}) {
            const auto cpu = reference(q.data() + (size_t)t * Width, plain.half_k, plain.half_v, position + t + 1);
            for (int i = 0; i < Width; ++i) prompt.add(expected[(size_t)t * Width + i], cpu[i], 5e-3);
        }
        for (int n : {1, 7, 8, 17, rows}) {
            for (int layout = 0; layout < 3; ++layout) {
                KvInt8 cache = layout == 0 ? plain.view(false) : pooled.view(true);
                KvFar split_cache;
                if (layout == 2) { split_cache.at = split; split_cache.q8 = far.view(true); }
                gqa_prompt_attn(dq.p, nullptr, nullptr, NH, NK, position, n, out.p, nullptr, cache, workspace.p, workspace.count, split_cache);
                const auto got = out.get();
                if (std::memcmp(expected.data(), got.data(), (size_t)n * Width * sizeof(float))) ++failures;
                gqa_prompt_attn_bf16(dqb.p, NH, NK, position, n, outb.p, nullptr, cache, workspace.p, workspace.count, split_cache);
                const auto gotb = outb.get();
                for (size_t i = 0; i < (size_t)n * Width; ++i)
                    if (gotb[i] != bf16_from_f32(expected[i])) ++failures;
            }
        }
        for (int t : {0, 7, 8, 16, rows - 1}) {
            gqa_prompt_attn(dq.p + (size_t)t * Width, nullptr, nullptr, NH, NK, position + t, 1, out.p, nullptr,
                            pooled.view(true), workspace.p, workspace.count);
            const auto got = out.get();
            if (std::memcmp(expected.data() + (size_t)t * Width, got.data(), Width * sizeof(float))) ++failures;
        }
        for (int p : {0, 31, 32, capacity - 17}) {
            gqa_decode_attn(dq.p, dk.p, dv.p, NH, NK, p, 17, scratch.p, capacity, out.p, nullptr);
            const auto baseline = out.get();
            for (int n : {1, 2, 8, 17}) {
                for (int layout = 0; layout < 3; ++layout) {
                    KvInt8 cache = layout == 0 ? plain.view(false) : pooled.view(true);
                    KvFar split_cache;
                    if (layout == 2) { split_cache.at = split; split_cache.q8 = far.view(true); }
                    gqa_decode_attn(dq.p, nullptr, nullptr, NH, NK, p, n, scratch.p, capacity, out.p, nullptr,
                                    nullptr, cache, nullptr, nullptr, split_cache);
                    const auto got = out.get();
                    if (std::memcmp(baseline.data(), got.data(), (size_t)n * Width * sizeof(float))) ++failures;
                }
            }
            const auto cpu = reference(q.data(), plain.half_k, plain.half_v, p + 1);
            for (int i = 0; i < Width; ++i) decode.add(baseline[i], cpu[i], 1e-3);
        }
        cudaStream_t stream;
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        gqa_prompt_attn(dq.p, nullptr, nullptr, NH, NK, position, rows, out.p, stream, pooled.view(true), workspace.p, workspace.count);
        cuda_check(cudaStreamEndCapture(stream, &graph));
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        cuda_check(cudaGraphLaunch(executable, stream));
        cuda_check(cudaStreamSynchronize(stream));
        const auto captured = out.get();
        if (std::memcmp(expected.data(), captured.data(), q.size() * sizeof(float))) ++failures;
        cuda_check(cudaGraphExecDestroy(executable)); cuda_check(cudaGraphDestroy(graph));
        DeviceBuffer<int32_t> device_position(1);
        device_position.put({31});
        KvFar split_cache;
        split_cache.at = split; split_cache.q8 = far.view(true);
        cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        gqa_decode_attn(dq.p, nullptr, nullptr, NH, NK, 0, 2, scratch.p, capacity, out.p, stream,
                        device_position.p, pooled.view(true), nullptr, nullptr, split_cache);
        cuda_check(cudaStreamEndCapture(stream, &graph));
        cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
        for (int p : {31, capacity - 2}) {
            gqa_decode_attn(dq.p, dk.p, dv.p, NH, NK, p, 2, scratch.p, capacity, out.p, nullptr);
            const auto baseline = out.get();
            device_position.put({p});
            cuda_check(cudaGraphLaunch(executable, stream));
            cuda_check(cudaStreamSynchronize(stream));
            const auto got = out.get();
            if (std::memcmp(baseline.data(), got.data(), 2 * Width * sizeof(float))) ++failures;
        }
        cuda_check(cudaGraphExecDestroy(executable)); cuda_check(cudaGraphDestroy(graph)); cuda_check(cudaStreamDestroy(stream));
        std::printf("int8 capacity=%d rows=%d equivalent_fp16 failures=%d\n", capacity, rows, failures);
    }
    prompt.print("int8_prompt_cpu");
    decode.print("int8_decode_cpu");
}
void bench() {
    constexpr int capacity = 8192;
    Fixture f;
    std::vector<uint16_t> host((size_t)capacity * KV * 2);
    for (size_t i = 0; i < host.size(); ++i)
        host[i] = f.k[i % f.k.size()];
    DeviceBuffer<uint16_t> k(host.size()), v(host.size());
    k.put(host);
    v.put(host);
    DeviceBuffer<float> scratch(gqa_decode_scratch_floats(capacity, Rows, NH));
    cudaEvent_t begin, end;
    cuda_check(cudaEventCreate(&begin));
    cuda_check(cudaEventCreate(&end));
    for (int prompt = 0; prompt < 2; ++prompt) {
        const auto call = [&](int i) {
            const size_t offset = (size_t)(i & 1) * capacity * KV;
            if (prompt)
                gqa_prompt_attn(f.dq.p, k.p + offset, v.p + offset, NH, NK, capacity - Rows, Rows, f.out.p, nullptr);
            else
                gqa_decode_attn(f.dq.p, k.p + offset, v.p + offset, NH, NK, capacity - 1, 1, scratch.p, capacity,
                                f.out.p, nullptr);
        };
        call(0);
        cuda_check(cudaDeviceSynchronize());
        cuda_check(cudaEventRecord(begin));
        for (int i = 0; i < 8; ++i)
            call(i);
        cuda_check(cudaEventRecord(end));
        cuda_check(cudaEventSynchronize(end));
        float ms;
        cuda_check(cudaEventElapsedTime(&ms, begin, end));
        const size_t bytes = (size_t)capacity * KV * 4 * (prompt ? 2 : 1);
        std::printf("attention mode=%s NH=24 NK=4 D=256 cells=8192 rows=%d us/call=%.3f logical_KV_GB/s=%.3f "
                    "repetitions=8 rotated_copies=2\n",
                    prompt ? "prompt" : "decode", prompt ? Rows : 1, ms * 1000 / 8, bytes * 8 / (ms * 1e6));
    }
    cuda_check(cudaEventDestroy(begin));
    cuda_check(cudaEventDestroy(end));
}
} // namespace
int main(int argc, char **argv) {
    if (!turing_device())
        return 77;
    if (argc == 2 && std::strcmp(argv[1], "--reject-incomplete-int8") == 0) {
        KvInt8 q8;
        q8.k = reinterpret_cast<int8_t *>(1);
        gqa_prompt_attn(nullptr, nullptr, nullptr, NH, NK, 0, 1, nullptr, nullptr, q8);
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        bench();
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--int8") == 0) {
        int8_conversion();
        int8_attention();
        return failures ? 1 : 0;
    }
    Fixture f;
    core(f);
    layouts(f);
    segmented(f);
    graph(f);
    boundaries(f);
    long_decode();
    wide_decode();
    long_prompt();
    std::printf("failures=%d\n", failures);
    return failures ? 1 : 0;
}
