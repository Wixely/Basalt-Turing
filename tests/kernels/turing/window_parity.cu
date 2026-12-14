#include "basalt/kernels/window_gemm.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <random>
#include <vector>

namespace wg = basalt::kernels::wgemm;
namespace {
uint64_t output_hash = 14695981039346656037ull;
void check(cudaError_t e) {
    if (e != cudaSuccess) {
        std::printf("CUDA failure: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}
template <typename T> struct Device {
    T *p = nullptr;
    explicit Device(size_t n) { check(cudaMalloc(&p, n * sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device &) = delete;
    Device &operator=(const Device &) = delete;
    void put(const std::vector<T> &h) { check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    std::vector<T> get(size_t n) const {
        std::vector<T> h(n);
        check(cudaMemcpy(h.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
        const auto *bytes = reinterpret_cast<const uint8_t *>(h.data());
        for (size_t i = 0; i < n * sizeof(T); ++i) {
            output_hash ^= bytes[i];
            output_hash *= 1099511628211ull;
        }
        return h;
    }
};
float bf(uint16_t b) {
    return __bfloat162float(__ushort_as_bfloat16(b));
}
uint16_t bits(float f) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(f));
}
double fp8(uint8_t b) {
    __nv_fp8_e4m3 v;
    std::memcpy(&v, &b, 1);
    return (float)v;
}
struct Fixture {
    wg::Format fmt;
    int rows, K;
    std::vector<uint8_t> bytes;
    std::vector<float> x;
    std::vector<uint16_t> act;
    Fixture(wg::Format f, int r, int k, unsigned seed = 123) : fmt(f), rows(r), K(k) {
        std::mt19937 rng(seed);
        const size_t codes = (size_t)r * k;
        bytes.resize(f == wg::Format::Nvfp4  ? codes / 64 * 36
                     : f == wg::Format::Bf16 ? codes * 2
                     : f == wg::Format::Q8   ? codes / 32 * 34
                                             : codes);
        for (auto &b : bytes)
            b = (uint8_t)rng();
        if (f == wg::Format::F8) {
            for (auto &b : bytes)
                if ((b & 127) == 127)
                    b = 0;
        } else if (f == wg::Format::Nvfp4) {
            for (size_t i = codes / 2; i < bytes.size(); ++i)
                bytes[i] %= 127;
        } else if (f == wg::Format::Bf16) {
            for (size_t i = 0; i < codes; ++i) {
                const uint16_t b = bits(((int)(rng() % 513) - 256) / 256.0f);
                std::memcpy(bytes.data() + i * 2, &b, 2);
            }
        } else {
            for (size_t i = codes; i < bytes.size(); i += 2) {
                const uint16_t s = __half_as_ushort(__float2half(((int)(rng() % 255) + 1) / 1024.0f));
                std::memcpy(bytes.data() + i, &s, 2);
            }
        }
        x.resize((size_t)65 * (K + 7));
        act.resize((size_t)65 * K);
        for (int t = 0; t < 65; ++t)
            for (int j = 0; j < K; ++j) {
                const float value = ((int)(rng() % 1025) - 512) / 512.0f;
                x[(size_t)t * (K + 7) + j] = value;
                act[(size_t)t * K + j] = bits(value);
            }
    }
    double weight(int row, int k) const {
        const size_t i = (size_t)row * K + k;
        if (fmt == wg::Format::F8)
            return fp8(bytes[i]);
        if (fmt == wg::Format::Bf16) {
            uint16_t v;
            std::memcpy(&v, &bytes[i * 2], 2);
            return bf(v);
        }
        if (fmt == wg::Format::Q8) {
            uint16_t s;
            std::memcpy(&s, bytes.data() + (size_t)rows * K + (i / 32) * 2, 2);
            return bf(bits((float)(int8_t)bytes[i] * __half2float(__ushort_as_half(s))));
        }
        const int group = k / 16;
        const size_t scale = (size_t)rows * K / 2 + ((row / 128) * (K / 64) + group / 4) * 512 + (row % 32) * 16 +
                             (row % 128 / 32) * 4 + group % 4;
        const unsigned code = (bytes[i / 2] >> ((k % 2) * 4)) & 15;
        const double mag[] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
        return (code & 8 ? -mag[code & 7] : mag[code & 7]) * fp8(bytes[scale]);
    }
    double reference(int row, int t) const {
        double sum = 0;
        for (int k = 0; k < K; ++k)
            sum += weight(row, k) * bf(act[(size_t)t * K + k]);
        return sum;
    }
};
double max_abs = 0, max_rel = 0;
int failures = 0;
void close(double got, double expected, double abs = 0.02, double rel = 0.00005) {
    const double error = std::abs(got - expected);
    max_abs = std::max(max_abs, error);
    max_rel = std::max(max_rel, error / std::max(1e-12, std::abs(expected)));
    if (!std::isfinite(got) || error > abs + rel * std::abs(expected))
        ++failures;
}
void run(wg::Format fmt, int rows, int K, bool large, bool shared_rows = false) {
    Fixture f(fmt, rows, K);
    Device<uint8_t> weights(f.bytes.size());
    weights.put(f.bytes);
    Device<float> input(f.x.size());
    input.put(f.x);
    Device<uint16_t> activation(f.act.size());
    wg::pack(input.p, K + 7, K, 65, activation.p, nullptr);
    if (activation.get(f.act.size()) != f.act)
        ++failures;
    const int ld = rows + 5;
    Device<float> output((size_t)65 * ld), scales(rows);
    std::vector<float> hs(rows, 0.25f);
    scales.put(hs);
    Device<uint16_t> residual((size_t)65 * ld), packed((size_t)65 * rows);
    wg::Call c;
    c.fmt = fmt;
    c.K = K;
    c.m[0] = {weights.p, rows, scales.p, output.p, ld};
    if (fmt == wg::Format::F8)
        c.m[0].row_scales = scales.p;
    wg::Workspace ws;
    size_t partial = 99, tickets = 99;
    wg::workspace_need(c, partial, tickets);
    if (partial || tickets)
        ++failures;
    std::vector<float> single;
    const std::vector<int> widths = shared_rows ? std::vector<int>{1, 2, 3, 4}
                                 : large ? std::vector<int>{1, 4} : std::vector<int>{1, 2, 8, 16, 33, 65};
    for (int T : widths) {
        std::vector<float> sentinel((size_t)65 * ld, -1234);
        output.put(sentinel);
        wg::gemm(c, activation.p, T, ws, nullptr);
        const auto got = output.get(sentinel.size());
        if (T == 1)
            single = got;
        for (int r = 0; r < rows; ++r)
            if (got[r] != single[r])
                ++failures;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < rows; r += large ? std::max(1, rows / 17) : 1)
                close(got[(size_t)t * ld + r], f.reference(r, t) * 0.25);
            for (int r = rows; r < ld; ++r)
                if (got[(size_t)t * ld + r] != -1234)
                    ++failures;
        }
        for (size_t i = (size_t)T * ld; i < got.size(); ++i)
            if (got[i] != -1234)
                ++failures;
        if (shared_rows)
            for (int t = 0; t < T; ++t) {
                wg::gemm(c, activation.p + (size_t)t * K, 1, ws, nullptr);
                const auto one = output.get(rows);
                if (std::memcmp(one.data(), got.data() + (size_t)t * ld, (size_t)rows * sizeof(float)))
                    ++failures;
            }
        std::vector<uint16_t> moved(f.act.size(), bits(7));
        std::copy(f.act.begin(), f.act.begin() + K, moved.begin() + (size_t)(T - 1) * K);
        activation.put(moved);
        wg::gemm(c, activation.p, T, ws, nullptr);
        const auto relocated = output.get((size_t)T * ld);
        for (int r = 0; r < rows; ++r)
            if (relocated[(size_t)(T - 1) * ld + r] != single[r])
                ++failures;
        activation.put(f.act);
    }
    if (!large) {
        Fixture other(fmt, rows, K, 321);
        Device<uint8_t> second(other.bytes.size());
        second.put(other.bytes);
        Device<float> second_scale(1);
        second_scale.put(std::vector<float>{0.5f});
        c.epi = wg::Epilogue::Add;
        output.put(std::vector<float>((size_t)65 * ld, 0.5f));
        wg::gemm(c, activation.p, 2, ws, nullptr);
        auto added = output.get(2 * ld);
        for (int r = 0; r < rows; ++r)
            close(added[r], single[r] + 0.5);
        c.epi = wg::Epilogue::AddBf16;
        c.m[0].y16 = residual.p;
        residual.put(std::vector<uint16_t>((size_t)65 * ld, bits(0.5f)));
        wg::gemm(c, activation.p, 2, ws, nullptr);
        auto added16 = residual.get(2 * ld);
        for (int r = 0; r < rows; ++r)
            if (added16[r] != bits(single[r] + 0.5f))
                ++failures;
        c.epi = wg::Epilogue::SwiGLU;
        c.n = 2;
        c.m[1] = c.m[0];
        c.act_out = packed.p;
        c.m[1].w = second.p;
        c.m[1].scale = second_scale.p;
        c.m[1].row_scales = nullptr;
        wg::gemm(c, activation.p, 2, ws, nullptr);
        auto sw = output.get(2 * ld);
        auto sw16 = packed.get(2 * rows);
        for (int r = 0; r < rows; ++r) {
            double up = 0;
            for (int k = 0; k < K; ++k)
                up += other.weight(r, k) * bf(f.act[k]);
            const double a = single[r];
            close(sw[r], a / (1 + std::exp(-a)) * up * 0.5, 0.1, 0.0001);
            if (sw16[r] != bits(sw[r]))
                ++failures;
        }
        c.epi = wg::Epilogue::Store;
        c.act_out = nullptr;
        c.m[1].y = output.p + (size_t)32 * ld;
        wg::gemm(c, activation.p, 2, ws, nullptr);
        auto multi = output.get((size_t)34 * ld);
        for (int r = 0; r < rows; ++r) {
            double ref = 0;
            for (int k = 0; k < K; ++k)
                ref += other.weight(r, k) * bf(f.act[k]);
            close(multi[(size_t)32 * ld + r], ref * 0.5);
        }
    }
    std::printf("format=%d rows=%d K=%d cumulative_failures=%d\n", (int)fmt, rows, K, failures);
}
void norm_test() {
    constexpr int K = 5120, T = 2;
    std::vector<float> x(K * T), w(K);
    std::vector<uint16_t> xb(K * T);
    for (int i = 0; i < K * T; ++i) {
        x[i] = (i % 71 - 35) / 32.0f;
        xb[i] = bits(x[i]);
    }
    for (int i = 0; i < K; ++i)
        w[i] = 0.5f + (i % 13) / 16.0f;
    Device<float> dx(x.size()), dw(w.size()), xn(x.size());
    dx.put(x);
    dw.put(w);
    Device<uint16_t> dxb(xb.size()), act(xb.size());
    dxb.put(xb);
    for (int bf16 = 0; bf16 < 2; ++bf16) {
        if (bf16)
            wg::norm_pack(dxb.p, dw.p, 1e-6f, K, T, act.p, xn.p, nullptr);
        else
            wg::norm_pack(dx.p, dw.p, 1e-6f, K, T, act.p, xn.p, nullptr);
        auto got = xn.get(x.size());
        auto packed = act.get(x.size());
        for (int t = 0; t < T; ++t) {
            double ss = 0;
            for (int k = 0; k < K; ++k) {
                double v = bf16 ? bf(xb[t * K + k]) : x[t * K + k];
                ss += v * v;
            }
            for (int k = 0; k < K; ++k) {
                const int i = t * K + k;
                close(got[i], (bf16 ? bf(xb[i]) : x[i]) / std::sqrt(ss / K + 1e-6) * w[k], 1e-6, 1e-6);
                if (packed[i] != bits(got[i]))
                    ++failures;
            }
        }
    }
}
void planes_test() {
    constexpr int rows = 3, K = 64, n = rows * K / 32;
    std::vector<uint8_t> blocks(n * 34), expected(n * 34);
    for (size_t i = 0; i < blocks.size(); ++i)
        blocks[i] = (uint8_t)(i * 17);
    for (int b = 0; b < n; ++b) {
        std::copy_n(blocks.begin() + b * 34 + 2, 32, expected.begin() + b * 32);
        std::copy_n(blocks.begin() + b * 34, 2, expected.begin() + n * 32 + b * 2);
    }
    Device<uint8_t> source(blocks.size()), dest(blocks.size());
    source.put(blocks);
    wg::q8_planes(source.p, rows, K, dest.p, nullptr);
    if (dest.get(blocks.size()) != expected)
        ++failures;
}
void fp8_alignment_test(int T) {
    constexpr int rows = 37, K = 136;
    Fixture f(wg::Format::F8, rows, K);
    Device<uint8_t> weights(f.bytes.size()), shifted_weights(f.bytes.size() + 1);
    Device<uint16_t> act(f.act.size()), shifted_act(f.act.size() + 1);
    weights.put(f.bytes);
    act.put(f.act);
    std::vector<uint8_t> wp(f.bytes.size() + 1);
    std::vector<uint16_t> ap(f.act.size() + 1);
    std::copy(f.bytes.begin(), f.bytes.end(), wp.begin() + 1);
    std::copy(f.act.begin(), f.act.end(), ap.begin() + 1);
    shifted_weights.put(wp);
    shifted_act.put(ap);
    Device<float> output((size_t)T * rows);
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = K;
    c.m[0] = {weights.p, rows, nullptr, output.p, rows};
    wg::gemm(c, act.p, T, {}, nullptr);
    const auto reference = output.get((size_t)T * rows);
    for (int t = 0; t < T; ++t)
        for (int row = 0; row < rows; ++row)
            close(reference[(size_t)t * rows + row], f.reference(row, t));
    for (int w = 0; w < 2; ++w) {
        for (int a = 0; a < 2; ++a) {
            c.m[0].w = w ? shifted_weights.p + 1 : weights.p;
            wg::gemm(c, a ? shifted_act.p + 1 : act.p, T, {}, nullptr);
            const auto result = output.get((size_t)T * rows);
            if (std::memcmp(reference.data(), result.data(), result.size() * sizeof(float)) != 0)
                ++failures;
        }
    }
}

void leading_rows_test(wg::Format fmt) {
    Fixture f(fmt, 256, 128);
    Device<uint8_t> weights(f.bytes.size());
    weights.put(f.bytes);
    Device<uint16_t> act(f.act.size());
    act.put(f.act);
    Device<float> output(128), scales(256);
    std::vector<float> hs(256);
    for (int i = 0; i < 256; ++i)
        hs[i] = (i + 1) / 512.0f;
    scales.put(hs);
    wg::Call c;
    c.fmt = fmt;
    c.K = 128;
    c.m[0] = {weights.p, 128, nullptr, output.p, 128};
    c.m[0].scales = weights.p + (fmt == wg::Format::Q8 ? 256 * 128 : 256 * 128 / 2);
    if (fmt == wg::Format::F8)
        c.m[0].row_scales = scales.p;
    wg::gemm(c, act.p, 1, {}, nullptr);
    auto got = output.get(128);
    for (int r = 0; r < 128; ++r)
        close(got[r], f.reference(r, 0) * (fmt == wg::Format::F8 ? hs[r] : 1));
}
void nvfp4_encodings_test() {
    constexpr int rows = 256, K = 64;
    Fixture f(wg::Format::Nvfp4, rows, K);
    for (int r = 0; r < rows; ++r)
        for (int g = 0; g < K / 16; ++g)
            f.bytes[rows * K / 2 + (r / 128) * 512 + (r & 31) * 16 + ((r & 127) >> 5) * 4 + g] =
                (uint8_t)r;
    Device<uint8_t> weights(f.bytes.size());
    Device<uint16_t> act(K);
    std::vector<uint16_t> input(K, bits(0));
    input[0] = bits(1);
    act.put(input);
    Device<float> output(rows);
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = K;
    c.m[0] = {weights.p, rows, nullptr, output.p, rows};
    for (unsigned q = 0; q < 16; ++q) {
        std::fill_n(f.bytes.begin(), rows * K / 2, (uint8_t)(q | (q << 4)));
        weights.put(f.bytes);
        wg::gemm(c, act.p, 1, {}, nullptr);
        const auto got = output.get(rows);
        for (int r = 0; r < rows; ++r) {
            const double expected = f.weight(r, 0);
            if (std::isnan(expected)) {
                if (!std::isnan(got[r]))
                    ++failures;
            } else {
                close(got[r], expected, 0, 0);
            }
        }
    }
}
void nvfp4_swiglu_test() {
    constexpr int rows = 17408, K = 5120, width = 65, ld = rows + 5;
    Fixture gate(wg::Format::Nvfp4, rows, K), up(wg::Format::Nvfp4, rows, K, 321);
    Device<uint8_t> gw(gate.bytes.size()), uw(up.bytes.size());
    gw.put(gate.bytes);
    uw.put(up.bytes);
    Device<uint16_t> act(gate.act.size()), packed((size_t)width * rows);
    act.put(gate.act);
    Device<float> output((size_t)width * ld), scales(2);
    scales.put(std::vector<float>{1.0f / 1024, 1.0f / 2048});
    wg::Call c;
    c.fmt = wg::Format::Nvfp4;
    c.K = K;
    c.n = 2;
    c.epi = wg::Epilogue::SwiGLU;
    c.m[0] = {gw.p, rows, scales.p, output.p, ld};
    c.m[1] = {uw.p, rows, scales.p + 1, nullptr, ld};
    c.act_out = packed.p;
    std::vector<float> single;
    std::vector<uint16_t> single16;
    for (int T : {1, 4, 16, width}) {
        output.put(std::vector<float>((size_t)width * ld, -1234));
        packed.put(std::vector<uint16_t>((size_t)width * rows, bits(-7)));
        wg::gemm(c, act.p, T, {}, nullptr);
        const auto got = output.get((size_t)width * ld);
        const auto got16 = packed.get((size_t)width * rows);
        if (T == 1) {
            single = got;
            single16 = got16;
        }
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < rows; ++r) {
                if (got16[(size_t)t * rows + r] != bits(got[(size_t)t * ld + r]))
                    ++failures;
                if (t == 0 && (got[r] != single[r] || got16[r] != single16[r]))
                    ++failures;
            }
            for (int r = 0; r < rows; r += rows / 17) {
                const double a = gate.reference(r, t) / 1024;
                double b = 0;
                for (int k = 0; k < K; ++k)
                    b += up.weight(r, k) * bf(gate.act[(size_t)t * K + k]);
                close(got[(size_t)t * ld + r], a / (1 + std::exp(-a)) * (b / 2048), 0.0001, 0.0001);
            }
            for (int r = rows; r < ld; ++r)
                if (got[(size_t)t * ld + r] != -1234)
                    ++failures;
        }
        for (size_t i = (size_t)T * ld; i < got.size(); ++i)
            if (got[i] != -1234)
                ++failures;
        for (size_t i = (size_t)T * rows; i < got16.size(); ++i)
            if (got16[i] != bits(-7))
                ++failures;
        std::vector<uint16_t> moved(gate.act.size(), bits(7));
        std::copy_n(gate.act.begin(), K, moved.begin() + (size_t)(T - 1) * K);
        act.put(moved);
        wg::gemm(c, act.p, T, {}, nullptr);
        const auto relocated = output.get((size_t)T * ld);
        const auto relocated16 = packed.get((size_t)T * rows);
        for (int r = 0; r < rows; ++r)
            if (relocated[(size_t)(T - 1) * ld + r] != single[r] ||
                relocated16[(size_t)(T - 1) * rows + r] != single16[r])
                ++failures;
        act.put(gate.act);
    }
}
void fp8_encodings_test() {
    constexpr int rows = 256, K = 64;
    std::vector<uint8_t> codes(rows * K);
    for (int r = 0; r < rows; ++r)
        std::fill_n(codes.begin() + r * K, K, (uint8_t)r);
    Device<uint8_t> weights(codes.size());
    weights.put(codes);
    Device<uint16_t> act(K);
    std::vector<uint16_t> input(K, bits(0));
    input[0] = bits(1);
    act.put(input);
    Device<float> output(rows);
    wg::Call c;
    c.fmt = wg::Format::F8;
    c.K = K;
    c.m[0] = {weights.p, rows, nullptr, output.p, rows};
    wg::gemm(c, act.p, 1, {}, nullptr);
    const auto got = output.get(rows);
    for (int r = 0; r < rows; ++r) {
        const double expected = fp8((uint8_t)r);
        if (std::isnan(expected)) {
            if (!std::isnan(got[r]))
                ++failures;
        } else {
            close(got[r], expected, 0, 0);
        }
    }
}
void bench(wg::Format format, int rows, int K, wg::Epilogue epilogue = wg::Epilogue::Store) {
    Fixture f(format, rows, K);
    const int matrices = epilogue == wg::Epilogue::SwiGLU ? 2 : 1;
    Device<uint8_t> weights(f.bytes.size() * matrices * 2);
    for (int i = 0; i < matrices * 2; ++i)
        check(cudaMemcpy(weights.p + i * f.bytes.size(), f.bytes.data(), f.bytes.size(), cudaMemcpyHostToDevice));
    Device<uint16_t> act(f.act.size());
    act.put(f.act);
    Device<float> output(f.rows);
    Device<uint16_t> output16(f.rows);
    check(cudaMemset(output16.p, 0, (size_t)f.rows * sizeof(uint16_t)));
    wg::Call c;
    c.fmt = f.fmt;
    c.K = f.K;
    c.m[0] = {weights.p, f.rows, nullptr, output.p, f.rows};
    c.epi = epilogue;
    if (epilogue == wg::Epilogue::SwiGLU) {
        c.n = 2;
        c.m[1] = {weights.p + f.bytes.size(), f.rows, nullptr, nullptr, f.rows};
        c.m[0].y = nullptr;
        c.act_out = output16.p;
    } else if (epilogue == wg::Epilogue::AddBf16) {
        c.m[0].y = nullptr;
        c.m[0].y16 = output16.p;
    }
    wg::gemm(c, act.p, 1, {}, nullptr);
    check(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    check(cudaEventRecord(start));
    for (int i = 0; i < 8; ++i) {
        c.m[0].w = weights.p + (i % 2) * matrices * f.bytes.size();
        if (matrices == 2)
            c.m[1].w = c.m[0].w + f.bytes.size();
        wg::gemm(c, act.p, 1, {}, nullptr);
    }
    check(cudaEventRecord(stop));
    check(cudaEventSynchronize(stop));
    float ms;
    check(cudaEventElapsedTime(&ms, start, stop));
    std::printf("format=%d %dx%d T=1 us/call=%.3f weight_GB/s=%.3f repetitions=8 rotated_copies=2 epilogue=%d\n",
                (int)format, rows, K, ms * 1000 / 8,
                f.bytes.size() * matrices * 8 / (ms * 1e6), (int)epilogue);
    cudaEventDestroy(start);
    cudaEventDestroy(stop);
}
} // namespace
int main(int argc, char **argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    cudaDeviceProp p{};
    check(cudaGetDeviceProperties(&p, 0));
    if (p.major != 7 || p.minor != 5) {
        std::printf("requires sm_75\n");
        return 77;
    }
    std::printf("device=%s capability=%d.%d\n", p.name, p.major, p.minor);
    if (argc == 2 && std::strcmp(argv[1], "--nv4-fused") == 0) {
        nvfp4_swiglu_test();
        if (output_hash != 0x49f2460f4b42f355ull)
            ++failures;
        std::printf("NVFP4 SwiGLU max_abs=%.9g max_rel=%.9g output_hash=%016llx failures=%d\n",
                    max_abs, max_rel, (unsigned long long)output_hash, failures);
        return failures ? 1 : 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--f8") == 0) {
        fp8_encodings_test();
        if (output_hash != 0x90d24e2fdaa88bcdull)
            ++failures;
        std::printf("FP8 encodings=256 output_hash=%016llx failures=%d\n",
                    (unsigned long long)output_hash, failures);
        output_hash = 14695981039346656037ull;
        run(wg::Format::F8, 248320, 5120, true);
        if (output_hash != 0x30815f4a8d686e73ull)
            ++failures;
        std::printf("FP8 head max_abs=%.9g max_rel=%.9g output_hash=%016llx failures=%d\n",
                    max_abs, max_rel, (unsigned long long)output_hash, failures);
        fp8_alignment_test(3);
        run(wg::Format::F8, 35, 129, false);
        run(wg::Format::F8, 64, 194, false);
        run(wg::Format::F8, 248320, 5120, true, true);
        if (output_hash != 0x056cfb02c4b5b03dull)
            ++failures;
        std::printf("FP8 shared rows max_abs=%.9g max_rel=%.9g output_hash=%016llx failures=%d\n",
                    max_abs, max_rel, (unsigned long long)output_hash, failures);
        return failures ? 1 : 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench-f8") == 0) {
        bench(wg::Format::F8, 17408, 5120);
        bench(wg::Format::F8, 5120, 17408);
        bench(wg::Format::F8, 248320, 5120);
        return 0;
    }
    if (argc == 2 && std::strcmp(argv[1], "--bench") == 0) {
        for (auto format : {wg::Format::Nvfp4, wg::Format::F8}) {
            bench(format, 17408, 5120);
            bench(format, 5120, 17408);
        }
        for (auto format : {wg::Format::Bf16, wg::Format::Q8})
            bench(format, 17408, 5120);
        bench(wg::Format::Nvfp4, 17408, 5120, wg::Epilogue::SwiGLU);
        bench(wg::Format::Nvfp4, 5120, 17408, wg::Epilogue::AddBf16);
        return 0;
    }
    for (auto fmt : {wg::Format::Nvfp4, wg::Format::F8, wg::Format::Bf16, wg::Format::Q8}) {
        run(fmt, 128, 128, false);
        run(fmt, 128, 192, false);
    }
    run(wg::Format::Nvfp4, 17408, 5120, true);
    run(wg::Format::Nvfp4, 5120, 17408, true);
    run(wg::Format::F8, 1024, 5120, true);
    norm_test();
    planes_test();
    for (auto fmt : {wg::Format::Nvfp4, wg::Format::F8, wg::Format::Q8})
        leading_rows_test(fmt);
    check(cudaDeviceSynchronize());
    if (output_hash != 0x3c70470cdc00bad5ull)
        ++failures;
    std::printf("CPU double reference max_abs=%.9g max_rel=%.9g failures=%d\n", max_abs, max_rel, failures);
    std::printf("output_hash=%016llx\n", (unsigned long long)output_hash);
    output_hash = 14695981039346656037ull;
    nvfp4_encodings_test();
    if (output_hash != 0x5a315e3288b889a5ull)
        ++failures;
    std::printf("NVFP4 encoding_pairs=4096 output_hash=%016llx failures=%d\n",
                (unsigned long long)output_hash, failures);
    for (int T : {2, 3, 4})
        fp8_alignment_test(T);
    run(wg::Format::F8, 35, 129, false);
    run(wg::Format::F8, 64, 194, false);
    run(wg::Format::F8, 35, 129, false, true);
    run(wg::Format::F8, 64, 194, false, true);
    return failures ? 1 : 0;
}
