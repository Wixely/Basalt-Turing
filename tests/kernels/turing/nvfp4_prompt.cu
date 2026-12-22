#include "compact_fixture.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/prefill/nvfp4_prompt.hpp"
#include "device.hpp"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace mmq = basalt::prefill::mmq;
namespace nvfp4 = basalt::prefill::nvfp4;

template<class F> double timed(F body, cudaStream_t stream) {
    cudaEvent_t a, b;
    cuda_check(cudaEventCreate(&a)); cuda_check(cudaEventCreate(&b));
    for (int i = 0; i < 10; ++i) body();
    cuda_check(cudaEventRecord(a, stream));
    for (int i = 0; i < 10; ++i) body();
    cuda_check(cudaEventRecord(b, stream)); cuda_check(cudaEventSynchronize(b));
    float ms; cuda_check(cudaEventElapsedTime(&ms, a, b));
    cuda_check(cudaEventDestroy(a)); cuda_check(cudaEventDestroy(b));
    return ms * 100;
}

bool check(int outputs, int columns, int padding) {
    constexpr int capacity = 4096;
    const int ld = outputs + padding;
    std::printf("matrix=%dx%d output_stride=%d\n", outputs, columns, ld);
    const auto* traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    const size_t rb = ggml_row_size(GGML_TYPE_NVFP4, columns);
    std::vector<uint8_t> weights(rb * outputs);
    std::vector<float> wr(columns), input(size_t(capacity) * columns);
    std::mt19937 rng(173);
    std::uniform_real_distribution<float> dist(-1, 1);
    for (int j = 0; j < outputs; ++j) {
        for (auto& v : wr) v = dist(rng) * .1f;
        traits->from_float_ref(wr.data(), weights.data() + j * rb, columns);
    }
    for (auto& v : input) v = dist(rng);
    std::fill(input.begin(), input.begin() + columns, 0.0f);
    DeviceBuffer<uint8_t> dw(weights.size() + mmq::read_past_bytes(GGML_TYPE_NVFP4, columns));
    DeviceBuffer<float> dx(input.size()), dy(size_t(capacity) * (ld));
    DeviceBuffer<uint8_t> dq(mmq::q8_bytes(capacity, columns));
    DeviceBuffer<int32_t> ids(capacity), bounds(2);
    cuda_check(cudaMemset(dw.p, 0, dw.count)); dw.put(weights); dx.put(input);
    std::vector<int32_t> identity(capacity);
    for (int i = 0; i < capacity; ++i) identity[i] = i;
    ids.put(identity);
    cudaStream_t stream; cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    nvfp4::Context context;
    std::string error;
    if (!context.reserve(size_t(outputs) * columns, columns, capacity, error)) {
        std::printf("reserve: %s\n", error.c_str()); return false;
    }
    mmq::Context baseline;
    std::vector<float> frozen;
    bool ok = true;
    for (int rows : {4096, 32, 128, 256, 512, 1024, 1025, 1536, 2048, 3072, 3831}) {
        bounds.put({0, rows});
        mmq::quantize(dx.p, nullptr, dq.p, GGML_TYPE_NVFP4, columns, columns, rows, stream);
        cuda_check(cudaMemsetAsync(dy.p, 0xff, dy.count * sizeof(float), stream));
        const auto run = [&] { context.product(dw.p, dq.p, dy.p, outputs, columns, rows, ld, stream); };
        run(); cuda_check(cudaStreamSynchronize(stream));
        const auto actual = dy.get(); const auto packed = dq.get();
        if (frozen.empty()) frozen = actual;
        double cpu_abs = 0, cpu_rel = 0, quant_abs = 0, quant_rel = 0, width_abs = 0;
        size_t changed = 0;
        for (int r = 0; r < rows; ++r) {
            for (int j = 0; j < outputs; ++j) {
                const size_t at = size_t(r) * (ld) + j;
                if (std::memcmp(&actual[at], &frozen[at], 4)) ++changed;
                width_abs = std::max(width_abs, std::abs(double(actual[at]) - frozen[at]));
                ok &= std::isfinite(actual[at]) && (r != 0 || actual[at] == 0);
            }
            for (int j = outputs; j < ld; ++j) {
                uint32_t bits; std::memcpy(&bits, &actual[size_t(r) * (ld) + j], 4);
                ok &= bits == 0xffffffffu;
            }
        }
        for (int r : {0, rows / 2, rows - 1}) for (int j : {0, 127, outputs - 1}) {
            float dmax = 0;
            for (int k = 0; k < columns; k += 32) {
                const auto* b = packed.data() + (size_t(k / 128) * rows + r) * 144;
                float d; std::memcpy(&d, b + (k % 128) / 8, 4); dmax = std::max(dmax, std::abs(d));
            }
            const int exponent = dmax > 0 ? std::ilogb(dmax) : 0;
            traits->to_float(weights.data() + j * rb, wr.data(), columns);
            double ref = 0, quant_ref = 0;
            for (int k = 0; k < columns; ++k) {
                const auto* b = packed.data() + (size_t(k / 128) * rows + r) * 144;
                float d; std::memcpy(&d, b + 4 * ((k % 128) / 32), 4);
                const int code = static_cast<int8_t>(b[16 + k % 128]);
                ref += double(wr[k]) * __half2float(__float2half_rn(float(code) * std::scalbn(d, -exponent)));
                quant_ref += double(wr[k]) * d * code;
            }
            ref = std::scalbn(ref, exponent);
            ok &= std::isfinite(ref) && std::isfinite(quant_ref);
            const double err = std::abs(actual[size_t(r) * (ld) + j] - ref);
            cpu_abs = std::max(cpu_abs, err); cpu_rel = std::max(cpu_rel, err / std::max(.01, std::abs(ref)));
            const double quant_err = std::abs(actual[size_t(r) * ld + j] - quant_ref);
            quant_abs = std::max(quant_abs, quant_err);
            quant_rel = std::max(quant_rel, quant_err / std::max(.01, std::abs(quant_ref)));
        }
        mmq::Product p;
        p.w = dw.p; p.type = GGML_TYPE_NVFP4; p.w_rows = outputs; p.w_cols = columns;
        p.expert_bytes = weights.size(); p.n = 1; p.xq = dq.p; p.ids = ids.p; p.bounds = bounds.p;
        p.total_rows = rows; p.max_rows = rows; p.dst = dy.p; p.ld_dst = ld;
        const double half_us = timed(run, stream);
        const double mmq_us = timed([&] { baseline.run(p, stream); }, stream);
        const auto old = dy.get();
        double old_abs = 0, old_rel = 0;
        for (int r = 0; r < rows; ++r) for (int j = 0; j < outputs; ++j) {
            const size_t at = size_t(r) * (ld) + j;
            const double err = std::abs(double(actual[at]) - old[at]);
            old_abs = std::max(old_abs, err); old_rel = std::max(old_rel, err / std::max(.01, std::abs(double(old[at]))));
        }
        std::printf("%dx%d T=%d CPU_maxabs=%.9g CPU_maxrel=%.9g quant_CPU_maxabs=%.9g quant_CPU_maxrel=%.9g MMQ_maxabs=%.9g MMQ_maxrel=%.9g width_changed=%zu width_maxabs=%.9g half_us=%.3f MMQ_us=%.3f\n",
                    outputs, columns, rows, cpu_abs, cpu_rel, quant_abs, quant_rel, old_abs, old_rel, changed, width_abs, half_us, mmq_us);
        std::fflush(stdout);
        ok &= cpu_rel < .0002 && cpu_abs < .0002 && (rows < 1024 || changed == 0);
    }
    constexpr int moved_rows = 1025;
    auto moved = input;
    std::copy(input.begin() + columns, input.begin() + 2 * columns, moved.begin() + (moved_rows - 1) * columns);
    dx.put(moved);
    mmq::quantize(dx.p, nullptr, dq.p, GGML_TYPE_NVFP4, columns, columns, moved_rows, stream);
    const auto run = [&] { context.product(dw.p, dq.p, dy.p, outputs, columns, moved_rows, ld, stream); };
    run(); cuda_check(cudaStreamSynchronize(stream));
    const auto relocated = dy.get();
    const bool same = std::memcmp(relocated.data() + size_t(moved_rows - 1) * (ld),
                                  frozen.data() + ld, outputs * sizeof(float)) == 0;
    cudaGraph_t graph; cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    run(); cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    cuda_check(cudaGraphLaunch(executable, stream)); cuda_check(cudaStreamSynchronize(stream));
    const auto replay = dy.get();
    const bool graph_same = std::memcmp(relocated.data(), replay.data(), size_t(moved_rows) * (ld) * sizeof(float)) == 0;
    cuda_check(cudaGraphExecDestroy(executable)); cuda_check(cudaGraphDestroy(graph));
    std::printf("%dx%d relocation=%s graph=%s\n", outputs, columns, same ? "same" : "DIFFERENT", graph_same ? "same" : "DIFFERENT");
    ok &= same && graph_same;
    cuda_check(cudaStreamDestroy(stream));
    return ok;
}
bool extremes(bool varied) {
    constexpr int rows = 1024, width = 128;
    std::vector<uint8_t> weights(width * width / 64 * 36), packed(rows * 144);
    for (size_t block = 0; block < weights.size() / 36; ++block) {
        for (int s = 0; s < 4; ++s) weights[block * 36 + s] = uint8_t(block * 4 + s);
        for (int j = 0; j < 32; ++j) weights[block * 36 + 4 + j] = uint8_t(j * 17);
    }
    for (int r = 0; r < rows; ++r) {
        const float d = r == 0 ? 0 : std::scalbn(.0078125f, r % 3 == 0 ? -100 : r % 3 == 1 ? 100 : 0);
        for (int s = 0; s < 4; ++s) {
            const float scale = varied ? std::scalbn(d, -s) : d;
            std::memcpy(packed.data() + r * 144 + s * 4, &scale, 4);
        }
        for (int k = 0; k < width; ++k)
            packed[r * 144 + 16 + k] = varied ? uint8_t(r + k) : uint8_t(int8_t(k % 7 - 3));
    }
    DeviceBuffer<uint8_t> w(weights.size()), q(packed.size()); DeviceBuffer<float> y(rows * width);
    w.put(weights); q.put(packed);
    nvfp4::Context context; std::string error;
    if (!context.reserve(width * width, width, rows, error)) return false;
    context.product(w.p, q.p, y.p, width, width, rows, width, nullptr);
    const auto actual = y.get();
    std::vector<float> wr(width);
    const auto* traits = ggml_get_type_traits(GGML_TYPE_NVFP4);
    bool ok = true; double max_rel = 0;
    for (int j = 0; j < width; ++j) {
        traits->to_float(weights.data() + j * 72, wr.data(), width);
        for (int r = 0; r < rows; ++r) {
            double ref = 0;
            for (int k = 0; k < width; ++k) {
                float d; std::memcpy(&d, packed.data() + r * 144 + (k / 32) * 4, 4);
                ref += double(wr[k]) * d * int8_t(packed[r * 144 + 16 + k]);
            }
            const double err = std::abs(double(actual[r * width + j]) - ref);
            const double rel = err / std::max(1e-35, std::abs(ref));
            ok &= std::isfinite(ref) && std::isfinite(actual[r * width + j]) && rel < .00001;
            max_rel = std::max(max_rel, rel);
        }
    }
    std::printf("extreme activations, %s scales: maxrel=%.9g %s\n", varied ? "varied" : "uniform", max_rel, ok ? "PASS" : "FAIL");
    return ok;
}
bool compact_mmq() {
    constexpr int O = CompactFixture::rows, K = CompactFixture::cols, T = 475;
    mmq::Context ctx;
    DeviceBuffer<float> x(T * K), y(T * O), z(T * O);
    DeviceBuffer<uint8_t> q(mmq::q8_bytes(T, K));
    DeviceBuffer<int32_t> ids(T), bounds(2);
    std::vector<int32_t> index(T);
    for (int i = 0; i < T; ++i) index[i] = i;
    ids.put(index);
    std::mt19937 rng(1701);
    std::vector<float> input(x.count);
    for (auto& v : input) v = float(int(rng() % 201) - 100) / 100;
    x.put(input);
    for (bool wide : {false, true}) {
        CompactFixture f(wide);
        DeviceBuffer<uint8_t> raw(f.blocks.size()), packed(f.packed.size());
        raw.put(f.blocks);
        packed.put(f.packed);
        for (int n : {1, 7, 16, 33, 55, 74, 80, 81, 96, 101, 112, 113, 128, 129, 160, 192, 224, 256, 257, 288,
                      320, 352, 384, 385, 416, 448, 474, T}) {
            bounds.put({0, n});
            mmq::quantize(x.p, nullptr, q.p, GGML_TYPE_NVFP4, K, K, n, nullptr);
            mmq::Product p;
            p.w = raw.p; p.type = GGML_TYPE_NVFP4; p.w_rows = O; p.w_cols = K;
            p.expert_bytes = f.blocks.size(); p.n = 1; p.xq = q.p; p.ids = ids.p; p.bounds = bounds.p;
            p.total_rows = n; p.max_rows = n; p.dst = y.p; p.ld_dst = O;
            ctx.run(p, nullptr);
            p.w = packed.p; p.nvfp4_base = f.base; p.dst = z.p;
            ctx.run(p, nullptr);
            if (std::memcmp(y.get().data(), z.get().data(), size_t(n) * O * sizeof(float))) {
                std::printf("Packed MMQ mismatch at %d tokens, scale base %d\n", n, f.base);
                return false;
            }
        }
    }
    std::puts("Packed MMQ matched both scale widths at 28 prompt lengths");
    return true;
}

bool compact_prompt() {
    constexpr int O = CompactFixture::rows, K = CompactFixture::cols, T = 64;
    for (bool wide : {false, true}) {
        CompactFixture f(wide);
        DeviceBuffer<uint8_t> w(f.blocks.size()), c(f.packed.size()), q(mmq::q8_bytes(T, K));
        w.put(f.blocks); c.put(f.packed);
        DeviceBuffer<float> x(T * K), y(T * O), z(T * O);
        x.put(std::vector<float>(x.count, .125f));
        mmq::quantize(x.p, nullptr, q.p, GGML_TYPE_NVFP4, K, K, T, nullptr);
        nvfp4::Context ctx;
        std::string err;
        if (!ctx.reserve(O * K, K, T, err)) return false;
        ctx.product(w.p, q.p, y.p, O, K, T, O, nullptr);
        ctx.product(c.p, q.p, z.p, O, K, T, O, nullptr, f.base);
        if (y.get() != z.get() || !ctx.cache({{c.p, O, K, f.base}}, err)) return false;
        ctx.product_cached(c.p, q.p, z.p, O, K, T, O, nullptr);
        if (y.get() != z.get()) return false;
    }
    return true;
}
int main() {
    if (!turing_device()) return 77;
    if (!compact_mmq() || !compact_prompt()) return 1;
    bool ok = true;
    for (int padding : {0, 16}) {
        ok = check(17408, 5120, padding) && ok;
        ok = check(5120, 17408, padding) && ok;
    }
    ok = extremes(false) && ok;
    ok = extremes(true) && ok;
    return ok ? 0 : 1;
}
