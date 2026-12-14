#include "basalt/ggml/ggml.h"
#include "basalt/prefill/moe_mmq.hpp"
#include "device.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>

namespace mmq = basalt::prefill::mmq;

double product_us(mmq::Context &context, const mmq::Product &p, cudaStream_t stream) {
    cudaEvent_t start, stop;
    cuda_check(cudaEventCreate(&start));
    cuda_check(cudaEventCreate(&stop));
    cuda_check(cudaEventRecord(start, stream));
    for (int i = 0; i < 10; ++i)
        context.run(p, stream);
    cuda_check(cudaEventRecord(stop, stream));
    cuda_check(cudaEventSynchronize(stop));
    float ms;
    cuda_check(cudaEventElapsedTime(&ms, start, stop));
    cuda_check(cudaEventDestroy(start));
    cuda_check(cudaEventDestroy(stop));
    return ms * 100;
}

float half_at(const uint8_t *p) {
    uint16_t bits;
    std::memcpy(&bits, p, 2);
    return ggml_fp16_to_fp32(bits);
}

double q4_rounded_reference(const uint8_t *w, const uint8_t *q, int rows, int row, int columns) {
    double sum = 0;
    for (int k = 0; k < columns; k += 32) {
        const uint8_t *wb = w + (k / 256) * 144;
        const uint8_t *scales = wb + 4;
        const int group = (k % 256) / 32;
        const int sc = group < 4 ? scales[group] & 63 : (scales[group + 4] & 15) | ((scales[group - 4] >> 6) << 4);
        const int mn = group < 4 ? scales[group + 4] & 63 : (scales[group + 4] >> 4) | ((scales[group] >> 6) << 4);
        const float d = ggml_fp16_to_fp32(ggml_fp32_to_fp16(half_at(wb) * sc));
        const float m = ggml_fp16_to_fp32(ggml_fp32_to_fp16(-half_at(wb + 2) * mn));
        const uint8_t *qb = q + (size_t((k / 128) * rows) + row) * 144;
        const float dy = half_at(qb + 4 * ((k % 128) / 32));
        const float sy = half_at(qb + 4 * ((k % 128) / 32) + 2);
        int dot = 0;
        for (int j = 0; j < 32; ++j) {
            const int code = (wb[16 + (group / 2) * 32 + j] >> (4 * (group % 2))) & 15;
            dot += code * int(static_cast<int8_t>(qb[16 + k % 128 + j]));
        }
        sum += double(d) * dy * dot + double(m) * sy;
    }
    return sum;
}

bool check(ggml_type type, int outputs, int columns) {
    constexpr int rows = 17;
    const auto *traits = ggml_get_type_traits(type);
    const size_t row_bytes = ggml_row_size(type, columns);
    const std::vector<int> sampled = {0, 1, 7, 127, 128, 255, 256, outputs / 2, outputs - 1};
    std::vector<uint8_t> weights(row_bytes * outputs);
    std::vector<float> sample_weights(sampled.size() * columns), weight_row(columns), x(rows * columns);
    std::mt19937 rng(173 + int(type));
    std::normal_distribution<float> normal(0, 0.1f);
    for (int i = 0; i < outputs; ++i) {
        for (auto &v : weight_row)
            v = normal(rng);
        traits->from_float_ref(weight_row.data(), weights.data() + i * row_bytes, columns);
        for (size_t s = 0; s < sampled.size(); ++s)
            if (sampled[s] == i)
                traits->to_float(weights.data() + i * row_bytes, sample_weights.data() + s * columns, columns);
    }
    for (auto &v : x)
        v = normal(rng) * 10;
    std::fill(x.begin() + columns, x.begin() + 2 * columns, 0.0f);
    DeviceBuffer<uint8_t> dw(weights.size() + mmq::read_past_bytes(type, columns));
    DeviceBuffer<float> dx(x.size()), dst(rows * (outputs + 13));
    DeviceBuffer<uint8_t> q(mmq::q8_bytes(rows, columns));
    DeviceBuffer<int32_t> bounds(2), ids(rows);
    cuda_check(cudaMemset(dw.p, 0, dw.count));
    dw.put(weights);
    dx.put(x);
    std::vector<int32_t> id(rows);
    for (int i = 0; i < rows; ++i)
        id[i] = rows - 1 - i;
    ids.put(id);
    bounds.put({0, rows});
    cuda_check(cudaDeviceSynchronize());
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    mmq::load(type, outputs);
    mmq::Context context;
    mmq::Product p;
    p.w = dw.p;
    p.type = type;
    p.w_rows = outputs;
    p.w_cols = columns;
    p.n = 1;
    p.expert_bytes = weights.size();
    p.xq = q.p;
    p.bounds = bounds.p;
    p.ids = ids.p;
    p.total_rows = rows;
    p.max_rows = rows;
    p.dst = dst.p;
    p.ld_dst = outputs + 13;
    mmq::quantize(dx.p, nullptr, q.p, type, columns, columns, rows, stream);
    cuda_check(cudaMemsetAsync(dst.p, 0xff, dst.count * sizeof(float), stream));
    context.run(p, stream);
    cuda_check(cudaStreamSynchronize(stream));
    const auto full = dst.get();
    const auto packed = q.get();
    double e2 = 0, q2 = 0, rounded2 = 0, ref2 = 0, max_abs = 0, max_packed = 0, max_rounded = 0;
    for (int r = 0; r < rows; ++r)
        for (size_t s = 0; s < sampled.size(); ++s) {
            double ref = 0, packed_ref = 0;
            for (int k = 0; k < columns; ++k) {
                const double w = sample_weights[s * columns + k];
                ref += w * x[r * columns + k];
                const uint8_t *block = packed.data() + (size_t((k / 128) * rows) + r) * 144;
                float scale;
                if (type == GGML_TYPE_Q4_K) {
                    uint16_t bits;
                    std::memcpy(&bits, block + 4 * ((k % 128) / 32), 2);
                    scale = ggml_fp16_to_fp32(bits);
                } else {
                    std::memcpy(&scale, block + 4 * ((k % 128) / 32), 4);
                }
                const int code = static_cast<int8_t>(block[16 + k % 128]);
                packed_ref += w * scale * code;
            }
            const double actual = full[id[r] * (outputs + 13) + sampled[s]];
            const double e = actual - ref, qe = actual - packed_ref;
            const double rounded =
                type == GGML_TYPE_Q4_K
                    ? q4_rounded_reference(weights.data() + sampled[s] * row_bytes, packed.data(), rows, r, columns)
                    : packed_ref;
            const double re = actual - rounded;
            if (!std::isfinite(actual))
                return false;
            e2 += e * e;
            q2 += qe * qe;
            rounded2 += re * re;
            ref2 += ref * ref;
            max_abs = std::max(max_abs, std::abs(e));
            max_packed = std::max(max_packed, std::abs(qe));
            max_rounded = std::max(max_rounded, std::abs(re));
        }
    bool ok = std::sqrt(e2 / ref2) < 0.02 && std::sqrt(q2 / ref2) < 0.002 && std::sqrt(rounded2 / ref2) < 0.00001;
    bool padding = true, zero = true;
    for (int r = 0; r < rows; ++r) {
        for (int j = outputs; j < outputs + 13; ++j) {
            uint32_t bits;
            std::memcpy(&bits, &full[r * (outputs + 13) + j], 4);
            padding &= bits == 0xffffffff;
        }
        for (int j = 0; j < outputs; ++j)
            if (r == id[1])
                zero &= full[r * (outputs + 13) + j] == 0;
    }
    double prefix_max = 0, single_us = 0;
    for (int width : {1, 2, 8, 16, 33}) {
        const int active = std::min(width, rows);
        bounds.put({0, active});
        cuda_check(cudaDeviceSynchronize());
        p.max_rows = active;
        p.total_rows = active;
        mmq::quantize(dx.p, nullptr, q.p, type, columns, columns, active, stream);
        cuda_check(cudaMemsetAsync(dst.p, 0xff, dst.count * sizeof(float), stream));
        context.run(p, stream);
        cuda_check(cudaStreamSynchronize(stream));
        const auto part = dst.get();
        for (int r = 0; r < active; ++r)
            for (int j = 0; j < outputs; ++j) {
                const size_t at = size_t(id[r]) * (outputs + 13) + j;
                const double err = std::abs(double(part[at]) - full[at]);
                prefix_max = std::max(prefix_max, err);
                ok &= std::isfinite(part[at]) && std::memcmp(&part[at], &full[at], sizeof(float)) == 0;
            }
        if (active == 1)
            single_us = product_us(context, p, stream);
    }
    bounds.put({0, rows});
    cuda_check(cudaDeviceSynchronize());
    p.max_rows = rows;
    p.total_rows = rows;
    auto moved = x;
    std::copy(x.begin(), x.begin() + columns, moved.begin() + (rows - 1) * columns);
    dx.put(moved);
    cuda_check(cudaDeviceSynchronize());
    mmq::quantize(dx.p, nullptr, q.p, type, columns, columns, rows, stream);
    context.run(p, stream);
    cuda_check(cudaStreamSynchronize(stream));
    const auto relocated = dst.get();
    double relocation_max = 0;
    for (int j = 0; j < outputs; ++j) {
        const double err =
            std::abs(double(relocated[id[rows - 1] * (outputs + 13) + j]) - full[id[0] * (outputs + 13) + j]);
        relocation_max = std::max(relocation_max, err);
        ok &= std::isfinite(relocated[id[rows - 1] * (outputs + 13) + j]) &&
              std::memcmp(&relocated[id[rows - 1] * (outputs + 13) + j], &full[id[0] * (outputs + 13) + j],
                          sizeof(float)) == 0;
    }
    dx.put(x);
    cuda_check(cudaDeviceSynchronize());
    mmq::quantize(dx.p, nullptr, q.p, type, columns, columns, rows, stream);
    cuda_check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    context.run(p, stream);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    cuda_check(cudaGraphLaunch(executable, stream));
    cuda_check(cudaStreamSynchronize(stream));
    const auto replay = dst.get();
    bool graph_same = std::memcmp(full.data(), replay.data(), full.size() * sizeof(float)) == 0;
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    const double us = product_us(context, p, stream);
    std::printf("%s %dx%d rows=%d: original rms=%.3g max_abs=%.6g packed "
                "rms=%.3g max_abs=%.6g "
                "rounded rms=%.3g max_abs=%.6g prefix_max=%.6g relocation_max=%.6g padding=%s zero=%s graph=%s "
                "T1=%.3f us %.3f logical GB/s T17=%.3f us %.3f "
                "logical TFLOP/s %s\n",
                ggml_type_name(type), outputs, columns, rows, std::sqrt(e2 / ref2), max_abs, std::sqrt(q2 / ref2),
                max_packed, std::sqrt(rounded2 / ref2), max_rounded, prefix_max, relocation_max, padding ? "yes" : "NO",
                zero ? "yes" : "NO", graph_same ? "same" : "DIFFERENT", single_us, weights.size() / single_us / 1e3, us,
                2.0 * outputs * columns * rows / us / 1e6, ok && padding && zero && graph_same ? "PASS" : "FAIL");
    cuda_check(cudaStreamDestroy(stream));
    return ok && padding && zero && graph_same;
}

int main() {
    if (!turing_device())
        return 77;
    bool ok = true;
    for (ggml_type type : {GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_NVFP4}) {
        ok = check(type, 17408, 5120) && ok;
        ok = check(type, 5120, 17408) && ok;
    }
    return ok ? 0 : 1;
}
