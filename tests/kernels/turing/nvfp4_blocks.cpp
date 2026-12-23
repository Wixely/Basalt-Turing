#include "compact_fixture.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/nvfp4_blocks.hpp"
#include "device.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <random>
namespace k = basalt::kernels;
bool check_norm_q8();
uint64_t matrix_hash(const std::vector<float>& values) {
    uint64_t hash = 1469598103934665603ull;
    const auto* bytes = reinterpret_cast<const unsigned char*>(values.data());
    for (size_t i = 0; i < values.size() * sizeof(float); ++i) {
        hash ^= bytes[i];
        hash *= 1099511628211ull;
    }
    return hash;
}
bool check(int O, int K) {
    constexpr int R = 9;
    auto* tr = ggml_get_type_traits(GGML_TYPE_NVFP4);
    size_t rb = ggml_row_size(GGML_TYPE_NVFP4, K);
    std::vector<unsigned char> w(rb * O);
    std::vector<int> samples = {0, 1, 7, 127, O / 2, O - 1};
    samples.erase(std::remove_if(samples.begin(), samples.end(), [=](int row) { return row >= O; }), samples.end());
    if (K == 256 && O == 4096) {
        samples.clear();
        for (int i = 0; i < O; ++i)
            samples.push_back(i);
    }
    std::vector<float> wr(K), refw(samples.size() * K), x(R * K);
    std::mt19937 rng(173);
    std::normal_distribution<float> d(0, .1f);
    for (int r = 0; r < O; ++r) {
        for (auto& v : wr)
            v = d(rng);
        if (K == 256 && O == 4096) {
            for (int b = 0; b < K / 64; ++b) {
                auto* p = w.data() + r * rb + b * 36;
                std::memset(p, r / 16, 4);
                std::memset(p + 4, (r % 16) * 17, 32);
            }
        } else
            tr->from_float_ref(wr.data(), w.data() + r * rb, K);
        for (size_t j = 0; j < samples.size(); ++j)
            if (samples[j] == r) tr->to_float(w.data() + r * rb, refw.data() + j * K, K);
    }
    for (auto& v : x)
        v = d(rng) * 10;
    std::fill(x.begin() + K, x.begin() + 2 * K, 0);
    DeviceBuffer<unsigned char> dw(w.size()), dq(R * (K / 32) * 36);
    DeviceBuffer<unsigned char> scratch(dq.count);
    DeviceBuffer<float> dx(x.size()), dy(R * O);
    dw.put(w);
    dx.put(x);
    cuda_check(cudaDeviceSynchronize());
    cudaStream_t s;
    cuda_check(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking));
    k::quantize_q8_1_rows(dx.p, R, K, dq.p, s);
    k::nvfp4b::product(dw.p, dq.p, dy.p, K, O, R, scratch.p, s);
    cuda_check(cudaStreamSynchronize(s));
    auto full = dy.get();
    std::printf("frozen_product O=%d K=%d hash=%016llx\n", O, K, (unsigned long long)matrix_hash(full));
    auto q = dq.get();
    k::iq_mmvq(40, dw.p, dq.p, dy.p, K, O, R, s);
    cuda_check(cudaStreamSynchronize(s));
    auto previous = dy.get();
    double previous_max = 0, previous_relative = 0, previous_e2 = 0, previous_ref2 = 0;
    for (size_t i = 0; i < full.size(); ++i) {
        const double error = double(full[i]) - previous[i];
        if (!std::isfinite(previous[i]) || !std::isfinite(full[i])) return false;
        previous_max = std::max(previous_max, std::abs(error));
        previous_relative =
            std::max(previous_relative, std::abs(error) / std::max(1e-6, std::abs(double(previous[i]))));
        previous_e2 += error * error;
        previous_ref2 += double(previous[i]) * previous[i];
    }
    const double previous_rms = std::sqrt(previous_e2 / std::max(1e-30, previous_ref2));
    std::printf("previous_max=%g previous_maxrel=%g previous_rms=%g\n", previous_max, previous_relative, previous_rms);
    DeviceBuffer<float> tensor_scale(1), scaled(R * O);
    DeviceBuffer<uint16_t> ref_residual(R * O), new_residual(R * O);
    std::vector<uint16_t> initial(R * O);
    for (size_t i = 0; i < initial.size(); ++i)
        initial[i] = (i % 2 ? 0xbf00 : 0x3f00);
    bool epilogue_same = true;
    constexpr float scales[] = {0.0f, 0.13f, -0.5f, 1.0f, 1.0f};
    for (int scale_case = 0; scale_case < 5; ++scale_case) {
        const float scale_value = scales[scale_case];
        const float* scale_ptr = scale_case == 4 ? nullptr : tensor_scale.p;
        tensor_scale.put({scale_value});
        dy.put(full);
        ref_residual.put(initial);
        new_residual.put(initial);
        cuda_check(cudaDeviceSynchronize());
        k::scale_values(dy.p, tensor_scale.p, (int64_t)R * O, s);
        k::nvfp4b::scaled(dw.p, dq.p, scaled.p, nullptr, scale_ptr, K, O, R, scratch.p, s);
        cuda_check(cudaStreamSynchronize(s));
        auto expected_scaled = dy.get(), actual_scaled = scaled.get();
        epilogue_same &= std::memcmp(expected_scaled.data(), actual_scaled.data(), expected_scaled.size() * 4) == 0;
        dy.put(full);
        cuda_check(cudaDeviceSynchronize());
        k::add_scaled(ref_residual.p, dy.p, tensor_scale.p, (int64_t)R * O, s);
        k::nvfp4b::scaled(dw.p, dq.p, nullptr, new_residual.p, scale_ptr, K, O, R, scratch.p, s);
        cuda_check(cudaStreamSynchronize(s));
        auto expected_residual = ref_residual.get(), actual_residual = new_residual.get();
        epilogue_same &=
            std::memcmp(expected_residual.data(), actual_residual.data(), expected_residual.size() * 2) == 0;
        for (int n : {1, 2, 3, 4, 8}) {
            new_residual.put(initial);
            cuda_check(cudaDeviceSynchronize());
            k::nvfp4b::scaled(dw.p, dq.p, scaled.p, nullptr, scale_ptr, K, O, n, scratch.p, s);
            k::nvfp4b::scaled(dw.p, dq.p, nullptr, new_residual.p, scale_ptr, K, O, n, scratch.p, s);
            cuda_check(cudaStreamSynchronize(s));
            const auto part_scaled = scaled.get();
            const auto part_residual = new_residual.get();
            epilogue_same &= std::memcmp(expected_scaled.data(), part_scaled.data(), (size_t)n * O * 4) == 0;
            epilogue_same &= std::memcmp(expected_residual.data(), part_residual.data(), (size_t)n * O * 2) == 0;
        }
    }
    std::printf("epilogue_same=%d\n", epilogue_same);
    std::vector<unsigned char> upweights(w.size());
    for (int row = 0; row < O; ++row)
        std::copy(w.begin() + (size_t)(O - 1 - row) * rb, w.begin() + (size_t)(O - row) * rb,
                  upweights.begin() + (size_t)row * rb);
    std::vector<float> ref_up(samples.size() * K);
    for (size_t j = 0; j < samples.size(); ++j)
        tr->to_float(upweights.data() + (size_t)samples[j] * rb, ref_up.data() + j * K, K);
    DeviceBuffer<unsigned char> dupweight(upweights.size());
    dupweight.put(upweights);
    DeviceBuffer<float> dup(R * O), dgate(R * O), expected_h(R * O), actual_h(R * O), upscale(1);
    dgate.put(full);
    upscale.put({0.37f});
    cuda_check(cudaDeviceSynchronize());
    k::nvfp4b::product(dupweight.p, dq.p, dup.p, K, O, R, scratch.p, s);
    cuda_check(cudaStreamSynchronize(s));
    bool swiglu_same = true;
    for (float scale_value : {0.0f, 0.13f, -0.5f, 1.0f}) {
        tensor_scale.put({scale_value});
        cuda_check(cudaDeviceSynchronize());
        k::swiglu_scaled(dgate.p, dup.p, tensor_scale.p, upscale.p, expected_h.p, R, O, O, s);
        k::nvfp4b::swiglu(dw.p, dupweight.p, dq.p, actual_h.p, tensor_scale.p, upscale.p, K, O, R, scratch.p, s);
        cuda_check(cudaStreamSynchronize(s));
        auto expected = expected_h.get(), actual = actual_h.get();
        swiglu_same &= std::memcmp(expected.data(), actual.data(), expected.size() * 4) == 0;
        for (int n : {1, 2, 3, 4, 8}) {
            k::nvfp4b::swiglu(dw.p, dupweight.p, dq.p, actual_h.p, tensor_scale.p, upscale.p, K, O, n, scratch.p, s);
            cuda_check(cudaStreamSynchronize(s));
            auto part = actual_h.get();
            swiglu_same &= std::memcmp(expected.data(), part.data(), (size_t)n * O * 4) == 0;
        }
    }
    cudaGraph_t sg;
    cudaGraphExec_t se;
    cuda_check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    k::nvfp4b::swiglu(dw.p, dupweight.p, dq.p, actual_h.p, tensor_scale.p, upscale.p, K, O, R, scratch.p, s);
    cuda_check(cudaStreamEndCapture(s, &sg));
    cuda_check(cudaGraphInstantiate(&se, sg, nullptr, nullptr, 0));
    cuda_check(cudaGraphLaunch(se, s));
    cuda_check(cudaStreamSynchronize(s));
    auto eg = expected_h.get(), ag = actual_h.get();
    std::printf("frozen_swiglu O=%d K=%d hash=%016llx\n", O, K, (unsigned long long)matrix_hash(ag));
    swiglu_same &= std::memcmp(eg.data(), ag.data(), eg.size() * 4) == 0;
    cuda_check(cudaGraphExecDestroy(se));
    cuda_check(cudaGraphDestroy(sg));
    for (float scale_value : {0.13f, -0.5f, 1.0f}) {
        tensor_scale.put({scale_value});
        ref_residual.put(initial);
        cuda_check(cudaDeviceSynchronize());
        k::nvfp4b::scaled(dw.p, dq.p, scaled.p, nullptr, tensor_scale.p, K, O, R, scratch.p, s);
        k::nvfp4b::scaled(dw.p, dq.p, nullptr, ref_residual.p, tensor_scale.p, K, O, R, scratch.p, s);
        k::nvfp4b::swiglu(dw.p, dupweight.p, dq.p, expected_h.p, tensor_scale.p, upscale.p, K, O, R, scratch.p, s);
        cuda_check(cudaStreamSynchronize(s));
        const auto whole_scaled = scaled.get();
        const auto whole_residual = ref_residual.get();
        const auto whole_h = expected_h.get();
        // Move row three through every output lane in each fused window.
        for (int n : {2, 3, 4}) {
            for (int first = 4 - n; first <= 3; ++first) {
                const auto* window = dq.p + (size_t)first * (K / 32) * 36;
                const size_t offset = (size_t)first * O;
                const size_t count = (size_t)n * O;
                new_residual.put(initial);
                cuda_check(cudaDeviceSynchronize());
                k::nvfp4b::scaled(dw.p, window, dy.p, nullptr, tensor_scale.p, K, O, n, scratch.p, s);
                k::nvfp4b::scaled(dw.p, window, nullptr, new_residual.p + offset, tensor_scale.p, K, O, n, scratch.p, s);
                k::nvfp4b::swiglu(dw.p, dupweight.p, window, actual_h.p, tensor_scale.p, upscale.p, K, O, n, scratch.p, s);
                cuda_check(cudaStreamSynchronize(s));
                const auto part_scaled = dy.get();
                const auto part_residual = new_residual.get();
                epilogue_same &= std::memcmp(whole_scaled.data() + offset, part_scaled.data(), count * sizeof(float)) == 0;
                epilogue_same &= std::memcmp(whole_residual.data() + offset, part_residual.data() + offset, count * sizeof(uint16_t)) == 0;
                epilogue_same &= std::equal(initial.begin(), initial.begin() + offset, part_residual.begin());
                epilogue_same &= std::equal(initial.begin() + offset + count, initial.end(), part_residual.begin() + offset + count);
                const auto part = actual_h.get();
                swiglu_same &= std::memcmp(whole_h.data() + offset, part.data(), count * sizeof(float)) == 0;
            }
        }
    }
    std::printf("nonzero_pair_epilogue=%d nonzero_pair_swiglu=%d\n", epilogue_same, swiglu_same);
    epilogue_same &= swiglu_same;
    auto sx = x;
    std::copy(x.begin(), x.begin() + K, sx.begin() + 8 * K);
    dx.put(sx);
    cuda_check(cudaDeviceSynchronize());
    k::quantize_q8_1_rows(dx.p, R, K, dq.p, s);
    k::nvfp4b::swiglu(dw.p, dupweight.p, dq.p, actual_h.p, tensor_scale.p, upscale.p, K, O, R, scratch.p, s);
    cuda_check(cudaStreamSynchronize(s));
    auto relocated_h = actual_h.get();
    swiglu_same &= std::memcmp(eg.data(), relocated_h.data() + 8 * O, (size_t)O * 4) == 0;
    dx.put(x);
    cuda_check(cudaDeviceSynchronize());
    k::quantize_q8_1_rows(dx.p, R, K, dq.p, s);
    cuda_check(cudaStreamSynchronize(s));
    for (int null_case = 1; null_case <= 3; ++null_case) {
        const float* sg_ptr = (null_case & 1) ? nullptr : tensor_scale.p;
        const float* su_ptr = (null_case & 2) ? nullptr : upscale.p;
        k::swiglu_scaled(dgate.p, dup.p, sg_ptr, su_ptr, expected_h.p, R, O, O, s);
        k::nvfp4b::swiglu(dw.p, dupweight.p, dq.p, actual_h.p, sg_ptr, su_ptr, K, O, R, scratch.p, s);
        cuda_check(cudaStreamSynchronize(s));
        const auto expected = expected_h.get(), actual = actual_h.get();
        swiglu_same &= std::memcmp(expected.data(), actual.data(), expected.size() * sizeof(float)) == 0;
    }
    cudaEvent_t ts, te;
    cuda_check(cudaEventCreate(&ts));
    cuda_check(cudaEventCreate(&te));
    cuda_check(cudaEventRecord(ts, s));
    for (int i = 0; i < 10; ++i)
        k::nvfp4b::swiglu(dw.p, dupweight.p, dq.p, actual_h.p, tensor_scale.p, upscale.p, K, O, 1, scratch.p, s);
    cuda_check(cudaEventRecord(te, s));
    cuda_check(cudaEventSynchronize(te));
    float fused_ms;
    cuda_check(cudaEventElapsedTime(&fused_ms, ts, te));
    cuda_check(cudaEventRecord(ts, s));
    for (int i = 0; i < 10; ++i) {
        k::nvfp4b::product(dw.p, dq.p, dgate.p, K, O, 1, scratch.p, s);
        k::nvfp4b::product(dupweight.p, dq.p, dup.p, K, O, 1, scratch.p, s);
        k::swiglu_scaled(dgate.p, dup.p, tensor_scale.p, upscale.p, expected_h.p, 1, O, O, s);
    }
    cuda_check(cudaEventRecord(te, s));
    cuda_check(cudaEventSynchronize(te));
    float unfused_ms;
    cuda_check(cudaEventElapsedTime(&unfused_ms, ts, te));
    cuda_check(cudaEventDestroy(ts));
    cuda_check(cudaEventDestroy(te));
    std::printf("swiglu_same=%d fused_us=%g separate_us=%g\n", swiglu_same, fused_ms * 100, unfused_ms * 100);
    epilogue_same &= swiglu_same;
    double e2 = 0, qe2 = 0, ref2 = 0, maxe = 0, original_maxrel = 0, maxqe = 0, maxrel = 0;
    double h_e2 = 0, h_ref2 = 0, h_max = 0, h_maxrel = 0;
    for (int r = 0; r < R; ++r)
        for (size_t j = 0; j < samples.size(); ++j) {
            double ref = 0, qr = 0, up_qr = 0;
            for (int c = 0; c < K; ++c) {
                uint16_t bits;
                auto* b = q.data() + ((size_t)r * (K / 32) + c / 32) * 36;
                std::memcpy(&bits, b, 2);
                double sc = ggml_fp16_to_fp32(bits);
                double wt = refw[j * K + c];
                ref += wt * x[r * K + c];
                qr += wt * sc * (int)(int8_t)b[4 + c % 32];
                up_qr += double(ref_up[j * K + c]) * sc * (int)(int8_t)b[4 + c % 32];
            }
            const double h_ref = qr / (1.0 + std::exp(-qr)) * (up_qr * double(0.37f));
            const double h_error = double(eg[r * O + samples[j]]) - h_ref;
            h_e2 += h_error * h_error;
            h_ref2 += h_ref * h_ref;
            h_max = std::max(h_max, std::abs(h_error));
            h_maxrel = std::max(h_maxrel, std::abs(h_error) / std::max(1e-6, std::abs(h_ref)));
            double a = full[r * O + samples[j]], e = a - ref, qe = a - qr;
            if (!std::isfinite(a)) return false;
            e2 += e * e;
            qe2 += qe * qe;
            ref2 += ref * ref;
            maxe = std::max(maxe, std::abs(e));
            original_maxrel = std::max(original_maxrel, std::abs(e) / std::max(1e-6, std::abs(ref)));
            maxqe = std::max(maxqe, std::abs(qe));
            maxrel = std::max(maxrel, std::abs(qe) / std::max(1e-6, std::abs(qr)));
        }
    bool same = true, zero = true;
    double prefix_max = 0, reloc_max = 0, graph_max = 0;
    for (int o = 0; o < O; ++o)
        zero &= full[O + o] == 0;
    for (int n : {1, 2, 3, 4, 8}) {
        k::quantize_q8_1_rows(dx.p, n, K, dq.p, s);
        k::nvfp4b::product(dw.p, dq.p, dy.p, K, O, n, scratch.p, s);
        cuda_check(cudaStreamSynchronize(s));
        if (n >= 2 && n <= 4) {
            const auto packed = scratch.get();
            const size_t blocks = (size_t)n * (K / 32);
            for (size_t i = 0; i < blocks; ++i) {
                same &= std::memcmp(packed.data() + 32 * i, q.data() + 36 * i + 4, 32) == 0;
                same &= std::memcmp(packed.data() + 32 * blocks + 4 * i, q.data() + 36 * i, 4) == 0;
            }
            same &= dq.get() == q;
        }
        auto part = dy.get();
        for (int i = 0; i < n * O; ++i)
            prefix_max = std::max(prefix_max, std::abs(double(full[i]) - part[i]));
        same &= std::memcmp(full.data(), part.data(), (size_t)n * O * 4) == 0;
    }
    auto moved = x;
    std::copy(x.begin(), x.begin() + K, moved.begin() + 8 * K);
    dx.put(moved);
    cuda_check(cudaDeviceSynchronize());
    k::quantize_q8_1_rows(dx.p, R, K, dq.p, s);
    k::nvfp4b::product(dw.p, dq.p, dy.p, K, O, R, scratch.p, s);
    cuda_check(cudaStreamSynchronize(s));
    auto reloc = dy.get();
    for (int i = 0; i < O; ++i)
        reloc_max = std::max(reloc_max, std::abs(double(full[i]) - reloc[8 * O + i]));
    same &= std::memcmp(full.data(), reloc.data() + 8 * O, (size_t)O * 4) == 0;
    dx.put(x);
    cuda_check(cudaDeviceSynchronize());
    k::quantize_q8_1_rows(dx.p, R, K, dq.p, s);
    cuda_check(cudaStreamSynchronize(s));
    for (int rows : {4, R}) {
        cuda_check(cudaMemsetAsync(dy.p, 0, dy.count * sizeof(float), s));
        cuda_check(cudaMemsetAsync(scratch.p, 0, scratch.count, s));
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cuda_check(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
        k::nvfp4b::product(dw.p, dq.p, dy.p, K, O, rows, scratch.p, s);
        cuda_check(cudaStreamEndCapture(s, &graph));
        cuda_check(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        cuda_check(cudaGraphLaunch(exec, s));
        cuda_check(cudaStreamSynchronize(s));
        auto replay = dy.get();
        for (size_t i = 0; i < (size_t)rows * O; ++i)
            graph_max = std::max(graph_max, std::abs(double(full[i]) - replay[i]));
        same &= std::memcmp(full.data(), replay.data(), (size_t)rows * O * 4) == 0;
        cuda_check(cudaGraphExecDestroy(exec));
        cuda_check(cudaGraphDestroy(graph));
    }
    cudaEvent_t a, b;
    cuda_check(cudaEventCreate(&a));
    cuda_check(cudaEventCreate(&b));
    cuda_check(cudaEventRecord(a, s));
    for (int i = 0; i < 10; ++i)
        k::nvfp4b::product(dw.p, dq.p, dy.p, K, O, 1, scratch.p, s);
    cuda_check(cudaEventRecord(b, s));
    cuda_check(cudaEventSynchronize(b));
    float ms;
    cuda_check(cudaEventElapsedTime(&ms, a, b));
    std::printf("prefix_max=%g relocation_max=%g graph_max=%g\n", prefix_max, reloc_max, graph_max);
    const double input_rms = std::sqrt(e2 / std::max(1e-30, ref2));
    const double packed_rms = std::sqrt(qe2 / std::max(1e-30, ref2));
    const double h_rms = std::sqrt(h_e2 / std::max(1e-30, h_ref2));
    std::printf("swiglu_cpu_double max_abs=%g max_rel_floor_1e-6=%g relative_rms=%g\n", h_max, h_maxrel, h_rms);
    bool ok = epilogue_same && same && zero && previous_rms < 1e-5 && input_rms < .02 && packed_rms < 1e-5 && h_rms < 1e-5;
    std::printf("O=%d K=%d original_max=%g original_maxrel=%g original_rms=%g "
                "packed_max=%g packed_maxrel=%g packed_rms=%g "
                "prefix_reloc_graph=%d zero=%d single_us=%g weight_GBps=%g fused_weight_GBps=%g ok=%d\n",
                O, K, maxe, original_maxrel, input_rms, maxqe, maxrel, packed_rms, same, zero, ms * 100,
                rb * O / (ms * 100000.0), 2 * rb * O / (fused_ms * 100000.0), ok);
    cuda_check(cudaEventDestroy(a));
    cuda_check(cudaEventDestroy(b));
    cuda_check(cudaStreamDestroy(s));
    return ok;
}
bool cancellation_epilogue() {
    constexpr int O = 7, K = 64;
    std::vector<unsigned char> weights(O * 36), activations(4 * 2 * 36);
    for (int row = 0; row < O; ++row) {
        std::fill_n(weights.data() + row * 36, 4, 0x20);
        std::fill_n(weights.data() + row * 36 + 4, 32, 0x33);
    }
    for (int token = 0; token < 4; ++token)
        for (int block = 0; block < 2; ++block) {
            auto* p = activations.data() + (token * 2 + block) * 36;
            p[1] = 0x34;
            std::fill_n(p + 4, 32, token % 2 + 1);
        }
    DeviceBuffer<unsigned char> dw(weights.size()), dx(activations.size());
    DeviceBuffer<unsigned char> scratch(activations.size());
    DeviceBuffer<float> scale(1), product(4 * O);
    DeviceBuffer<uint16_t> residual(4 * O);
    std::vector<uint16_t> initial(4 * O);
    for (int token = 0; token < 4; ++token)
        std::fill_n(initial.begin() + token * O, O, token % 2 ? 0x4000 : 0x3f80);
    dw.put(weights);
    dx.put(activations);
    scale.put({-1.0f / 3.0f});
    k::nvfp4b::product(dw.p, dx.p, product.p, K, O, 4, scratch.p, nullptr);
    cuda_check(cudaDeviceSynchronize());
    const auto values = product.get();
    bool same = true;
    for (int i = 0; i < 4 * O; ++i) same &= values[i] == ((i / O) % 2 ? 6.0f : 3.0f);
    // Scaling rounds to -1 or -2 before the residual cancels it exactly.
    for (int n : {1, 2, 3, 4}) {
        residual.put(initial);
        k::nvfp4b::scaled(dw.p, dx.p, nullptr, residual.p, scale.p, K, O, n, scratch.p, nullptr);
        cuda_check(cudaDeviceSynchronize());
        const auto got = residual.get();
        for (int i = 0; i < n * O; ++i) same &= got[i] == 0;
    }
    std::printf("cancellation_epilogue exact_products=3,6 widths=1,2,3,4 same=%d\n", same);
    return same;
}
bool compact_decode() {
    constexpr int O = CompactFixture::rows, K = CompactFixture::cols;
    CompactFixture a(false), b(true);
    DeviceBuffer<uint8_t> wa(a.blocks.size()), wb(b.blocks.size()), ca(a.packed.size()), cb(b.packed.size());
    wa.put(a.blocks); wb.put(b.blocks); ca.put(a.packed); cb.put(b.packed);
    DeviceBuffer<float> x(5 * K), y(5 * O), z(5 * O), scale(1);
    DeviceBuffer<uint8_t> q(5 * K / 32 * 36), scratch(q.count);
    std::vector<float> input(x.count);
    for (int i = 0; i < int(x.count); ++i) input[i] = float(i % 37 - 18) / 37;
    x.put(input); scale.put({0.01f});
    k::quantize_q8_1_rows(x.p, 5, K, q.p, nullptr);
    for (int n = 1; n <= 5; ++n) {
        k::nvfp4b::product(wa.p, q.p, y.p, K, O, n, scratch.p, nullptr);
        k::nvfp4b::product(ca.p, q.p, z.p, K, O, n, scratch.p, nullptr, a.base);
        if (std::memcmp(y.get().data(), z.get().data(), n * O * 4)) return false;
        if (n == 3 || n == 4) {
            k::nvfp4b::product(ca.p, scratch.p, z.p, K, O, n, scratch.p, nullptr, a.base);
            if (std::memcmp(y.get().data(), z.get().data(), n * O * 4)) return false;
        }
        k::nvfp4b::scaled(wb.p, q.p, y.p, nullptr, scale.p, K, O, n, scratch.p, nullptr);
        k::nvfp4b::scaled(cb.p, q.p, z.p, nullptr, scale.p, K, O, n, scratch.p, nullptr, b.base);
        if (std::memcmp(y.get().data(), z.get().data(), n * O * 4)) return false;
        if (n == 3 || n == 4) {
            k::nvfp4b::scaled(cb.p, scratch.p, z.p, nullptr, scale.p, K, O, n, scratch.p, nullptr, b.base);
            if (std::memcmp(y.get().data(), z.get().data(), n * O * 4)) return false;
        }
        k::nvfp4b::swiglu(wa.p, wb.p, q.p, y.p, scale.p, scale.p, K, O, n, scratch.p, nullptr);
        k::nvfp4b::swiglu(ca.p, cb.p, q.p, z.p, scale.p, scale.p, K, O, n, scratch.p, nullptr, a.base, b.base);
        if (std::memcmp(y.get().data(), z.get().data(), n * O * 4)) return false;
        if (n == 3 || n == 4) {
            k::nvfp4b::swiglu(ca.p, cb.p, scratch.p, z.p, scale.p, scale.p, K, O, n, scratch.p, nullptr, a.base, b.base);
            if (std::memcmp(y.get().data(), z.get().data(), n * O * 4)) return false;
        }
    }
    return true;
}
int main() {
    if (!turing_device()) return 77;
    if (!compact_decode()) return 1;
    bool a = check(17408, 5120), b = check(5120, 17408), c = check(4096, 256);
    bool d = check(7, 64), e = check(5, 192);
    bool f = check_norm_q8();
    bool g = cancellation_epilogue();
    return a && b && c && d && e && f && g ? 0 : 1;
}
