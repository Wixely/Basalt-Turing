#include "basalt/dense/prompt_ffn.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/prefill/fp4_dense.hpp"
#include "basalt/prefill/fp8_gemm.hpp"
#include "sparse_chain.cuh"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
__global__ void sparse_weights(uint8_t *w, int N, int K, int prime, bool fp4) {
    sparse_chain::sparse_weight_stage(w, N, K, prime, fp4, blockIdx.x * blockDim.x + threadIdx.x);
}
void sparse_chain::fill_sparse(uint8_t *w, int N, int K, int prime, bool fp4) {
    sparse_weights<<<(N + 255) / 256, 256>>>(w, N, K, prime, fp4);
}
using namespace basalt;
using namespace sparse_chain;
namespace {
constexpr int H = 5120, F = 17408, T = 17;
int failures = 0;
std::vector<uint16_t> reference(const std::vector<uint16_t> &x, bool fp4) {
    std::vector<float> norm(x.size());
    for (int t = 0; t < T; ++t) {
        double ss = 0;
        for (int k = 0; k < H; ++k) {
            const double v = kernels::f32_from_bf16(x[t * H + k]);
            ss += v * v;
        }
        const double inv = 1 / std::sqrt(ss / H + 1e-6f);
        for (int k = 0; k < H; ++k)
            norm[t * H + k] = (float)(kernels::f32_from_bf16(x[t * H + k]) * inv);
    }
    auto q = quantize(norm, T, H, fp4);
    auto g = product(q, T, F, H, 17, 0.25f, fp4), u = product(q, T, F, H, 29, 0.5f, fp4);
    for (size_t i = 0; i < g.size(); ++i) {
        g[i] = g[i] / (1 + std::exp(-g[i])) * u[i];
        if (fp4)
            g[i] = kernels::f32_from_bf16(kernels::bf16_from_f32(g[i]));
    }
    q = quantize(g, T, F, fp4);
    const auto down = product(q, T, H, F, 7, 0.25f, fp4);
    std::vector<uint16_t> out(x.size());
    for (size_t i = 0; i < out.size(); ++i)
        out[i] = kernels::bf16_from_f32(kernels::f32_from_bf16(x[i]) + down[i]);
    return out;
}
template <typename V> void identical(const std::vector<V> &a, const std::vector<V> &b) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(V)))
        ++failures;
}
void run(bool fp4) {
    Matrix gate(F, H, 17, 0.25f, fp4), up(F, H, 29, 0.5f, fp4), down(H, F, 7, 0.25f, fp4);
    std::mt19937 rng(2497);
    std::vector<uint16_t> initial(T * H);
    for (auto &v : initial)
        v = kernels::bf16_from_f32((rng() & 1 ? -1 : 1) * (rng() & 1 ? 0.125f : 0.25f));
    DeviceBuffer<uint16_t> residual(initial.size());
    DeviceBuffer<float> norm(H), scales(T), maxima(T);
    DeviceBuffer<float> g(T * F), u(T * F), h(T * F);
    const size_t bytes = fp4 ? prefill::fp4_dense::act_bytes(T, F) : prefill::fp8::act_bytes(T, F);
    DeviceBuffer<uint8_t> act(bytes);
    norm.put(std::vector<float>(H, 1));
    dense::PromptFfn a{gate.view(), up.view(), down.view(), residual.p, norm.p, 1e-6f,
                       act.p,       scales.p,  maxima.p,    g.p,        u.p,    h.p};
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    auto call = [&](int start, int count) {
        auto b = a;
        b.residual += start * H;
        if (fp4)
            dense::prompt_ffn_fp4(b, count, stream);
        else
            dense::prompt_ffn_fp8(b, count, stream);
    };
    residual.put(initial);
    cuda_check(cudaStreamSynchronize(nullptr));
    call(0, T);
    cuda_check(cudaStreamSynchronize(stream));
    const auto full = residual.get();
    const auto expected = reference(initial, fp4);
    int adjacent = 0, max_ulp = 0;
    double abs = 0, rel = 0;
    for (size_t i = 0; i < full.size(); ++i) {
        const double got = kernels::f32_from_bf16(full[i]), want = kernels::f32_from_bf16(expected[i]);
        const int ulp = std::abs((int)full[i] - (int)expected[i]);
        max_ulp = std::max(max_ulp, ulp);
        if (ulp)
            ++adjacent;
        abs = std::max(abs, std::abs(got - want));
        rel = std::max(rel, std::abs(got - want) / std::max(0.01, std::abs(want)));
        if (!std::isfinite(got) || ulp > 1)
            ++failures;
    }
    for (int width : {1, 2, 8, 16, 33}) {
        residual.put(initial);
        cuda_check(cudaStreamSynchronize(nullptr));
        for (int start = 0; start < T; start += width)
            call(start, std::min(width, T - start));
        cuda_check(cudaStreamSynchronize(stream));
        const int before = failures;
        identical(residual.get(), full);
        std::printf("width=%d new_failures=%d\n", width, failures - before);
    }
    residual.put(initial);
    cuda_check(cudaStreamSynchronize(nullptr));
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    call(0, T);
    cuda_check(cudaStreamEndCapture(stream, &graph));
    cuda_check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    cuda_check(cudaGraphLaunch(executable, stream));
    cuda_check(cudaStreamSynchronize(stream));
    identical(residual.get(), full);
    cuda_check(cudaGraphExecDestroy(executable));
    cuda_check(cudaGraphDestroy(graph));
    cudaEvent_t begin, end;
    cuda_check(cudaEventCreate(&begin));
    cuda_check(cudaEventCreate(&end));
    std::vector<float> times;
    for (int repeat = 0; repeat < 8; ++repeat) {
        residual.put(initial);
        cuda_check(cudaStreamSynchronize(nullptr));
        cuda_check(cudaEventRecord(begin, stream));
        call(0, T);
        cuda_check(cudaEventRecord(end, stream));
        cuda_check(cudaEventSynchronize(end));
        float ms = 0;
        cuda_check(cudaEventElapsedTime(&ms, begin, end));
        times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    std::printf(
        "%s FFN H=%d F=%d T=%d CPU max_abs=%.9g max_rel_floor_0.01=%.9g max_bf16_ulp=%d differing=%d median_us=%.3f\n",
        fp4 ? "NVFP4" : "F8", H, F, T, abs, rel, max_ulp, adjacent, times[4] * 1000);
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
