#include "../../../src/prefill/mmq/mma.cuh"
#include "device.hpp"
#include <cstdint>
#include <random>

using namespace ggml_cuda_mma;

template <int K> __global__ void products(const int8_t *a, const int8_t *b, const int *c, int *out, int repeats) {
    __shared__ __align__(16) int packed_a[16 * K / 4];
    const int batch = blockIdx.x;
    for (int i = threadIdx.x; i < 16 * K / 4; i += 32)
        packed_a[i] = reinterpret_cast<const int *>(a + batch * 16 * K)[i];
    __syncthreads();
    tile<16, K / 4, int> A;
    tile<8, K / 4, int> B;
    tile<16, 8, int> D;
    load_ldmatrix(A, packed_a, K / 4);
    load_generic(B, reinterpret_cast<const int *>(b + batch * 8 * K), K / 4);
    for (int i = 0; i < D.ne; ++i)
        D.x[i] = c[batch * 128 + D.get_i(i) * 8 + D.get_j(i)];
    for (int i = 0; i < repeats; ++i)
        mma(D, A, B);
    for (int i = 0; i < D.ne; ++i)
        out[batch * 128 + D.get_i(i) * 8 + D.get_j(i)] = D.x[i];
}

template <int K> bool check(int repeats) {
    constexpr int batches = 257;
    std::mt19937 rng(100 + K);
    std::uniform_int_distribution<int> byte(-128, 127), initial(-100000, 100000);
    std::vector<int8_t> a(batches * 16 * K), b(batches * 8 * K);
    std::vector<int> c(batches * 128);
    for (auto &v : a)
        v = static_cast<int8_t>(byte(rng));
    for (auto &v : b)
        v = static_cast<int8_t>(byte(rng));
    for (auto &v : c)
        v = initial(rng);
    DeviceBuffer<int8_t> da(a.size()), db(b.size());
    DeviceBuffer<int> dc(c.size()), dout(c.size());
    da.put(a);
    db.put(b);
    dc.put(c);
    cuda_check(cudaDeviceSynchronize());
    cudaStream_t stream;
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    products<K><<<batches, 32, 0, stream>>>(da.p, db.p, dc.p, dout.p, repeats);
    cuda_check(cudaGetLastError());
    cuda_check(cudaStreamSynchronize(stream));
    const auto out = dout.get();
    cuda_check(cudaStreamDestroy(stream));
    int bad = 0;
    for (int batch = 0; batch < batches; ++batch)
        for (int i = 0; i < 16; ++i)
            for (int j = 0; j < 8; ++j) {
                int ref = c[batch * 128 + i * 8 + j];
                int dot = 0;
                for (int k = 0; k < K; ++k)
                    dot += int(a[(batch * 16 + i) * K + k]) * int(b[(batch * 8 + j) * K + k]);
                ref += repeats * dot;
                bad += out[batch * 128 + i * 8 + j] != ref;
            }
    std::printf("int8 MMA 16x8x%d repeats=%d exact=%s (%zu outputs)\n", K, repeats, bad ? "FAIL" : "PASS", out.size());
    return bad == 0;
}

int main() {
    if (!turing_device())
        return 77;
    bool ok = true;
    for (int repeats : {1, 7}) {
        ok = check<16>(repeats) && ok;
        ok = check<32>(repeats) && ok;
    }
    return ok ? 0 : 1;
}
