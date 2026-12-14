// Adapted from Infernix (Ian Ranson and contributors), src/ops/linear_attention/gated_delta_net/chunked/,
// Apache-2.0: see THIRD_PARTY_LICENSES.
#include "basalt/kernels/gdn_prompt.hpp"
#include "basalt/log.hpp"
#include <cstdlib>
#include <cuda_runtime.h>

namespace basalt::kernels {
namespace {
template <int HV>
__global__ void gdn_gates_kernel(const float *__restrict__ ab, const float *__restrict__ dt,
                                 const float *__restrict__ ssm_a, float *__restrict__ gate, float *__restrict__ beta,
                                 int64_t T) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV)
        return;
    const int64_t t = i / HV, h = i % HV;
    const float v = ab[t * 2 * HV + h] + dt[h];
    gate[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta[i] = 1.0f / (1.0f + __expf(-ab[t * 2 * HV + HV + h]));
}
void check(const char *what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(e));
        std::abort();
    }
}
} // namespace
template <int HV>
void gates_impl(const float *ab, const float *dt, const float *ssm_a, float *gate, float *beta, int64_t T,
                void *stream) {
    if (T > 0)
        gdn_gates_kernel<HV>
            <<<(unsigned)((T * HV + 255) / 256), 256, 0, (cudaStream_t)stream>>>(ab, dt, ssm_a, gate, beta, T);
    check("gdn_gates");
}
void gdn_gates(const float *ab, const float *dt, const float *ssm_a, float *gate, float *beta, int64_t T, void *stream,
               int v_heads) {
    if (v_heads == 32)
        gates_impl<32>(ab, dt, ssm_a, gate, beta, T, stream);
    else
        gates_impl<48>(ab, dt, ssm_a, gate, beta, T, stream);
}

void gdn_prompt_warm() {
    cudaFuncAttributes a;
    (void)cudaFuncGetAttributes(&a, gdn_gates_kernel<32>);
    (void)cudaGetLastError();
}
} // namespace basalt::kernels
