#include "compact.cuh"
#include "basalt/prefill/nvfp4_prompt.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdlib>
#include <limits>
#include <vector>

namespace basalt::prefill::nvfp4 {
namespace {
constexpr size_t kWorkspace = 4u << 20;

__device__ float scale(unsigned code) {
    const unsigned v = code & 127u, e = v >> 3, m = v & 7u;
    return v == 127 ? 0.0f : e == 0 ? float(m) / 1024.0f
                                  : __uint_as_float(((e + 119) << 23) | (m << 20));
}
__device__ half2 weight_pair(unsigned c0, unsigned c1, unsigned sc) {
    int v0 = int(__byte_perm(0x03020100u, 0x0c080604u, c0 & 7u) & 255u);
    int v1 = int(__byte_perm(0x03020100u, 0x0c080604u, c1 & 7u) & 255u);
    if (c0 & 8u) v0 = -v0;
    if (c1 & 8u) v1 = -v1;
    const half2 magnitudes = __halves2half2(__int2half_rn(v0), __int2half_rn(v1));
    const half2 factor = __half2half2(__float2half_rn(scale(sc)));
    return __hmul2(magnitudes, factor);
}
__global__ void weight_kernel(const uint8_t* w, half* h, size_t count, int base) {
    // Product columns are multiples of 64, so each output pair shares one weight block.
    const size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if (i >= count) return;
    unsigned c0, c1, sc;
    if (base < 0) {
        const uint8_t* b = w + (i / 64) * 36;
        const int sb = (i / 16) % 4, p = i % 16;
        const int shift = p < 8 ? 0 : 4;
        c0 = (b[4 + sb * 8 + (p & 7)] >> shift) & 15u;
        c1 = (b[4 + sb * 8 + ((p + 1) & 7)] >> shift) & 15u;
        sc = b[sb];
    } else {
        const unsigned codes = w[i / 2];
        c0 = codes & 15;
        c1 = codes >> 4;
        sc = kernels::nvfp4b::compact_scale(w + count / 2, i / 16, base);
    }
    reinterpret_cast<half2*>(h)[i / 2] = weight_pair(c0, c1, sc);
}

__device__ void activation_stage(const uint8_t* q, half* h, int* exponents, int rows, int columns,
                                 int row, int lane, float* maxima, int& exponent) {
    float dmax = 0;
    for (int k = lane; k < columns / 32; k += blockDim.x) {
        const uint8_t* b = q + (size_t(k / 4) * rows + row) * 144;
        dmax = fmaxf(dmax, fabsf(reinterpret_cast<const float*>(b)[k % 4]));
    }
    for (int off = 16; off; off /= 2) dmax = fmaxf(dmax, __shfl_down_sync(0xffffffffu, dmax, off));
    if ((lane & 31) == 0) maxima[lane / 32] = dmax;
    __syncthreads();
    if (lane == 0) {
        for (int i = 0; i < 8; ++i) dmax = fmaxf(dmax, maxima[i]);
        exponent = dmax > 0 && isfinite(dmax) ? ilogbf(dmax) : 0;
        exponents[row] = exponent;
    }
    __syncthreads();
    // Narrow normalized rows, then restore their exact power-of-two scale after the product.
    // Each group of four codes stays within a single 32-value scale block.
    struct alignas(8) Quad { half2 lo, hi; };
    for (int k = lane * 4; k < columns; k += blockDim.x * 4) {
        const uint8_t* b = q + (size_t(k / 128) * rows + row) * 144;
        const float d = reinterpret_cast<const float*>(b)[(k % 128) / 32];
        const float factor = scalbnf(d, -exponent);
        const char4 codes = reinterpret_cast<const char4*>(b + 16)[(k % 128) / 4];
        reinterpret_cast<Quad*>(h + size_t(row) * columns)[k / 4] = {
            __floats2half2_rn(float(codes.x) * factor, float(codes.y) * factor),
            __floats2half2_rn(float(codes.z) * factor, float(codes.w) * factor)};
    }
}
__global__ void activation_kernel(const uint8_t* q, half* h, int* exponents, int rows, int columns) {
    __shared__ float maxima[8];
    __shared__ int exponent;
    activation_stage(q, h, exponents, rows, columns, blockIdx.x, threadIdx.x, maxima, exponent);
}
__device__ void output_stage(float* y, const int* exponents, int outputs, int ld, size_t count, size_t i) {
    if (i >= count) return;
    const size_t row = i / outputs, col = i % outputs;
    y[row * ld + col] = scalbnf(y[row * ld + col], exponents[row]);
}
__global__ void output_kernel(float* y, const int* exponents, int outputs, int ld, size_t count) {
    output_stage(y, exponents, outputs, ld, count, size_t(blockIdx.x) * blockDim.x + threadIdx.x);
}

void checked(cudaError_t status) {
    if (status != cudaSuccess) {
        log::error("basalt", "prompt product: %s", cudaGetErrorString(status));
        std::abort();
    }
}
void checked(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        log::error("basalt", "prompt product: BLAS status %d", int(status));
        std::abort();
    }
}
} // namespace

struct Context::Impl {
    struct Entry {
        const void* original;
        half* converted;
        int outputs, columns;
    };
    int device = 0, columns = 0, tokens = 0;
    size_t values = 0;
    half *weights = nullptr, *activations = nullptr;
    half* cached_weights = nullptr;
    std::vector<Entry> cached;
    int* exponents = nullptr;
    void* workspace = nullptr;
    cublasHandle_t handle = nullptr;
    ~Impl() {
        const core::OnDevice on(device);
        if (handle) cublasDestroy(handle);
        cudaFree(workspace);
        cudaFree(exponents);
        cudaFree(activations);
        cudaFree(weights);
        cudaFree(cached_weights);
    }
    bool valid(const void* w, const void* x, const float* y, int outputs, int columns, int tokens, int ld) const {
        return w && x && y && outputs > 0 && columns > 0 && columns % 64 == 0 && ld >= outputs &&
               size_t(outputs) * columns <= values && columns <= this->columns && tokens <= this->tokens;
    }
    void run(const half* w, const void* x, float* y, int outputs, int columns, int tokens, int ld, cudaStream_t s,
             bool scale_output = true) {
        const core::OnDevice on(device);
        checked(cublasSetStream(handle, s));
        checked(cublasSetWorkspace(handle, workspace, kWorkspace));
        activation_kernel<<<tokens, 256, 0, s>>>(static_cast<const uint8_t*>(x), activations, exponents, tokens, columns);
        const float alpha = 1, beta = 0;
        checked(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, outputs, tokens, columns, &alpha,
                            w, CUDA_R_16F, columns, activations, CUDA_R_16F, columns, &beta, y, CUDA_R_32F, ld,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_ALGO0_TENSOR_OP));
        if (scale_output) {
            const size_t count = size_t(outputs) * tokens;
            output_kernel<<<(count + 255) / 256, 256, 0, s>>>(y, exponents, outputs, ld, count);
        }
        checked(cudaGetLastError());
    }
};
Context::Context() = default;
Context::~Context() = default;

bool Context::reserve(size_t values, int columns, int tokens, std::string& error) {
    if (!values || columns <= 0 || tokens <= 0 || values > std::numeric_limits<size_t>::max() / sizeof(half)) {
        error = "invalid prompt matrix capacity";
        return false;
    }
    auto next = std::make_unique<Impl>();
    if (cudaGetDevice(&next->device) != cudaSuccess ||
        cudaMalloc(&next->weights, values * sizeof(half)) != cudaSuccess ||
        cudaMalloc(&next->activations, size_t(columns) * tokens * sizeof(half)) != cudaSuccess ||
        cudaMalloc(&next->exponents, size_t(tokens) * sizeof(int)) != cudaSuccess ||
        cudaMalloc(&next->workspace, kWorkspace) != cudaSuccess || cublasCreate(&next->handle) != CUBLAS_STATUS_SUCCESS ||
        cublasSetMathMode(next->handle, cublasMath_t(CUBLAS_TENSOR_OP_MATH |
                          CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)) != CUBLAS_STATUS_SUCCESS) {
        error = "allocating prompt matrix scratch failed";
        return false;
    }
    next->values = values;
    next->columns = columns;
    next->tokens = tokens;
    impl_ = std::move(next);
    return true;
}

bool Context::cache(const std::vector<CachedWeight>& weights, std::string& error) {
    if (!impl_ || impl_->cached_weights || weights.empty()) {
        error = "prompt weight cache: scratch is not ready or cache already exists";
        return false;
    }
    const core::OnDevice on(impl_->device);
    size_t values = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        const CachedWeight& w = weights[i];
        if (!w.weights || w.outputs <= 0 || w.columns <= 0 || w.columns % 64) {
            error = "prompt weight cache: invalid matrix dimensions";
            return false;
        }
        const size_t n = size_t(w.outputs) * w.columns;
        if (n > impl_->values || n > (size_t(1) << 32) - values) {
            error = "prompt weight cache: invalid matrix dimensions or 8 GiB cap exceeded";
            return false;
        }
        for (size_t j = 0; j < i; ++j)
            if (weights[j].weights == w.weights) {
                error = "prompt weight cache: duplicate matrix";
                return false;
            }
        values += n;
    }
    if (cudaMalloc(&impl_->cached_weights, values * sizeof(half)) != cudaSuccess) {
        (void)cudaGetLastError();
        error = "prompt weight cache: allocating converted matrices failed";
        return false;
    }
    half* dst = impl_->cached_weights;
    for (const CachedWeight& w : weights) {
        const size_t n = size_t(w.outputs) * w.columns;
        weight_kernel<<<(n / 2 + 255) / 256, 256>>>(static_cast<const uint8_t*>(w.weights), dst, n, w.base);
        impl_->cached.push_back({w.weights, dst, w.outputs, w.columns});
        dst += n;
    }
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        error = "prompt weight cache: converting matrices failed";
        return false;
    }
    log::info("basalt", "prompt cache: %zu matrices, %zu MiB", impl_->cached.size(), values * sizeof(half) >> 20);
    return true;
}

bool Context::has_cached(const void* w) const {
    if (!impl_) return false;
    for (const auto& entry : impl_->cached)
        if (entry.original == w) return true;
    return false;
}

void Context::product(const void* w, const void* x, float* y, int outputs, int columns, int tokens, int ld, void* stream, int base) {
    if (tokens <= 0) return;
    if (!impl_ || !impl_->valid(w, x, y, outputs, columns, tokens, ld)) {
        log::error("basalt", "prompt product: invalid dimensions or scratch capacity");
        std::abort();
    }
    auto& p = *impl_;
    const core::OnDevice on(p.device);
    const auto s = static_cast<cudaStream_t>(stream);
    const size_t values = size_t(outputs) * columns;
    weight_kernel<<<(values / 2 + 255) / 256, 256, 0, s>>>(static_cast<const uint8_t*>(w), p.weights, values, base);
    p.run(p.weights, x, y, outputs, columns, tokens, ld, s);
}

void Context::product_cached(const void* w, const void* x, float* y, int outputs, int columns, int tokens, int ld, void* stream) {
    if (tokens <= 0) return;
    if (!impl_ || !impl_->valid(w, x, y, outputs, columns, tokens, ld)) {
        log::error("basalt", "cached prompt product: invalid dimensions or scratch capacity");
        std::abort();
    }
    for (const auto& entry : impl_->cached)
        if (entry.original == w && entry.outputs == outputs && entry.columns == columns) {
            impl_->run(entry.converted, x, y, outputs, columns, tokens, ld, static_cast<cudaStream_t>(stream));
            return;
        }
    log::error("basalt", "cached prompt product: matrix is not cached at this shape");
    std::abort();
}

const int* Context::product_unscaled(const void* w, const void* x, float* y, int outputs, int columns, int tokens,
                                     int ld, void* stream, int base) {
    if (tokens <= 0) return nullptr;
    if (!impl_ || !impl_->valid(w, x, y, outputs, columns, tokens, ld)) {
        log::error("basalt", "unscaled prompt product: invalid dimensions or scratch capacity");
        std::abort();
    }
    auto& p = *impl_;
    const auto s = static_cast<cudaStream_t>(stream);
    for (const auto& entry : p.cached)
        if (entry.original == w && entry.outputs == outputs && entry.columns == columns) {
            p.run(entry.converted, x, y, outputs, columns, tokens, ld, s, false);
            return p.exponents;
        }
    const core::OnDevice on(p.device);
    const size_t values = size_t(outputs) * columns;
    weight_kernel<<<(values / 2 + 255) / 256, 256, 0, s>>>(static_cast<const uint8_t*>(w), p.weights, values, base);
    p.run(p.weights, x, y, outputs, columns, tokens, ld, s, false);
    return p.exponents;
}
} // namespace basalt::prefill::nvfp4
