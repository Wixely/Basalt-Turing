#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/window_gemm.hpp"
#include "basalt/log.hpp"

#include <bit>
#include <cstdlib>
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace basalt::kernels::wgemm {
namespace {

void checked(cudaError_t status) {
    if (status != cudaSuccess) {
        log::error("basalt", "window gemm: %s", cudaGetErrorString(status));
        std::exit(1);
    }
}
void require(bool ok) {
    if (!ok) {
        log::error("basalt", "window gemm: invalid matrix, activation or epilogue");
        std::exit(1);
    }
}

struct Nvfp4Values {
    uint32_t bits[128 * 8]{};
    constexpr Nvfp4Values() {
        for (unsigned s = 0; s < 128; ++s) {
            for (unsigned q = 0; q < 8; ++q) {
                const unsigned mag = s & 127, exp = mag >> 3, mant = mag & 7;
                if (mag == 127) {
                    bits[s * 8 + q] = 0x7fffffffu;
                    continue;
                }
                float scale = exp == 0 ? mant * 0.001953125f :
                    std::bit_cast<float>(((exp + 120) << 23) | (mant << 20));
                const unsigned v = q & 7;
                float value = v < 2 ? v * 0.5f :
                    std::bit_cast<float>((v + 252) << 22);
                bits[s * 8 + q] = std::bit_cast<uint32_t>(value * scale);
            }
        }
    }
};
__device__ const Nvfp4Values nvfp4_values{};

template <Format F>
__device__ float weight(const Call &c, int m, int64_t row, int64_t k, const uint32_t *values) {
    const Matrix &w = c.m[m];
    const int64_t i = row * c.K + k;
    if constexpr (F == Format::F8) {
        return __uint_as_float(values[w.w[i]]);
    } else if constexpr (F == Format::Bf16) {
        return f32_from_bf16(reinterpret_cast<const uint16_t *>(w.w)[i]);
    } else {
        const uint8_t *sp = w.scales ? w.scales : w.w + w.rows * c.K;
        const float scale = __half2float(reinterpret_cast<const __half *>(sp)[i / 32]);
        return f32_from_bf16(bf16_from_f32((float)reinterpret_cast<const int8_t *>(w.w)[i] * scale));
    }
}

__device__ float warp_sum(float sum) {
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    return sum;
}
template <int Count>
__device__ void nvfp4_products(const Call &c, const uint16_t *act, int m, int64_t row, int t, int lane,
                               const uint32_t *values, float (&sum)[Count]) {
    float partial[Count][2]{};
#pragma unroll 4
    for (int64_t k0 = lane * 2; k0 < c.K; k0 += 32) {
        const uint64_t i = (uint64_t)row * (uint64_t)c.K + (uint64_t)k0;
        const float x[2] = {f32_from_bf16(act[(int64_t)t * c.K + k0]),
                            f32_from_bf16(act[(int64_t)t * c.K + k0 + 1])};
#pragma unroll
        for (int p = 0; p < Count; ++p) {
            const Matrix &w = c.m[m + p];
            const uint8_t *sp = w.scales ? w.scales : w.w + nvfp4p::scale_offset(w.rows, c.K);
            const unsigned codes = w.w[i / 2];
            const unsigned scale = sp[((uint64_t)row / 128 * ((uint64_t)c.K / 64) + (uint64_t)k0 / 64) * 512 +
                                      (row & 31) * 16 + ((row & 127) >> 5) * 4 + (((uint64_t)k0 / 16) & 3)];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const unsigned code = (codes >> (j * 4)) & 15;
                const unsigned bits = values[(scale & 127) * 8 + (code & 7)];
                const float v = __uint_as_float(bits ^ (((scale >> 7) ^ (code >> 3)) << 31));
                partial[p][j] = fmaf(v, x[j], partial[p][j]);
            }
        }
    }
#pragma unroll
    for (int d = 8; d; d >>= 1) {
#pragma unroll
        for (int p = 0; p < Count; ++p) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
                partial[p][j] += __shfl_down_sync(0xffffffffu, partial[p][j], d, 16);
        }
    }
#pragma unroll
    for (int p = 0; p < Count; ++p)
        sum[p] = partial[p][0] + partial[p][1];
}

__host__ __device__ bool fp8_wide(const Matrix& w, const void* act, int64_t K) {
    return (K & 7) == 0 && ((uintptr_t)w.w & 7) == 0 && ((uintptr_t)act & 15) == 0;
}

template <int Rows>
__device__ __forceinline__ void fp8_products(const Call& c, const uint16_t* act, int m, int64_t row,
                                            int t0, int lane, const uint32_t* values, float (&sums)[Rows]) {
    const Matrix& w = c.m[m];
    float partial[Rows][8]{};
    // The host checks alignment and complete eight-element groups before launching shared rows.
    const bool wide = Rows > 1 || fp8_wide(w, act, c.K);
    for (int64_t k = lane * 8; k < c.K; k += 256) {
        const int64_t wi = row * c.K + k;
        uint32_t codes[2]{};
        if (wide) {
            const uint2 v = __ldg(reinterpret_cast<const uint2*>(w.w + wi));
            codes[0] = v.x; codes[1] = v.y;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (k + j >= c.K) break;
                codes[j / 4] |= (uint32_t)w.w[wi + j] << (8 * (j % 4));
            }
        }
        float weight_values[8];
#pragma unroll
        for (int j = 0; j < 8; ++j)
            weight_values[j] = __uint_as_float(values[(codes[j / 4] >> (8 * (j % 4))) & 255]);
#pragma unroll
        for (int t = 0; t < Rows; ++t) {
            const int64_t ai = (int64_t)(t0 + t) * c.K + k;
            uint32_t input[4]{};
            if (wide) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(act + ai));
                input[0] = v.x; input[1] = v.y; input[2] = v.z; input[3] = v.w;
            } else {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (k + j >= c.K) break;
                    input[j / 2] |= (uint32_t)act[ai + j] << (16 * (j % 2));
                }
            }
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (Rows == 1 && k + j >= c.K) break;
                const float a = f32_from_bf16((uint16_t)(input[j / 2] >> (16 * (j % 2))));
                partial[t][j] = fmaf(weight_values[j], a, partial[t][j]);
            }
        }
    }
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
        float sum = partial[t][0];
        for (int j = 1; j < 8; ++j) sum += partial[t][j];
        sums[t] = sum;
    }
}

template <int Rows>
__device__ void fp8_rows_stage(const Call& c, const uint16_t* act, int block, int thread, uint32_t* values) {
    for (int i = thread; i < 256; i += 128)
        values[i] = nvfp4_values.bits[(i & 127) * 8 + 2] ^ ((i & 128) << 24);
    __syncthreads();
    const Matrix& w = c.m[0];
    const int lane = thread & 31;
    const int64_t row = (int64_t)block * 4 + thread / 32;
    if (row >= w.rows) return;
    float sums[Rows];
    fp8_products(c, act, 0, row, 0, lane, values, sums);
#pragma unroll
    for (int t = 0; t < Rows; ++t) {
        float sum = warp_sum(sums[t]);
        if (lane == 0) {
            sum *= w.row_scales ? w.row_scales[row] : w.scale ? *w.scale : 1;
            if (w.y) w.y[(int64_t)t * w.ld_y + row] = sum;
            if (c.act_out) static_cast<uint16_t*>(c.act_out)[(int64_t)t * w.rows + row] = bf16_from_f32(sum);
        }
    }
}
template <int Rows>
__global__ void fp8_rows_kernel(Call c, const uint16_t* act) {
    __shared__ uint32_t values[256];
    fp8_rows_stage<Rows>(c, act, blockIdx.x, threadIdx.x, values);
}

template <Format F>
__device__ float product(const Call &c, const uint16_t *act, int m, int64_t row, int t, int lane,
                         const uint32_t *values) {
    float sum = 0;
    if constexpr (F == Format::Nvfp4) {
        float result[1];
        nvfp4_products(c, act, m, row, t, lane, values, result);
        sum = result[0];
    } else if constexpr (F == Format::F8) {
        float result[1];
        fp8_products(c, act, m, row, t, lane, values, result);
        sum = result[0];
    } else {
        for (int64_t k = lane; k < c.K; k += 32)
            sum = fmaf(weight<F>(c, m, row, k, values), f32_from_bf16(act[(int64_t)t * c.K + k]), sum);
    }
    if constexpr (F != Format::Nvfp4)
        sum = warp_sum(sum);
    if (lane == 0) {
        const Matrix &w = c.m[m];
        const float scale = w.row_scales ? w.row_scales[row] : w.scale ? *w.scale : 1;
        sum *= scale;
    }
    return sum;
}
template <Format F>
__device__ void product_stage(const Call &c, const uint16_t *act, int T, int block, int thread, uint32_t *values) {
    if constexpr (F == Format::Nvfp4) {
        for (int i = thread; i < 128 * 8; i += 128)
            values[i] = nvfp4_values.bits[i];
        __syncthreads();
    } else if constexpr (F == Format::F8) {
        for (int i = thread; i < 256; i += 128)
            values[i] = nvfp4_values.bits[(i & 127) * 8 + 2] ^ ((i & 128) << 24);
        __syncthreads();
    }
    constexpr int lanes = F == Format::Nvfp4 ? 16 : 32;
    const int m = blockIdx.z, t = blockIdx.y, lane = thread & (lanes - 1);
    const int64_t row = (int64_t)block * (128 / lanes) + thread / lanes;
    if (row >= c.m[m].rows || t >= T)
        return;
    float sum;
    if constexpr (F == Format::Nvfp4) {
        if (c.epi == Epilogue::SwiGLU) {
            float result[2];
            nvfp4_products(c, act, 0, row, t, lane, values, result);
            if (lane == 0) {
#pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const Matrix &w = c.m[p];
                    result[p] *= w.row_scales ? w.row_scales[row] : w.scale ? *w.scale : 1;
                }
            }
            sum = result[0] / (1 + expf(-result[0])) * result[1];
        } else {
            sum = product<F>(c, act, m, row, t, lane, values);
        }
    } else {
        sum = product<F>(c, act, m, row, t, lane, values);
        if (c.epi == Epilogue::SwiGLU) {
            const float up = product<F>(c, act, 1, row, t, lane, values);
            sum = sum / (1 + expf(-sum)) * up;
        }
    }
    if (lane != 0)
        return;
    const Matrix &w = c.m[m];
    const int64_t out = (int64_t)t * w.ld_y + row;
    if (c.epi == Epilogue::AddBf16)
        w.y16[out] = bf16_from_f32(f32_from_bf16(w.y16[out]) + sum);
    else if (w.y) {
        if (c.epi == Epilogue::Add)
            w.y[out] += sum;
        else
            w.y[out] = sum;
    }
    if (c.act_out)
        static_cast<uint16_t *>(c.act_out)[(int64_t)t * w.rows + row] = bf16_from_f32(sum);
}
template <Format F> __global__ void product_kernel(Call c, const uint16_t *act, int T) {
    __shared__ uint32_t values[F == Format::Nvfp4 ? 128 * 8 : F == Format::F8 ? 256 : 1];
    product_stage<F>(c, act, T, blockIdx.x, threadIdx.x, values);
}
__global__ void pack_kernel(const float *x, int64_t ld, int64_t K, int T, uint16_t *out) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (int64_t)T * K)
        out[i] = bf16_from_f32(x[i / K * ld + i % K]);
}
__device__ float widen(float x) {
    return x;
}
__device__ float widen(uint16_t x) {
    return f32_from_bf16(x);
}
template <typename X>
__global__ void norm_kernel(const X *x, const float *w, float eps, int64_t K, uint16_t *act, float *xn) {
    __shared__ float red[16];
    const int tid = threadIdx.x, t = blockIdx.x;
    float sum = 0;
    for (int64_t k = tid; k < K; k += 512)
        sum = fmaf(widen(x[(int64_t)t * K + k]), widen(x[(int64_t)t * K + k]), sum);
    for (int d = 16; d; d >>= 1)
        sum += __shfl_xor_sync(0xffffffffu, sum, d);
    if ((tid & 31) == 0)
        red[tid / 32] = sum;
    __syncthreads();
    sum = 0;
    for (int i = 0; i < 16; ++i)
        sum += red[i];
    const float inv = rsqrtf(sum / (float)K + eps);
    for (int64_t k = tid; k < K; k += 512) {
        const int64_t i = (int64_t)t * K + k;
        const float value = widen(x[i]) * inv * w[k];
        act[i] = bf16_from_f32(value);
        if (xn)
            xn[i] = value;
    }
}
__global__ void planes_kernel(const uint8_t *src, int64_t n, uint8_t *dst) {
    const int64_t b = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n)
        return;
    for (int j = 0; j < 32; ++j)
        dst[b * 32 + j] = src[b * 34 + 2 + j];
    dst[n * 32 + b * 2] = src[b * 34];
    dst[n * 32 + b * 2 + 1] = src[b * 34 + 1];
}
} // namespace

std::size_t act_bytes(int64_t K) {
    return (size_t)kRows * K * sizeof(uint16_t);
}
void pack(const float *x, int64_t ld, int64_t K, int T, void *act, void *stream) {
    if (T <= 0)
        return;
    require(K > 0 && ld >= K);
    pack_kernel<<<(unsigned)(((int64_t)T * K + 255) / 256), 256, 0, (cudaStream_t)stream>>>(x, ld, K, T,
                                                                                            (uint16_t *)act);
    checked(cudaGetLastError());
}
void norm_pack(const float *x, const float *w, float eps, int64_t K, int T, void *act, float *xn, void *stream) {
    if (T <= 0)
        return;
    require(K > 0);
    norm_kernel<<<T, 512, 0, (cudaStream_t)stream>>>(x, w, eps, K, (uint16_t *)act, xn);
    checked(cudaGetLastError());
}
void norm_pack(const uint16_t *x, const float *w, float eps, int64_t K, int T, void *act, float *xn, void *stream) {
    if (T <= 0)
        return;
    require(K > 0);
    norm_kernel<<<T, 512, 0, (cudaStream_t)stream>>>(x, w, eps, K, (uint16_t *)act, xn);
    checked(cudaGetLastError());
}
void q8_planes(const void *blocks, int64_t rows, int64_t K, void *planes, void *stream) {
    require(rows > 0 && K > 0 && K % 32 == 0);
    const int64_t n = rows * K / 32;
    planes_kernel<<<(unsigned)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>((const uint8_t *)blocks, n,
                                                                                 (uint8_t *)planes);
    checked(cudaGetLastError());
}
void plan_device(int) {}
void workspace_need(const Call &, std::size_t &partial, std::size_t &tickets) {
    partial = tickets = 0;
}
int k_chunk(Format f) {
    return f == Format::Nvfp4 ? 64 : f == Format::Q8 ? 32 : 1;
}
void gemm(const Call &c, const void *act, int T, const Workspace &, void *stream) {
    if (T <= 0)
        return;
    require(c.fmt == Format::Nvfp4 || c.fmt == Format::F8 || c.fmt == Format::Bf16 || c.fmt == Format::Q8);
    require(c.epi == Epilogue::Store || c.epi == Epilogue::Add || c.epi == Epilogue::AddBf16 ||
            c.epi == Epilogue::SwiGLU);
    require(c.n > 0 && c.n <= kMaxMatrices && c.K > 0 && c.K % k_chunk(c.fmt) == 0);
    require(!c.act_out || c.epi == Epilogue::SwiGLU);
    require(c.epi != Epilogue::SwiGLU || (c.n == 2 && c.m[0].rows == c.m[1].rows));
    const int count = c.epi == Epilogue::SwiGLU ? 1 : c.n;
    for (int m = 0; m < c.n; ++m) {
        require(c.m[m].w && c.m[m].rows > 0);
        require(c.fmt != Format::Nvfp4 || nvfp4p::fits(c.m[m].rows, c.K));
        require(!c.m[m].row_scales || c.fmt == Format::F8);
        if (m >= count)
            continue;
        require(c.m[m].ld_y >= c.m[m].rows);
        require(c.epi == Epilogue::AddBf16 ? c.m[m].y16 != nullptr : c.m[m].y != nullptr || c.act_out != nullptr);
        Call one = c;
        if (c.epi != Epilogue::SwiGLU) {
            one.n = 1;
            one.m[0] = c.m[m];
        }
        const unsigned rows_per_block = c.fmt == Format::Nvfp4 ? 8 : 4;
        const dim3 grid((unsigned)((c.m[m].rows + rows_per_block - 1) / rows_per_block), (unsigned)T);
        switch (c.fmt) {
        case Format::Nvfp4:
            product_kernel<Format::Nvfp4><<<grid, 128, 0, (cudaStream_t)stream>>>(one, (const uint16_t *)act, T);
            break;
        case Format::F8:
            if (c.epi == Epilogue::Store && T >= 2 && T <= 4 && fp8_wide(one.m[0], act, c.K)) {
                const dim3 shared_grid(grid.x);
                if (T == 2) fp8_rows_kernel<2><<<shared_grid, 128, 0, (cudaStream_t)stream>>>(one, (const uint16_t*)act);
                else if (T == 3) fp8_rows_kernel<3><<<shared_grid, 128, 0, (cudaStream_t)stream>>>(one, (const uint16_t*)act);
                else fp8_rows_kernel<4><<<shared_grid, 128, 0, (cudaStream_t)stream>>>(one, (const uint16_t*)act);
            } else product_kernel<Format::F8><<<grid, 128, 0, (cudaStream_t)stream>>>(one, (const uint16_t *)act, T);
            break;
        case Format::Bf16:
            product_kernel<Format::Bf16><<<grid, 128, 0, (cudaStream_t)stream>>>(one, (const uint16_t *)act, T);
            break;
        case Format::Q8:
            product_kernel<Format::Q8><<<grid, 128, 0, (cudaStream_t)stream>>>(one, (const uint16_t *)act, T);
            break;
        }
        checked(cudaGetLastError());
    }
}
} // namespace basalt::kernels::wgemm
