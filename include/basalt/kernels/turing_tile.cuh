#pragma once
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/fp_quant_bits.cuh"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/kernels/silu.cuh"
#include <cuda_fp16.h>
#include <mma.h>
namespace basalt::kernels::turing_tile {
namespace wm = nvcuda::wmma;
using namespace basalt::kernels;
constexpr int Tile = 32, Step = 64;
enum class Encoding { Nvfp4, F8 };
enum class Out { Store, Add, Bf16, AddBf16, SwiGLU };
struct Params {
    const uint8_t *w;
    const uint8_t *up;
    const uint8_t *act;
    const float *scale;
    const float *up_scale;
    const float *gs;
    void *dst;
    float *amax;
    int64_t N, K, T, ld;
};
template <bool Paired> struct alignas(32) Shared {
    half w[Tile * Step], x[Tile * Step], up[Paired ? Tile * Step : 1];
    alignas(32) float out[Paired ? 2 : 1][4][256];
};
template <Encoding F> __device__ half weight(const uint8_t *w, int64_t N, int64_t K, int64_t r, int64_t k) {
    if constexpr (F == Encoding::F8)
        return __float2half_rn(quant_bits::e4m3(w[r * K + k]));
    const uint8_t b = w[r * (K / 2) + k / 2];
    const float v = quant_bits::e2m1(k & 1 ? b >> 4 : b & 15) *
                    quant_bits::e4m3(w[nvfp4p::scale_offset(N, K) + nvfp4p::scale_index(r, k / 16, K)]);
    return __float2half_rn(v);
}
template <Encoding F> __device__ half activation(const Params &p, int64_t t, int64_t k) {
    if (t >= p.T)
        return __float2half_rn(0);
    if constexpr (F == Encoding::F8)
        return __float2half_rn(quant_bits::e4m3(p.act[t * p.K + k]));
    const uint8_t b = p.act[t * (p.K / 2) + k / 2];
    const int64_t group = k / 16, tile = (t / 256) * (p.K / 256) + group / 16;
    const uint8_t scale = p.act[p.T * (p.K / 2) + tile * 4096 + (t % 256) * 16 + group % 16];
    return __float2half_rn(quant_bits::e2m1(k & 1 ? b >> 4 : b & 15) * quant_bits::e4m3(scale));
}
template <Out O, Encoding F>
__device__ void product_stage(const Params &p, int row_block, int token_block, int thread,
                              Shared<O == Out::SwiGLU> &sm) {
    constexpr bool Paired = O == Out::SwiGLU;
    const int warp = thread / 32, lane = thread % 32, wr = warp / 2, wt = warp % 2;
    const int64_t r0 = (int64_t)row_block * Tile, t0 = (int64_t)token_block * Tile;
    wm::fragment<wm::accumulator, 16, 16, 16, float> accum, up_accum;
    wm::fill_fragment(accum, 0.0f);
    if constexpr (Paired)
        wm::fill_fragment(up_accum, 0.0f);
    for (int64_t k0 = 0; k0 < p.K; k0 += Step) {
        for (int i = thread; i < Tile * Step; i += 128) {
            const int r = i / Step, k = i % Step;
            sm.w[i] = weight<F>(p.w, p.N, p.K, r0 + r, k0 + k);
            sm.x[i] = activation<F>(p, t0 + r, k0 + k);
            if constexpr (Paired)
                sm.up[i] = weight<F>(p.up, p.N, p.K, r0 + r, k0 + k);
        }
        __syncthreads();
        for (int k = 0; k < Step; k += 16) {
            wm::fragment<wm::matrix_a, 16, 16, 16, half, wm::row_major> a;
            wm::fragment<wm::matrix_b, 16, 16, 16, half, wm::col_major> b;
            wm::load_matrix_sync(a, sm.w + wr * 16 * Step + k, Step);
            wm::load_matrix_sync(b, sm.x + wt * 16 * Step + k, Step);
            wm::mma_sync(accum, a, b, accum);
            if constexpr (Paired) {
                wm::load_matrix_sync(a, sm.up + wr * 16 * Step + k, Step);
                wm::mma_sync(up_accum, a, b, up_accum);
            }
        }
        __syncthreads();
    }
    wm::store_matrix_sync(sm.out[0][warp], accum, 16, wm::mem_row_major);
    if constexpr (Paired)
        wm::store_matrix_sync(sm.out[1][warp], up_accum, 16, wm::mem_row_major);
    __syncwarp();
    for (int i = lane; i < 256; i += 32) {
        const int64_t t = t0 + wt * 16 + i % 16, r = r0 + wr * 16 + i / 16;
        if (t >= p.T)
            continue;
        const float matrix_scale = p.scale ? *p.scale : 1.0f;
        float v;
        if constexpr (F == Encoding::F8)
            v = __fmul_rn(__fmul_rn(sm.out[0][warp][i], p.gs[t]), matrix_scale);
        else
            v = __fmul_rn(sm.out[0][warp][i], __fmul_rn(p.gs[t], matrix_scale));
        const int64_t dst = t * p.ld + r;
        if constexpr (Paired) {
            const float u = __fmul_rn(sm.out[1][warp][i], __fmul_rn(p.gs[t], *p.up_scale));
            v = __fmul_rn(silu_quotient(v), u);
        }
        if constexpr (O == Out::Add)
            v = __fadd_rn(static_cast<float *>(p.dst)[dst], v);
        if constexpr (O == Out::AddBf16)
            v = __fadd_rn(f32_from_bf16(static_cast<uint16_t *>(p.dst)[dst]), v);
        if constexpr (O == Out::Bf16 || O == Out::AddBf16 || Paired) {
            const uint16_t bits = bf16_from_f32(v);
            static_cast<uint16_t *>(p.dst)[dst] = bits;
            if constexpr (Paired)
                if (p.amax)
                    atomicMax(reinterpret_cast<int *>(p.amax + t), __float_as_int(fabsf(f32_from_bf16(bits))));
        } else
            static_cast<float *>(p.dst)[dst] = v;
    }
}
} // namespace basalt::kernels::turing_tile
