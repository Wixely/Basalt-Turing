// src/kernels/cuda/gqa_prompt_f16.cuh - the prompt attention of gqa_attn.cu over the fp16 cache.
#pragma once

#include "gqa_decode.cuh"
#include "gqa_mma.cuh"
#include "gqa_prompt_common.cuh"

#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_cells.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace basalt::kernels {
namespace {

// ---------------------------------------------------------------- prompt, fp16 cache
// Block (query tile, KV head): its 96 rows are the tile's positions times the KV group's query heads (head fastest), so
// a K/V tile is read once for every head of the group.  Warp w owns rows 16 w .. 16 w + 15.  Cells stream in tiles of
// 32.  QK^T on fp16 tensor cores with fp32 accumulation; P V on fp16 tensor cores accumulating each 32-cell tile in
// fp16, added to the fp32 output.  Online softmax in fp32.
constexpr int PNW = 6;
constexpr int PROWS = 16 * PNW, PBN = 32;
constexpr int LDH = HD + 8;    // padded fp16 row (halves)

struct PromptSmem16 {
    __half q[PROWS][LDH];
    __half k[PBN][LDH];
    __half v[PBN][LDH];
};
#if BASALT_CUDA_CC == 75
struct PromptCompactSmem16 {
    __half k[PBN][HD];
    __half v[PBN][HD];
};

__device__ __forceinline__ unsigned prompt_kv_cell(unsigned tile, int row, int col) {
    return tile + 2 * (row * HD + (col ^ ((row & 7) * 8)));
}
__device__ __forceinline__ void prompt_copy16(unsigned dst, const void* src, bool ok) {
    uint4 v = make_uint4(0, 0, 0, 0);
    if (ok) v = *reinterpret_cast<const uint4*>(src);
    asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};" ::
                 "r"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
template<class IO>
__device__ __forceinline__ float2 prompt_load2(const IO* p) {
    if constexpr (std::is_same_v<IO, float>) return *reinterpret_cast<const float2*>(p);
    else return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
}
template<class IO>
__device__ __forceinline__ void prompt_store2(IO* p, float2 v) {
    if constexpr (std::is_same_v<IO, float>) *reinterpret_cast<float2*>(p) = v;
    else *reinterpret_cast<__nv_bfloat162*>(p) = __floats2bfloat162_rn(v.x, v.y);
}
template<bool Transpose>
__device__ __forceinline__ void prompt_ldsm(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned p) {
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(p));
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                     : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(p));
}
using PromptF16Smem = PromptCompactSmem16;
#else
using PromptF16Smem = PromptSmem16;
#endif

#if BASALT_CUDA_CC == 75
template<class IO>
__device__ __forceinline__ void prompt_f16_stage(const IO* __restrict__ q, const __half* __restrict__ kc,
                                                const __half* __restrict__ vc, int n_head, int n_kv,
                                                int64_t pos0, int64_t T, IO* __restrict__ out, KvFar far_kv,
                                                int64_t cs, PromptCompactSmem16& sm, int tid, int tile_x,
                                                int kvh, int tiles_x) {
    const int lane = tid & 31, warp = tid >> 5;
    const unsigned kt = smem_u32(&sm.k[0][0]), vt = smem_u32(&sm.v[0][0]);
    const int G = n_head / n_kv, PB = PROWS / G;
    const int64_t q0 = (int64_t) (tiles_x - 1 - tile_x) * PB;
#else
__global__ void __launch_bounds__(PNW * 32) prompt_f16_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                                              const __half* __restrict__ vc, int n_head, int n_kv,
                                                              int64_t pos0, int64_t T, float* __restrict__ out, KvFar far_kv,
                                                              int64_t cs) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    PromptSmem16& sm = *reinterpret_cast<PromptSmem16*>(smem_raw);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int G = n_head / n_kv, PB = PROWS / G;   // query heads per KV head, positions per tile
    const int kvh = blockIdx.y;
    const int64_t q0 = (int64_t) (gridDim.x - 1 - blockIdx.x) * PB;   // the longest tiles first
#endif
    const int64_t last_pos = min(T, q0 + PB) - 1;
    const int64_t cells = pos0 + last_pos + 1;
    const int g = lane >> 2, tq = lane & 3;
    const int ra = warp * 16 + g, rb = ra + 8;                         // this thread's two rows
    const int64_t pos_a = q0 + ra / G, pos_b = q0 + rb / G;
    const int head_a = kvh * G + ra % G, head_b = kvh * G + rb % G;

#if BASALT_CUDA_CC == 75
    unsigned qa[HD / 16][4];
#pragma unroll
    for (int k = 0; k < HD; k += 16) {
        float2 a = make_float2(0, 0), b = a, c = a, d = a;
        if (pos_a < T) {
            a = prompt_load2(q + (pos_a * n_head + head_a) * HD + k + 2 * tq);
            c = prompt_load2(q + (pos_a * n_head + head_a) * HD + k + 8 + 2 * tq);
        }
        if (pos_b < T) {
            b = prompt_load2(q + (pos_b * n_head + head_b) * HD + k + 2 * tq);
            d = prompt_load2(q + (pos_b * n_head + head_b) * HD + k + 8 + 2 * tq);
        }
        qa[k / 16][0] = pack_h2(a.x, a.y);
        qa[k / 16][1] = pack_h2(b.x, b.y);
        qa[k / 16][2] = pack_h2(c.x, c.y);
        qa[k / 16][3] = pack_h2(d.x, d.y);
    }
#else
    for (int i = tid; i < PROWS * HD / 4; i += PNW * 32) {
        const int r = i / (HD / 4), c = (i % (HD / 4)) * 4;
        const int64_t pos = q0 + r / G;
        const int head = kvh * G + r % G;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (pos < T) v = *reinterpret_cast<const float4*>(q + (pos * n_head + head) * HD + c);
        *reinterpret_cast<__half2*>(&sm.q[r][c]) = __floats2half2_rn(v.x, v.y);
        *reinterpret_cast<__half2*>(&sm.q[r][c + 2]) = __floats2half2_rn(v.z, v.w);
    }
#endif

    float o[HD / 8][4];
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m_a = kNeg, m_b = kNeg, l_a = 0.0f, l_b = 0.0f;
    const int n_tiles = (int) ((cells + PBN - 1) / PBN);

    for (int ti = 0; ti < n_tiles; ++ti) {
        const int64_t c0 = (int64_t) ti * PBN;
        __syncthreads();   // the previous tile is consumed (and the query tile is written)
        for (int i = tid; i < PBN * HD / 8; i += PNW * 32) {
            const int r = i / (HD / 8), c = (i % (HD / 8)) * 8;
            const bool ok = c0 + r < cells;
            int64_t cell = ok ? c0 + r : 0;
            const bool fa = kv_far(far_kv, cell);
#if BASALT_CUDA_CC == 75
            prompt_copy16(prompt_kv_cell(kt, r, c),
                 kv_head(fa ? (const __half*) far_kv.k : kc, fa ? 0 : cs, cell, n_kv, kvh, HD) + c, ok);
            prompt_copy16(prompt_kv_cell(vt, r, c),
                 kv_head(fa ? (const __half*) far_kv.v : vc, fa ? 0 : cs, cell, n_kv, kvh, HD) + c, ok);
#else
            cp16(&sm.k[r][c], kv_head(fa ? (const __half*) far_kv.k : kc, fa ? 0 : cs, cell, n_kv, kvh, HD) + c, ok);
            cp16(&sm.v[r][c], kv_head(fa ? (const __half*) far_kv.v : vc, fa ? 0 : cs, cell, n_kv, kvh, HD) + c, ok);
#endif
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::: "memory");
#endif
        __syncthreads();

        // S = Q K^T for the warp's 16 rows and the tile's 32 cells (four 8-cell tiles)
        float s[PBN / 8][4];
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n) s[n][0] = s[n][1] = s[n][2] = s[n][3] = 0.0f;
#pragma unroll
        for (int k = 0; k < HD; k += 16) {
#if BASALT_CUDA_CC == 75
            const unsigned a0 = qa[k / 16][0], a1 = qa[k / 16][1], a2 = qa[k / 16][2], a3 = qa[k / 16][3];
#else
            unsigned a0, a1, a2, a3;
            ldsm_x4(a0, a1, a2, a3, &sm.q[warp * 16 + (lane & 15)][k + (lane >> 4) * 8]);
#endif
#pragma unroll
            for (int n = 0; n < PBN / 8; n += 2) {
                unsigned b0, b1, b2, b3;
#if BASALT_CUDA_CC == 75
                prompt_ldsm<false>(b0, b1, b2, b3, prompt_kv_cell(kt, n * 8 + (lane & 7) + ((lane >> 4) << 3),
                                                     k + ((lane >> 3) & 1) * 8));
#else
                ldsm_x4(b0, b1, b2, b3, &sm.k[n * 8 + (lane & 7) + ((lane >> 4) << 3)][k + ((lane >> 3) & 1) * 8]);
#endif
                mma16816(s[n], a0, a1, a2, a3, b0, b1);
                mma16816(s[n + 1], a0, a1, a2, a3, b2, b3);
            }
        }
        // mask and online softmax: thread holds rows ra (s[n][0..1]) and rb (s[n][2..3])
        float mx_a = m_a, mx_b = m_b;
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int64_t cell = c0 + n * 8 + tq * 2 + (i & 1);
                const int64_t pos = i < 2 ? pos_a : pos_b;
                const bool vis = cell <= pos0 + pos && cell < cells;
                s[n][i] = vis ? s[n][i] * kScaleLog2 : kNeg;
                if (i < 2) mx_a = fmaxf(mx_a, s[n][i]);
                else mx_b = fmaxf(mx_b, s[n][i]);
            }
        mx_a = quad_max(mx_a);
        mx_b = quad_max(mx_b);
        const float sc_a = exp2f(m_a - mx_a), sc_b = exp2f(m_b - mx_b);
        m_a = mx_a;
        m_b = mx_b;
        float ps_a = 0.0f, ps_b = 0.0f;
#pragma unroll
        for (int n = 0; n < PBN / 8; ++n) {
            s[n][0] = s[n][0] <= kNeg ? 0.0f : exp2f(s[n][0] - m_a);
            s[n][1] = s[n][1] <= kNeg ? 0.0f : exp2f(s[n][1] - m_a);
            s[n][2] = s[n][2] <= kNeg ? 0.0f : exp2f(s[n][2] - m_b);
            s[n][3] = s[n][3] <= kNeg ? 0.0f : exp2f(s[n][3] - m_b);
            ps_a += s[n][0] + s[n][1];
            ps_b += s[n][2] + s[n][3];
        }
        l_a = l_a * sc_a + ps_a;
        l_b = l_b * sc_b + ps_b;
        // O = O * scale + P V, the tile's P V summed in fp16 on the tensor cores
        unsigned pa[PBN / 16][4];
#pragma unroll
        for (int j = 0; j < PBN / 16; ++j) {
            pa[j][0] = pack_h2(s[2 * j][0], s[2 * j][1]);
            pa[j][1] = pack_h2(s[2 * j][2], s[2 * j][3]);
            pa[j][2] = pack_h2(s[2 * j + 1][0], s[2 * j + 1][1]);
            pa[j][3] = pack_h2(s[2 * j + 1][2], s[2 * j + 1][3]);
        }
#pragma unroll
        for (int n = 0; n < HD / 8; n += 2) {
            unsigned d0[2] = {0u, 0u}, d1[2] = {0u, 0u};
#pragma unroll
            for (int j = 0; j < PBN / 16; ++j) {
                unsigned b0, b1, b2, b3;
                // V rows are cells (k), columns dims (n): transposed loads give the col-major B of dims n*8.., n*8+8..
#if BASALT_CUDA_CC == 75
                prompt_ldsm<true>(b0, b1, b2, b3, prompt_kv_cell(vt, j * 16 + (lane & 15), n * 8 + (lane >> 4) * 8));
#else
                ldsm_x4_t(b0, b1, b2, b3, &sm.v[j * 16 + (lane & 15)][n * 8 + (lane >> 4) * 8]);
#endif
                mma16816_h(d0, pa[j][0], pa[j][1], pa[j][2], pa[j][3], b0, b1);
                mma16816_h(d1, pa[j][0], pa[j][1], pa[j][2], pa[j][3], b2, b3);
            }
            const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&d0[0]));
            const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&d0[1]));
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&d1[0]));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&d1[1]));
            o[n][0] = fmaf(o[n][0], sc_a, e0.x); o[n][1] = fmaf(o[n][1], sc_a, e0.y);
            o[n][2] = fmaf(o[n][2], sc_b, e1.x); o[n][3] = fmaf(o[n][3], sc_b, e1.y);
            o[n + 1][0] = fmaf(o[n + 1][0], sc_a, f0.x); o[n + 1][1] = fmaf(o[n + 1][1], sc_a, f0.y);
            o[n + 1][2] = fmaf(o[n + 1][2], sc_b, f1.x); o[n + 1][3] = fmaf(o[n + 1][3], sc_b, f1.y);
        }
    }
    l_a = quad_sum(l_a);
    l_b = quad_sum(l_b);
    const float ia = l_a > 0.0f ? 1.0f / l_a : 0.0f, ib = l_b > 0.0f ? 1.0f / l_b : 0.0f;
#pragma unroll
    for (int n = 0; n < HD / 8; ++n) {
        const int col = n * 8 + tq * 2;
#if BASALT_CUDA_CC == 75
        if (pos_a < T) prompt_store2(out + (pos_a * n_head + head_a) * HD + col, make_float2(o[n][0] * ia, o[n][1] * ia));
        if (pos_b < T) prompt_store2(out + (pos_b * n_head + head_b) * HD + col, make_float2(o[n][2] * ib, o[n][3] * ib));
#else
        if (pos_a < T) *reinterpret_cast<float2*>(out + (pos_a * n_head + head_a) * HD + col) = make_float2(o[n][0] * ia, o[n][1] * ia);
        if (pos_b < T) *reinterpret_cast<float2*>(out + (pos_b * n_head + head_b) * HD + col) = make_float2(o[n][2] * ib, o[n][3] * ib);
#endif
    }
}

#if BASALT_CUDA_CC == 75
__global__ void __launch_bounds__(PNW * 32) prompt_f16_kernel(const float* __restrict__ q, const __half* __restrict__ kc,
                                                          const __half* __restrict__ vc, int n_head, int n_kv,
                                                          int64_t pos0, int64_t T, float* __restrict__ out, KvFar far_kv,
                                                          int64_t cs) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<PromptCompactSmem16*>(smem_raw);
    prompt_f16_stage(q, kc, vc, n_head, n_kv, pos0, T, out, far_kv, cs, sm, threadIdx.x, blockIdx.x, blockIdx.y, gridDim.x);
}
__device__ __forceinline__ void prompt_unpack_stage(KvInt8 q8, KvFar far_kv, int n_kv, __half* kc, __half* vc,
                                                    int64_t cell, int tid) {
    int64_t source_cell = cell;
    const KvInt8 cache = kv_far(far_kv, source_cell) ? far_kv.q8 : q8;
    for (int i = tid; i < n_kv * (HD / 8); i += 128) {
        const int head = i / (HD / 8), col = (i % (HD / 8)) * 8;
        const uint2 k = *reinterpret_cast<const uint2*>(kv_head(cache.k, cache.cs, source_cell, n_kv, head, HD) + col);
        const uint2 v = *reinterpret_cast<const uint2*>(kv_head(cache.v, cache.cs, source_cell, n_kv, head, HD) + col);
        const uint16_t ks = kv_head(cache.ks, cache.cs, source_cell, n_kv, head, HD / 64)[col / 64];
        const uint16_t vs = kv_head(cache.vs, cache.cs, source_cell, n_kv, head, HD / 64)[col / 64];
        const int64_t at = (cell * n_kv + head) * HD + col;
        *reinterpret_cast<uint4*>(kc + at) = kv8_half8(k, ks);
        *reinterpret_cast<uint4*>(vc + at) = kv8_half8(v, vs);
    }
}
__global__ void prompt_unpack_kernel(KvInt8 q8, KvFar far_kv, int n_kv, __half* kc, __half* vc) {
    prompt_unpack_stage(q8, far_kv, n_kv, kc, vc, blockIdx.x, threadIdx.x);
}
template<class IO>
__global__ void __launch_bounds__(PNW * 32) prompt_cache_kernel(const IO* __restrict__ q, const __half* kc, const __half* vc,
                                                            int n_head, int n_kv, int64_t pos0, int64_t T, IO* __restrict__ out) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    auto& sm = *reinterpret_cast<PromptCompactSmem16*>(smem_raw);
    prompt_f16_stage(q, kc, vc, n_head, n_kv, pos0, T, out, {}, 0, sm,
                     threadIdx.x, blockIdx.x, blockIdx.y, gridDim.x);
}
#endif

}  // namespace
}  // namespace basalt::kernels
