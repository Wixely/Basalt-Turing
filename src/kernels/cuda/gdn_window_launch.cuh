// the kernel for a block width: NJ = n_embd / 256
template<template<int, int> class K, int NJ, class L>
static void by_rows(int max_t, L launch) {
    if (max_t <= 2) launch(K<2, NJ>::f); else if (max_t <= 4) launch(K<4, NJ>::f); else if (max_t <= 8) launch(K<8, NJ>::f);
    else launch(K<16, NJ>::f);
}
template<template<int, int> class K, class L>
static void by_width(int n_embd, int max_t, L launch) {
    if (n_embd == 5120) by_rows<K, 20>(max_t, launch);
    else if (n_embd == 2048) by_rows<K, 8>(max_t, launch);
    else by_rows<K, 10>(max_t, launch);
}
template<int MAXT, int NJ> struct SplitK { static constexpr auto f = rec_split_kernel<MAXT, NJ>; };
#if BASALT_CUDA_CC != 75
template<int MAXT, int NJ> struct RecK { static constexpr auto f = rec_kernel<MAXT, NJ>; };
template<int MAXT, int NJ> struct SegK { static constexpr auto f = rec_seg_kernel<MAXT, NJ>; };
#else
template<int MAXT, int NJ> struct SegK { static constexpr auto f = rec_seg_plain_kernel<MAXT, NJ>; };
#endif

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
#if BASALT_CUDA_CC == 75
    if (a.tree_parent || n_tok > kDecMaxT || (!a.o && !a.y)) {
        basalt::log::error("basalt", "dec_gdn_rec: chain rows and raw output storage required");
        std::exit(1);
    }
    if ((n_tok == 3 || n_tok == 4) && a.n_embd == 5120 && a.h_v == 48 && a.h_k == 16 &&
        !a.nk && !a.stamps && !a.o) {
        rec_head_kernel<<<a.h_v, dim3(128, 4), 0, (cudaStream_t) stream>>>(a, n_tok);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec: %s", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    DecRecArgs split = a;
    if (!split.o) split.o = split.y;
    dec_gdn_rec_split(split, n_tok, stream);
    dec_gdn_rec_norm(split, n_tok, stream);
#else
    const bool wide_dense = a.n_embd == 5120 && n_tok <= 32;
    if (n_tok < 1 || (n_tok > kDecMaxT && !wide_dense) || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > 16 && a.n_embd == 5120) {
        constexpr size_t smem = sizeof(RecSmem<20, 32>);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(rec_tree32_kernel<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
            attr_set = true;
        }
        launch_pdl(rec_tree32_kernel<20>, grid, block, smem, s, a, n_tok);
    } else {
        by_width<RecK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec: %s", cudaGetErrorString(e)); std::exit(1); }
#endif
}

void dec_gdn_rec_seg(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, void* stream,
                     const SegDst* dst, size_t off_c, size_t off_hv) {
    if (n_rows < 1 || max_n < 1 || max_n > kDecMaxT || !rows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 ||
        a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (a.h_v * 4), (unsigned) n_rows), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    DecRecArgs call = a;
#if BASALT_CUDA_CC == 75
    if (!call.o) call.o = call.y;
    if (!call.o) { basalt::log::error("basalt", "dec_gdn_rec_seg: raw output storage required"); std::exit(1); }
#endif
    by_width<SegK>(a.n_embd, max_n, [&](auto k) { launch_pdl(k, grid, block, 0, s, call, rows, state_off, dst, off_c, off_hv); });
#if BASALT_CUDA_CC == 75
    launch_pdl(rec_seg_norm_kernel, dim3((unsigned) ((max_n * a.h_v + 3) / 4), (unsigned) n_rows),
               dim3(128), 0, s, call, rows, state_off, dst, off_c, off_hv);
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_seg: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_gates(const DecRecArgs& a, int n_tok, float* gates, void* stream) {
    if (n_tok < 1 || n_tok > kDecBatchRows || !gates || !dec_gdn_rec_supported(a.n_embd) || a.h_v < 1) {
        basalt::log::error("basalt", "dec_gdn_gates: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) ((n_tok + 3) / 4));
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.n_embd == 5120) launch_pdl(gates_kernel<20>, grid, dim3(128), 0, s, a, n_tok, gates);
    else if (a.n_embd == 2048) launch_pdl(gates_kernel<8>, grid, dim3(128), 0, s, a, n_tok, gates);
    else launch_pdl(gates_kernel<10>, grid, dim3(128), 0, s, a, n_tok, gates);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_gates: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_seg_split(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, int n_tok,
                           void* stream, const SegDst* dst, size_t off_c, size_t off_hv, const float* gates) {
    if (n_rows < 1 || max_n < 1 || max_n > kDecMaxT || n_tok < 1 || n_tok > kDecBatchRows || !rows || !a.o || !gates ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg_split: invalid arguments");
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const auto launch = [&](auto conv, auto rec) {
        launch_pdl(conv, dim3((unsigned) (a.h_k + a.h_v), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv,
                   gates, n_tok);
        launch_pdl(rec, dim3((unsigned) (a.h_v * 4), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv, gates,
                   n_tok);
    };
    if (max_n <= 2) launch(seg_conv_kernel<2>, rec_split_seg_kernel<2>);
    else if (max_n <= 4) launch(seg_conv_kernel<4>, rec_split_seg_kernel<4>);
    else if (max_n <= 8) launch(seg_conv_kernel<8>, rec_split_seg_kernel<8>);
    else launch(seg_conv_kernel<16>, rec_split_seg_kernel<16>);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_seg_split: %s", cudaGetErrorString(e)); std::exit(1); }
    dec_gdn_rec_norm(a, n_tok, stream);
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    if (n_tok < 1 || n_tok > kDecMaxT || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || !a.o ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec_split: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    by_width<SplitK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_split: %s", cudaGetErrorString(e)); std::exit(1); }
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((n_tok * mapped_heads(a) + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { basalt::log::error("basalt", "dec_gdn_rec_norm: %s", cudaGetErrorString(e)); std::exit(1); }
}
