#include "basalt/dense/model.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "device.hpp"
#include <algorithm>
#include <cmath>

using namespace basalt;

int run_case(bool active_ffn) {
    constexpr int H = 5120, F = 17408, Vocab = 128, State = 128, Hk = 16, Hv = 48;
    constexpr int Value = State * Hv, Channels = (2 * Hk + Hv) * State;
    dense::Geometry g;
    g.n_layers = 2;
    g.n_embd = H;
    g.n_ff = F;
    g.n_vocab = Vocab;
    g.n_head = 24;
    g.n_kv = 4;
    g.head_dim = 256;
    g.rope.rot = 64;
    g.rope.theta = 10000000;
    g.gdn_state = State;
    g.gdn_k_heads = Hk;
    g.gdn_v_heads = Hv;
    g.gdn_conv = 4;
    g.kinds = {dense::Mixer::Gdn, dense::Mixer::Attention};
    g.context_length = 64;
    dense::Options o;
    o.max_context = 64;
    o.kv_pool = false;
    o.arch = "session-test";
    std::string err;
    bool ok = g.check().empty();
    for (int field = 0; field < 5; ++field) {
        auto bad = o;
        if (field == 0)
            bad.draft = true;
        if (field == 1)
            bad.drafter = dense::Drafter::Block;
        if (field == 2)
            bad.spec = 16;
        if (field == 3)
            bad.vision = true;
        if (field == 4)
            bad.kv_int8 = true;
        ok &= !dense::make_model(g, {}, bad, err) && !err.empty();
    }
    auto routed = g;
    routed.moe_experts = 8;
    routed.moe_used = 2;
    routed.moe_ff = 512;
    ok &= !routed.check().empty();
    DeviceBuffer<uint8_t> zero(size_t(H) * F), head(size_t(H) * Vocab);
    DeviceBuffer<uint8_t> gate(active_ffn ? size_t(H) * F : 0), down(active_ffn ? size_t(H) * F : 0);
    DeviceBuffer<float> ffn_scale(1);
    DeviceBuffer<float> ones(H), conv(Channels * 4);
    DeviceBuffer<uint16_t> embedding(size_t(H) * Vocab);
    cuda_check(cudaMemset(zero.p, 0, zero.count));
    cuda_check(cudaMemset(conv.p, 0, conv.count * sizeof(float)));
    ones.put(std::vector<float>(H, 1));
    ffn_scale.put({1.0f / 32});
    if (active_ffn) {
        std::vector<uint8_t> codes(size_t(H) * F, 0);
        for (int row = 0; row < Vocab; ++row)
            codes[size_t(row) * H + row] = 0x38;
        gate.put(codes);
        std::fill(codes.begin(), codes.end(), 0);
        for (int row = 0; row < Vocab; ++row)
            codes[size_t(row) * F + row] = 0x38;
        down.put(codes);
    }
    std::vector<uint8_t> head_codes(head.count, 0);
    std::vector<uint16_t> embedding_bits(embedding.count, 0);
    for (int token = 0; token < Vocab; ++token) {
        head_codes[size_t(token) * H + token] = 0x40;
        embedding_bits[size_t(token) * H + token] = 0x3f00;
        if (active_ffn)
            embedding_bits[size_t(token) * H + (token + 1) % Vocab] = 0x3e80;
    }
    head.put(head_codes);
    embedding.put(embedding_bits);
    cuda_check(cudaDeviceSynchronize());
    auto matrix = [&](int n, int k) { return dense::Linear{44, zero.p, n, k, ones.p}; };
    dense::Layer gd;
    gd.kind = dense::Mixer::Gdn;
    gd.attn_norm = ones.p;
    gd.ffn_norm = ones.p;
    gd.qkv = matrix(Channels, H);
    gd.z = matrix(Value, H);
    gd.out = matrix(H, Value);
    gd.w_ab = reinterpret_cast<const uint16_t *>(zero.p);
    gd.dt = conv.p;
    gd.ssm_a = conv.p;
    gd.conv = conv.p;
    gd.gamma = ones.p;
    gd.gate = matrix(F, H);
    gd.up = matrix(F, H);
    gd.down = matrix(H, F);
    if (active_ffn) {
        gd.gate = {44, gate.p, F, H, ffn_scale.p};
        gd.up = gd.gate;
        gd.down = {44, down.p, H, F, ffn_scale.p};
    }
    auto at = gd;
    at.kind = dense::Mixer::Attention;
    at.q = matrix(2 * 24 * 256, H);
    at.k = matrix(4 * 256, H);
    at.v = matrix(4 * 256, H);
    at.o = matrix(H, 24 * 256);
    at.q_norm = ones.p;
    at.k_norm = ones.p;
    dense::Weights weights;
    weights.layers = {gd, at};
    weights.embd = embedding.p;
    weights.out_norm = ones.p;
    weights.head = {44, head.p, Vocab, H, ones.p};
    auto model = dense::make_model(g, weights, o, err);
    if (!model) {
        std::printf("model: %s\n", err.c_str());
        return 1;
    }
    auto session = dense::make_session(*model, err);
    if (!session) {
        std::printf("session: %s\n", err.c_str());
        return 1;
    }
    if (const auto result = session->prepare(); !result.ok()) {
        std::printf("prepare: %s\n", result.message.c_str());
        return 1;
    }
    const int32_t prompt[] = {1, 2, 3};
    model::PrefillRequest prefill;
    prefill.tokens = prompt;
    prefill.n_tokens = 3;
    prefill.total_tokens = 3;
    if (const auto result = session->prefill_chunk(prefill); !result.ok()) {
        std::printf("prefill: %s\n", result.message.c_str());
        return 1;
    }
    const auto bf16 = [](float x) { return kernels::f32_from_bf16(kernels::bf16_from_f32(x)); };
    double max_error = 0;
    double min_active_change = 1e100;
    for (int step = 0; step < 4; ++step) {
        const int32_t input = 4 + step;
        int32_t next = -1;
        std::vector<float> logits(Vocab);
        model::DecodeRequest decode;
        decode.tokens = &input;
        decode.n_tokens = 1;
        decode.pos = 3 + step;
        decode.next_token = &next;
        decode.logits = logits.data();
        if (const auto result = session->decode_window(decode); !result.ok()) {
            std::printf("decode: %s\n", result.message.c_str());
            return 1;
        }
        ok &= next == input;
        std::vector<float> expected(H, 0);
        expected[input] = 0.5f;
        if (active_ffn)
            expected[(input + 1) % Vocab] = 0.25f;
        const auto inverse_rms = [&] {
            double squares = 0;
            for (float x : expected)
                squares += double(x) * x;
            return float(1 / std::sqrt(squares / H + g.eps));
        };
        const float initial_rms = inverse_rms();
        const float unchanged = 2 * bf16(expected[input] * initial_rms);
        if (active_ffn)
            for (int layer = 0; layer < g.n_layers; ++layer) {
                const float inv = inverse_rms();
                for (int token = 0; token < Vocab; ++token) {
                    const float projected = bf16(expected[token] * inv) / 32;
                    const float hidden = bf16(projected / (1 + std::exp(-projected)) * projected);
                    expected[token] = bf16(expected[token] + hidden / 32);
                }
            }
        const float inv = inverse_rms();
        for (int token = 0; token < Vocab; ++token) {
            const double want = 2 * bf16(expected[token] * inv);
            max_error = std::max(max_error, std::abs(double(logits[token]) - want));
            ok &= std::isfinite(logits[token]) && std::abs(double(logits[token]) - want) < 0.0001;
        }
        if (active_ffn)
            min_active_change = std::min(min_active_change, std::abs(double(logits[input]) - unchanged));
    }
    if (active_ffn)
        ok &= min_active_change > 1;
    std::printf("native two-layer session: active_ffn=%d, prompt, four decode calls, CPU logits max_abs=%.8g, "
                "minimum active logit change=%.8g, refusals: %s\n",
                int(active_ffn), max_error, active_ffn ? min_active_change : 0, ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}

int main() {
    if (!turing_device())
        return 77;
    const int zero = run_case(false);
    const int active = run_case(true);
    return zero || active ? 1 : 0;
}
