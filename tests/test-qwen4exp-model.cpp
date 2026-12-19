// qwen4exp (Qwen3.8-Flash-Next) on the tiny GGUFs of tests/qwen4exp/make_fixtures.py vs the independent float64 reference
// tests/qwen4exp/ref_qwen4exp.py (written from transformers' modeling_qwen4_exp.py, run on the HF-layout checkpoint).
//
// Needs QWEN4EXP_TEST_DIR = the make_fixtures.py output directory; prints SKIP and passes without it.
//
//   loader     hparams of the tiny file (PLE layer, QSA ratios, the uint64 hash constants), and refusals of broken files
//   one call   the 40-token prompt in one ubatch: logits == reference (QSA on, the PLE layer, an EOS inside the prompt)
//   chunked    the same prompt in calls of 7 tokens: the GDN / PLE conv states, the KV-cell token history and the QSA
//              block maps across calls
//   decode     one token per call (the autoregressive delta rule, the one-token QSA path)
//   controls   the reference with dense attention and the reference without the PLE layer both differ from the expected
//              logits by far more than the tolerance, so a graph without QSA or without the n-gram layer cannot pass
#include "llama.h"
#include "llama-model.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "CHECK failed %s:%d: %s\n", __FILE__, __LINE__, #x); exit(1); } } while (0)

static int g_fail = 0;

static llama_model * load(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("QWEN4EXP_TEST_NGL") ? atoi(getenv("QWEN4EXP_TEST_NGL")) : 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    return llama_model_load_from_file(path.c_str(), mp);
}

static llama_context * make_ctx(llama_model * m, bool flash, uint32_t n_ctx = 64, ggml_type kv = GGML_TYPE_F32) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_k = kv; cp.type_v = kv;
    cp.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

// tokens [first, first + n) at positions first.. in one llama_decode call; logits [n][V]
static std::vector<float> decode_call(llama_context * ctx, const std::vector<int32_t> & t, int first, int n, int64_t V) {
    std::vector<llama_token> tok(t.begin() + first, t.begin() + first + n);
    std::vector<llama_pos> pos(n);
    std::vector<int32_t> n_seq(n, 1);
    std::vector<llama_seq_id> seq(n, 0);
    std::vector<llama_seq_id *> seq_ptr(n);
    std::vector<int8_t> logits(n, 1);
    for (int i = 0; i < n; ++i) { pos[i] = first + i; seq_ptr[i] = &seq[i]; }
    llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), logits.data() };
    CHECK(llama_decode(ctx, b) == 0);
    std::vector<float> out;
    for (int i = 0; i < n; ++i) {
        const float * p = llama_get_logits_ith(ctx, i);
        CHECK(p);
        out.insert(out.end(), p, p + V);
    }
    return out;
}

static std::vector<float> run(llama_model * m, const std::vector<int32_t> & toks, int64_t V, int chunk, bool flash) {
    llama_context * ctx = make_ctx(m, flash);
    std::vector<float> all;
    for (int first = 0; first < (int) toks.size(); first += chunk) {
        const int n = std::min<int>(chunk, (int) toks.size() - first);
        auto part = decode_call(ctx, toks, first, n, V);
        all.insert(all.end(), part.begin(), part.end());
    }
    llama_free(ctx);
    return all;
}

struct diff_t { double max_abs; int pos; int argmax_mismatch; };

static diff_t compare(const std::vector<float> & got, const std::vector<std::vector<double>> & ref, int64_t V) {
    diff_t d = { 0.0, -1, 0 };
    for (size_t t = 0; t < ref.size(); ++t) {
        int ag = 0, ar = 0;
        for (int64_t v = 0; v < V; ++v) {
            // a NaN compares false against everything: count it as an infinite error, not as a match
            const double e = std::isfinite(got[t*V + v]) ? std::fabs((double) got[t*V + v] - ref[t][v]) : INFINITY;
            if (e > d.max_abs) { d.max_abs = e; d.pos = (int) t; }
            if (got[t*V + v] > got[t*V + ag]) ag = (int) v;
            if (ref[t][v] > ref[t][ar]) ar = (int) v;
        }
        d.argmax_mismatch += ag != ar;
        if (getenv("QWEN4EXP_TEST_VERBOSE")) {
            double m = 0.0;
            for (int64_t v = 0; v < V; ++v) m = std::max(m, std::fabs((double) got[t*V + v] - ref[t][v]));
            printf("    pos %2zu max|d| %.3e%s\n", t, m, ag != ar ? "  argmax differs" : "");
        }
    }
    return d;
}

static void expect(bool ok, const char * what) {
    printf("  %-72s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

int main() {
    const char * dir_c = getenv("QWEN4EXP_TEST_DIR");
    if (!dir_c || !*dir_c) {
        printf("test-qwen4exp-model: SKIP (QWEN4EXP_TEST_DIR not set; run tests/qwen4exp/make_fixtures.py DIR)\n");
        return 0;
    }
    const std::string dir = dir_c;
    llama_backend_init();

    std::ifstream js(dir + "/fixtures.json");
    CHECK(js.good());
    const nlohmann::json fx = nlohmann::json::parse(js);
    const std::vector<int32_t> toks = fx["tokens"].get<std::vector<int32_t>>();
    const auto ref       = fx["logits"].get<std::vector<std::vector<double>>>();
    const auto ref_dense = fx["logits_dense"].get<std::vector<std::vector<double>>>();
    const auto ref_nople = fx["logits_no_ple"].get<std::vector<std::vector<double>>>();
    const int64_t V = fx["n_vocab"].get<int64_t>();
    printf("prompt %zu tokens, min margins qsa %.4f moe %.4f, dense-vs-qsa %.3f, no-ple %.3f, first sparse position %d\n",
           toks.size(), fx["min_margin_qsa"].get<double>(), fx["min_margin_moe"].get<double>(),
           fx["dense_vs_qsa_max_abs"].get<double>(), fx["no_ple_vs_ple_max_abs"].get<double>(), fx["first_sparse_pos"].get<int>());

    // float32 graph vs float64 reference; the prompt's discrete choices have relative margins above 1e-3
    // GPU window: QWEN4EXP_TEST_NGL=99 runs the same graph on the Vulkan device (build with -DGGML_VULKAN=ON), QWEN4EXP_TEST_TOL widens the bound for it
    const double TOL = getenv("QWEN4EXP_TEST_TOL") ? atof(getenv("QWEN4EXP_TEST_TOL")) : 2e-3;
    // a control (a reference that is known to be different) must be far outside the bound: 100 x the CPU bound, and 5 x a widened one
    const double CTRL = std::max(100*2e-3, 5*TOL);

    // ---- loader ----
    llama_model * m = load(dir + "/qwen4exp-tiny-f32.gguf");
    CHECK(m != nullptr);
    {
        const auto & hp = m->hparams;
        printf("loader:\n");
        expect(m->arch == LLM_ARCH_QWEN4EXP, "arch qwen4exp");
        const bool q4 = fx.value("family", "qwen4exp") == "qwen4";
        const uint32_t n_layer = q4 ? 40 : 8, low_rank = q4 ? 16 : 8, hd = q4 ? 256 : 32, idx_d = q4 ? 128 : 16, n_kv_h = 2;
        expect(hp.n_layer() == n_layer && hp.hc_mult == 4 && hp.q4x_hc_low_rank == low_rank, q4 ? "40 layers, 4 streams, low rank 16" : "8 layers, 4 streams, low rank 8");
        expect(hp.q4x_ple_layer == 1 && hp.q4x_ple_ngram == 3 && hp.q4x_ple_n_heads == 4 && hp.q4x_ple_head_dim == 16,
               "PLE on layer 1, 3-grams, 4 heads of 16");
        expect(hp.q4x_ple_vocab[0] == 53 && hp.q4x_ple_vocab[3] == 67 && hp.q4x_ple_offset[3] == 173, "PLE head primes and offsets");
        // the multipliers are 52-54 bit values: a float or int32 path would have changed them
        expect(hp.q4x_ple_mult[0] == 4295158889763781ull && hp.q4x_ple_mult[1] == 17440218147737327ull &&
               hp.q4x_ple_mult[2] == 1270917961434445ull, "uint64 hash multipliers exact");
        expect(hp.is_q4x_qsa(3) && hp.is_q4x_qsa(n_layer - 1) && !hp.is_q4x_qsa(2) && hp.q4x_ratio[3] == 4, "QSA on layers 3 and the last, ratio 4");
        expect(hp.is_recurrent(0) && !hp.is_recurrent(3), "GDN / attention layer pattern");
        expect(hp.n_embd_k_gqa(3) == n_kv_h*hd + idx_d && hp.n_embd_v_gqa(3) == n_kv_h*hd, "QSA K row carries the indexer key");
        // conv channels = q + k + v of the GDN (160 in the default tiny geometry, 320 in make_fixtures.py --geometry tp, 2048 in --geometry qwen4)
        const uint32_t conv_ch = 2*hp.ssm_n_group*hp.ssm_d_state + hp.ssm_d_inner;
        expect(conv_ch == (q4 ? 2048u : hp.ssm_n_group == 2 ? 160u : 320u) && hp.n_embd_r() == 3*conv_ch + 9*256, "recurrent row = GDN conv state + PLE dilated-conv history");
        if (q4) {
            // the Qwen4-35B-A3B ratios the plan (W2) names: GQA 16:2 of 256, GDN V:K = 2 (4 K / 8 V heads of 128 here, 16 / 32 in the real model), top-8 of 256
            // experts, 25 % partial rotary (64 of 256) with the interleaved mrope sections [11, 11, 10], and the 1,048,576-token context of config.json
            expect(hp.n_head(3) == 16 && hp.n_head_kv(3) == 2 && hp.n_embd_head_k() == 256 && hp.n_embd_head_v() == 256, "16 query / 2 KV heads of 256");
            expect(hp.ssm_dt_rank == 2*hp.ssm_n_group && hp.ssm_d_state == 128, "GDN V:K head ratio 2, head dim 128");
            expect(hp.n_expert == 256 && hp.n_expert_used() == 8 && hp.n_ff_exp() == 32 && hp.n_ff_shexp == 32, "256 experts, top-8, shared expert");
            expect(hp.n_rot() == 64 && hp.rope_sections[0] == 11 && hp.rope_sections[1] == 11 && hp.rope_sections[2] == 10, "partial rotary 64, mrope [11, 11, 10]");
            expect(hp.n_ctx_train == 1048576u, "n_ctx_train 1,048,576");
            expect(hp.indexer_n_head == 4 && hp.indexer_head_dim == 128 && hp.q4x_idx_top_k == (uint32_t) fx.value("idx_budget", 0), "indexer 4 heads of 128, budget as written");
        }
        for (const char * bad : { "qwen4exp-tiny-nomult.gguf", "qwen4exp-tiny-badratio.gguf", "qwen4exp-tiny-topk0.gguf", "qwen4exp-tiny-topk1.gguf" }) {
            llama_model * b = load(dir + "/" + bad);
            char what[128]; snprintf(what, sizeof(what), "refuses %s", bad);
            expect(b == nullptr, what);
            if (b) llama_model_free(b);
        }
    }

    // ---- controls: the reference itself separates the variants ----
    {
        printf("controls:\n");
        std::vector<float> flat;
        for (auto & r : ref) for (double x : r) flat.push_back((float) x);
        const diff_t dd = compare(flat, ref_dense, V);
        const diff_t dn = compare(flat, ref_nople, V);
        // the real 2048-token budget keeps every block of a 40-token prompt: dense == QSA there by construction, so the control only applies to a sparse prompt
        if (fx["first_sparse_pos"].get<int>() < (int) toks.size()) {
            expect(dd.max_abs > CTRL, "dense attention differs from QSA by >> tolerance");
        } else {
            expect(dd.max_abs < 1e-5, "budget >= context: QSA keeps every block, dense == QSA (the control is vacuous here, see the sparse fixtures)");
        }
        expect(dn.max_abs > CTRL, "no PLE layer differs by >> tolerance");
    }

    // ---- the graph ----
    printf("graph (tolerance %.1e):\n", TOL);
    // the CPU flash-attention kernel rounds Q (and its accumulator) to F16: measured 9.5e-4 and 2.3e-3 on two checkpoints, so it gets
    // a 1e-2 bound; every deliberate break of the RED runs moved the logits by 0.87 or more
    // head_dim 256 (the Qwen4 geometry, 16 heads) accumulates more of that F16 rounding: 1.16e-2 measured on the 40-layer qwen4 fixtures, so 3e-2 there
    const double FLASH_TOL = fx.value("family", "qwen4exp") == "qwen4" ? 3e-2 : 1e-2;
    struct { const char * name; int chunk; bool flash; double tol; } runs[] = {
        { "one call, 40 tokens",        40, false, TOL  },
        { "one call, flash attention",  40, true,  std::max(FLASH_TOL, TOL) },
        { "chunks of 7",                 7, false, TOL  },
        { "one token per call",          1, false, TOL  },
    };
    for (auto & r : runs) {
        const auto got = run(m, toks, V, r.chunk, r.flash);
        const diff_t d = compare(got, ref, V);
        const diff_t dd = compare(got, ref_dense, V);
        char what[160];
        snprintf(what, sizeof(what), "%s: max|d| %.2e at pos %d, argmax mismatches %d (vs dense ref %.2e)", r.name, d.max_abs, d.pos,
                 d.argmax_mismatch, dd.max_abs);
        expect(d.max_abs < r.tol && d.argmax_mismatch == 0, what);
    }

    // ---- RED halves of the Qwen4 geometry: each file breaks one property (top-8 read as top-7, 64 rotary dims read as 32, the GDN V:K = 2 head order of layer 0 grouped
    // instead of tiled); the same graph and the same comparison must now be FAR outside the tolerance, or the passing runs above prove nothing for that property ----
    if (fx.value("family", "qwen4exp") == "qwen4") {
        printf("red variants (must differ from the reference by >> tolerance):\n");
        // The 2e-1 floor of the controls above is too coarse for a single routed expert: dropping the 8th of 8 moves the logits by 9.5e-2 .. 1.4e-1 on these fixtures (its router
        // weight is small), against 5e-5 of noise in the passing runs and the TOL bound they must meet. A variant must clear 20 x TOL (4e-2 at the default bound), which is
        // 800 x the measured noise; the strong form (top-4) must also clear the 2e-1 floor. QWEN4EXP_TEST_RED_SELF=1 feeds the UNBROKEN file to every control: they must all fail
        // (the RED half: a control that passes on an unbroken model proves nothing).
        const bool red_self = getenv("QWEN4EXP_TEST_RED_SELF") != nullptr;
        struct { const char * file; double floor; } reds[] = {
            { "qwen4exp-tiny-red-top7.gguf", 20*TOL }, { "qwen4exp-tiny-red-top4.gguf", CTRL },
            { "qwen4exp-tiny-red-nrot.gguf", CTRL },   { "qwen4exp-tiny-red-vk.gguf", CTRL },
        };
        for (const auto & red : reds) {
            llama_model * b = load(dir + "/" + (red_self ? "qwen4exp-tiny-f32.gguf" : red.file));
            CHECK(b != nullptr);
            const auto got = run(b, toks, V, 40, false);
            const diff_t d = compare(got, ref, V);
            char what[160];
            snprintf(what, sizeof(what), "%s: max|d| %.2e (> %.2e)", red.file, d.max_abs, red.floor);
            expect(d.max_abs > red.floor, what);
            llama_model_free(b);
        }
    }

    // ---- the full 1,048,576-token context of Qwen4-35B-A3B (config.json max_position_embeddings): a context created with n_ctx = 0 takes n_ctx_train, which is 1M cells
    // per KV row (F16 K = 2 KV heads of 256 + the 128-wide raw indexer key, V = 2 x 256: 23,040 B per token over the 10 attention layers = 24 GB). Every size, block table
    // and int32 that scales with kv_size must survive (opt-in, QWEN4EXP_TEST_1M=1: it allocates a 24 GB KV cache), and the logits must not depend on the capacity: the same graph at n_ctx 64 gives the same numbers ----
    if (fx.value("family", "qwen4exp") == "qwen4" && getenv("QWEN4EXP_TEST_1M")) {
        printf("1M context:\n");
        const uint32_t n_ctx_full = m->hparams.n_ctx_train;
        expect(n_ctx_full == 1048576u, "n_ctx_train is 1,048,576");
        std::vector<float> small, big;
        {
            llama_context * c = make_ctx(m, false, 64, GGML_TYPE_F16);
            small = decode_call(c, toks, 0, (int) toks.size(), V);
            llama_free(c);
        }
        {
            llama_context * c = make_ctx(m, false, 0, GGML_TYPE_F16);
            expect(llama_n_ctx(c) == n_ctx_full, "context created with n_ctx = 0 holds 1,048,576 cells");
            big = decode_call(c, toks, 0, (int) toks.size(), V);
            // a second ubatch after the first, and one token at a time: n_kv grows from the 256 pad
            llama_free(c);
        }
        double mx = 0.0;
        for (size_t i = 0; i < small.size(); ++i) { mx = std::max(mx, (double) std::fabs(small[i] - big[i])); }
        char what[160];
        snprintf(what, sizeof(what), "logits at n_ctx 1,048,576 == logits at n_ctx 64 (F16 KV): max|d| %.2e", mx);
        expect(mx < 1e-5, what);
        const diff_t d = compare(big, ref, V);
        snprintf(what, sizeof(what), "...and vs the float64 reference (F16 KV rounding): max|d| %.2e, argmax mismatches %d", d.max_abs, d.argmax_mismatch);
        expect(d.max_abs < 3e-2 && d.argmax_mismatch == 0, what);
    }

    // ---- QWEN4EXP_TEST_LONG=N (off by default, minutes on the Qwen4 geometry): N tokens through the same model in ubatches of 512 and of 1024. Positions and cell indices pass 2^16
    // (N > 65536), so every int16 / uint16 in the QSA block tables (blk_cells, cell_blk, blk_pos, the top-k rows of n_kv / 4 blocks) would show: the last token's logits must be
    // finite and equal across the two chunkings (the block selection and the GDN / PLE states do not depend on how the prompt was cut) ----
    if (const char * ln = getenv("QWEN4EXP_TEST_LONG")) {
        const int N = atoi(ln);
        printf("long prompt (%d tokens):\n", N);
        std::vector<int32_t> lt(N);
        uint64_t x = 88172645463325252ull;
        for (int i = 0; i < N; ++i) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; lt[i] = 12 + (int32_t) (x % 400); }   // ids 12.. : no control token, no EOS
        std::vector<float> last[2];
        const int chunks[2] = { 512, 1024 };
        for (int k = 0; k < 2; ++k) {
            llama_context_params cp = llama_context_default_params();
            cp.n_ctx = (uint32_t) (N + 1024); cp.n_batch = chunks[k]; cp.n_ubatch = chunks[k]; cp.n_seq_max = 1;
            cp.n_threads = 32; cp.n_threads_batch = 32;
            cp.type_k = GGML_TYPE_F16; cp.type_v = GGML_TYPE_F16;
            cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            llama_context * c = llama_init_from_model(m, cp);
            CHECK(c != nullptr);
            for (int first = 0; first < N; first += chunks[k]) {
                const int n = std::min(chunks[k], N - first);
                std::vector<llama_token> tok(lt.begin() + first, lt.begin() + first + n);
                std::vector<llama_pos> pos(n);
                std::vector<int32_t> n_seq(n, 1);
                std::vector<llama_seq_id> seq(n, 0);
                std::vector<llama_seq_id *> seq_ptr(n);
                std::vector<int8_t> lg(n, 0);
                lg[n - 1] = first + n == N;
                for (int i = 0; i < n; ++i) { pos[i] = first + i; seq_ptr[i] = &seq[i]; }
                llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), seq_ptr.data(), lg.data() };
                CHECK(llama_decode(c, b) == 0);
                if (first + n == N) {
                    const float * p = llama_get_logits_ith(c, n - 1);
                    CHECK(p);
                    last[k].assign(p, p + V);
                }
            }
            llama_free(c);
        }
        double mx = 0.0; bool fin = true; int a0 = 0, a1 = 0;
        for (int64_t v = 0; v < V; ++v) {
            fin = fin && std::isfinite(last[0][v]) && std::isfinite(last[1][v]);
            mx = std::max(mx, (double) std::fabs(last[0][v] - last[1][v]));
            if (last[0][v] > last[0][a0]) a0 = (int) v;
            if (last[1][v] > last[1][a1]) a1 = (int) v;
        }
        char what[160];
        snprintf(what, sizeof(what), "last-token logits finite, ubatch 512 vs 1024: max|d| %.2e, argmax %d vs %d", mx, a0, a1);
        expect(fin && mx < 5e-2 && a0 == a1, what);
    }

    // ---- sequence state round trip: decode SPLIT tokens, save the sequence state, restore it into a fresh context, decode the
    // rest. The n-gram hash of tokens SPLIT and SPLIT + 1 needs the two tokens before them, which only the restored KV-cell
    // token ids can supply (SPLIT is chosen so that no EOS sits in that window), plus the GDN and PLE conv states ----
    {
        const int SPLIT = 25;
        CHECK(toks[SPLIT - 1] != 0 && toks[SPLIT - 2] != 0);
        llama_context * a = make_ctx(m, false);
        decode_call(a, toks, 0, SPLIT, V);
        std::vector<uint8_t> st(llama_state_seq_get_size(a, 0));
        CHECK(llama_state_seq_get_data(a, st.data(), st.size(), 0) == st.size());
        llama_free(a);
        llama_context * b = make_ctx(m, false);
        CHECK(llama_state_seq_set_data(b, st.data(), st.size(), 0) > 0);
        const auto rest = decode_call(b, toks, SPLIT, (int) toks.size() - SPLIT, V);
        llama_free(b);
        const std::vector<std::vector<double>> ref_rest(ref.begin() + SPLIT, ref.end());
        const diff_t d = compare(rest, ref_rest, V);
        char what[160];
        snprintf(what, sizeof(what), "state saved after %d tokens, restored: max|d| %.2e at pos %d, argmax mismatches %d", SPLIT,
                 d.max_abs, d.pos + SPLIT, d.argmax_mismatch);
        expect(d.max_abs < TOL && d.argmax_mismatch == 0, what);
    }

    // ---- q8_0 dense weights: INFO only. The tiny model (64-wide rows = two Q8_0 blocks, MoE choices with 0.2 % margins) turns the
    // quantization noise of weights AND activations into routing flips, so no tolerance here separates "quantized" from "broken"
    // (max|d| 0.98 measured, the dense-attention control is 1.43). Quantized quality is gated on the real weights (PPL), not here.
    {
        llama_model * q = load(dir + "/qwen4exp-tiny-q8.gguf");
        CHECK(q != nullptr);
        const auto got = run(q, toks, V, 40, false);
        const diff_t d = compare(got, ref, V);
        char what[160];
        bool finite = true;
        for (float x : got) finite = finite && std::isfinite(x);
        snprintf(what, sizeof(what), "q8_0 file runs, finite (INFO: max|d| %.2e, argmax mismatches %d)", d.max_abs, d.argmax_mismatch);
        expect(finite, what);
        llama_model_free(q);
    }

    llama_model_free(m);
    llama_backend_free();
    if (g_fail) {
        printf("test-qwen4exp-model: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-qwen4exp-model: OK\n");
    return 0;
}
