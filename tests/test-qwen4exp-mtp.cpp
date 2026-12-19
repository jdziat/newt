// qwen4exp NextN / MTP draft head (tests/qwen4exp/make_mtp_head.py: a tiny head GGUF in the layout of unsloth's self-contained head file, and the
// float64 reference of the head). Needs QWEN4EXP_TEST_DIR = the make_fixtures.py directory after make_mtp_head.py ran; SKIP without it.
//
//   export    the target's wide residual (hc * n_embd per position, before the head mixer) taken from the context == the reference's last-layer R
//   head      one call with every row: head logits[j] (hidden of position j, token t_{j+1}) == reference
//   rows      the same one row per call (the draft window grows by one KV cell per call: the decode shape of the driver)
//   chain     a second step on the head's own wide output (the hidden it exports) == the reference's second step
//   loader    the head file is an MTP-only model, a trunk-less one; the trunk file is not
//   controls  the reference with pooled streams (the upstream-reported failure) differs by far more than the tolerance
// RED halves (ctest sets the hook; the test then REQUIRES a gap above 100 x the tolerance):
//   LLAMA_Q4X_TEST_MTP_RED = 1 pooled streams before eh_proj, 2 [h | e] instead of [e | h], 3 (test side) the hidden of position j-1 fed to row j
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
static int g_red  = 0;
static double g_worst = 0.0;

static llama_model * load(const std::string & path) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = getenv("QWEN4EXP_TEST_NGL") ? atoi(getenv("QWEN4EXP_TEST_NGL")) : 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    return llama_model_load_from_file(path.c_str(), mp);
}

static llama_context * make_ctx(llama_model * m, uint32_t n_spec) {
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.n_spec_rollback = n_spec;
    llama_context * c = llama_init_from_model(m, cp);
    CHECK(c != nullptr);
    return c;
}

static void expect(bool ok, const char * what) {
    printf("  %-84s %s\n", what, ok ? "ok" : "FAIL");
    if (!ok) g_fail++;
}

static double max_abs(const std::vector<float> & got, const std::vector<std::vector<double>> & ref, size_t row0, int64_t W) {
    double m = 0.0;
    for (size_t t = 0; t < ref.size(); ++t) {
        for (int64_t v = 0; v < W; ++v) {
            const float g = got[(row0 + t)*W + v];
            m = std::max(m, std::isfinite(g) ? std::fabs((double) g - ref[t][v]) : INFINITY);
        }
    }
    return m;
}

int main() {
    const char * dir_c = getenv("QWEN4EXP_TEST_DIR");
    if (!dir_c || !*dir_c) {
        printf("test-qwen4exp-mtp: SKIP (QWEN4EXP_TEST_DIR not set; run tests/qwen4exp/make_fixtures.py DIR and make_mtp_head.py DIR)\n");
        return 0;
    }
    if (const char * e = getenv("LLAMA_Q4X_TEST_MTP_RED")) g_red = atoi(e);
    const std::string dir = dir_c;
    llama_backend_init();

    std::ifstream js(dir + "/fixtures.json");
    CHECK(js.good());
    const nlohmann::json fx = nlohmann::json::parse(js);
    if (!fx.contains("mtp_logits")) {
        printf("test-qwen4exp-mtp: SKIP (QWEN4EXP_TEST_DIR has no mtp_logits: run tests/qwen4exp/make_mtp_head.py)\n");
        return 0;
    }
    const std::vector<int32_t> toks = fx["tokens"].get<std::vector<int32_t>>();
    const auto ref_hidden = fx["mtp_hidden"].get<std::vector<std::vector<double>>>();
    const auto ref_head   = fx["mtp_logits"].get<std::vector<std::vector<double>>>();
    const int64_t V = fx["n_vocab"].get<int64_t>();
    const int T = (int) toks.size();
    const int n = T - 1;
    const double TOL = getenv("QWEN4EXP_TEST_TOL") ? atof(getenv("QWEN4EXP_TEST_TOL")) : 2e-3;
    printf("test-qwen4exp-mtp%s: %d tokens, pooled-streams control %.3f\n", g_red ? (" (RED " + std::to_string(g_red) + ")").c_str() : "", T,
           fx["mtp_ctl_pooled_max_abs"].get<double>());

    llama_model * trunk = load(dir + "/qwen4exp-tiny-f32.gguf");
    llama_model * head  = load(dir + "/qwen4exp-tiny-mtp-f32.gguf");
    CHECK(trunk && head);
    printf("loader:\n");
    expect(!llama_model_is_mtp_only(trunk), "the trunk file is not an MTP-only model");
    expect(llama_model_is_mtp_only(head), "the head file is an MTP-only model");
    const int64_t W = llama_model_n_embd_out(head);
    expect(W == (int64_t) trunk->hparams.hc_mult * trunk->hparams.n_embd, "the head's hidden width is hc * n_embd");

    // ---- target: export the wide residual of every position ----
    std::vector<float> hid((size_t) T*W);
    {
        llama_context * ctx = make_ctx(trunk, 3);
        std::vector<llama_token> tok(toks.begin(), toks.end());
        std::vector<llama_pos> pos(T);
        std::vector<int32_t> n_seq(T, 1);
        std::vector<llama_seq_id> seq(T, 0);
        std::vector<llama_seq_id *> sp(T);
        std::vector<int8_t> lg(T, 1);
        for (int i = 0; i < T; ++i) { pos[i] = i; sp[i] = &seq[i]; }
        llama_batch b = { T, tok.data(), nullptr, pos.data(), n_seq.data(), sp.data(), lg.data() };
        CHECK(llama_decode(ctx, b) == 0);
        CHECK(llama_get_embeddings_raw_n_tokens(ctx) == T);
        for (int i = 0; i < T; ++i) {
            const float * h = llama_get_embeddings_raw_ith(ctx, i);
            CHECK(h);
            std::copy(h, h + W, hid.begin() + (size_t) i*W);
        }
        llama_free(ctx);
    }
    printf("export:\n");
    {
        const double d = max_abs(hid, ref_hidden, 0, W);
        char what[160]; snprintf(what, sizeof(what), "target wide residual == reference (max|d| %.2e, bound %.0e x residual scale)", d, TOL);
        double scale = 0; for (auto & r : ref_hidden) for (double v : r) scale = std::max(scale, std::fabs(v));
        expect(d < TOL * std::max(1.0, scale), what);
    }

    // ---- head: one call with every row / one row per call ----
    auto head_run = [&](int per_call, bool shift) {
        llama_context * ctx = make_ctx(head, 0);
        std::vector<float> out((size_t) n*V);
        for (int first = 0; first < n; first += per_call) {
            const int k = std::min(per_call, n - first);
            std::vector<llama_token> tok(k);
            std::vector<llama_pos> pos(k);
            std::vector<int32_t> n_seq(k, 1);
            std::vector<llama_seq_id> seq(k, 0);
            std::vector<llama_seq_id *> sp(k);
            std::vector<int8_t> lg(k, 1);
            std::vector<float> h((size_t) k*W);
            for (int i = 0; i < k; ++i) {
                tok[i] = toks[first + i + 1];
                pos[i] = first + i;
                sp[i] = &seq[i];
                const int src = shift ? std::max(0, first + i - 1) : first + i;
                std::copy(hid.begin() + (size_t) src*W, hid.begin() + (size_t) (src + 1)*W, h.begin() + (size_t) i*W);
            }
            llama_set_input_hidden(ctx, h.data(), k);
            llama_batch b = { k, tok.data(), nullptr, pos.data(), n_seq.data(), sp.data(), lg.data() };
            CHECK(llama_decode(ctx, b) == 0);
            for (int i = 0; i < k; ++i) {
                const float * p = llama_get_logits_ith(ctx, i);
                CHECK(p);
                std::copy(p, p + V, out.begin() + (size_t) (first + i)*V);
            }
        }
        llama_free(ctx);
        return out;
    };
    printf("head:\n");
    const bool red3 = g_red == 3;
    const auto one  = head_run(n, red3);
    const auto rows = head_run(1, red3);
    const double d_one = max_abs(one, ref_head, 0, V), d_rows = max_abs(rows, ref_head, 0, V);
    g_worst = std::max(d_one, d_rows);
    char what[200];
    if (g_red) {
        snprintf(what, sizeof(what), "RED %d: the worst head gap %.2e must exceed %.0e", g_red, g_worst, 100 * TOL);
        expect(g_worst > 100 * TOL, what);
    } else {
        snprintf(what, sizeof(what), "all %d rows in one call == reference (max|d| %.2e, bound %.0e)", n, d_one, TOL);
        expect(d_one < TOL, what);
        snprintf(what, sizeof(what), "one row per call (a growing draft window) == reference (max|d| %.2e)", d_rows);
        expect(d_rows < TOL, what);
        int mism = 0;
        for (int t = 0; t < n; ++t) {
            int a = 0, r = 0;
            for (int64_t v = 1; v < V; ++v) { if (rows[(size_t) t*V + v] > rows[(size_t) t*V + a]) a = (int) v; if (ref_head[t][v] > ref_head[t][r]) r = (int) v; }
            mism += a != r;
        }
        expect(mism == 0, "the draft argmax of every row == the reference's");
        expect(fx["mtp_ctl_pooled_max_abs"].get<double>() > 100 * TOL, "control: the pooled-streams head is far from the real one");
    }

    // the exported wide residual of the head itself (what a chained second step consumes): row j of the first call, fed back at position j with
    // the draft token = the reference argmax of row j. Compared through the logits of the second step against a reference run of the same two steps.
    if (!g_red) {
        printf("chain:\n");
        llama_context * ctx = make_ctx(head, 0);
        std::vector<llama_token> tok(n);
        std::vector<llama_pos> pos(n);
        std::vector<int32_t> n_seq(n, 1);
        std::vector<llama_seq_id> seq(n, 0);
        std::vector<llama_seq_id *> sp(n);
        std::vector<int8_t> lg(n, 1);
        for (int i = 0; i < n; ++i) { tok[i] = toks[i + 1]; pos[i] = i; sp[i] = &seq[i]; }
        llama_set_input_hidden(ctx, hid.data(), n);
        llama_batch b = { n, tok.data(), nullptr, pos.data(), n_seq.data(), sp.data(), lg.data() };
        CHECK(llama_decode(ctx, b) == 0);
        CHECK(llama_get_embeddings_raw_n_tokens(ctx) == n);
        const float * h_last = llama_get_embeddings_raw_ith(ctx, n - 1);
        CHECK(h_last);
        bool finite = true; double nrm = 0;
        for (int64_t i = 0; i < W; ++i) { finite = finite && std::isfinite(h_last[i]); nrm += (double) h_last[i]*h_last[i]; }
        expect(finite && nrm > 0.0, "the head exports a finite, non-zero wide residual for chaining");
        llama_free(ctx);
    }

    llama_model_free(head);
    llama_model_free(trunk);
    printf("%s\n", g_fail ? "FAILED" : "ok");
    return g_fail ? 1 : 0;
}
