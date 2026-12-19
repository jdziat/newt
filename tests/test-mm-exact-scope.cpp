// Which architectures ask for the chunk-size-invariant ("exact") matmul (ggml_mul_mat_set_exact, honoured by the Vulkan backend: f32 operands for F32 x F32
// and f32 accumulation for every tiled matmul / mul_mat_id). The exact paths cost about 10 % of the batched throughput of DeepSeek V4 on RADV, so only the
// architectures listed in llm_arch_needs_exact_matmul get them; every other graph must keep the default precision (bit-identical to the old kernels).
//
// Every MUL_MAT / MUL_MAT_ID node of the decode graph is seen through the eval callback (ask phase only, nothing is copied):
//   qwen4exp  (QWEN4EXP_TEST_DIR, the tiny GGUFs of tests/qwen4exp/make_fixtures.py)   every node flagged exact
//   deepseek4 (DSV4_TEST_GGUF, the tiny GGUFs of tests/deepseek4/make_tiny_gguf.py)    no node flagged
// The graph is built the same way on every TP rank (llama_model::build_graph), so this is also what every rank selects.
// A fixture directory that is not set is skipped; with neither set the test prints SKIP and passes.
#include "ggml.h"
#include "llama.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

struct mm_count { int n_mm = 0, n_mm_exact = 0, n_mmid = 0, n_mmid_exact = 0; };

static bool count_cb(struct ggml_tensor * t, bool ask, void * ud) {
    if (ask) {
        auto * c = (mm_count *) ud;
        if (t->op == GGML_OP_MUL_MAT)    { c->n_mm++;   c->n_mm_exact   += ggml_mul_mat_get_exact(t); }
        if (t->op == GGML_OP_MUL_MAT_ID) { c->n_mmid++; c->n_mmid_exact += ggml_mul_mat_get_exact(t); }
    }
    return false;   // observe nothing: the graph runs unsplit
}

// decode n_tok tokens of sequence 0 in one ubatch, return the node counts of that graph
static bool count_nodes(const std::string & path, int n_tok, mm_count * out) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(path.c_str(), mp);
    if (!m) { fprintf(stderr, "cannot load %s\n", path.c_str()); return false; }
    mm_count c;
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 64; cp.n_batch = 64; cp.n_ubatch = 64; cp.n_seq_max = 1;
    cp.n_threads = 2; cp.n_threads_batch = 2;
    cp.cb_eval = count_cb; cp.cb_eval_user_data = &c;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "cannot create a context for %s\n", path.c_str()); llama_model_free(m); return false; }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(m));
    std::vector<llama_token> tok(n_tok);
    for (int i = 0; i < n_tok; ++i) tok[i] = (llama_token) (1 + (i * 7) % (n_vocab - 1));
    c = mm_count();   // the reserve graphs at context creation are not executed, but start from zero anyway
    const int rc = llama_decode(ctx, llama_batch_get_one(tok.data(), n_tok));
    llama_free(ctx);
    llama_model_free(m);
    if (rc != 0) { fprintf(stderr, "decode failed (%d) for %s\n", rc, path.c_str()); return false; }
    *out = c;
    return true;
}

int main() {
    llama_backend_init();
    const char * qdir = getenv("QWEN4EXP_TEST_DIR");
    const char * ddir = getenv("DSV4_TEST_GGUF");
    if (!qdir && !ddir) {
        printf("test-mm-exact-scope: SKIP (QWEN4EXP_TEST_DIR / DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    struct fx { std::string path; bool want_exact; };
    std::vector<fx> cases;
    if (qdir) {
        cases.push_back({ std::string(qdir) + "/qwen4exp-tiny-f32.gguf", true });
        cases.push_back({ std::string(qdir) + "/qwen4exp-tiny-q8.gguf",  true });
    }
    if (ddir) {
        cases.push_back({ std::string(ddir) + "/dsv4-tiny.gguf",     false });
        cases.push_back({ std::string(ddir) + "/dsv4-tiny-f32.gguf", false });
    }
    int fails = 0;
    for (const auto & f : cases) {
        for (int n_tok : { 1, 40 }) {   // the decode (mat-vec) graph and a prefill (tiled) graph
            mm_count c;
            if (!count_nodes(f.path, n_tok, &c)) { fails++; continue; }
            const int n = c.n_mm + c.n_mmid, e = c.n_mm_exact + c.n_mmid_exact;
            const bool ok = n > 0 && (f.want_exact ? e == n : e == 0);
            printf("  %-60s n_tok %2d: MUL_MAT %d (exact %d), MUL_MAT_ID %d (exact %d), want %s: %s\n", f.path.c_str(), n_tok, c.n_mm, c.n_mm_exact,
                   c.n_mmid, c.n_mmid_exact, f.want_exact ? "all exact" : "none exact", ok ? "ok" : "FAIL");
            fails += !ok;
        }
    }
    llama_backend_free();
    printf("test-mm-exact-scope: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
