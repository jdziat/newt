// bench-q4x-g2-router: W13 gate G2. Runs a real qwen4exp model (CPU, inference graph, the same router the trainer uses) over real token windows and records, for every window,
// layer and token, the experts the router selected (top-k ids). The load-balance analysis (per-expert counts, rank imbalance under an EP layout, padding) is done offline by
// tests/qwen4exp/g2_analyze.py from that file, so one real run serves every N and every layout.
//
//   bench-q4x-g2-router MODEL.gguf TOKENS.txt OUT.bin --window W --windows NW [--threads N] [--skip S]
//
// Window i is tokens [S + i*W, S + (i+1)*W) of TOKENS.txt, decoded independently (fresh memory, position 0), which is what a training window is.
// OUT.bin: int32 header { magic 0x47325254, n_layer, n_expert, n_expert_used, window, n_windows } then uint8 ids [window][layer][token][k].
#include "llama.h"
#include "llama-model.h"

#include "ggml.h"
#include "ggml-backend.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct state {
    int n_layer = 0, W = 0, K = 0;
    std::vector<uint8_t> ids;   // [layer][token][k] of the current window
    int seen = 0;
};

static bool cb_eval(ggml_tensor * t, bool ask, void * ud) {
    auto * st = (state *) ud;
    if (strncmp(t->name, "ffn_moe_topk-", 13) != 0) { return false; }
    if (ask) { return true; }
    const int il = atoi(t->name + 13);
    if (il < 0 || il >= st->n_layer || t->type != GGML_TYPE_I32 || t->ne[0] != st->K || t->ne[1] != st->W) { fprintf(stderr, "unexpected topk tensor %s\n", t->name); exit(1); }
    std::vector<int32_t> row(st->K);
    for (int64_t i = 0; i < t->ne[1]; ++i) {
        ggml_backend_tensor_get(t, row.data(), (size_t) i * t->nb[1], (size_t) st->K * 4);
        for (int k = 0; k < st->K; ++k) { st->ids[((size_t) il * st->W + i) * st->K + k] = (uint8_t) row[k]; }
    }
    st->seen++;
    return true;
}

static void quiet_log(ggml_log_level level, const char * text, void *) { if (getenv("G2_VERBOSE") || level >= GGML_LOG_LEVEL_ERROR) { fputs(text, stderr); } }

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s MODEL.gguf TOKENS.txt OUT.bin --window W --windows NW [--threads N] [--skip S]\n", argv[0]); return 3; }
    int W = 1024, NW = 1, threads = 16, skip = 0;
    for (int i = 4; i + 1 < argc; i += 2) {
        const std::string a = argv[i];
        if (a == "--window") { W = atoi(argv[i + 1]); } else if (a == "--windows") { NW = atoi(argv[i + 1]); }
        else if (a == "--threads") { threads = atoi(argv[i + 1]); } else if (a == "--skip") { skip = atoi(argv[i + 1]); }
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 3; }
    }
    std::vector<int32_t> tok;
    { std::ifstream in(argv[2]); long v; while (in >> v) { tok.push_back((int32_t) v); } }
    if ((long) tok.size() < (long) skip + (long) W * NW) { fprintf(stderr, "need %d tokens, have %zu\n", skip + W * NW, tok.size()); return 3; }

    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0; mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "cannot load\n"); return 1; }
    state st;
    st.n_layer = (int) m->hparams.n_layer(); st.K = (int) m->hparams.n_expert_used(); st.W = W;
    const int E = (int) m->hparams.n_expert;
    st.ids.assign((size_t) st.n_layer * W * st.K, 0);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = W; cp.n_batch = W; cp.n_ubatch = W; cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.cb_eval = cb_eval; cp.cb_eval_user_data = &st;
    llama_context * ctx = llama_init_from_model(m, cp);
    if (!ctx) { fprintf(stderr, "cannot create the context\n"); return 1; }

    FILE * out = fopen(argv[3], "wb");
    const int32_t hdr[6] = { 0x47325254, st.n_layer, E, st.K, W, NW };
    fwrite(hdr, 4, 6, out);
    for (int w = 0; w < NW; ++w) {
        const auto t0 = std::chrono::steady_clock::now();
        llama_memory_clear(llama_get_memory(ctx), true);
        std::vector<llama_pos> p(W); std::vector<int32_t> ns(W, 1); std::vector<llama_seq_id> sid(W, 0);
        std::vector<llama_seq_id *> sp(W); std::vector<int8_t> lg(W, 1);   // every position is an output: the last layer otherwise keeps only the output rows (its router would see 1 token)
        for (int i = 0; i < W; ++i) { p[i] = i; sp[i] = &sid[i]; }
        st.seen = 0;
        llama_batch b = { W, tok.data() + skip + (long) w * W, nullptr, p.data(), ns.data(), sp.data(), lg.data() };
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed\n"); return 1; }
        if (st.seen != st.n_layer) { fprintf(stderr, "saw %d of %d layers\n", st.seen, st.n_layer); return 1; }
        // [layer][token][k] -> file order [window][layer][token][k]
        fwrite(st.ids.data(), 1, st.ids.size(), out);
        fflush(out);
        fprintf(stderr, "window %d/%d done in %.1f s\n", w + 1, NW, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    fclose(out);
    _exit(0);
}
