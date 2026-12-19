// dsv4-dspark-run: run the DSpark draft graphs (src/models/deepseek4-dspark.cpp) of a stage GGUF (full-with-stages OR the stage-only `convert --mtp-only` file) on the
// CPU for a list of cases, and write the results for tests/deepseek4/real_dspark_check.py (Task 16C). No Vulkan, no context: only the model loader and the graph builders.
//
//   dsv4-dspark-run MODEL.gguf IN.bin OUT.bin [--threads N] [--act-sim 0|1] [--no-mmap]
//
// IN.bin (little endian): int32 n_cases, then per case: int32 q, int32 anchor, float32 main_hidden[(q + 1) * n_target * n_embd] (rows of the positions 0..q).
// OUT.bin: int32 n_cases, int32 block, int32 n_vocab, int32 n_embd, int32 n_stage, int32 hc, then per case:
//          int32 ids[block + 1] (ids[0] = the anchor), float32 logits[block * n_vocab] (with the Markov bias), float32 hidden[block * n_embd] (hc_head output, before
//          the norm), float32 conf[block], float32 stages[n_stage * block * hc * n_embd], double seconds.
// The ring is rebuilt from scratch for every case: the rows are written in ONE ctx_update ubatch, the way a prompt longer than the window arrives.
#include "llama.h"
#include "llama-model.h"
#include "models/models.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

static void zero_tensor(ggml_tensor * t) { std::vector<float> z(ggml_nelements(t), 0.0f); ggml_backend_tensor_set(t, z.data(), 0, z.size() * 4); }

static void quiet_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

template <class T> static void put(FILE * f, const T * p, size_t n) { CHECK(fwrite(p, sizeof(T), n, f) == n); }
template <class T> static void get(FILE * f, T * p, size_t n) { CHECK(fread(p, sizeof(T), n, f) == n); }

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s MODEL.gguf IN.bin OUT.bin [--threads N] [--act-sim 0|1] [--no-mmap]\n", argv[0]);
        return 2;
    }
    int threads = 3, act_sim = 1;
    bool mmap = true;
    for (int i = 4; i < argc; ++i) {
        if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--act-sim") && i + 1 < argc) act_sim = atoi(argv[++i]) ? DSV4_ACT_SIM_FP8 : 0;
        else if (!strcmp(argv[i], "--no-mmap")) mmap = false;
        else { fprintf(stderr, "unknown argument %s\n", argv[i]); return 2; }
    }
    llama_backend_init();
    llama_log_set(quiet_log, nullptr);
    setenv("LLAMA_DSV4_ACT_SIM", "none", 1);   // the graphs get their act_sim below; a stray environment must not leak into the default paths
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, std::max(1, threads));

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode    = mmap ? LLAMA_LOAD_MODE_MMAP : LLAMA_LOAD_MODE_NONE;
    llama_model * m = llama_model_load_from_file(argv[1], mp);
    if (!m) { fprintf(stderr, "model load failed\n"); return 1; }
    const auto & hp = m->hparams;
    CHECK(m->arch == LLM_ARCH_DEEPSEEK4 && hp.dsv4_n_mtp > 0 && hp.dsv4_dspark_block_size > 0);
    const int64_t width = (int64_t) hp.dsv4_dspark_n_target * hp.n_embd;
    const int block = (int) hp.dsv4_dspark_block_size, n_stage = (int) hp.dsv4_n_mtp;
    const int64_t n_vocab = m->tok_embd->ne[1], n_embd = hp.n_embd, hc = hp.hc_mult;

    FILE * fi = fopen(argv[2], "rb");
    FILE * fo = fopen(argv[3], "wb");
    CHECK(fi && fo);
    int32_t n_cases = 0;
    get(fi, &n_cases, 1);
    const int32_t head[6] = { n_cases, block, (int32_t) n_vocab, (int32_t) n_embd, n_stage, (int32_t) hc };
    put(fo, head, 6);

    ggml_init_params rp = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context * rctx = ggml_init(rp);
    dsv4_dspark_state ds = dsv4_dspark_state_new(rctx, *m);
    ggml_backend_buffer_t rbuf = ggml_backend_alloc_ctx_tensors(rctx, cpu);
    CHECK(rbuf);

    for (int ci = 0; ci < n_cases; ++ci) {
        int32_t q = 0, anchor = 0;
        get(fi, &q, 1);
        get(fi, &anchor, 1);
        std::vector<float> mh((size_t) (q + 1) * width);
        get(fi, mh.data(), mh.size());
        const auto t0 = std::chrono::steady_clock::now();
        for (ggml_tensor * r : ds.ring) zero_tensor(r);

        auto mk = [&](ggml_context * ctx0, ggml_cgraph * gf) {
            dsv4_graph_ctx g{ *m, ctx0, gf };
            g.fuse = -1;
            g.act_sim = act_sim;
            return g;
        };
        {   // the context rows 0..q in one ubatch
            ggml_init_params ip = { 256u * 1024 * 1024, nullptr, true };
            ggml_context * ctx0 = ggml_init(ip);
            ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 16384, false);
            const int64_t n = q + 1;
            ggml_tensor * mht = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, width, n);
            ggml_set_input(mht);
            dsv4_dspark_ctx_in in = dsv4_dspark_new_ctx_inputs(ctx0, hp, n);
            dsv4_graph_ctx g = mk(ctx0, gf);
            build_dsv4_dspark_ctx_update(g, ds, mht, in);
            ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
            CHECK(ggml_gallocr_alloc_graph(galloc, gf));
            ggml_backend_tensor_set(mht, mh.data(), 0, mh.size() * 4);
            dsv4_dspark_set_ctx_inputs(in, hp.dsv4_window, 0, n);
            CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
            ggml_gallocr_free(galloc);
            ggml_free(ctx0);
        }
        ggml_init_params ip = { 512u * 1024 * 1024, nullptr, true };
        ggml_context * ctx0 = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx0, 65536, false);
        dsv4_dspark_draft_in in = dsv4_dspark_new_draft_inputs(ctx0, hp);
        dsv4_graph_ctx g = mk(ctx0, gf);
        dsv4_dspark_draft_out out = build_dsv4_dspark_draft(g, ds, in, {});
        for (ggml_tensor * t : out.ids) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        for (ggml_tensor * t : { out.logits, out.hidden, out.conf }) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        for (ggml_tensor * t : out.stage_out) { ggml_set_output(t); ggml_build_forward_expand(gf, t); }
        ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(cpu));
        CHECK(ggml_gallocr_alloc_graph(galloc, gf));
        dsv4_dspark_set_draft_inputs(in, hp, q, anchor);
        CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

        std::vector<int32_t> ids(1, anchor);
        for (ggml_tensor * t : out.ids) { int32_t v; ggml_backend_tensor_get(t, &v, 0, 4); ids.push_back(v); }
        CHECK((int) ids.size() == block + 1);
        put(fo, ids.data(), ids.size());
        auto dump = [&](ggml_tensor * t) {
            std::vector<float> v(ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
            put(fo, v.data(), v.size());
        };
        CHECK(ggml_nelements(out.logits) == (int64_t) block * n_vocab && ggml_nelements(out.hidden) == (int64_t) block * n_embd && ggml_nelements(out.conf) == block);
        dump(out.logits);
        dump(out.hidden);
        dump(out.conf);
        CHECK((int) out.stage_out.size() == n_stage);
        for (ggml_tensor * t : out.stage_out) dump(t);
        put(fo, &secs, 1);
        fflush(fo);
        fprintf(stderr, "case %d/%d: q = %d anchor = %d  ids =", ci + 1, n_cases, q, anchor);
        for (int32_t v : ids) fprintf(stderr, " %d", v);
        fprintf(stderr, "  (%.1f s)\n", secs);
        ggml_gallocr_free(galloc);
        ggml_free(ctx0);
    }
    fclose(fi);
    fclose(fo);
    ggml_backend_buffer_free(rbuf);
    ggml_free(rctx);
    llama_model_free(m);
    ggml_backend_free(cpu);
    llama_backend_free();
    return 0;
}
