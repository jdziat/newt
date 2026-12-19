// deepseek4 (DeepSeek V4 Flash) through the real model loader: hparams, per-layer compress ratio, hash vs router tensors,
// MXFP4 experts, attn_o_a shape, optional mtp / DSpark stage blocks, and a clear error for a GGUF missing attn_sink.
//
// Needs the tiny GGUFs of tests/deepseek4/make_tiny_gguf.py in the directory DSV4_TEST_GGUF:
//   dsv4-tiny.gguf (main layers), dsv4-tiny-mtp.gguf (--include-mtp), dsv4-tiny-nosink.gguf (blk.3.attn_sink removed).
// Prints SKIP and passes without it.
#include "llama.h"
#include "llama-model.h"

#include <cstdio>
#include <cstdlib>
#include <string>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); exit(1); } } while (0)

// tiny model constants (make_tiny_gguf.py)
static const int      N_LAYER   = 6;
static const uint32_t RATIOS[N_LAYER] = { 0, 0, 4, 128, 4, 128 };
static const int      N_HASH    = 2;
static const int64_t  RANK = 24;   // dspark markov rank
static const int64_t  N_EMBD    = 192, N_HEAD = 12, HEAD_DIM = 48, O_GROUPS = 3, O_LORA = 48, N_EXPERT = 6, N_USED = 2, VOCAB = 96;

static std::string g_log;
static void capture_log(ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_WARN) {
        g_log += text;
    }
}

static llama_model * load(const std::string & path) {
    g_log.clear();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.load_mode     = LLAMA_LOAD_MODE_NONE;
    return llama_model_load_from_file(path.c_str(), mp);
}

static void check_main(const llama_model * m, uint32_t n_mtp) {
    const auto & hp = m->hparams;
    CHECK(m->arch == LLM_ARCH_DEEPSEEK4);
    CHECK((int) hp.n_layer() == N_LAYER);
    CHECK(hp.n_embd == N_EMBD && hp.n_head() == N_HEAD && hp.n_head_kv() == 1 && hp.n_embd_head_k() == HEAD_DIM);
    CHECK(hp.hc_mult == 4 && hp.hc_sinkhorn_iters == 20 && hp.hc_eps == 1e-6f);
    CHECK(hp.dsv4_window == 16 && hp.dsv4_o_groups == O_GROUPS && hp.dsv4_o_lora_rank == O_LORA && hp.n_lora_q == 96);
    CHECK(hp.dsv4_n_hash_layers == (uint32_t) N_HASH && hp.dsv4_swiglu_limit == 10.0f && hp.expert_weights_scale == 1.5f);
    CHECK(hp.dsv4_compress_rope_theta == 160000.0f);
    // RoPE / YaRN plumbing of the compressed layers (make_tiny_checkpoint.py rope_scaling: factor 16, original context 256, betas 32 / 1):
    // dropping any of these silently turns YaRN off in dsv4_rope_for(), so the loader must have taken every one from the file
    CHECK(hp.n_rot() == 12 && hp.n_embd_head_k() == HEAD_DIM);
    CHECK(hp.rope_freq_base_train == 10000.0f);
    CHECK(hp.rope_freq_scale_train == 1.0f / 16.0f && hp.n_ctx_orig_yarn == 256);
    CHECK(hp.yarn_beta_fast == 32.0f && hp.yarn_beta_slow == 1.0f);
    CHECK(hp.rope_scaling_type_train == LLAMA_ROPE_SCALING_TYPE_YARN);
    CHECK(hp.indexer_n_head == 3 && hp.indexer_head_dim == 32 && hp.index_topk == 4);
    CHECK(hp.n_expert == (uint32_t) N_EXPERT && hp.n_expert_used() == (uint32_t) N_USED && hp.n_expert_shared == 1);
    CHECK(hp.dsv4_n_mtp == n_mtp);
    CHECK((int) m->layers.size() == N_LAYER + (int) n_mtp);

    CHECK(m->dsv4_hc_head_fn && m->dsv4_hc_head_fn->ne[0] == 4 * N_EMBD && m->dsv4_hc_head_fn->ne[1] == 4);
    CHECK(m->dsv4_hc_head_base && m->dsv4_hc_head_scale);

    for (int i = 0; i < N_LAYER; ++i) {
        const auto & w = m->layers[i].dsv4;
        const uint32_t r = RATIOS[i];
        CHECK(hp.compress_ratio(i) == r);
        // common tensors
        CHECK(w.attn_norm && w.ffn_norm && w.hc_attn_fn && w.hc_ffn_fn && w.wq_a && w.wq_b && w.wkv && w.attn_sink && w.wo_a && w.wo_b);
        CHECK(w.attn_sink->ne[0] == N_HEAD);
        CHECK(w.wq_a->ne[0] == N_EMBD && w.wq_a->ne[1] == 96);
        CHECK(w.wq_b->ne[0] == 96 && w.wq_b->ne[1] == N_HEAD * HEAD_DIM);
        CHECK(w.wkv->ne[0] == N_EMBD && w.wkv->ne[1] == HEAD_DIM);
        CHECK(w.ffn_gate_shexp->ne[0] == N_EMBD && w.ffn_gate_shexp->ne[1] == 96);
        CHECK(w.ffn_up_shexp->ne[0] == N_EMBD && w.ffn_up_shexp->ne[1] == 96);
        CHECK(w.ffn_down_shexp->ne[0] == 96 && w.ffn_down_shexp->ne[1] == N_EMBD);
        // attn_o_a: grouped output projection, [n_head*head_dim/o_groups, o_groups*o_lora]
        CHECK(w.wo_a->ne[0] == N_HEAD * HEAD_DIM / O_GROUPS && w.wo_a->ne[1] == O_GROUPS * O_LORA);
        CHECK(w.wo_b->ne[0] == O_GROUPS * O_LORA && w.wo_b->ne[1] == N_EMBD);
        // compressor / indexer follow the ratio
        CHECK((w.comp_wkv != nullptr) == (r != 0));
        if (r != 0) {
            const int64_t coff = r == 4 ? 2 : 1;
            CHECK(w.comp_wkv->ne[1] == coff * HEAD_DIM && w.comp_ape->ne[0] == coff * HEAD_DIM && w.comp_ape->ne[1] == r);
        }
        CHECK((w.idx_wq_b != nullptr) == (r == 4));
        CHECK((w.idx_wkv != nullptr) == (r == 4));
        // hash-routed layers: tid2eid and no bias; the others the reverse
        CHECK(w.gate_inp && w.gate_inp->ne[0] == N_EMBD && w.gate_inp->ne[1] == N_EXPERT);
        if (i < N_HASH) {
            CHECK(w.gate_tid2eid && !w.exp_probs_b);
            CHECK(w.gate_tid2eid->type == GGML_TYPE_I32 && w.gate_tid2eid->ne[0] == N_USED && w.gate_tid2eid->ne[1] == VOCAB);
        } else {
            CHECK(!w.gate_tid2eid && w.exp_probs_b && w.exp_probs_b->ne[0] == N_EXPERT);
        }
        // experts stay native MXFP4, stacked [n_expert]
        CHECK(w.ffn_gate_exps->type == GGML_TYPE_MXFP4 && w.ffn_up_exps->type == GGML_TYPE_MXFP4 && w.ffn_down_exps->type == GGML_TYPE_MXFP4);
        CHECK(w.ffn_gate_exps->ne[2] == N_EXPERT && w.ffn_gate_exps->ne[0] == N_EMBD && w.ffn_down_exps->ne[1] == N_EMBD);
        CHECK(w.ffn_gate_shexp && w.ffn_down_shexp && w.ffn_up_shexp);
    }
    // mixed per-tensor types are accepted: attention Q8_0 with an F16 fallback for o_b (row length 144 is not a multiple of 32)
    CHECK(m->layers[0].dsv4.wq_a->type == GGML_TYPE_Q8_0);
    CHECK(m->layers[0].dsv4.wo_b->type == GGML_TYPE_F16);
    CHECK(m->layers[2].dsv4.comp_wkv->type == GGML_TYPE_F32);
}

int main() {
    const char * dir = getenv("DSV4_TEST_GGUF");
    if (!dir || !*dir) {
        printf("test-deepseek4-model: SKIP (DSV4_TEST_GGUF not set)\n");
        return 0;
    }
    const std::string d = std::string(dir) + "/";

    llama_backend_init();
    llama_log_set(capture_log, nullptr);

    // 1) main layers only: a GGUF without the mtp / DSpark stages loads
    {
        llama_model * m = load(d + "dsv4-tiny.gguf");
        if (!m) { fprintf(stderr, "load failed: %s\n", g_log.c_str()); }
        CHECK(m != nullptr);
        check_main(m, 0);
        llama_model_free(m);
    }

    // 2) --include-mtp: blk.6..8 load as extra layers, with their per-stage extras at the REAL-relative shapes
    {
        llama_model * m = load(d + "dsv4-tiny-mtp.gguf");
        if (!m) { fprintf(stderr, "load failed: %s\n", g_log.c_str()); }
        CHECK(m != nullptr);
        check_main(m, 3);
        const auto & hp = m->hparams;
        // DSpark metadata (make_tiny_gguf: block 5, noise token = last id, targets = the last 3 main layers, markov rank 24)
        CHECK(hp.dsv4_dspark_block_size == 5 && hp.dsv4_dspark_noise_token == (uint32_t) VOCAB - 1 && hp.dsv4_dspark_markov_rank == (uint32_t) RANK);
        CHECK(hp.dsv4_dspark_n_target == 3 && hp.dsv4_dspark_target_layers[0] == 3 && hp.dsv4_dspark_target_layers[1] == 4 && hp.dsv4_dspark_target_layers[2] == 5);
        for (int k = 0; k < 3; ++k) {
            CHECK(hp.dsv4_mtp_ratio[k] == 0);   // compress_ratios entries N_LAYER..: window-only stages
        }
        const auto & s0 = m->layers[N_LAYER + 0].dsv4;
        const auto & s1 = m->layers[N_LAYER + 1].dsv4;
        const auto & s2 = m->layers[N_LAYER + 2].dsv4;
        // main_proj [3 target layers x hidden -> hidden] (ggml ne = {3 * hidden, hidden}); main_norm [hidden]; stage 0 only
        CHECK(s0.dspark_main_proj && s0.dspark_main_proj->ne[0] == 3 * N_EMBD && s0.dspark_main_proj->ne[1] == N_EMBD);
        CHECK(s0.dspark_main_norm && s0.dspark_main_norm->ne[0] == N_EMBD && !s0.dspark_norm && !s0.dspark_markov_w1 && !s0.dspark_confidence_proj);
        // the middle stage carries no extras at all
        CHECK(!s1.dspark_main_proj && !s1.dspark_main_norm && !s1.dspark_norm && !s1.dspark_hc_head_fn && !s1.dspark_markov_w1 && !s1.dspark_markov_w2 && !s1.dspark_confidence_proj);
        // the last stage: norm, hc_head (fn [hc * hidden -> hc], base [hc], scale [1]), both Markov matrices [vocab rows of rank], confidence head [hidden + rank -> 1]
        CHECK(s2.dspark_norm && s2.dspark_norm->ne[0] == N_EMBD && !s2.dspark_main_proj && !s2.dspark_main_norm);
        CHECK(s2.dspark_hc_head_fn && s2.dspark_hc_head_fn->ne[0] == 4 * N_EMBD && s2.dspark_hc_head_fn->ne[1] == 4);
        CHECK(s2.dspark_hc_head_base && s2.dspark_hc_head_base->ne[0] == 4 && s2.dspark_hc_head_scale && s2.dspark_hc_head_scale->ne[0] == 1);
        CHECK(s2.dspark_markov_w1 && s2.dspark_markov_w1->ne[0] == RANK && s2.dspark_markov_w1->ne[1] == VOCAB && s2.dspark_markov_w1->type == GGML_TYPE_F16);
        CHECK(s2.dspark_markov_w2 && s2.dspark_markov_w2->ne[0] == RANK && s2.dspark_markov_w2->ne[1] == VOCAB && s2.dspark_markov_w2->type == GGML_TYPE_F16);
        CHECK(s2.dspark_confidence_proj && s2.dspark_confidence_proj->ne[0] == N_EMBD + RANK && s2.dspark_confidence_proj->ne[1] == 1 && s2.dspark_confidence_proj->type == GGML_TYPE_F32);
        for (int k = 0; k < 3; ++k) {
            const auto & w = m->layers[N_LAYER + k].dsv4;
            CHECK(w.exp_probs_b && !w.gate_tid2eid && !w.comp_wkv);   // stages: ratio 0, bias-routed
            CHECK(w.ffn_gate_exps->type == GGML_TYPE_MXFP4);
        }
        llama_model_free(m);
    }

    // 3) a GGUF missing attn_sink is rejected with an error naming the tensor
    {
        llama_model * m = load(d + "dsv4-tiny-nosink.gguf");
        CHECK(m == nullptr);
        CHECK(g_log.find("blk.3.attn_sink.weight") != std::string::npos);
        CHECK(g_log.find("missing tensor") != std::string::npos);
        printf("  rejected as expected: %s", g_log.substr(g_log.find("error loading model")).c_str());
    }

    // 3b) the DSpark stages are validated STRICTLY (no lenient GGUF-recorded shapes any more): every stage tensor and extra has exactly its real-relative
    // shape, a wrong one is rejected naming the tensor
    {
        struct Bad { const char * file; const char * what; const char * how; };
        const Bad bad[] = {
            { "dsv4-tiny-mtp-narrowproj.gguf", "blk.6.dspark.main_proj.weight",       "wrong shape" },   // [hidden, 2 * hidden]: only two target layers' worth
            { "dsv4-tiny-mtp-widemarkov.gguf", "blk.8.dspark.markov_w1.weight",       "wrong shape" },   // rank 24 -> 32 in w1 only
            { "dsv4-tiny-mtp-markov2.gguf",    "blk.8.dspark.markov_w2.weight",       "wrong shape" },   // w2 stored [rank, vocab] (transposed)
            { "dsv4-tiny-mtp-conf.gguf",       "blk.8.dspark.confidence_proj.weight", "wrong shape" },   // [1, hidden]: the old provisional shape, without the Markov embedding
            { "dsv4-tiny-mtp-noconf.gguf",     "blk.8.dspark.confidence_proj.weight", "missing tensor" },
            { "dsv4-tiny-mtp-noproj.gguf",     "blk.6.dspark.main_proj.weight",       "missing tensor" },
            { "dsv4-tiny-mtp-stageq.gguf",     "blk.7.attn_q_a.weight",               "wrong shape" },   // a stage block tensor with a wrong shape (was taken from the GGUF)
            { "dsv4-tiny-mtp-midnorm.gguf",    "blk.7.dspark.norm.weight",            "only" },          // an extra on the wrong stage
            { "dsv4-tiny-mtp-nomarkov.gguf",   "blk.8.dspark.markov_w2.weight",       "missing tensor" },
        };
        for (const Bad & b : bad) {
            llama_model * m = load(d + b.file);
            if (m) { fprintf(stderr, "%s: loaded, expected a rejection\n", b.file); }
            CHECK(m == nullptr);
            if (g_log.find(b.what) == std::string::npos || g_log.find(b.how) == std::string::npos) { fprintf(stderr, "%s: log was: %s\n", b.file, g_log.c_str()); }
            CHECK(g_log.find(b.what) != std::string::npos);
            CHECK(g_log.find(b.how) != std::string::npos);
        }
        // metadata that disagrees with the stages
        struct BadKv { const char * file; const char * key; };
        const BadKv badkv[] = {
            { "dsv4-tiny-mtp-nobs.gguf",      "deepseek4.dspark.block_size" },
            { "dsv4-tiny-mtp-notargets.gguf", "deepseek4.dspark.target_layer_ids" },
            { "dsv4-tiny-mtp-targetoob.gguf", "deepseek4.dspark.target_layer_ids" },    // target id 6 >= n_layer
            { "dsv4-tiny-mtp-noiseoob.gguf",  "deepseek4.dspark.noise_token_id" },      // id >= vocab
            { "dsv4-tiny-mtp-norank.gguf",    "deepseek4.dspark.markov_rank" },
            { "dsv4-tiny-mtp-ratio4.gguf",    "compress ratio" },                        // compress_ratios[7] = 4 (the stages are window-only)
        };
        for (const BadKv & b : badkv) {
            llama_model * m = load(d + b.file);
            if (m) { fprintf(stderr, "%s: loaded, expected a rejection\n", b.file); }
            CHECK(m == nullptr);
            if (g_log.find(b.key) == std::string::npos) { fprintf(stderr, "%s: log was: %s\n", b.file, g_log.c_str()); }
            CHECK(g_log.find(b.key) != std::string::npos);
        }
        printf("  rejected %zu wrong-shape / missing stage tensors and %zu inconsistent DSpark keys, each naming the culprit\n", sizeof(bad) / sizeof(bad[0]), sizeof(badkv) / sizeof(badkv[0]));
    }
    // 3b') a subset of exactly the DSpark target layers (convert --layers 3-5 --include-mtp): the stages follow the subset's block_count and the targets are renumbered
    {
        llama_model * m = load(d + "dsv4-tiny-sub-mtp.gguf");
        if (!m) { fprintf(stderr, "load failed: %s\n", g_log.c_str()); }
        CHECK(m != nullptr);
        const auto & hp = m->hparams;
        CHECK(hp.n_layer() == 3 && hp.dsv4_n_mtp == 3 && (int) m->layers.size() == 6);
        CHECK(hp.dsv4_dspark_n_target == 3 && hp.dsv4_dspark_target_layers[0] == 0 && hp.dsv4_dspark_target_layers[1] == 1 && hp.dsv4_dspark_target_layers[2] == 2);
        CHECK(m->layers[3].dsv4.dspark_main_proj && m->layers[3].dsv4.dspark_main_proj->ne[0] == 3 * N_EMBD && m->layers[5].dsv4.dspark_confidence_proj);
        llama_model_free(m);
    }

    // 3b'') the stage-only draft GGUF (convert --mtp-only, Task 16C): block_count stays the main layer count, `deepseek4.dspark.only` says the main layers are absent;
    // it carries the stage blocks blk.6..8, token_embd and output and NOTHING else (no output_norm, no main hc_head, no main layer)
    for (const char * file : { "dsv4-tiny-stages.gguf", "dsv4-tiny-stages-f32.gguf" }) {
        llama_model * m = load(d + file);
        if (!m) { fprintf(stderr, "%s: load failed: %s\n", file, g_log.c_str()); }
        CHECK(m != nullptr);
        const auto & hp = m->hparams;
        CHECK(hp.dsv4_dspark_only && hp.n_layer() == (uint32_t) N_LAYER && hp.dsv4_n_mtp == 3 && (int) m->layers.size() == N_LAYER + 3);
        CHECK(m->tok_embd && m->output && m->tok_embd->ne[0] == N_EMBD && m->tok_embd->ne[1] == VOCAB && m->output->ne[0] == N_EMBD && m->output->ne[1] == VOCAB);
        CHECK(m->output_norm == nullptr && m->dsv4_hc_head_fn == nullptr && m->dsv4_hc_head_base == nullptr && m->dsv4_hc_head_scale == nullptr);
        for (int i = 0; i < N_LAYER; ++i) {
            CHECK(m->layers[i].dsv4.wq_a == nullptr && m->layers[i].dsv4.attn_norm == nullptr);   // no main layer was loaded
        }
        for (int k = 0; k < 3; ++k) {
            const auto & w = m->layers[N_LAYER + k].dsv4;
            CHECK(w.wq_a && w.ffn_gate_exps && w.gate_inp && w.hc_attn_fn);
            CHECK((k == 0) == (w.dspark_main_proj != nullptr) && (k == 2) == (w.dspark_markov_w2 != nullptr && w.dspark_confidence_proj != nullptr));
        }
        CHECK(hp.dsv4_dspark_n_target == 3 && hp.dsv4_dspark_target_layers[2] == 5 && hp.dsv4_dspark_markov_rank == (uint32_t) RANK);
        llama_model_free(m);
    }
    // a stage-only model cannot be a main model: the context refuses it, naming the flag (the main graph builder refuses too)
    {
        llama_model * m = load(d + "dsv4-tiny-stages.gguf");
        CHECK(m != nullptr);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64;
        g_log.clear();
        bool threw = false;
        llama_context * c = nullptr;
        try {
            c = llama_init_from_model(m, cp);
        } catch (const std::exception & e) {
            threw = std::string(e.what()).find("dspark.only") != std::string::npos;
        }
        if (c) { llama_free(c); }
        CHECK(c == nullptr);
        CHECK(threw || g_log.find("dspark.only") != std::string::npos);
        llama_model_free(m);
    }
    // a full GGUF is not "dspark_only"
    {
        llama_model * m = load(d + "dsv4-tiny-mtp-f32.gguf");
        CHECK(m != nullptr && !m->hparams.dsv4_dspark_only && m->output_norm != nullptr);
        llama_model_free(m);
    }
    {
        struct Bad { const char * file; const char * what; const char * how; };
        const Bad bad[] = {
            { "dsv4-tiny-stages-nomarkov.gguf",   "blk.8.dspark.markov_w2.weight", "missing tensor" },
            { "dsv4-tiny-stages-noembed.gguf",    "token_embd.weight",             "missing tensor" },
            { "dsv4-tiny-stages-nohead.gguf",     "output.weight",                 "missing tensor" },
            { "dsv4-tiny-stages-noq.gguf",        "blk.7.attn_q_a.weight",         "missing tensor" },
            { "dsv4-tiny-stages-mainlayer.gguf",  "blk.0.attn_norm.weight",        "dspark.only" },     // a main layer tensor in a stage-only file
            { "dsv4-tiny-stages-noflag.gguf",     "output_norm.weight",            "missing tensor" },  // without the flag the main model tensors are required
            { "dsv4-tiny-stages-targetoob.gguf",  "deepseek4.dspark.target_layer_ids", "block_count" },
        };
        for (const Bad & b : bad) {
            llama_model * m = load(d + b.file);
            if (m) { fprintf(stderr, "%s: loaded, expected a rejection\n", b.file); }
            CHECK(m == nullptr);
            if (g_log.find(b.what) == std::string::npos || g_log.find(b.how) == std::string::npos) { fprintf(stderr, "%s: log was: %s\n", b.file, g_log.c_str()); }
            CHECK(g_log.find(b.what) != std::string::npos);
            CHECK(g_log.find(b.how) != std::string::npos);
        }
        printf("  rejected %zu broken stage-only GGUFs, each naming the culprit\n", sizeof(bad) / sizeof(bad[0]));
    }

    // 3c) main-layer shapes stay strict: attn_o_a transposed is rejected, naming the tensor
    {
        llama_model * m = load(d + "dsv4-tiny-badshape.gguf");
        CHECK(m == nullptr);
        CHECK(g_log.find("blk.0.attn_o_a.weight") != std::string::npos);
        CHECK(g_log.find("wrong shape") != std::string::npos);
        printf("  rejected as expected: %s", g_log.substr(g_log.find("error loading model")).c_str());
    }

    // 3d) a GGUF without the YaRN factor is rejected: the compressed layers would run without YaRN (a silent numerical error)
    {
        llama_model * m = load(d + "dsv4-tiny-noyarn.gguf");
        CHECK(m == nullptr);
        CHECK(g_log.find("deepseek4.rope.scaling.factor") != std::string::npos);
        printf("  rejected as expected: %s", g_log.substr(g_log.find("error loading model")).c_str());
    }

    // 3e) a GGUF without expert_weights_norm is rejected with the key named (model.py always renormalises the top-k for sqrtsoftplus)
    {
        llama_model * m = load(d + "dsv4-tiny-nonorm.gguf");
        CHECK(m == nullptr);
        CHECK(g_log.find("expert_weights_norm") != std::string::npos);
        printf("  rejected as expected: %s", g_log.substr(g_log.find("error loading model")).c_str());
    }

    // 3f) a `convert --layers 1-2,4,5` subset (make_tiny_gguf.SUBSET): blk.0..3 are the ORIGINAL layers 1, 2, 4, 5 (ratios 0, 4, 4, 128), only the original
    // layer 1 was hash-routed (n_hash_layers 1, so the subset's layer 0 routes by tid2eid and layers 1..3 by gate.bias), original_layer_ids carries the mapping
    for (const char * file : { "dsv4-tiny-sub.gguf", "dsv4-tiny-sub-f32.gguf" }) {
        llama_model * m = load(d + file);
        if (!m) { fprintf(stderr, "load failed: %s\n", g_log.c_str()); }
        CHECK(m != nullptr);
        const auto & hp = m->hparams;
        CHECK(hp.n_layer() == 4 && (int) m->layers.size() == 4 && hp.dsv4_n_mtp == 0);
        const uint32_t ratios[4] = { 0, 4, 4, 128 }, orig[4] = { 1, 2, 4, 5 };
        for (uint32_t i = 0; i < 4; ++i) {
            CHECK(hp.compress_ratio(i) == ratios[i]);
            CHECK(hp.dsv4_original_layer(i) == orig[i]);
            const auto & w = m->layers[i].dsv4;
            CHECK((w.comp_wkv != nullptr) == (ratios[i] != 0) && (w.idx_wq_b != nullptr) == (ratios[i] == 4));
            if (i == 0) {
                CHECK(hp.dsv4_is_hash_layer(0) && w.gate_tid2eid && !w.exp_probs_b);
            } else {
                CHECK(!hp.dsv4_is_hash_layer(i) && !w.gate_tid2eid && w.exp_probs_b);
            }
        }
        CHECK(hp.dsv4_is_subset && hp.dsv4_n_hash_layers == 1);
        CHECK(hp.dsv4_dspark_n_target == 2 && hp.dsv4_dspark_target_layers[0] == 2 && hp.dsv4_dspark_target_layers[1] == 3);   // original 4, 5 (3 is not kept)
        llama_model_free(m);
    }
    {   // the full model is not a subset and reports the identity mapping
        llama_model * m = load(d + "dsv4-tiny.gguf");
        CHECK(m && !m->hparams.dsv4_is_subset);
        for (uint32_t i = 0; i < m->hparams.n_layer(); ++i) CHECK(m->hparams.dsv4_original_layer(i) == i);
        llama_model_free(m);
    }

    // 4) a context for the loaded model builds (the V4 memory exists since Task 10; test-deepseek4-memory runs decode through it); more than 32 sequences is a clear error
    {
        llama_model * m = load(d + "dsv4-tiny.gguf");
        CHECK(m != nullptr);
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx = 64;
        llama_context * ctx = llama_init_from_model(m, cp);
        CHECK(ctx != nullptr);
        llama_free(ctx);
        g_log.clear();
        cp.n_ctx = 256 * 33; cp.n_seq_max = 33;   // Task 25A: 1 .. 32 sequence slots (test-deepseek4-multiseq runs them)
        CHECK(llama_init_from_model(m, cp) == nullptr);
        CHECK(g_log.find("holds 1 .. 32 sequences") != std::string::npos);
        llama_model_free(m);
    }

    llama_backend_free();
    printf("test-deepseek4-model: OK\n");
    return 0;
}
