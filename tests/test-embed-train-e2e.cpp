// End-to-end embedding fine-tuning test: overfit 8 synthetic triplets on a real
// model via llama_opt_embd_{init,step}; the mean InfoNCE loss must drop
// sharply (>=5x) within 15 epochs.
//
// Gated: requires LLAMA_TEST_EMBED_MODEL to point at a GGUF model file.

#include "llama.h"
#include "common.h"
#include "embed-train-data.h"

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <string>
#include <vector>

// Fixed learning rate for the overfit run.
static ggml_opt_optimizer_params test_opt_pars(void * userdata) {
    ggml_opt_optimizer_params p = ggml_opt_get_default_optimizer_params(nullptr);
    p.adamw.alpha = p.sgd.alpha = *(const float *) userdata;
    return p;
}

int main() {
    const char * model_path = getenv("LLAMA_TEST_EMBED_MODEL");
    if (!model_path) { printf("SKIP: LLAMA_TEST_EMBED_MODEL not set\n"); return 0; }

    llama_backend_init();
    auto mparams = llama_model_default_params();
    mparams.load_mode = LLAMA_LOAD_MODE_NONE; // training writes to weights; mmap'd weights are read-only
    llama_model * model = llama_model_load_from_file(model_path, mparams);
    if (!model) { fprintf(stderr, "FAIL: model load\n"); return 1; }

    auto cparams = llama_context_default_params();
    cparams.n_ctx = 512; cparams.n_batch = 512; cparams.n_ubatch = 512;
    cparams.kv_unified = true; // packed bins carry many seq_ids in one stream
    // Training needs an F32 KV cache for the backward pass (the server training
    // path forces the same); FA backward on CPU also requires F32 K/V, so keep
    // it disabled here for portability.
    cparams.type_k = GGML_TYPE_F32;
    cparams.type_v = GGML_TYPE_F32;
    cparams.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (!ctx) { fprintf(stderr, "FAIL: context init\n"); return 1; }

    // 8 topic-distinct triplets
    const char * topics[8][3] = {
        {"how do I bake sourdough bread", "Sourdough baking requires a fermented starter and long proofing times.", "The stock market closed higher today on tech earnings."},
        {"what is the capital of France", "Paris is the capital and largest city of France.", "Photosynthesis converts sunlight into chemical energy."},
        {"symptoms of the common cold", "Cold symptoms include runny nose, sore throat, and mild fever.", "The new sports car accelerates from 0 to 60 in 3 seconds."},
        {"how to train a puppy", "Puppy training works best with positive reinforcement and short sessions.", "Quantum computers use qubits instead of classical bits."},
        {"best hiking trails in Colorado", "Colorado offers famous trails like the Manitou Incline and Maroon Bells.", "The recipe calls for two cups of flour and one egg."},
        {"python list comprehension syntax", "List comprehensions use the form [expr for item in iterable if cond].", "The orchestra performed a symphony by Beethoven last night."},
        {"benefits of morning exercise", "Morning workouts boost metabolism and improve focus for the day.", "The senate passed the infrastructure bill after long debate."},
        {"how does a refrigerator work", "Refrigerators move heat using a compressor and refrigerant cycle.", "She planted tomatoes and basil in the garden this spring."},
    };
    std::vector<embed_seq> seqs;
    for (int g = 0; g < 8; g++) {
        for (int r = 0; r < 3; r++) {
            embed_seq s;
            s.tokens = common_tokenize(ctx, topics[g][r], true, true);
            // Same single-EOS constraint as embed_load_triplets_jsonl: vocabs with
            // add_eos_token=true already appended EOS via common_tokenize; avoid doubling it.
            const llama_token eos_tok = llama_vocab_eos(llama_model_get_vocab(model));
            if (s.tokens.empty() || s.tokens.back() != eos_tok) {
                s.tokens.push_back(eos_tok);
            }
            s.role = r == 0 ? EMBED_ROLE_QUERY : (r == 1 ? EMBED_ROLE_POSITIVE : EMBED_ROLE_NEGATIVE);
            s.group_id = g;
            seqs.push_back(std::move(s));
        }
    }
    embed_dataset_params P; P.bin_size = 512;
    std::vector<embed_bin> bins; embed_parse_error err;
    if (!embed_pack_bins(seqs, P, llama_vocab_eos(llama_model_get_vocab(model)), bins, err)) {
        fprintf(stderr, "FAIL: pack: %s\n", err.message.c_str()); return 1;
    }

    // per-job padded maxima
    int32_t ns = 0, nq = 0, nc = 0;
    for (auto & b : bins) {
        ns = std::max(ns, b.n_seqs);
        nq = std::max(nq, (int32_t) b.query_seqs.size());
        nc = std::max(nc, (int32_t) b.cand_seqs.size());
    }

    // NOTE: only F32 tensors are trainable (llama_set_param skips quantized/f16
    // weights), i.e. the norm scales for a GGUF model — so the overfit needs a much
    // larger LR than a full-FT run would. Overridable for experimentation.
    static float lr = 1e-2f;
    if (const char * lr_env = getenv("LLAMA_TEST_EMBED_LR")) {
        lr = (float) atof(lr_env);
    }
    llama_opt_params op = {};             // full-FT (all F32 tensors trainable)
    op.param_filter    = llama_opt_param_filter_all;
    op.get_opt_pars    = test_opt_pars;
    op.get_opt_pars_ud = &lr;
    op.optimizer_type  = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    op.max_grad_norm   = 1.0f;
    llama_opt_embd_params ep = { /*temperature*/ 0.05f, ns, nq, nc };
    llama_opt_embd_init(ctx, model, op, ep);

    float first = -1, last = -1;
    for (int epoch = 0; epoch < 15; epoch++) {
        float epoch_loss = 0; int epoch_q = 0;
        for (auto & b : bins) {
            std::vector<int32_t> pool, qi, ci; std::vector<float> lab, msk;
            embed_bin_fill_loss_inputs(b, true, ns, nq, nc, pool, qi, ci, lab, msk);
            llama_opt_embd_bin bin = {
                b.tokens.data(), b.seq_ids.data(), b.positions.data(),
                pool.data(), qi.data(), ci.data(), lab.data(), msk.data(),
                (int32_t) b.query_seqs.size(),
            };
            float loss_sum = 0;
            if (!llama_opt_embd_step(ctx, &bin, /*train*/ true, &loss_sum)) {
                fprintf(stderr, "FAIL: step error (non-finite loss or alloc)\n"); return 1;
            }
            epoch_loss += loss_sum; epoch_q += bin.n_real_q;
        }
        float mean = epoch_loss / epoch_q;
        printf("epoch %d loss %g\n", epoch, mean);
        fflush(stdout);
        if (epoch == 0) first = mean;
        last = mean;
    }
    if (!(last < first * 0.2f)) {
        fprintf(stderr, "FAIL: no overfit (first=%g last=%g)\n", first, last); return 1;
    }
    printf("OK test-embed-train-e2e (first=%g last=%g)\n", first, last);
    llama_free(ctx); llama_model_free(model);
    return 0;
}
