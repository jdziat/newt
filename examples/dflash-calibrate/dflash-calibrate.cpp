// DFlash block-prediction calibration tool.
//
// Loads a DFlash GGUF + target model, materializes the prompt features into
// the draft KV cache, then runs block prediction.  Compares each block
// position's argmax against the target's autoregressive argmax to measure
// per-position acceptance rate.
//
// Usage:
//   llama-dflash-calibrate \
//       -m  path/to/target.gguf \
//       --dflash-model path/to/dflash.gguf \
//       -p "..." -n 128

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-dflash.h"

#include <algorithm>
#include <cfloat>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static llama_token argmax_logits(const float * logits, int n_vocab) {
    llama_token best = 0;
    float best_v = -FLT_MAX;
    for (int v = 0; v < n_vocab; ++v) {
        if (logits[v] > best_v) { best_v = logits[v]; best = v; }
    }
    return best;
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_predict = 128;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    common_init();

    if (params.speculative.dflash_model_path.empty()) {
        LOG_ERR("--dflash-model is required\n");
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init_tgt = common_init_from_params(params);
    llama_model   * model_tgt = init_tgt->model();
    llama_context * ctx_tgt   = init_tgt->context();
    if (!ctx_tgt) {
        LOG_ERR("failed to load target model\n");
        return 1;
    }

    const llama_vocab * vocab    = llama_model_get_vocab(model_tgt);
    const int                n_vocab  = llama_vocab_n_tokens(vocab);
    const int                n_embd   = llama_model_n_embd(model_tgt);

    llama_dflash * dflash = llama_dflash_init(params.speculative.dflash_model_path.c_str(), ctx_tgt);
    if (!dflash) {
        LOG_ERR("failed to init DFlash from %s\n", params.speculative.dflash_model_path.c_str());
        return 1;
    }

    const int             block_size      = llama_dflash_get_block_size(dflash);
    const int             n_feat_layers   = llama_dflash_get_n_feature_layers(dflash);
    const int32_t       * layer_indices   = llama_dflash_get_layer_indices(dflash);
    const llama_token mask_token_id  = (llama_token) llama_dflash_get_mask_token_id(dflash);

    LOG_INF("DFlash: block_size=%d, n_feat_layers=%d, mask_token=%d, layers=[",
            block_size, n_feat_layers, (int) mask_token_id);
    std::vector<int32_t> idxs(layer_indices, layer_indices + n_feat_layers);
    for (int k = 0; k < n_feat_layers; ++k) {
        LOG_INF("%s%d", k ? "," : "", layer_indices[k]);
    }
    LOG_INF("]\n");

    // Configure target to capture layer outputs at the indices DFlash expects.
    if (llama_set_layer_output_indices(ctx_tgt, idxs.data(), n_feat_layers) < 0) {
        LOG_ERR("set_layer_output_indices failed\n");
        llama_dflash_free(dflash);
        return 1;
    }
    llama_set_layer_output_all_tokens(ctx_tgt, true);

    std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);
    if (inp.empty()) { LOG_ERR("empty prompt\n"); llama_dflash_free(dflash); return 1; }

    LOG("\n");
    for (auto id : inp) LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());

    // Decode the full prompt; this populates per-position layer outputs.
    if (llama_decode(ctx_tgt, llama_batch_get_one(inp.data(), (int) inp.size())) != 0) {
        LOG_ERR("prompt decode failed\n");
        llama_dflash_free(dflash);
        return 1;
    }

    // Materialize only the LAST `ctx_for_mat` tokens of the prompt as DFlash
    // context — matching what the head was trained for.  --ctx-len at training
    // time defines how many context tokens each example saw; inference must
    // use the same window or the head sees an out-of-distribution input
    // distribution.  Override via LLAMA_DFLASH_CTX_LEN env var.
    const int ctx_for_mat = []() {
        const char * env = getenv("LLAMA_DFLASH_CTX_LEN");
        return env ? std::max(1, atoi(env)) : 1;
    }();
    const int n_prompt = (int) inp.size();
    const int n_ctx    = std::min(n_prompt, ctx_for_mat);
    const int prompt_offset = n_prompt - n_ctx;
    LOG_INF("materializing %d context tokens (prompt has %d), starting at pos %d\n",
            n_ctx, n_prompt, prompt_offset);

    std::vector<float> features((size_t) n_ctx * n_feat_layers * n_embd);
    for (int k = 0; k < n_feat_layers; ++k) {
        float * h = llama_get_layer_output(ctx_tgt, layer_indices[k]);
        if (!h) {
            LOG_ERR("null layer output for layer %d\n", layer_indices[k]);
            llama_dflash_free(dflash);
            return 1;
        }
        const int n_tok_layer = llama_get_layer_output_n_tokens(ctx_tgt, layer_indices[k]);
        if (n_tok_layer < n_prompt) {
            LOG_ERR("layer %d has %d tokens, expected >=%d\n", layer_indices[k], n_tok_layer, n_prompt);
            llama_dflash_free(dflash);
            return 1;
        }
        for (int t = 0; t < n_ctx; ++t) {
            memcpy(&features[((size_t) t * n_feat_layers + (size_t) k) * n_embd],
                   h + (size_t) (prompt_offset + t) * n_embd,
                   (size_t) n_embd * sizeof(float));
        }
    }

    // Training uses RELATIVE positions starting at 0 (KV pos = [0..ctx_len-1]
    // for context, [ctx_len..ctx_len+block_size-1] for block).  Use the same
    // RoPE position scheme here so the head sees inputs from the distribution
    // it was trained on, regardless of where the prompt sits in the full
    // sequence.
    std::vector<int32_t> positions(n_ctx);
    for (int t = 0; t < n_ctx; ++t) positions[t] = t;

    llama_dflash_reset(dflash);
    if (!llama_dflash_materialize(dflash, features.data(), positions.data(), n_ctx)) {
        LOG_ERR("dflash_materialize failed\n");
        llama_dflash_free(dflash);
        return 1;
    }

    // ------------------------------------------------------------------------
    // Calibration loop.  At each iteration:
    //   * build block_in = [id_last (anchor), mask, mask, ..., mask] of length block_size
    //   * dflash.decode(block_in, n_past) → block_size logit slices
    //   * autoregressive target decode for block_size steps to get ground truth
    //   * compare each predicted position vs target's argmax
    //
    // Per-position acceptance: dflash predicts position p+1 from logits[p].
    // For p=0 the prediction is from the anchor; for p>=1 it's from a masked
    // input — that's the harder case the head was trained for.
    int n_iters = 0;
    int n_predict_total = 0;
    std::vector<int> pos_correct(block_size, 0);
    std::vector<int> pos_total  (block_size, 0);

    llama_token id_last = inp.back();
    int n_past = n_prompt;

    // Single-iteration test only: each iter would need fresh features at the
    // updated prompt position to match training, which requires re-decoding.
    // For a clean validation signal, the first iter (with the prompt-tail's
    // features as ctx) is sufficient — we get block_size data points.
    const int max_iters = 1;
    for (int it = 0; it < max_iters; ++it) {
        // 1) DFlash predicts a block in one shot
        std::vector<llama_token> block_in(block_size);
        block_in[0] = id_last;
        for (int b = 1; b < block_size; ++b) block_in[b] = mask_token_id;

        // base_pos = n_ctx matches training: Q positions are
        // [ctx_len, ctx_len+1, ..., ctx_len+block_size-1].  The head only ever
        // saw block_pos starting at ctx_len, never at the absolute n_past.
        float * dflash_logits = llama_dflash_decode(dflash, block_in.data(), n_ctx);
        if (!dflash_logits) {
            LOG_ERR("dflash_decode returned null at iter %d\n", it);
            break;
        }
        std::vector<llama_token> dflash_pred(block_size);
        for (int b = 0; b < block_size; ++b) {
            dflash_pred[b] = argmax_logits(dflash_logits + (size_t) b * n_vocab, n_vocab);
        }

        // 2) Target autoregressive ground truth.  Each step extends n_past by 1.
        std::vector<llama_token> target_pred(block_size);
        llama_token cur = id_last;
        for (int b = 0; b < block_size; ++b) {
            if (llama_decode(ctx_tgt, llama_batch_get_one(&cur, 1)) != 0) {
                LOG_ERR("target decode failed at iter %d block pos %d\n", it, b);
                break;
            }
            float * lg = llama_get_logits_ith(ctx_tgt, 0);
            if (!lg) { break; }
            target_pred[b] = argmax_logits(lg, n_vocab);
            cur = target_pred[b];
        }

        // 3) Compare per-position
        for (int b = 0; b < block_size; ++b) {
            pos_total[b]++;
            if (dflash_pred[b] == target_pred[b]) pos_correct[b]++;
        }

        // 4) Print first iteration detail
        if (it == 0) {
            LOG_INF("\n=== iter 0 block pred vs target ===\n");
            for (int b = 0; b < block_size; ++b) {
                LOG_INF("  pos %2d: dflash='%s' (%d)  target='%s' (%d)  %s\n",
                        b,
                        common_token_to_piece(ctx_tgt, dflash_pred[b]).c_str(), (int) dflash_pred[b],
                        common_token_to_piece(ctx_tgt, target_pred[b]).c_str(), (int) target_pred[b],
                        dflash_pred[b] == target_pred[b] ? "✓" : "✗");
            }
        }

        // 5) Advance.  Use target's last token as next iter's anchor.
        id_last = target_pred[block_size - 1];
        n_past += block_size;
        n_predict_total += block_size;
        n_iters++;

        if (llama_vocab_is_eog(vocab, id_last)) break;
        if (params.n_predict >= 0 && n_predict_total >= params.n_predict) break;
    }

    LOG("\n\n=== DFlash calibrate summary (%d iters × block %d = %d tokens) ===\n",
        n_iters, block_size, n_predict_total);
    int total_correct = 0, total_attempts = 0;
    for (int b = 0; b < block_size; ++b) {
        if (pos_total[b] > 0) {
            const double rate = 100.0 * (double) pos_correct[b] / (double) pos_total[b];
            LOG_INF("  pos %2d:  %3d/%3d   %.2f%%\n", b, pos_correct[b], pos_total[b], rate);
            total_correct += pos_correct[b];
            total_attempts += pos_total[b];
        }
    }
    if (total_attempts > 0) {
        const double avg_rate = 100.0 * (double) total_correct / (double) total_attempts;
        LOG_INF("  ----\n  AVG:    %3d/%3d   %.2f%%\n", total_correct, total_attempts, avg_rate);
    }

    llama_dflash_free(dflash);
    return 0;
}
