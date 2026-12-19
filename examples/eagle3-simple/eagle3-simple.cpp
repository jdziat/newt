// eagle3-simple: standalone CLI for EAGLE3 draft=1 speculative decoding.
//
// Pairs a target model with a llama-trained EAGLE3 GGUF head and runs
// generation while measuring tokens/sec, draft accept rate, and (optionally)
// against a baseline (target-only) run with --draft-max 0.
//
// Per iteration:
//   1. head.eval(features_at_p, t_{p+1})  -> draft for t_{p+2}
//   2. target.decode batch [t_{p+1} @ p+1, draft @ p+2]
//      - logits[0] => target's true t_{p+2}
//      - logits[1] => target's t_{p+3}-if-draft-correct
//      - layer outputs at batch positions captured into a per-position buf
//   3. compare draft vs target's argmax of logits[0]:
//        ACCEPT -> emit (t_{p+1}, draft); n_past += 2; t_{p+1}_next = argmax(logits[1])
//        REJECT -> emit (t_{p+1});        n_past += 1; t_{p+1}_next = argmax(logits[0]);
//                  KV at the wrong position is removed via seq_rm.
//
// Bootstrap decodes the WHOLE prompt (not prompt[:-1]) so the head's input
// features are aligned with the head's input token (= target's argmax of
// the prompt's last logits).

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-eagle3.h"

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

    // Spec dec is on iff a head was provided AND --draft-max != 0.  Allow
    // --medusa-model as alias for back-compat with calibration scripts.
    std::string head_path;
    if (!params.speculative.eagle3_model_paths.empty()) {
        head_path = params.speculative.eagle3_model_paths.front();
    } else if (!params.speculative.medusa_model_path.empty()) {
        head_path = params.speculative.medusa_model_path;
    }

    const bool spec_dec = !head_path.empty() && params.speculative.draft.n_max != 0;

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init_tgt = common_init_from_params(params);
    llama_model   * model_tgt = init_tgt->model();
    llama_context * ctx_tgt   = init_tgt->context();
    if (!ctx_tgt) {
        LOG_ERR("failed to load target model\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd  = llama_model_n_embd(model_tgt);

    llama_eagle3 * eagle3 = nullptr;
    int n_feat_layers = 0;
    const int32_t * layer_indices = nullptr;
    const int32_t * d2t = nullptr;
    int n_vocab_draft = n_vocab;
    std::vector<float> features;

    if (spec_dec) {
        eagle3 = llama_eagle3_init(head_path.c_str(), ctx_tgt);
        if (!eagle3) {
            LOG_ERR("failed to init EAGLE3 from %s\n", head_path.c_str());
            return 1;
        }
        n_feat_layers = llama_eagle3_get_n_feature_layers(eagle3);
        layer_indices = llama_eagle3_get_layer_indices(eagle3);
        d2t           = llama_eagle3_get_d2t(eagle3);
        const int draft_vocab = llama_eagle3_get_draft_vocab_size(eagle3);
        n_vocab_draft = draft_vocab > 0 ? draft_vocab : n_vocab;

        std::vector<int32_t> idxs(layer_indices, layer_indices + n_feat_layers);
        if (llama_set_layer_output_indices(ctx_tgt, idxs.data(), n_feat_layers) < 0) {
            LOG_ERR("set_layer_output_indices failed\n");
            return 1;
        }
        // Capture per-position hiddens (default is last-token-only, which
        // breaks our batch_pos=1 read after a 2-token verify decode).
        llama_set_layer_output_all_tokens(ctx_tgt, true);
        features.resize((size_t) n_feat_layers * n_embd);

        LOG_INF("EAGLE3: n_feat_layers=%d, draft_vocab=%d, layers=[", n_feat_layers, draft_vocab);
        for (int k = 0; k < n_feat_layers; ++k) LOG_INF("%s%d", k ? "," : "", layer_indices[k]);
        LOG_INF("]\n");
    } else {
        LOG_INF("baseline mode (no spec dec)\n");
    }

    std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);
    if (inp.empty()) { LOG_ERR("empty prompt\n"); return 1; }

    LOG("\n");
    for (auto id : inp) LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());

    // -----------------------------------------------------------------------
    // Bootstrap: decode the WHOLE prompt so that features at the last prompt
    // position are captured (head's first input = features_at_L-1 + id_last).
    const auto t_enc_start = ggml_time_us();
    if (llama_decode(ctx_tgt, llama_batch_get_one(inp.data(), (int) inp.size())) != 0) {
        LOG_ERR("prompt decode failed\n");
        return 1;
    }
    const auto t_enc_end = ggml_time_us();

    int n_past = (int) inp.size();  // next position to fill

    // Initial id_last = target's argmax for the position right after the prompt.
    llama_token id_last;
    {
        float * lg = llama_get_logits_ith(ctx_tgt, (int) inp.size() - 1);
        if (!lg) { LOG_ERR("no logits at prompt tail\n"); return 1; }
        id_last = argmax_logits(lg, n_vocab);
    }

    // Capture features at the last decoded position (= prompt[L-1]).
    auto capture_features_at = [&](int batch_pos) {
        for (int k = 0; k < n_feat_layers; ++k) {
            float * h = llama_get_layer_output(ctx_tgt, layer_indices[k]);
            if (!h) { LOG_ERR("null layer output for layer %d\n", layer_indices[k]); return false; }
            int n_tok_layer = llama_get_layer_output_n_tokens(ctx_tgt, layer_indices[k]);
            const int idx = batch_pos < 0 ? n_tok_layer + batch_pos : batch_pos;
            if (idx < 0 || idx >= n_tok_layer) {
                LOG_ERR("batch_pos %d out of range (n_tok_layer=%d)\n", batch_pos, n_tok_layer);
                return false;
            }
            const float * src = h + (size_t) idx * n_embd;
            memcpy(&features[(size_t) k * n_embd], src, (size_t) n_embd * sizeof(float));
        }
        return true;
    };
    if (spec_dec && !capture_features_at(-1)) return 1;

    // -----------------------------------------------------------------------
    // Generation loop
    llama_batch batch_tgt = llama_batch_init(llama_n_batch(ctx_tgt), 0, 1);

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;
    int n_iters   = 0;
    bool stop     = false;

    int64_t t_head_us   = 0;
    int64_t t_decode_us = 0;
    int64_t t_verify_us = 0;

    const auto t_gen_start = ggml_time_us();

    while (!stop) {
        const auto t_iter_0 = ggml_time_us();

        // 1. Draft via head (if spec dec)
        llama_token draft = -1;
        if (spec_dec) {
            float * dl = llama_eagle3_eval(eagle3, features.data(), id_last);
            if (!dl) { LOG_ERR("eagle3_eval null\n"); break; }
            const llama_token raw = argmax_logits(dl, n_vocab_draft);
            draft = d2t ? (llama_token) ((int32_t) raw + d2t[raw]) : raw;
            n_drafted++;
            // Reset the head's internal KV between draft attempts so each
            // draft is computed from kv_len=0 (matching what calibrate does
            // and what the head was trained for).
            llama_eagle3_reset(eagle3);
        }
        const auto t_1 = ggml_time_us();
        t_head_us += t_1 - t_iter_0;

        // 2. Verify with target
        common_batch_clear(batch_tgt);
        common_batch_add(batch_tgt, id_last, n_past, { 0 }, true);
        if (spec_dec) {
            common_batch_add(batch_tgt, draft, n_past + 1, { 0 }, true);
        }
        if (llama_decode(ctx_tgt, batch_tgt) != 0) {
            LOG_ERR("target decode failed\n");
            break;
        }
        const auto t_2 = ggml_time_us();
        t_decode_us += t_2 - t_1;

        // 3. Extract logits, run verification
        float * lg0 = llama_get_logits_ith(ctx_tgt, 0);
        if (!lg0) break;
        const llama_token real_next = argmax_logits(lg0, n_vocab);

        bool accepted = false;
        llama_token tgt_after_draft = 0;
        if (spec_dec && draft == real_next) {
            accepted = true;
            n_accept++;
            float * lg1 = llama_get_logits_ith(ctx_tgt, 1);
            if (!lg1) break;
            tgt_after_draft = argmax_logits(lg1, n_vocab);
        }

        // 4. Emit tokens
        LOG("%s", common_token_to_piece(ctx_tgt, id_last).c_str());
        n_predict++;
        if (llama_vocab_is_eog(vocab, id_last)) { stop = true; break; }
        if (params.n_predict >= 0 && n_predict >= params.n_predict) { stop = true; break; }

        if (accepted) {
            LOG("%s", common_token_to_piece(ctx_tgt, draft).c_str());
            n_predict++;
            if (llama_vocab_is_eog(vocab, draft)) { stop = true; break; }
            if (params.n_predict >= 0 && n_predict >= params.n_predict) { stop = true; break; }
        }

        // 5. Advance state for next iteration
        if (accepted) {
            n_past += 2;
            id_last = tgt_after_draft;
            if (spec_dec && !capture_features_at(1)) break;
        } else {
            n_past += 1;
            id_last = real_next;
            if (spec_dec) {
                if (!capture_features_at(0)) break;
                // Remove KV cells for the rejected draft position (n_past..end)
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, n_past, -1);
            }
        }

        const auto t_iter_end = ggml_time_us();
        t_verify_us += t_iter_end - t_2;
        n_iters++;
    }

    const auto t_gen_end = ggml_time_us();

    LOG("\n\n");

    const double enc_ms = (t_enc_end - t_enc_start) / 1e3;
    const double gen_s  = (t_gen_end - t_gen_start) / 1e6;
    const double tps    = gen_s > 0 ? (double) n_predict / gen_s : 0.0;

    LOG_INF("=== eagle3-simple summary ===\n");
    LOG_INF("prompt tokens:   %zu\n", inp.size());
    LOG_INF("prompt eval:     %.2f ms\n", enc_ms);
    LOG_INF("generated:       %d tokens in %.2fs  =>  %.2f tok/s\n", n_predict, gen_s, tps);
    if (spec_dec) {
        const double accept_pct = n_drafted > 0 ? 100.0 * (double) n_accept / (double) n_drafted : 0.0;
        const double mean_acc   = n_iters   > 0 ? (double) n_predict / (double) n_iters : 0.0;
        LOG_INF("drafts:          %d  (accepted %d, %.2f%%)\n", n_drafted, n_accept, accept_pct);
        LOG_INF("iterations:      %d (avg tokens/iter: %.2f)\n", n_iters, mean_acc);
        LOG_INF("breakdown:       head=%.1fms  decode=%.1fms  verify=%.1fms\n",
                t_head_us / 1e3, t_decode_us / 1e3, t_verify_us / 1e3);
    }

    llama_batch_free(batch_tgt);
    if (eagle3) llama_eagle3_free(eagle3);

    return 0;
}
