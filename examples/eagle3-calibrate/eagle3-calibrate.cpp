// EAGLE3 draft-head calibration tool.
//
// Loads an EAGLE3 GGUF (e.g. thoughtworks/Gemma-4-31B-Eagle3 converted via
// scripts/convert-eagle3.py) and measures per-token agreement between the
// draft head's top-1 and the target model's top-1.  Like shortcut-calibrate
// but for the EAGLE3 family — draft head consumes a concatenation of target
// hiddens at the layer indices stored in the GGUF (TW-Eagle3: [2, 29, 56]).
//
// Per iteration:
//   * full target forward on `id_last`
//   * capture target hiddens at eagle3_layer_indices[0..n-1]
//   * concat features = [h_early ‖ h_mid ‖ h_late]  (n_embd*n each)
//   * logits_draft = llama_eagle3_eval(features, id_last)
//   * top1_draft   = argmax(logits_draft)  (remapped via d2t if draft_vocab < target_vocab)
//   * compare to top1_target = argmax(logits_target)
//
// Output: per-confidence-bucket agreement rate + cumulative, identical to
// shortcut-calibrate's format.
//
// Usage:
//   llama-eagle3-calibrate
//       -m  path/to/target.gguf
//       --medusa-model path/to/eagle3.gguf
//       -p "Tell me about speculative decoding."
//       -n 128

#include "common.h"
#include "arg.h"
#include "log.h"
#include "llama.h"
#include "llama-eagle3.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>

static llama_token argmax_logits(const float * logits, int n_vocab) {
    int best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) { best_v = logits[i]; best = i; }
    }
    return (llama_token) best;
}

static float softmax_peak(const float * logits, int n_vocab) {
    float mx = logits[0];
    for (int i = 1; i < n_vocab; ++i) {
        if (logits[i] > mx) { mx = logits[i]; }
    }
    double z = 0.0;
    for (int i = 0; i < n_vocab; ++i) {
        z += std::exp((double)(logits[i] - mx));
    }
    return (float) (1.0 / z);
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_predict = 128;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    common_init();
    llama_backend_init();
    llama_numa_init(params.numa);

    if (params.speculative.medusa_model_path.empty()) {
        LOG_ERR("--medusa-model must point at an EAGLE3 GGUF\n");
        return 1;
    }

    auto init_tgt = common_init_from_params(params);
    llama_model   * model_tgt = init_tgt->model();
    llama_context * ctx_tgt   = init_tgt->context();
    if (!ctx_tgt) { LOG_ERR("failed to load target model\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab_target = llama_vocab_n_tokens(vocab);
    const int n_embd         = llama_model_n_embd(model_tgt);

    llama_eagle3 * eagle3 = llama_eagle3_init(
        params.speculative.medusa_model_path.c_str(), ctx_tgt);
    if (!eagle3) {
        LOG_ERR("failed to init EAGLE3 from %s\n", params.speculative.medusa_model_path.c_str());
        return 1;
    }

    const int n_feat_layers = llama_eagle3_get_n_feature_layers(eagle3);
    const int draft_vocab   = llama_eagle3_get_draft_vocab_size(eagle3);
    const int n_vocab_draft = draft_vocab > 0 ? draft_vocab : n_vocab_target;
    const int n_embd_eagle  = llama_eagle3_get_n_embd(eagle3);

    const int32_t * layer_indices = llama_eagle3_get_layer_indices(eagle3);
    const int32_t * d2t           = llama_eagle3_get_d2t(eagle3);  // may be null

    LOG_INF("eagle3-calibrate: n_feat_layers=%d, draft_vocab=%d, n_embd=%d, layers=[",
            n_feat_layers, draft_vocab, n_embd_eagle);
    std::vector<int32_t> layer_idxs;
    for (int k = 0; k < n_feat_layers; ++k) {
        layer_idxs.push_back(layer_indices[k]);
        LOG_INF("%s%d", k ? "," : "", layer_indices[k]);
    }
    LOG_INF("]\n");

    if (n_embd_eagle != n_embd) {
        LOG_ERR("EAGLE3 n_embd (%d) != target n_embd (%d) — incompatible models\n",
                n_embd_eagle, n_embd);
        llama_eagle3_free(eagle3);
        return 1;
    }

    if (llama_set_layer_output_indices(ctx_tgt, layer_idxs.data(), (int32_t) layer_idxs.size()) < 0) {
        LOG_ERR("set_layer_output_indices failed\n");
        llama_eagle3_free(eagle3);
        return 1;
    }

    std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);
    if (inp.empty()) { LOG_ERR("empty prompt\n"); llama_eagle3_free(eagle3); return 1; }

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    llama_decode(ctx_tgt, llama_batch_get_one(inp.data(), (int) inp.size() - 1));
    llama_token id_last = inp.back();

    const int n_predict   = params.n_predict;
    std::vector<float> features(n_feat_layers * n_embd);

    int64_t n_agree       = 0;
    int64_t n_disagree    = 0;
    double  sum_p_agree   = 0.0;
    double  sum_p_disagree = 0.0;

    constexpr int BUCKETS = 10;
    std::vector<int64_t> agree_by_bucket(BUCKETS, 0);
    std::vector<int64_t> total_by_bucket(BUCKETS, 0);

    int n_generated = 0;
    for (int step = 0; step < n_predict; ++step) {
        // Step A: target decode of id_last → produces features[P] (where P is
        // id_last's position) and target_top1 (target's prediction for P+1).
        llama_batch b = llama_batch_get_one(&id_last, 1);
        if (llama_decode(ctx_tgt, b) != 0) {
            LOG_ERR("target decode failed at step %d\n", step);
            break;
        }

        float * logits = llama_get_logits_ith(ctx_tgt, 0);
        if (!logits) break;
        llama_token target_top1 = argmax_logits(logits, n_vocab_target);

        // Concat the captured hiddens in the order stored in the EAGLE3 GGUF.
        bool all_captured = true;
        for (int k = 0; k < n_feat_layers; ++k) {
            float * h = llama_get_layer_output(ctx_tgt, layer_idxs[k]);
            if (!h) {
                LOG_ERR("no layer-%d output captured (step %d)\n", layer_idxs[k], step);
                all_captured = false;
                break;
            }
            memcpy(&features[(size_t) k * n_embd], h, (size_t) n_embd * sizeof(float));
        }
        if (!all_captured) break;

        // Step B: target decode of target_top1 → produces target_top2 (target's
        // prediction for P+2).  The head trained as
        //   features[idx] + tokens[idx+1] → tokens[idx+2]
        // so its prediction corresponds to position P+2, not P+1.  We need
        // target_top2 for the comparison to be meaningful.
        llama_batch b2 = llama_batch_get_one(&target_top1, 1);
        if (llama_decode(ctx_tgt, b2) != 0) {
            LOG_ERR("target decode (lookahead) failed at step %d\n", step);
            break;
        }
        float * logits2 = llama_get_logits_ith(ctx_tgt, 0);
        if (!logits2) break;
        llama_token target_top2 = argmax_logits(logits2, n_vocab_target);

        // Step C: head eval — input is target_top1 (= tokens[P+1]), not id_last.
        float * draft_logits = llama_eagle3_eval(eagle3, features.data(), target_top1);
        if (!draft_logits) {
            LOG_ERR("eagle3_eval returned null at step %d\n", step);
            break;
        }

        // d2t is an OFFSET table, not absolute indices: target_idx = draft_idx + d2t[draft_idx].
        // (See SpecForge/EAGLE convention.)  Flat values in d2t[k] for a contiguous range
        // of draft indices indicate the target vocab is dense there.
        llama_token draft_top1_raw = argmax_logits(draft_logits, n_vocab_draft);
        llama_token draft_top1     = d2t
            ? (llama_token)((int32_t) draft_top1_raw + d2t[draft_top1_raw])
            : draft_top1_raw;
        float            p              = softmax_peak(draft_logits, n_vocab_draft);

        const int bucket = std::min(BUCKETS - 1, (int) (p * BUCKETS));
        total_by_bucket[bucket]++;
        // Compare draft prediction (for P+2) with target's prediction for P+2.
        if (draft_top1 == target_top2) {
            n_agree++;
            sum_p_agree += p;
            agree_by_bucket[bucket]++;
        } else {
            n_disagree++;
            sum_p_disagree += p;
        }

        if (step < 8) {
            LOG_INF("step %d: target_top1='%s' (%d)   target_top2='%s' (%d)   draft='%s' (%d, p=%.3f)\n",
                    step,
                    common_token_to_piece(ctx_tgt, target_top1).c_str(), (int) target_top1,
                    common_token_to_piece(ctx_tgt, target_top2).c_str(), (int) target_top2,
                    common_token_to_piece(ctx_tgt, draft_top1).c_str(),  (int) draft_top1, p);
        }

        // Advance the conversation by 2 tokens (target_top1, target_top2) since
        // we already decoded both.  Next iter starts at id_last = target_top2.
        LOG("%s%s",
            common_token_to_piece(ctx_tgt, target_top1).c_str(),
            common_token_to_piece(ctx_tgt, target_top2).c_str());
        n_generated += 2;
        id_last = target_top2;
        if (llama_vocab_is_eog(vocab, id_last)) break;
    }

    LOG("\n\n");
    LOG_INF("=== eagle3-calibrate summary (%d tokens) ===\n", n_generated);
    if (n_generated == 0) {
        llama_eagle3_free(eagle3);
        return 0;
    }

    const double total   = (double) (n_agree + n_disagree);
    const double agree_p = 100.0 * n_agree / total;
    const double mp_a    = n_agree    > 0 ? sum_p_agree    / n_agree    : 0.0;
    const double mp_d    = n_disagree > 0 ? sum_p_disagree / n_disagree : 0.0;
    LOG_INF("EAGLE3 head:  agree=%.2f%%   mean p(agree)=%.3f   mean p(disagree)=%.3f\n",
            agree_p, mp_a, mp_d);

    LOG_INF("  p(top1) bucket     agree/total   rate        cumulative>=lo:  agree/total    rate\n");
    int64_t cum_agree = 0, cum_total = 0;
    for (int b = BUCKETS - 1; b >= 0; --b) {
        cum_agree += agree_by_bucket[b];
        cum_total += total_by_bucket[b];
        const double r     = total_by_bucket[b] > 0
            ? 100.0 * (double) agree_by_bucket[b] / (double) total_by_bucket[b] : 0.0;
        const double cum_r = cum_total > 0
            ? 100.0 * (double) cum_agree / (double) cum_total : 0.0;
        LOG_INF("  [%.1f, %.1f):    %5lld/%5lld   %6.2f%%   >= %.1f:          %5lld/%5lld   %6.2f%%\n",
                b / (float) BUCKETS, (b + 1) / (float) BUCKETS,
                (long long) agree_by_bucket[b], (long long) total_by_bucket[b], r,
                b / (float) BUCKETS,
                (long long) cum_agree, (long long) cum_total, cum_r);
    }

    llama_eagle3_free(eagle3);
    return 0;
}
