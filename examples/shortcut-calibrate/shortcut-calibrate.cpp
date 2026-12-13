// Shortcut-head calibration tool.
//
// Runs a full target-model forward for every generated token, then for
// each multiskip / shortcut head compares the head's top-1 prediction
// against the target's top-1.  Reports per-head agreement rates and
// confidence distributions — the number you need before committing to
// an early-exit inference path.
//
// Usage:
//   llama-shortcut-calibrate
//       -m path/to/target.gguf
//       --medusa-model path/to/gemma4-multiskip.best.gguf
//       -p "The capital of France is" -n 128
//
// The tool tells the target context to capture the `l_out` hidden state
// at every layer listed in the multiskip GGUF's `medusa.layer_indices`
// key (e.g. {15, 30, 45}).  For each decode iteration:
//
//   * target_top1    = argmax(target logits)
//   * head_k_top1    = argmax(medusa_eval(head=k, h = l_out[layer_indices[k]]))
//   * agreement[k]  += (target_top1 == head_k_top1)
//   * head_k_p       = softmax(head_k_logits)[head_k_top1]
//
// At the end we print per-head agreement, mean confidence on agreement
// vs disagreement, and suggested confidence thresholds.

#include "common.h"
#include "arg.h"
#include "log.h"
#include "llama.h"
#include "llama-medusa.h"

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
        if (logits[i] > mx) mx = logits[i];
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
        LOG_ERR("--medusa-model must point at a shortcut or multiskip GGUF\n");
        return 1;
    }

    // ------------------------------------------------------------------
    // Load target model + context.
    // ------------------------------------------------------------------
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

    // ------------------------------------------------------------------
    // Load shortcut head.  Two modes:
    //   (a) Integrated: load weights into target model graph (zero overhead)
    //   (b) Standalone: load as separate medusa model (legacy path)
    //
    // LLAMA_INTEGRATED_SHORTCUT=1 forces the integrated path.
    // Default: try integrated first, fall back to standalone.
    // ------------------------------------------------------------------
    const char * int_env = getenv("LLAMA_INTEGRATED_SHORTCUT");
    const bool force_standalone = int_env && atoi(int_env) == 0;
    bool use_integrated = false;
    llama_medusa * medusa = nullptr;

    // Try integrated path: load shortcut MLP into the target graph
    if (!force_standalone &&
        llama_model_load_shortcut(model_tgt, params.speculative.medusa_model_path.c_str()) == 0) {
        use_integrated = true;
        // Force graph rebuild so the new shortcut branches are included
        llama_context_invalidate_graph(ctx_tgt);
        const int n_sc = llama_get_n_shortcut_heads(model_tgt);
        LOG_INF("shortcut-calibrate: INTEGRATED mode (zero-overhead), %d heads at layers=[", n_sc);
        for (int k = 0; k < n_sc; ++k) {
            LOG_INF("%s%d", k ? "," : "", llama_get_shortcut_layer_ith(model_tgt, k));
        }
        LOG_INF("]\n");
    } else if (!force_standalone) {
        LOG_WRN("integrated shortcut load failed, falling back to standalone\n");
    }

    // Fall back to standalone medusa path
    if (!use_integrated) {
        medusa = llama_medusa_init(
            params.speculative.medusa_model_path.c_str(), ctx_tgt);
        if (!medusa) {
            LOG_ERR("failed to init medusa from %s\n", params.speculative.medusa_model_path.c_str());
            return 1;
        }

        const auto mode   = llama_medusa_get_mode(medusa);
        const int n_heads_m = llama_medusa_get_n_heads(medusa);
        const int n_layer_idx = llama_medusa_get_n_layer_indices(medusa);

        if (mode != LLAMA_MEDUSA_SHORTCUT && mode != LLAMA_MEDUSA_MULTISKIP) {
            LOG_ERR("expected shortcut or multiskip mode, got mode=%d\n", (int) mode);
            llama_medusa_free(medusa);
            return 1;
        }
        if (n_layer_idx <= 0) {
            LOG_ERR("medusa GGUF has no medusa.layer_indices — rebuild it with the\n"
                    "current medusa-train (commit >= eaa15ea)\n");
            llama_medusa_free(medusa);
            return 1;
        }

        LOG_INF("shortcut-calibrate: STANDALONE mode=%s, n_heads=%d, layer_indices=[",
                mode == LLAMA_MEDUSA_SHORTCUT ? "shortcut" : "multiskip",
                n_heads_m);
        (void) n_heads_m;
    }

    // Build layer indices list (from integrated path or medusa)
    std::vector<int32_t> layer_idxs;
    int n_heads = 1;
    if (use_integrated) {
        n_heads = llama_get_n_shortcut_heads(model_tgt);
        for (int k = 0; k < n_heads; ++k) {
            layer_idxs.push_back(llama_get_shortcut_layer_ith(model_tgt, k));
        }
    } else {
        n_heads = llama_medusa_get_n_heads(medusa);
        const int n_layer_idx = llama_medusa_get_n_layer_indices(medusa);
        for (int k = 0; k < n_layer_idx; ++k) {
            int li = llama_medusa_get_layer_index(medusa, k);
            layer_idxs.push_back(li);
            LOG_INF("%s%d", k ? "," : "", li);
        }
        LOG_INF("]\n");
    }

    // Tell the target context to capture l_out at each checkpoint layer
    // (only needed for standalone medusa path — integrated reads from graph)
    if (!use_integrated) {
        if (llama_set_layer_output_indices(ctx_tgt, layer_idxs.data(), (int32_t) layer_idxs.size()) < 0) {
            LOG_ERR("set_layer_output_indices failed\n");
            llama_medusa_free(medusa);
            return 1;
        }
    }

    // ------------------------------------------------------------------
    // Tokenize prompt, prime the KV cache, then decode n_predict tokens.
    // ------------------------------------------------------------------
    std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);
    if (inp.empty()) {
        LOG_ERR("empty prompt\n");
        llama_medusa_free(medusa);
        return 1;
    }

    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    llama_decode(ctx_tgt, llama_batch_get_one(inp.data(), (int) inp.size() - 1));

    llama_token id_last = inp.back();

    const int n_predict = params.n_predict;

    // ------------------------------------------------------------------
    // SPECULATIVE DECODE MODE: lossless K=1 speculation with KV rollback.
    // Activated by LLAMA_SPEC_SHORTCUT=1.
    // Uses shortcut head as draft, verifies against target in same batch.
    // ------------------------------------------------------------------
    const bool spec_mode = getenv("LLAMA_SPEC_SHORTCUT") &&
                           atoi(getenv("LLAMA_SPEC_SHORTCUT")) != 0;
    if (spec_mode && use_integrated) {
        const char * st_env = getenv("LLAMA_EARLYEXIT_THRESHOLD");
        const float spec_threshold = (st_env && atof(st_env) > 0) ? (float) atof(st_env) : 0.8f;
        LOG_INF("speculative-shortcut: lossless K=1 spec-dec, threshold=%.2f\n", spec_threshold);

        int n_past = (int) inp.size() - 1;  // prefill processed inp[0..n-2]
        int n_generated = 0;
        int n_drafted = 0, n_accepted = 0, n_rejected = 0;
        llama_token draft_token = -1;

        llama_batch batch = llama_batch_init(2, 0, 1);

        const auto t_start = ggml_time_us();

        while (n_generated < n_predict) {
            // Build batch: [id_last] or [id_last, draft]
            common_batch_clear(batch);
            common_batch_add(batch, id_last, n_past, {0}, true);
            const bool has_draft = (draft_token >= 0);
            if (has_draft) {
                common_batch_add(batch, draft_token, n_past + 1, {0}, true);
                n_drafted++;
            }

            if (llama_decode(ctx_tgt, batch) != 0) {
                LOG_ERR("decode failed at n_past=%d\n", n_past);
                break;
            }

            // Get target's prediction at position 0 (after id_last)
            float * logits_0 = llama_get_logits_ith(ctx_tgt, 0);
            if (!logits_0) {
                break;
            }
            llama_token target_pred = argmax_logits(logits_0, n_vocab);

            if (has_draft && target_pred == draft_token) {
                // ACCEPT: draft was correct — emit draft + bonus token
                LOG("%s", common_token_to_piece(ctx_tgt, draft_token).c_str());
                n_past += 2;
                n_generated++;
                n_accepted++;

                // Bonus: target's prediction at draft position
                float * logits_1 = llama_get_logits_ith(ctx_tgt, 1);
                llama_token bonus = logits_1 ? argmax_logits(logits_1, n_vocab) : target_pred;
                LOG("%s", common_token_to_piece(ctx_tgt, bonus).c_str());
                n_generated++;
                id_last = bonus;

                if (llama_vocab_is_eog(vocab, draft_token) ||
                    llama_vocab_is_eog(vocab, bonus)) {
                    break;
                }
            } else if (has_draft) {
                // REJECT: draft was wrong — rollback, emit target's prediction
                llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, n_past + 1, -1);
                LOG("%s", common_token_to_piece(ctx_tgt, target_pred).c_str());
                n_past += 1;
                n_generated++;
                id_last = target_pred;
                n_rejected++;

                if (llama_vocab_is_eog(vocab, target_pred)) {
                    break;
                }
            } else {
                // No draft — normal decode
                LOG("%s", common_token_to_piece(ctx_tgt, target_pred).c_str());
                n_past += 1;
                n_generated++;
                id_last = target_pred;

                if (llama_vocab_is_eog(vocab, target_pred)) {
                    break;
                }
            }

            // Get next draft from shortcut head (free — already in graph)
            int32_t sc_tok  = llama_get_shortcut_token_ith(ctx_tgt, n_heads - 1);
            float   sc_conf = llama_get_shortcut_confidence_ith(ctx_tgt, n_heads - 1);
            draft_token = (sc_conf >= spec_threshold && sc_tok >= 0) ? sc_tok : -1;
        }

        const auto t_end = ggml_time_us();
        const double gen_s = (double)(t_end - t_start) / 1e6;

        LOG("\n\n");
        LOG_INF("=== speculative-shortcut summary (%d tokens) ===\n", n_generated);
        LOG_INF("generation: %.1f t/s (%.3f s for %d tokens)\n",
                n_generated / gen_s, gen_s, n_generated);
        LOG_INF("drafted: %d, accepted: %d (%.1f%%), rejected: %d\n",
                n_drafted, n_accepted,
                n_drafted > 0 ? 100.0 * n_accepted / n_drafted : 0.0,
                n_rejected);
        LOG_INF("effective tokens/step: %.2f\n",
                n_drafted > 0 ? (double) n_generated / (n_generated - n_accepted) : 1.0);

        llama_batch_free(batch);
        if (medusa) {
            llama_medusa_free(medusa);
        }
        return 0;
    }
    const int n_heads_use = std::min(n_heads, (int) layer_idxs.size());

    std::vector<int64_t> n_agree(n_heads_use, 0);
    std::vector<double>  sum_p_agree(n_heads_use, 0.0);
    std::vector<double>  sum_p_disagree(n_heads_use, 0.0);
    std::vector<int64_t> n_disagree(n_heads_use, 0);

    // Tight confidence buckets for a quick calibration histogram.
    constexpr int BUCKETS = 10;
    std::vector<std::vector<int64_t>> agree_by_bucket(n_heads_use, std::vector<int64_t>(BUCKETS, 0));
    std::vector<std::vector<int64_t>> total_by_bucket(n_heads_use, std::vector<int64_t>(BUCKETS, 0));

    std::vector<float> h_buf(n_embd);
    int n_generated = 0;

    // Early-exit mode: LLAMA_EARLYEXIT_THRESHOLD sets the confidence threshold.
    // LLAMA_EARLYEXIT_CASCADE=1 enables cascaded multi-head exit:
    //   checks heads from shallowest (biggest skip) to deepest (safest),
    //   first confident head wins.
    const char * ee_env = getenv("LLAMA_EARLYEXIT_THRESHOLD");
    const float earlyexit_threshold = ee_env ? (float) atof(ee_env) : -1.0f;
    const bool earlyexit_mode = (earlyexit_threshold > 0.0f);
    const bool cascade_mode = earlyexit_mode && getenv("LLAMA_EARLYEXIT_CASCADE") &&
                              atoi(getenv("LLAMA_EARLYEXIT_CASCADE")) != 0;

    // In cascade mode, all heads need lm_head logits
    if (cascade_mode && use_integrated) {
        llama_set_shortcut_primary_head(model_tgt, -2);
        llama_context_invalidate_graph(ctx_tgt);
    }

    int n_shortcut_used = 0;
    std::vector<int> n_shortcut_per_head(n_heads, 0);
    int n_skipped_iters = 0;
    int next_skip_layer = -1;  // -1 = no skip, >= 0 = skip FFN above this layer

    // Sticky window: keep FFN skip active for N steps after firing to reduce
    // toggle frequency. On Blackwell, each toggle costs ~6ms (graph rebuild),
    // so toggling every step destroys gains. Default: 4 steps sticky.
    const char * sticky_env = getenv("LLAMA_EARLYEXIT_STICKY");
    const int skip_sticky_window = sticky_env ? atoi(sticky_env) : 4;

    if (earlyexit_mode) {
        if (cascade_mode) {
            LOG_INF("early-exit CASCADE mode: threshold=%.2f, %d heads at layers=[",
                    earlyexit_threshold, n_heads);
            for (int k = 0; k < n_heads; ++k) {
                LOG_INF("%s%d", k ? "," : "", layer_idxs[k]);
            }
            LOG_INF("]\n");
        } else {
            LOG_INF("early-exit mode: threshold=%.2f, primary head (layer %d)\n",
                    earlyexit_threshold, layer_idxs.empty() ? -1 : layer_idxs.back());
        }
    }

    const auto t_gen_start = ggml_time_us();

    // Speculative early-exit state machine:
    //   FULL:  full forward, check shortcut confidence → transition to SKIP if confident
    //   SKIP:  FFN-skip forward, emit shortcut token, check confidence
    //          → stay in SKIP if still confident (up to sticky_window)
    //          → transition to FULL when not confident or sticky expires
    int spec_skip_remaining = 0;  // countdown within skip mode
    int n_spec_accepted = 0;      // tokens emitted from shortcut (skip mode)

    for (int step = 0; step < n_predict; ++step) {
        // State machine: apply FFN skip based on current mode
        if (earlyexit_mode) {
            if (next_skip_layer >= 0) {
                // Shortcut just fired — enter skip mode
                llama_set_skip_ffn_above(ctx_tgt, next_skip_layer);
                spec_skip_remaining = skip_sticky_window;
                n_skipped_iters++;
            } else if (spec_skip_remaining > 0) {
                // Still in skip mode — keep FFN skip active
                spec_skip_remaining--;
                if (spec_skip_remaining == 0) {
                    llama_set_skip_ffn_above(ctx_tgt, -1);
                }
                n_skipped_iters++;
            } else {
                // Full forward mode
                llama_set_skip_ffn_above(ctx_tgt, -1);
            }
        }

        // Run target forward
        llama_batch b = llama_batch_get_one(&id_last, 1);
        if (llama_decode(ctx_tgt, b) != 0) {
            LOG_ERR("target decode failed at step %d\n", step);
            break;
        }

        float * logits = llama_get_logits_ith(ctx_tgt, 0);
        if (!logits) break;
        llama_token target_top1 = argmax_logits(logits, n_vocab);

        // In skip mode, the "target" logits are from degraded state (FFN skipped).
        // The shortcut head at the clean layer is the source of truth.
        const bool in_skip_mode = (spec_skip_remaining > 0 || next_skip_layer >= 0);

        // Check all shortcut heads
        llama_token emit_token = in_skip_mode ? -1 : target_top1;
        next_skip_layer = -1;
        bool exit_fired = false;

        for (int k = 0; k < n_heads_use; ++k) {
            float * head_logits = nullptr;

            if (use_integrated) {
                head_logits = llama_get_shortcut_logits_ith(ctx_tgt, k);
            } else {
                const int li = layer_idxs[k];
                float * h = llama_get_layer_output(ctx_tgt, li);
                if (h) {
                    memcpy(h_buf.data(), h, n_embd * sizeof(float));
                    head_logits = llama_medusa_eval(medusa, h_buf.data(), id_last, k);
                }
            }

            if (head_logits) {
                llama_token head_top1 = argmax_logits(head_logits, n_vocab);
                float p = softmax_peak(head_logits, n_vocab);
                int bucket = std::min(BUCKETS - 1, (int) (p * BUCKETS));

                total_by_bucket[k][bucket]++;
                if (head_top1 == target_top1) {
                    n_agree[k]++;
                    sum_p_agree[k] += p;
                    agree_by_bucket[k][bucket]++;
                } else {
                    n_disagree[k]++;
                    sum_p_disagree[k] += p;
                }

                // Speculative early-exit decision.
                // In skip mode: use shortcut token as emit (it sees clean features).
                // In full mode: if confident, activate skip for next step.
                if (earlyexit_mode && !exit_fired) {
                    int32_t sc_tok  = use_integrated ? llama_get_shortcut_token_ith(ctx_tgt, k) : head_top1;
                    float   sc_conf = use_integrated ? llama_get_shortcut_confidence_ith(ctx_tgt, k) : p;

                    const bool is_primary = (use_integrated && !cascade_mode)
                        ? (k == n_heads_use - 1) : true;
                    if (!cascade_mode && !is_primary) {
                        // Skip non-primary heads in non-cascade mode
                    } else if (in_skip_mode) {
                        // In skip mode: always emit shortcut token (it's from clean layer)
                        emit_token = (sc_tok >= 0) ? sc_tok : head_top1;
                        n_spec_accepted++;
                        exit_fired = true;
                        // If still confident, keep skip active for next step
                        if (sc_conf >= earlyexit_threshold) {
                            next_skip_layer = layer_idxs[k];
                            n_shortcut_used++;
                            n_shortcut_per_head[k]++;
                        }
                        // else: confidence dropped, will revert to full next step
                    } else if (sc_conf >= earlyexit_threshold) {
                        // Full mode + confident: emit target_top1, activate skip for next
                        emit_token = target_top1;
                        next_skip_layer = layer_idxs[k];
                        exit_fired = true;
                        n_shortcut_used++;
                        n_shortcut_per_head[k]++;
                    }
                }
            } else if (use_integrated) {
                // Non-primary head: hidden state only, record L2 norm
                float * hidden = llama_get_shortcut_hidden_ith(ctx_tgt, k);
                if (hidden) {
                    double norm_sq = 0.0;
                    for (int i = 0; i < n_embd; ++i) {
                        norm_sq += (double) hidden[i] * hidden[i];
                    }
                    float p_proxy = std::min(1.0f, (float) std::sqrt(norm_sq) / 100.0f);
                    int bucket = std::min(BUCKETS - 1, (int) (p_proxy * BUCKETS));
                    total_by_bucket[k][bucket]++;
                    sum_p_disagree[k] += p_proxy;
                    n_disagree[k]++;
                }
            }
        }

        // Fallback: if in skip mode but no head produced a token, use target
        if (emit_token < 0) {
            emit_token = target_top1;
        }

        LOG("%s", common_token_to_piece(ctx_tgt, emit_token).c_str());
        n_generated++;
        id_last = emit_token;
        if (llama_vocab_is_eog(vocab, id_last)) break;
    }

    const auto t_gen_end = ggml_time_us();
    // Reset FFN skip
    if (earlyexit_mode) {
        llama_set_skip_ffn_above(ctx_tgt, -1);
    }

    LOG("\n\n");

    // ------------------------------------------------------------------
    // Summary.
    // ------------------------------------------------------------------
    LOG_INF("=== shortcut-calibrate summary (%d tokens) ===\n", n_generated);
    if (n_generated > 0) {
        const double gen_s = (double)(t_gen_end - t_gen_start) / 1e6;
        LOG_INF("generation: %.1f t/s (%.3f s for %d tokens)\n",
                n_generated / gen_s, gen_s, n_generated);
        if (earlyexit_mode) {
            LOG_INF("early-exit: shortcut fired %d/%d tokens (%.1f%%), "
                    "FFN-skipped %d iters, spec-emitted %d, threshold=%.2f\n",
                    n_shortcut_used, n_generated,
                    100.0 * n_shortcut_used / n_generated,
                    n_skipped_iters, n_spec_accepted, earlyexit_threshold);
            if (cascade_mode) {
                const int nl = llama_model_n_layer(model_tgt);
                for (int k = 0; k < n_heads_use; ++k) {
                    LOG_INF("  head %d (layer %2d): fired %d (skip %d layers)\n",
                            k, layer_idxs[k], n_shortcut_per_head[k],
                            nl - layer_idxs[k]);
                }
            }
        }
    }
    if (n_generated == 0) {
        if (medusa) {
            llama_medusa_free(medusa);
        }
        return 0;
    }
    for (int k = 0; k < n_heads_use; ++k) {
        const double total = (double) (n_agree[k] + n_disagree[k]);
        const double agree_pct = total > 0 ? 100.0 * n_agree[k] / total : 0.0;
        const double mp_agree    = n_agree[k]    > 0 ? sum_p_agree[k]    / n_agree[k]    : 0.0;
        const double mp_disagree = n_disagree[k] > 0 ? sum_p_disagree[k] / n_disagree[k] : 0.0;
        LOG_INF("head %d (layer %d):  agree=%.2f%%   mean p(agree)=%.3f   mean p(disagree)=%.3f\n",
                k, layer_idxs[k], agree_pct, mp_agree, mp_disagree);

        // Confidence histogram: how often does bucket b produce a correct
        // match when the head is that confident?  The highest-bucket
        // agreement rate × that bucket's total fraction gives a rough
        // estimate of safely-skippable tokens at a given threshold.
        LOG_INF("  p(top1) bucket  :  agree/total  rate\n");
        int64_t cum_agree = 0, cum_total = 0;
        for (int b = BUCKETS - 1; b >= 0; --b) {
            cum_agree += agree_by_bucket[k][b];
            cum_total += total_by_bucket[k][b];
            const double r = total_by_bucket[k][b] > 0
                ? 100.0 * (double) agree_by_bucket[k][b] / (double) total_by_bucket[k][b]
                : 0.0;
            const double cum_r = cum_total > 0
                ? 100.0 * (double) cum_agree / (double) cum_total
                : 0.0;
            LOG_INF("  [%.1f, %.1f):  %5lld/%5lld  %6.2f%%    cumulative>=%.1f: %5lld/%5lld  %6.2f%%\n",
                    b / (float) BUCKETS, (b + 1) / (float) BUCKETS,
                    (long long) agree_by_bucket[k][b], (long long) total_by_bucket[k][b], r,
                    b / (float) BUCKETS,
                    (long long) cum_agree, (long long) cum_total, cum_r);
        }
    }

    if (medusa) {
        llama_medusa_free(medusa);
    }
    return 0;
}
