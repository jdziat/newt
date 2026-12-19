// medusa-simple: standalone CLI for Medusa speculative decoding.
//
// Two modes:
//   --draft-max N            linear chain of up to N heads (top-1 each)
//   --tree-k K  (K ≥ 2)      tree speculation: top-K at head 0, and then
//                            a linear chain of the remaining heads per
//                            branch. Each branch lives in its own KV
//                            sequence (0 = main, 1..K = branches), so
//                            the target's causal attention naturally
//                            masks sibling branches from each other.
//
// The target arch must export its Medusa-training hidden state as
// `res->t_embd_raw` (see src/models/gemma4-iswa.cpp for an example).
// This driver reads per-position hidden via
// llama_get_embeddings_raw_ith — no eval callback, so CUDA graph
// replay stays enabled for the speculation-time batched forwards.

#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "llama-medusa.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <cfloat>
#include <algorithm>

static llama_token argmax_logits(const float * logits, int n_vocab) {
    llama_token best = 0;
    float best_v = -FLT_MAX;
    for (int v = 0; v < n_vocab; ++v) {
        if (logits[v] > best_v) {
            best_v = logits[v];
            best   = v;
        }
    }
    return best;
}

// Top-k by logits. Simple O(k·n_vocab) — fine for k≤8 and the ~1M ops
// at n_vocab≈262k take ~1 ms, dwarfed by the target forward anyway.
static void topk_logits(const float * logits, int n_vocab, int k,
                        std::vector<llama_token> & out) {
    out.clear();
    out.reserve(k);
    std::vector<bool> used(n_vocab, false);
    for (int i = 0; i < k; ++i) {
        float best_v = -FLT_MAX;
        llama_token best = 0;
        for (int v = 0; v < n_vocab; ++v) {
            if (used[v]) continue;
            if (logits[v] > best_v) {
                best_v = logits[v];
                best   = v;
            }
        }
        used[best] = true;
        out.push_back(best);
    }
}

int main(int argc, char ** argv) {
    // ------------------------------------------------------------------------
    // Extract our local --tree-k flag before common_params_parse, which
    // would otherwise reject it as unknown.
    int32_t tree_k = 0;
    std::vector<char *> argv_clean;
    argv_clean.reserve(argc);
    for (int i = 0; i < argc; ++i) {
        if (i + 1 < argc && std::string(argv[i]) == "--tree-k") {
            tree_k = std::stoi(argv[i + 1]);
            ++i; // skip value
            continue;
        }
        argv_clean.push_back(argv[i]);
    }
    const int argc_clean = (int) argv_clean.size();

    common_params params;

    if (!common_params_parse(argc_clean, argv_clean.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }

    if (params.n_predict < -1) {
        LOG_ERR("%s: --n-predict must be >= -1\n", __func__);
        return 1;
    }

    const bool tree_mode = (tree_k >= 2);
    if (tree_mode) {
        // Need one seq per branch plus seq 0 as the main sequence.
        params.n_parallel = std::max((int32_t) params.n_parallel, tree_k + 1);
        // Force unified KV so the tree branches share one stream. With
        // separate streams, cross-stream seq_cp requires a full-buffer
        // copy — not supported for ISWA (Gemma-4) and prohibitively
        // expensive even when supported.
        params.kv_unified = true;
    }

    common_init();

    if (params.speculative.medusa_model_path.empty()) {
        LOG_ERR("%s: --medusa-model is required\n", __func__);
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);

    auto init_tgt = common_init_from_params(params);
    llama_model   * model_tgt = init_tgt->model();
    llama_context * ctx_tgt   = init_tgt->context();

    if (!ctx_tgt) {
        LOG_ERR("%s: failed to load target model\n", __func__);
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model_tgt);
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_embd  = llama_model_n_embd(model_tgt);

    llama_medusa * medusa = llama_medusa_init(
        params.speculative.medusa_model_path.c_str(), ctx_tgt);
    if (!medusa) {
        LOG_ERR("failed to init Medusa from %s\n", params.speculative.medusa_model_path.c_str());
        return 1;
    }

    const int n_heads = llama_medusa_get_n_heads(medusa);
    const auto mode   = llama_medusa_get_mode(medusa);
    LOG_INF("Medusa: mode=%d, n_heads=%d\n", (int)mode, n_heads);

    // Load shortcut weights into target graph for confidence gating.
    // Uses the same medusa GGUF — shortcut head.0 is the confidence source.
    bool use_integrated = false;
    if (llama_model_load_shortcut(model_tgt, params.speculative.medusa_model_path.c_str()) == 0) {
        llama_context_invalidate_graph(ctx_tgt);
        use_integrated = true;
        LOG_INF("shortcut confidence gate loaded (layer %d)\n", llama_get_shortcut_layer(model_tgt));
    }

    // Tokenize prompt.
    std::vector<llama_token> inp = common_tokenize(ctx_tgt, params.prompt, true, true);
    if (inp.empty()) {
        LOG_ERR("empty prompt\n");
        return 1;
    }
    if (llama_n_ctx(ctx_tgt) < (uint32_t) inp.size()) {
        LOG_ERR("prompt exceeds ctx (%zu > %d)\n", inp.size(), llama_n_ctx(ctx_tgt));
        return 1;
    }

    LOG("\n\n");
    for (auto id : inp) {
        LOG("%s", common_token_to_piece(ctx_tgt, id).c_str());
    }

    // ------------------------------------------------------------------------
    // Eval the prompt except for the last token. id_last is the anchor
    // we pair with drafts in the main loop.
    const auto t_enc_start = ggml_time_us();

    llama_decode(ctx_tgt, llama_batch_get_one(inp.data(), (int) inp.size() - 1));

    llama_token id_last = inp.back();
    int n_past = (int) inp.size() - 1;  // position of id_last

    // In tree mode, seed every branch sequence with the prompt's KV so
    // that each branch's attention has the full context when we decode
    // its per-branch drafts. seq_cp is a reference-bump, cheap.
    if (tree_mode) {
        llama_memory_t mem = llama_get_memory(ctx_tgt);
        // seq_cp range is [p0, p1) — exclusive upper.
        for (int k = 1; k <= tree_k; ++k) {
            llama_memory_seq_cp(mem, /*seq_src=*/0, /*seq_dst=*/k,
                                     /*p0=*/0, /*p1=*/n_past);
        }
    }

    // Prompt-eval produced t_embd_raw populated for every token. The
    // hidden we feed to Medusa head 0 is at the last prompt position
    // (right before id_last).
    std::vector<float> h_buf(n_embd);
    {
        const int32_t n_tok = llama_get_embeddings_raw_n_tokens(ctx_tgt);
        if (n_tok < 1) {
            LOG_ERR("target has not exported t_embd_raw — the arch builder "
                    "needs `res->t_embd_raw = <desired hidden>` set.\n");
            return 1;
        }
        float * h = llama_get_embeddings_raw_ith(ctx_tgt, n_tok - 1);
        if (!h) {
            LOG_ERR("null hidden at prompt tail (n_tok=%d)\n", n_tok);
            return 1;
        }
        memcpy(h_buf.data(), h, n_embd * sizeof(float));
    }

    const auto t_enc_end = ggml_time_us();

    // Per-branch (tree) / per-chain (linear) cap on chain depth.
    // In tree mode we require at least one head — anchor-only speculation
    // would be equivalent to draft=0.
    const int max_draft = tree_mode
        ? std::min(n_heads, std::max(1, params.speculative.draft.n_max))
        : std::min(n_heads, std::max(0, params.speculative.draft.n_max));
    const int tree_depth = max_draft;  // alias used throughout the tree path

    if (tree_mode) {
        LOG_INF("Tree mode: K=%d branches × depth=%d (batch=%d per iteration)\n",
                tree_k, tree_depth, 1 + tree_k * tree_depth);
    }

    // Pre-warm the target backend for the batch size we'll be issuing
    // every speculation iteration. Without this the first (and possibly
    // subsequent) decodes at batch=N can trigger a graph replan that
    // shows up as per-iteration overhead.
    {
        llama_batch warm = llama_batch_init(
            llama_n_batch(ctx_tgt), 0, tree_mode ? (tree_k + 1) : 1);
        const int warm_batch = tree_mode ? (1 + tree_k * tree_depth)
                                         : std::min(max_draft + 1, 16);
        // Fill all slots with id_last at plausible positions; trim right after.
        if (tree_mode) {
            std::vector<llama_seq_id> anchor_seqs;
            anchor_seqs.reserve(tree_k + 1);
            for (int k = 0; k <= tree_k; ++k) anchor_seqs.push_back(k);
            common_batch_add(warm, id_last, n_past, anchor_seqs, true);
            for (int k = 1; k <= tree_k; ++k) {
                for (int d = 0; d < tree_depth; ++d) {
                    common_batch_add(warm, id_last, n_past + 1 + d,
                                     { (llama_seq_id) k }, true);
                }
            }
        } else {
            for (int i = 0; i < warm_batch; ++i) {
                common_batch_add(warm, id_last, n_past + i, { 0 }, true);
            }
        }
        llama_decode(ctx_tgt, warm);
        // Wipe every cell the warmup added. Leaves the prompt intact
        // (prompt sits at positions < n_past and is in every seq via
        // the seq_cp we did above).
        llama_memory_t mem = llama_get_memory(ctx_tgt);
        for (int k = 0; k <= (tree_mode ? tree_k : 0); ++k) {
            llama_memory_seq_rm(mem, k, n_past, -1);
        }
        llama_batch_free(warm);
    }

    // ------------------------------------------------------------------------
    // Speculation loop. Structure differs between linear and tree modes.

    llama_batch batch_tgt = llama_batch_init(
        llama_n_batch(ctx_tgt), 0, tree_mode ? (tree_k + 1) : 1);

    int n_predict = 0;
    int n_drafted = 0;
    int n_accept  = 0;
    bool stop = false;

    int64_t t_medusa_us = 0;
    int64_t t_decode_us = 0;
    int64_t t_verify_us = 0;
    int64_t t_iter0_us  = 0;
    int64_t t_iter1_us  = 0;
    // Fine-grained breakdown — sub-stages inside the target decode.
    int64_t t_batch_build_us   = 0;  // common_batch_clear + adds
    int64_t t_decode_call_us   = 0;  // llama_decode itself
    int64_t t_logits0_us       = 0;  // get_logits_ith(0) (forces GPU sync)
    int     n_iters     = 0;

    const auto t_dec_start = ggml_time_us();

    // Scratch storage used by tree mode — reused each iteration.
    //   branches[k].drafts[d] = predicted token at relative depth d for branch k
    //   branches[k].h_after_head_d = chained hidden after medusa head d+1 for
    //                                this branch (used as input to head d+2).
    struct branch_t {
        std::vector<llama_token> drafts;    // size tree_depth
    };
    std::vector<branch_t> branches;
    std::vector<float>    h_head0_out;           // shared across branches (head 0 is ran once)
    if (tree_mode) {
        branches.assign(tree_k, branch_t{});
        for (auto & b : branches) b.drafts.assign(tree_depth, 0);
        h_head0_out.assign(n_embd, 0.0f);
    }

    // Shortcut confidence gating: skip Medusa drafting when target is uncertain.
    // This avoids wasted speculation + verification overhead on hard tokens.
    const char * gate_env = getenv("LLAMA_SPEC_GATE_THRESHOLD");
    const float spec_gate_threshold = gate_env ? (float) atof(gate_env) : -1.0f;
    const bool use_spec_gate = (spec_gate_threshold > 0.0f) && use_integrated;
    float prev_shortcut_conf = 1.0f;  // assume confident on first iteration
    int n_gated_skips = 0;

    if (use_spec_gate) {
        LOG_INF("spec-gate: shortcut confidence threshold=%.2f (skip Medusa when uncertain)\n",
                spec_gate_threshold);
    }

    // Detect in-graph hydra chain: all shortcut heads at the same layer
    const int n_sc = llama_get_n_shortcut_heads(model_tgt);
    bool use_ingraph_chain = use_integrated && n_sc >= 2;
    if (use_ingraph_chain) {
        int layer0 = llama_get_shortcut_layer_ith(model_tgt, 0);
        for (int k = 1; k < n_sc; ++k) {
            if (llama_get_shortcut_layer_ith(model_tgt, k) != layer0) {
                use_ingraph_chain = false;
                break;
            }
        }
    }
    if (use_ingraph_chain) {
        LOG_INF("using in-graph hydra chain (%d heads at layer %d) — zero draft overhead\n",
                n_sc, llama_get_shortcut_layer(model_tgt));
    }

    // For in-graph chain: drafts from PREVIOUS decode's shortcut tokens
    std::vector<llama_token> prev_drafts;

    // ------------------------------------------------------------------------
    // LINEAR MODE
    // ------------------------------------------------------------------------
    while (!stop && !tree_mode) {
        const auto t_iter_0 = ggml_time_us();

        std::vector<llama_token> drafts;
        drafts.reserve(max_draft);

        if (use_ingraph_chain) {
            // In-graph chain: use drafts from PREVIOUS decode (free, no medusa_eval)
            drafts = prev_drafts;
            prev_drafts.clear();
        } else {
            // Standalone Medusa: generate drafts via separate graph_compute
            const bool do_draft = (max_draft > 0) &&
                                  (!use_spec_gate || prev_shortcut_conf >= spec_gate_threshold);

            if (!do_draft && use_spec_gate) {
                n_gated_skips++;
            }

            if (do_draft) {
                // Reset per-batch state (e.g. HYDRA_ATTN's persistent KV cache).
                // Without this, kv_len grows unboundedly across iterations and the
                // attention runs over context far longer than the head was trained on.
                llama_medusa_reset(medusa);
                float * h = h_buf.data();
                llama_token t = id_last;
                for (int k = 0; k < max_draft; ++k) {
                    float * m_logits = llama_medusa_eval(medusa, h, t, k);
                    if (!m_logits) break;
                    llama_token d = argmax_logits(m_logits, n_vocab);
                    drafts.push_back(d);
                    if (mode != LLAMA_MEDUSA_CLASSIC) {
                        h = llama_medusa_get_hidden(medusa);
                    }
                    t = d;
                }
            }
        }
        const auto t_1 = ggml_time_us();
        t_medusa_us += t_1 - t_iter_0;

        common_batch_clear(batch_tgt);
        common_batch_add(batch_tgt, id_last, n_past, { 0 }, true);
        for (size_t i = 0; i < drafts.size(); ++i) {
            common_batch_add(batch_tgt, drafts[i], n_past + 1 + (int) i, { 0 }, true);
        }
        if (llama_decode(ctx_tgt, batch_tgt) != 0) {
            LOG_ERR("target decode failed\n");
            break;
        }
        const auto t_2 = ggml_time_us();
        t_decode_us += t_2 - t_1;

        int n_accepted = 0;
        llama_token tgt_next = 0;
        {
            float * logits0 = llama_get_logits_ith(ctx_tgt, 0);
            if (!logits0) break;
            tgt_next = argmax_logits(logits0, n_vocab);

            for (size_t i = 0; i < drafts.size(); ++i) {
                n_drafted++;
                if (tgt_next == drafts[i]) {
                    n_accepted++;
                    float * nl = llama_get_logits_ith(ctx_tgt, (int) i + 1);
                    if (!nl) break;
                    tgt_next = argmax_logits(nl, n_vocab);
                } else {
                    break;
                }
            }
            n_accept += n_accepted;
        }
        const auto t_3 = ggml_time_us();
        t_verify_us += t_3 - t_2;

        LOG("%s", common_token_to_piece(ctx_tgt, id_last).c_str());
        n_predict++;
        if (llama_vocab_is_eog(vocab, id_last)) { stop = true; break; }
        if (params.n_predict >= 0 && n_predict >= params.n_predict) { stop = true; break; }

        for (int i = 0; i < n_accepted; ++i) {
            LOG("%s", common_token_to_piece(ctx_tgt, drafts[i]).c_str());
            n_predict++;
            if (llama_vocab_is_eog(vocab, drafts[i])) { stop = true; break; }
            if (params.n_predict >= 0 && n_predict >= params.n_predict) { stop = true; break; }
        }
        if (stop) break;

        n_past += 1 + n_accepted;

        if (use_ingraph_chain) {
            // Read next drafts from the in-graph chain (produced by THIS decode)
            // The shortcut tokens at the LAST batch position predict ahead
            for (int k = 0; k < n_sc; ++k) {
                int32_t tok = llama_get_shortcut_token_ith(ctx_tgt, k);
                if (tok >= 0) {
                    prev_drafts.push_back(tok);
                } else {
                    break;
                }
            }
        } else {
            float * h = llama_get_embeddings_raw_ith(ctx_tgt, n_accepted);
            if (!h) { LOG_ERR("embeddings_raw_ith(%d) null\n", n_accepted); break; }
            memcpy(h_buf.data(), h, n_embd * sizeof(float));
        }
        id_last = tgt_next;

        // Update shortcut confidence for next iteration's gating decision
        if (use_spec_gate) {
            prev_shortcut_conf = llama_get_shortcut_confidence_ith(ctx_tgt,
                llama_get_n_shortcut_heads(model_tgt) - 1);
        }

        if (n_accepted < (int) drafts.size()) {
            llama_memory_seq_rm(llama_get_memory(ctx_tgt), 0, n_past, -1);
        }

        const auto t_iter_end = ggml_time_us();
        if (n_iters == 0) t_iter0_us = t_iter_end - t_iter_0;
        else              t_iter1_us += t_iter_end - t_iter_0;
        n_iters++;
    }

    // ------------------------------------------------------------------------
    // TREE MODE
    // ------------------------------------------------------------------------
    while (!stop && tree_mode) {
        const auto t_iter_0 = ggml_time_us();

        // (A) Medusa chain.
        //
        // Head 0 is run once with (h_buf, id_last); we take its top-K
        // logits as the K branch roots and snapshot the chained hidden
        // since subsequent heads depend only on the branch's token and
        // this common post-head-0 hidden.
        //
        // For each branch k, heads 1..tree_depth-1 run sequentially with
        // (h_branch_k, previous_draft_of_branch_k) producing that
        // branch's remaining drafts.
        {
            float * m_logits = llama_medusa_eval(medusa, h_buf.data(), id_last, 0);
            if (!m_logits) { LOG_ERR("medusa head 0 failed\n"); break; }

            std::vector<llama_token> top;
            topk_logits(m_logits, n_vocab, tree_k, top);
            for (int k = 0; k < tree_k; ++k) {
                branches[k].drafts[0] = top[k];
            }
            if (mode != LLAMA_MEDUSA_CLASSIC) {
                memcpy(h_head0_out.data(), llama_medusa_get_hidden(medusa),
                       n_embd * sizeof(float));
            }
        }

        for (int k = 0; k < tree_k; ++k) {
            std::vector<float> h = h_head0_out;
            llama_token t = branches[k].drafts[0];
            for (int head = 1; head < tree_depth; ++head) {
                float * m_logits = llama_medusa_eval(medusa, h.data(), t, head);
                if (!m_logits) {
                    // Fill remaining drafts with the last valid one so
                    // the batch still has the right number of tokens —
                    // they'll almost certainly fail verification, which
                    // is fine.
                    for (int d = head; d < tree_depth; ++d) {
                        branches[k].drafts[d] = branches[k].drafts[head - 1];
                    }
                    break;
                }
                llama_token d = argmax_logits(m_logits, n_vocab);
                branches[k].drafts[head] = d;
                if (mode != LLAMA_MEDUSA_CLASSIC) {
                    memcpy(h.data(), llama_medusa_get_hidden(medusa),
                           n_embd * sizeof(float));
                }
                t = d;
            }
        }
        const auto t_1 = ggml_time_us();
        t_medusa_us += t_1 - t_iter_0;

        // (B) Build batch: anchor in seqs {0..K}, each branch's drafts
        //     in its own seq {k} at positions n_past+1..n_past+tree_depth.
        common_batch_clear(batch_tgt);
        {
            std::vector<llama_seq_id> anchor_seqs;
            anchor_seqs.reserve(tree_k + 1);
            for (int k = 0; k <= tree_k; ++k) anchor_seqs.push_back(k);
            common_batch_add(batch_tgt, id_last, n_past, anchor_seqs, true);
        }
        for (int k = 1; k <= tree_k; ++k) {
            for (int d = 0; d < tree_depth; ++d) {
                common_batch_add(batch_tgt, branches[k-1].drafts[d],
                                 n_past + 1 + d,
                                 { (llama_seq_id) k }, true);
            }
        }
        const auto t_1a = ggml_time_us();
        t_batch_build_us += t_1a - t_1;
        if (llama_decode(ctx_tgt, batch_tgt) != 0) {
            LOG_ERR("target decode failed\n");
            break;
        }
        const auto t_1b = ggml_time_us();
        t_decode_call_us += t_1b - t_1a;
        const auto t_2 = ggml_time_us();
        t_decode_us += t_2 - t_1;

        // (C) Verify each branch. Each branch's batch rows are at
        //     offset = 1 + (k-1)*tree_depth. Row j of that branch has
        //     logits predicting the token at position n_past+1+j+1.
        //
        //     Per-branch walk:
        //       compare branch.drafts[0] vs target_argmax(anchor_logits)
        //       if match, compare drafts[1] vs target_argmax(batch row offset+0)
        //       and so on until a mismatch.
        llama_token tgt_pred_at_anchor = 0;
        {
            const auto t_l0 = ggml_time_us();
            float * l0 = llama_get_logits_ith(ctx_tgt, 0);
            t_logits0_us += ggml_time_us() - t_l0;
            if (!l0) break;
            tgt_pred_at_anchor = argmax_logits(l0, n_vocab);
        }

        int winner       = -1;       // 0-based branch index or -1 if none
        int winner_depth = 0;
        llama_token tgt_next_out = tgt_pred_at_anchor;

        // First depth: which branch(es) match the target's prediction
        // after the anchor. With distinct top-K at head 0, at most one
        // branch can match here.
        for (int k = 0; k < tree_k; ++k) {
            if (branches[k].drafts[0] == tgt_pred_at_anchor) {
                winner = k;
                winner_depth = 1;
                break;
            }
        }

        n_drafted += tree_k; // counted all head-0 candidates exposed

        if (winner >= 0) {
            const int offset = 1 + winner * tree_depth;
            for (int d = 1; d < tree_depth; ++d) {
                float * l = llama_get_logits_ith(ctx_tgt, offset + d - 1);
                if (!l) break;
                llama_token tgt_pred = argmax_logits(l, n_vocab);
                n_drafted++;
                if (tgt_pred == branches[winner].drafts[d]) {
                    winner_depth = d + 1;
                } else {
                    tgt_next_out = tgt_pred;
                    break;
                }
            }
            // If we accepted every draft in the winner's chain, the
            // authoritative "next" token comes from the last draft's
            // logits (position n_past + tree_depth).
            if (winner_depth == tree_depth) {
                float * l = llama_get_logits_ith(ctx_tgt, offset + tree_depth - 1);
                if (l) tgt_next_out = argmax_logits(l, n_vocab);
            }
            n_accept += winner_depth;
        }

        const auto t_3 = ggml_time_us();
        t_verify_us += t_3 - t_2;

        // (D) Emit anchor + accepted drafts.
        LOG("%s", common_token_to_piece(ctx_tgt, id_last).c_str());
        n_predict++;
        if (llama_vocab_is_eog(vocab, id_last)) { stop = true; break; }
        if (params.n_predict >= 0 && n_predict >= params.n_predict) { stop = true; break; }

        for (int d = 0; d < winner_depth; ++d) {
            llama_token tok = branches[winner].drafts[d];
            LOG("%s", common_token_to_piece(ctx_tgt, tok).c_str());
            n_predict++;
            if (llama_vocab_is_eog(vocab, tok)) { stop = true; break; }
            if (params.n_predict >= 0 && n_predict >= params.n_predict) { stop = true; break; }
        }
        if (stop) break;

        // (E) Commit to KV cache.
        //   1. Copy winner's accepted cells into seq 0 (the authoritative
        //      sequence that will survive across iterations).
        //   2. Clear speculative cells from every branch seq (positions
        //      ≥ n_past+1) — this drops the unaccepted drafts.
        //   3. Re-replicate the newly-accepted cells from seq 0 back into
        //      each branch seq so the branches stay in sync and their
        //      causal attention will see the just-accepted path on the
        //      next iteration.
        llama_memory_t mem = llama_get_memory(ctx_tgt);
        const int old_n_past = n_past;

        // seq_cp range is [p0, p1) — exclusive upper. We want cells at
        // positions old_n_past+1..old_n_past+winner_depth, inclusive,
        // which means p1 = old_n_past + 1 + winner_depth.
        if (winner >= 0 && winner_depth > 0) {
            llama_memory_seq_cp(mem,
                /*seq_src=*/ winner + 1,
                /*seq_dst=*/ 0,
                /*p0=*/      old_n_past + 1,
                /*p1=*/      old_n_past + 1 + winner_depth);
        }
        for (int k = 1; k <= tree_k; ++k) {
            llama_memory_seq_rm(mem, k, old_n_past + 1, -1);
        }
        if (winner >= 0 && winner_depth > 0) {
            for (int k = 1; k <= tree_k; ++k) {
                llama_memory_seq_cp(mem, 0, k,
                    old_n_past + 1, old_n_past + 1 + winner_depth);
            }
        }

        n_past = old_n_past + 1 + winner_depth;
        id_last = tgt_next_out;

        // Pull h_buf from the winner's last accepted row (or the
        // anchor row if no drafts were accepted).
        {
            int row = 0;
            if (winner >= 0 && winner_depth > 0) {
                row = 1 + winner * tree_depth + (winner_depth - 1);
            }
            float * h = llama_get_embeddings_raw_ith(ctx_tgt, row);
            if (!h) { LOG_ERR("embeddings_raw_ith(%d) null\n", row); break; }
            memcpy(h_buf.data(), h, n_embd * sizeof(float));
        }

        const auto t_iter_end = ggml_time_us();
        if (n_iters == 0) t_iter0_us = t_iter_end - t_iter_0;
        else              t_iter1_us += t_iter_end - t_iter_0;
        n_iters++;
    }

    const auto t_dec_end = ggml_time_us();
    LOG("\n\n");

    const double t_enc = (t_enc_end - t_enc_start) / 1e6;
    const double t_dec = (t_dec_end - t_dec_start) / 1e6;

    LOG_INF("encoded %4d tokens in %8.3f s, speed: %8.3f t/s\n",
            (int) inp.size(), t_enc, inp.size() / t_enc);
    LOG_INF("decoded %4d tokens in %8.3f s, speed: %8.3f t/s\n",
            n_predict, t_dec, n_predict / t_dec);
    LOG_INF("\n");
    LOG_INF("mode      = %s\n", tree_mode ? "tree" : "linear");
    LOG_INF("n_heads   = %d\n", n_heads);
    LOG_INF("n_drafted = %d\n", n_drafted);
    LOG_INF("n_accept  = %d\n", n_accept);
    if (n_drafted > 0) {
        LOG_INF("accept    = %.2f%%\n", 100.0f * n_accept / n_drafted);
    }
    if (use_spec_gate) {
        LOG_INF("n_gated_skips = %d (%.1f%% of iters skipped Medusa)\n",
                n_gated_skips, 100.0f * n_gated_skips / std::max(1, n_iters));
    }
    LOG_INF("\n");
    LOG_INF("timing breakdown (stage totals):\n");
    LOG_INF("  medusa chain:  %7.3f s\n", t_medusa_us / 1e6);
    LOG_INF("  target decode: %7.3f s  (of which:)\n", t_decode_us / 1e6);
    LOG_INF("    batch build: %7.3f s\n", t_batch_build_us / 1e6);
    LOG_INF("    decode call: %7.3f s\n", t_decode_call_us / 1e6);
    LOG_INF("    logits[0]:   %7.3f s\n", t_logits0_us / 1e6);
    LOG_INF("  verify:        %7.3f s\n", t_verify_us / 1e6);
    if (n_iters >= 2) {
        LOG_INF("  iter[0]:       %7.3f ms\n", t_iter0_us / 1e3);
        LOG_INF("  iter[>0] avg:  %7.3f ms\n",
                (double) t_iter1_us / 1e3 / (n_iters - 1));
    }

    llama_batch_free(batch_tgt);
    llama_medusa_free(medusa);
    llama_backend_free();

    return 0;
}
