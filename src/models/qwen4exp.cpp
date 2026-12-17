// Qwen3.8-Flash-Next (HF model_type qwen4_exp) and Qwen4-35B-A3B (HF model_type qwen4_moe), GGUF arch qwen4exp. Both are the same graph; they differ in
// geometry only (hidden 2560 / 2048, 48 / 40 layers, 24 / 16 query heads of 256 over 2 KV heads, GDN V:K 3 / 2, 512 / 256 experts), all read from the GGUF.
//
// Reference: transformers src/transformers/models/qwen4_exp/modeling_qwen4_exp.py; port guide: llama.cpp PR #27742
// (src/models/qwen4exp.cpp there).
//
//   R = hc copies of the token embedding                                  [n_embd, hc, T]
//   per layer: (layer q4x_ple_layer only) R += PLE(R, token ids)
//              x, inj = GR_read(R; hc_attn_*)    y = GDN(x) or QSA attention(x)    R += inj (x) y
//              x, inj = GR_read(R; hc_ffn_*)     R += inj (x) MoE(x)
//   h = GR_read(R; output_hc_*)  (there is no output norm)   logits = output(h)
//
// Every zero-centred gamma (hc_*_norm, q/k norms, indexer norms, PLE norms) is stored as 1 + w by the converter; the GDN
// output norm (ssm_norm) is a plain gamma. V heads of the GDN are in the converter's tiled order, so a tiled repeat of q/k
// matches the reference's repeat_interleave.
//
// QSA (sparse attention on the full-attention layers): block b = positions [b*r, b*r + r) of the sequence. Each query scores
// the complete blocks it fully sees with a 4-head indexer (relu(q . k_block) summed over heads), keeps the top
// q4x_idx_top_k / r blocks, plus its own incomplete tail block. The selection is made per BLOCK (top_k over blocks), which is
// what the reference does; upstream llama.cpp takes top_k over tokens with a 2051-token width and can attend up to 3 tokens of
// a 513th block. The raw (unnormalised, unrotated) indexer key is cached in the K row of the layer behind the attention keys.
//
// MTP: the NextN draft head (build_mtp, a separate head GGUF; the trunk exports the wide hyper-connection residual) with tensor-parallel and
// rollback support, tested by test-qwen4exp-mtp. Vision: the text graph takes embedding batches and hashes the image placeholder token into the
// n-gram layer (ple.image_token_id); the vision tower itself is the mtmd clip graph, not part of this file.
//
// v1 limits (asserted): one sequence per KV stream for QSA (kv_unified = false or a single sequence; the context turns kv_unified off for n_seq_max > 1).

#include "models.h"

#include "../llama-kv-cache.h"
#include "../llama-memory-hybrid.h"
#include "../llama-memory-recurrent.h"
#include "../llama-tp-ops.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#define CHUNK_SIZE 64

// TEST HOOK (test-qwen4exp-multiseq RED halves): LLAMA_Q4X_TEST_MS_RED = 1 shares the first sequence's GDN state, 4 its PLE conv history,
// with every sequence of a ubatch (2 and 3 live in llama-kv-cache.cpp); never set in production
static int q4x_test_ms_red() {
    static const int v = getenv("LLAMA_Q4X_TEST_MS_RED") ? atoi(getenv("LLAMA_Q4X_TEST_MS_RED")) : 0;
    return v;
}

static bool q4x_gdn_fused_enabled() {
    const char * gdn_env = getenv("LLAMA_GDN_FUSED");
    if (!gdn_env) {
        gdn_env = getenv("LLAMA_GDN_FUSED");
    }
    return !(gdn_env && (strcmp(gdn_env, "0") == 0 || strcmp(gdn_env, "false") == 0));
}

// [a, b, c, n_seqs] -> every sequence gets the first one's slice (RED hooks only)
static ggml_tensor * q4x_red_first_seq(ggml_context * ctx, ggml_tensor * t) {
    ggml_tensor * first = ggml_view_4d(ctx, t, t->ne[0], t->ne[1], t->ne[2], 1, t->nb[1], t->nb[2], t->nb[3], 0);
    return ggml_repeat_4d(ctx, ggml_cont(ctx, first), t->ne[0], t->ne[1], t->ne[2], t->ne[3]);
}

// ---------------------------------------------------------------------------------------------------------------------
// graph inputs

// The attention memory of this graph's parameters: the hybrid context (the trunk) holds the KV cache as its attention part, the MTP head graph has the plain KV context.
// A graph that is kept across calls (the training loop caches it and calls can_reuse on every input to renew the memory pointers) must refresh `mctx` here: the context
// of the previous call is destroyed when that call returns.
static const llama_kv_cache_context * q4x_attn_mctx(const llm_graph_params & params) {
    if (const auto * h = dynamic_cast<const llama_memory_hybrid_context *>(params.mctx)) {
        return h->get_attn();
    }
    return static_cast<const llama_kv_cache_context *>(params.mctx);
}

// QSA block maps (see llama_kv_cache::set_input_q4x_qsa); shared by every QSA layer of one graph
struct llm_graph_input_q4x_qsa : public llm_graph_input_i {
    llm_graph_input_q4x_qsa(const llama_kv_cache_context * mctx, uint32_t ratio, uint32_t n_blocks, uint32_t n_stream) :
        mctx(mctx), ratio(ratio), n_blocks(n_blocks), n_stream(n_stream) {}

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ggml_backend_buffer_is_host(blk_cells->buffer) && ggml_backend_buffer_is_host(cell_blk->buffer) &&
                    ggml_backend_buffer_is_host(blk_valid->buffer) && ggml_backend_buffer_is_host(tail->buffer) &&
                    ggml_backend_buffer_is_host(blk_pos->buffer));
        mctx->set_input_q4x_qsa((int32_t *) blk_cells->data, (int32_t *) cell_blk->data, (float *) blk_valid->data,
                                (int32_t *) tail->data, (int32_t *) blk_pos->data, ubatch, n_stream, ratio, n_blocks);
    }

    // renews the memory pointer for a cached graph; never claims the graph is reusable (the block maps depend on the cache contents), so inference rebuilds as before
    bool can_reuse(const llm_graph_params & params) override {
        mctx = q4x_attn_mctx(params);
        return false;
    }

    ggml_tensor * blk_cells = nullptr;  // I32 [ratio * n_blocks, n_stream]
    ggml_tensor * cell_blk  = nullptr;  // I32 [n_kv, n_stream]
    ggml_tensor * blk_valid = nullptr;  // F32 [n_blocks, n_tps, n_stream]
    ggml_tensor * tail      = nullptr;  // I32 [1, n_tps * n_stream]
    ggml_tensor * blk_pos   = nullptr;  // I32 [4 * n_blocks * n_stream]

    const llama_kv_cache_context * mctx;
    const uint32_t ratio, n_blocks, n_stream;
};

// n-gram table rows: the hash needs 64-bit multiply and XOR, so it runs here, on the host
struct llm_graph_input_q4x_ple : public llm_graph_input_i {
    llm_graph_input_q4x_ple(const llama_hparams & hp, const llama_kv_cache_context * mctx) : hp(hp), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_gram   = hp.q4x_ple_ngram;
        const int64_t n_heads  = hp.q4x_ple_n_heads;
        const int64_t per_gram = hp.q4x_ple_heads_per_ngram;
        const int64_t n_prev   = n_gram - 1;
        const int64_t eos      = hp.q4x_ple_eos;
        // an embeddings-only batch (an image or a video group) has no ids: the reference hashes the placeholder token there (image or video pad)

        // predecessors from the KV cells (apply_ubatch() has already stored this ubatch, so its own tokens count)
        mctx->get_q4x_prev_tokens(ubatch, (int32_t) n_prev, prev);

        std::vector<int32_t> idx((size_t) n_heads * n_tokens);
        std::vector<int64_t> ctx(n_gram);
        for (int64_t i = 0; i < n_tokens; ++i) {
            ctx[0] = ubatch->token ? ubatch->token[i] : std::max<int64_t>(q4x_embd_placeholder(hp, *ubatch, (uint32_t) i), -1);
            if (ctx[0] < 0) {
                ctx[0] = eos;   // the file names no placeholder: hash as EOS (the pre-W8 behaviour)
            }
            // a predecessor at or before an EOS, or before the sequence start, reads as EOS; the token's own EOS does not
            // cut its context (transformers _shift_right_ignore_eos)
            bool cut = false;
            for (int64_t s = 1; s < n_gram; ++s) {
                const int64_t t = cut ? -1 : prev[(size_t) i*n_prev + (n_prev - s)];
                cut = cut || t < 0 || t == eos;
                ctx[s] = cut ? eos : t;
            }
            for (int64_t n = 2; n <= n_gram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * hp.q4x_ple_mult[0];
                for (int64_t j = 1; j < n; ++j) {
                    mixed ^= (uint64_t) ctx[j] * hp.q4x_ple_mult[j];
                }
                for (int64_t g = 0; g < per_gram; ++g) {
                    const int64_t h = (n - 2)*per_gram + g;
                    idx[(size_t) i*n_heads + h] = (int32_t) (mixed % hp.q4x_ple_vocab[h] + hp.q4x_ple_offset[h]);
                }
            }
        }
        ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*sizeof(int32_t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = q4x_attn_mctx(params);
        return rows != nullptr && params.ubatch.n_tokens == n_tokens_saved;
    }

    ggml_tensor * rows = nullptr;   // I32 [n_heads * n_tokens], head-major per token
    int64_t       n_tokens_saved = 0;
    // a copy: the builder's hparams is a reference into the transient llm_graph_params, which is gone when a cached graph (training) sets its inputs again
    const llama_hparams hp;
    const llama_kv_cache_context * mctx;
    std::vector<int32_t> prev;
};

// ---------------------------------------------------------------------------------------------------------------------

llm_build_qwen4exp::llm_build_qwen4exp(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context_mamba(params), model(model) {
    const int64_t hc = hparams.hc_mult;
    GGML_ASSERT(hparams.n_embd_head_v == hparams.n_embd_head_k);

    if (hparams.nextn_only) {
        build_mtp(model);
        return;
    }

    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    tp = model.tp_state && model.tp_state->active() ? model.tp_state.get() : nullptr;
    ep = model.ep ? model.ep.get() : nullptr;   // expert parallelism: the routed experts of every layer are this rank's shard (build_moe_ffn -> ep_moe_ffn)
    GGML_ASSERT(!(tp && ep) && "expert parallelism excludes tensor parallelism");
    if (tp) {
        if (const char * e = getenv("LLAMA_TP_TEST_Q4X_SKIP_AR")) {
            test_skip_ar = atoi(e);
        }
    }

    ggml_tensor * inpL;
    if (tp) {
        // rank 0 looks the embedding up (workers hold a one-row stub of token_embd) and broadcasts [n_embd, T]
        inpL = tp->rank == 0 ? build_inp_embd(model.tok_embd) : nullptr;
        inpL = tp_embed_broadcast(ctx0, inpL, n_embd, n_tokens, tp);
        ggml_build_forward_expand(gf, inpL);
    } else {
        inpL = build_inp_embd(model.tok_embd);
    }
    cb(inpL, "model.input_embed", -1);

    auto * inp = build_inp_mem_hybrid();
    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * causal_mask =
        ggml_tri(ctx0, ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, CHUNK_SIZE, CHUNK_SIZE), 1.0f), GGML_TRI_TYPE_LOWER);
    ggml_tensor * identity  = ggml_diag(ctx0, ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, CHUNK_SIZE), 1.0f));
    ggml_tensor * diag_mask = ggml_add(ctx0, causal_mask, identity);
    ggml_build_forward_expand(gf, causal_mask);
    ggml_build_forward_expand(gf, identity);
    ggml_build_forward_expand(gf, diag_mask);

    // Hoist single-device PLE n-gram row gather before layer 0 so a host-resident tok_embd_per_layer
    // executes once at graph entry alongside tok_embd instead of splitting the GPU graph after layer 0.
    ggml_tensor * ple_pre_emb = nullptr;
    if (!tp && hparams.q4x_ple_layer >= 0 && hparams.q4x_ple_layer < n_layer && model.tok_embd_per_layer) {
        const int64_t n_heads = hparams.q4x_ple_n_heads;
        auto pi = std::make_unique<llm_graph_input_q4x_ple>(hparams, inp->get_attn()->mctx);
        pi->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads*n_tokens);
        pi->n_tokens_saved = n_tokens;
        ggml_set_input(pi->rows);
        ggml_tensor * idx = pi->rows;
        res->add_input(std::move(pi));

        ggml_tensor * ple_rows = ggml_get_rows(ctx0, model.tok_embd_per_layer, idx);
        if (model.tok_embd_per_layer->buffer &&
                ggml_backend_buffer_is_host(model.tok_embd_per_layer->buffer) &&
                sched && backend_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, ple_rows, backend_cpu);
        }
        ple_pre_emb = ggml_reshape_2d(ctx0, ple_rows, hparams.q4x_ple_head_dim*n_heads, n_tokens);
        ggml_build_forward_expand(gf, ple_pre_emb);
    }

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * R = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(R, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // one gather of this layer's recurrent rows: the GDN conv state and (layer q4x_ple_layer) the PLE history share them.
        // Skip GET_ROWS on non-PLE GDN layers during steady-state single-token decode when fused KDA_CONV reads r_l[head] directly.
        ggml_tensor * rows = nullptr;
        if (hparams.is_recurrent(il)) {
            auto * r_inp = inp->get_recr();
            ggml_tensor * r_l  = r_inp->mctx->get_r_l(il);
            const bool skip_rows_gather =
                il != hparams.q4x_ple_layer &&
                q4x_gdn_fused_enabled() &&
                !cparams.gradient_checkpointing &&
                !cparams.kv_grad_passthrough &&
                r_inp->direct_head &&
                ubatch.n_seqs == 1 &&
                ubatch.n_seq_tokens == 1 &&
                layer.ssm_conv1d && layer.ssm_conv1d->type == GGML_TYPE_F32 && ggml_is_contiguous(layer.ssm_conv1d) &&
                r_l && r_l->type == GGML_TYPE_F32;
            if (!skip_rows_gather) {
                rows = build_rs_spec(r_inp, r_l, hparams.n_embd_r(), ubatch.n_seqs);
                cb(rows, "rs_rows", il);
            }
        }

        if (il == hparams.q4x_ple_layer) {
            R = build_ple(inp->get_recr(), rows, inp->get_attn(), R, ple_pre_emb, il);
        }

        ggml_tensor * inject = nullptr;
        ggml_tensor * cur = build_hc_mix(R, layer.q4x_hc_attn_norm, layer.q4x_hc_attn_down, layer.q4x_hc_attn_up,
                                         layer.q4x_hc_attn_inject, &inject, il);
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recurrent(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), rows, cur, causal_mask, identity, diag_mask, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
        }
        if (tp && test_skip_ar != 1) {
            // all-reduce #1: ssm_out / attn_output are row-parallel over this rank's heads, `cur` is a partial [n_embd, T]
            cur = tp_allreduce(ctx0, cur, tp, il, TP_SITE_ATTN);
        }

        if (il == n_layer - 1 && inp_out_ids) {
            // everything after the token mixer is per token: drop the rows that produce no output
            cur    = ggml_get_rows(ctx0, cur, inp_out_ids);
            inject = ggml_get_rows(ctx0, inject, inp_out_ids);
            R = ggml_reshape_2d(ctx0, R, n_embd*hc, R->ne[2]);
            R = ggml_get_rows(ctx0, R, inp_out_ids);
            R = ggml_reshape_3d(ctx0, R, n_embd, hc, R->ne[1]);
        }

        R = build_hc_combine(R, cur, inject, il);

        cur = build_hc_mix(R, layer.q4x_hc_ffn_norm, layer.q4x_hc_ffn_down, layer.q4x_hc_ffn_up, layer.q4x_hc_ffn_inject, &inject, il);
        cur = build_layer_ffn(cur, il);
        if (tp && test_skip_ar != 2) {
            // all-reduce #2: the routed and the gated shared expert outputs (summed first, ONE reduce) are partial over this rank's FF slice
            cur = tp_allreduce(ctx0, cur, tp, il, TP_SITE_FFN);
        }
        cb(cur, "ffn_out", il);

        R = build_hc_combine(R, cur, inject, il);
        cb(R, "l_out", il);
        if (tp && tp->check_every > 0 && (tp->check_all_layers || il == n_layer - 1)) {
            // LLAMA_TP_CHECK: the replicated residual (and through it every replicated choice: MoE router, QSA blocks) must agree bit for bit
            ggml_build_forward_expand(gf, tp_hash_check(ctx0, R, tp, TP_SITE_CHECK_HIDDEN, il));
        }
    }

    // speculative decoding (--spec-type mtp): export the WIDE residual of the output rows, before the head mixer collapses it. The MTP head folds the next
    // token's embedding into it (a pooled hidden loses the hyper-connection streams and the acceptance collapses). [hc * n_embd, rows], a dedicated copy.
    if (cparams.n_spec_rollback > 0) {
        ggml_tensor * wide = ggml_cont_2d(ctx0, R, n_embd*hc, R->ne[2]);
        cb(wide, "result_embd_raw", -1);
        res->t_embd_raw = wide;
        ggml_build_forward_expand(gf, wide);
    }

    // the final mixer is the output norm
    ggml_tensor * cur = build_hc_mix(R, model.q4x_hc_head_norm, model.q4x_hc_head_down, model.q4x_hc_head_up, nullptr, nullptr, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    if (tp) {
        // output.weight is cut by vocab rows: this rank's logits are its slice; rank 0 gets the full row in vocab order
        cur = tp_allgather_logits(ctx0, cur, (int64_t) model.vocab.n_tokens(), tp);
    }
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// Gated residual read (transformers Qwen4ExpTextGatedResidual): R [n_embd, hc, T] -> x [n_embd, T]; *inject = [hc, T] logits
ggml_tensor * llm_build_qwen4exp::build_hc_mix(ggml_tensor * R, ggml_tensor * w_norm, ggml_tensor * w_down, ggml_tensor * w_up,
                                               ggml_tensor * w_inject, ggml_tensor ** inject, int il) {
    const int64_t hc = hparams.hc_mult;
    const int64_t nt = R->ne[2];

    // group RMSNorm: one stream per row, then the [hc * n_embd] gamma (stored as 1 + w).
    // Expand w_norm_2d before RMSNorm so RMS_NORM -> MUL stay adjacent in cgraph for fused GPU execution.
    ggml_tensor * w_norm_2d = ggml_reshape_2d(ctx0, w_norm, n_embd, hc);
    ggml_build_forward_expand(gf, w_norm_2d);
    ggml_tensor * xn = ggml_rms_norm(ctx0, R, hparams.f_norm_rms_eps);
    xn = ggml_mul(ctx0, xn, w_norm_2d);
    xn = ggml_reshape_2d(ctx0, xn, n_embd*hc, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = ggml_silu(ctx0, ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f/(float) hc));
    ggml_build_forward_expand(gf, lo);
    if (inject) {
        *inject = build_lora_mm(w_inject, xn);
        cb(*inject, "hc_inject", il);
        // Materialize inject immediately after lo while xn is hot so the GPU can fuse
        // w_down+scale+silu and w_inject into one kernel, and keep build_hc_combine contiguous.
        ggml_build_forward_expand(gf, *inject);
    }

    if (!cparams.kv_grad_passthrough && hc > 1) {
        if (!hc_mean_w_cache || hc_mean_w_nt != nt) {
            hc_mean_w_cache = ggml_fill_inplace(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, hc, nt), 1.0f / (float) hc);
            ggml_build_forward_expand(gf, hc_mean_w_cache);
            hc_mean_w_nt = nt;
        }
    }

    ggml_tensor * gate = ggml_sigmoid(ctx0, build_lora_mm(w_up, lo));
    cb(gate, "hc_gate", il);

    ggml_tensor * gated = ggml_reshape_3d(ctx0, ggml_mul(ctx0, xn, gate), n_embd, hc, nt);
    ggml_tensor * x = nullptr;
    if (!cparams.kv_grad_passthrough && hc > 1) {
        x = ggml_dsv4_moe_wsum(ctx0, gated, hc_mean_w_cache);
    } else {
        for (int64_t c = 0; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt, gated->nb[2], c*gated->nb[1]);
            x = x ? ggml_add(ctx0, x, s) : ggml_cont(ctx0, s);
        }
        x = ggml_scale(ctx0, x, 1.0f/(float) hc);
    }
    cb(x, "hc_mixed", il);
    return x;
}

// Gated residual write: R_c += 2 * sigmoid(inject_c / hc) * y
ggml_tensor * llm_build_qwen4exp::build_hc_combine(ggml_tensor * R, ggml_tensor * y, ggml_tensor * inject, int il) {
    const int64_t hc = hparams.hc_mult;
    const int64_t nt = R->ne[2];
    ggml_tensor * y_3d = ggml_reshape_3d(ctx0, y, n_embd, 1, nt);
    ggml_build_forward_expand(gf, y_3d);
    ggml_tensor * w = ggml_scale(ctx0, ggml_sigmoid(ctx0, ggml_scale(ctx0, inject, 1.0f/(float) hc)), 2.0f);
    w = ggml_reshape_3d(ctx0, w, 1, hc, nt);
    ggml_tensor * b = ggml_repeat_4d(ctx0, y_3d, n_embd, hc, nt, 1);
    ggml_tensor * out = ggml_add(ctx0, R, ggml_mul(ctx0, b, w));
    cb(out, "hc_combine", il);
    return out;
}

// build_rs over the cell rows AND the speculative snapshot rows: after a seq_rm that cut into the last verify batch the cell's source is a snapshot row
// (llama_memory_recurrent::seq_rm), which the s_copy gather must be able to read
ggml_tensor * llm_build_qwen4exp::build_rs_spec(llm_graph_input_rs * inp, ggml_tensor * states_all, int32_t state_size, int32_t n_seqs) {
    const auto * m = inp->mctx;
    ggml_tensor * rows = build_rs(states_all, inp->s_copy_main, inp->s_copy_extra, state_size, n_seqs, m->get_n_rs(), m->get_head(),
                                  m->get_size() + m->get_n_spec(), m->get_rs_z());
    // The gather reads the persistent recurrent cache, which this same graph overwrites later in the forward (store_rs_part, the new SSM state). Gradient checkpointing recomputes
    // non-checkpoint nodes in the BACKWARD, after those writes, so a recomputed gather would read the NEW state instead of the one the forward used and every layer below it would get a
    // wrong gradient (tests/test-qwen4exp-ep-train.cpp ep_ckpt: 0.6 of the move off). Keep the gathered rows themselves (a checkpoint: not recomputed, kept alive for the backward).
    if (cparams.gradient_checkpointing) {
        ggml_set_checkpoint(rows);
    }
    return rows;
}

// the first row of the snapshot slab for the head cell when this ubatch has the speculative shape, else -1
int64_t llm_build_qwen4exp::spec_row0(llm_graph_input_rs * inp) const {
    return inp->mctx->spec_rows_active(ubatch)
        ? inp->mctx->get_spec_row_base_for_cell(inp->mctx->get_head())
        : -1;
}

// writes `part` ([len]) into columns [col0, col0 + len) of snapshot row `row` of the recurrent r rows (`states_all`)
void llm_build_qwen4exp::store_snapshot_part(ggml_tensor * states_all, int64_t row, ggml_tensor * part, int64_t col0, int64_t n_embd_row) {
    const size_t es = ggml_element_size(states_all);
    ggml_tensor * src = ggml_is_contiguous(part) ? part : ggml_cont(ctx0, part);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src,
        ggml_view_1d(ctx0, states_all, ggml_nelements(part), (row*n_embd_row + col0)*es)));
}

void llm_build_qwen4exp::store_rs_part(llm_graph_input_rs * inp, ggml_tensor * states_all, ggml_tensor * part, int64_t col0, int64_t len) {
    const auto kv_head = inp->mctx->get_head();
    const int64_t n_seqs = ubatch.n_seqs;
    const size_t row = ggml_row_size(states_all->type, hparams.n_embd_r());
    ggml_tensor * dst = ggml_view_2d(ctx0, states_all, len, n_seqs, row, kv_head*row + ggml_row_size(states_all->type, col0));
    ggml_tensor * src = ggml_is_contiguous(part) ? part : ggml_cont(ctx0, part);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src, dst));
}

// ---------------------------------------------------------------------------------------------------------------------
// full attention + QSA

// The QSA attention mask [n_kv, n_tps, 1, n_stream]: 0 where the query attends (a selected block or its tail block, and
// visible by the causal mask), -inf elsewhere.
ggml_tensor * llm_build_qwen4exp::build_qsa_mask(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * k_raw,
                                                 ggml_tensor * inp_pos, int * sections, int il) {
    GGML_UNUSED(k_raw);
    const auto & layer = model.layers[il];
    const auto * mctx  = inp->mctx;

    const int64_t r        = hparams.q4x_ratio[il];
    const int64_t D        = hparams.indexer_head_dim;
    const int64_t H        = hparams.indexer_n_head;
    const int64_t n_kv     = mctx->get_n_kv();
    const int64_t n_stream = inp->self_kq_mask->ne[3];
    const int64_t n_tps    = inp->self_kq_mask->ne[1];
    const int64_t n_blocks = (n_kv + r - 1)/r;
    GGML_ASSERT(n_tps*n_stream == n_tokens);
    GGML_ASSERT(inp->self_kq_mask->ne[0] == n_kv);

    if (qsa_inp == nullptr) {
        auto qi = std::make_unique<llm_graph_input_q4x_qsa>(mctx, (uint32_t) r, (uint32_t) n_blocks, (uint32_t) n_stream);
        qi->blk_cells = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, r*n_blocks, n_stream);
        qi->cell_blk  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_stream);
        qi->blk_valid = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_blocks, n_tps, n_stream);
        qi->tail      = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tps*n_stream);
        qi->blk_pos   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_blocks*n_stream);
        ggml_set_input(qi->blk_cells);
        ggml_set_input(qi->cell_blk);
        ggml_set_input(qi->blk_valid);
        ggml_set_input(qi->tail);
        ggml_set_input(qi->blk_pos);
        qsa_inp = qi.get();
        res->add_input(std::move(qi));
    }
    GGML_ASSERT(qsa_inp->ratio == (uint32_t) r && "qwen4exp: all QSA layers must share one compress ratio");

    // block keys: mean of the r raw keys of each block, then the zero-centred norm and RoPE at the block's first position
    // (pooling precedes norm and rotation, as in the reference)
    const int64_t n_kv_attn = hparams.n_embd_head_k * hparams.n_head_kv(il);
    ggml_tensor * k_all   = mctx->get_k_cols(ctx0, il, n_kv_attn, D);                       // [D, n_kv, n_stream]
    ggml_tensor * members = ggml_get_rows(ctx0, k_all, qsa_inp->blk_cells);                // [D, r*n_blocks, n_stream]
    members = ggml_reshape_4d(ctx0, members, D, r, n_blocks, n_stream);
    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < r; ++i) {
        ggml_tensor * s = ggml_cont(ctx0, ggml_view_3d(ctx0, members, D, n_blocks, n_stream, members->nb[2], members->nb[3], i*members->nb[1]));
        pooled = pooled ? ggml_add(ctx0, pooled, s) : s;
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) r);
    // norm as [D, n_blocks, n_stream]: rows = blocks, channels = streams. The Vulkan RMS norm puts the channel count in the y workgroup dimension (limit 65535): the
    // former [D, 1, n_blocks * n_stream] shape reached 66560 channels at 20 streams with n_kv 13312 (one long prompt chunk next to 19 decoding slots) and aborted the server
    pooled = build_norm(pooled, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
    pooled = ggml_reshape_3d(ctx0, pooled, D, 1, n_blocks*n_stream);
    pooled = ggml_rope_multi(ctx0, pooled, qsa_inp->blk_pos, nullptr, n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                             ext_factor, attn_factor, beta_fast, beta_slow);
    pooled = ggml_reshape_3d(ctx0, pooled, D, n_blocks, n_stream);
    cb(pooled, "indexer_k", il);

    ggml_tensor * q = ggml_reshape_3d(ctx0, build_lora_mm(layer.q4x_idx_q_proj, cur), D, H, n_tokens);
    q = build_norm(q, layer.q4x_idx_q_norm, nullptr, LLM_NORM_RMS, il);
    q = ggml_rope_multi(ctx0, q, inp_pos, nullptr, n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                        ext_factor, attn_factor, beta_fast, beta_slow);
    cb(q, "indexer_q", il);

    // score[b, t] = sum_h relu(q_h . k_b); the reference's 1/sqrt(D) does not change the ranking
    ggml_tensor * score = ggml_mul_mat(ctx0, pooled, ggml_reshape_3d(ctx0, ggml_cont(ctx0, q), D, H*n_tps, n_stream)); // [n_blocks, H*n_tps, n_stream]
    score = ggml_relu(ctx0, ggml_reshape_4d(ctx0, score, n_blocks, H, n_tps, n_stream));
    score = ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, score, 1, 0, 2, 3)));                            // [1, n_blocks, n_tps, n_stream]
    score = ggml_add(ctx0, ggml_reshape_3d(ctx0, score, n_blocks, n_tps, n_stream), qsa_inp->blk_valid);
    cb(score, "indexer_score", il);

    // top whole blocks per query; when fewer are valid, the -inf blocks it also returns are future or empty and kq_mask drops them
    const int64_t k_sel = std::min<int64_t>((int64_t) hparams.q4x_idx_top_k / r, n_blocks);
    ggml_tensor * sel = ggml_top_k(ctx0, ggml_reshape_2d(ctx0, score, n_blocks, n_tokens), (int) k_sel);              // I32 [k_sel, T]
    cb(sel, "indexer_top_k", il);

    // block mask [1, n_blocks + 1, T]: 0 at the selected blocks and at the tail block, -inf elsewhere (the extra row is the
    // dummy block of "no tail" and of empty cells)
    ggml_tensor * maskb = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, n_blocks + 1, n_tokens), -INFINITY);
    ggml_tensor * zeros = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, k_sel, n_tokens), 0.0f);
    maskb = ggml_set_rows(ctx0, maskb, zeros, sel);
    ggml_tensor * zero1 = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens), 0.0f);
    maskb = ggml_set_rows(ctx0, maskb, zero1, qsa_inp->tail);

    // expand to cells: mask[j, t] = maskb[cell_blk[j], t], per stream
    ggml_tensor * mb = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, maskb, n_blocks + 1, n_tokens)));    // [T, n_blocks + 1]
    mb = ggml_reshape_3d(ctx0, ggml_cont(ctx0, ggml_permute(ctx0, ggml_reshape_3d(ctx0, mb, n_tps, n_stream, n_blocks + 1), 0, 2, 1, 3)),
                         n_tps, n_blocks + 1, n_stream);                                                           // [n_tps, n_blocks + 1, n_stream]
    ggml_tensor * mc = ggml_get_rows(ctx0, mb, qsa_inp->cell_blk);                                                  // [n_tps, n_kv, n_stream]
    mc = ggml_cont(ctx0, ggml_permute(ctx0, mc, 1, 0, 2, 3));                                                       // [n_kv, n_tps, n_stream]
    ggml_tensor * mask = ggml_add(ctx0, mc, ggml_reshape_3d(ctx0, inp->self_kq_mask, n_kv, n_tps, n_stream));
    mask = ggml_reshape_4d(ctx0, mask, n_kv, n_tps, 1, n_stream);
    if (cparams.flash_attn) {
        mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
    }
    cb(mask, "qsa_mask", il);
    return mask;
}

ggml_tensor * llm_build_qwen4exp::build_layer_attn(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * inp_pos,
                                                   int * sections, int il) {
    const auto & layer = model.layers[il];
    const int64_t n_embd_head = hparams.n_embd_head_v;
    const bool qsa = hparams.is_q4x_qsa(il);
    // this rank's query heads under TP (the same number from each kv group, so the GQA broadcast below maps them right); KV is replicated
    const int64_t n_head = hparams.tp_n_head_local ? (int64_t) hparams.tp_n_head_local : (int64_t) hparams.n_head(il);
    GGML_ASSERT(layer.wq->ne[1] == n_embd_head * n_head * 2 && "qwen4exp TP: attn_q slice != hparams.tp_n_head_local");

    // [q | gate] per head — expand all cur-sharing projections back-to-back so the GPU Q8_1 activation cache hits across them.
    ggml_tensor * Qcur_full = build_lora_mm(layer.wq, cur);
    ggml_tensor * Kcur_raw  = build_lora_mm(layer.wk, cur);
    ggml_tensor * Vcur_raw  = build_lora_mm(layer.wv, cur);
    ggml_tensor * k_raw     = qsa ? build_lora_mm(layer.q4x_idx_k_proj, cur) : nullptr;
    ggml_build_forward_expand(gf, Qcur_full);
    ggml_build_forward_expand(gf, Kcur_raw);
    ggml_build_forward_expand(gf, Vcur_raw);
    if (k_raw) {
        cb(k_raw, "indexer_k_raw", il);
        ggml_build_forward_expand(gf, k_raw);
    }

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full)*n_embd_head*2, ggml_element_size(Qcur_full)*n_embd_head*2*n_head, 0);
    Qcur = build_norm(Qcur, layer.attn_q_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
            ggml_element_size(Qcur_full)*n_embd_head*2, ggml_element_size(Qcur_full)*n_embd_head*2*n_head,
            ggml_element_size(Qcur_full)*n_embd_head);
    gate = ggml_cont_2d(ctx0, gate, n_embd_head*n_head, n_tokens);

    ggml_tensor * Kcur = ggml_reshape_3d(ctx0, Kcur_raw, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, layer.attn_k_norm, nullptr, LLM_NORM_RMS, il);
    ggml_tensor * Vcur = ggml_reshape_3d(ctx0, Vcur_raw, n_embd_head, n_head_kv, n_tokens);

    Qcur = ggml_rope_multi(ctx0, Qcur, inp_pos, nullptr, n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                           ext_factor, attn_factor, beta_fast, beta_slow);
    Kcur = ggml_rope_multi(ctx0, Kcur, inp_pos, nullptr, n_rot, sections, rope_type, n_ctx_orig, freq_base, freq_scale,
                           ext_factor, attn_factor, beta_fast, beta_slow);
    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f/sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    ggml_tensor * k_store = Kcur;
    if (qsa) {
        // the K row of a QSA layer is [keys of the kv heads | raw indexer key]
        k_store = ggml_concat(ctx0, ggml_cont_2d(ctx0, Kcur, n_embd_head*n_head_kv, n_tokens), k_raw, 0);
        k_store = ggml_reshape_3d(ctx0, k_store, k_store->ne[0], 1, n_tokens);
    }

    ggml_build_forward_expand(gf, Qcur);
    ggml_build_forward_expand(gf, Vcur);
    ggml_build_forward_expand(gf, k_store);

    const auto * mctx_cur = inp->mctx;
    ggml_tensor * k_written = mctx_cur->cpy_k(ctx0, k_store, inp->get_k_idxs(), il);
    ggml_tensor * v_written = mctx_cur->cpy_v(ctx0, Vcur, inp->get_v_idxs(), il);
    ggml_build_forward_expand(gf, k_written);
    ggml_build_forward_expand(gf, v_written);

    bool use_qsa_mask = qsa;
    if (use_qsa_mask && !cparams.kv_grad_passthrough && inp->self_kq_mask->ne[3] == 1) {
        const int64_t r        = hparams.q4x_ratio[il];
        const int64_t n_blocks = (mctx_cur->get_n_kv() + r - 1) / r;
        if (n_blocks <= (int64_t) hparams.q4x_idx_top_k / r) {
            // When every block fits within top_k, top_k selects all blocks so the QSA mask
            // reduces identically to the causal KV mask (k_raw is still cached above).
            use_qsa_mask = false;
        }
    }
    ggml_tensor * mask = use_qsa_mask ? build_qsa_mask(inp, cur, nullptr, inp_pos, sections, il) : inp->get_kq_mask();
    // training: read K / V as a view of the write result, so attention has an edge back through SET_ROWS to the K / V projections (as llm_graph_context::build_attn);
    // without it the K and V LoRA of every full-attention layer receive exactly zero gradient. Inference keeps the plain cache view.
    ggml_tensor * k = mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il, cparams.kv_grad_passthrough ? v_written : nullptr);
    cur = build_attn_mha(Qcur, k, v, nullptr, mask, nullptr, nullptr, kq_scale, il);
    cb(cur, "attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "attn_output", il);
    return cur;
}

// ---------------------------------------------------------------------------------------------------------------------
// gated delta net (as llama's qwen35moe, with the sigmoid output gate and the conv state at the front of a wider row)

ggml_tensor * llm_build_qwen4exp::build_layer_attn_linear(llm_graph_input_rs * inp, ggml_tensor * rows, ggml_tensor * cur,
        ggml_tensor * causal_mask, ggml_tensor * identity, ggml_tensor * diag_mask, int il) {
    const auto & layer = model.layers[il];
    const auto * mctx_cur = inp->mctx;

    // this rank's GDN heads under TP: a contiguous range of key heads and, per repeat, the same value heads (tiled order kept, see
    // tp_q4x_geom), so the graph below is the single-process one with smaller counts
    const int64_t d_inner      = hparams.tp_q4x_gdn_d_inner();
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.tp_q4x_gdn_k_heads();
    const int64_t num_v_heads  = hparams.tp_q4x_gdn_v_heads();
    const int64_t head_v_dim   = d_inner / num_v_heads;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    GGML_ASSERT(layer.wqkv->ne[1] == 2*head_k_dim*num_k_heads + d_inner && layer.ssm_out->ne[0] == d_inner &&
                "qwen4exp TP: GDN slice != hparams.tp_q4x_gdn_k_local");

    GGML_ASSERT(n_seqs != 0 && ubatch.equal_seqs() && ubatch.n_tokens == n_seq_tokens*n_seqs);

    // Materialize all cur-sharing GDN projections back-to-back while cur's Q8_1 cache is hot.
    ggml_tensor * qkv_raw   = build_lora_mm(layer.wqkv, cur);
    ggml_tensor * z         = build_lora_mm(layer.wqkv_gate, cur);
    ggml_tensor * beta_raw  = build_lora_mm(layer.ssm_beta, cur);
    ggml_tensor * alpha_raw = build_lora_mm(layer.ssm_alpha, cur);
    ggml_build_forward_expand(gf, qkv_raw);
    ggml_build_forward_expand(gf, z);
    ggml_build_forward_expand(gf, beta_raw);
    ggml_build_forward_expand(gf, alpha_raw);

    ggml_tensor * qkv_mixed = ggml_reshape_3d(ctx0, qkv_raw, 2*head_k_dim*num_k_heads + d_inner, n_seq_tokens, n_seqs);
    ggml_tensor * beta      = ggml_reshape_4d(ctx0, beta_raw, num_v_heads, 1, n_seq_tokens, n_seqs);
    ggml_tensor * alpha     = ggml_is_contiguous(alpha_raw)
        ? ggml_reshape_3d(ctx0, alpha_raw, num_v_heads, n_seq_tokens, n_seqs)
        : ggml_cont_3d(ctx0, alpha_raw, num_v_heads, n_seq_tokens, n_seqs);
    ggml_tensor * gate  = ggml_mul(ctx0, ggml_softplus(ctx0, ggml_add(ctx0, alpha, layer.ssm_dt)), layer.ssm_a); // -exp(A_log) * softplus
    cb(gate, "gate", il);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = layer.ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];
    const int64_t conv_channels    = d_inner + 2*num_k_heads*hparams.ssm_d_state;
    const int64_t conv_len         = (conv_kernel_size - 1)*conv_channels;
    const bool    gdn_fused_l      = q4x_gdn_fused_enabled();
    const int64_t srow0            = spec_row0(inp);
    const bool    spec             = srow0 >= 0 && n_seq_tokens >= 2;

    const bool use_kda_conv_1 = gdn_fused_l && !cparams.kv_grad_passthrough &&
        n_seq_tokens <= 16 && (!spec || n_seqs == 1) &&
        conv_kernel->type == GGML_TYPE_F32 && conv_states_all->type == GGML_TYPE_F32 &&
        qkv_raw->type == GGML_TYPE_F32 && ggml_is_contiguous(qkv_raw) &&
        ggml_is_contiguous(conv_kernel);

    ggml_tensor * conv_qkv_mix = nullptr;
    if (use_kda_conv_1) {
        const size_t es = sizeof(float);
        ggml_tensor * conv_st_2d = nullptr;
        if (rows == nullptr) {
            // Direct single-token view into conv_states_all[head]: zero GET_ROWS copy.
            const size_t r_row = ggml_row_size(conv_states_all->type, hparams.n_embd_r());
            conv_st_2d = ggml_view_2d(ctx0, conv_states_all, conv_len, 1, r_row, (size_t) mctx_cur->get_head() * r_row);
        } else {
            conv_st_2d = ggml_view_2d(ctx0, rows, conv_len, n_seqs, rows->nb[1], 0);
        }
        const int n_snap = (spec && n_seqs == 1) ? (int) (n_seq_tokens - 1) : 0;
        ggml_tensor * conv_packed = ggml_kda_conv_1(ctx0, conv_st_2d, qkv_raw, conv_kernel, n_snap);
        const int64_t n_tok_all = n_seq_tokens * n_seqs;
        conv_qkv_mix = ggml_view_2d(ctx0, conv_packed, conv_channels, n_tok_all, (size_t) conv_channels * es, 0);
        ggml_tensor * new_conv_st = ggml_view_2d(ctx0, conv_packed, conv_len, n_seqs,
                (size_t) conv_len * es, (size_t) conv_channels * (size_t) n_tok_all * es);
        store_rs_part(inp, conv_states_all, new_conv_st, 0, conv_len);
        if (n_snap > 0) {
            const size_t snap_base_off = (size_t) (conv_channels * n_tok_all + conv_len * n_seqs) * es;
            for (int64_t t = 0; t < n_snap; ++t) {
                ggml_tensor * snap_t = ggml_view_1d(ctx0, conv_packed, conv_len, snap_base_off + (size_t) t * (size_t) conv_len * es);
                store_snapshot_part(conv_states_all, srow0 + t, snap_t, 0, hparams.n_embd_r());
            }
        }
    } else {
        GGML_ASSERT(rows != nullptr);
        // the GDN conv state is the front of the row
        ggml_tensor * conv_states_v = ggml_view_3d(ctx0, rows, conv_kernel_size - 1, conv_channels, n_seqs,
                ggml_row_size(rows->type, conv_kernel_size - 1), rows->nb[1], 0);
        ggml_tensor * conv_states = ggml_is_contiguous(conv_states_v) ? conv_states_v : ggml_cont(ctx0, conv_states_v);
        ggml_tensor * conv_input = ggml_concat(ctx0, conv_states, ggml_permute(ctx0, qkv_mixed, 1, 0, 2, 3), 0);
        cb(conv_input, "conv_input", il);

        ggml_tensor * last_conv_states = ggml_view_3d(ctx0, conv_input, conv_kernel_size - 1, conv_channels, n_seqs, conv_input->nb[1],
                conv_input->nb[2], (conv_input->ne[0] - (conv_kernel_size - 1))*ggml_element_size(conv_input));
        store_rs_part(inp, conv_states_all, ggml_reshape_2d(ctx0, ggml_cont(ctx0, last_conv_states), conv_len, n_seqs), 0, conv_len);
        if (spec) {
            // the conv state after token t = the last (K - 1) columns of [state | tokens 0..t]: columns t + 1 .. t + K - 1 of conv_input
            const uint32_t kv_head_s = mctx_cur->get_head();
            for (int64_t s = 0; s < n_seqs; ++s) {
                const int64_t srow_s = mctx_cur->get_spec_row_base_for_cell(kv_head_s + (uint32_t) s);
                if (srow_s < 0) {
                    continue;
                }
                for (int64_t t = 0; t + 1 < n_seq_tokens; ++t) {
                    ggml_tensor * after = ggml_view_2d(ctx0, conv_input, conv_kernel_size - 1, conv_channels, conv_input->nb[1],
                            (size_t) (t + 1)*ggml_element_size(conv_input) + (size_t) s*conv_input->nb[2]);
                    store_snapshot_part(conv_states_all, srow_s + t, after, 0, hparams.n_embd_r());
                }
            }
        }
        conv_qkv_mix = ggml_silu(ctx0, ggml_ssm_conv(ctx0, conv_input, conv_kernel));
    }

    const int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);
    ggml_tensor * state = nullptr;
    if (!cparams.gradient_checkpointing && inp->direct_head && n_seqs == 1 &&
        ssm_states_all->type == GGML_TYPE_F32 && n_seq_tokens == 1) {
        // Steady-state single-token view directly into cache_s_l[head]: eliminates 30 x 2.1 MB GET_ROWS copy/token.
        const size_t es = sizeof(float);
        state = ggml_view_4d(ctx0, ssm_states_all,
                head_v_dim, head_v_dim * num_v_heads, 1, 1,
                head_v_dim * es,
                (size_t) hparams.n_embd_s() * es,
                (size_t) hparams.n_embd_s() * es,
                (size_t) mctx_cur->get_head() * (size_t) hparams.n_embd_s() * es);
    } else {
        state = build_rs_spec(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
        state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim*num_v_heads, 1, n_seqs);
    }
    if (q4x_test_ms_red() == 1 && n_seqs > 1) {
        state = q4x_red_first_seq(ctx0, state);
    }

    ggml_backend_dev_t layer_dev = model.dev_layer(il);
    const char * dev_name = layer_dev != nullptr ? ggml_backend_dev_name(layer_dev) : nullptr;
    const bool dev_is_metal = dev_name != nullptr && strncmp(dev_name, "Metal", 5) == 0;
    const bool dev_is_gpu_small_kda = dev_name != nullptr &&
            (strncmp(dev_name, "Vulkan", 6) == 0 || strncmp(dev_name, "ROCm", 4) == 0 || strncmp(dev_name, "CUDA", 4) == 0) &&
            n_seq_tokens <= 16;
    const bool kda_common_ok = gdn_fused_l && !cparams.kv_grad_passthrough &&
            head_k_dim == head_v_dim && conv_qkv_mix->type == GGML_TYPE_F32 &&
            gate->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(state) && ggml_is_contiguous(gate) && ggml_is_contiguous(beta);
    const bool spec_kda_fused    = spec && n_seqs == 1 && kda_common_ok;
    const bool prefill_kda_fused = !spec && n_seq_tokens > 1 && head_k_dim == 128 &&
            (dev_is_metal || dev_is_gpu_small_kda) && kda_common_ok;
    const bool use_strided_qkv   = spec_kda_fused || prefill_kda_fused || (!spec && n_seq_tokens == 1 && kda_common_ok);

    ggml_tensor * q_conv = nullptr;
    ggml_tensor * k_conv = nullptr;
    ggml_tensor * v_conv = nullptr;
    if (use_strided_qkv) {
        // Direct strided 4D views into conv_qkv_mix [conv_channels, T*B] -> zero ggml_cont copies!
        const size_t es = ggml_element_size(conv_qkv_mix);
        q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                head_k_dim * es, nb1_qkv, nb1_qkv * n_seq_tokens, 0);
        k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
                head_k_dim * es, nb1_qkv, nb1_qkv * n_seq_tokens, head_k_dim * num_k_heads * es);
        v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                head_v_dim * es, nb1_qkv, nb1_qkv * n_seq_tokens, 2 * head_k_dim * num_k_heads * es);
    } else {
        q_conv = ggml_view_2d(ctx0, conv_qkv_mix, head_k_dim*num_k_heads, n_seq_tokens*n_seqs, nb1_qkv, 0);
        k_conv = ggml_view_2d(ctx0, conv_qkv_mix, head_k_dim*num_k_heads, n_seq_tokens*n_seqs, nb1_qkv,
                head_k_dim*num_k_heads*ggml_element_size(conv_qkv_mix));
        v_conv = ggml_view_2d(ctx0, conv_qkv_mix, head_v_dim*num_v_heads, n_seq_tokens*n_seqs, nb1_qkv,
                2*head_k_dim*num_k_heads*ggml_element_size(conv_qkv_mix));
        q_conv = ggml_is_contiguous(q_conv)
            ? ggml_reshape_4d(ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs)
            : ggml_cont_4d   (ctx0, q_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_is_contiguous(k_conv)
            ? ggml_reshape_4d(ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs)
            : ggml_cont_4d   (ctx0, k_conv, head_k_dim, num_k_heads, n_seq_tokens, n_seqs);
        v_conv = ggml_is_contiguous(v_conv)
            ? ggml_reshape_4d(ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs)
            : ggml_cont_4d   (ctx0, v_conv, head_v_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    // V heads are in tiled order (converter), so a tiled repeat of q/k gives the reference's repeat_interleave.
    // The fused ggml_kda_step natively handles GQA (H % H_k == 0) via h % H_k, avoiding 2 repeat ops/layer.
    if (num_k_heads != num_v_heads && !(n_seq_tokens == 1 || spec || prefill_kda_fused)) {
        GGML_ASSERT(num_v_heads % num_k_heads == 0);
        q_conv = ggml_repeat_4d(ctx0, q_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
        k_conv = ggml_repeat_4d(ctx0, k_conv, head_k_dim, num_v_heads, n_seq_tokens, n_seqs);
    }

    std::pair<ggml_tensor *, ggml_tensor *> attn_out;
    if (spec_kda_fused) {
        // Multi-token fused KDA step: reads state once from DRAM, evolves in registers across all T tokens,
        // writes contiguous [S_v, H_v, T] output and contiguous [T-1] snapshots + final state in 1 launch.
        ggml_tensor * s4    = ggml_reshape_4d(ctx0, state, head_v_dim, head_k_dim, num_v_heads, n_seqs);
        ggml_tensor * g4    = ggml_reshape_4d(ctx0, gate,  1, num_v_heads, n_seq_tokens, n_seqs);
        ggml_tensor * beta4 = ggml_reshape_4d(ctx0, beta,  num_v_heads, 1, n_seq_tokens, n_seqs);
        ggml_tensor * packed = ggml_kda_step(ctx0, s4, q_conv, k_conv, v_conv, g4, beta4,
                hparams.f_norm_rms_eps, 1.0f / sqrtf((float) head_v_dim));
        const size_t es = sizeof(float);
        const int64_t out_elems   = head_v_dim * num_v_heads * n_seq_tokens;
        const int64_t state_elems = (int64_t) hparams.n_embd_s();
        ggml_tensor * out_all = ggml_view_3d(ctx0, packed, head_v_dim, num_v_heads, n_seq_tokens,
                head_v_dim * es, head_v_dim * num_v_heads * es, 0);
        if (n_seq_tokens > 1) {
            // Bulk copy all T-1 snapshots in one contiguous copy instead of T-1 separate copies.
            ggml_tensor * snaps = ggml_view_1d(ctx0, packed, (n_seq_tokens - 1) * state_elems, out_elems * es);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, snaps,
                ggml_view_1d(ctx0, ssm_states_all, (n_seq_tokens - 1) * state_elems, (size_t) srow0 * state_elems * es)));
        }
        ggml_tensor * st_final = ggml_view_1d(ctx0, packed, state_elems,
                (size_t) (out_elems + (n_seq_tokens - 1) * state_elems) * es);
        attn_out = { out_all, st_final };
    } else if (spec) {
        // token by token (the one-token delta rule, as single-token decode): the state after every token but the last goes to each cell's snapshot slab
        const uint32_t kv_head_s = mctx_cur->get_head();
        ggml_tensor * st = state;
        ggml_tensor * out_all = nullptr;
        for (int64_t t = 0; t < n_seq_tokens; ++t) {
            auto make_cont = [&](ggml_tensor * v) {
                return ggml_is_contiguous(v) ? v : ggml_cont(ctx0, v);
            };
            auto tok4 = [&](ggml_tensor * x) {   // [a, b, T, n_seqs] -> [a, b, 1, n_seqs], token t
                return make_cont(ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], 1, x->ne[3], x->nb[1], x->nb[2], x->nb[3], t*x->nb[2]));
            };
            auto gate_t = make_cont(ggml_view_3d(ctx0, gate, gate->ne[0], 1, gate->ne[2], gate->nb[1], gate->nb[2], t*gate->nb[1]));   // [H, T, n_seqs] -> [H, 1, n_seqs]
            auto beta_t = make_cont(ggml_view_4d(ctx0, beta, beta->ne[0], 1, 1, beta->ne[3], beta->nb[1], beta->nb[2], beta->nb[3], t*beta->nb[2]));
            auto r = build_delta_net_autoregressive(tok4(q_conv), tok4(k_conv), tok4(v_conv), gate_t, beta_t, st, il);
            ggml_tensor * o_t = (n_seqs == 1)
                ? ggml_reshape_3d(ctx0, make_cont(r.first), head_v_dim, num_v_heads, 1)
                : ggml_reshape_4d(ctx0, make_cont(r.first), head_v_dim, num_v_heads, 1, n_seqs);
            out_all = out_all ? ggml_concat(ctx0, out_all, o_t, 2) : o_t;
            st = r.second;
            if (t + 1 < n_seq_tokens) {
                if (n_seqs == 1) {
                    store_snapshot_part(ssm_states_all, srow0 + t, st, 0, hparams.n_embd_s());
                } else {
                    ggml_tensor * st_cont = make_cont(st);
                    const int64_t n_s = hparams.n_embd_s();
                    const size_t  es  = ggml_element_size(st_cont);
                    for (int64_t s = 0; s < n_seqs; ++s) {
                        const int64_t srow_s = mctx_cur->get_spec_row_base_for_cell(kv_head_s + (uint32_t) s);
                        if (srow_s < 0) {
                            continue;
                        }
                        ggml_tensor * st_s = ggml_view_1d(ctx0, st_cont, n_s, (size_t) s * (size_t) n_s * es);
                        store_snapshot_part(ssm_states_all, srow_s + t, st_s, 0, n_s);
                    }
                }
            }
        }
        attn_out = { out_all, st };
    } else {
        if (n_seq_tokens == 1) {
            attn_out = build_delta_net_autoregressive(q_conv, k_conv, v_conv, gate, beta, state, il);
        } else if (prefill_kda_fused) {
            ggml_tensor * s4     = ggml_reshape_4d(ctx0, state, head_v_dim, head_k_dim, num_v_heads, n_seqs);
            ggml_tensor * g4     = ggml_reshape_4d(ctx0, gate,  1, num_v_heads, n_seq_tokens, n_seqs);
            ggml_tensor * beta4  = ggml_reshape_4d(ctx0, beta,  num_v_heads, 1, n_seq_tokens, n_seqs);
            ggml_tensor * packed = ggml_kda_step_last_state(ctx0, s4, q_conv, k_conv, v_conv, g4, beta4,
                    hparams.f_norm_rms_eps, 1.0f / sqrtf((float) head_v_dim));
            const size_t  es        = sizeof(float);
            const int64_t out_elems = head_v_dim * num_v_heads * n_seq_tokens * n_seqs;
            ggml_tensor * out_all   = ggml_view_4d(ctx0, packed, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                    head_v_dim * es, head_v_dim * num_v_heads * es, head_v_dim * num_v_heads * n_seq_tokens * es, 0);
            ggml_tensor * st_final  = ggml_view_4d(ctx0, packed, head_v_dim, head_k_dim, num_v_heads, n_seqs,
                    head_v_dim * es, head_v_dim * head_k_dim * es, head_v_dim * head_k_dim * num_v_heads * es,
                    (size_t) out_elems * es);
            attn_out = { out_all, st_final };
        } else {
            attn_out = build_delta_net_chunking(q_conv, k_conv, v_conv, gate, beta, state, causal_mask, identity, diag_mask, il);
        }
    }
    ggml_tensor * output    = attn_out.first;
    ggml_tensor * new_state = attn_out.second;

    const auto kv_head = mctx_cur->get_head();
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, new_state, ggml_view_1d(ctx0, ssm_states_all, hparams.n_embd_s()*n_seqs,
            kv_head*hparams.n_embd_s()*ggml_element_size(ssm_states_all))));

    // RMSNorm (plain gamma) gated by sigmoid(z): the one numerical difference from Qwen3.5's GDN
    ggml_tensor * o2 = ggml_reshape_2d(ctx0, output, head_v_dim, num_v_heads*n_seq_tokens*n_seqs);
    ggml_tensor * z2 = ggml_reshape_2d(ctx0, z, head_v_dim, num_v_heads*n_seq_tokens*n_seqs);
    ggml_build_forward_expand(gf, z2);
    ggml_tensor * on = ggml_mul(ctx0, build_norm(o2, layer.ssm_norm, nullptr, LLM_NORM_RMS, il), ggml_sigmoid(ctx0, z2));

    cur = build_lora_mm(layer.ssm_out, ggml_reshape_3d(ctx0, on, head_v_dim*num_v_heads, n_seq_tokens, n_seqs));
    cb(cur, "linear_attn_out", il);
    return ggml_is_contiguous(cur)
        ? ggml_reshape_2d(ctx0, cur, n_embd, n_seq_tokens*n_seqs)
        : ggml_cont_2d(ctx0, cur, n_embd, n_seq_tokens*n_seqs);
}

// ---------------------------------------------------------------------------------------------------------------------
// n-gram embedding layer (transformers Qwen4ExpTextPLELayer)

ggml_tensor * llm_build_qwen4exp::build_ple(llm_graph_input_rs * inp, ggml_tensor * rows, llm_graph_input_attn_kv * inp_attn,
                                            ggml_tensor * R, ggml_tensor * pre_emb, int il) {
    const auto & layer = model.layers[il];
    const int64_t hc      = hparams.hc_mult;
    const int64_t hc_dim  = hc*n_embd;
    const int64_t n_heads = hparams.q4x_ple_n_heads;

    // the n-gram rows: under TP only rank 0 holds the table (26.8 GiB at UD-Q4_K_XL) and hashes; it broadcasts the gathered rows
    // [n_heads * head_dim = n_embd, T], everything after them is replicated arithmetic on every rank
    ggml_tensor * emb = pre_emb;
    if (!emb && (!tp || tp->rank == 0)) {
        auto pi = std::make_unique<llm_graph_input_q4x_ple>(hparams, inp_attn->mctx);
        pi->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads*n_tokens);
        pi->n_tokens_saved = n_tokens;
        ggml_set_input(pi->rows);
        ggml_tensor * idx = pi->rows;
        res->add_input(std::move(pi));

        // gather, then flatten the heads (head-major per token, as the reference's flatten(-2))
        ggml_tensor * ple_rows = ggml_get_rows(ctx0, model.tok_embd_per_layer, idx);
        if (model.tok_embd_per_layer && model.tok_embd_per_layer->buffer &&
                ggml_backend_buffer_is_host(model.tok_embd_per_layer->buffer) &&
                sched && backend_cpu) {
            // Pin host-offloaded per_layer_token_embd gather to CPU so ggml_backend_sched copies only the
            // tiny gathered [n_embd, n_tokens] rows instead of staging the multi-GB table in GPU compute VRAM.
            ggml_backend_sched_set_tensor_backend(sched, ple_rows, backend_cpu);
        }
        emb = ggml_reshape_2d(ctx0, ple_rows, hparams.q4x_ple_head_dim*n_heads, n_tokens);
    }
    if (tp) {
        GGML_ASSERT((int64_t) hparams.q4x_ple_head_dim*n_heads == n_embd);
        // the broadcast must stay behind every earlier collective (the GPU all-reduce helper thread serves them asynchronously): a one-element
        // copy of the residual after the previous layer's last all-reduce is the dependency (a 4-byte device-to-host copy, once per ubatch)
        ggml_tensor * after = ggml_cont(ctx0, ggml_view_1d(ctx0, R, 1, 0));
        emb = tp_embed_broadcast(ctx0, emb, n_embd, n_tokens, tp, il, after);
    }
    cb(emb, "ple_embd", il);

    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * w2d = ggml_reshape_2d(ctx0, w, n_embd, hc);
        ggml_build_forward_expand(gf, w2d);
        ggml_tensor * t = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens), hparams.f_norm_rms_eps);
        return ggml_mul(ctx0, t, w2d);
    };

    ggml_tensor * key   = grouped_norm(build_lora_mm(layer.q4x_ple_key, emb), layer.q4x_ple_norm_key);
    ggml_tensor * value = build_lora_mm(layer.q4x_ple_value, emb);
    ggml_tensor * query = grouped_norm(ggml_cont(ctx0, R), layer.q4x_ple_norm_query);

    // per stream: s = <key, query> / sqrt(n_embd); gate = sigmoid(sign(s) * sqrt(max(|s|, 1e-6)))
    ggml_tensor * s = ggml_scale(ctx0, ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query)), 1.0f/sqrtf((float) n_embd)); // [1, hc, T]
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    ggml_tensor * gated = ggml_mul(ctx0, ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1), gate);
    cb(gated, "ple_gated_value", il);
    ggml_tensor * normed = ggml_reshape_2d(ctx0, grouped_norm(ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens), layer.q4x_ple_norm_conv), hc_dim, n_tokens);

    // depthwise causal conv, kernel K, dilation = n-gram size, over [history | this ubatch]:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K - 1 - k) * dil]
    const int64_t K    = hparams.q4x_ple_conv_kernel;
    const int64_t dil  = hparams.q4x_ple_ngram;
    const int64_t hist = (K - 1)*dil;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;
    GGML_ASSERT(ubatch.equal_seqs() && n_seqs*n_seq_tokens == n_tokens);

    // the history lives behind the GDN conv state in this layer's recurrent row: [hist (time), hc_dim, n_seqs]
    const int64_t col0 = (hparams.ssm_d_conv - 1)*(hparams.tp_q4x_gdn_d_inner() + 2*hparams.tp_q4x_gdn_k_heads()*hparams.ssm_d_state);
    GGML_ASSERT(col0 + hist*hc_dim == (int64_t) hparams.n_embd_r());
    ggml_tensor * state = ggml_cont(ctx0, ggml_view_3d(ctx0, rows, hist, hc_dim, n_seqs, ggml_row_size(rows->type, hist), rows->nb[1],
                                       ggml_row_size(rows->type, col0)));
    if (q4x_test_ms_red() == 4 && n_seqs > 1) {
        state = ggml_reshape_3d(ctx0, q4x_red_first_seq(ctx0, ggml_reshape_4d(ctx0, state, hist, hc_dim, 1, n_seqs)), hist, hc_dim, n_seqs);
    }
    ggml_tensor * x_t = ggml_transpose(ctx0, ggml_reshape_3d(ctx0, normed, hc_dim, n_seq_tokens, n_seqs));               // [n_seq_tokens, hc_dim, n_seqs]
    ggml_tensor * padded = ggml_concat(ctx0, state, x_t, 0);                                                           // [hist + n_seq_tokens, hc_dim, n_seqs]
    ggml_tensor * tail = ggml_view_3d(ctx0, padded, hist, hc_dim, n_seqs, padded->nb[1], padded->nb[2],
                                      ggml_row_size(padded->type, padded->ne[0] - hist));
    store_rs_part(inp, inp->mctx->get_r_l(il), ggml_reshape_2d(ctx0, ggml_cont(ctx0, tail), hist*hc_dim, n_seqs), col0, hist*hc_dim);
    if (const int64_t srow0 = spec_row0(inp); srow0 >= 0 && n_seq_tokens >= 2) {
        // the history after token t = the last `hist` columns of [history | tokens 0..t]: columns t + 1 .. t + hist of padded
        const uint32_t kv_head_p = inp->mctx->get_head();
        for (int64_t s = 0; s < n_seqs; ++s) {
            const int64_t srow_s = inp->mctx->get_spec_row_base_for_cell(kv_head_p + (uint32_t) s);
            if (srow_s < 0) {
                continue;
            }
            for (int64_t t = 0; t + 1 < n_seq_tokens; ++t) {
                ggml_tensor * after = ggml_view_2d(ctx0, padded, hist, hc_dim, padded->nb[1],
                        ggml_row_size(padded->type, t + 1) + (size_t) s * padded->nb[2]);
                store_snapshot_part(inp->mctx->get_r_l(il), srow_s + t, after, col0, hparams.n_embd_r());
            }
        }
    }

    ggml_tensor * ple_w_f32 = layer.q4x_ple_conv1d->type == GGML_TYPE_F32
        ? layer.q4x_ple_conv1d
        : ggml_cast(ctx0, layer.q4x_ple_conv1d, GGML_TYPE_F32);
    ggml_tensor * conv = nullptr;
    for (int64_t k = 0; k < K; ++k) {
        const int64_t start = hist - (K - 1 - k)*dil;
        ggml_tensor * sh = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_view_3d(ctx0, padded, n_seq_tokens, hc_dim, n_seqs,
                padded->nb[1], padded->nb[2], ggml_row_size(padded->type, start))));                                   // [hc_dim, n_seq_tokens, n_seqs]
        ggml_tensor * wk = ggml_cont(ctx0, ggml_view_2d(ctx0, ple_w_f32, 1, hc_dim, ple_w_f32->nb[1],
                k*ple_w_f32->nb[0]));
        wk = ggml_reshape_1d(ctx0, wk, hc_dim);
        ggml_tensor * term = ggml_mul(ctx0, sh, wk);
        conv = conv ? ggml_add(ctx0, conv, term) : term;
    }
    conv = ggml_reshape_3d(ctx0, ggml_silu(ctx0, conv), n_embd, hc, n_tokens);
    cb(conv, "ple_conv_out", il);

    return ggml_add(ctx0, R, ggml_add(ctx0, gated, conv));
}

// ---------------------------------------------------------------------------------------------------------------------

ggml_tensor * llm_build_qwen4exp::build_layer_ffn(ggml_tensor * cur, const int il) {
    const auto & layer = model.layers[il];
    ggml_tensor * moe_out = build_moe_ffn(cur, layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
            nullptr, n_expert, n_expert_used, LLM_FFN_SILU, true, false, 0.0, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il);
    cb(moe_out, "ffn_moe_out", il);
    ggml_build_forward_expand(gf, moe_out);

    ggml_tensor * shexp = build_ffn(cur, layer.ffn_up_shexp, NULL, NULL, layer.ffn_gate_shexp, NULL, NULL, layer.ffn_down_shexp,
            NULL, NULL, NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    ggml_tensor * sgate = ggml_sigmoid(ctx0, build_lora_mm(layer.ffn_gate_inp_shexp, cur));
    return ggml_add(ctx0, moe_out, ggml_mul(ctx0, shexp, sgate));
}

// ---------------------------------------------------------------------------------------------------------------------
// the delta rule, copied from models/qwen35moe.cpp (chunked prefill form and the one-token decode form)

// the reference's l2norm (transformers `l2norm`, used on the delta net's q and k) is x * rsqrt(sum(x^2) + eps); ggml_l2_norm is x / max(sqrt(sum(x^2)), eps).
// The two differ by 0.5 * eps / sum(x^2): invisible for unit-sized vectors but 1e-4..1e-3 at the first token positions of the real model, where the causal conv
// has one live tap and q / k are small (measured on Qwen4-35B-A3B layer 0). rms_norm(x, eps / n) / sqrt(n)
// is exactly the reference form: x / sqrt((sum(x^2) + eps) / n) / sqrt(n). `scale` is folded into the same multiply.
static ggml_tensor * q4x_l2_norm(ggml_context * ctx0, ggml_tensor * x, float eps, float scale = 1.0f) {
    const float n = (float) x->ne[0];
    return ggml_scale(ctx0, ggml_rms_norm(ctx0, x, eps/n), scale/sqrtf(n));
}

static ggml_tensor * q4x_get_slice_2d(ggml_context * ctx0, ggml_tensor * t, int64_t c) {
    return ggml_view_4d(ctx0, t, t->ne[0], t->ne[1], 1, t->ne[3], t->nb[1], t->nb[2], t->nb[3], t->nb[2]*c);
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_qwen4exp::build_delta_net_chunking(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
        ggml_tensor * g, ggml_tensor * beta, ggml_tensor * state, ggml_tensor * causal_mask, ggml_tensor * identity,
        ggml_tensor * diag_mask, int il) {
    const int64_t S_k = q->ne[0], H_k = q->ne[1], n_tokens = q->ne[2], n_seqs = q->ne[3];
    const int64_t S_v = v->ne[0], H_v = v->ne[1];
    GGML_ASSERT(H_k == H_v);

    q = q4x_l2_norm(ctx0, q, hparams.f_norm_rms_eps, 1.0f/sqrtf(S_v));
    k = q4x_l2_norm(ctx0, k, hparams.f_norm_rms_eps);
    beta = ggml_sigmoid(ctx0, beta);

    q = ggml_cont_4d(ctx0, ggml_permute(ctx0, q, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    k = ggml_cont_4d(ctx0, ggml_permute(ctx0, k, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    v = ggml_cont_4d(ctx0, ggml_permute(ctx0, v, 0, 2, 1, 3), S_v, n_tokens, H_v, n_seqs);
    g = ggml_cont_4d(ctx0, ggml_permute(ctx0, g, 2, 0, 3, 1), n_tokens, 1, H_k, n_seqs);
    beta  = ggml_cont(ctx0, ggml_permute(ctx0, beta, 2, 0, 1, 3));
    state = ggml_reshape_4d(ctx0, state, S_v, S_v, H_v, n_seqs);

    const int64_t chunk_size = CHUNK_SIZE;
    const int64_t pad = (chunk_size - n_tokens % chunk_size) % chunk_size;
    const int64_t n_chunks = (n_tokens + pad)/chunk_size;

    q = ggml_pad(ctx0, q, 0, pad, 0, 0);
    k = ggml_pad(ctx0, k, 0, pad, 0, 0);
    v = ggml_pad(ctx0, v, 0, pad, 0, 0);
    g = ggml_pad(ctx0, g, pad, 0, 0, 0);
    beta = ggml_pad(ctx0, beta, 0, pad, 0, 0);

    ggml_tensor * v_beta = ggml_mul(ctx0, v, beta);
    ggml_tensor * k_beta = ggml_mul(ctx0, k, beta);

    q      = ggml_reshape_4d(ctx0, q,      S_k, chunk_size, n_chunks, H_k*n_seqs);
    k      = ggml_reshape_4d(ctx0, k,      S_k, chunk_size, n_chunks, H_k*n_seqs);
    k_beta = ggml_reshape_4d(ctx0, k_beta, S_k, chunk_size, n_chunks, H_k*n_seqs);
    v      = ggml_reshape_4d(ctx0, v,      S_v, chunk_size, n_chunks, H_v*n_seqs);
    v_beta = ggml_reshape_4d(ctx0, v_beta, S_v, chunk_size, n_chunks, H_v*n_seqs);
    g      = ggml_reshape_4d(ctx0, g, chunk_size, 1, n_chunks, H_k*n_seqs);
    beta   = ggml_reshape_4d(ctx0, beta, 1, chunk_size, n_chunks, H_k*n_seqs);

    ggml_tensor * g_cumsum = ggml_cumsum(ctx0, g);
    cb(g_cumsum, "gdn_cumsum", il);
    ggml_tensor * gcs_j = ggml_reshape_4d(ctx0, g_cumsum, 1, chunk_size, n_chunks, H_v*n_seqs);
    ggml_tensor * decay_mask = ggml_sub(ctx0, ggml_repeat_4d(ctx0, gcs_j, chunk_size, chunk_size, n_chunks, H_v*n_seqs), g_cumsum);
    decay_mask = ggml_mul(ctx0, ggml_exp(ctx0, ggml_mul(ctx0, decay_mask, diag_mask)), diag_mask);

    ggml_tensor * kmulkbeta = ggml_mul_mat(ctx0, k, k_beta);
    cb(kmulkbeta, "gdn_kk", il);
    ggml_tensor * attn = ggml_neg(ctx0, ggml_mul(ctx0, ggml_mul(ctx0, kmulkbeta, decay_mask), causal_mask));
    ggml_tensor * attn_lower = ggml_mul(ctx0, attn, causal_mask);
    ggml_tensor * lhs = ggml_sub(ctx0, ggml_repeat(ctx0, identity, attn_lower), attn_lower);
    attn = ggml_add(ctx0, ggml_mul(ctx0, ggml_solve_tri(ctx0, lhs, attn, true, true, false), causal_mask), identity);
    cb(attn, "gdn_attn", il);

    v = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, v_beta)), attn);
    ggml_tensor * gexp = ggml_exp(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, g_cumsum)));
    ggml_tensor * kbeta_gexp = ggml_mul(ctx0, k_beta, gexp);
    ggml_tensor * k_cumdecay = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul_mat(ctx0, attn, ggml_cont(ctx0, ggml_transpose(ctx0, kbeta_gexp)))));
    ggml_tensor * attn_kq = ggml_mul(ctx0, ggml_mul(ctx0, ggml_mul_mat(ctx0, k, q), decay_mask), diag_mask);
    cb(k_cumdecay, "gdn_kcum", il);
    cb(attn_kq, "gdn_attnkq", il);
    cb(v, "gdn_vtmp", il);

    ggml_tensor * g_last = ggml_cont(ctx0, ggml_view_4d(ctx0, g_cumsum, 1, 1, g_cumsum->ne[2], g_cumsum->ne[3],
            g_cumsum->nb[1], g_cumsum->nb[2], g_cumsum->nb[3], (g_cumsum->ne[0] - 1)*ggml_element_size(g_cumsum)));
    ggml_tensor * g_last_exp = ggml_exp(ctx0, g_last);
    ggml_tensor * g_diff_exp = ggml_exp(ctx0, ggml_neg(ctx0, ggml_sub(ctx0, g_cumsum, g_last)));
    ggml_tensor * key_gdiff = ggml_mul(ctx0, k, ggml_reshape_4d(ctx0, g_diff_exp, 1, chunk_size, n_chunks, g_diff_exp->ne[3]));
    ggml_tensor * key_gdiff_t = ggml_cont(ctx0, ggml_transpose(ctx0, key_gdiff));

    ggml_tensor * new_state = state;
    ggml_tensor * core_attn_out = nullptr;
    for (int64_t chunk = 0; chunk < n_chunks; chunk++) {
        ggml_tensor * q_chunk = q4x_get_slice_2d(ctx0, q, chunk);
        ggml_tensor * v_chunk = q4x_get_slice_2d(ctx0, v, chunk);
        ggml_tensor * gexp_chunk = q4x_get_slice_2d(ctx0, gexp, chunk);
        ggml_tensor * k_cumdecay_chunk = q4x_get_slice_2d(ctx0, k_cumdecay, chunk);
        ggml_tensor * attn_chunk = q4x_get_slice_2d(ctx0, attn_kq, chunk);

        ggml_tensor * state_t = ggml_cont_4d(ctx0, ggml_permute(ctx0, new_state, 1, 0, 2, 3), S_v, S_v, 1, H_v*n_seqs);
        ggml_tensor * v_prime = ggml_mul_mat(ctx0, state_t, k_cumdecay_chunk);
        ggml_tensor * v_new = ggml_sub(ctx0, ggml_repeat(ctx0, v_chunk, v_prime), v_prime);
        ggml_tensor * v_new_t = ggml_cont(ctx0, ggml_transpose(ctx0, v_new));
        ggml_tensor * attn_inter = ggml_mul_mat(ctx0, state_t, ggml_mul(ctx0, q_chunk, gexp_chunk));
        ggml_tensor * v_attn = ggml_mul_mat(ctx0, v_new_t, attn_chunk);
        ggml_tensor * out_chunk = ggml_add(ctx0, attn_inter, v_attn);
        cb(v_prime, chunk == 0 ? "gdn_vprime0" : "gdn_vprime1", il);
        cb(out_chunk, chunk == 0 ? "gdn_out0" : "gdn_out1", il);
        core_attn_out = core_attn_out == nullptr ? out_chunk : ggml_concat(ctx0, core_attn_out, out_chunk, 2);

        ggml_tensor * kgdmulvnew = ggml_mul_mat(ctx0, v_new_t, q4x_get_slice_2d(ctx0, key_gdiff_t, chunk));
        ggml_tensor * gexp_last_chunk = ggml_cont(ctx0, q4x_get_slice_2d(ctx0, g_last_exp, chunk));
        new_state = ggml_add(ctx0,
            ggml_mul(ctx0, new_state, ggml_reshape_4d(ctx0, gexp_last_chunk, gexp_last_chunk->ne[0], gexp_last_chunk->ne[1], H_v, n_seqs)),
            ggml_reshape_4d(ctx0, kgdmulvnew, kgdmulvnew->ne[0], kgdmulvnew->ne[1], H_v, n_seqs));
    }

    cb(new_state, "gdn_state", il);
    ggml_tensor * out = ggml_cont(ctx0, ggml_view_4d(ctx0, core_attn_out, S_v, n_tokens, H_v, n_seqs,
            ggml_row_size(core_attn_out->type, S_v), ggml_row_size(core_attn_out->type, S_v*chunk_size*n_chunks),
            ggml_row_size(core_attn_out->type, S_v*chunk_size*n_chunks*H_v), 0));
    out = ggml_cont(ctx0, ggml_permute(ctx0, out, 0, 2, 1, 3));
    return {out, new_state};
}

std::pair<ggml_tensor *, ggml_tensor *> llm_build_qwen4exp::build_delta_net_autoregressive(ggml_tensor * q, ggml_tensor * k,
        ggml_tensor * v, ggml_tensor * g, ggml_tensor * beta, ggml_tensor * state, int il) {
    const int64_t S_k = q->ne[0], H_k = q->ne[1], n_tokens = q->ne[2], n_seqs = q->ne[3];
    const int64_t S_v = v->ne[0], H_v = v->ne[1];
    GGML_ASSERT(n_tokens == 1 && H_k > 0 && H_v % H_k == 0);
    GGML_UNUSED(il);

    const bool gdn_fused = q4x_gdn_fused_enabled();
    if (gdn_fused && !cparams.kv_grad_passthrough && S_k == S_v &&
            q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
            g->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32 &&
            q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float) &&
            ggml_is_contiguous(state) && ggml_is_contiguous(g) && ggml_is_contiguous(beta)) {
        ggml_tensor * s4    = ggml_reshape_4d(ctx0, state, S_v, S_k, H_v, n_seqs);
        ggml_tensor * g4    = ggml_reshape_4d(ctx0, g,     1,   H_v, 1,   n_seqs);
        ggml_tensor * beta4 = ggml_reshape_4d(ctx0, beta,  H_v, 1,   1,   n_seqs);
        ggml_tensor * packed = ggml_kda_step(ctx0, s4, q, k, v, g4, beta4, hparams.f_norm_rms_eps, 1.0f / sqrtf((float) S_v));
        const size_t es = sizeof(float);
        ggml_tensor * out = ggml_view_4d(ctx0, packed, S_v, 1, H_v, n_seqs,
                S_v * es, S_v * es, S_v * H_v * es, 0);
        ggml_tensor * new_state = ggml_view_4d(ctx0, packed, S_v, S_k, H_v, n_seqs,
                S_v * es, S_v * S_k * es, S_v * S_k * H_v * es, S_v * H_v * n_seqs * es);
        return {out, new_state};
    }

    if (H_k != H_v) {
        q = ggml_repeat_4d(ctx0, q, S_k, H_v, n_tokens, n_seqs);
        k = ggml_repeat_4d(ctx0, k, S_k, H_v, n_tokens, n_seqs);
    }

    q = q4x_l2_norm(ctx0, q, hparams.f_norm_rms_eps, 1.0f/sqrtf(S_v));
    k = q4x_l2_norm(ctx0, k, hparams.f_norm_rms_eps);
    beta = ggml_sigmoid(ctx0, beta);

    state = ggml_reshape_4d(ctx0, state, S_v, S_v, H_v, n_seqs);
    ggml_tensor * g_t    = ggml_exp(ctx0, ggml_reshape_4d(ctx0, ggml_transpose(ctx0, g), 1, 1, H_v, n_seqs));
    ggml_tensor * beta_t = ggml_reshape_4d(ctx0, ggml_transpose(ctx0, beta), 1, 1, H_v, n_seqs);

    state = ggml_mul(ctx0, state, g_t);
    ggml_tensor * k_t = ggml_reshape_4d(ctx0, k, 1, S_v, H_v, n_seqs);
    ggml_tensor * kv_mem = ggml_transpose(ctx0, ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul(ctx0, state, k_t)))));
    ggml_tensor * delta = ggml_mul(ctx0, ggml_sub(ctx0, ggml_reshape_4d(ctx0, v, S_v, 1, H_v, n_seqs), kv_mem), beta_t);
    state = ggml_add(ctx0, state, ggml_mul(ctx0, ggml_repeat_4d(ctx0, k_t, S_v, S_v, H_v, n_seqs), delta));
    ggml_tensor * q_t = ggml_reshape_4d(ctx0, q, 1, S_v, H_v, n_seqs);
    ggml_tensor * out = ggml_transpose(ctx0, ggml_sum_rows(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, ggml_mul(ctx0, state, q_t)))));
    return {out, state};
}

// ---------------------------------------------------------------------------------------------------------------------
// NextN / MTP draft head (a model with hparams.nextn_only: blk.<n_layer-1>.nextn.* + one trunk-shaped block, dense attention)
//
//   e   = enorm(embed(t_{j+1}))                                   [n_embd]  copied to every one of the hc streams
//   h   = hnorm(h_j)  per stream (grouped RMS norm, gamma [hc * n_embd])   h_j = the target's wide residual at position j (before its head mixer)
//   R   = eh_proj([e | h])  per stream                            [n_embd, hc, T]   (eh_proj = [fc_embedding | fc_hidden], e first)
//   R  += GR_write(attn(GR_read(R)))     R += GR_write(MoE(GR_read(R)))      one trunk block, attention attends densely over the draft window
//   h'  = R (exported: the next chained draft step re-enters here)    logits = output(hc_head(R))
// Pooling the streams before eh_proj is wrong (upstream PR #27836: the acceptance collapses).
void llm_build_qwen4exp::build_mtp(const llama_model & model) {
    const int64_t hc     = hparams.hc_mult;
    const int64_t hc_dim = hc*n_embd;
    GGML_ASSERT(hparams.nextn_predict_layers == 1 && "qwen4exp MTP: exactly one NextN block is supported");
    GGML_ASSERT(ubatch.token && "qwen4exp MTP: token input required");
    const int il = (int) n_layer - 1;
    const auto & layer = model.layers[il];
    if (!layer.nextn.eh_proj || !layer.nextn.enorm || !layer.nextn.hnorm || !layer.nextn.hc_head_norm || !model.tok_embd || !model.output) {
        throw std::runtime_error("qwen4exp MTP head: the GGUF lacks the NextN tensors or token_embd / output (use the self-contained head file, not a 'shared-' one)");
    }
    int sections[4];
    std::copy(std::begin(hparams.rope_sections), std::begin(hparams.rope_sections) + 4, sections);

    ggml_tensor * tok = build_inp_embd(model.tok_embd);   // [n_embd, T]

    auto inp_h = std::make_unique<llm_graph_input_hidden>(cross);
    inp_h->hidden = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hc_dim, n_tokens);
    ggml_set_input(inp_h->hidden);
    ggml_set_name(inp_h->hidden, "mtp_hidden_inp");
    ggml_tensor * h_in = inp_h->hidden;
    res->add_input(std::move(inp_h));

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();
    auto * inp_attn = build_attn_inp_kv();

    // h: normalise each stream, then scale by the [hc * n_embd] gamma
    ggml_tensor * hnorm_2d = ggml_reshape_2d(ctx0, layer.nextn.hnorm, n_embd, hc);
    ggml_build_forward_expand(gf, hnorm_2d);
    ggml_tensor * hn = ggml_rms_norm(ctx0, ggml_reshape_3d(ctx0, h_in, n_embd, hc, n_tokens), hparams.f_norm_rms_eps);
    hn = ggml_mul(ctx0, hn, hnorm_2d);

    ggml_tensor * en = build_norm(tok, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    en = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, en, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);

    // TEST HOOKS (test-qwen4exp-mtp RED halves, never set in production): 1 = pool the streams before eh_proj, 2 = [h | e] instead of [e | h]
    static const int red = getenv("LLAMA_Q4X_TEST_MTP_RED") ? atoi(getenv("LLAMA_Q4X_TEST_MTP_RED")) : 0;
    if (red == 1) {
        ggml_tensor * mean = nullptr;
        for (int64_t c = 0; c < hc; ++c) {
            ggml_tensor * sl = ggml_view_2d(ctx0, hn, n_embd, n_tokens, hn->nb[2], c*hn->nb[1]);
            mean = mean ? ggml_add(ctx0, mean, sl) : ggml_cont(ctx0, sl);
        }
        hn = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, ggml_scale(ctx0, mean, 1.0f/(float) hc), n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    }
    ggml_tensor * R = build_lora_mm(layer.nextn.eh_proj, red == 2 ? ggml_concat(ctx0, hn, en, 0) : ggml_concat(ctx0, en, hn, 0));   // [n_embd, hc, T]
    cb(R, "mtp_eh_proj", il);

    ggml_tensor * inject = nullptr;
    ggml_tensor * cur = build_hc_mix(R, layer.q4x_hc_attn_norm, layer.q4x_hc_attn_down, layer.q4x_hc_attn_up, layer.q4x_hc_attn_inject, &inject, il);
    cur = build_layer_attn(inp_attn, cur, inp_pos, sections, il);

    if (inp_out_ids) {
        cur    = ggml_get_rows(ctx0, cur, inp_out_ids);
        inject = ggml_get_rows(ctx0, inject, inp_out_ids);
        R = ggml_reshape_2d(ctx0, R, hc_dim, R->ne[2]);
        R = ggml_get_rows(ctx0, R, inp_out_ids);
        R = ggml_reshape_3d(ctx0, R, n_embd, hc, R->ne[1]);
    }
    R = build_hc_combine(R, cur, inject, il);

    cur = build_hc_mix(R, layer.q4x_hc_ffn_norm, layer.q4x_hc_ffn_down, layer.q4x_hc_ffn_up, layer.q4x_hc_ffn_inject, &inject, il);
    cur = build_layer_ffn(cur, il);
    R = build_hc_combine(R, cur, inject, il);
    cb(R, "mtp_l_out", il);

    // the wide residual of the output rows, for the next chained step (a dedicated copy: the buffer must outlive the head mixer)
    ggml_tensor * wide = ggml_cont_2d(ctx0, R, hc_dim, R->ne[2]);
    cb(wide, "result_embd_raw", -1);
    res->t_embd_raw = wide;
    ggml_build_forward_expand(gf, wide);

    cur = build_hc_mix(R, layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up, nullptr, nullptr, -1);
    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
    ggml_build_forward_expand(gf, cur);
}
