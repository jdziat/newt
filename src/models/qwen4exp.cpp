#include "models.h"
#include "llama-cls-v2.h"
#include "llama-impl.h"

#include "../llama-kv-cache.h"
#include "../llama-memory-hybrid.h"
#include "../llama-memory-hybrid-idx.h"
#include "../llama-memory-recurrent.h"
#include "../llama-tp-ops.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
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
        // For a single-sequence speculative tree, walk parents[] instead of linear positions
        if (ubatch->n_seqs == 1 && mctx->get_spec_tree_n() == n_tokens) {
            std::vector<int32_t> rec_buf;
            const int32_t * tp = llm_resolve_recurrent_tree_parents(mctx->get_spec_tree_parents(), (int32_t) n_tokens, rec_buf);
            for (int64_t u = 1; u < n_tokens; ++u) {
                const int32_t p = tp[u];
                if (p < 0) {
                    continue;
                }
                for (int64_t j = 0; j + 1 < n_prev; ++j) {
                    prev[(size_t) u * n_prev + j] = prev[(size_t) p * n_prev + j + 1];
                }
                if (n_prev > 0) {
                    const int64_t ptok = ubatch->token ? ubatch->token[p] : std::max<int64_t>(q4x_embd_placeholder(hp, *ubatch, (uint32_t) p), -1);
                    prev[(size_t) u * n_prev + n_prev - 1] = ptok < 0 ? (int32_t) eos : (int32_t) ptok;
                }
            }
        }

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

// Speculative tree topology & index tables for graph_newt:
// - enforces graph rebuild when parent edges change (since GDN tree recurrence wires parent edges into the DAG)
// - uploads conv snapshot & PLE tap/snapshot gather indices on host
struct llm_graph_input_q4x_tree : public llm_graph_input_i {
    llm_graph_input_q4x_tree(std::vector<int32_t> parents, int32_t gdn_hist, int32_t ple_K, int32_t ple_dil) :
        saved_parents(std::move(parents)), gdn_hist(gdn_hist), ple_K(ple_K), ple_dil(ple_dil),
        ple_hist(ple_K > 0 ? (ple_K - 1) * ple_dil : 0) {}

    static int32_t anc_col(const std::vector<int32_t> & parents, int32_t hist, int32_t u, int32_t lag) {
        int32_t cur = u;
        int32_t rem = lag;
        while (rem > 0 && cur >= 0) {
            cur = parents[(size_t) cur];
            --rem;
        }
        if (cur >= 0) {
            return hist + cur;
        }
        return std::max<int32_t>(0, hist - 1 - rem);
    }

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        const int32_t T = (int32_t) saved_parents.size();
        if (parents_t && T > 0) {
            ggml_backend_tensor_set(parents_t, saved_parents.data(), 0, (size_t) T * sizeof(int32_t));
        }
        if (conv_snap_idx && gdn_hist > 0) {
            std::vector<int32_t> idx((size_t) gdn_hist * T);
            for (int32_t u = 0; u < T; ++u) {
                for (int32_t j = 0; j < gdn_hist; ++j) {
                    idx[(size_t) u * gdn_hist + j] = anc_col(saved_parents, gdn_hist, u, gdn_hist - 1 - j);
                }
            }
            ggml_backend_tensor_set(conv_snap_idx, idx.data(), 0, idx.size() * sizeof(int32_t));
        }
        if (ple_tap_idx && ple_K > 0 && ple_hist > 0) {
            std::vector<int32_t> idx((size_t) T * ple_K);
            for (int32_t k = 0; k < ple_K; ++k) {
                const int32_t lag = (ple_K - 1 - k) * ple_dil;
                for (int32_t u = 0; u < T; ++u) {
                    idx[(size_t) k * T + u] = anc_col(saved_parents, ple_hist, u, lag);
                }
            }
            ggml_backend_tensor_set(ple_tap_idx, idx.data(), 0, idx.size() * sizeof(int32_t));
        }
        if (ple_snap_idx && ple_hist > 0) {
            std::vector<int32_t> idx((size_t) ple_hist * T);
            for (int32_t u = 0; u < T; ++u) {
                for (int32_t j = 0; j < ple_hist; ++j) {
                    idx[(size_t) u * ple_hist + j] = anc_col(saved_parents, ple_hist, u, ple_hist - 1 - j);
                }
            }
            ggml_backend_tensor_set(ple_snap_idx, idx.data(), 0, idx.size() * sizeof(int32_t));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        const auto * h = dynamic_cast<const llama_memory_hybrid_context *>(params.mctx);
        const auto * r = h ? h->get_recr() : nullptr;
        if (!r || params.ubatch.n_seqs != 1) {
            return false;
        }
        const int32_t tn = r->get_spec_tree_n();
        if (tn != (int32_t) saved_parents.size() || tn != (int32_t) params.ubatch.n_seq_tokens) {
            return false;
        }
        std::vector<int32_t> cur_buf;
        const int32_t * cur_p = llm_resolve_recurrent_tree_parents(r->get_spec_tree_parents(), tn, cur_buf);
        if (dynamic_parents_ok) {
            saved_parents.assign(cur_p, cur_p + tn);
            return true;
        }
        return std::memcmp(saved_parents.data(), cur_p, (size_t) tn * sizeof(int32_t)) == 0;
    }

    std::vector<int32_t> saved_parents;
    int32_t gdn_hist = 0;
    int32_t ple_K    = 0;
    int32_t ple_dil  = 0;
    int32_t ple_hist = 0;
    bool    dynamic_parents_ok = false;
    bool    has_static_tree    = false;

    ggml_tensor * parents_t     = nullptr; // I32 [T]
    ggml_tensor * conv_snap_idx = nullptr; // I32 [gdn_hist * T]
    ggml_tensor * ple_tap_idx   = nullptr; // I32 [T * ple_K]
    ggml_tensor * ple_snap_idx  = nullptr; // I32 [ple_hist * T]
};

// ---------------------------------------------------------------------------------------------------------------------

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x);

llama_model_qwen4exp::graph_newt::graph_newt(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t hc = hparams.hc_mult;
    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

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

    if (ubatch.n_seqs == 1 && inp->get_recr()->mctx->get_spec_tree_n() > 0 &&
            inp->get_recr()->mctx->get_spec_tree_n() == (int32_t) ubatch.n_seq_tokens) {
        const int32_t tn = inp->get_recr()->mctx->get_spec_tree_n();
        std::vector<int32_t> rec_buf;
        const int32_t * rec_p = llm_resolve_recurrent_tree_parents(inp->get_recr()->mctx->get_spec_tree_parents(), tn, rec_buf);
        const int32_t gdn_h = (int32_t) hparams.ssm_d_conv - 1;
        const int32_t ple_k = hparams.q4x_ple_layer >= 0 ? (int32_t) hparams.q4x_ple_conv_kernel : 0;
        const int32_t ple_d = hparams.q4x_ple_layer >= 0 ? (int32_t) hparams.q4x_ple_ngram : 0;
        auto ti = std::make_unique<llm_graph_input_q4x_tree>(std::vector<int32_t>(rec_p, rec_p + tn), gdn_h, ple_k, ple_d);
        ti->parents_t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, tn);
        ggml_set_input(ti->parents_t);
        if (gdn_h > 0) {
            ti->conv_snap_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) gdn_h * tn);
            ggml_set_input(ti->conv_snap_idx);
        }
        if (ple_k > 0 && ti->ple_hist > 0) {
            ti->ple_tap_idx  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) tn * ple_k);
            ti->ple_snap_idx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t) ti->ple_hist * tn);
            ggml_set_input(ti->ple_tap_idx);
            ggml_set_input(ti->ple_snap_idx);
        }
        tree_inp = ti.get();
        res->add_input(std::move(ti));
    }

    ggml_tensor * causal_mask = nullptr;
    ggml_tensor * identity    = nullptr;
    ggml_tensor * diag_mask   = nullptr;
    if (n_tokens > 1) {
        causal_mask =
            ggml_tri(ctx0, ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, CHUNK_SIZE, CHUNK_SIZE), 1.0f), GGML_TRI_TYPE_LOWER);
        identity  = ggml_diag(ctx0, ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, CHUNK_SIZE), 1.0f));
        diag_mask = ggml_add(ctx0, causal_mask, identity);
        ggml_build_forward_expand(gf, causal_mask);
        ggml_build_forward_expand(gf, identity);
        ggml_build_forward_expand(gf, diag_mask);
    }

    // Hoist single-device PLE n-gram row gather before layer 0 so a host-resident per_layer_tok_embd
    // executes once at graph entry alongside tok_embd instead of splitting the GPU graph after layer 0.
    ggml_tensor * ple_pre_emb = nullptr;
    if (!tp && hparams.q4x_ple_layer >= 0 && hparams.q4x_ple_layer < n_layer && model.per_layer_tok_embd) {
        const int64_t n_heads = hparams.q4x_ple_n_heads;
        auto pi = std::make_unique<llm_graph_input_q4x_ple>(hparams, inp->get_attn()->mctx);
        pi->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads*n_tokens);
        pi->n_tokens_saved = n_tokens;
        ggml_set_input(pi->rows);
        ggml_tensor * idx = pi->rows;
        res->add_input(std::move(pi));

        ggml_tensor * ple_rows = ggml_get_rows(ctx0, model.per_layer_tok_embd, idx);
        if (model.per_layer_tok_embd->buffer &&
                ggml_backend_buffer_is_host(model.per_layer_tok_embd->buffer) &&
                sched && backend_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, ple_rows, backend_cpu);
        }
        if (model.per_layer_tok_embd_s) {
            ple_rows = ggml_scale(ctx0, ple_rows, model.per_layer_tok_embd_scale);
        }
        ple_pre_emb = ggml_reshape_2d(ctx0, ple_rows, hparams.q4x_ple_head_dim*n_heads, n_tokens);
        ggml_build_forward_expand(gf, ple_pre_emb);
    }

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * R = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(R, "hc_init", -1);

    const bool tap_final_norm = (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            if (cparams.embeddings_layer_inp_hc_gated && model.q4x_hc_head_norm && model.q4x_hc_head_down && model.q4x_hc_head_up) {
                res->t_layer_inp[il] = build_hc_mix(R, model.q4x_hc_head_norm, model.q4x_hc_head_down, model.q4x_hc_head_up,
                                                    nullptr, nullptr, -1);
            } else {
                res->t_layer_inp[il] = hc_stream_mean(ctx0, R);
            }
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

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
        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }
        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recurrent(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), rows, cur, causal_mask, identity, diag_mask, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), cur, inp_pos, sections, il);
        }
        if (tp && !tp->q4x.replicate_attn && test_skip_ar != 1) {
            // all-reduce #1: ssm_out / attn_output are row-parallel over this rank's heads, `cur` is a partial [n_embd, T]
            cur = tp_allreduce(ctx0, cur, tp, il, TP_SITE_ATTN);
        }

        if (il == n_layer - 1 && !tap_final_norm && inp_out_ids) {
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
        if (tap_final_norm && inp_out_ids) {
            wide = ggml_get_rows(ctx0, wide, inp_out_ids);
        }
        cb(wide, "result_embd_raw", -1);
        res->t_embd_raw = wide;
        ggml_build_forward_expand(gf, wide);
    }

    // the final mixer is the output norm
    ggml_tensor * cur = build_hc_mix(R, model.q4x_hc_head_norm, model.q4x_hc_head_down, model.q4x_hc_head_up, nullptr, nullptr, -1);
    if (tap_final_norm) {
        // Post-final-layer normalized hidden state ("input" of lm_head, lid == n_layer) across all n_tokens
        res->t_layer_inp[n_layer] = cur;
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
        if (inp_out_ids) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    const char * rep_out_env = std::getenv("LLAMA_TP_REPLICATE_OUTPUT");
    const bool   rep_out     = rep_out_env && rep_out_env[0] == '1';
    if (tp && tp->rank != 0 && (rep_out || !model.output || model.output->ne[1] == (int64_t) model.vocab.n_tokens())) {
        res->t_logits = nullptr;
    } else {
        cur = build_lora_mm(model.output, cur);
        if (tp && model.output->ne[1] < (int64_t) model.vocab.n_tokens()) {
            static const int32_t tp_topk_logits = []() {
                const char * v = std::getenv("LLAMA_TP_TOPK_LOGITS");
                return v ? std::atoi(v) : 0;
            }();
            if (tp_topk_logits > 0 && tp_topk_logits <= 32 && cur->ne[0] >= tp_topk_logits && cur->ne[1] >= 1) {
                ggml_tensor * top_ids  = ggml_top_k(ctx0, cur, tp_topk_logits);
                ggml_tensor * cur_rows = ggml_reshape_3d(ctx0, cur, 1, cur->ne[0], cur->ne[1]);
                ggml_tensor * top_vals = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, cur_rows, top_ids), tp_topk_logits, cur->ne[1]);
                cur = tp_allgather_topk_logits(ctx0, top_ids, top_vals, (int64_t) model.vocab.n_tokens(), tp);
            } else {
                cur = tp_allgather_logits(ctx0, cur, (int64_t) model.vocab.n_tokens(), tp);
            }
        }
        cb(cur, "result_output", -1);
        res->t_logits = cur;
        ggml_build_forward_expand(gf, cur);
    }
}

// Gated residual read (transformers Qwen4ExpTextGatedResidual): R [n_embd, hc, T] -> x [n_embd, T]; *inject = [hc, T] logits
ggml_tensor * llama_model_qwen4exp::graph_newt::build_hc_mix(ggml_tensor * R, ggml_tensor * w_norm, ggml_tensor * w_down, ggml_tensor * w_up,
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
ggml_tensor * llama_model_qwen4exp::graph_newt::build_hc_combine(ggml_tensor * R, ggml_tensor * y, ggml_tensor * inject, int il) {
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
ggml_tensor * llama_model_qwen4exp::graph_newt::build_rs_spec(llm_graph_input_rs * inp, ggml_tensor * states_all, int32_t state_size, int32_t n_seqs) {
    const auto * m = inp->mctx;
    ggml_tensor * rows = build_rs(states_all, inp->s_copy, inp->s_copy_main, state_size, n_seqs, m->get_n_rs(), m->get_head(),
                                  m->get_size() + m->get_n_spec(), m->get_rs_z(), nullptr, false, false);
    // The gather reads the persistent recurrent cache, which this same graph overwrites later in the forward (store_rs_part, the new SSM state). Gradient checkpointing recomputes
    // non-checkpoint nodes in the BACKWARD, after those writes, so a recomputed gather would read the NEW state instead of the one the forward used and every layer below it would get a
    // wrong gradient (tests/test-qwen4exp-ep-train.cpp ep_ckpt: 0.6 of the move off). Keep the gathered rows themselves (a checkpoint: not recomputed, kept alive for the backward).
    if (cparams.gradient_checkpointing) {
        ggml_set_checkpoint(rows);
    }
    return rows;
}

// the first row of the snapshot slab for the head cell when this ubatch has the speculative shape, else -1
int64_t llama_model_qwen4exp::graph_newt::spec_row0(llm_graph_input_rs * inp) const {
    return inp->mctx->spec_rows_active(ubatch)
        ? inp->mctx->get_spec_row_base_for_cell(inp->mctx->get_head())
        : -1;
}

// writes `part` ([len]) into columns [col0, col0 + len) of snapshot row `row` of the recurrent r rows (`states_all`)
void llama_model_qwen4exp::graph_newt::store_snapshot_part(ggml_tensor * states_all, int64_t row, ggml_tensor * part, int64_t col0, int64_t n_embd_row) {
    const size_t es = ggml_element_size(states_all);
    ggml_tensor * src = ggml_is_contiguous(part) ? part : ggml_cont(ctx0, part);
    ggml_build_forward_expand(gf, ggml_cpy(ctx0, src,
        ggml_view_1d(ctx0, states_all, ggml_nelements(part), (row*n_embd_row + col0)*es)));
}

void llama_model_qwen4exp::graph_newt::store_rs_part(llm_graph_input_rs * inp, ggml_tensor * states_all, ggml_tensor * part, int64_t col0, int64_t len) {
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
ggml_tensor * llama_model_qwen4exp::graph_newt::build_qsa_mask(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * k_raw,
                                                 ggml_tensor * inp_pos, int * sections, int il) {
    GGML_UNUSED(k_raw);
    const auto & layer = model.layers[il];
    const auto * mctx  = inp->mctx;

    const int64_t r        = hparams.q4x_ratio[il];
    const int64_t D        = hparams.indexer_head_dim;
    const int64_t H        = hparams.indexer_n_head;
    const int64_t n_kv     = mctx->get_n_kv();
    ggml_tensor * kq_mask_raw = inp->self_attn_mask.raw;
    const int64_t n_stream = kq_mask_raw->ne[3];
    const int64_t n_tps    = kq_mask_raw->ne[1];
    const int64_t n_blocks = (n_kv + r - 1)/r;
    GGML_ASSERT(n_tps*n_stream == n_tokens);
    GGML_ASSERT(kq_mask_raw->ne[0] == n_kv);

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
    const int64_t n_kv_attn = hparams.n_embd_head_k() * hparams.n_head_kv(il);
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
    ggml_tensor * base_mask = kq_mask_raw->type == GGML_TYPE_F32 ? kq_mask_raw : ggml_cast(ctx0, kq_mask_raw, GGML_TYPE_F32);
    ggml_tensor * mask = ggml_add(ctx0, mc, ggml_reshape_3d(ctx0, base_mask, n_kv, n_tps, n_stream));
    mask = ggml_reshape_4d(ctx0, mask, n_kv, n_tps, 1, n_stream);
    if (cparams.flash_attn) {
        mask = ggml_cast(ctx0, mask, GGML_TYPE_F16);
    }
    cb(mask, "qsa_mask", il);
    return mask;
}

ggml_tensor * llama_model_qwen4exp::graph_newt::build_layer_attn(llm_graph_input_attn_kv * inp, ggml_tensor * cur, ggml_tensor * inp_pos,
                                                   int * sections, int il) {
    const auto & layer = model.layers[il];
    const int64_t n_embd_head = hparams.n_embd_head_v();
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

    bool use_qsa_mask = qsa && mctx_cur->get_spec_tree_n() == 0;
    if (use_qsa_mask && !cparams.kv_grad_passthrough && inp->self_attn_mask.raw->ne[3] == 1) {
        const int64_t r        = hparams.q4x_ratio[il];
        const int64_t n_blocks = (mctx_cur->get_n_kv() + r - 1) / r;
        if (n_blocks <= (int64_t) hparams.q4x_idx_top_k / r) {
            // When every block fits within top_k, top_k selects all blocks so the QSA mask
            // reduces identically to the causal KV mask (k_raw is still cached above).
            use_qsa_mask = false;
        }
    }
    ggml_tensor * mask = use_qsa_mask ? build_qsa_mask(inp, cur, nullptr, inp_pos, sections, il) : inp->self_attn_mask.raw;
    // training: read K / V as a view of the write result, so attention has an edge back through SET_ROWS to the K / V projections (as llm_graph_context::build_attn);
    // without it the K and V LoRA of every full-attention layer receive exactly zero gradient. Inference keeps the plain cache view.
    ggml_tensor * k = mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il, cparams.kv_grad_passthrough ? v_written : nullptr);
    cur = build_attn_mha(Qcur, k, v, mask, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    cb(cur, "attn_pregate", il);

    cur = ggml_mul(ctx0, cur, ggml_sigmoid(ctx0, gate));
    cur = build_lora_mm(layer.wo, cur);
    cb(cur, "attn_output", il);
    return cur;
}

// ---------------------------------------------------------------------------------------------------------------------
// gated delta net (as llama's qwen35moe, with the sigmoid output gate and the conv state at the front of a wider row)

ggml_tensor * llama_model_qwen4exp::graph_newt::build_layer_attn_linear(llm_graph_input_rs * inp, ggml_tensor * rows, ggml_tensor * cur,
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
    const bool    is_tree          = tree_inp != nullptr && n_seqs == 1 && (int32_t) n_seq_tokens == (int32_t) tree_inp->saved_parents.size();
    const bool    spec             = srow0 >= 0 && n_seq_tokens >= 2;
    GGML_ASSERT((!is_tree || spec) && "qwen4exp: spec_tree requires n_spec_rollback >= tree_nodes");

    ggml_backend_dev_t layer_dev_conv = model.dev_layer(il);
    const char * dev_name_conv = layer_dev_conv != nullptr ? ggml_backend_dev_name(layer_dev_conv) : nullptr;
    const bool dev_long_kda_conv = dev_name_conv != nullptr &&
        (strncmp(dev_name_conv, "KILN", 4) == 0 || strncmp(dev_name_conv, "Vulkan", 6) == 0);
    const bool use_kda_conv_1 = !is_tree && gdn_fused_l && !cparams.kv_grad_passthrough &&
        (n_seq_tokens <= 16 || (!spec && dev_long_kda_conv && n_seq_tokens <= 4096)) && (!spec || n_seqs == 1) &&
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
            if (conv_len == (int64_t) hparams.n_embd_r()) {
                ggml_tensor * snaps = ggml_view_1d(ctx0, conv_packed, (int64_t) n_snap * conv_len, snap_base_off);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0, snaps,
                    ggml_view_1d(ctx0, conv_states_all, (int64_t) n_snap * conv_len,
                                 (size_t) srow0 * (size_t) hparams.n_embd_r() * es)));
            } else {
                for (int64_t t = 0; t < n_snap; ++t) {
                    ggml_tensor * snap_t = ggml_view_1d(ctx0, conv_packed, conv_len, snap_base_off + (size_t) t * (size_t) conv_len * es);
                    store_snapshot_part(conv_states_all, srow0 + t, snap_t, 0, hparams.n_embd_r());
                }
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
        if (is_tree) {
            // Tree conv snapshots: save post-node conv state for EVERY node u = 0..T-1 into srow0 + u
            ggml_tensor * conv_rows = ggml_cont(ctx0, ggml_transpose(ctx0,
                    ggml_reshape_2d(ctx0, conv_input, conv_input->ne[0], conv_channels))); // [conv_channels, hist + T]
            ggml_tensor * snap_rows = ggml_get_rows(ctx0, conv_rows, tree_inp->conv_snap_idx); // [conv_channels, hist * T]
            ggml_tensor * snap_3d   = ggml_reshape_3d(ctx0, snap_rows, conv_channels, conv_kernel_size - 1, n_seq_tokens);
            ggml_tensor * snap_cont = ggml_cont(ctx0, ggml_permute(ctx0, snap_3d, 1, 0, 2, 3)); // [hist, conv_channels, T]
            if (conv_len == (int64_t) hparams.n_embd_r()) {
                const size_t es_r = ggml_element_size(conv_states_all);
                ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                        ggml_reshape_1d(ctx0, snap_cont, conv_len * n_seq_tokens),
                        ggml_view_1d(ctx0, conv_states_all, conv_len * n_seq_tokens,
                                     (size_t) srow0 * (size_t) hparams.n_embd_r() * es_r)));
            } else {
                for (int64_t u = 0; u < n_seq_tokens; ++u) {
                    ggml_tensor * su = ggml_view_2d(ctx0, snap_cont, conv_kernel_size - 1, conv_channels,
                            snap_cont->nb[1], (size_t) u * snap_cont->nb[2]);
                    store_snapshot_part(conv_states_all, srow0 + u, su, 0, hparams.n_embd_r());
                }
            }
        } else if (spec) {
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
        ggml_tensor * conv_out_raw = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        if (is_tree) {
            ggml_set_tree_parents(conv_out_raw, tree_inp->saved_parents.data(), (int32_t) n_seq_tokens);
            inp->tree_conv_nodes.push_back({ conv_out_raw, 1 });
        }
        conv_qkv_mix = ggml_silu(ctx0, conv_out_raw);
    }

    const int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);
    ggml_tensor * state = nullptr;
    if (!cparams.gradient_checkpointing && inp->direct_head && n_seqs == 1 &&
        (ssm_states_all->type == GGML_TYPE_F32 || ssm_states_all->type == GGML_TYPE_F16) && n_seq_tokens == 1) {
        // Steady-state single-token view directly into cache_s_l[head]: eliminates 30 x 2.1 MB GET_ROWS copy/token.
        const size_t es = ggml_element_size(ssm_states_all);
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
    const bool dev_is_kiln = dev_name != nullptr && strncmp(dev_name, "KILN", 4) == 0;
    const bool dev_is_vulkan = dev_name != nullptr && strncmp(dev_name, "Vulkan", 6) == 0;
    const bool dev_is_gpu_small_kda = dev_name != nullptr &&
            (strncmp(dev_name, "ROCm", 4) == 0 || strncmp(dev_name, "CUDA", 4) == 0) &&
            n_seq_tokens <= 16;
    const bool kda_common_ok = gdn_fused_l && !cparams.kv_grad_passthrough &&
            head_k_dim == head_v_dim && conv_qkv_mix->type == GGML_TYPE_F32 &&
            gate->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && (state->type == GGML_TYPE_F32 || state->type == GGML_TYPE_F16) &&
            ggml_is_contiguous(state) && ggml_is_contiguous(gate) && ggml_is_contiguous(beta);
    const bool tree_kda_fused    = is_tree && spec && n_seqs == 1 && kda_common_ok && dev_is_kiln &&
            head_k_dim == 128 && state->type == GGML_TYPE_F32 && tree_inp->parents_t != nullptr;
    const bool spec_kda_fused    = spec && !is_tree && n_seqs == 1 && kda_common_ok;
    const bool prefill_kda_fused = !spec && !is_tree && n_seq_tokens > 1 && head_k_dim == 128 &&
            (dev_is_metal || dev_is_kiln || dev_is_vulkan || dev_is_gpu_small_kda) && kda_common_ok;
    const bool use_strided_qkv   = tree_kda_fused || spec_kda_fused || prefill_kda_fused || (!spec && !is_tree && n_seq_tokens == 1 && kda_common_ok);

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
    if (tree_kda_fused) {
        // Single-launch fused tree GDN: evolves state along parents[] in registers (reloading from
        // L1/L2-hot parent snapshot only at fork nodes) and bulk-copies all T snapshots in 1 CPY!
        tree_inp->dynamic_parents_ok = !tree_inp->has_static_tree;
        ggml_tensor * s4    = ggml_reshape_4d(ctx0, state, head_v_dim, head_k_dim, num_v_heads, n_seqs);
        ggml_tensor * g4    = ggml_reshape_4d(ctx0, gate,  1, num_v_heads, n_seq_tokens, n_seqs);
        ggml_tensor * beta4 = ggml_reshape_4d(ctx0, beta,  num_v_heads, 1, n_seq_tokens, n_seqs);
        ggml_tensor * packed = ggml_kda_step(ctx0, s4, q_conv, k_conv, v_conv, g4, beta4,
                hparams.f_norm_rms_eps, 1.0f / sqrtf((float) head_v_dim));
        packed->src[7] = tree_inp->parents_t;
        const size_t es = sizeof(float);
        const int64_t out_elems   = head_v_dim * num_v_heads * n_seq_tokens;
        const int64_t state_elems = (int64_t) hparams.n_embd_s();
        ggml_tensor * out_all = ggml_view_3d(ctx0, packed, head_v_dim, num_v_heads, n_seq_tokens,
                head_v_dim * es, head_v_dim * num_v_heads * es, 0);
        const size_t es_state = ggml_element_size(ssm_states_all);
        ggml_tensor * snaps = ggml_view_1d(ctx0, packed, n_seq_tokens * state_elems, out_elems * es);
        ggml_build_forward_expand(gf, ggml_cpy(ctx0, snaps,
            ggml_view_1d(ctx0, ssm_states_all, n_seq_tokens * state_elems, (size_t) srow0 * state_elems * es_state)));
        ggml_tensor * st_final = ggml_view_1d(ctx0, packed, state_elems,
                (size_t) (out_elems + (n_seq_tokens - 1) * state_elems) * es);
        attn_out = { out_all, st_final };
    } else if (is_tree) {
        // Non-fused tree layers bake parent edges into the DAG, so disallow dynamic parent reuse.
        tree_inp->has_static_tree    = true;
        tree_inp->dynamic_parents_ok = false;
        // Speculative tree verification: step each node u in topological order from its parent's state,
        // and store post-node state st_node[u] into snapshot row srow0 + u for O(1) commit_spec_tree().
        std::vector<ggml_tensor *> st_node((size_t) n_seq_tokens, nullptr);
        ggml_tensor * out_all = nullptr;
        for (int64_t u = 0; u < n_seq_tokens; ++u) {
            auto make_cont = [&](ggml_tensor * v) {
                return ggml_is_contiguous(v) ? v : ggml_cont(ctx0, v);
            };
            auto tok4 = [&](ggml_tensor * x) {
                return make_cont(ggml_view_4d(ctx0, x, x->ne[0], x->ne[1], 1, x->ne[3], x->nb[1], x->nb[2], x->nb[3], u * x->nb[2]));
            };
            auto gate_u = make_cont(ggml_view_3d(ctx0, gate, gate->ne[0], 1, gate->ne[2], gate->nb[1], gate->nb[2], u * gate->nb[1]));
            auto beta_u = make_cont(ggml_view_4d(ctx0, beta, beta->ne[0], 1, 1, beta->ne[3], beta->nb[1], beta->nb[2], beta->nb[3], u * beta->nb[2]));
            const int32_t p = tree_inp->saved_parents[(size_t) u];
            ggml_tensor * st_in = (p < 0) ? state : st_node[(size_t) p];
            auto r = build_delta_net_autoregressive(tok4(q_conv), tok4(k_conv), tok4(v_conv), gate_u, beta_u, st_in, il);
            ggml_tensor * o_u = ggml_reshape_3d(ctx0, make_cont(r.first), head_v_dim, num_v_heads, 1);
            out_all = out_all ? ggml_concat(ctx0, out_all, o_u, 2) : o_u;
            st_node[(size_t) u] = r.second;
            store_snapshot_part(ssm_states_all, srow0 + u, st_node[(size_t) u], 0, hparams.n_embd_s());
        }
        attn_out = { out_all, st_node[(size_t) (n_seq_tokens - 1)] };
    } else if (spec_kda_fused) {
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
            const size_t es_state = ggml_element_size(ssm_states_all);
            ggml_tensor * snaps = ggml_view_1d(ctx0, packed, (n_seq_tokens - 1) * state_elems, out_elems * es);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, snaps,
                ggml_view_1d(ctx0, ssm_states_all, (n_seq_tokens - 1) * state_elems, (size_t) srow0 * state_elems * es_state)));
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
        } else if (prefill_kda_fused && dev_is_kiln && n_seq_tokens >= 64 && state->type == GGML_TYPE_F32 &&
                   std::getenv("GGML_KILN_DISABLE_GDN_WY") == nullptr) {
            // Chunked WMMA WY Gated DeltaNet (2-kernel F16 scratch, native GQA & strided Q/K/V):
            // 4-5x faster than sequential kda_step_reg128_f32 for prefill T >= 64!
            // Note: qwen4exp stores recurrent state as [S_v, S_k, H, B] while ggml_gated_delta_net
            // uses [S_k, S_v, H, B], so transpose initial & final state (2 MB/layer, ~3 us on R9700).
            const float inv_sqrt_d = 1.0f / sqrtf((float) head_k_dim);
            ggml_tensor * q_n    = ggml_scale(ctx0, ggml_rms_norm(ctx0, q_conv, hparams.f_norm_rms_eps / (float) head_k_dim), inv_sqrt_d);
            ggml_tensor * k_n    = ggml_scale(ctx0, ggml_rms_norm(ctx0, k_conv, hparams.f_norm_rms_eps / (float) head_k_dim), inv_sqrt_d);
            ggml_tensor * s4_in  = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_4d(ctx0, state, head_v_dim, head_k_dim, num_v_heads, n_seqs)));
            ggml_tensor * g4     = ggml_reshape_4d(ctx0, gate,  1, num_v_heads, n_seq_tokens, n_seqs);
            ggml_tensor * beta4  = ggml_reshape_4d(ctx0, ggml_sigmoid(ctx0, beta), 1, num_v_heads, n_seq_tokens, n_seqs);
            ggml_tensor * packed = ggml_gated_delta_net_ext(ctx0, q_n, k_n, v_conv, g4, beta4, s4_in, nullptr, nullptr, nullptr, nullptr, false);
            const size_t  es        = sizeof(float);
            const int64_t out_elems = head_v_dim * num_v_heads * n_seq_tokens * n_seqs;
            ggml_tensor * out_all   = ggml_view_4d(ctx0, packed, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
                    head_v_dim * es, head_v_dim * num_v_heads * es, head_v_dim * num_v_heads * n_seq_tokens * es, 0);
            ggml_tensor * st_raw    = ggml_view_4d(ctx0, packed, head_k_dim, head_v_dim, num_v_heads, n_seqs,
                    head_k_dim * es, head_k_dim * head_v_dim * es, head_k_dim * head_v_dim * num_v_heads * es,
                    (size_t) out_elems * es);
            ggml_tensor * st_final  = ggml_cont(ctx0, ggml_transpose(ctx0, st_raw));
            attn_out = { out_all, st_final };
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

ggml_tensor * llama_model_qwen4exp::graph_newt::build_ple(llm_graph_input_rs * inp, ggml_tensor * rows, llm_graph_input_attn_kv * inp_attn,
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
        ggml_tensor * ple_rows = ggml_get_rows(ctx0, model.per_layer_tok_embd, idx);
        if (model.per_layer_tok_embd && model.per_layer_tok_embd->buffer &&
                ggml_backend_buffer_is_host(model.per_layer_tok_embd->buffer) &&
                sched && backend_cpu) {
            // Pin host-offloaded per_layer_token_embd gather to CPU so ggml_backend_sched copies only the
            // tiny gathered [n_embd, n_tokens] rows instead of staging the multi-GB table in GPU compute VRAM.
            ggml_backend_sched_set_tensor_backend(sched, ple_rows, backend_cpu);
        }
        if (model.per_layer_tok_embd_s) {
            ple_rows = ggml_scale(ctx0, ple_rows, model.per_layer_tok_embd_scale);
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
    const bool is_tree_ple = tree_inp != nullptr && n_seqs == 1 && (int32_t) n_seq_tokens == (int32_t) tree_inp->saved_parents.size();
    ggml_tensor * ple_w_f32 = layer.q4x_ple_conv1d->type == GGML_TYPE_F32
        ? layer.q4x_ple_conv1d
        : ggml_cast(ctx0, layer.q4x_ple_conv1d, GGML_TYPE_F32);
    ggml_tensor * conv = nullptr;
    if (is_tree_ple) {
        const int64_t srow0 = spec_row0(inp);
        GGML_ASSERT(srow0 >= 0 && tree_inp->ple_tap_idx != nullptr && tree_inp->ple_snap_idx != nullptr);
        // [hc_dim, hist + T] for exact tree ancestor gathers
        ggml_tensor * pad_rows = ggml_cont(ctx0, ggml_transpose(ctx0,
                ggml_reshape_2d(ctx0, padded, padded->ne[0], hc_dim)));
        // Save post-node PLE conv history for EVERY tree node u = 0..T-1 into srow0 + u
        ggml_tensor * snap_rows = ggml_get_rows(ctx0, pad_rows, tree_inp->ple_snap_idx); // [hc_dim, hist * T]
        ggml_tensor * snap_3d   = ggml_reshape_3d(ctx0, snap_rows, hc_dim, hist, n_seq_tokens);
        ggml_tensor * snap_cont = ggml_cont(ctx0, ggml_permute(ctx0, snap_3d, 1, 0, 2, 3)); // [hist, hc_dim, T]
        for (int64_t u = 0; u < n_seq_tokens; ++u) {
            ggml_tensor * su = ggml_view_2d(ctx0, snap_cont, hist, hc_dim, snap_cont->nb[1], (size_t) u * snap_cont->nb[2]);
            store_snapshot_part(inp->mctx->get_r_l(il), srow0 + u, su, col0, hparams.n_embd_r());
        }
        // Dilated depthwise causal conv along each node's tree ancestor path
        ggml_tensor * tap_rows = ggml_get_rows(ctx0, pad_rows, tree_inp->ple_tap_idx); // [hc_dim, T * K]
        ggml_tensor * tap_3d   = ggml_reshape_3d(ctx0, tap_rows, hc_dim, n_seq_tokens, K);
        for (int64_t k = 0; k < K; ++k) {
            ggml_tensor * sh = ggml_view_2d(ctx0, tap_3d, hc_dim, n_seq_tokens, tap_3d->nb[1], (size_t) k * tap_3d->nb[2]);
            ggml_tensor * wk = ggml_cont(ctx0, ggml_view_2d(ctx0, ple_w_f32, 1, hc_dim, ple_w_f32->nb[1],
                    k * ple_w_f32->nb[0]));
            wk = ggml_reshape_1d(ctx0, wk, hc_dim);
            ggml_tensor * term = ggml_mul(ctx0, sh, wk);
            conv = conv ? ggml_add(ctx0, conv, term) : term;
        }
    } else {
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
    }
    conv = ggml_reshape_3d(ctx0, ggml_silu(ctx0, conv), n_embd, hc, n_tokens);
    cb(conv, "ple_conv_out", il);

    return ggml_add(ctx0, R, ggml_add(ctx0, gated, conv));
}

// ---------------------------------------------------------------------------------------------------------------------

ggml_tensor * llama_model_qwen4exp::graph_newt::build_layer_ffn(ggml_tensor * cur, const int il) {
    const auto & layer = model.layers[il];
    if (layer.ffn_gate_inp == nullptr) {
        return build_ffn(cur, layer.ffn_up, NULL, layer.ffn_gate, NULL, layer.ffn_down, NULL,
                NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    }
    if (layer.ffn_up_shexp == nullptr) {
        ggml_tensor * moe_out = build_moe_ffn(cur, layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
                nullptr, n_expert, n_expert_used, LLM_FFN_SILU, true, 0.0f, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il);
        cb(moe_out, "ffn_moe_out", il);
        ggml_build_forward_expand(gf, moe_out);
        return moe_out;
    }
    // Wave A: router logits + sgate_in -> Wave B: topk_moe || shexp_glu -> Wave C: moe_glu || shexp_down
    // Hides topk_moe (158 us) behind shexp_glu AND hides shexp_down behind moe_glu (eliminates 40 barriers/tok)!
    ggml_tensor * moe_logits = build_lora_mm(layer.ffn_gate_inp, cur);
    cb(moe_logits, "ffn_moe_logits", il);
    ggml_tensor * sgate_in   = build_lora_mm(layer.ffn_gate_inp_shexp, cur);
    ggml_build_forward_expand(gf, moe_logits);
    ggml_build_forward_expand(gf, sgate_in);

    ggml_tensor * shexp_up   = build_lora_mm(layer.ffn_up_shexp,   cur);
    ggml_tensor * shexp_gate = build_lora_mm(layer.ffn_gate_shexp, cur);
    ggml_tensor * shexp_glu  = ggml_swiglu_split(ctx0, shexp_gate, shexp_up);
    ggml_tensor * shexp      = build_lora_mm(layer.ffn_down_shexp, shexp_glu);

    ggml_tensor * moe_out = build_moe_ffn(cur, layer.ffn_gate_inp, layer.ffn_up_exps, layer.ffn_gate_exps, layer.ffn_down_exps,
            nullptr, n_expert, n_expert_used, LLM_FFN_SILU, true, 0.0f, LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            /* probs_in = */ moe_logits, nullptr, nullptr, nullptr, 1e-5f,
            /* overlap_topk = */ shexp_glu, /* overlap_moe_glu = */ shexp);
    cb(moe_out, "ffn_moe_out", il);
    ggml_build_forward_expand(gf, moe_out);

    ggml_tensor * sgate = ggml_sigmoid(ctx0, sgate_in);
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

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph_newt::build_delta_net_chunking(ggml_tensor * q, ggml_tensor * k, ggml_tensor * v,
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
    if (state->type != GGML_TYPE_F32) {
        state = ggml_cast(ctx0, state, GGML_TYPE_F32);
    }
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

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph_newt::build_delta_net_autoregressive(ggml_tensor * q, ggml_tensor * k,
        ggml_tensor * v, ggml_tensor * g, ggml_tensor * beta, ggml_tensor * state, int il) {
    const int64_t S_k = q->ne[0], H_k = q->ne[1], n_tokens = q->ne[2], n_seqs = q->ne[3];
    const int64_t S_v = v->ne[0], H_v = v->ne[1];
    GGML_ASSERT(n_tokens == 1 && H_k > 0 && H_v % H_k == 0);
    GGML_UNUSED(il);

    const bool gdn_fused = q4x_gdn_fused_enabled();
    if (gdn_fused && !cparams.kv_grad_passthrough && S_k == S_v &&
            q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 && v->type == GGML_TYPE_F32 &&
            g->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && (state->type == GGML_TYPE_F32 || state->type == GGML_TYPE_F16) &&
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

    if (state->type != GGML_TYPE_F32) {
        state = ggml_cast(ctx0, state, GGML_TYPE_F32);
    }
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
void llama_model_qwen4exp::graph_newt::build_mtp(const llama_model & model) {
    const int64_t hc     = hparams.hc_mult;
    const int64_t hc_dim = hc*n_embd;
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP: exactly one NextN block is supported");
    GGML_ASSERT(ubatch.token && "qwen4exp MTP: token input required");
    const int il = (int) hparams.n_layer_all - 1;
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

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    // Use the unified upstream graph (llama_memory_hybrid_idx, rs_replay, fused HC/PLE/GDN,
    // DFlash/DDTree) by default. Retain the legacy graph_newt path only when explicitly opted in
    // or when Newt's TP/EP harness is active.
    const char * force_newt = std::getenv("LLAMA_Q4X_USE_NEWT_GRAPH");
    if ((force_newt && force_newt[0] != '\0' && force_newt[0] != '0') || ml.tp_active()) {
        is_newt_format = true;

        ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
        ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
        ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);
        ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

        ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
        ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
        ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
        ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
        ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
        if (hparams.ssm_d_conv == 0 || hparams.ssm_d_state == 0 || hparams.ssm_dt_rank == 0 || hparams.ssm_n_group == 0 ||
            hparams.ssm_dt_rank % hparams.ssm_n_group != 0 || hparams.ssm_d_inner != hparams.ssm_d_state * hparams.ssm_dt_rank) {
            throw std::runtime_error("qwen4exp: inconsistent gated delta net sizes (ssm.*)");
        }

        ml.get_key(LLM_KV_Q4X_HC_COUNT,    hparams.hc_mult);
        ml.get_key(LLM_KV_Q4X_HC_LOW_RANK, hparams.q4x_hc_low_rank);
        if (hparams.hc_mult == 0 || hparams.q4x_hc_low_rank == 0) {
            throw std::runtime_error("qwen4exp: hyper_connection.count and hyper_connection.low_rank must be > 0");
        }

        ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_dim);
        ml.get_key(LLM_KV_Q4X_INDEXER_TOP_K,            hparams.q4x_idx_top_k);
        std::fill(hparams.q4x_ratio.begin(), hparams.q4x_ratio.end(), 0u);
        ml.get_key_or_arr(LLM_KV_Q4X_COMPRESS_RATIOS, hparams.q4x_ratio, hparams.n_layer_all, false);

        {
            uint32_t full_attn_interval = 4;
            ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
            if (full_attn_interval == 0) {
                throw std::runtime_error("qwen4exp: full_attention_interval must be > 0");
            }
            // NextN/MTP block(s) trail the trunk (block_count counts them): always full attention, dense (ratio 0)
            if (hparams.n_layer_nextn >= hparams.n_layer_all) {
                throw std::runtime_error("qwen4exp: nextn_predict_layers must be less than block_count");
            }
            const uint32_t n_trunk = hparams.n_layer_all - hparams.n_layer_nextn;
            // an MTP-only GGUF (the unsloth MTP head, or one from convert_hf_to_gguf.py --mtp-only): NextN block(s) present, trunk absent
            hparams.nextn_only = hparams.n_layer_nextn > 0 && ml.get_weight("blk.0.hc_attn_norm.weight") == nullptr &&
                ml.get_weight(format("blk.%u.nextn.eh_proj.weight", hparams.n_layer_all - 1).c_str()) != nullptr;
            if (hparams.nextn_only) {
                // the head consumes and exports the wide hyper-connection residual: hc * n_embd floats per position
                hparams.n_embd_out_impl = hparams.hc_mult * hparams.n_embd;
            }
            // a GGUF holding the trunk and the NextN block (unsloth's): the trunk loads, the head is ignored (load it with --model-draft)
            if (hparams.n_layer_nextn > 0 && !hparams.nextn_only) {
                LLAMA_LOG_WARN("%s: qwen4exp: the file also holds %u NextN block(s); they are ignored (load the head with --model-draft)\n", __func__, hparams.n_layer_nextn);
                // the head's tensors are never created: take them out of the count the loader expects
                for (uint32_t k = n_trunk; k < hparams.n_layer_all; ++k) {
                    const std::string pre = format("blk.%u.", k);
                    for (auto & kv : ml.weights_map) {
                        if (kv.first.compare(0, pre.size(), pre) == 0) { ml.n_tensors--; ml.size_data -= ggml_nbytes(kv.second.tensor); }
                    }
                }
                hparams.n_layer_all -= hparams.n_layer_nextn;
                hparams.n_layer_nextn = 0;
            }
            if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
                for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
                    hparams.is_recr_impl[i] = i < n_trunk && (i + 1) % full_attn_interval != 0;
                }
            }
            for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
                hparams.recurrent_layer_arr[i] = hparams.is_recr_impl[i];
                if (hparams.recurrent_layer_arr[i] && hparams.q4x_ratio[i] != 0) {
                    throw std::runtime_error(format("qwen4exp: layer %u is a linear-attention layer but has compress ratio %u", i, hparams.q4x_ratio[i]));
                }
            }
        }
        if (hparams.indexer_n_head == 0 || hparams.indexer_head_dim == 0 || hparams.q4x_idx_top_k == 0) {
            throw std::runtime_error("qwen4exp: the QSA indexer keys (head_count, key_length, top_k) must be > 0");
        }
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            // the selection keeps top_k / ratio whole blocks: a ratio above the budget would select none (a zero-width top-k)
            if (hparams.q4x_ratio[i] != 0 && hparams.q4x_idx_top_k / hparams.q4x_ratio[i] == 0) {
                throw std::runtime_error(format("qwen4exp: layer %u has compress ratio %u above the indexer top_k %u (no block would be selected)", i, hparams.q4x_ratio[i], hparams.q4x_idx_top_k));
            }
        }

        // PLE n-gram hash embedding: one layer, the 64-bit hash constants as uint64 arrays
        hparams.q4x_ple_layer = -1;
        const int kid_layers = gguf_find_key(ml.metadata, ml.llm_kv(LLM_KV_Q4X_PLE_LAYERS).c_str());
        if (kid_layers >= 0) {
            std::vector<uint32_t> ple_layers;
            ml.get_arr(LLM_KV_Q4X_PLE_LAYERS, ple_layers, true);
            if (ple_layers.size() != 1 || ple_layers[0] >= hparams.n_layer_all || !hparams.recurrent_layer_arr[ple_layers[0]]) {
                throw std::runtime_error("qwen4exp: ple.layers must name exactly one linear-attention layer");
            }
            hparams.q4x_ple_layer = (int32_t) ple_layers[0];
            uint32_t eos = 0;
            ml.get_key(LLM_KV_Q4X_PLE_NGRAM_SIZE,         hparams.q4x_ple_ngram);
            ml.get_key(LLM_KV_Q4X_PLE_HEADS_PER_NGRAM,    hparams.q4x_ple_heads_per_ngram);
            ml.get_key(LLM_KV_Q4X_PLE_CONV_KERNEL,        hparams.q4x_ple_conv_kernel);
            ml.get_key(LLM_KV_Q4X_PLE_EOS_TOKEN_ID,       eos);
            ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER_INP, hparams.q4x_ple_head_dim);
            hparams.q4x_ple_eos = (int32_t) eos;
            uint32_t img = 0;
            hparams.q4x_ple_image_token = ml.get_key(LLM_KV_Q4X_PLE_IMAGE_TOKEN_ID, img, false) ? (int32_t) img : -1;
            uint32_t vid = 0;
            hparams.q4x_ple_video_token = ml.get_key(LLM_KV_Q4X_PLE_VIDEO_TOKEN_ID, vid, false) ? (int32_t) vid : -1;
            hparams.q4x_ple_n_heads = (hparams.q4x_ple_ngram - 1) * hparams.q4x_ple_heads_per_ngram;
            if (hparams.q4x_ple_ngram < 2 || hparams.q4x_ple_ngram > hparams.q4x_ple_mult.size() ||
                hparams.q4x_ple_n_heads == 0 || hparams.q4x_ple_n_heads > hparams.q4x_ple_offset.size() ||
                hparams.q4x_ple_head_dim == 0 || hparams.q4x_ple_conv_kernel == 0 ||
                hparams.q4x_ple_n_heads * hparams.q4x_ple_head_dim != hparams.n_embd) {
                throw std::runtime_error("qwen4exp: inconsistent PLE sizes (ple.ngram_size / heads_per_ngram / conv_kernel / "
                                         "embedding_length_per_layer_input)");
            }
            auto read_u64 = [&](enum llm_kv k, size_t n_expected) {
                const std::string key = ml.llm_kv(k);
                const int kid = gguf_find_key(ml.metadata, key.c_str());
                if (kid < 0 || gguf_get_kv_type(ml.metadata, kid) != GGUF_TYPE_ARRAY ||
                    gguf_get_arr_type(ml.metadata, kid) != GGUF_TYPE_UINT64 || gguf_get_arr_n(ml.metadata, kid) != n_expected) {
                    throw std::runtime_error(format("qwen4exp: %s must be a uint64 array of %zu values", key.c_str(), n_expected));
                }
                const uint64_t * d = (const uint64_t *) gguf_get_arr_data(ml.metadata, kid);
                return std::vector<uint64_t>(d, d + n_expected);
            };
            const auto mult  = read_u64(LLM_KV_Q4X_PLE_LAYER_MULTIPLIERS, hparams.q4x_ple_ngram);
            const auto offs  = read_u64(LLM_KV_Q4X_PLE_HEAD_OFFSETS,      hparams.q4x_ple_n_heads);
            const auto sizes = read_u64(LLM_KV_Q4X_PLE_HEAD_VOCAB_SIZES,  hparams.q4x_ple_n_heads);
            for (size_t j = 0; j < mult.size(); ++j) {
                hparams.q4x_ple_mult[j] = mult[j];
            }
            for (size_t h = 0; h < offs.size(); ++h) {
                if (sizes[h] == 0 || offs[h] + sizes[h] > (uint64_t) INT32_MAX) {
                    throw std::runtime_error(format("qwen4exp: PLE head %zu row range does not fit int32", h));
                }
                hparams.q4x_ple_offset[h] = (uint32_t) offs[h];
                hparams.q4x_ple_vocab[h]  = (uint32_t) sizes[h];
            }
        }

        switch (hparams.n_layer()) {
            case 48: type = LLM_TYPE_80B_A3B; break; // closest existing label; the model is 180B total, about 3B active
            case 40: type = LLM_TYPE_35B_A3B; break; // Qwen4-35B-A3B (the n-gram table adds ~20B parameters on top)
            default: type = LLM_TYPE_UNKNOWN;
        }
        return;
    }

    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_nextn_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        const uint64_t ple_n_heads = (uint64_t)(hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        if (ple_n_heads == 0 || ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %" PRIu64 " is out of range", ple_n_heads));
        }
        hparams.ple_n_heads  = (uint32_t) ple_n_heads;
        hparams.ple_head_dim = hparams.n_embd_per_layer;

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }

        // each head owns its own rows; overlap means corrupt metadata (e.g. values rounded to bf16 by the converter)
        for (uint32_t a = 0; a < hparams.ple_n_heads; ++a) {
            for (uint32_t b = a + 1; b < hparams.ple_n_heads; ++b) {
                if (head_offsets[a] < head_offsets[b] + head_vocab_sizes[b] &&
                    head_offsets[b] < head_offsets[a] + head_vocab_sizes[a]) {
                    throw std::runtime_error(format(
                        "PLE heads %u and %u have overlapping row ranges [%" PRIu64 ", %" PRIu64 ") and [%" PRIu64 ", %" PRIu64 "); "
                        "the PLE metadata is corrupt (integers rounded through a float type during conversion?)",
                        a, b, head_offsets[a], head_offsets[a] + head_vocab_sizes[a],
                        head_offsets[b], head_offsets[b] + head_vocab_sizes[b]));
                }
            }
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    // standalone MTP-only GGUF: NextN block(s) present, trunk absent
    hparams.nextn_only = hparams.n_layer_nextn > 0 &&
        ml.get_weight("blk.0.hc_attn_norm.weight") == nullptr &&
        ml.get_weight(format("blk.%u.nextn.eh_proj.weight", hparams.n_layer()).c_str()) != nullptr;

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    if (is_newt_format) {
        const int64_t hc     = hparams.hc_mult;
        const int64_t hc_dim = hc * n_embd;
        const int64_t hc_lr  = hparams.q4x_hc_low_rank;

        const int n_trunk = (int) (hparams.n_layer_all - hparams.n_layer_nextn);
        // an MTP-only model has no trunk tensors; the self-contained head file carries its own token_embd / output
        const int trunk_flags = hparams.nextn_only ? TENSOR_NOT_REQUIRED : 0;

        tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, hparams.nextn_only ? TENSOR_NOT_REQUIRED : 0);
        output   = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        if (output == NULL && tok_embd != NULL) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
        // there is no output_norm: the final gated-residual mixer carries it
        q4x_hc_head_norm = create_tensor(tn(LLM_TENSOR_Q4X_HC_HEAD_NORM, "weight"), { hc_dim }, trunk_flags);
        q4x_hc_head_down = create_tensor(tn(LLM_TENSOR_Q4X_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
        q4x_hc_head_up   = create_tensor(tn(LLM_TENSOR_Q4X_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

        if (hparams.q4x_ple_layer >= 0) {
            // the n-gram table: [head_dim, rows]; the row count is padded by the converter, so read it from the file and
            // check that every head range fits
            const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
            const ggml_tensor * meta_t = ml.get_tensor_meta(ple_name.c_str());
            if (meta_t == nullptr) {
                throw std::runtime_error("qwen4exp: the GGUF has ple.* keys but no " + ple_name);
            }
            const int64_t ple_rows = meta_t->ne[1];
            for (uint32_t h = 0; h < hparams.q4x_ple_n_heads; ++h) {
                if ((int64_t) hparams.q4x_ple_offset[h] + hparams.q4x_ple_vocab[h] > ple_rows) {
                    throw std::runtime_error(format("qwen4exp: PLE head %u range exceeds the %lld table rows", h, (long long) ple_rows));
                }
            }
            per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), { hparams.q4x_ple_head_dim, ple_rows }, 0);
            per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
            if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
                throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
            }
        }

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;
        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;
        const int64_t idx_dim    = hparams.indexer_head_dim;
        const int64_t n_kv_attn  = n_embd_head_k * hparams.n_head_kv(); // the K cache row of a QSA layer is wider (indexer key)

        for (int i = hparams.nextn_only ? n_trunk : 0; i < n_layer_all; ++i) {
            auto & layer = layers[i];

            // unsloth's layout fuses some weights (rows concatenated in the order of the name); view them as the separate tensors the graph uses
            auto fused_rows = [&](llm_tensor fused_t, std::initializer_list<int64_t> ne_fused,
                                  struct ggml_tensor ** a, llm_tensor a_t, int64_t a_rows,
                                  struct ggml_tensor ** b, llm_tensor b_t, int64_t b_rows) {
                struct ggml_tensor * f = create_tensor(tn(fused_t, "weight", i), ne_fused, TENSOR_NOT_REQUIRED);
                if (f == nullptr) return false;
                *a = create_row_view(f, tn(a_t, "weight", i).str(), 0, a_rows);
                *b = create_row_view(f, tn(b_t, "weight", i).str(), a_rows, b_rows);
                return true;
            };

            layer.q4x_hc_attn_norm   = create_tensor(tn(LLM_TENSOR_Q4X_HC_ATTN_NORM,   "weight", i), { hc_dim }, 0);
            if (!fused_rows(LLM_TENSOR_Q4X_HC_ATTN_DOWN_INJECT, { hc_dim, hc_lr + hc }, &layer.q4x_hc_attn_down, LLM_TENSOR_Q4X_HC_ATTN_DOWN, hc_lr, &layer.q4x_hc_attn_inject, LLM_TENSOR_Q4X_HC_ATTN_INJECT, hc)) {
                layer.q4x_hc_attn_down   = create_tensor(tn(LLM_TENSOR_Q4X_HC_ATTN_DOWN,   "weight", i), { hc_dim, hc_lr }, 0);
                layer.q4x_hc_attn_inject = create_tensor(tn(LLM_TENSOR_Q4X_HC_ATTN_INJECT, "weight", i), { hc_dim, hc }, 0);
            }
            layer.q4x_hc_attn_up     = create_tensor(tn(LLM_TENSOR_Q4X_HC_ATTN_UP,     "weight", i), { hc_lr, hc_dim }, 0);
            layer.q4x_hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_Q4X_HC_FFN_NORM,    "weight", i), { hc_dim }, 0);
            if (!fused_rows(LLM_TENSOR_Q4X_HC_FFN_DOWN_INJECT, { hc_dim, hc_lr + hc }, &layer.q4x_hc_ffn_down, LLM_TENSOR_Q4X_HC_FFN_DOWN, hc_lr, &layer.q4x_hc_ffn_inject, LLM_TENSOR_Q4X_HC_FFN_INJECT, hc)) {
                layer.q4x_hc_ffn_down    = create_tensor(tn(LLM_TENSOR_Q4X_HC_FFN_DOWN,    "weight", i), { hc_dim, hc_lr }, 0);
                layer.q4x_hc_ffn_inject  = create_tensor(tn(LLM_TENSOR_Q4X_HC_FFN_INJECT,  "weight", i), { hc_dim, hc }, 0);
            }
            layer.q4x_hc_ffn_up      = create_tensor(tn(LLM_TENSOR_Q4X_HC_FFN_UP,      "weight", i), { hc_lr, hc_dim }, 0);

            if (!hparams.is_recurrent(i)) {
                // full attention: wq holds [q | gate] per head
                layer.wq = create_tensor(tn(LLM_TENSOR_ATTN_Q,   "weight", i), { n_embd, n_embd_head_k * n_head * 2 }, 0);
                layer.wk = create_tensor(tn(LLM_TENSOR_ATTN_K,   "weight", i), { n_embd, n_kv_attn }, 0);
                layer.wv = create_tensor(tn(LLM_TENSOR_ATTN_V,   "weight", i), { n_embd, n_embd_v_gqa }, 0);
                layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", i), { n_embd_head_k * n_head, n_embd }, 0);
                layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), { n_embd_head_k }, 0);
                layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), { n_embd_head_k }, 0);
                if (hparams.is_q4x_qsa(i) || i >= n_trunk) { // the MTP block's indexer is stored but never used (it attends densely)
                    layer.q4x_idx_q_proj = create_tensor(tn(LLM_TENSOR_Q4X_IDX_Q_PROJ, "weight", i), { n_embd, hparams.indexer_n_head * idx_dim }, 0);
                    layer.q4x_idx_k_proj = create_tensor(tn(LLM_TENSOR_Q4X_IDX_K_PROJ, "weight", i), { n_embd, idx_dim }, 0);
                    layer.q4x_idx_q_norm = create_tensor(tn(LLM_TENSOR_Q4X_IDX_Q_NORM, "weight", i), { idx_dim }, 0);
                    layer.indexer_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", i), { idx_dim }, 0);
                }
            } else {
                if (!fused_rows(LLM_TENSOR_Q4X_ATTN_QKV_GATE, { n_embd, conv_dim + value_dim }, &layer.wqkv, LLM_TENSOR_ATTN_QKV, conv_dim, &layer.wqkv_gate, LLM_TENSOR_ATTN_GATE, value_dim)) {
                    layer.wqkv       = create_tensor(tn(LLM_TENSOR_ATTN_QKV,       "weight", i), { n_embd, conv_dim }, 0);
                    layer.wqkv_gate  = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), { n_embd, value_dim }, 0);
                }
                layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D,     "weight", i), { hparams.ssm_d_conv, conv_dim }, 0);
                layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,         "bias",   i), { hparams.ssm_dt_rank }, 0);
                layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,             i), { hparams.ssm_dt_rank }, 0);
                if (!fused_rows(LLM_TENSOR_Q4X_SSM_BETA_ALPHA, { n_embd, 2 * n_v_heads }, &layer.ssm_beta, LLM_TENSOR_SSM_BETA, n_v_heads, &layer.ssm_alpha, LLM_TENSOR_SSM_ALPHA, n_v_heads)) {
                    layer.ssm_beta   = create_tensor(tn(LLM_TENSOR_SSM_BETA,       "weight", i), { n_embd, n_v_heads }, 0);
                    layer.ssm_alpha  = create_tensor(tn(LLM_TENSOR_SSM_ALPHA,      "weight", i), { n_embd, n_v_heads }, 0);
                }
                layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,       "weight", i), { head_v_dim }, 0);
                layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,        "weight", i), { value_dim, n_embd }, 0);
            }

            if (i == hparams.q4x_ple_layer) {
                layer.q4x_ple_key        = create_tensor(tn(LLM_TENSOR_Q4X_PLE_KEY,        "weight", i), { n_embd, hc_dim }, 0);
                layer.q4x_ple_value      = create_tensor(tn(LLM_TENSOR_Q4X_PLE_VALUE,      "weight", i), { n_embd, n_embd }, 0);
                layer.q4x_ple_norm_key   = create_tensor(tn(LLM_TENSOR_Q4X_PLE_NORM_KEY,   "weight", i), { hc_dim }, 0);
                layer.q4x_ple_norm_query = create_tensor(tn(LLM_TENSOR_Q4X_PLE_NORM_QUERY, "weight", i), { hc_dim }, 0);
                layer.q4x_ple_norm_conv  = create_tensor(tn(LLM_TENSOR_Q4X_PLE_NORM_CONV,  "weight", i), { hc_dim }, 0);
                layer.q4x_ple_conv1d     = create_tensor(tn(LLM_TENSOR_Q4X_PLE_CONV1D,     "weight", i), { hparams.q4x_ple_conv_kernel, hc_dim }, 0);
            }

            if (n_expert == 0) {
                layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), { n_embd, hparams.n_ff(i) }, 0);
                layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), { n_embd, hparams.n_ff(i) }, 0);
                layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), { hparams.n_ff(i), n_embd }, 0);
            } else {
                layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", i), { n_embd, n_expert }, 0);
                layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), { n_embd, n_ff_exp, n_expert }, 0);
                layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), { n_ff_exp, n_embd, n_expert }, 0);
                layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), { n_embd, n_ff_exp, n_expert }, 0);
                layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", i), { n_embd }, 0);
                layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", i), { n_embd, n_ff_shexp }, 0);
                layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", i), { n_embd, n_ff_shexp }, 0);
                layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", i), { n_ff_shexp, n_embd }, 0);
            }

            if (i >= n_trunk) {
                // NextN / MTP head: enorm gates the token embedding (n_embd), hnorm the WIDE residual (hc * n_embd); eh_proj is
                // [fc_embedding | fc_hidden] fused, applied to every hyper-connection stream; hc_head_* is the head's own output mixer
                layer.nextn.enorm   = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,   "weight", i), { n_embd }, 0);
                layer.nextn.hnorm   = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,   "weight", i), { hc_dim }, 0);
                layer.nextn.eh_proj = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ, "weight", i), { 2*n_embd, n_embd }, 0);
                layer.nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", i), { hc_dim }, 0);
                layer.nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", i), { hc_dim, hc_lr }, 0);
                layer.nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", i), { hc_lr, hc_dim }, 0);
                // the "shared" unsloth heads borrow token_embd / output from the target: unsupported, use the self-contained file
                layer.nextn.embed_tokens     = create_tensor(tn(LLM_TENSOR_NEXTN_EMBED_TOKENS,     "weight", i), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
                layer.nextn.shared_head_head = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_HEAD, "weight", i), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
            }
        }
        return;
    }

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    if (has_lm_head()) {
        const auto * tp_st_ld = llama_model_tp_state(this);
        const char * rep_out  = std::getenv("LLAMA_TP_REPLICATE_OUTPUT");
        const bool   skip_worker_out = tp_st_ld && tp_st_ld->rank != 0 && rep_out && rep_out[0] == '1';
        output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
        if (output == NULL && !skip_worker_out) {
            output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
        }
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
        // an FP8 table keeps its checkpoint bytes, so its per-tensor scale is applied after the gather
        per_layer_tok_embd_s = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "scale"), { 1 }, TENSOR_NOT_REQUIRED);
        if (per_layer_tok_embd_s && per_layer_tok_embd_s->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("%s must be F32", per_layer_tok_embd_s->name));
        }
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

llama_memory_i * llama_model_qwen4exp::create_memory(const llama_memory_params & params, const llama_cparams & cparams) const {
    if (is_newt_format && hparams.nextn_only) {
        // MTP draft head (build_mtp): one dense full-attention layer, cell index == position of the draft window
        const uint32_t n_main = hparams.n_layer();
        return new llama_kv_cache(
                *this,
                params.no_alloc,
                hparams,
                params.type_k,
                params.type_v,
                !cparams.flash_attn,
                cparams.offload_kqv,
                cparams.kv_unified,
                cparams.n_ctx_seq,
                cparams.n_seq_max,
                0,
                LLAMA_SWA_TYPE_NONE,
                nullptr,
                [n_main](uint32_t il) { return il >= n_main; },
                nullptr,
                nullptr);
    }

    return llama_model::create_memory(params, cparams);
}

llama_model::memory_layers llama_model_qwen4exp::get_memory_layers(const llama_memory_params & params, const llama_cparams &) const {
    memory_layers res = get_memory_layers_trunk();

    if (is_newt_format) {
        res.use_idx = false;
        return res;
    }

    if (hparams.indexer_head_size > 0) {
        // QSA runs on the dense-attention layers only
        res.idx = [this](uint32_t il) { return il < hparams.n_layer() && !hparams.is_recr(il); };
    }

    // the MTP draft context holds the MTP block alone: its attention and indexer, no recurrent layer
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP || hparams.nextn_only) {
        res.attn = [this](uint32_t il) { return il >= hparams.n_layer(); };
        res.recr = [](uint32_t)        { return false; };
        if (res.idx) {
            res.idx = [this](uint32_t il) { return il >= hparams.n_layer(); };
        }
    }

    // a null idx filter means the GGUF has no indexer tensors
    res.use_idx = true;

    return res;
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (is_newt_format) {
        return std::make_unique<graph_newt>(*this, params);
    }
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP || hparams.nextn_only) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps);
    // "norm" keeps the first op of the layer on the layer's device, so only the residual crosses a device boundary
    cb(xn, "norm", il);
    xn = ggml_mul(ctx0, xn, w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        ggml_tensor * lo_mm = build_lora_mm(w_down, xn);
        if (w_inject) {
            ggml_tensor * inj_mm = build_lora_mm(w_inject, xn);
            if (!cparams.training) {
                // Schedule w_down & w_inject back-to-back right after hc_norm so they fuse on
                // cached quantized xn (both M=1..16 decode and M>=17 prefill F16 MALL fusion).
                ggml_build_forward_expand(gf, lo_mm);
                ggml_build_forward_expand(gf, inj_mm);
            }
            inject = ggml_scale(ctx0, inj_mm, 1.0f / (float) hc);
            cb(inject, "hc_inject", il);
        }
        lo = ggml_scale(ctx0, lo_mm, 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    const bool tap_final_norm = (size_t) n_layer < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[n_layer];

    for (int il = 0; il < n_layer; ++il) {
        const bool tap_layer_inp = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];

        if (tap_layer_inp && !cparams.embeddings_layer_inp_attn) {
            if (cparams.embeddings_layer_inp_hc_gated && model.hc_head_norm && model.hc_head_down && model.hc_head_up) {
                // HyperDFlash (arXiv:2606.26744): reduce the hc-wide pre-collapse residual via the
                // target's own learned hc_head gated reducer instead of an unweighted stream mean.
                hc_mix tap_mix = build_hc_mix(res_hc,
                        model.hc_head_norm, model.hc_head_down, model.hc_head_up,
                        nullptr, nullptr, -1);
                res->t_layer_inp[il] = tap_mix.cur;
            } else {
                res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            }
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        if (tap_layer_inp && cparams.embeddings_layer_inp_attn) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        ggml_build_forward_expand(gf, cur);

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && !tap_final_norm && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        res_hc = build_cvec(res_hc, il);
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    const bool do_crop = crop_after_nextn(inp_out_ids) || (tap_final_norm && crop_before_nextn(inp_out_ids));

    if (do_crop && !tap_final_norm) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    if (tap_final_norm) {
        // Post-final-layer normalized hidden state ("input" of lm_head, lid == n_layer) across all n_tokens
        res->t_layer_inp[n_layer] = cur;
        cb(res->t_layer_inp[n_layer], "layer_inp", n_layer);
        ggml_build_forward_expand(gf, res->t_layer_inp[n_layer]);
        if (do_crop) {
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
        }
    }

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (!model.output) {
        res->t_logits = nullptr;
    } else {
        cur = build_lora_mm(model.output, cur);
        cb(cur, "result_output", -1);
        res->t_logits = cur;
    }
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_nextn() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_nextn());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_nextn());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (cparams.n_spec_rollback > 0) {
        ggml_tensor * wide = ggml_cont_2d(ctx0, flat_out, n_embd*hc, flat_out->ne[1]);
        cb(wide, "result_embd_raw", -1);
        res->t_embd_raw = wide;
        ggml_build_forward_expand(gf, wide);
    }

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    if (!model.output) {
        res->t_logits = nullptr;
    } else {
        cur = build_lora_mm(model.output, cur);
        cb(cur, "result_output", -1);
        res->t_logits = cur;
    }
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                    int64_t   n_seq_tokens,
                    int64_t   n_seqs,
                        int   il) {
    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool, uint32_t n_pool_dense_max = 0) :
        mctx(mctx), kpool(kpool), n_pool_dense_max(n_pool_dense_max) {}
    virtual ~llm_graph_input_kpool() = default;

    static bool env_flag_enabled(const char * name) {
        const char * v = std::getenv(name);
        return v != nullptr && v[0] != '\0' &&
               std::strcmp(v, "0") != 0 &&
               std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0;
    }

    static bool want_dense_bypass(const llama_memory_hybrid_idx_context * mctx, uint32_t n_pool_dense_max) {
        static const bool no_qsa_dense_bypass = env_flag_enabled("LLAMA_NO_QSA_DENSE_BYPASS");
        return !no_qsa_dense_bypass && n_pool_dense_max > 0 &&
               !mctx->has_any_pool_tombstones() &&
               mctx->get_n_kpool_ub() <= n_pool_dense_max;
    }

    static uint32_t effective_top_k_pools(uint32_t base_top_k_pools, uint32_t n_pool_active, uint32_t n_pool_padded) {
        static const bool adaptive_topk = env_flag_enabled("LLAMA_QSA_ADAPTIVE_TOPK");
        const uint32_t budget = adaptive_topk
                ? llama_adaptive_qsa_top_k_pools(base_top_k_pools, n_pool_active)
                : base_top_k_pools;
        return std::min<uint32_t>(n_pool_padded, std::max<uint32_t>(1, budget));
    }

    void set_input(const llama_ubatch * ubatch) override {
        if (mctx == nullptr) {
            set_input_no_mem(ubatch);
            return;
        }
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        if (only_k_idxs) {
            // If pooling was skipped because of exact-dense bypass (not spec tree), mark pooled keys
            // dirty so the first step crossing n_pool_dense_max re-pools all raw keys in one pass.
            if (mctx->get_attn() == nullptr || mctx->get_attn()->get_spec_tree_n() == 0) {
                mctx->mark_kpool_skipped();
            }
            return;
        }
        mctx->set_input_kpool(pool_cells, pool_idxs, pool_mask, tail_idxs, nullptr, new_pool_idxs, new_pool_rep,
                              ubatch, new_pool_pos);
    }

    // the cells are the ubatch tokens, the blocks are kpool consecutive tokens of one sequence
    void set_input_no_mem(const llama_ubatch * ubatch) {
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_pool   = pool_mask->ne[0];

        GGML_ASSERT(n_kv >= n_tokens && pool_mask->ne[1] == n_tokens);

        std::vector<int32_t> pidx(kpool*n_pool, n_kv);
        std::vector<int32_t> tidx((kpool - 1)*n_tokens, n_kv);
        std::vector<int32_t> ppos(4*n_pool, 0);

        std::vector<llama_seq_id> pool_seq;
        std::vector<int32_t>      pool_last; // a block is visible from its last member on

        std::map<llama_seq_id, std::vector<int32_t>> open;
        for (int32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            auto & members = open[s];
            members.push_back(i);

            if ((int64_t) members.size() < kpool) {
                std::copy(members.begin(), members.end(), tidx.begin() + i*(kpool - 1));
                continue;
            }

            const int64_t b = pool_seq.size();
            GGML_ASSERT(b < n_pool);
            std::copy(members.begin(), members.end(), pidx.begin() + b*kpool);
            for (int64_t k = 0; k < 4; ++k) {
                ppos[k*n_pool + b] = ubatch->pos[k*n_tokens + members[0]];
            }
            pool_seq.push_back(s);
            pool_last.push_back(i);
            members.clear();
        }

        std::vector<ggml_fp16_t> mask(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t i = 0; i < n_tokens; ++i) {
            for (size_t b = 0; b < pool_seq.size(); ++b) {
                if (pool_seq[b] == ubatch->seq_id[i][0] && pool_last[b] <= i) {
                    mask[i*n_pool + b] = ggml_fp32_to_fp16(0.0f);
                }
            }
        }

        ggml_backend_tensor_set(pool_mask,    mask.data(), 0, ggml_nbytes(pool_mask));
        ggml_backend_tensor_set(pool_idxs,    pidx.data(), 0, ggml_nbytes(pool_idxs));
        ggml_backend_tensor_set(tail_idxs,    tidx.data(), 0, ggml_nbytes(tail_idxs));
        ggml_backend_tensor_set(new_pool_pos, ppos.data(), 0, ggml_nbytes(new_pool_pos));
    }

    bool can_reuse(const llm_graph_params & params) override {
        // without memory, the shapes depend only on n_tokens
        if (mctx == nullptr) {
            return params.mctx == nullptr && pool_mask->ne[1] == params.ubatch.n_tokens;
        }

        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const bool want_only_k = (mctx->get_attn() != nullptr && mctx->get_attn()->get_spec_tree_n() > 0) ||
                                 want_dense_bypass(mctx, n_pool_dense_max);
        if (only_k_idxs != want_only_k) {
            return false;
        }
        if (only_k_idxs) {
            return k_idxs->ne[0] == params.ubatch.n_tokens &&
                   n_kv          == idx->get_n_kv();
        }

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv
        res &= n_kv              == idx->get_n_kv();
        res &= n_new             == mctx->get_n_kpool_new();
        res &= n_top_pool        == effective_top_k_pools(n_pool_dense_max, mctx->get_n_kpool_ub(), mctx->get_n_kpool());
        res &= n_group           == sel_group(params.cparams, params.ubatch);

        return res;
    }

    // length of the cell lists in whole flash attention tiles: n_group times one token's selection, which bounds the
    // union of the group's picked blocks plus each token's own tail. a list then takes the same bytes at every group
    // size, so the prompt-size reserve graph covers them all
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    // with few tokens per sequence (decode, drafts) each token has its own list, a prompt shares one list per 8 tokens,
    // the query tile of the flash attention kernels
    // every graph takes the lists, at any cache size: a graph of another shape replaces the reserved allocation, and
    // the growing graphs of a prompt then re-plan it at every ubatch
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch) {
        if (!cparams.flash_attn || !cparams.fused_kv_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        return ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64 ? 1 : 8;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    const uint32_t n_pool_dense_max = 0;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_top_pool = 0; // active top-k pool budget (supports adaptive QSA widening)
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t n_group = 0; // see sel_group
    bool only_k_idxs = false;
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool            = hparams.indexer_kpool;
    const uint32_t n_pool           = mctx_hyb->get_n_kpool();
    const uint32_t n_pool_dense_max = kpool > 0 ? (hparams.indexer_top_k / kpool) : 0;

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool, n_pool_dense_max);

    inp->k_idxs      = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->only_k_idxs = (mctx_hyb->get_attn() != nullptr && mctx_hyb->get_attn()->get_spec_tree_n() > 0) ||
                       llm_graph_input_kpool::want_dense_bypass(mctx_hyb, n_pool_dense_max);
    if (inp->only_k_idxs) {
        inp->n_kv = mctx_idx->get_n_kv();
        return (llm_graph_input_kpool *) res->add_input(std::move(inp));
    }
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_kv  = mctx_idx->get_n_kv();
    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks (with optional adaptive QSA widening) plus the tail
    inp->n_top_pool = llm_graph_input_kpool::effective_top_k_pools(
            hparams.indexer_top_k / kpool, mctx_hyb->get_n_kpool_ub(), n_pool);
    inp->n_sel = kpool*inp->n_top_pool + kpool - 1;
    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch);

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// same inputs without memory: one block per kpool tokens, new_pool_pos holds the position of each block
llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool_no_mem() {
    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = std::max<uint32_t>(n_tokens / kpool, 1);

    auto inp = std::make_unique<llm_graph_input_kpool>(nullptr, kpool);

    inp->pool_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask    = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs    = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*n_pool);
    for (ggml_tensor * t : { inp->pool_idxs, inp->pool_mask, inp->tail_idxs, inp->new_pool_pos }) {
        ggml_set_input(t);
        ggml_build_forward_expand(gf, t);
    }

    // padded as build_attn_inp_no_cache() does, the padded cells are never selected
    inp->n_kv       = GGML_PAD(n_tokens, 256);
    inp->n_top_pool = llm_graph_input_kpool::effective_top_k_pools(hparams.indexer_top_k / kpool, n_pool, n_pool);
    inp->n_sel      = kpool*inp->n_top_pool + kpool - 1;

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// the cells that ggml_top_k_mask keeps, as one list per group of n_group rows for ggml_flash_attn_ext_rows
// internal op "ggml_internal_top_k_rows", see ggml_compute_forward_top_k_rows in ggml-cpu/ops.cpp
//
// top_k, score, blocks, extra: as in ggml_top_k_mask
// type I32: [n_res, ceil(ne1/n_group), ne2, ne3] the cells of the picks that are live in any row of the group, in pick
//           order, then the extra cells of each row of the group, then padding. dead picks, cells out of [0, n_kv)
//           and the padding are -1
// F16, F32: [n_res, ceil(ne1/n_group)*n_group, ne2, ne3] the mask of each row over its group's list: 0 where the entry
//           is a cell of a live pick of the row or one of its own extra cells, else -inf. the rows past ne1 that
//           complete the last group are -inf
// a cell that is listed twice is attended twice, the picks and the extra cells of a row must not overlap
static ggml_tensor * qsa_top_k_rows(
        ggml_context * ctx,
         ggml_tensor * top_k,
         ggml_tensor * score,
         ggml_tensor * blocks,
         ggml_tensor * extra,
             int64_t   n_kv,
             int64_t   n_res,
             int64_t   n_group,
           ggml_type   type) {
    GGML_ASSERT(type == GGML_TYPE_I32 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32 && score->type == GGML_TYPE_F32);
    GGML_ASSERT(blocks->type == GGML_TYPE_I32 && extra->type == GGML_TYPE_I32);
    GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    GGML_ASSERT(blocks->ne[1] == score->ne[0] && blocks->ne[2] == 1 && blocks->ne[3] == 1);
    GGML_ASSERT(n_kv > 0 && n_kv <= INT32_MAX);
    // a group marks its rows in the bits of one 32-bit word per pick
    GGML_ASSERT(n_group >= 1 && n_group <= 32);
    GGML_ASSERT(n_res >= std::min(blocks->ne[1], n_group*top_k->ne[0])*blocks->ne[0] + n_group*extra->ne[0]);

    const int64_t n_grp1 = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t ne1    = type == GGML_TYPE_I32 ? n_grp1 : n_grp1*n_group;

    ggml_tensor * args[] = { top_k, score, blocks, extra };
    ggml_tensor * res = ggml_custom_4d(ctx, type, n_res, ne1, top_k->ne[2], top_k->ne[3], args, 4,
            nullptr, GGML_N_TASKS_MAX, const_cast<char *>("ggml_internal_top_k_rows"));
    const int32_t params[2] = { (int32_t) n_kv, (int32_t) n_group };
    memcpy(&res->op_params[GGML_INTERNAL_OP_PARAMS], params, sizeof(params));

    return res;
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
// returns the selection mask over the n_kv cells, or with row lists (inp_kpool->n_group > 0) the mask of each row
// over its group's list, and sets *sel_rows to the lists
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members; kpool is small, so summing slices beats a transpose plus sum_rows
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : ggml_cont(ctx0, slice);
    }
    pooled_new = ggml_scale(ctx0, pooled_new, 1.0f/(float) kpool);
    pooled_new = build_norm(pooled_new, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, then gather all n_pool of them by cell:
    // the older pools come from the rows earlier ubatches wrote
    ggml_build_forward_expand(gf, kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep));

    ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    cb(pooled, "indexer_k", il);

    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, sel_rows, il);
}

// same as build_qsa_sel, without memory: the ubatch holds the whole sequence
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel_no_mem(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_mask->ne[0];

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // zero rows up to the n_kv sentinel of the padded blocks
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    k_raw = ggml_pad(ctx0, k_raw, 0, inp_kpool->n_kv + 1 - n_tokens, 0, 0);
    cb(k_raw, "indexer_k_raw", il);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_raw, ggml_reshape_1d(ctx0, inp_kpool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_pool);

    ggml_tensor * pooled = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_pool, rows->nb[2], i*rows->nb[1]);
        pooled = pooled ? ggml_add(ctx0, pooled, slice) : ggml_cont(ctx0, slice);
    }
    pooled = ggml_scale(ctx0, pooled, 1.0f/(float) kpool);
    pooled = build_norm(pooled, model.layers[il].index_k_norm, nullptr, LLM_NORM_RMS, il);

    pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
    pooled = build_rope(pooled, inp_kpool->new_pool_pos, il);
    cb(pooled, "indexer_k", il);

    // n_group is 0 without memory, so there are no row lists
    return build_qsa_mask(inp_kpool, pooled, cur, inp_pos, nullptr, il);
}

// score the pooled keys [idx_dim, 1, n_pool], keep the top blocks and the tail
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_mask(
        llm_graph_input_kpool * inp_kpool,
        ggml_tensor *           pooled,
        ggml_tensor *           cur,
        ggml_tensor *           inp_pos,
        ggml_tensor **          sel_rows,
        int                     il) {
    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = pooled->ne[2];

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    ggml_tensor * weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    ggml_tensor * score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = inp_kpool->n_top_pool > 0
            ? (int64_t) inp_kpool->n_top_pool
            : std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(sel_rows != nullptr);
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        *sel_rows = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32); // [n_res, n_groups]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = qsa_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, type_mask); // [n_res, n_groups*n_group]
        cb(sel, "indexer_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        ggml_tensor * keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (sel_rows) {
        // one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_group  = sel->ne[1]/sel_rows->ne[1];
        const int64_t n_tokens = q->ne[2];
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*sel_rows->ne[1]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, sel_rows->ne[1]);
        cb(sel, "kq_mask_qsa", il);

        // pad the queries to whole groups, the padding rows see no cells and are dropped
        // decode pads by 0 rows: every graph then has the nodes of the reserved prompt graph and reuses its allocation,
        // where a view of q in place of the pad would let q's memory be reused before the attention reads it
        q = ggml_pad(ctx0, q, 0, 0, n_group*sel_rows->ne[1] - n_tokens, 0);
        cb(q, "q_qsa", il);

        cur = build_attn_mha(q, k, v, sel, sel_rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, sel, nullptr, nullptr, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = nullptr;
    if (qsa && inp_kpool->only_k_idxs && mctx_hyb) {
        // Persist raw indexer keys for the tree nodes into mem_idx while running exact tree-causal attention
        const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
        const int64_t idx_dim = hparams.indexer_head_size;
        ggml_tensor * k_raw  = build_lora_mm(model.layers[il].index_k_proj, cur);
        ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));
    } else if (qsa) {
        sel = mctx_hyb ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il) : build_qsa_sel_no_mem(inp_kpool, cur, inp_pos, il);
    }

    // Each query head packs the query and gate together.
    auto [Qcur_full, Kcur, Vcur] = build_qkv(model.layers[il], cur,
            n_embd_head * 2, n_head,
            n_embd_head,     n_head_kv,
            n_embd_head,     n_head_kv,
            il, false);
    cb(Qcur_full, "Qcur_full", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);
    ggml_build_forward_expand(gf, Qcur_full);
    ggml_build_forward_expand(gf, Kcur);
    ggml_build_forward_expand(gf, Vcur);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (inp == nullptr) {
        // no memory: the selection is the mask over the tokens of the ubatch, padded to n_kv
        GGML_ASSERT(sel != nullptr);
        const int64_t n_kv_pad = sel->ne[0] - Kcur->ne[2];
        Kcur = ggml_pad(ctx0, Kcur, 0, 0, n_kv_pad, 0);
        Vcur = ggml_pad(ctx0, Vcur, 0, 0, n_kv_pad, 0);
        cur = build_attn_mha(Qcur, Kcur, Vcur, sel, nullptr, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il);
    } else if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    // the sigmoid reads the strided gate view in place: gate the attention output per head
    cur = ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, cur, gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp ? inp->mctx : nullptr;

    // without memory, the ubatch is one sequence that starts from a zero state
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(!inp || ubatch.equal_seqs());
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);

    auto qkvz = build_qkvz(cur, n_seq_tokens, n_seqs, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);
    ggml_build_forward_expand(gf, qkv_mixed);
    ggml_build_forward_expand(gf, z);
    ggml_build_forward_expand(gf, beta);
    ggml_build_forward_expand(gf, alpha);

    beta = ggml_sigmoid(ctx0, beta);
    cb(beta, "beta_sigmoid", il);

    ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
    ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
    cb(alpha_softplus, "a_softplus", il);

    ggml_tensor * gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
    cb(gate, "gate", il);

    gate = ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs);

    ggml_tensor * conv_states_all = mctx_cur ? mctx_cur->get_r_l(il) : nullptr;
    ggml_tensor * ssm_states_all  = mctx_cur ? mctx_cur->get_s_l(il) : nullptr;

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
            conv_kernel_size - 1, conv_channels, il);

    ggml_tensor * state = nullptr;
    if (inp) {
        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);
    } else {
        state = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, hparams.n_embd_s()*n_seqs), 0.0f);
    }
    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    ggml_tensor * conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
    if (mctx_cur && n_seqs == 1 && mctx_cur->get_spec_tree_n() > 0 && mctx_cur->get_spec_tree_n() == n_seq_tokens) {
        const int32_t nt = mctx_cur->get_spec_tree_n();
        std::vector<int32_t> rec_buf;
        const int32_t * rec_p = llm_resolve_recurrent_tree_parents(mctx_cur->get_spec_tree_parents(), nt, rec_buf);
        ggml_set_tree_parents(conv_output_proper, rec_p, nt);
        if (inp) {
            inp->tree_conv_nodes.push_back({ conv_output_proper, 1 });
        }
    }
    cb(conv_output_proper, "conv_output_raw", il);

    ggml_tensor * conv_output_silu = ggml_silu(ctx0, conv_output_proper);
    cb(conv_output_silu, "conv_output_silu", il);

    ggml_tensor * conv_qkv_mix = conv_output_silu;

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
    k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = nullptr;
    if (inp) {
        output = build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);
    } else {
        output = build_delta_net(q_conv, k_conv, v_conv, gate, beta, state).first;
    }

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output);
    cb(cur, "linear_attn_out", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL,
            model.layers[il].ffn_gate, NULL,
            model.layers[il].ffn_down, NULL,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            model.layers[il].ffn_gate_inp,
            model.layers[il].ffn_up_exps,
            model.layers[il].ffn_gate_exps,
            model.layers[il].ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, model.layers[il].ffn_gate_up_exps);
    cb(moe_out, "ffn_moe_out", il);

    // shared experts, as in the Qwen3Next reference
    if (model.layers[il].ffn_up_shexp != nullptr) {
        ggml_tensor * ffn_shexp =
            build_ffn(cur,
                model.layers[il].ffn_up_shexp, NULL,
                model.layers[il].ffn_gate_shexp, NULL,
                model.layers[il].ffn_down_shexp, NULL,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(model.layers[il].ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);

        cur = ggml_add(ctx0, moe_out, ffn_shexp);
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = params.mctx ? static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn() : nullptr;
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok), or in the ubatch if there is no memory
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    if (mctx) {
        // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
        mctx->get_prev_tokens(*ubatch, n_prev, prev);
        // For a single-sequence speculative tree, walk parents[] instead of linear positions!
        if (ubatch->n_seqs == 1 && mctx->get_spec_tree_n() == n_tokens) {
            std::vector<int32_t> rec_buf;
            const int32_t * tp = llm_resolve_recurrent_tree_parents(mctx->get_spec_tree_parents(), (int32_t) n_tokens, rec_buf);
            for (int64_t u = 1; u < n_tokens; ++u) {
                const int32_t p = tp[u];
                if (p < 0) {
                    continue;
                }
                for (int64_t j = 0; j + 1 < n_prev; ++j) {
                    prev[u * n_prev + j] = prev[p * n_prev + j + 1];
                }
                if (n_prev > 0) {
                    prev[u * n_prev + n_prev - 1] = tok_of(p);
                }
            }
        }
    } else {
        // the ubatch holds the whole sequences, in order
        prev.assign(n_tokens*n_prev, LLAMA_TOKEN_NULL);
        std::map<llama_seq_id, std::vector<llama_token>> hist;
        for (int64_t i = 0; i < n_tokens; ++i) {
            auto & h = hist[ubatch->seq_id[i][0]];
            std::copy(h.begin(), h.end(), prev.begin() + i*n_prev + (n_prev - (int64_t) h.size()));
            h.push_back(tok_of(i));
            if ((int64_t) h.size() > n_prev) {
                h.erase(h.begin());
            }
        }
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    // without memory, the history is zero
    if (inp == nullptr) {
        ggml_tensor * state = ggml_fill(ctx0, ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, state_cols, channels, x->ne[2]), 0.0f);
        return ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);
    }

    if (cparams.rs_replay) {
        return build_conv_state_replay(inp, conv_states_all, x, state_cols, channels, il);
    }

    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb ? mctx_hyb->get_attn() : nullptr);

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows = ple_inp->rows;
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, model.per_layer_tok_embd, rows);
    if (model.per_layer_tok_embd && model.per_layer_tok_embd->buffer &&
            ggml_backend_buffer_is_host(model.per_layer_tok_embd->buffer) &&
            sched && backend_cpu) {
        ggml_backend_sched_set_tensor_backend(sched, emb, backend_cpu);
    }
    if (model.per_layer_tok_embd_s) {
        emb = ggml_scale(ctx0, emb, model.per_layer_tok_embd_scale);
    }
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    // without memory, the ubatch is one sequence
    const int64_t n_seqs       = inp ? ubatch.n_seqs : 1;
    const int64_t n_seq_tokens = inp ? ubatch.n_seq_tokens : ubatch.n_tokens;

    // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
    ggml_tensor * padded = build_conv_state_at(inp, inp ? inp->mctx->get_p_l(il) : nullptr,
            ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
            hist, hc_dim, il);

    ggml_tensor * w = model.layers[il].ple_conv1d;

    ggml_tensor * conv_out;
    if (inp && n_seqs == 1 && inp->mctx->get_spec_tree_n() > 0 && inp->mctx->get_spec_tree_n() == n_seq_tokens) {
        ggml_tensor * w2d = ggml_reshape_2d(ctx0, w, kern, hc_dim);
        if (w2d->type != GGML_TYPE_F32 && w2d->type != GGML_TYPE_F16) {
            w2d = ggml_cast(ctx0, w2d, GGML_TYPE_F32);
        }
        conv_out = ggml_ssm_conv(ctx0, padded, w2d);
        {
            const int32_t nt = inp->mctx->get_spec_tree_n();
            std::vector<int32_t> rec_buf;
            const int32_t * rec_p = llm_resolve_recurrent_tree_parents(inp->mctx->get_spec_tree_parents(), nt, rec_buf);
            ggml_set_tree_parents_dilated(conv_out, rec_p, nt, (int32_t) dil);
        }
        inp->tree_conv_nodes.push_back({ conv_out, (int32_t) dil });
    } else if (cparams.fused_conv_2d_dw) {
        // each channel is an image of one row, so the direct depthwise conv does the whole convolution in one op
        ggml_tensor * img = ggml_reshape_4d(ctx0, padded, padded->ne[0], 1, hc_dim, n_seqs);
        ggml_tensor * knl = ggml_reshape_4d(ctx0, w, kern, 1, 1, hc_dim);
        ggml_tensor * y   = ggml_conv_2d_dw_direct(ctx0, knl, img, 1, 1, 0, 0, dil, 1);
        res->add_fused_node({LLM_FUSED_OP_CONV_2D_DW, y, il});

        // [n_seq_tokens, hc_dim, n_seqs] -> [hc_dim, n_seq_tokens, n_seqs]
        conv_out = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_3d(ctx0, y, n_seq_tokens, hc_dim, n_seqs)));
    } else {
        // some backends have no dilated depthwise conv, so they keep the im2col + mul_mat form
        ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
        ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
        ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
        ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
        ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
        y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
        conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}
