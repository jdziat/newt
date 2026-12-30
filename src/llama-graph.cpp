#include "llama-graph.h"
#include "llama-dynaexq-gguf.h"
#include "llama-ep.h"
#include <mutex>
#include "ggml-opt.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-moe-cache.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-model.h"
#include "llama-sampler.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-kv-cache-msa.h"
#include "llama-kv-cache-dsv4.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>

// dedup helpers

static ggml_tensor * build_attn_inp_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        bool force_f16 = false) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    // flash attention and the lightning indexer require an f16 mask
    const auto type = (cparams.flash_attn || force_f16) ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool can_reuse_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;
    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static bool can_reuse_attn_mask(
        const llm_attn_mask & attn_mask,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    const bool disable_kv_rows = mctx->has_kv_exact() || mctx->has_duo_attn() || mctx->has_2kb();
    const uint32_t n_kv_rows = (!disable_kv_rows && cparams.fused_kv_rows && cparams.kv_unified) ? mctx->get_n_kv_rows() : 0;
    const uint32_t n_slices  = llama_kv_cache::get_n_kv_slices(ubatch);
    const auto     n_tokens  = ubatch.n_tokens;

    // the current ubatch uses rows only when rows are enabled and it can split into streams
    const bool use_rows = n_kv_rows > 0 && n_slices > 0;

    // the previous mask and the current ubatch must agree on the layout
    if (use_rows != (attn_mask.rows != nullptr)) {
        return false;
    }

    if (!use_rows) {
        return can_reuse_kq_mask(attn_mask.raw, mctx, ubatch, cparams);
    }

    bool res = true;
    res &= attn_mask.n_kv == mctx->get_n_kv();
    res &= attn_mask.rows->ne[0] == n_kv_rows;
    res &= attn_mask.rows->ne[1] == n_slices;
    res &= attn_mask.raw->ne[0] == n_kv_rows;
    res &= attn_mask.raw->ne[1] == n_tokens/n_slices;
    res &= attn_mask.raw->ne[3] == n_slices;

    return res;
}

// KQ mask over the cell lists of kv_rows, or over the whole cache if kv_rows is not used
static llm_attn_mask build_attn_inp_attn_mask(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams) {
    llm_attn_mask attn_mask;

    attn_mask.n_kv = mctx->get_n_kv();

    const bool disable_kv_rows = mctx->has_kv_exact() || mctx->has_duo_attn() || mctx->has_2kb();
    const uint32_t n_kv_rows = (!disable_kv_rows && cparams.fused_kv_rows && cparams.kv_unified) ? mctx->get_n_kv_rows() : 0;

    if (n_kv_rows == 0) {
        attn_mask.rows = nullptr;
        attn_mask.raw = build_attn_inp_kq_mask(ctx, mctx, ubatch, cparams);
    } else {
        const uint32_t n_slices = llama_kv_cache::get_n_kv_slices(ubatch);

        attn_mask.rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv_rows, n_slices);
        ggml_set_input(attn_mask.rows);
        ggml_set_name(attn_mask.rows, "attn_inp_kv_rows");

        attn_mask.raw = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv_rows, ubatch.n_tokens/n_slices, 1, n_slices);
        ggml_set_input(attn_mask.raw);
        ggml_set_name(attn_mask.raw, "attn_inp_kq_mask");
    }

    return attn_mask;
}

// impl

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd_row && embd_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd_rows, ubatch->embd_row, 0, n_tokens*ggml_element_size(embd_rows));
    }

    if (ubatch->embd && embd && !ubatch->is_mixed()) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (ubatch->is_mixed() && embd) {
        GGML_ASSERT(mixed_tokens && mixed_slots && mixed_embd && "mixed token/embd ubatch is not supported here");

        std::vector<int32_t> ids;
        std::vector<int64_t> slots;
        for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
            if (!ubatch->type[i]) {
                ids.push_back(ubatch->token[i]);
                slots.push_back(i);
            }
        }
        GGML_ASSERT((int64_t) ids.size() == mixed_tokens->ne[0]);
        GGML_ASSERT(n_embd == mixed_embd->ne[0]);

        ggml_backend_tensor_set(mixed_tokens, ids.data(),    0, ggml_nbytes(mixed_tokens));
        ggml_backend_tensor_set(mixed_slots,  slots.data(),  0, ggml_nbytes(mixed_slots));
        ggml_backend_tensor_set(mixed_embd,   ubatch->embd,  0, ggml_nbytes(mixed_embd));
    }

    if (scale_rows) {
        const int64_t n_tokens = ubatch->n_tokens;

        std::vector<float> data(n_tokens);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[i]);
            data[i] = is_embd ? 1.0f : scale_tok;
        }
        ggml_backend_tensor_set(scale_rows, data.data(), 0, ggml_nbytes(scale_rows));
    }
}

// number of token rows of the mixed path, a non-mixed ubatch is sized for the worst case
static int64_t llm_graph_n_tok_rows(const llama_ubatch & ubatch) {
    if (!ubatch.is_mixed()) {
        return ubatch.n_tokens;
    }
    int64_t n = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        n += !ubatch.type[i];
    }
    return n;
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);
    res &= (!mixed_tokens) || mixed_tokens->ne[0] == llm_graph_n_tok_rows(params.ubatch);
    res &= (!mixed_embd)   || mixed_embd->ne[1]   == params.ubatch.n_tokens;
    res &= (!scale_rows) || scale_rows->ne[1] == params.ubatch.n_tokens;
    res &= (!params.ubatch.embd_row) || (embd_rows && embd_rows->ne[0] == params.ubatch.n_tokens);

    return res;
}

void llm_graph_input_hidden::set_input(const llama_ubatch * ubatch) {
    const size_t n = (size_t) hidden->ne[0] * ubatch->n_tokens;
    if (cross->v_hidden.size() != n) {
        // one ubatch per decode: the rows are taken in batch order
        GGML_ABORT("hidden input: %zu values set with llama_set_input_hidden, the ubatch needs %zu (n_embd %lld x %u tokens; "
                   "the batch must fit one ubatch)", cross->v_hidden.size(), n, (long long) hidden->ne[0], ubatch->n_tokens);
    }
    ggml_backend_tensor_set(hidden, cross->v_hidden.data(), 0, n * sizeof(float));
}

bool llm_graph_input_hidden::can_reuse(const llm_graph_params & params) {
    return hidden->ne[1] == params.ubatch.n_tokens;
}


void llm_graph_input_embd_h::set_input(const llama_ubatch * ubatch) {
    ASSERT_EMBD_OR_TOKEN(*ubatch);

    const int64_t n_tokens = ubatch->n_tokens;

    if (ubatch->token) {
        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    } else {
        // note: mtmd embedding input goes through here
        GGML_ASSERT(ubatch->embd);
        GGML_ASSERT(n_embd == embd->ne[0]);

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }

    if (h_rows) {
        GGML_ASSERT(ubatch->data && ubatch->data->embd_state_row.size() == (size_t) n_tokens);
        ggml_backend_tensor_set(h_rows, ubatch->data->embd_state_row.data(), 0, n_tokens*ggml_element_size(h_rows));
        return;
    }

    GGML_ASSERT(ubatch->embd_state && "this graph requires a state embedding, see llama_batch_ext_set_embd_state()");
    GGML_ASSERT(n_embd_state == h->ne[0]);

    ggml_backend_tensor_set(h, ubatch->embd_state, 0, n_tokens*n_embd_state*ggml_element_size(h));
}

bool llm_graph_input_embd_h::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token)      || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)       || (embd   && embd->ne[1]   == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd_state) || (h      && h->ne[1]      == params.ubatch.n_tokens);

    const bool has_rows = params.ubatch.data && !params.ubatch.data->embd_state_row.empty();
    res &= has_rows == (h_rows != nullptr);
    res &= !has_rows || h_rows->ne[0] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_batch_idxs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ubatch->data && ubatch->data->batch_idxs.size() == (size_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(idxs->buffer));

    int64_t * data = (int64_t *) idxs->data;
    for (int64_t i = 0; i < n_tokens; ++i) {
        data[i] = ubatch->data->batch_idxs[i];
    }
}

bool llm_graph_input_batch_idxs::can_reuse(const llm_graph_params & params) {
    return idxs->ne[0] == params.ubatch.n_tokens;
}

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        if (ubatch->zaya_sf_n_verify > 0 && ubatch->n_seqs == 1 && n_pos_per_embd == 1 &&
                   n_tokens > (int64_t) ubatch->zaya_sf_n_verify) {
            // ZAYA1.5 Single-Forward: verify rows [0..n_v-1] keep [P..P+n_v-1];
            // canvas rows [n_v..n_tokens-1] carry KV pos P+n_v+k for clean seq_rm rollback
            // but use RoPE pos P+1+k matching the next-block masked positions.
            std::vector<llama_pos> pos_data((size_t) n_tokens);
            const llama_pos p_anchor = ubatch->pos[0];
            for (int64_t i = 0; i < n_tokens; ++i) {
                pos_data[(size_t) i] = (i < (int64_t) ubatch->zaya_sf_n_verify)
                    ? ubatch->pos[i]
                    : (p_anchor + 1 + (llama_pos) (i - (int64_t) ubatch->zaya_sf_n_verify));
            }
            ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size() * ggml_element_size(pos));
            return;
        }
        const bool has_embd = ubatch->is_mixed() || ubatch->token == nullptr;
        if (rope_section_order == LLAMA_ROPE_SECTION_ORDER_TYXZ || !has_embd) {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
            return;
        }

        // input is always [t, y, x, z]
        // token entries are expanded by the batch to [p, p, p, 0]
        GGML_ASSERT(n_pos_per_embd == 4);

        // slot index per section, slots are t = 0, y = 1, x = 2, z = 3
        std::array<int64_t, 4> slot_of_section = { 0, 1, 2, 3 };
        switch (rope_section_order) {
            case LLAMA_ROPE_SECTION_ORDER_TYXZ: break;
            case LLAMA_ROPE_SECTION_ORDER_ZYXT: slot_of_section = { 3, 1, 2, 0 }; break;
            default: GGML_ABORT("unsupported rope section order");
        }

        std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
        for (int64_t i = 0; i < n_tokens; ++i) {
            const bool is_embd = ubatch->is_mixed() ? ubatch->type[i] != 0 : true;
            for (int64_t s = 0; s < 4; ++s) {
                const int64_t slot = is_embd ? slot_of_section[s] : s;
                pos_data[s*n_tokens + i] = ubatch->pos[slot*n_tokens + i];
            }
        }
        ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
    }
}

bool llm_graph_input_pos::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= pos->ne[0] == params.ubatch.n_tokens*n_pos_per_embd;

    return res;
}

void llm_graph_input_attn_temp::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && attn_scale) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(f_attn_temp_scale != 0.0f);
        GGML_ASSERT(n_attn_temp_floor_scale != 0);

        std::vector<float> attn_scale_data(n_tokens, 0.0f);
        if (attn_temp_pow) {
            // (1 + (pos + offset) / length) ^ power
            for (int i = 0; i < n_tokens; ++i) {
                const double pos = ubatch->pos[i];
                attn_scale_data[i] = (float) std::exp((double) f_attn_temp_scale *
                    std::log1p((pos + f_attn_temp_offset) / (double) n_attn_temp_floor_scale));
            }
        } else {
            for (int i = 0; i < n_tokens; ++i) {
                const float pos = ubatch->pos[i];
                attn_scale_data[i] = std::log(
                    std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
                ) * f_attn_temp_scale + 1.0;
            }
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
}

bool llm_graph_input_attn_temp::can_reuse(const llm_graph_params & params) {
    // only the power form opts in; the log form keeps no reuse
    return attn_temp_pow && attn_scale != nullptr && attn_scale->ne[2] == params.ubatch.n_tokens;
}

void llm_graph_input_pos_bucket::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        const int64_t n_tokens = ubatch->n_tokens;

        GGML_ASSERT(ggml_backend_buffer_is_host(pos_bucket->buffer));
        GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

        int32_t * data = (int32_t *) pos_bucket->data;

        for (int j = 0; j < n_tokens; ++j) {
            for (int i = 0; i < n_tokens; ++i) {
                data[j*n_tokens + i] = llama_relative_position_bucket(ubatch->pos[i], ubatch->pos[j], hparams.n_rel_attn_bkts, true);
            }
        }
    }
}

void llm_graph_input_pos_bucket_kv::set_input(const llama_ubatch * ubatch) {
    if (pos_bucket) {
        mctx->set_input_pos_bucket(pos_bucket, ubatch);
    }
}

void llm_graph_input_out_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(out_ids);

    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(out_ids->buffer));
    int32_t * data = (int32_t *) out_ids->data;

    if (n_outputs == n_tokens) {
        for (int i = 0; i < n_tokens; ++i) {
            data[i] = i;
        }

        return;
    }

    GGML_ASSERT(ubatch->output);

    int n_outputs = 0;

    for (int i = 0; i < n_tokens; ++i) {
        if (ubatch->output[i]) {
            data[n_outputs++] = i;
        }
    }
}

bool llm_graph_input_out_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= n_outputs == params.n_outputs;

    return res;
}

void llm_graph_input_moe_ids::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(ggml_backend_buffer_is_host(ids->buffer));

    const int64_t n_used   = ids->ne[0];
    const int64_t n_tokens = ids->ne[1];

    // seed from the position: new ids for each step, also when the graph is rebuilt
    std::mt19937 rng(ubatch->pos ? (uint32_t) ubatch->pos[0] : 0);

    std::vector<int32_t> perm(n_expert);
    std::iota(perm.begin(), perm.end(), 0);

    int32_t * data = (int32_t *) ids->data;

    // partial Fisher-Yates: n_used distinct experts per token
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t j = 0; j < n_used; ++j) {
            std::swap(perm[j], perm[j + rng() % (n_expert - j)]);
            data[i*n_used + j] = perm[j];
        }
    }
}

bool llm_graph_input_moe_ids::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= ids->ne[1] == params.ubatch.n_tokens;

    return res;
}

bool llm_graph_pools_spans(const llama_cparams & cparams) {
    return cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST);
}

uint32_t llm_graph_n_spans_max(const llama_cparams & cparams) {
    // without pooling, only decision heads read spans
    return llm_graph_pools_spans(cparams) ? LLAMA_MAX_POOL_SPANS : LLAMA_MAX_DECISION_SPANS;
}

uint32_t llm_graph_n_spans(const llama_cparams & cparams, uint32_t n_tokens) {
    return std::min(n_tokens, llm_graph_n_spans_max(cparams));
}

int64_t llm_graph_n_pooled(const llama_cparams & cparams, const llama_ubatch & ubatch) {
    return llm_graph_pools_spans(cparams) ? std::max<int64_t>(llm_graph_n_spans_max(cparams), cparams.n_seq_max) : ubatch.n_seqs_unq;
}

std::vector<llama_ubatch_span> llm_graph_pooling_spans(const llama_cparams & cparams, const llama_ubatch & ubatch) {
    return llm_graph_pools_spans(cparams) ? llama_ubatch_get_spans(ubatch) : std::vector<llama_ubatch_span>();
}

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings   &&
       (cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK )) {

        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;

        memset(mean->data, 0, ggml_nbytes(mean));

        const auto spans = llm_graph_pooling_spans(cparams, *ubatch);
        if (!spans.empty()) {
            GGML_ASSERT((int64_t) spans.size() <= mean->ne[1]);
            for (size_t s = 0; s < spans.size(); ++s) {
                for (int32_t i = spans[s].start; i < spans[s].end; ++i) {
                    data[s*n_tokens + i] = 1.0f/float(spans[s].end - spans[s].start);
                }
            }
            return;
        }

        std::vector<uint64_t> sums(n_seqs_unq, 0);
        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                sums[seq_idx] += ubatch->n_seq_tokens;
            }
        }

        std::vector<float> div(n_seqs_unq, 0.0f);
        for (int s = 0; s < n_seqs_unq; ++s) {
            const uint64_t sum = sums[s];
            if (sum > 0) {
                div[s] = 1.0f/float(sum);
            }
        }

        for (int i = 0; i < n_tokens; i += n_seq_tokens) {
            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                for (int j = 0; j < n_seq_tokens; ++j) {
                    data[seq_idx*n_tokens + i + j] = div[seq_idx];
                }
            }
        }
    }
}

void llm_graph_input_cls::set_input(const llama_ubatch * ubatch) {
    const int64_t n_tokens     = ubatch->n_tokens;
    const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

    if (cparams.embeddings && (
        cparams.pooling_type == LLAMA_POOLING_TYPE_CLS  ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_RANK ||
        cparams.pooling_type == LLAMA_POOLING_TYPE_LAST
    )) {
        GGML_ASSERT(cls);
        GGML_ASSERT(ggml_backend_buffer_is_host(cls->buffer));

        uint32_t * data = (uint32_t *) cls->data;

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && cparams.causal_attn)
        );

        memset(cls->data, 0, ggml_nbytes(cls));

        const auto spans = llm_graph_pooling_spans(cparams, *ubatch);
        if (!spans.empty()) {
            GGML_ASSERT((int64_t) spans.size() <= cls->ne[0]);
            for (size_t s = 0; s < spans.size(); ++s) {
                data[s] = last ? spans[s].end - 1 : spans[s].start;
            }
            return;
        }

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        for (int i = 0; i < n_tokens; ++i) {
            const llama_pos pos = ubatch->pos[i];

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id  = ubatch->seq_id[i][s];
                const int32_t      seq_idx = ubatch->seq_idx[seq_id];

                if (
                    (target_pos[seq_idx] == -1) ||
                    ( last && pos >= target_pos[seq_idx]) ||
                    (!last && pos <  target_pos[seq_idx])
                ) {
                    target_pos[seq_idx] = pos;
                    target_row[seq_idx] = i;
                }
            }
        }

        for (int s = 0; s < n_seqs_unq; ++s) {
            if (target_row[s] >= 0) {
                data[s] = target_row[s];
            }
        }
    }
}

void llm_graph_input_rs::set_input(const llama_ubatch * ubatch) {
    const int64_t n_rs = mctx->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }

    set_input_rep(mctx, ubatch);
}

// Resolve TiDAR bidirectional-block parent codes (parents[u] <= -2) into strictly causal
// recurrent tree parents for conv1d / GDN / GDP layers:
//   code = -(parents[u] + 2), bid = (code >> 10) & 0x1F, anchor = code & 0x3FF.
// First MASK token of block `bid` forks from verify node `anchor`; subsequent MASK tokens
// in the same block chain sequentially. Standard DDTree parents (>= -1) pass through unchanged.
const int32_t * llm_resolve_recurrent_tree_parents(
        const int32_t        * raw_parents,
        int32_t                n_tree,
        std::vector<int32_t> & buf) {
    if (!raw_parents || n_tree <= 0) {
        return raw_parents;
    }
    bool has_tidar = false;
    for (int32_t u = 0; u < n_tree; ++u) {
        if (raw_parents[u] <= -2) {
            has_tidar = true;
            break;
        }
    }
    if (!has_tidar) {
        return raw_parents;
    }
    buf.resize((size_t) n_tree);
    int32_t last_for_bid[32];
    std::fill(std::begin(last_for_bid), std::end(last_for_bid), -1);
    for (int32_t u = 0; u < n_tree; ++u) {
        const int32_t pu = raw_parents[u];
        if (pu >= -1) {
            buf[(size_t) u] = pu;
        } else {
            const int32_t code   = -(pu + 2);
            const int32_t bid    = (code >> 10) & 0x1F;
            const int32_t anchor = code & 0x3FF;
            int32_t rp = (last_for_bid[bid] >= 0) ? last_for_bid[bid] : anchor;
            if (rp >= u) {
                rp = u - 1;
            }
            buf[(size_t) u] = rp;
            last_for_bid[bid] = u;
        }
    }
    return buf.data();
}

void llm_graph_input_rs::set_input_tree(const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch) {
    if (ubatch->n_seqs != 1 || spec_tree_n <= 0) {
        return;
    }
    const int32_t n_tree_cur = mctx->get_spec_tree_n();
    if (n_tree_cur != spec_tree_n) {
        return;
    }
    const int32_t * raw_parents = mctx->get_spec_tree_parents();
    GGML_ASSERT(raw_parents != nullptr);
    std::vector<int32_t> resolved_buf;
    const int32_t * parents = llm_resolve_recurrent_tree_parents(raw_parents, spec_tree_n, resolved_buf);

    for (const auto & tc : tree_conv_nodes) {
        ggml_set_tree_parents_dilated(tc.first, parents, spec_tree_n, tc.second);
    }

    auto ancestor_idx = [&](int32_t u, int64_t lag, int64_t n_cols) -> int32_t {
        int32_t cur = u;
        int32_t past_steps = 0;
        for (int64_t s = 0; s < lag; ++s) {
            if (cur >= 0) {
                cur = parents[cur];
                if (cur < 0) {
                    past_steps = 1;
                }
            } else {
                past_steps++;
            }
        }
        return cur >= 0
            ? (int32_t) n_cols + cur
            : std::max<int32_t>(0, (int32_t) n_cols - past_steps);
    };

    if (tree_lag_ids && tree_lag_ids->buffer) {
        const int64_t n_conv = n_conv_ink;
        const int64_t n_cols = n_conv - 1;
        std::vector<int32_t> lag_data((size_t) spec_tree_n * (size_t) n_conv);
        for (int64_t lag = 0; lag < n_conv; ++lag) {
            for (int32_t u = 0; u < spec_tree_n; ++u) {
                lag_data[(size_t) lag * (size_t) spec_tree_n + (size_t) u] = ancestor_idx(u, lag, n_cols);
            }
        }
        ggml_backend_tensor_set(tree_lag_ids, lag_data.data(), 0, ggml_nbytes(tree_lag_ids));
    }

    if (tree_snap_ids && tree_snap_ids->buffer) {
        const int64_t n_cols = n_conv_ink - 1;
        std::vector<int32_t> snap_data((size_t) n_cols * (size_t) spec_tree_n);
        for (int32_t u = 0; u < spec_tree_n; ++u) {
            for (int64_t c = 0; c < n_cols; ++c) {
                const int64_t lag = (n_cols - 1) - c;
                snap_data[(size_t) u * (size_t) n_cols + (size_t) c] = ancestor_idx(u, lag, n_cols);
            }
        }
        ggml_backend_tensor_set(tree_snap_ids, snap_data.data(), 0, ggml_nbytes(tree_snap_ids));
    }
}

void llm_graph_input_rs::set_input_rep(const llama_memory_recurrent_context * mctx, const llama_ubatch * ubatch) {
    set_input_tree(mctx, ubatch);

    if (!has_rep) {
        return;
    }

    const int64_t n_seqs = ubatch->n_seqs;

    int32_t * reps = (int32_t *) rep_n->data;
    GGML_ASSERT(ggml_backend_buffer_is_host(rep_n->buffer));

    auto fill_cols = [&](ggml_tensor * cols_t) {
        if (!cols_t) {
            return;
        }
        GGML_ASSERT(ggml_backend_buffer_is_host(cols_t->buffer));
        const int64_t nc = cols_t->ne[0];
        int32_t * cols = (int32_t *) cols_t->data;
        for (int64_t s = 0; s < n_seqs; ++s) {
            const auto & tree_rep = mctx->get_rs_tree_rep(s);
            const int64_t n_rep = mctx->get_rs_rep(s);
            GGML_ASSERT(n_rep <= n_pend);
            if (!tree_rep.empty()) {
                GGML_ASSERT((int64_t) tree_rep.size() == n_rep);
                const int64_t total = nc + n_rep;
                for (int64_t c = 0; c < nc; ++c) {
                    const int64_t idx = total - nc + c;
                    cols[s*nc + c] = (idx < nc) ? (int32_t) idx : (int32_t) (nc + tree_rep[idx - nc]);
                }
            } else {
                for (int64_t c = 0; c < nc; ++c) {
                    cols[s*nc + c] = n_rep + c;
                }
            }
        }
    };

    for (int64_t s = 0; s < n_seqs; ++s) {
        const int64_t n_rep = mctx->get_rs_rep(s);
        GGML_ASSERT(n_rep <= n_pend);
        reps[s] = n_rep*n_rep_stride;
    }

    fill_cols(rep_cols_r);
    if (rep_cols_p && rep_cols_p != rep_cols_r) {
        fill_cols(rep_cols_p);
    }

    if (n_seqs == 1) {
        const auto & tree_rep = mctx->get_rs_tree_rep(0);
        const int32_t n_tree_cur = mctx->get_spec_tree_n();
        const int64_t n_steps = std::max<int64_t>(1, n_rep_stride);
        std::vector<int32_t> resolved_buf;
        std::vector<int32_t> p_exp;
        const bool have_tree = (spec_tree_n > 0 && n_tree_cur == spec_tree_n && (int64_t) spec_tree_n * n_steps <= GGML_TREE_MAX_NODES);
        const int32_t * rec_parents = nullptr;
        if (have_tree) {
            rec_parents = llm_resolve_recurrent_tree_parents(mctx->get_spec_tree_parents(), spec_tree_n, resolved_buf);
        }
        if (have_tree && n_steps > 1) {
            p_exp.resize((size_t) ((int64_t) spec_tree_n * n_steps), -1);
            for (int32_t u = 0; u < spec_tree_n; ++u) {
                const int32_t pu = rec_parents[u];
                p_exp[(size_t) (u * n_steps)] = (pu < 0) ? -1 : (pu * (int32_t) n_steps + (int32_t) (n_steps - 1));
                for (int64_t st = 1; st < n_steps; ++st) {
                    p_exp[(size_t) (u * n_steps + st)] = u * (int32_t) n_steps + (int32_t) (st - 1);
                }
            }
        }
        for (ggml_tensor * gdn : tree_gdn_nodes) {
            ggml_set_gdn_rep_indices_strided(gdn, tree_rep.empty() ? nullptr : tree_rep.data(), (int32_t) tree_rep.size(), (int32_t) n_steps);
            if (have_tree) {
                if (n_steps == 1) {
                    ggml_set_tree_parents(gdn, rec_parents, spec_tree_n);
                } else {
                    ggml_set_tree_parents(gdn, p_exp.data(), (int32_t) p_exp.size());
                }
            }
        }
    }
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();
    res &= rs_in_place == mctx->get_rs_in_place();

    const bool cur_direct_head = (mctx->get_n_rs() == 1 && params.ubatch.n_seqs == 1 && params.ubatch.n_tokens == 1 &&
                                  mctx->get_rs_z() < 0 && mctx->get_rs_in_place());
    res &= direct_head == cur_direct_head;

    const int32_t cur_spec_tree_n = (params.ubatch.n_seqs == 1 && mctx->get_spec_tree_n() > 0 &&
                                     mctx->get_spec_tree_n() == (int32_t) params.ubatch.n_seq_tokens)
                                        ? mctx->get_spec_tree_n()
                                        : 0;
    res &= (spec_tree_n == cur_spec_tree_n);

    return res;
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

template <typename T>
static void print_mask(const T * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swa_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
    LLAMA_LOG_DEBUG("%s: '0' = can attend, '∞' = masked\n", __func__);
    LLAMA_LOG_DEBUG("%s: Rows = query tokens, Columns = key/value tokens\n\n", __func__);

    LLAMA_LOG_DEBUG("    ");
    for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
        LLAMA_LOG_DEBUG("%2d", j);
    }
    LLAMA_LOG_DEBUG("\n");

    for (int i = 0; i < std::min((int64_t)20, n_tokens); ++i) {
        LLAMA_LOG_DEBUG(" %2d ", i);
        for (int j = 0; j < std::min((int64_t)20, n_kv); ++j) {
            float val = llama_cast<float>(data[i * n_kv + j]);
            if (val == -INFINITY) {
                LLAMA_LOG_DEBUG(" ∞");
            } else {
                LLAMA_LOG_DEBUG(" 0");
            }
        }
        LLAMA_LOG_DEBUG("\n");
    }
}

void llm_graph_input_attn_no_cache::set_input(const llama_ubatch * ubatch) {
    // Batch-parallel attention: fill a simple causal mask for one window.
    // The mask has shape [n_kv_mask, seq_len, 1, 1] and broadcasts across n_batch_attn
    // windows in ne[3]. No seq_id iteration needed since windows are isolated by batch dim.
    if (cparams.n_batch_attn > 1) {
        const int64_t seq_len = ubatch->n_tokens / cparams.n_batch_attn;

        const auto fill_causal_tensor = [&](ggml_tensor * mask_t, int n_swa, llama_swa_type swa_type) {
            GGML_ASSERT(mask_t);
            GGML_ASSERT(ggml_backend_buffer_is_host(mask_t->buffer));
            const int64_t n_kv_mask = mask_t->ne[0];
            const bool is_f16 = (mask_t->type == GGML_TYPE_F16);
            float * data_f32 = is_f16 ? nullptr : (float *) mask_t->data;
            ggml_fp16_t * data_f16 = is_f16 ? (ggml_fp16_t *) mask_t->data : nullptr;
            const ggml_fp16_t neg_inf_f16 = ggml_fp32_to_fp16(-INFINITY);
            const ggml_fp16_t zero_f16    = ggml_fp32_to_fp16(0.0f);
            for (int64_t i1 = 0; i1 < seq_len; ++i1) {
                for (int64_t i0 = 0; i0 < n_kv_mask; ++i0) {
                    const bool masked = (i0 >= seq_len)
                        || (cparams.causal_attn && i0 > i1)
                        || llama_hparams::is_masked_swa(n_swa, swa_type, (llama_pos) i0, (llama_pos) i1);
                    if (is_f16) {
                        data_f16[i1 * n_kv_mask + i0] = masked ? neg_inf_f16 : zero_f16;
                    } else {
                        data_f32[i1 * n_kv_mask + i0] = masked ? -INFINITY : 0.0f;
                    }
                }
            }
        };

        fill_causal_tensor(self_attn_mask.raw, 0, LLAMA_SWA_TYPE_NONE);
        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            fill_causal_tensor(self_attn_mask_swa.raw, hparams.n_swa, hparams.swa_type);
        }
        return;
    }

    const int64_t n_kv     = self_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](auto * data, int64_t ne, int n_swa, llama_swa_type swa_type, bool causal, const int32_t * scope) {
        using T = std::remove_reference_t<decltype(*data)>;
        std::fill(data, data + ne, llama_cast<T>(-INFINITY));

        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];
            const int32_t      g1 = scope ? scope[i1] : 0;

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];
                const int32_t   g0    = scope ? scope[i0] : 0;

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask other scopes, see llama_batch_ext_set_attn_scope()
                if (g0 != 0 && g1 != 0 && g0 != g1) {
                    continue;
                }

                // mask future tokens
                if (causal && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = llama_cast<T>(hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f);
            }
        }

        if (debug) {
            print_mask(data, n_tokens, n_kv, n_swa, swa_type);
        }
    };

    // see llama_non_causal_type
    const bool causal     = cparams.causal_attn;
    const bool causal_swa = cparams.causal_attn || hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY;

    GGML_ASSERT(self_attn_mask.raw);
    GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask.raw->buffer));
    if (self_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->attn_scope);
    } else {
        fill_mask((float       *) self_attn_mask.raw->data, ggml_nelements(self_attn_mask.raw), 0, LLAMA_SWA_TYPE_NONE, causal, ubatch->attn_scope);
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_attn_mask_swa.raw);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_attn_mask_swa.raw->buffer));
        if (self_attn_mask_swa.raw->type == GGML_TYPE_F16) {
            fill_mask((ggml_fp16_t *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        } else {
            fill_mask((float       *) self_attn_mask_swa.raw->data, ggml_nelements(self_attn_mask_swa.raw), hparams.n_swa, hparams.swa_type, causal_swa, nullptr);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    // the idxs are left unallocated when the KV cache is bypassed during training
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs, ubatch);
    }
    if (self_v_idxs && self_v_idxs->buffer) {
        mctx->set_input_v_idxs(self_v_idxs, ubatch);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    // (e.g. DFlash's KV-injection pass)
    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
    if (self_exact_idxs && self_exact_idxs->buffer) {
        mctx->set_input_exact_idxs(self_exact_idxs, ubatch);
    }
    if (self_exact_map && self_exact_map->buffer) {
        mctx->set_input_exact_map(self_exact_map);
    }
    if (self_duo_stream_mask && self_duo_stream_mask->buffer) {
        mctx->set_input_duo_stream_mask(self_duo_stream_mask, ubatch, cparams.causal_attn);
    }
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);
    if (self_exact_map) {
        res &= (self_exact_map->ne[0] == mctx->get_n_kv());
    }

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask, mctx, params.ubatch, params.cparams);

    return res;
}

llm_graph_input_attn_kv_msa::llm_graph_input_attn_kv_msa(
        const llama_hparams & hparams,
        const llama_cparams & cparams,
        const llama_kv_cache_msa_context * mctx) :
    llm_graph_input_attn_kv(hparams, cparams, mctx->get_base()),
    mctx_msa(mctx) {
}

void llm_graph_input_attn_kv_msa::set_input(const llama_ubatch * ubatch) {
    llm_graph_input_attn_kv::set_input(ubatch);

    if (self_k_idxs_idx) {
        mctx_msa->get_idx()->set_input_k_idxs(self_k_idxs_idx, ubatch);
    }
}

bool llm_graph_input_attn_kv_msa::can_reuse(const llm_graph_params & params) {
    mctx_msa = static_cast<const llama_kv_cache_msa_context *>(params.mctx);

    // the parent class operates on the base cache context
    this->mctx = mctx_msa->get_base();

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    if (self_k_idxs_idx) {
        res &= self_k_idxs_idx->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_attn_mask(self_attn_mask, this->mctx, params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa::set_input(const llama_ubatch * ubatch) {
    mctx->get_mla()->set_input_k_idxs(self_k_idxs_mla, ubatch);

    // leave unallocated when the top-k layers use the indexer mask
    if (self_attn_mask_mla.raw->buffer) {
        mctx->get_mla()->set_input_attn_mask(self_attn_mask_mla, ubatch, cparams.causal_attn);
    }

    mctx->get_lid()->set_input_k_idxs(self_k_idxs_lid, ubatch);

    mctx->get_lid()->set_input_attn_mask(self_attn_mask_lid, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_dsa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_context *>(params.mctx);

    return can_reuse_impl(params);
}

bool llm_graph_input_attn_k_dsa::can_reuse_impl(const llm_graph_params & params) {
    bool res = true;

    res &= self_k_idxs_mla->ne[0] == params.ubatch.n_tokens;
    res &= self_k_idxs_lid->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(self_attn_mask_mla, mctx->get_mla(), params.ubatch, params.cparams);
    res &= can_reuse_attn_mask(self_attn_mask_lid, mctx->get_lid(), params.ubatch, params.cparams);

    return res;
}

void llm_graph_input_attn_k_dsa_iswa::set_input(const llama_ubatch * ubatch) {
    inp_dsa->set_input(ubatch);
    inp_swa->set_input(ubatch);
}

bool llm_graph_input_attn_k_dsa_iswa::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx);

    inp_dsa->mctx = mctx->get_dsa();
    inp_swa->mctx = mctx->get_swa();

    bool res = true;

    res &= inp_dsa->can_reuse_impl(params);
    res &= inp_swa->can_reuse_impl(params);

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }
    if (self_v_idxs && self_v_idxs->buffer) {
        mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    if (self_exact_idxs && self_exact_idxs->buffer) {
        mctx->get_base()->set_input_exact_idxs(self_exact_idxs, ubatch);
    }
    if (self_exact_map && self_exact_map->buffer) {
        mctx->get_base()->set_input_exact_map(self_exact_map);
    }
    if (self_duo_stream_mask && self_duo_stream_mask->buffer) {
        mctx->get_base()->set_input_duo_stream_mask(self_duo_stream_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }
    if (self_v_idxs_swa && self_v_idxs_swa->buffer) {
        mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
    if (self_exact_idxs_swa && self_exact_idxs_swa->buffer) {
        mctx->get_swa()->set_input_exact_idxs(self_exact_idxs_swa, ubatch);
    }
    if (self_exact_map_swa && self_exact_map_swa->buffer) {
        mctx->get_swa()->set_input_exact_map(self_exact_map_swa);
    }
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

void llm_graph_input_attn_k_iswa::set_input(const llama_ubatch * ubatch) {
    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    }

    // the kq mask guards on its own buffer: shared cells leave idxs unbacked while the mask stays live
    mctx->get_base()->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    }

    mctx->get_swa()->set_input_attn_mask(self_attn_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (self_k_idxs && self_k_idxs->buffer) {
        res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask, mctx->get_base(), params.ubatch, params.cparams);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (self_k_idxs_swa && self_k_idxs_swa->buffer) {
        res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    if (self_attn_mask_swa.raw && self_attn_mask_swa.raw->buffer) {
        res &= can_reuse_attn_mask(self_attn_mask_swa, mctx->get_swa(), params.ubatch, params.cparams);
    }

    return res;
}

static void dsv4_set_i64(ggml_tensor * dst, const std::vector<int64_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_i32(ggml_tensor * dst, const std::vector<int32_t> & src) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->ne[0] == (int64_t) src.size());
    ggml_backend_tensor_set(dst, src.data(), 0, src.size()*ggml_element_size(dst));
}

static void dsv4_set_kq_mask(
        ggml_tensor * dst,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (!dst || !dst->buffer) {
        return;
    }

    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_F16);
    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);
    GGML_ASSERT(dst->ne[0] == plan.n_kv);
    GGML_ASSERT(dst->ne[1] == (int64_t) n_tokens/n_stream);
    GGML_ASSERT(dst->ne[2] == 1);
    GGML_ASSERT(dst->ne[3] == n_stream);
    GGML_ASSERT((int64_t) plan.n_visible.size() == (int64_t) n_tokens);
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    if (dst->type == GGML_TYPE_F32) {
        float * data = (float *) dst->data;

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? 0.0f : -INFINITY;
            }
        }
    } else if (dst->type == GGML_TYPE_F16) {
        ggml_fp16_t * data = (ggml_fp16_t *) dst->data;
        const ggml_fp16_t fp16_ninf = llama_cast<ggml_fp16_t>(-INFINITY);
        const ggml_fp16_t fp16_zero = llama_cast<ggml_fp16_t>(0.0f);

        for (int64_t i = 0; i < (int64_t) n_tokens; ++i) {
            const int32_t n_visible = plan.n_visible[i];

            for (int64_t j = 0; j < dst->ne[0]; ++j) {
                data[i*dst->ne[0] + j] = j < n_visible ? fp16_zero : fp16_ninf;
            }
        }
    }
}

static ggml_tensor * dsv4_build_raw_kq_mask(
        ggml_context * ctx,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        const llama_cparams & cparams,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);
    GGML_ASSERT(n_tokens%n_stream == 0);

    const auto type = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    ggml_tensor * res = ggml_new_tensor_4d(ctx, type, n_kv, n_tokens/n_stream, 1, n_stream);
    ggml_set_input(res);
    ggml_set_name(res, "attn_inp_kq_mask");

    return res;
}

static bool dsv4_can_reuse_raw_kq_mask(
        ggml_tensor * kq_mask,
        const llama_kv_cache_dsv4_raw_context * mctx,
        const llama_ubatch & ubatch,
        int64_t n_stream) {
    const auto n_kv     = mctx->get_n_kv();
    const auto n_tokens = ubatch.n_tokens;

    GGML_ASSERT(n_stream > 0);

    bool res = true;

    res &= (kq_mask->ne[0] == n_kv);
    res &= (kq_mask->ne[1] == n_tokens/n_stream);
    res &= (kq_mask->ne[2] == 1);
    res &= (kq_mask->ne[3] == n_stream);

    return res;
}

static std::string dsv4_plan_positions(const std::vector<int32_t> & values) {
    std::ostringstream ss;
    ss << "[";
    for (size_t i = 0; i < values.size(); ++i) {
        if (i > 0) {
            ss << ", ";
        }
        ss << values[i];
    }
    ss << "]";
    return ss.str();
}

static bool dsv4_compress_debug() {
    static const bool debug = []() {
        const char * env = getenv("LLAMA_DSV4_COMPRESS_DEBUG");
        return env && atoi(env) > 0;
    }();

    return debug;
}

static void dsv4_set_comp_inputs(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        bool debug,
        uint32_t n_tokens,
        int64_t n_stream) {
    dsv4_set_i32(inp.state_pos, plan.state_pos);
    dsv4_set_i32(inp.state_persist_src_idxs, plan.state_persist_src_idxs);
    dsv4_set_i32(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs);
    dsv4_set_i32(inp.state_restore_src_idxs, plan.state_restore_src_idxs);
    dsv4_set_i32(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs);
    dsv4_set_i32(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs);
    dsv4_set_i32(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs);
    dsv4_set_i32(inp.state_read_idxs, plan.state_read_idxs);
    dsv4_set_i64(inp.state_write_idxs, plan.state_write_idxs);
    dsv4_set_i32(inp.state_write_pos, plan.state_write_pos);
    dsv4_set_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    if (debug || dsv4_compress_debug()) {
        LLAMA_LOG_INFO("%s: %s n_tokens=%u, n_stream=%d, state_persist_dst=%s, state_write_pos=%s\n",
                __func__, name, n_tokens, (int) n_stream,
                dsv4_plan_positions(plan.state_persist_dst_idxs).c_str(),
                dsv4_plan_positions(plan.state_write_pos).c_str());
    }
}

static bool dsv4_can_reuse_tensor_1d(ggml_tensor * t, int64_t ne0) {
    return (t == nullptr && ne0 == 0) || (t != nullptr && t->ne[0] == ne0);
}

static bool dsv4_can_reuse_kq_mask(
        ggml_tensor * t,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    if (plan.n_kv == 0) {
        return t == nullptr;
    }

    GGML_ASSERT(n_stream > 0);

    return t != nullptr &&
           t->ne[0] == plan.n_kv &&
           t->ne[1] == (int64_t) n_tokens/n_stream &&
           t->ne[2] == 1 &&
           t->ne[3] == n_stream;
}

static bool dsv4_can_reuse_comp_input(
        const llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        uint32_t n_tokens,
        int64_t n_stream) {
    bool res = true;
    res &= dsv4_can_reuse_tensor_1d(inp.state_pos, plan.state_pos.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_src_idxs, plan.state_persist_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_persist_dst_idxs, plan.state_persist_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_src_idxs, plan.state_restore_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_restore_dst_idxs, plan.state_restore_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_src_idxs, plan.state_snapshot_src_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_snapshot_dst_idxs, plan.state_snapshot_dst_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_read_idxs, plan.state_read_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_idxs, plan.state_write_idxs.size());
    res &= dsv4_can_reuse_tensor_1d(inp.state_write_pos, plan.state_write_pos.size());
    res &= dsv4_can_reuse_kq_mask(inp.kq_mask, plan, n_tokens, n_stream);

    return res;
}

static ggml_tensor * dsv4_build_input_1d(
        ggml_context * ctx,
        ggml_type type,
        int64_t ne0,
        const std::string & name) {
    if (ne0 == 0) {
        return nullptr;
    }

    ggml_tensor * res = ggml_new_tensor_1d(ctx, type, ne0);
    ggml_set_input(res);
    ggml_set_name(res, name.c_str());

    return res;
}

static void dsv4_build_comp_inputs(
        ggml_context * ctx,
        llm_graph_input_dsv4::comp_input & inp,
        const llama_kv_cache_dsv4_context::comp_plan & plan,
        const char * name,
        const llama_cparams & cparams,
        int64_t n_stream) {
    inp.state_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_pos.size(), std::string("dsv4_") + name + "_state_pos");
    inp.state_persist_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_src_idxs.size(), std::string("dsv4_") + name + "_state_persist_src_idxs");
    inp.state_persist_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_persist_dst_idxs.size(), std::string("dsv4_") + name + "_state_persist_dst_idxs");
    inp.state_restore_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_src_idxs.size(), std::string("dsv4_") + name + "_state_restore_src_idxs");
    inp.state_restore_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_restore_dst_idxs.size(), std::string("dsv4_") + name + "_state_restore_dst_idxs");
    inp.state_snapshot_src_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_src_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_src_idxs");
    inp.state_snapshot_dst_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_snapshot_dst_idxs.size(), std::string("dsv4_") + name + "_state_snapshot_dst_idxs");
    inp.state_read_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_read_idxs.size(), std::string("dsv4_") + name + "_state_read_idxs");
    inp.state_write_idxs = dsv4_build_input_1d(ctx, GGML_TYPE_I64, plan.state_write_idxs.size(), std::string("dsv4_") + name + "_state_write_idxs");
    inp.state_write_pos = dsv4_build_input_1d(ctx, GGML_TYPE_I32, plan.state_write_pos.size(), std::string("dsv4_") + name + "_state_write_pos");

    if (plan.n_kv > 0) {
        const int64_t n_tokens = (int64_t) plan.n_visible.size();

        GGML_ASSERT(n_stream > 0);
        GGML_ASSERT(n_tokens%n_stream == 0);

        inp.kq_mask = ggml_new_tensor_4d(ctx, (strcmp(name, "lid") == 0 || cparams.flash_attn) ? GGML_TYPE_F16 : GGML_TYPE_F32, plan.n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp.kq_mask);
        ggml_set_name(inp.kq_mask, (std::string("dsv4_") + name + "_kq_mask").c_str());
    }
}

void llm_graph_input_dsv4_raw::set_input(const llama_ubatch * ubatch) {
    if (self_k_idxs && self_k_idxs->buffer) {
        mctx->set_input_k_idxs(self_k_idxs);
    }

    if (self_attn_mask.raw && self_attn_mask.raw->buffer) {
        mctx->set_input_attn_mask(self_attn_mask, ubatch, cparams.causal_attn);
    }
}

void llm_graph_input_dsv4::set_input(const llama_ubatch * ubatch) {
    const auto & plan_csa = mctx->get_csa_plan(*ubatch);
    const auto & plan_hca = mctx->get_hca_plan(*ubatch);
    const auto & plan_lid = mctx->get_lid_plan(*ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    inp_raw->mctx = mctx->get_raw();
    inp_raw->set_input(ubatch);

    dsv4_set_comp_inputs(inp_csa, plan_csa, "csa", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_hca, plan_hca, "hca", debug > 0, ubatch->n_tokens, n_stream);
    dsv4_set_comp_inputs(inp_lid, plan_lid, "lid", debug > 0, ubatch->n_tokens, n_stream);
}

bool llm_graph_input_dsv4::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_dsv4_context *>(params.mctx);

    this->mctx = mctx;
    inp_raw->mctx = mctx->get_raw();

    bool res = true;

    const auto & plan_csa = mctx->get_csa_plan(params.ubatch);
    const auto & plan_hca = mctx->get_hca_plan(params.ubatch);
    const auto & plan_lid = mctx->get_lid_plan(params.ubatch);
    const int64_t n_stream = plan_csa.n_stream;

    const auto * raw_ctx = mctx->get_raw();
    inp_raw->mctx = raw_ctx;

    if (inp_raw->self_k_idxs && inp_raw->self_k_idxs->buffer) {
        res &= inp_raw->self_k_idxs->ne[0] == raw_ctx->get_n_write();
    }
    if (inp_raw->self_attn_mask.raw && inp_raw->self_attn_mask.raw->buffer) {
        res &= dsv4_can_reuse_raw_kq_mask(inp_raw->self_attn_mask.raw, raw_ctx, params.ubatch, n_stream);
    }

    res &= dsv4_can_reuse_comp_input(inp_csa, plan_csa, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_hca, plan_hca, params.ubatch.n_tokens, n_stream);
    res &= dsv4_can_reuse_comp_input(inp_lid, plan_lid, params.ubatch.n_tokens, n_stream);

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_attn_mask.raw);

    const int64_t n_enc    = cross_attn_mask.raw->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_attn_mask.raw->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    const auto fill_mask = [&](auto * data) {
        using T = std::remove_reference_t<decltype(*data)>;
        for (int i = 0; i < n_tokens; ++i) {
            GGML_ASSERT(!cross->seq_ids_enc.empty() && "llama_encode must be called first");
            for (int j = 0; j < n_enc; ++j) {
                float f = -INFINITY;

                for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                    const llama_seq_id seq_id = ubatch->seq_id[i][s];

                    if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                        f = 0.0f;
                    }
                }

                data[i*n_enc + j] = llama_cast<T>(f);
            }
        }
    };

    if (cross_attn_mask.raw->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) cross_attn_mask.raw->data);
    } else {
        fill_mask((float *) cross_attn_mask.raw->data);
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    }
    if (inp_attn->self_v_idxs && inp_attn->self_v_idxs->buffer) {
        mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    // kv_rows and the mask stay unallocated if all attention layers have their own (e.g. qwen4exp QSA)
    mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    if (inp_attn->self_exact_idxs && inp_attn->self_exact_idxs->buffer) {
        mctx->get_attn()->set_input_exact_idxs(inp_attn->self_exact_idxs, ubatch);
    }
    if (inp_attn->self_exact_map && inp_attn->self_exact_map->buffer) {
        mctx->get_attn()->set_input_exact_map(inp_attn->self_exact_map);
    }
    if (inp_attn->self_duo_stream_mask && inp_attn->self_duo_stream_mask->buffer) {
        mctx->get_attn()->set_input_duo_stream_mask(inp_attn->self_duo_stream_mask, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    const auto * mrecr = mctx->get_recr();
    const bool cur_direct_head = (mrecr->get_n_rs() == 1 && params.ubatch.n_seqs == 1 && params.ubatch.n_tokens == 1 &&
                                  mrecr->get_rs_z() < 0 && mrecr->get_rs_in_place());
    res &= inp_rs->direct_head == cur_direct_head;

    const int32_t cur_spec_tree_n = (params.ubatch.n_seqs == 1 && mrecr->get_spec_tree_n() > 0 &&
                                     mrecr->get_spec_tree_n() == (int32_t) params.ubatch.n_seq_tokens)
                                        ? mrecr->get_spec_tree_n()
                                        : 0;
    res &= (inp_rs->spec_tree_n == cur_spec_tree_n);

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    // leave the mask unallocated if all attention layers have their own (e.g. glm5-next DSA)
    if (inp_attn->self_attn_mask.raw->buffer) {
        mctx->get_attn()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, mctx->get_attn(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    const auto * mrecr = mctx->get_recr();
    const bool cur_direct_head = (mrecr->get_n_rs() == 1 && params.ubatch.n_seqs == 1 && params.ubatch.n_tokens == 1 &&
                                  mrecr->get_rs_z() < 0 && mrecr->get_rs_in_place());
    res &= inp_rs->direct_head == cur_direct_head;

    const int32_t cur_spec_tree_n = (params.ubatch.n_seqs == 1 && mrecr->get_spec_tree_n() > 0 &&
                                     mrecr->get_spec_tree_n() == (int32_t) params.ubatch.n_seq_tokens)
                                        ? mrecr->get_spec_tree_n()
                                        : 0;
    res &= (inp_rs->spec_tree_n == cur_spec_tree_n);

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    }
    if (inp_attn->self_v_idxs && inp_attn->self_v_idxs->buffer) {
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }
    if (inp_attn->self_exact_idxs && inp_attn->self_exact_idxs->buffer) {
        attn_ctx->get_base()->set_input_exact_idxs(inp_attn->self_exact_idxs, ubatch);
    }
    if (inp_attn->self_exact_map && inp_attn->self_exact_map->buffer) {
        attn_ctx->get_base()->set_input_exact_map(inp_attn->self_exact_map);
    }
    if (inp_attn->self_duo_stream_mask && inp_attn->self_duo_stream_mask->buffer) {
        attn_ctx->get_base()->set_input_duo_stream_mask(inp_attn->self_duo_stream_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
    }
    if (inp_attn->self_v_idxs_swa && inp_attn->self_v_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }
    if (inp_attn->self_exact_idxs_swa && inp_attn->self_exact_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_exact_idxs(inp_attn->self_exact_idxs_swa, ubatch);
    }
    if (inp_attn->self_exact_map_swa && inp_attn->self_exact_map_swa->buffer) {
        attn_ctx->get_swa()->set_input_exact_map(inp_attn->self_exact_map_swa);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask, attn_ctx->get_base(), params.ubatch, params.cparams);

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there
    }

    res &= can_reuse_attn_mask(inp_attn->self_attn_mask_swa, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    const auto * mrecr = mctx->get_recr();
    const int32_t cur_spec_tree_n = (params.ubatch.n_seqs == 1 && mrecr->get_spec_tree_n() > 0 &&
                                     mrecr->get_spec_tree_n() == (int32_t) params.ubatch.n_seq_tokens)
                                        ? mrecr->get_spec_tree_n()
                                        : 0;
    res &= (inp_rs->spec_tree_n == cur_spec_tree_n);

    return res;
}

void llm_graph_input_mem_hybrid_iswa_rel::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    }
    if (inp_attn->self_v_idxs && inp_attn->self_v_idxs->buffer) {
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);
    }

    if (inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask.raw->buffer) {
        attn_ctx->get_base()->set_input_attn_mask(inp_attn->self_attn_mask, ubatch, cparams.causal_attn);
    }
    if (inp_attn->self_exact_idxs && inp_attn->self_exact_idxs->buffer) {
        attn_ctx->get_base()->set_input_exact_idxs(inp_attn->self_exact_idxs, ubatch);
    }
    if (inp_attn->self_exact_map && inp_attn->self_exact_map->buffer) {
        attn_ctx->get_base()->set_input_exact_map(inp_attn->self_exact_map);
    }
    if (inp_attn->self_duo_stream_mask && inp_attn->self_duo_stream_mask->buffer) {
        attn_ctx->get_base()->set_input_duo_stream_mask(inp_attn->self_duo_stream_mask, ubatch, cparams.causal_attn);
    }

    if (self_rel_pos->buffer) {
        attn_ctx->get_base()->set_input_relative_pos(self_rel_pos, ubatch, extent);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
    }
    if (inp_attn->self_v_idxs_swa && inp_attn->self_v_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);
    }

    if (inp_attn->self_attn_mask_swa.raw && inp_attn->self_attn_mask_swa.raw->buffer) {
        attn_ctx->get_swa()->set_input_attn_mask(inp_attn->self_attn_mask_swa, ubatch, cparams.causal_attn);
    }
    if (inp_attn->self_exact_idxs_swa && inp_attn->self_exact_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_exact_idxs(inp_attn->self_exact_idxs_swa, ubatch);
    }
    if (inp_attn->self_exact_map_swa && inp_attn->self_exact_map_swa->buffer) {
        attn_ctx->get_swa()->set_input_exact_map(inp_attn->self_exact_map_swa);
    }

    if (self_rel_pos_swa->buffer) {
        attn_ctx->get_swa()->set_input_relative_pos(self_rel_pos_swa, ubatch, extent_swa);
    }

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }

    inp_rs->set_input_rep(mctx->get_recr(), ubatch);
}

bool llm_graph_input_mem_hybrid_iswa_rel::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    const auto * attn_ctx = mctx->get_attn();

    // the masks are always dense, see build_inp_mem_hybrid_iswa_rel()

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask.raw, attn_ctx->get_base(), params.ubatch, params.cparams);

    res &= self_rel_pos->ne[0] == attn_ctx->get_base()->get_n_kv();
    res &= self_rel_pos->ne[1] == params.ubatch.n_tokens;

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
    }

    res &= can_reuse_kq_mask(inp_attn->self_attn_mask_swa.raw, attn_ctx->get_swa(), params.ubatch, params.cparams);

    res &= self_rel_pos_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
    res &= self_rel_pos_swa->ne[1] == params.ubatch.n_tokens;

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0] == params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();
    res &= inp_rs->rs_in_place == mctx->get_recr()->get_rs_in_place();

    const auto * mrecr = mctx->get_recr();
    const bool cur_direct_head = (mrecr->get_n_rs() == 1 && params.ubatch.n_seqs == 1 && params.ubatch.n_tokens == 1 &&
                                  mrecr->get_rs_z() < 0 && mrecr->get_rs_in_place());
    res &= inp_rs->direct_head == cur_direct_head;

    const int32_t cur_spec_tree_n = (params.ubatch.n_seqs == 1 && mrecr->get_spec_tree_n() > 0 &&
                                     mrecr->get_spec_tree_n() == (int32_t) params.ubatch.n_seq_tokens)
                                        ? mrecr->get_spec_tree_n()
                                        : 0;
    res &= (inp_rs->spec_tree_n == cur_spec_tree_n);

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
    if (mode_2d == MODE_2D_ACTIVE) {
        for (auto & [seq_id, sampler] : samplers) {
            if (llama_sampler_chain_topk_2d_k(sampler) > 0) {
                llama_sampler_chain_set_topk_2d_prefilter(sampler, true);
            }
        }
        return;
    }
    if (mode_2d == MODE_2D_EMPTY) {
        return;
    }

    // set the inputs only for the active samplers in the current ubatch
    std::unordered_set<llama_seq_id> active_samplers;
    for (uint32_t i = 0; i < ubatch->n_tokens; i++) {
        if (ubatch->output[i]) {
            llama_seq_id seq_id = ubatch->seq_id[i][0];
            active_samplers.insert(seq_id);
        }
    }

    for (auto seq_id : active_samplers) {
        if (samplers.find(seq_id) == samplers.end()) {
            continue;
        }

        auto & sampler = samplers[seq_id];
        if (llama_sampler_chain_topk_2d_k(sampler) > 0) {
            llama_sampler_chain_set_topk_2d_prefilter(sampler, false);
        }

        if (sampler->iface->backend_set_input) {
            sampler->iface->backend_set_input(sampler);
        }
    }
}

bool llm_graph_input_sampling::can_reuse(const llm_graph_params & params) {
    if (samplers.size() != params.samplers.size()) {
        return false;
    }

    for (const auto & [seq_id, sampler] : params.samplers) {
        if (samplers[seq_id] != sampler) {
            return false;
        }
    }

    return true;
}

//
// llm_graph_result
//

llm_graph_result::llm_graph_result(int64_t max_nodes) : max_nodes(max_nodes) {
    reset();

    const char * LLAMA_GRAPH_RESULT_DEBUG = getenv("LLAMA_GRAPH_RESULT_DEBUG");
    debug = LLAMA_GRAPH_RESULT_DEBUG ? atoi(LLAMA_GRAPH_RESULT_DEBUG) : 0;
}

int64_t llm_graph_result::get_max_nodes() const {
    return max_nodes;
}

void llm_graph_result::set_max_nodes(int64_t max_nodes) {
    this->max_nodes = max_nodes;
}

void llm_graph_result::reset() {
    t_inp_tokens  = nullptr;
    t_inp_embd    = nullptr;
    t_logits      = nullptr;
    t_embd        = nullptr;
    t_embd_raw    = nullptr;
    t_embd_pooled = nullptr;
    t_shortcut_hidden.clear();
    t_shortcut_logits.clear();
    t_shortcut_token.clear();
    t_shortcut_confidence.clear();
    t_embd_span   = nullptr;
    t_h_nextn     = nullptr;

    t_layer_inp.resize(LLAMA_MAX_LAYERS + 1);
    std::fill(t_layer_inp.begin(), t_layer_inp.end(), nullptr);

    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();
    t_sampled_2d        = nullptr;
    t_candidates_2d     = nullptr;
    t_sampled_logits_2d = nullptr;
    t_moe_topk.clear();
    t_layer_outputs.clear();
    t_dsv4_dump.clear();
    dsv4_act_sim.clear();
    t_sampling_all.clear();
    t_moe_ids.clear();

    params = {};

    inputs.clear();
    fused_nodes.clear();
    hdmd_inputs.clear();

    const size_t meta_size = ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false);
    if (meta_size != buf_compute_meta_size) {
        // not make_unique: it would zero the whole reserve and make its pages resident
        buf_compute_meta.reset(new uint8_t[meta_size]);
        buf_compute_meta_size = meta_size;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta_size,
        /*.mem_buffer =*/ buf_compute_meta.get(),
        /*.no_alloc   =*/ true,
    };

    ctx_compute.reset(ggml_init(params));

    gf = ggml_new_graph_custom(ctx_compute.get(), max_nodes, false);
}

void llm_graph_result::set_inputs(const llama_ubatch * ubatch) {
    for (auto & input : inputs) {
        input->set_input(ubatch);
    }
}

void llm_graph_result::set_outputs(const llm_graph_params & params) {
    if (t_logits != nullptr) {
        ggml_set_output(t_logits);
    }
    if (t_embd != nullptr) {
        ggml_set_output(t_embd);
    }
    if (t_embd_raw != nullptr) {
        ggml_set_output(t_embd_raw);
    }
    if (t_dsv4_hid != nullptr) {
        ggml_set_output(t_dsv4_hid);
    }
    if (t_embd_pooled != nullptr) {
        ggml_set_output(t_embd_pooled);
    }
    for (auto & [head_idx, t] : t_shortcut_hidden) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [head_idx, t] : t_shortcut_logits) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [head_idx, t] : t_shortcut_token) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [head_idx, t] : t_shortcut_confidence) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    if (t_embd_span != nullptr) {
        ggml_set_output(t_embd_span);
    }
    if (t_h_nextn != nullptr) {
        ggml_set_output(t_h_nextn);
    }
    {
        const auto & embeddings_layer_inp = params.cparams.embeddings_layer_inp;
        for (size_t il = 0; il < embeddings_layer_inp.size() && !params.cparams.embeddings_layer_inp_dev; ++il) {
            if (embeddings_layer_inp[il]) {
                GGML_ASSERT(t_layer_inp[il] != nullptr && "layer input tensor is null");
                ggml_set_output(t_layer_inp[il]);
            }
        }
    }
    // the chains are read on the host after compute, so keep every one alive
    for (auto * tensor : t_sampling_all) {
        if (tensor != nullptr) {
            ggml_set_output(tensor);
        }
    }
    for (auto & [il, t] : t_moe_topk) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [il, t] : t_layer_outputs) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
}

bool llm_graph_result::can_reuse(const llm_graph_params & params) {
    if (!this->params.allow_reuse(params)) {
        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: cannot reuse graph due to incompatible graph parameters\n", __func__);
        }

        return false;
    }

    if (debug > 1) {
        LLAMA_LOG_DEBUG("%s: checking compatibility of %d inputs:\n", __func__, (int) inputs.size());
    }

    bool res = true;

    for (auto & input : inputs) {
        const bool cur = input->can_reuse(params);

        if (debug > 1) {
            LLAMA_LOG_DEBUG("%s: can_reuse = %d\n", "placeholder", cur);
        }

        res = res && cur;
    }

    if (debug > 0) {
        LLAMA_LOG_DEBUG("%s: can reuse graph = %d\n", __func__, res);
    }

    return res;
}

llm_graph_input_i * llm_graph_result::add_input(llm_graph_input_ptr input) {
    inputs.emplace_back(std::move(input));
    return inputs.back().get();
}

void llm_graph_result::add_fused_node(llm_graph_fused_node result) {
    fused_nodes.push_back(result);
}

ggml_tensor * llm_graph_result::get_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot) const {
    const auto it = hdmd_inputs.find({ cur, rot });
    return it == hdmd_inputs.end() ? nullptr : it->second;
}

void llm_graph_result::set_hdmd_input(const ggml_tensor * cur, const ggml_tensor * rot, ggml_tensor * res) {
    hdmd_inputs[{ cur, rot }] = res;
}

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    model            (*params.model),
    hparams          (model.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    prec_policy      (model.prec_policy),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer()),
    n_layer_nextn    (hparams.n_layer_nextn),
    n_rot            (hparams.n_rot()),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k()),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v()),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (hparams.n_expert_used()),
    freq_base        (cparams.rope_freq_base),
    freq_scale       (cparams.rope_freq_scale),
    ext_factor       (cparams.yarn_ext_factor),
    attn_factor      (cparams.yarn_attn_factor),
    beta_fast        (cparams.yarn_beta_fast),
    beta_slow        (cparams.yarn_beta_slow),
    norm_eps         (hparams.f_norm_eps),
    norm_rms_eps     (hparams.f_norm_rms_eps),
    n_tokens         (ubatch.n_tokens),
    n_outputs        (params.n_outputs),
    n_ctx_orig       (cparams.n_ctx_orig_yarn),
    pooling_type     (cparams.pooling_type),
    rope_type        (hparams.rope_type),
    sched            (params.sched),
    backend_cpu      (params.backend_cpu),
    cvec             (params.cvec),
    loras            (params.loras),
    mctx             (params.mctx),
    cross            (params.cross),
    layers           (params.layers),
    littlebit        (params.littlebit),
    tequila          (params.tequila),
    dynaexq          (params.dynaexq),
    zero3_opt        (params.zero3_opt),
    moe_cache        (params.moe_cache),
    hdmd             (model.hdmd.rot.empty() ? nullptr : &model.hdmd),
    layer_inp_dev    (params.layer_inp_dev),
    layer_inp_src    (params.layer_inp_src),
    h_nextn_dev      (params.h_nextn_dev),
    h_nextn_src      (params.h_nextn_src),
    w_scales         (params.w_scales),
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
        if (params.zero3_base_model) { zero3_base_swap(params.zero3_base_model); }

        // the MoE cache banks in the compute buffer must be the first tensors of the graph
        if (moe_cache) {
            moe_cache->build_borrow(*this, params.gtype != LLM_GRAPH_TYPE_ENCODER);
        }
    }

static std::mutex g_zero3_base_mutex;

// Base-weight ZeRO-3. Every trainable weight a builder reads through `model.<slot>` / `model.layers[il].<slot>` is replaced, for the life of this graph context, by the
// gather node of its parameter shard (ggml_opt_zero_param), so one handle covers every read in every architecture that reads its weights through the model struct (matrix
// products, norms, biases, the output head). A tensor read from anywhere else keeps pointing at the unsharded original, which is a PARAM leaf outside the shard map:
// ggml_opt_build refuses that graph before anything is allocated (GGML_ASSERT in ggml-opt.cpp). The graph objects survive the swap (they hold the gather nodes).
void llm_graph_context::zero3_base_swap(struct llama_model * model) {
    GGML_ASSERT(zero3_opt && "base-weight ZeRO-3 needs the optimizer context");
    g_zero3_base_mutex.lock();
    zero3_base_locked = true;   // from here the destructor (which also runs when a derived constructor throws) restores and unlocks
    std::map<ggml_tensor *, ggml_tensor *> gathered;   // a tensor held by two slots (shared) is gathered once
    model->for_each_weight_slot([&](ggml_tensor *& slot) {
        if (!slot || !(slot->flags & GGML_TENSOR_FLAG_PARAM)) { return; }
        if (ggml_opt_zero_test_mutation() == 5 && gathered.empty()) { gathered.emplace(nullptr, nullptr); return; }   // TEST: leave the first trainable slot reading the unsharded tensor
        auto it = gathered.find(slot);
        if (it == gathered.end()) { it = gathered.emplace(slot, ggml_opt_zero_param(zero3_opt, ctx0, slot)).first; }
        zero3_base_saved.emplace_back(&slot, slot);
        slot = it->second;
    });
}

llm_graph_context::~llm_graph_context() {
    for (auto it = zero3_base_saved.rbegin(); it != zero3_base_saved.rend(); ++it) { *it->first = it->second; }
    if (zero3_base_locked) { g_zero3_base_mutex.unlock(); }
}

void llm_graph_context::cb(ggml_tensor * cur, const char * name, int il) const {
    if (cb_func) {
        cb_func(ubatch, cur, name, il);
    }

    // Gradient checkpointing: mark layer outputs as checkpoints.
    // All model architectures call cb(cur, "l_out", il) at the end of each
    // transformer layer. Marking these as checkpoints means intermediate
    // activations within each layer are recomputed during backward instead
    // of being kept in memory, reducing peak VRAM usage significantly.
    if (cparams.gradient_checkpointing && strcmp(name, "l_out") == 0) {
        ggml_set_checkpoint(cur);
    }
}



ggml_tensor * llm_graph_context::build_cvec(
         ggml_tensor * cur,
                 int   il) const {
    return cvec->apply_to(ctx0, cur, il);
}

ggml_tensor * llm_graph_context::build_tequila_mm(
        const llama_tequila_linear & tq,
        ggml_tensor * cur) const {
    const int64_t d_in = tq.d_in;
    GGML_ASSERT(cur->ne[0] == d_in);
    if (cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx0, ggml_cast(ctx0, cur, GGML_TYPE_F32));
    }
    const int64_t n = ggml_nelements(cur) / d_in;
    ggml_tensor * x = (cur->ne[2] != 1 || cur->ne[3] != 1) ? ggml_reshape_2d(ctx0, cur, d_in, n) : cur;
    if (tq.is_bitcos()) {
        return ggml_bitcos_mul_mat(ctx0, tq.bitcos_bitmap, tq.bitcos_signs, tq.bitcos_row_nz_off,
                                   tq.bitcos_scales, tq.bitcos_bias, x, d_in);
    }
    return ggml_tequila_mul_mat(ctx0, tq.packed, tq.scales, tq.bias, x, d_in);
}

ggml_tensor * llm_graph_context::build_tequila_mm_id(
        const llama_tequila_linear & tq,
        ggml_tensor * cur,
        ggml_tensor * ids) const {
    if (cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float)) {
        cur = ggml_cont(ctx0, ggml_cast(ctx0, cur, GGML_TYPE_F32));
    }
    if (tq.is_bitcos()) {
        return ggml_bitcos_mul_mat_id(ctx0, tq.bitcos_bitmap, tq.bitcos_signs, tq.bitcos_row_nz_off,
                                      tq.bitcos_scales, tq.bitcos_bias, cur, ids, tq.d_in);
    }
    return ggml_tequila_mul_mat_id(ctx0, tq.packed, tq.scales, tq.bias, cur, ids, tq.d_in);
}

static ggml_tensor * apply_flatquant_ost(
        ggml_context * ctx0,
        const llama_flatquant_ost & fq,
        ggml_tensor * cur) {
    if (!fq.pl || !fq.pr) {
        return cur;
    }
    const int64_t ne0 = cur->ne[0];
    const int64_t ne1 = cur->ne[1];
    const int64_t ne2 = cur->ne[2];
    const int64_t ne3 = cur->ne[3];
    const int64_t d_l = fq.pl->ne[0];
    const int64_t d_r = fq.pr->ne[0];
    GGML_ASSERT(d_l * d_r == ne0);
    ggml_tensor * x = cur;
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) {
        x = ggml_cont(ctx0, ggml_cast(ctx0, x, GGML_TYPE_F32));
    }
    if (fq.ost_pre_scale) {
        x = ggml_mul(ctx0, x, fq.ost_pre_scale);
    }
    const int64_t n_batch = ne1 * ne2 * ne3;
    // x_mat: [d_r, d_l, n_batch] (row-major [n_batch, d_l, d_r]) -> (P_L (x) P_R) x = vec(P_L @ X @ P_R^T)
    ggml_tensor * xm = ggml_reshape_3d(ctx0, x, d_r, d_l, n_batch);
    ggml_tensor * y1 = ggml_mul_mat(ctx0, fq.pr, xm);                            // [d_r, d_l, n_batch]
    ggml_tensor * yt = ggml_cont(ctx0, ggml_permute(ctx0, y1, 1, 0, 2, 3));      // [d_l, d_r, n_batch]
    ggml_tensor * y2 = ggml_mul_mat(ctx0, fq.pl, yt);                            // [d_l, d_r, n_batch]
    ggml_tensor * y  = ggml_cont(ctx0, ggml_permute(ctx0, y2, 1, 0, 2, 3));      // [d_r, d_l, n_batch]
    if (ne3 > 1) {
        y = ggml_reshape_4d(ctx0, y, ne0, ne1, ne2, ne3);
    } else if (ne2 > 1) {
        y = ggml_reshape_3d(ctx0, y, ne0, ne1, ne2);
    } else {
        y = ggml_reshape_2d(ctx0, y, ne0, ne1);
    }
    if (fq.ost_scale) {
        y = ggml_mul(ctx0, y, fq.ost_scale);
    }
    return y;
}

ggml_tensor * llm_graph_context::build_littlebit_mm(
        const llama_littlebit_linear & lb,
        ggml_tensor * cur) const {
    // the op wants F32 activations with contiguous rows and a 2D shape [d_in, n]
    const bool is_dense        = (lb.dense_weight != nullptr);
    const bool is_bitcos       = lb.tequila.is_bitcos();
    const bool is_tequila      = (lb.tequila.packed != nullptr);
    const bool is_nestquant_e8 = (lb.nestquant_e8.codes != nullptr);
    const bool is_flute        = (lb.flute.packed != nullptr);
    const bool is_qtip         = (lb.qtip.packed_bits != nullptr);
    const int64_t d_in  = is_dense                  ? lb.dense_weight->ne[0]
                        : (is_bitcos || is_tequila) ? lb.tequila.d_in
                        : is_nestquant_e8           ? lb.nestquant_e8.d_in
                        : is_flute                  ? lb.flute.d_in
                        : is_qtip                   ? lb.qtip.d_in
                        : lb.primary.v->ne[1];
    const int64_t d_out = is_dense        ? lb.dense_weight->ne[1]
                        : is_bitcos       ? lb.tequila.bitcos_bitmap->ne[1]
                        : is_tequila      ? lb.tequila.packed->ne[1]
                        : is_nestquant_e8 ? lb.nestquant_e8.codes->ne[1]
                        : is_flute        ? lb.flute.packed->ne[1]
                        : is_qtip         ? lb.qtip.packed_bits->ne[1]
                        : lb.primary.u->ne[1];
    GGML_ASSERT(cur->ne[0] == d_in);
    if (lb.flatquant.pl) {
        cur = apply_flatquant_ost(ctx0, lb.flatquant, cur);
    }
    if (cur->type != GGML_TYPE_F32 || !ggml_is_contiguous(cur)) {
        cur = ggml_cont(ctx0, ggml_cast(ctx0, cur, GGML_TYPE_F32));
    }
    const int64_t n = ggml_nelements(cur) / d_in;
    ggml_tensor * x = (cur->ne[2] != 1 || cur->ne[3] != 1) ? ggml_reshape_2d(ctx0, cur, d_in, n) : cur;

    ggml_tensor * y = nullptr;
    if (is_dense) {
        y = ggml_mul_mat(ctx0, lb.dense_weight, x);
    } else if (is_bitcos) {
        y = ggml_bitcos_mul_mat(ctx0, lb.tequila.bitcos_bitmap, lb.tequila.bitcos_signs,
                                lb.tequila.bitcos_row_nz_off, lb.tequila.bitcos_scales,
                                lb.tequila.bitcos_bias, x, d_in);
    } else if (is_tequila) {
        y = ggml_tequila_mul_mat(ctx0, lb.tequila.packed, lb.tequila.scales, lb.tequila.bias, x, d_in);
    } else if (is_nestquant_e8) {
        y = ggml_nestquant_e8_mul_mat(ctx0, lb.nestquant_e8.codes, lb.nestquant_e8.scales, x,
                                      lb.nestquant_e8.l1, lb.nestquant_e8.l2,
                                      lb.nestquant_e8.q, lb.nestquant_e8.group_size, lb.nestquant_e8.hadamard_dim);
    } else if (is_flute) {
        y = ggml_flute_lut_mul_mat(ctx0, lb.flute.packed, lb.flute.scales, lb.flute.vec_lut, x,
                                   lb.flute.l1, lb.flute.l2,
                                   lb.flute.bits, lb.flute.group_size);
    } else if (is_qtip) {
        y = ggml_qtip_mul_mat(ctx0, lb.qtip.packed_bits, lb.qtip.scales, lb.qtip.init_states, lb.qtip.codebook, x,
                              (int32_t) lb.qtip.d_in, lb.qtip.L, lb.qtip.R, lb.qtip.group_size);
    } else {
        const auto & p = lb.primary;
        if (lb.residual.u && lb.act_bits == 16 && !getenv("LLAMA_LITTLEBIT_UNFUSED")) {
            const auto & r = lb.residual;
            ggml_tensor * fused = ggml_littlebit_mul_mat_res(ctx0, p.u, x, p.v, p.h, p.g, p.l, r.u, r.v, r.h, r.g, r.l);
            if (!p.u->buffer) {
                y = fused;
            } else {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(p.u->buffer));
                if (!dev || ggml_backend_dev_supports_op(dev, fused)) {
                    y = fused;
                }
            }
        }
        if (!y) {
            y = ggml_littlebit_mul_mat(ctx0, p.u, x, p.v, p.h, p.g, p.l);
            if (lb.act_bits != 16) {
                ggml_littlebit_set_act_bits(y, lb.act_bits);
            }
            if (lb.residual.u) {
                const auto & r = lb.residual;
                ggml_tensor * yr = ggml_littlebit_mul_mat(ctx0, r.u, x, r.v, r.h, r.g, r.l);
                if (lb.act_bits != 16) {
                    ggml_littlebit_set_act_bits(yr, lb.act_bits);
                }
                y = ggml_add(ctx0, y, yr);
            }
        }
    }
    // Optional SpQR / Apple Super-Weights sparse CSR residual: y += W_sparse @ x
    if (lb.sparse_row_ptr) {
        y = ggml_add(ctx0, y, ggml_sparse_csr_mul_mat(ctx0, lb.sparse_row_ptr, lb.sparse_col_idx, lb.sparse_val, x, d_out));
    }
    // Optional KBVQ-MoE channel-wise affine bias correction: y += bias
    if (lb.bias) {
        ggml_tensor * b = (lb.bias->type == GGML_TYPE_F32) ? lb.bias : ggml_cast(ctx0, lb.bias, GGML_TYPE_F32);
        y = ggml_add(ctx0, y, b);
    }
    return y;
}

// The fused LoRA ops (MUL_MAT_LORA, ADD_SCALED) have CPU and CUDA kernels only. On a device without them (Vulkan) the scheduler runs every one of them on the CPU: each projection
// of a LoRA-adapted model then costs a split, a copy of the (quantized) weight through the host and a CPU matmul (measured on the DeepSeek V4 training graph: 17.6 of 22 s per step).
// `op` is the fused node just built; true when the device that holds the weight `w` runs it (a weight outside any device buffer counts as supported).
static bool lora_op_on_device(const ggml_tensor * w, const ggml_tensor * op) {
    if (getenv("LLAMA_LORA_UNFUSED")) {   // debugging: the graph of a device without the fused ops, also on the CPU (node-by-node comparison of a training step)
        return false;
    }
    if (!w->buffer) {
        return true;
    }
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer));
    return !dev || ggml_backend_dev_supports_op(dev, op);
}

// res + scale * ab: the fused ADD_SCALED where the device has it, else ADD(res, SCALE(ab)) (same value; the backward of ADD_SCALED is scale * grad, the same as the ops')
static ggml_tensor * lora_add_scaled(ggml_context * ctx, const ggml_tensor * w, ggml_tensor * res, ggml_tensor * ab, float scale) {
    ggml_tensor * fused = ggml_add_scaled(ctx, res, ab, scale);
    return lora_op_on_device(w, fused) ? fused : ggml_add(ctx, res, ggml_scale(ctx, ab, scale));
}

ggml_tensor * llm_graph_context::lora_w(ggml_tensor * t) const {
    return zero3_opt ? ggml_opt_zero_param(zero3_opt, ctx0, t) : t;
}


ggml_tensor * llm_graph_context::build_hadamard_input(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (!hdmd) {
        return cur;
    }
    const auto it = hdmd->rot.find(w);
    if (it == hdmd->rot.end()) {
        return cur;
    }
    const auto & t = it->second;
    if (ggml_tensor * x = res->get_hdmd_input(cur, t.rot)) {
        return x;
    }
    ggml_tensor * x = cur;
    if (t.perm_rep > 1) {
        // tiled [hd, nk, rep] -> grouped [hd, rep, nk] feature order
        x = ggml_is_contiguous(x) ? x : ggml_cont(ctx0, x);
        const int64_t ne1 = x->ne[1], ne2 = x->ne[2], ne3 = x->ne[3];
        x = ggml_reshape_4d(ctx0, x, t.perm_hd, t.perm_nk, t.perm_rep, ne1*ne2*ne3);
        x = ggml_cont(ctx0, ggml_permute(ctx0, x, 0, 2, 1, 3));
        x = ggml_reshape_4d(ctx0, x, t.perm_hd*t.perm_nk*t.perm_rep, ne1, ne2, ne3);
    }
    if (t.signs) {
        x = ggml_mul(ctx0, x, t.signs);
    }
    x = llama_mul_mat_hadamard(ctx0, x, t.rot);
    res->set_hdmd_input(cur, t.rot, x);
    return x;
}

static ggml_tensor * build_rope_impl(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * pos, const llama_hparams & hparams, const llama_rope_params & rp) {
    if (rp.n_rot == 0) {
        return cur;
    }

    if (rp.type & GGML_ROPE_TYPE_MROPE) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        return ggml_rope_multi(ctx, cur, pos, rp.factors,
                rp.n_rot, sections, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    return ggml_rope_ext(ctx, cur, pos, rp.factors,
            rp.n_rot, rp.type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
}

ggml_tensor * llm_graph_context::build_rope(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    return build_rope_impl(ctx0, cur, pos, hparams, model.get_rope_params(cparams, il));
}

ggml_tensor * llm_graph_context::build_rope_indexer(ggml_tensor * cur, ggml_tensor * pos, int il) const {
    const llama_rope_params rp = model.get_rope_params_indexer(cparams, il);

    ggml_tensor * res = build_rope_impl(ctx0, cur, pos, hparams, rp);

    return rp.n_rot > 0 && rp.n_offs > 0 ? ggml_rope_set_offset(res, rp.n_offs) : res;
}

ggml_tensor * llm_graph_context::get_weight_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::get_input_scale(const ggml_tensor * w) const {
    ggml_tensor * s = w_scales ? w_scales->get_input(w) : nullptr;
    // weights shared from the target model
    if (s == nullptr && cparams.ctx_other) {
        s = llama_get_model(cparams.ctx_other)->w_scales.get_input(w);
    }
    return s;
}

ggml_tensor * llm_graph_context::build_lora_mm(
          ggml_tensor * w,
          ggml_tensor * cur) const {
    if (tequila && !tequila->empty()) {
        auto it = tequila->find(w);
        if (it != tequila->end()) {
            return build_tequila_mm(it->second, cur);
        }
    }
    if (littlebit && !littlebit->empty()) {
        auto it = littlebit->find(w);
        if (it != littlebit->end()) {
            return build_littlebit_mm(it->second, cur);
        }
    }

    // a Hadamard-folded weight reads the transformed input; a LoRA delta lives in the primal basis and reads `cur`
    ggml_tensor * cur_mm  = build_hadamard_input(w, cur);
    ggml_tensor * w_scale = get_weight_scale(w);
    ggml_tensor * i_scale = get_input_scale(w);
    const bool can_fuse_lora = (cur_mm == cur && w_scale == nullptr && i_scale == nullptr && w->type != GGML_TYPE_NVFP4);

    // PolarQuant: NO graph-level FWHT. Activation rotation is done inside the kernels:
    // - cuBLAS path: dequant produces original values (IFWHT in dequant kernel)
    // - dp4a path: Q8_1 quantize includes FWHT inline
    // This avoids CUDA graph capture issues with dynamic shared memory.

    ggml_tensor * res = nullptr;

    // Fused LoRA: Y = W^T @ X + scale * B^T @ (A^T @ X)
    // MUL_MAT_LORA produces fewer graph nodes (7,346 vs 7,922) and higher tok/s
    // (5,435 vs 4,589 at ctx=512) compared to the decomposed path.
    bool first = true;
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) { continue; }
        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);
        ggml_tensor * la = lora_w(lw->a);   // ZeRO stage 3: the gathered factors (one gather per use)
        ggml_tensor * lb = lora_w(lw->b);
        if (first) {
            ggml_tensor * fused = can_fuse_lora ? ggml_mul_mat_lora(ctx0, w, cur, la, lb, scale) : nullptr;
            // the fused kernels read F32 factors; a BF16 / F16 adapter (trained with stochastic rounding / a master copy) takes the decomposed mul_mats
            if (fused && la->type == GGML_TYPE_F32 && lb->type == GGML_TYPE_F32 && lora_op_on_device(w, fused)) {
                res = fused;
            } else {   // the same result from ops the device has (the backward of the fused op is built from the same mul_mats)
                res = ggml_mul_mat_ext(ctx0, w, cur_mm, w_scale, i_scale);
                if (w->type == GGML_TYPE_NVFP4) {
                    ggml_prec_set_acc(res, GGML_PREC_BF16);
                }
                prec_policy.apply(res, w);
                res = ggml_add(ctx0, res, ggml_scale(ctx0, ggml_mul_mat(ctx0, lb, ggml_mul_mat(ctx0, la, cur)), scale));
            }
            first = false;
        } else {
            ggml_tensor * ab_cur = ggml_mul_mat(ctx0, lb, ggml_mul_mat(ctx0, la, cur));
            res = lora_add_scaled(ctx0, w, res, ab_cur, scale);
        }
    }
    if (!res) {
        res = ggml_mul_mat_ext(ctx0, w, cur_mm, w_scale, i_scale);
        if (w->type == GGML_TYPE_NVFP4) {
            ggml_prec_set_acc(res, GGML_PREC_BF16);
        }
        prec_policy.apply(res, w);
    }

    return res;
}

ggml_tensor * llama_build_tucker_core_id(
        ggml_context * ctx0,
        const llama_tucker_linear & tucker,
        ggml_tensor * cur,
        ggml_tensor * ids,
        ggml_tensor * z_in_cached) {
    GGML_ASSERT(tucker.is_active());
    if (cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float)) {
        cur = ggml_cont(ctx0, ggml_cast(ctx0, cur, GGML_TYPE_F32));
    }
    const int64_t d_in   = cur->ne[0];
    const int64_t n_x    = cur->ne[1];
    const int64_t n_tok  = cur->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t r_in   = tucker.core->ne[0];
    const int64_t r_out  = tucker.core->ne[1];
    const int64_t r_e    = tucker.core->ne[2];

    // Step 1: Shared input projection z_in = U_in^T @ x -> [r_in, n_x, n_tok] (reused when shared across Gate+Up)
    ggml_tensor * z_in    = z_in_cached;
    ggml_tensor * z_in_2d = nullptr;
    if (z_in) {
        GGML_ASSERT(z_in->ne[0] == r_in && z_in->ne[1] == n_x && z_in->ne[2] == n_tok);
        z_in_2d = ggml_reshape_2d(ctx0, z_in, r_in, n_x * n_tok);
    } else {
        ggml_tensor * cur_2d = ggml_reshape_2d(ctx0, cur, d_in, n_x * n_tok);
        z_in_2d              = ggml_mul_mat(ctx0, tucker.u_in, cur_2d);
        z_in                 = ggml_reshape_3d(ctx0, z_in_2d, r_in, n_x, n_tok);
    }

    ggml_tensor * ids_c = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx0, ids);
    const bool core_direct_type = (tucker.core->type == GGML_TYPE_F16 ||
                                   tucker.core->type == GGML_TYPE_F32 ||
                                   tucker.core->type == GGML_TYPE_Q8_0);

    // Step 2: Core contraction -> z_core [r_out, n_used, n_tok] (with fused optional per-expert scale)
    ggml_tensor * z_core = nullptr;
    bool scale_applied = false;
    if (tucker.u_e == nullptr) {
        // Direct per-expert core [r_in, r_out, n_expert]:
        // Decode (small n_tok): single-pass GGML_OP_TUCKER_CONTRACT caches z_in in shared memory & fuses scale.
        // Prefill (larger n_tok) or non-F16/F32/Q8_0 core: tensor-core batched MUL_MAT_ID.
        if (n_tok <= 4 && core_direct_type && r_in <= 1024) {
            z_core = ggml_tucker_core_contract(ctx0, tucker.core, z_in, ids_c, nullptr, tucker.scale);
            scale_applied = true;
        } else {
            z_core = ggml_mul_mat_id(ctx0, tucker.core, z_in, ids_c);
        }
    } else {
        // Mode-3/4 factorized core [r_in, r_out, r_e] + u_e [r_e, n_expert]:
        // Decode (small n_tok): single-pass direct contraction (no all_c intermediate, smem-cached z_in + u_e, fused scale).
        // Prefill (larger n_tok) or large r_e: GEMM all_c = core_2d @ z_in_2d followed by single-pass fused mode-3 reduce.
        if (n_tok <= 4 && core_direct_type && r_in <= 1024 && r_e <= 64) {
            z_core = ggml_tucker_core_contract(ctx0, tucker.core, z_in, ids_c, tucker.u_e, tucker.scale);
            scale_applied = true;
        } else {
            ggml_tensor * core_2d  = ggml_reshape_2d(ctx0, tucker.core, r_in, r_out * r_e);
            ggml_tensor * all_c_2d = ggml_mul_mat(ctx0, core_2d, z_in_2d);
            ggml_tensor * all_c_3d = ggml_reshape_3d(ctx0, all_c_2d, r_out * r_e, n_x, n_tok);
            z_core = ggml_tucker_mode3_reduce(ctx0, all_c_3d, tucker.u_e, ids_c, tucker.scale, r_out);
            scale_applied = true;
        }
    }

    if (tucker.scale && !scale_applied) {
        ggml_tensor * ids_flat = ggml_reshape_1d(ctx0, ids_c, n_used * n_tok);
        ggml_tensor * sc_2d    = ggml_reshape_2d(ctx0, tucker.scale, 1, tucker.scale->ne[0]);
        ggml_tensor * sc_sel   = ggml_get_rows(ctx0, sc_2d, ids_flat);
        if (sc_sel->type != GGML_TYPE_F32) {
            sc_sel = ggml_cast(ctx0, sc_sel, GGML_TYPE_F32);
        }
        sc_sel = ggml_reshape_3d(ctx0, sc_sel, 1, n_used, n_tok);
        z_core = ggml_mul(ctx0, z_core, sc_sel);
    }

    return z_core;
}

ggml_tensor * llama_build_tucker_mm_id(
        ggml_context * ctx0,
        const llama_tucker_linear & tucker,
        ggml_tensor * cur,
        ggml_tensor * ids,
        ggml_tensor * z_in_cached) {
    ggml_tensor * z_core    = llama_build_tucker_core_id(ctx0, tucker, cur, ids, z_in_cached);
    const int64_t r_out     = z_core->ne[0];
    const int64_t n_used    = z_core->ne[1];
    const int64_t n_tok     = z_core->ne[2];
    const int64_t d_out     = tucker.u_out->ne[1];
    ggml_tensor * z_core_2d = ggml_reshape_2d(ctx0, z_core, r_out, n_used * n_tok);
    ggml_tensor * y_2d      = ggml_mul_mat(ctx0, tucker.u_out, z_core_2d);
    return ggml_reshape_3d(ctx0, y_2d, d_out, n_used, n_tok);
}

const llama_littlebit_linear * llm_graph_context::find_littlebit_linear(const ggml_tensor * w) const {
    if (!w || !littlebit || littlebit->empty()) {
        return nullptr;
    }
    auto it = littlebit->find(w);
    return (it != littlebit->end()) ? &it->second : nullptr;
}

void llm_graph_context::build_tucker_gate_up_pre(
        ggml_tensor * up_w,
        ggml_tensor * gate_w,
        ggml_tensor * cur,
        ggml_tensor * ids,
        ggml_tensor *& y_tk_up,
        ggml_tensor *& y_tk_gate) const {
    y_tk_up   = nullptr;
    y_tk_gate = nullptr;
    const llama_littlebit_linear * up_lb   = find_littlebit_linear(up_w);
    const llama_littlebit_linear * gate_lb = find_littlebit_linear(gate_w);
    const bool up_has_tk   = (up_lb   && up_lb->tucker.is_active()   && up_lb->flatquant.pl   == nullptr);
    const bool gate_has_tk = (gate_lb && gate_lb->tucker.is_active() && gate_lb->flatquant.pl == nullptr);
    if (!up_has_tk && !gate_has_tk) {
        return;
    }
    ggml_tensor * cur_f32 = cur;
    if (cur_f32->type != GGML_TYPE_F32 || cur_f32->nb[0] != sizeof(float)) {
        cur_f32 = ggml_cont(ctx0, ggml_cast(ctx0, cur_f32, GGML_TYPE_F32));
    }
    // Share U_in^T @ x across gate and up when both reference the same joint u_in tensor
    ggml_tensor * z_in_shared = nullptr;
    if (up_has_tk && gate_has_tk && up_lb->tucker.u_in == gate_lb->tucker.u_in) {
        const int64_t d_in  = cur_f32->ne[0];
        const int64_t n_x   = cur_f32->ne[1];
        const int64_t n_tok = cur_f32->ne[2];
        const int64_t r_in  = up_lb->tucker.u_in->ne[1];
        ggml_tensor * cur_2d = ggml_reshape_2d(ctx0, cur_f32, d_in, n_x * n_tok);
        ggml_tensor * z_2d   = ggml_mul_mat(ctx0, up_lb->tucker.u_in, cur_2d);
        z_in_shared          = ggml_reshape_3d(ctx0, z_2d, r_in, n_x, n_tok);
    }
    if (up_has_tk) {
        y_tk_up = llama_build_tucker_mm_id(ctx0, up_lb->tucker, cur_f32, ids, z_in_shared);
        ggml_build_forward_expand(gf, y_tk_up);
    }
    if (gate_has_tk) {
        y_tk_gate = llama_build_tucker_mm_id(ctx0, gate_lb->tucker, cur_f32, ids, z_in_shared);
        ggml_build_forward_expand(gf, y_tk_gate);
    }
}

ggml_tensor * llm_graph_context::build_tucker_down_hoist(
        ggml_tensor * down_w,
        ggml_tensor * cur,
        ggml_tensor * ids,
        ggml_tensor * weights) const {
    if (cparams.kv_grad_passthrough || !ids || ids->ne[0] <= 1) {
        return nullptr;
    }
    const llama_littlebit_linear * down_lb = find_littlebit_linear(down_w);
    if (!down_lb || !down_lb->tucker.is_active() || down_lb->flatquant.pl != nullptr) {
        return nullptr;
    }
    // Keep standalone Tucker-only linears on the normal path
    const bool has_base = (down_lb->dense_weight != nullptr) || (down_lb->tdmoe.core != nullptr) ||
                          down_lb->tequila.is_bitcos() ||
                          (down_lb->tequila.packed != nullptr) || (down_lb->nestquant_e8.codes != nullptr) ||
                          (down_lb->flute.packed != nullptr) || (down_lb->qtip.packed_bits != nullptr) ||
                          (down_lb->primary.u != nullptr);
    if (!has_base) {
        return nullptr;
    }
    if (dynaexq) {
        llama_dynaexq_projection_binding binding{};
        if (dynaexq->get_binding_by_tensor(down_w, &binding)) {
            return nullptr;
        }
    }
    ggml_tensor * cur_f32 = cur;
    if (cur_f32->type != GGML_TYPE_F32 || cur_f32->nb[0] != sizeof(float)) {
        cur_f32 = ggml_cont(ctx0, ggml_cast(ctx0, cur_f32, GGML_TYPE_F32));
    }
    ggml_tensor * z_core = llama_build_tucker_core_id(ctx0, down_lb->tucker, cur_f32, ids);
    ggml_tensor * w_tk   = weights;
    if (down_lb->se_ids && down_lb->se_weights) {
        ggml_tensor * se_mask  = ggml_super_expert_route_mask(ctx0, ids, down_lb->se_ids);
        ggml_tensor * inv_mask = ggml_scale_bias(ctx0, se_mask, -1.0f, 1.0f);
        w_tk = ggml_mul(ctx0, weights, inv_mask);
    }
    ggml_tensor * z_sum  = ggml_dsv4_moe_wsum(ctx0, z_core, w_tk);
    ggml_tensor * y_tk_down = ggml_mul_mat(ctx0, down_lb->tucker.u_out, z_sum);
    ggml_build_forward_expand(gf, y_tk_down);
    return y_tk_down;
}

ggml_tensor * llm_graph_context::build_littlebit_mm_id(
        const llama_littlebit_linear & lb,
        ggml_tensor * cur,
        ggml_tensor * ids,
        bool skip_tucker,
        ggml_tensor * tucker_y_pre) const {
    if (lb.flatquant.pl) {
        cur = apply_flatquant_ost(ctx0, lb.flatquant, cur);
    }
    // the op wants F32 activations [d_in, n_x, n_tokens] with contiguous rows
    if (cur->type != GGML_TYPE_F32 || cur->nb[0] != sizeof(float)) {
        cur = ggml_cont(ctx0, ggml_cast(ctx0, cur, GGML_TYPE_F32));
    }
    const bool is_dense        = (lb.dense_weight != nullptr);
    const bool is_tdmoe        = (lb.tdmoe.core != nullptr);
    const bool is_bitcos       = lb.tequila.is_bitcos();
    const bool is_tequila      = (lb.tequila.packed != nullptr);
    const bool is_nestquant_e8 = (lb.nestquant_e8.codes != nullptr);
    const bool is_flute        = (lb.flute.packed != nullptr);
    const bool is_qtip         = (lb.qtip.packed_bits != nullptr);
    const bool is_tucker_only  = !is_dense && !is_tdmoe && !is_bitcos && !is_tequila && !is_nestquant_e8 &&
                                 !is_flute && !is_qtip && (lb.primary.u == nullptr) && lb.tucker.is_active();
    const int64_t d_out = is_dense        ? lb.dense_weight->ne[1]
                        : is_tdmoe        ? lb.tdmoe.u->ne[1]
                        : is_bitcos       ? lb.tequila.bitcos_bitmap->ne[1]
                        : is_tequila      ? lb.tequila.packed->ne[1]
                        : is_nestquant_e8 ? lb.nestquant_e8.codes->ne[1]
                        : is_flute        ? lb.flute.packed->ne[1]
                        : is_qtip         ? lb.qtip.packed_bits->ne[1]
                        : is_tucker_only  ? lb.tucker.d_out
                        : lb.primary.u->ne[1];
    const bool apply_tucker = lb.tucker.is_active() && (!skip_tucker || is_tucker_only);
    // Pre-expand Tucker before FLUTE/QTIP (the only projections with fused add_ext GPU kernels) so the
    // downstream FLUTE/QTIP + CSR + bias + Tucker + SE block stays strictly contiguous in cgraph->nodes.
    ggml_tensor * y_tk = nullptr;
    if (apply_tucker && !is_tucker_only) {
        if (tucker_y_pre) {
            y_tk = tucker_y_pre;
        } else if (is_flute || is_qtip) {
            y_tk = llama_build_tucker_mm_id(ctx0, lb.tucker, cur, ids);
            ggml_build_forward_expand(gf, y_tk);
        }
    }
    ggml_tensor * y = nullptr;
    bool fused_tequila_overlays = false;
    if (is_dense) {
        y = ggml_mul_mat_id(ctx0, lb.dense_weight, cur, ids);
    } else if (is_tdmoe) {
        // Amortized 3-step TD-MoE Tucker contraction:
        //   1) x_proj = V_shared @ x         (computed ONCE when cur->ne[1] == 1!)
        //   2) z      = Core[e]  @ x_proj    (tiny per-expert core MUL_MAT_ID)
        //   3) y      = U_shared @ z         (shared output projection)
        ggml_tensor * x_proj = ggml_mul_mat(ctx0, lb.tdmoe.v, cur);
        ggml_tensor * z      = ggml_mul_mat_id(ctx0, lb.tdmoe.core, x_proj, ids);
        y                    = ggml_mul_mat(ctx0, lb.tdmoe.u, z);
    } else if (is_bitcos) {
        y = ggml_bitcos_mul_mat_id(ctx0, lb.tequila.bitcos_bitmap, lb.tequila.bitcos_signs,
                                   lb.tequila.bitcos_row_nz_off, lb.tequila.bitcos_scales,
                                   lb.tequila.bitcos_bias, cur, ids, lb.tequila.d_in);
    } else if (is_tequila) {
        if ((lb.bias || lb.se_ids) && !(lb.se_ids && apply_tucker)) {
            y = ggml_tequila_mul_mat_id_ext(ctx0, lb.tequila.packed, lb.tequila.scales, lb.tequila.bias,
                                            lb.bias, lb.se_ids, lb.se_weights, cur, ids, lb.tequila.d_in);
            fused_tequila_overlays = true;
        } else {
            y = ggml_tequila_mul_mat_id(ctx0, lb.tequila.packed, lb.tequila.scales, lb.tequila.bias, cur, ids, lb.tequila.d_in);
        }
    } else if (is_nestquant_e8) {
        y = ggml_nestquant_e8_mul_mat_id(ctx0, lb.nestquant_e8.codes, lb.nestquant_e8.scales, cur, ids,
                                         lb.nestquant_e8.l1, lb.nestquant_e8.l2,
                                         lb.nestquant_e8.q, lb.nestquant_e8.group_size, lb.nestquant_e8.hadamard_dim);
    } else if (is_flute) {
        y = ggml_flute_lut_mul_mat_id(ctx0, lb.flute.packed, lb.flute.scales, lb.flute.vec_lut, cur, ids,
                                      lb.flute.l1, lb.flute.l2,
                                      lb.flute.bits, lb.flute.group_size);
    } else if (is_qtip) {
        y = ggml_qtip_mul_mat_id(ctx0, lb.qtip.packed_bits, lb.qtip.scales, lb.qtip.init_states, lb.qtip.codebook, cur, ids,
                                 (int32_t) lb.qtip.d_in, lb.qtip.L, lb.qtip.R, lb.qtip.group_size);
    } else if (is_tucker_only) {
        y = tucker_y_pre ? tucker_y_pre : llama_build_tucker_mm_id(ctx0, lb.tucker, cur, ids);
    } else {
        const auto & p = lb.primary;
        if (lb.residual.u && !getenv("LLAMA_LITTLEBIT_UNFUSED")) {
            const auto & r = lb.residual;
            ggml_tensor * fused = ggml_littlebit_mul_mat_id_res(ctx0, p.u, cur, p.v, p.h, p.g, p.l, ids, r.u, r.v, r.h, r.g, r.l);
            if (!p.u->buffer) {
                y = fused;
            } else {
                ggml_backend_dev_t dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(p.u->buffer));
                if (!dev || ggml_backend_dev_supports_op(dev, fused)) {
                    y = fused;
                }
            }
        }
        if (!y) {
            y = ggml_littlebit_mul_mat_id(ctx0, p.u, cur, p.v, p.h, p.g, p.l, ids);
            if (lb.residual.u) {
                const auto & r = lb.residual;
                y = ggml_add(ctx0, y, ggml_littlebit_mul_mat_id(ctx0, r.u, cur, r.v, r.h, r.g, r.l, ids));
            }
        }
    }
    // Optional Cross-Expert Shared Basis (BitsMoE single or Sub-MoE K-cluster): y += alpha[expert_id] * LB_shared[group(expert_id)](cur)
    if (lb.shared.u) {
        const auto & s = lb.shared;
        const int64_t d_in = cur->ne[0];
        const int64_t n_x = cur->ne[1];
        const int64_t n_tok = cur->ne[2];
        const int64_t n_used = ids->ne[0];
        ggml_tensor * ids_c = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx0, ids);
        ggml_tensor * ids_flat = (lb.shared_group_ids || lb.shared_alpha)
            ? ggml_reshape_1d(ctx0, ids_c, n_used * n_tok) : nullptr;
        ggml_tensor * y_sh = nullptr;
        if (lb.shared_group_ids) {
            ggml_tensor * gmap_2d = ggml_reshape_2d(ctx0, lb.shared_group_ids, 1, lb.shared_group_ids->ne[0]);
            ggml_tensor * gids = ggml_reshape_2d(ctx0, ggml_get_rows(ctx0, gmap_2d, ids_flat), n_used, n_tok);
            y_sh = ggml_littlebit_mul_mat_id(ctx0, s.u, cur, s.v, s.h, s.g, s.l, gids);
        } else {
            ggml_tensor * cur_2d = ggml_reshape_2d(ctx0, cur, d_in, n_x * n_tok);
            y_sh = ggml_littlebit_mul_mat(ctx0, s.u, cur_2d, s.v, s.h, s.g, s.l);
            y_sh = ggml_reshape_3d(ctx0, y_sh, s.u->ne[1], n_x, n_tok);
            if (n_x != n_used) {
                y_sh = ggml_repeat(ctx0, y_sh, y);
            }
        }
        if (lb.shared_alpha) {
            ggml_tensor * alpha_2d = ggml_reshape_2d(ctx0, lb.shared_alpha, 1, lb.shared_alpha->ne[0]);
            ggml_tensor * a_sel = ggml_get_rows(ctx0, alpha_2d, ids_flat);
            if (a_sel->type != GGML_TYPE_F32) {
                a_sel = ggml_cast(ctx0, a_sel, GGML_TYPE_F32);
            }
            a_sel = ggml_reshape_3d(ctx0, a_sel, 1, n_used, n_tok);
            y_sh = ggml_mul(ctx0, y_sh, a_sel);
        }
        y = ggml_add(ctx0, y, y_sh);
    }
    // Optional SpQR / Apple Super-Weights sparse CSR residual: y += W_sparse[e] @ x
    if (lb.sparse_row_ptr) {
        y = ggml_add(ctx0, y, ggml_sparse_csr_mul_mat_id(ctx0, lb.sparse_row_ptr, lb.sparse_col_idx, lb.sparse_val, cur, ids, d_out));
    }
    // Optional KBVQ-MoE channel-wise affine bias correction: y += bias[:, e]
    if (lb.bias && !fused_tequila_overlays) {
        const int64_t n_used = ids->ne[0];
        const int64_t n_tok  = cur->ne[2];
        ggml_tensor * ids_c = ggml_is_contiguous(ids) ? ids : ggml_cont(ctx0, ids);
        ggml_tensor * ids_flat = ggml_reshape_1d(ctx0, ids_c, n_used * n_tok);
        ggml_tensor * bias_sel = ggml_get_rows(ctx0, lb.bias, ids_flat);
        if (bias_sel->type != GGML_TYPE_F32) {
            bias_sel = ggml_cast(ctx0, bias_sel, GGML_TYPE_F32);
        }
        bias_sel = ggml_reshape_3d(ctx0, bias_sel, d_out, n_used, n_tok);
        y = ggml_add(ctx0, y, bias_sel);
    }
    // Optional 3D/4D Cross-Expert & Cross-Layer Tucker shared-subspace overlay:
    // y += scale[e] * U_out @ C[e] @ (U_in^T @ x) (added before Super-Expert bypass so SE replaces full low-bit + Tucker output).
    if (apply_tucker && !is_tucker_only) {
        if (!y_tk) {
            y_tk = llama_build_tucker_mm_id(ctx0, lb.tucker, cur, ids);
        }
        y = ggml_add(ctx0, y, y_tk);
    }
    // Optional intra-layer Super-Expert mixed-precision dense bypass (100% CUDA-graph safe, zero host sync):
    // For routed experts present in se_ids, replace low-bit output with exact high-precision dense MUL_MAT_ID output.
    if (lb.se_ids && lb.se_weights && !fused_tequila_overlays) {
        ggml_tensor * se_slot_ids = ggml_super_expert_route_ids (ctx0, ids, lb.se_ids);
        ggml_tensor * y_se        = ggml_mul_mat_id(ctx0, lb.se_weights, cur, se_slot_ids);
        // Ensure both branches are materialized before the blend subgraph so CUDA/HIP can fuse it cleanly.
        ggml_build_forward_expand(gf, y);
        ggml_build_forward_expand(gf, y_se);
        ggml_tensor * se_mask     = ggml_super_expert_route_mask(ctx0, ids, lb.se_ids);
        ggml_tensor * inv_mask    = ggml_scale_bias(ctx0, se_mask, -1.0f, 1.0f);
        y = ggml_add(ctx0, ggml_mul(ctx0, y_se, se_mask), ggml_mul(ctx0, y, inv_mask));
        // Keep the blend subgraph contiguous with y_se before the next sibling projection (e.g. ffn_gate after ffn_up).
        ggml_build_forward_expand(gf, y);
        if (y_tk && !tucker_y_pre) {
            // Single-projection path: keep local Tucker residual live across SE blend so fused FLUTE+Tucker+SE never aliases it.
            // Callers passing tucker_y_pre (Gate+Up+SwiGLU) emit their keep-alive views AFTER swiglu_split so up/gate/glu stay contiguous.
            ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk, 1, 0));
        }
    }
    return y;
}


llm_graph_amax_src1 llm_graph_context::build_amax_src1_f16(
          ggml_tensor * cur) const {
    llm_graph_amax_src1 result = {
        /*.res     =*/ cur,
        /*.scale_s =*/ nullptr,
    };

    const int64_t n_embd = cur->ne[0];

    // amax = max|cur| along the rows for each [expert, token] -> [1, n_expert, n_tokens]
    ggml_tensor * ab = ggml_abs(ctx0, cur);
    ggml_tensor * amax = ggml_pool_1d(ctx0, ab, GGML_OP_POOL_MAX, n_embd, n_embd, 0);

    // ref: https://github.com/ggml-org/llama.cpp/pull/26223
    constexpr float k_log2_e = 1.4426950408889634f; // 1 / ln(2)
    constexpr float k_ln_2   = 0.6931471805599453f;

    ggml_tensor * e;
    // note: this can technically be:
    // e = ggml_scale(ctx0, amax, 1.0f/32768.0f);
    // but we leave x32 headroom for the F16 sums of 32 values in Q8 activation blocks
    e = ggml_scale(ctx0, amax, 1.0f/1024.0f);
    e = ggml_log  (ctx0, e);
    e = ggml_scale(ctx0, e, k_log2_e);
    e = ggml_ceil (ctx0, e);
    e = ggml_clamp(ctx0, e, 0.0f, 127.0f);
    e = ggml_scale(ctx0, e, k_ln_2);
    e = ggml_exp  (ctx0, e);

    result = {
        /*.res     =*/ ggml_div(ctx0, cur, e),
        /*.scale_s =*/ e,
    };

    return result;
}

void llm_graph_context::set_prec_mm_id(ggml_tensor * res, const ggml_tensor * w) const {
    if (w->type == GGML_TYPE_NVFP4) {
        ggml_prec_set_acc(res, GGML_PREC_BF16);
    }

    // after the NVFP4 default, so that the policy can request a higher precision
    prec_policy.apply(res, w);
}

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          ggml_tensor * slots,
                 bool   cached,
                  int   il,
                 bool   skip_tucker,
          ggml_tensor * tucker_y_pre) const {
    ggml_tensor * res = nullptr;
    if (slots == nullptr && tequila && !tequila->empty()) {
        auto it = tequila->find(w);
        if (it != tequila->end()) {
            res = build_tequila_mm_id(it->second, cur, ids);
        }
    }
    if (!res && slots == nullptr && littlebit && !littlebit->empty()) {
        auto it = littlebit->find(w);
        if (it != littlebit->end()) {
            res = build_littlebit_mm_id(it->second, cur, ids, skip_tucker, tucker_y_pre);
        }
    }
    if (!res) {
        ggml_tensor * w_s = get_weight_scale(w);
        ggml_tensor * x_s = get_input_scale(w);
        // as in build_lora_mm: the folded weight reads the transformed input, the LoRA delta reads `cur`
        ggml_tensor * cur_mm = build_hadamard_input(w, cur);
        // the experts in the MoE cache are selected by their slots
        res = slots == nullptr ?
            ggml_mul_mat_id_ext(ctx0, w, cur_mm, ids, w_s, x_s) :
            ggml_mul_mat_id_ext(ctx0, cached ? moe_cache->get_experts(w, il) : w, cur_mm, slots,
                w_s ? (cached ? moe_cache->get_scales(w, LLAMA_MOE_CACHE_SCALE_WEIGHT, il) : w_s) : nullptr,
                x_s ? (cached ? moe_cache->get_scales(w, LLAMA_MOE_CACHE_SCALE_INPUT,  il) : x_s) : nullptr);

        set_prec_mm_id(res, w);

        if (slots != nullptr && cached) {
            moe_cache->set_matmul_backend(*this, res, w, il);
        }

        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(w);
            if (lw == nullptr) {
                continue;
            }

            const float scale = lw->get_scale(lora.first->alpha, lora.second);

            ggml_tensor * ab_cur = ggml_mul_mat(
                    ctx0, lora_w(lw->b),
                    ggml_mul_mat(ctx0, lora_w(lw->a), cur)
                    );

            if (!ggml_are_same_shape(ab_cur, res)) {
                ab_cur = ggml_repeat(ctx0, ab_cur, res);
            }

            res = lora_add_scaled(ctx0, w, res, ab_cur, scale);
        }
    }

    // DynaExq async FP8/F16 hot-expert post-floor override:
    // Cold/in-flight experts stay at bit-exact `res` (1-bit VRAM floor), while resident hot & pinned
    // Super Experts are replaced in-place by exact FP8/F16 matvec on GPU/CPU with zero host stalls.
    if (dynaexq) {
        llama_dynaexq_projection_binding binding{};
        if (dynaexq->get_binding_by_tensor(w, &binding)) {
            ggml_tensor * cur_f32 = cur;
            if (cur_f32->type != GGML_TYPE_F32 || cur_f32->nb[0] != sizeof(float)) {
                cur_f32 = ggml_cont(ctx0, ggml_cast(ctx0, cur_f32, GGML_TYPE_F32));
            }
            uint8_t op_params[GGML_MAX_OP_PARAMS] = {};
            if (dynaexq->fill_op_params(binding, /*record_routing=*/ true, op_params, sizeof(op_params))) {
                res = ggml_dynaexq_override_id(ctx0, res, cur_f32, ids, op_params, sizeof(op_params), /*inplace=*/ true);
            }
        }
    }

    return res;
}

ggml_tensor * llm_graph_context::build_norm(
         ggml_tensor * cur,
         ggml_tensor * mw,
         ggml_tensor * mb,
       llm_norm_type   type,
                 int   il) const {
    switch (type) {
        case LLM_NORM:       cur = ggml_norm    (ctx0, cur, hparams.f_norm_eps);     break;
        case LLM_NORM_RMS:   cur = ggml_rms_norm(ctx0, cur, hparams.f_norm_rms_eps); break;
        case LLM_NORM_GROUP:
            {
                cur = ggml_reshape_3d(ctx0, cur, cur->ne[0], 1, cur->ne[1]);
                cur = ggml_group_norm(ctx0, cur, hparams.n_norm_groups, hparams.f_norm_group_eps);
                cur = ggml_reshape_2d(ctx0, cur, cur->ne[0],    cur->ne[2]);
            } break;
    }

    if (mw || mb) {
        cb(cur, "norm", il);
    }

    if (mw) {
        cur = ggml_mul(ctx0, cur, mw);
        if (mb) {
            cb(cur, "norm_w", il);
        }
    }

    if (mb) {
        cur = ggml_add(ctx0, cur, mb);
    }

    return cur;
}


llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head,
                  int64_t   n_head,
                  int64_t   n_head_kv,
                      int   il) const {
    return build_qkv(layer, cur,
            n_embd_head, n_head,
            n_embd_head, n_head_kv,
            n_embd_head, n_head_kv,
            il);
}

llm_graph_qkv llm_graph_context::build_qkv(
        const llama_layer & layer,
              ggml_tensor * cur,
                  int64_t   n_embd_head_q,
                  int64_t   n_head_q,
                  int64_t   n_embd_head_k,
                  int64_t   n_head_k,
                  int64_t   n_embd_head_v,
                  int64_t   n_head_v,
                      int   il,
                     bool   reshape) const {
    const int64_t n_embd_q = n_embd_head_q * n_head_q;
    const int64_t n_embd_k = n_embd_head_k * n_head_k;

    ggml_tensor * Qcur, * Kcur, * Vcur;

    if (layer.wqkv) {
        // fused QKV path
        ggml_tensor * qkv = build_lora_mm(layer.wqkv, cur);
        cb(qkv, "wqkv", il);
        if (layer.wqkv_b) {
            qkv = ggml_add(ctx0, qkv, layer.wqkv_b);
            cb(qkv, "wqkv_b", il);
        } else if (layer.wq_b && layer.wk_b && layer.wv_b) {
            // Fused weights may coexist with separate Q/K/V biases in legacy or custom GGUFs.
            ggml_tensor * qkv_b = ggml_concat(ctx0, ggml_concat(ctx0, layer.wq_b, layer.wk_b, 0), layer.wv_b, 0);
            qkv = ggml_add(ctx0, qkv, qkv_b);
            cb(qkv, "wqkv_b", il);
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            qkv = ggml_clamp(ctx0, qkv, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(qkv, "wqkv_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_view_3d(ctx0, qkv, n_embd_head_q, n_head_q, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_q), qkv->nb[1], 0);
            Kcur = ggml_view_3d(ctx0, qkv, n_embd_head_k, n_head_k, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_k), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_3d(ctx0, qkv, n_embd_head_v, n_head_v, n_tokens,
                ggml_row_size(qkv->type, n_embd_head_v), qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        } else {
            Qcur = ggml_view_2d(ctx0, qkv, n_embd_q, n_tokens, qkv->nb[1], 0);
            Kcur = ggml_view_2d(ctx0, qkv, n_embd_k, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q));
            Vcur = ggml_view_2d(ctx0, qkv, n_embd_head_v * n_head_v, n_tokens, qkv->nb[1],
                ggml_row_size(qkv->type, n_embd_q + n_embd_k));
        }
        if (!reshape) {
            Qcur = ggml_cont(ctx0, Qcur);
            Kcur = ggml_cont(ctx0, Kcur);
            Vcur = ggml_cont(ctx0, Vcur);
        }
    } else {
        // separate Q/K/V path
        Qcur = build_lora_mm(layer.wq, cur);
        if (reshape) {
            cb(Qcur, "Qcur", il);
        }
        if (layer.wq_b) {
            Qcur = ggml_add(ctx0, Qcur, layer.wq_b);
            if (reshape) {
                cb(Qcur, "Qcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Qcur = ggml_clamp(ctx0, Qcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Qcur, "Qcur_clamped", il);
        }
        Kcur = build_lora_mm(layer.wk, cur);
        if (reshape) {
            cb(Kcur, "Kcur", il);
        }
        if (layer.wk_b) {
            Kcur = ggml_add(ctx0, Kcur, layer.wk_b);
            if (reshape) {
                cb(Kcur, "Kcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Kcur = ggml_clamp(ctx0, Kcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Kcur, "Kcur_clamped", il);
        }
        Vcur = build_lora_mm(layer.wv, cur);
        if (reshape) {
            cb(Vcur, "Vcur", il);
        }
        if (layer.wv_b) {
            Vcur = ggml_add(ctx0, Vcur, layer.wv_b);
            if (reshape) {
                cb(Vcur, "Vcur", il);
            }
        }
        if (reshape && hparams.f_clamp_kqv > 0.0f) {
            Vcur = ggml_clamp(ctx0, Vcur, -hparams.f_clamp_kqv, hparams.f_clamp_kqv);
            cb(Vcur, "Vcur_clamped", il);
        }
        if (reshape) {
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head_q, n_head_q, n_tokens);
            Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head_k, n_head_k, n_tokens);
            Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head_v, n_head_v, n_tokens);
        }
    }

    if (reshape) {
        cb(Qcur, "Qcur", il);
        cb(Kcur, "Kcur", il);
        cb(Vcur, "Vcur", il);
    }

    return { Qcur, Kcur, Vcur };
}


static ggml_tensor * build_relu_clamp(ggml_context * ctx, ggml_tensor * x, float limit) {
    if (limit > 0) {
        x = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, x, 1.0f/limit)), limit);
    }
    return ggml_relu(ctx, x);
}

ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    const llm_arch arch = model.arch;

    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (gate) {
        switch (type_gate) {
            case LLM_FFN_SEQ:
                {
                    cur = build_lora_mm(gate, tmp);
                    cb(cur, "ffn_gate", il);
                } break;
            case LLM_FFN_PAR:
                {
                    cur = build_lora_mm(gate, cur);
                    cb(cur, "ffn_gate", il);
                } break;
        }

        if (gate_b) {
            cur = ggml_add(ctx0, cur, gate_b);
            cb(cur, "ffn_gate_b", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                if (il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        if (arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0)) {
                            cur = ggml_swiglu_clamp(ctx0, cur, tmp, limit);
                        } else {
                            tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                            cb(tmp, "ffn_up_clamped", il);
                            ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                            cb(gate_act, "ffn_silu", il);
                            gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                            cb(gate_act, "ffn_silu_clamped", il);
                            cur = ggml_mul(ctx0, gate_act, tmp);
                        }
                        cb(cur, "ffn_swiglu_limited", il);
                        type_gate = LLM_FFN_SEQ;
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_swiglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu(ctx0, cur);
                cb(cur, "ffn_gelu", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_GELU_ERF:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_geglu_erf_split(ctx0, cur, tmp);
                cb(cur, "ffn_geglu_erf", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_gelu_erf(ctx0, cur);
                cb(cur, "ffn_gelu_erf", il);
                if (act_scales != NULL) {
                    cur = ggml_div(ctx0, cur, act_scales);
                    cb(cur, "ffn_act", il);
                }
            } break;
        case LLM_FFN_RELU:
            if (gate && type_gate == LLM_FFN_PAR) {
                cur = ggml_reglu_split(ctx0, cur, tmp);
                cb(cur, "ffn_reglu", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            {
                cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
                cb(cur, "ffn_relu", il);

                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_sqr(relu)", il);
            } break;
        case LLM_FFN_SWIGLU:
            {
                // Use split form for backward pass compatibility
                // cur has shape [2*intermediate_size, n_tokens]
                // Split into gate (first half) and up (second half)
                const int64_t half = cur->ne[0] / 2;
                ggml_tensor * gate = ggml_view_2d(ctx0, cur, half, cur->ne[1], cur->nb[1], 0);
                ggml_tensor * up   = ggml_view_2d(ctx0, cur, half, cur->ne[1], cur->nb[1], half * ggml_element_size(cur));
                cur = ggml_swiglu_split(ctx0, gate, up);
                cb(cur, "ffn_swiglu", il);
            } break;
        case LLM_FFN_SWIGLU_OAI_MOE:
            if (gate && type_gate == LLM_FFN_PAR) {
                // same alpha/limit constants as gpt-oss
                const float alpha = 1.702f;
                const float limit = 7.0f;
                cur = ggml_swiglu_oai(ctx0, cur, tmp, alpha, limit);
                cb(cur, "ffn_swiglu_oai", il);
                type_gate = LLM_FFN_SEQ;
            } else {
                GGML_ABORT("LLM_FFN_SWIGLU_OAI_MOE requires a parallel gate");
            } break;
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_GEGLU_ERF:
            {
                cur = ggml_geglu_erf(ctx0, cur);
                cb(cur, "ffn_geglu_erf", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        case LLM_FFN_SITU:
            GGML_ABORT("not yet supported");
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * up_exps,
         ggml_tensor * gate_exps,
         ggml_tensor * down_exps,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * overlap_topk,
         ggml_tensor * overlap_moe_glu) const {
    return build_moe_ffn(
        cur,
        gate_inp,  /* gate_inp_b  */ nullptr,
        up_exps,   /* up_exps_b   */ nullptr,
        gate_exps, /* gate_exps_b */ nullptr,
        down_exps, /* down_exps_b */ nullptr,
        exp_probs_b,
        n_expert,
        n_expert_used,
        type_op,
        norm_w,
        w_scale,
        gating_op,
        il,
        probs_in,
        gate_up_exps,
        /* gate_up_exps_b */ nullptr,
        selected_experts_in,
        post_exp_norm,
        post_exp_norm_eps,
        overlap_topk,
        overlap_moe_glu
    );
}

ggml_tensor * llm_graph_context::build_moe_ffn(
         ggml_tensor * cur,
         ggml_tensor * gate_inp,
         ggml_tensor * gate_inp_b,
         ggml_tensor * up_exps,
         ggml_tensor * up_exps_b,
         ggml_tensor * gate_exps,
         ggml_tensor * gate_exps_b,
         ggml_tensor * down_exps,
         ggml_tensor * down_exps_b,
         ggml_tensor * exp_probs_b,
             int64_t   n_expert,
             int64_t   n_expert_used,
     llm_ffn_op_type   type_op,
                bool   norm_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in,
         ggml_tensor * gate_up_exps,
         ggml_tensor * gate_up_exps_b,
         ggml_tensor * selected_experts_in,
         ggml_tensor * post_exp_norm,
               float   post_exp_norm_eps,
         ggml_tensor * overlap_topk,
         ggml_tensor * overlap_moe_glu) const {
    const llm_arch arch = model.arch;
    const int64_t n_embd   = cur->ne[0];
    const int64_t n_tokens = cur->ne[1];
    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; // for llama4, we apply the sigmoid-ed weights before the FFN

    ggml_tensor * logits = nullptr;

    if (probs_in == nullptr) {
        logits = build_lora_mm(gate_inp, cur); // [n_expert, n_tokens]
        cb(logits, "ffn_moe_logits", il);
    } else {
        logits = probs_in;
    }

    if (gate_inp_b) {
        logits = ggml_add(ctx0, logits, gate_inp_b);
        cb(logits, "ffn_moe_logits_biased", il);
    }

    ggml_tensor * probs = nullptr;
    switch (gating_op) {
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX:
            {
                probs = ggml_soft_max(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID:
            {
                probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT:
            {
                probs = logits; // [n_expert, n_tokens]
            } break;
        case LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS:
            {
                probs = ggml_sqrt(ctx0, ggml_softplus(ctx0, logits)); // [n_expert, n_tokens]
            } break;
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, hparams.router_bias_on_logits ? logits : probs, exp_probs_b);
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // llama4 doesn't have exp_probs_b, and sigmoid is only used after top_k
    // see: https://github.com/meta-llama/llama-models/blob/699a02993512fb36936b1b0741e13c06790bcf98/models/llama4/moe.py#L183-L198
    if (arch == LLM_ARCH_LLAMA4) {
        selection_probs = logits;
    }

    if (arch == LLM_ARCH_GROVEMOE) {
        selection_probs = ggml_sigmoid(ctx0, logits); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_biased", il);
    }

    // select top n_group_used expert groups
    // https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/e815299b0bcbac849fa540c768ef21845365c9eb/modeling_deepseek.py#L440-L457
    if (hparams.n_expert_groups > 1 && n_tokens > 0) {
        const int64_t n_exp_per_group = n_expert / hparams.n_expert_groups;

        // organize experts into n_expert_groups
        ggml_tensor * selection_groups = ggml_reshape_3d(ctx0, selection_probs, n_exp_per_group, hparams.n_expert_groups, n_tokens); // [n_exp_per_group, n_expert_groups, n_tokens]

        ggml_tensor * group_scores = ggml_argsort_top_k(ctx0, selection_groups, 2); // [2, n_expert_groups, n_tokens]
        group_scores = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, selection_groups, 1, selection_groups->ne[0], selection_groups->ne[1], selection_groups->ne[2]), group_scores); // [1, 2, n_expert_groups, n_tokens]

        // get top n_group_used expert groups
        group_scores = ggml_sum_rows(ctx0, ggml_reshape_3d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2], group_scores->ne[3])); // [1, n_expert_groups, n_tokens]
        group_scores = ggml_reshape_2d(ctx0, group_scores, group_scores->ne[1], group_scores->ne[2]); // [n_expert_groups, n_tokens]

        ggml_tensor * expert_groups = ggml_argsort_top_k(ctx0, group_scores, hparams.n_group_used); // [n_group_used, n_tokens]
        cb(expert_groups, "ffn_moe_group_topk", il);

        // mask out the other groups
        selection_probs = ggml_get_rows(ctx0, selection_groups, expert_groups); // [n_exp_per_group, n_group_used, n_tokens]
        selection_probs = ggml_set_rows(ctx0, ggml_fill(ctx0, selection_groups, -INFINITY), selection_probs, expert_groups); // [n_exp_per_group, n_expert_groups, n_tokens]
        selection_probs = ggml_reshape_2d(ctx0, selection_probs, n_expert, n_tokens); // [n_expert, n_tokens]
        cb(selection_probs, "ffn_moe_probs_masked", il);
    }

    // MoE-Spec (arXiv:2602.16052) + Root-Protected expert budgeting:
    // Opt-in via LLAMA_MOE_SPEC_BUDGET; for small batches (2 <= n_tokens <= max_m), cap the
    // layer-wide active expert union to at most `budget` experts while protecting the top-k
    // experts of the first `n_protected` tokens.
    if (selected_experts_in == nullptr && !cparams.training && n_tokens >= 2 && n_expert > n_expert_used) {
        static const int32_t moe_spec_budget = []() {
            const char * v = std::getenv("LLAMA_MOE_SPEC_BUDGET");
            return v ? std::atoi(v) : 0;
        }();
        static const int32_t moe_spec_protect = []() {
            const char * v = std::getenv("LLAMA_MOE_SPEC_PROTECT");
            return v ? std::atoi(v) : 2;
        }();
        static const int32_t moe_spec_max_m = []() {
            const char * v = std::getenv("LLAMA_MOE_SPEC_MAX_M");
            return v ? std::atoi(v) : 64;
        }();
        static const bool moe_spec_all = (std::getenv("LLAMA_MOE_SPEC_ALL") != nullptr);
        // Only apply MoE-Spec during multi-output speculative verification (n_outputs >= 2),
        // never silently during prompt prefill (n_outputs == 1) where it would corrupt prompt KV/GDN state.
        if (moe_spec_budget > 0 && moe_spec_budget < n_expert && n_tokens <= moe_spec_max_m &&
            (n_outputs >= 2 || moe_spec_all)) {
            selection_probs = ggml_moe_spec_mask(ctx0, selection_probs, moe_spec_budget, moe_spec_protect, (int32_t) n_expert_used);
            cb(selection_probs, "ffn_moe_spec_masked", il);
        }
    }

    // select experts
    ggml_tensor * selected_experts = selected_experts_in;
    if (selected_experts == nullptr) {
        selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
        cb(selected_experts->src[0], "ffn_moe_argsort", il);
    }
    cb(selected_experts, "ffn_moe_topk", il);

    if (cparams.track_expert_usage) {
        res->t_moe_topk[il] = selected_experts;
    }

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // the weights are indexed by the experts, the ids below select the adjugate experts
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
    }

    if (gating_op == LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);
        weights = ggml_soft_max(ctx0, weights); // [n_expert_used, n_tokens]
        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
        cb(weights, "ffn_moe_weights_softmax", il);
    }

    if (norm_w) {
        weights = ggml_reshape_2d(ctx0, weights, n_expert_used, n_tokens);

        ggml_tensor * weights_sum = ggml_sum_rows(ctx0, weights); // [1, n_tokens]
        cb(weights_sum, "ffn_moe_weights_sum", il);

        if (arch == LLM_ARCH_DEEPSEEK41) {
            // model.py Gate.forward: weights / (sum + 1e-20); the sum can fall below the F16 clamp below
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, 1e-20f);
        } else if (hparams.expert_weights_norm_eps > 0.0f) {
            weights_sum = ggml_scale_bias(ctx0, weights_sum, 1.0f, hparams.expert_weights_norm_eps);
        } else {
            // Avoid division by zero, clamp to smallest number representable by F16
            weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        }
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (w_scale != 0.0f && w_scale != 1.0f) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);
    if (overlap_topk != nullptr) {
        ggml_build_forward_expand(gf, overlap_topk);
    }

    if (ep) {
        // EXPERT PARALLELISM: the router above ran on this rank's own tokens (replicated weights), the expert tensors are this
        // rank's shard, so the (token, slot) rows travel to the owners and come back; the routing weights multiply the combined rows here, on the origin rank, so the router gradient is local.
        // An EP state that is not attached yet (the context's scheduler reserve) builds the plain graph from the same call, never executed.
        GGML_ASSERT(!weight_before_ffn && gate_exps && type_op == LLM_FFN_SILU && !up_exps_b && !gate_exps_b && !down_exps_b &&
                    "expert parallelism: only the plain SwiGLU MoE block (no bias, weights after the experts) is supported");
        ep_moe_args a;
        a.u = cur; a.ids = selected_experts; a.weights = weights;
        a.gate = gate_exps; a.up = up_exps; a.down = down_exps; a.layer = il;
        a.mm_id = [this](ggml_tensor * w, ggml_tensor * x, ggml_tensor * ids) { return build_lora_mm_id(w, x, ids); };
        a.act   = [this](ggml_tensor * g, ggml_tensor * u) { return ggml_swiglu_split(ctx0, g, u); };
        ggml_tensor * routed = ep_moe_ffn(ctx0, ep, a);
        cb(routed, "ffn_moe_out", il);
        return routed;
    }

    // benchmark only: the expert GEMMs use random ids, the router above is not changed
    if (cparams.moe_random_routing && n_expert == hparams.n_expert && n_expert_used <= hparams.n_expert_used_max() && n_tokens <= ubatch.n_tokens) {
        // fused top-k kernels write the router ids together with the weights, so keep the ids alive until here
        // the empty get_rows is skipped by the backends, it only adds this dependency
        ggml_build_forward_expand(gf, ggml_get_rows(ctx0, weights, ggml_view_2d(ctx0, selected_experts, 0, n_tokens, selected_experts->nb[1], 0)));

        selected_experts = build_inp_moe_ids(n_expert_used, n_tokens);

        // host experts: compute the ids on the device, as the router ids are, because the MoE cache and the expert copy read them there
        if (down_exps->buffer && ggml_backend_buffer_is_host(down_exps->buffer)) {
            selected_experts = ggml_cont(ctx0, selected_experts);
        }
    }

    // compute the expert input before the slot lookup, so that the scheduler prefetches it for the CPU part (the router can read a different tensor)
    ggml_build_forward_expand(gf, cur);

    // Expert-sharded MoE TP: remap global expert IDs -> local [0, e_count) (-1 for non-local experts).
    if (model.tp_moe_expert_table != nullptr) {
        selected_experts = ggml_super_expert_route_ids(ctx0, selected_experts, model.tp_moe_expert_table);
        cb(selected_experts, "ffn_moe_local_ids", il);
    }

    // the experts of host-resident layers may be read from the MoE cache (see llama_moe_cache::build_lookup)
    const llama_moe_cache_lookup cache = moe_cache == nullptr ? llama_moe_cache_lookup{} :
        moe_cache->build_lookup(*this, { il, up_exps, gate_exps, down_exps, gate_up_exps, weight_before_ffn, up_exps_b || gate_exps_b || gate_up_exps_b }, selected_experts);

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    ggml_tensor * y_tk_down = nullptr;

    // the experts selected by mm_ids, up to the down projection, from the MoE cache if cached
    // ids are the selected experts, for the biases and scales
    auto build_experts = [&](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached) {
        ggml_tensor * up = nullptr;
        ggml_tensor * y_tk_up   = nullptr;
        ggml_tensor * y_tk_gate = nullptr;

        if (gate_up_exps) {
            // merged gate_up path: one mul_mat_id, then split into gate and up views
            ggml_tensor * gate_up = build_lora_mm_id(gate_up_exps, cur, ids, mm_ids, cached, il); // [n_ff*2, n_expert_used, n_tokens]
            cb(gate_up, "ffn_moe_gate_up", il);

            if (gate_up_exps_b) {
                gate_up = ggml_add_id(ctx0, gate_up, gate_up_exps_b, ids);
                cb(gate_up, "ffn_moe_gate_up_biased", il);
            }

            const int64_t n_ff = gate_up->ne[0] / 2;
            cur = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], 0);
            cb(cur, "ffn_moe_gate", il);
            up  = ggml_view_3d(ctx0, gate_up, n_ff, gate_up->ne[1], gate_up->ne[2], gate_up->nb[1], gate_up->nb[2], n_ff * gate_up->nb[0]);
            cb(up, "ffn_moe_up", il);
        } else {
            // separate gate and up path
            if (mm_ids == nullptr) {
                build_tucker_gate_up_pre(up_exps, gate_exps, cur, ids, y_tk_up, y_tk_gate);
            }
            up = build_lora_mm_id(up_exps, cur, ids, mm_ids, cached, il, /*skip_tucker=*/false, y_tk_up); // [n_ff, n_expert_used, n_tokens]
            cb(up, "ffn_moe_up", il);

            if (up_exps_b) {
                up = ggml_add_id(ctx0, up, up_exps_b, ids);
                cb(up, "ffn_moe_up_biased", il);
            }

            if (gate_exps) {
                cur = build_lora_mm_id(gate_exps, cur, ids, mm_ids, cached, il, /*skip_tucker=*/false, y_tk_gate); // [n_ff, n_expert_used, n_tokens]
                cb(cur, "ffn_moe_gate", il);
            } else {
                cur = up;
            }

            if (gate_exps_b) {
                cur = ggml_add_id(ctx0, cur, gate_exps_b, ids);
                cb(cur, "ffn_moe_gate_biased", il);
            }
        }

        const bool has_gate = gate_exps || gate_up_exps;

        switch (type_op) {
            case LLM_FFN_SILU:
                if (arch == LLM_ARCH_INKLING2_LOOP && has_gate) {
                    const float g_cap_v = hparams.inkling_mlp_gate_softcap;
                    const float u_cap_v = hparams.inkling_mlp_up_softcap;
                    ggml_tensor * g_sig = ggml_sigmoid(ctx0, cur);
                    ggml_tensor * g_cap = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f / g_cap_v)), g_cap_v);
                    ggml_tensor * u_cap = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up,  1.0f / u_cap_v)), u_cap_v);
                    cur = ggml_mul(ctx0, ggml_mul(ctx0, g_cap, g_sig), u_cap);
                    cb(cur, "ffn_moe_swiglu_softcap", il);
                    break;
                }
                if (gate_exps) {
                    if (il >= 0) {
                        const float limit = hparams.swiglu_clamp_exp[il];
                        constexpr float eps = 1e-6f;
                        if (limit > eps) {
                            if (arch == LLM_ARCH_MAPLE || arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 || arch == LLM_ARCH_GLM5_NEXT || (arch == LLM_ARCH_DFLASH && hparams.dsv4_hc_mult > 0) || arch == LLM_ARCH_HY_V4 || arch == LLM_ARCH_HY_V4_FLASH) {
                                cur = ggml_swiglu_clamp(ctx0, cur, up, limit);
                            } else {
                                up = ggml_clamp(ctx0, up, -limit, limit);
                                cb(up, "ffn_moe_up_clamped", il);
                                ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                                cb(gate_act, "ffn_moe_silu", il);
                                gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                                cb(gate_act, "ffn_moe_silu_clamped", il);
                                cur = ggml_mul(ctx0, gate_act, up);
                            }
                            cb(cur, "ffn_moe_swiglu_limited", il);
                            break;
                        }
                    }
                }

                if (has_gate) {
                    cur = ggml_swiglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_swiglu", il);
                } else {
                    cur = ggml_silu(ctx0, cur);
                    cb(cur, "ffn_moe_silu", il);
                } break;
            case LLM_FFN_SITU:
                {
                    // situ(gate, up) = beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)
                    GGML_ASSERT(has_gate);
                    const float beta = hparams.situ_beta;
                    const float lb   = hparams.situ_linear_beta;

                    ggml_tensor * act = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f/beta)), beta);
                    act = ggml_mul(ctx0, act, ggml_sigmoid(ctx0, cur));
                    if (lb > 0.0f) {
                        up = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up, 1.0f/lb)), lb);
                    }
                    cur = ggml_mul(ctx0, act, up);
                    cb(cur, "ffn_moe_situ", il);
                } break;
            case LLM_FFN_GELU:
                if (has_gate) {
                    cur = ggml_geglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_geglu", il);
                } else {
                    cur = ggml_gelu(ctx0, cur);
                    cb(cur, "ffn_moe_gelu", il);
                } break;
            case LLM_FFN_SWIGLU_OAI_MOE:
                {
                    // TODO: move to hparams?
                    constexpr float alpha = 1.702f;
                    constexpr float limit = 7.0f;
                    cur = ggml_swiglu_oai(ctx0, cur, up, alpha, limit);
                    cb(cur, "ffn_moe_swiglu_oai", il);
                } break;
            case LLM_FFN_RELU:
                if (has_gate) {
                    cur = ggml_reglu_split(ctx0, cur, up);
                    cb(cur, "ffn_moe_reglu", il);
                } else {
                    cur = ggml_relu(ctx0, cur);
                    cb(cur, "ffn_moe_relu", il);
                } break;
            case LLM_FFN_RELU_SQR:
                if (has_gate) {
                    // TODO: add support for gated squared relu
                    GGML_ABORT("fatal error: gated squared relu not implemented");
                } else {
                    cur = build_relu_clamp(ctx0, cur, hparams.relu_clamp);
                    cur = ggml_sqr(ctx0, cur);
                    cb(cur, "ffn_moe_relu_sqr", il);
                } break;
            default:
                GGML_ABORT("fatal error");
        }

        // TODO: this graph-level rescaling should only be applied when the corresponding backend does not support
        //       ggml_prec_set_src(experts, GGML_PREC_BF16, 1);
        //       the amax op cannot be split across devices, so these architectures are denied -sm tensor [TAG_MOE_AMAX_SCALE]
        //       ref: https://github.com/ggml-org/llama.cpp/pull/30656#issuecomment-6269597922
        const bool use_amax = llm_arch_mmid_down_bf16(arch) && prec_policy.get_src1(down_exps) != GGML_PREC_BF16;

        llm_graph_amax_src1 amax_src1 = { nullptr, nullptr };

        if (use_amax) {
            amax_src1 = build_amax_src1_f16(cur);
            cur = amax_src1.res;
        }

        if (y_tk_up || y_tk_gate) {
            ggml_build_forward_expand(gf, cur);
            if (y_tk_up)   { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk_up,   1, 0)); }
            if (y_tk_gate) { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk_gate, 1, 0)); }
        }
        if (mm_ids == nullptr && !weight_before_ffn && !post_exp_norm) {
            y_tk_down = build_tucker_down_hoist(down_exps, cur, ids, weights);
        }
        if (overlap_moe_glu != nullptr) {
            ggml_build_forward_expand(gf, cur);
            ggml_build_forward_expand(gf, overlap_moe_glu);
        }
        ggml_tensor * experts = build_lora_mm_id(down_exps, cur, ids, mm_ids, cached, il, /*skip_tucker=*/(y_tk_down != nullptr)); // [n_embd, n_expert_used, n_tokens]
        cb(experts, "ffn_moe_down", il);

        if (amax_src1.scale_s) {
            experts = ggml_mul(ctx0, experts, amax_src1.scale_s);
        }

        return experts;
    };

    ggml_tensor * experts = cache.slots == nullptr ?
        build_experts(cur, selected_experts, nullptr, true) :
        moe_cache->build_experts(*this, cache, cur, selected_experts,
                [](ggml_tensor * cur, ggml_tensor * ids, ggml_tensor * mm_ids, bool cached, void * user_data) {
                    return (*static_cast<decltype(build_experts) *>(user_data))(cur, ids, mm_ids, cached);
                }, &build_experts);

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    // an expert output can be scaled by a norm weight, then normalized, before the router weights apply
    // ergo: each expert has its own norm weight [n_embd, n_expert], applied after the norm
    if (post_exp_norm && arch != LLM_ARCH_ERGO) {
        experts = ggml_mul(ctx0, experts, post_exp_norm);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        cb(experts, "ffn_moe_post_exp_norm", il);
    } else if (post_exp_norm) {
        GGML_ASSERT(post_exp_norm->ne[1] == n_expert);
        ggml_tensor * ids = ggml_is_contiguous(selected_experts) ? selected_experts : ggml_cont(ctx0, selected_experts);
        ids = ggml_reshape_1d(ctx0, ids, n_expert_used * n_tokens);
        ggml_tensor * norm_w = ggml_get_rows(ctx0, post_exp_norm, ids); // [n_embd, n_expert_used * n_tokens]
        norm_w = ggml_reshape_3d(ctx0, norm_w, experts->ne[0], n_expert_used, n_tokens);
        experts = ggml_rms_norm(ctx0, experts, post_exp_norm_eps);
        experts = ggml_mul(ctx0, experts, norm_w);
        cb(experts, "ffn_moe_post_exp_norm", il);
    }

    const uint32_t n_expert_used_il = hparams.n_expert_used(il);
    assert(n_expert_used > 0);

    // Collapse MUL(weights) + VIEW*k + ADD*(k-1) into one DSV4_MOE_WSUM kernel.
    const bool use_moe_wsum = !weight_before_ffn && !down_exps_b && !cparams.kv_grad_passthrough &&
                              n_expert_used_il > 1 && n_expert_used_il == (uint32_t) experts->ne[1] &&
                              experts->type == GGML_TYPE_F32 && weights->type == GGML_TYPE_F32 &&
                              experts->ne[3] == 1 && weights->ne[0] == 1 &&
                              weights->ne[1] == experts->ne[1] && weights->ne[2] == experts->ne[2] && weights->ne[3] == 1 &&
                              ggml_is_contiguous(experts) && ggml_is_contiguous(weights);

    ggml_tensor * moe_out = nullptr;
    if (use_moe_wsum) {
        moe_out = ggml_dsv4_moe_wsum(ctx0, experts, weights);
        ggml_build_forward_expand(gf, moe_out);
    } else {
        if (!weight_before_ffn) {
            experts = ggml_mul(ctx0, experts, weights);
            cb(experts, "ffn_moe_weighted", il);
        }

        ggml_build_forward_expand(gf, experts);

        ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

        // order the views before the adds
        // Use per-layer n_expert_used to bound the graph even during warmup (avoids
        // the large-add-nodes issue for uniform arches; for Puzzle the per-layer
        // value is correct). ref: https://github.com/ggml-org/llama.cpp/pull/14753
        for (uint32_t i = 0; i < n_expert_used_il; ++i) {
            cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

            ggml_build_forward_expand(gf, cur_experts[i]);
        }

        // aggregate experts
        moe_out = cur_experts[0];

        for (uint32_t i = 1; i < n_expert_used_il; ++i) {
            moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);

            ggml_build_forward_expand(gf, moe_out);
        }

        if (n_expert_used_il == 1) {
            // avoid returning a non-contiguous tensor
            moe_out = ggml_cont(ctx0, moe_out);
        }
    }

    if (y_tk_down) {
        moe_out = ggml_add(ctx0, moe_out, y_tk_down);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd, float tok_scale) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    // mixed path (ubatch.is_mixed()): set_rows the token rows into a copy of the embd rows, with its own inputs as select branches must not share tensors
    // TODO: use inp->tokens and inp->embd once ggml_build_forward_select allows it
    const bool has_mixed = llm_arch_supports_mixed_batch(model.arch) && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT;

    const int64_t n_tok_rows = has_mixed ? llm_graph_n_tok_rows(ubatch) : 0;

    // we have 3 standard paths to produce the input embeddings for the first layer:
    // - embd0: extract from the token embeddings weight (`tok_embd`) using the input token ids
    // - embd1: pass raw embeddings, skipping the `tok_embd`
    // - embd2: mixed path of both tokens ids + raw embeddings (if supported)
    ggml_tensor * embd0 = nullptr;
    ggml_tensor * embd1 = nullptr;
    ggml_tensor * embd2 = nullptr;

    // construct the input tensors
    {
        inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
        cb(inp->tokens, "inp_tokens", -1);
        ggml_set_input(inp->tokens);
        res->t_inp_tokens = inp->tokens;

        inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->embd, "inp_embd", -1);
        ggml_set_input(inp->embd);

        if (has_mixed) {
            inp->mixed_tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tok_rows);
            cb(inp->mixed_tokens, "inp_mixed_tokens", -1);
            ggml_set_input(inp->mixed_tokens);
        }
    }

    // the embeddings placeholders for the 3 paths
    // we use ggml_build_forward_order to make the GET_ROWS ops stick at the beginning of the compute graph
    // this way the embeddings remain in the host buffer, and the GET_ROWS run before any other computations
    {
        embd0 = ggml_get_rows(ctx0, tok_embd, inp->tokens);
        ggml_build_forward_order(gf, embd0);

        embd1 = inp->embd;

        if (has_mixed) {
            embd2 = ggml_get_rows(ctx0, tok_embd, inp->mixed_tokens);
            ggml_build_forward_order(gf, embd2);
        }
    }

    // false if the token path has matmuls, which may run on another backend
    bool tok_no_mm = true;

    // helper for extracting token embeddings with lora and padding
    // TODO: when lora is active, this is likely going to cause issues similar to https://github.com/ggml-org/llama.cpp/pull/30160
    //       need to add lora tests and refactor the logic to make the lora GET_ROWS go at the front of the graph
    auto build_tok = [&](ggml_tensor * cur, ggml_tensor * ids) {
        // a Hadamard-latent table stores rotated rows: restore the primal basis, h = s * (H z)
        if (hdmd) {
            if (const auto it = hdmd->inv.find(tok_embd); it != hdmd->inv.end()) {
                tok_no_mm = false;
                cur = llama_mul_mat_hadamard(ctx0, cur, it->second.rot);
                if (it->second.signs) {
                    cur = ggml_mul(ctx0, cur, it->second.signs);
                }
            }
        }

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            tok_no_mm = false;

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_mul_mat(
                        ctx0, lora_w(lw->b), // non-transposed lora_b
                        ggml_get_rows(ctx0, lora_w(lw->a), ids)
                        );

            cur = ggml_add_scaled(ctx0, cur, inpL_delta, scale);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }

        return cur;
    };

    // select one of the 3 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 3> inps = {};

    // token embeddings path (ubatch.token != nullptr)
    inps[0] = build_tok(embd0, inp->tokens);

    // vector embeddings path (ubatch.embd != nullptr)
    inps[1] = embd1;

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    if (has_mixed) {
        inp->mixed_slots = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tok_rows);
        cb(inp->mixed_slots, "inp_mixed_slots", -1);
        ggml_set_input(inp->mixed_slots);

        inp->mixed_embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
        cb(inp->mixed_embd, "inp_mixed_embd", -1);
        ggml_set_input(inp->mixed_embd);

        // note: set_rows writes into its destination, so it gets a copy of the input
        ggml_tensor * embd_mixed = build_tok(embd2, inp->mixed_tokens);
        ggml_tensor * embd_dup   = ggml_dup(ctx0, inp->mixed_embd);
        inps[2] = ggml_set_rows(ctx0, embd_dup, embd_mixed, inp->mixed_slots);

        // find the backend that runs the GET_ROWS, same rule as the scheduler
        // note: is_host is not enough, device buffers can be host buffers too (ex: hexagon)
        ggml_backend_t backend_tok = nullptr;
        if (tok_embd->buffer) {
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(tok_embd->buffer);
            for (int i = 0; i < ggml_backend_sched_get_n_backends(sched) && !backend_tok; ++i) {
                ggml_backend_t backend = ggml_backend_sched_get_backend(sched, i);
                if (ggml_backend_supports_buft(backend, buft) && ggml_backend_supports_op(backend, embd2)) {
                    backend_tok = backend;
                }
            }
        }

        // if the token path runs on CPU, keep the mixed path there too
        // otherwise the splits change with the selected path and the graph is reallocated
        if (tok_no_mm && backend_cpu && backend_tok == backend_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, embd_dup, backend_cpu);
            ggml_backend_sched_set_tensor_backend(sched, inps[2], backend_cpu);
        }

        assert(ggml_are_same_shape (inps[0], inps[2]));
        assert(ggml_are_same_stride(inps[0], inps[2]));
    }

    const int idx = ubatch.is_mixed() ? 2 : ubatch.token ? 0 : 1;

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), has_mixed ? 3 : 2, idx);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // NOTE: For deepstack models, only apply scale to token inputs (ie text-only input).
    //  Raw embeddings are assumed to be multimodal inputs that should not be scaled.
    const bool scale_tok_only = hparams.f_embedding_scale != 0.0f && hparams.n_deepstack_layers > 0;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f && !scale_tok_only) {
        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    // scale the token rows only, applied after the select so that the graph is the same for any batch contents
    inp->scale_tok = tok_scale*(scale_tok_only ? hparams.f_embedding_scale : 1.0f);
    if (inp->scale_tok != 1.0f) {
        inp->scale_rows = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, 1, ubatch.n_tokens);
        cb(inp->scale_rows, "inp_scale_rows", -1);
        ggml_set_input(inp->scale_rows);

        if (!ggml_is_contiguous(cur)) {
            cur = ggml_cont(ctx0, cur);
        }
        cur = ggml_mul(ctx0, cur, inp->scale_rows);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_embd_state(llm_graph_input_embd_h * inp, int64_t n_embd_state) const {
    if (ubatch.data && !ubatch.data->embd_state_row.empty()) {
        GGML_ASSERT(h_nextn_src != nullptr && h_nextn_src->ne[0] == n_embd_state);

        inp->h_rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp->h_rows);
        ggml_set_name(inp->h_rows, "mtp_h_rows");

        return ggml_get_rows(ctx0, h_nextn_src, inp->h_rows);
    }

    ggml_tensor * h = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_state, n_tokens);
    ggml_set_input(h);
    ggml_set_name(h, "mtp_h_input");

    return h;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd(), hparams.rope_section_order);

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);
    cb(cur, "inp_pos", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset, hparams.attn_temp_pow);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);
    cb(cur, "inp_attn_scale", -1);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interfere with
    //       features that require constant topology such as pipeline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //
    // For training (n_outputs == n_tokens always), skip the identity GET_ROWS to avoid
    // a backend scheduler copy issue where the I32 indices tensor on CUDA receives
    // uninitialized data despite the host-side tensor being correctly populated.
    // Training doesn't use pipeline parallelism, so topology changes are fine.
    if (cparams.training && n_outputs == n_tokens) {
        return nullptr;
    }

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);
    ggml_set_name(cur, "out_ids");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, llm_graph_n_pooled(cparams, ubatch));
    ggml_set_input(cur);
    ggml_set_name(cur, "mean");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, model.arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, llm_graph_n_pooled(cparams, ubatch));
    ggml_set_input(cur);
    ggml_set_name(cur, "cls");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_moe_ids(int64_t n_used, int64_t n_rows) const {
    auto & ts = res->t_moe_ids;

    if (ts.empty()) {
        auto inp = std::make_unique<llm_graph_input_moe_ids>(hparams.n_expert);

        auto & cur = inp->ids;

        cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, hparams.n_expert_used_max(), n_tokens);
        ggml_set_input(cur);
        cb(cur, "inp_moe_ids", -1);

        ts.push_back(cur);

        res->add_input(std::move(inp));
    }

    // one tensor per shape: each distinct tensor is copied to the device on each ubatch
    for (auto * t : ts) {
        if (t->ne[0] == n_used && t->ne[1] == n_rows) {
            return t;
        }
    }

    ts.push_back(ggml_view_2d(ctx0, ts[0], n_used, n_rows, ts[0]->nb[1], 0));

    return ts.back();
}

ggml_tensor * llm_graph_context::build_inp_cross_embd() const {
    auto inp = std::make_unique<llm_graph_input_cross_embd>(cross);

    auto & cur = inp->cross_embd;

    // if we have the output embeddings from the encoder, use them directly
    // TODO: needs more work to be correct, for now just use the tensor shape
    //if (cross->t_embd) {
    //    cur = ggml_view_tensor(ctx0, cross->t_embd);

    //    return cur;
    //}

    const auto n_embd = !cross->v_embd.empty() ? cross->n_embd : hparams.n_embd_inp();
    const auto n_enc  = !cross->v_embd.empty() ? cross->n_enc  : hparams.n_ctx_train;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, n_enc);
    ggml_set_input(cur);
    ggml_set_name(cur, "cross_embd");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_enc");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_dec() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_pos_bucket_kv>(hparams, mctx_cur);

    const auto n_kv = mctx_cur->get_n_kv();

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_kv, n_tokens);
    ggml_set_input(cur);
    ggml_set_name(cur, "pos_bucket_dec");

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_pos_bias(ggml_tensor * pos_bucket, ggml_tensor * attn_rel_b) const {
    ggml_tensor * pos_bucket_1d = ggml_reshape_1d(ctx0, pos_bucket, pos_bucket->ne[0] * pos_bucket->ne[1]);
    cb(pos_bucket_1d, "pos_bucket_1d", -1);

    ggml_tensor * pos_bias = ggml_get_rows(ctx0, attn_rel_b, pos_bucket_1d);

    pos_bias = ggml_reshape_3d(ctx0, pos_bias, pos_bias->ne[0], pos_bucket->ne[0], pos_bucket->ne[1]);
    pos_bias = ggml_permute   (ctx0, pos_bias, 2, 0, 1, 3);
    pos_bias = ggml_cont      (ctx0, pos_bias);

    cb(pos_bias, "pos_bias", -1);

    return pos_bias;
}

ggml_tensor * llm_graph_context::build_attn_mha(
         ggml_tensor * q,
         ggml_tensor * k,
         ggml_tensor * v,
         ggml_tensor * kq_mask,
         ggml_tensor * kv_rows,
         ggml_tensor * bias,
         ggml_tensor * bias_idxs,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
             int64_t   n_kv_max,
               float   kq_scale,
                 int   il,
         ggml_tensor * k_scale,
         ggml_tensor * v_scale,
         ggml_tensor * k_exact,
         ggml_tensor * v_exact,
         ggml_tensor * exact_map) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = kv_rows ? kv_rows->ne[1] : k->ne[3];

    // the stream dim steps over one stream's worth of dim-2 (tokens): (ne[2]/n_stream) rows of stride nb[2].
    // q->nb[3]/n_stream only equals that for a contiguous q; nope-only MLA (glm5-next) passes a permuted
    // q_absorbed where nb[3] != ne[2]*nb[2], so using nb[3] read another head's queries for streams s >= 1.
    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[2]*(q->ne[2]/n_stream), 0);

    q = ggml_permute(ctx0, q, 0, 2, 1, 3);
    k = ggml_permute(ctx0, k, 0, 2, 1, 3);
    v = ggml_permute(ctx0, v, 0, 2, 1, 3);

    const bool has_sketch_weights = layers
        && il >= 0 && il < (int)layers->size()
        && (*layers)[il].sketch_wq != nullptr
        && (*layers)[il].sketch_wk != nullptr;

    // topk_active: top-K attention requested for this layer.
    // - When has_sketch_weights is true → Phase 3 efficient sketch path
    // - When flash_attn is disabled (extraction mode) → Phase 0 oracle path
    // - Otherwise (inference, no sketch) → flash attention (no top-K)
    const bool topk_active =
        cparams.attn_topk_global > 0
        && !hparams.is_swa(il)
        && (has_sketch_weights || !cparams.flash_attn)
        && bias == nullptr
        && sinks == nullptr
        && hparams.f_max_alibi_bias == 0.0f;

    ggml_tensor * cur;

    const bool use_flash_attn = cparams.flash_attn && (!bias || bias_idxs) && !topk_active;
    GGML_ASSERT(use_flash_attn || kv_rows == nullptr);
    if (use_flash_attn) {
        GGML_ASSERT(!bias || bias_idxs);

        if (k_scale) {
            q = ggml_mul(ctx0, q, k_scale);
        }

        if (v_trans) {
            v = ggml_transpose(ctx0, v);
        }

        // this can happen when KV cache is not used (e.g. an embedding model with non-causal attn)
        if (k->type == GGML_TYPE_F32) {
            k = ggml_cast(ctx0, k, GGML_TYPE_F16);
        }

        if (v->type == GGML_TYPE_F32) {
            v = ggml_cast(ctx0, v, GGML_TYPE_F16);
        }

        if (kv_rows) {
            cur = ggml_flash_attn_ext_rows(ctx0, q, k, v, kq_mask, kv_rows, kq_scale, hparams.f_max_alibi_bias,
                                           hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        } else {
            cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                      hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        }
        res->add_fused_node({kv_rows ? LLM_FUSED_OP_FLASH_ATTN_KV_ROWS : LLM_FUSED_OP_FLASH_ATTN, cur, il});

        ggml_flash_attn_ext_set_bias(cur, bias, bias_idxs);
        ggml_flash_attn_ext_set_sinks(cur, sinks);
        if (k_exact && v_exact && exact_map && !kv_rows) {
            ggml_flash_attn_ext_set_kv_exact(cur, k_exact, v_exact, exact_map);
        }
        GGML_ASSERT(n_kv_max >= 0 && n_kv_max <= INT32_MAX);
        ggml_flash_attn_ext_set_n_kv_max(cur, static_cast<int32_t>(n_kv_max));
        ggml_prec_set_acc(cur, GGML_PREC_F32);

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is inefficient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = build_lora_mm(v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = build_lora_mm(v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        if (v_scale) {
            cur = ggml_mul(ctx0, cur, v_scale);
        }
    } else {
        // Phase 3 sparse attention: sketch weights available -> skip full KQ.
        // Otherwise fall through to oracle top-K (Phase 0) or standard softmax.
        const bool has_sketch = topk_active && has_sketch_weights;

        // Adaptive top-K: K_eff = max(attn_topk_global, n_kv * ratio), capped at n_kv.
        const int64_t n_kv_cur = k->ne[1]; // after permute: [D_k, n_kv, n_head_kv, n_stream]
        int64_t K_eff = cparams.attn_topk_global;
        if (cparams.attn_topk_ratio > 0.0f) {
            K_eff = std::max(K_eff, (int64_t)(n_kv_cur * cparams.attn_topk_ratio));
        }
        K_eff = std::min(K_eff, n_kv_cur);

        if (has_sketch) {
            // --- Phase 3: Sparse gather attention via sketch selection ---
            // Compute cheap sketch scores to select top-K positions, then
            // use ggml_sparse_attn to compute only K dot products and K
            // value-weighted sums instead of full O(n_kv) attention.
            ggml_tensor * sketch_wq_t = (*layers)[il].sketch_wq;
            ggml_tensor * sketch_wk_t = (*layers)[il].sketch_wk;

            // Cast q to f32 for sketch projection.
            ggml_tensor * q_f32 = (q->type != GGML_TYPE_F32) ? ggml_cast(ctx0, q, GGML_TYPE_F32) : q;

            // sq = sketch_wq^T @ q -> [d_sketch, n_tokens, n_head, n_stream]
            ggml_tensor * sq = ggml_mul_mat(ctx0, sketch_wq_t, q_f32);
            cb(sq, "sketch_sq", il);

            // sk: prefer the per-layer sketch cache populated incrementally by
            // build_attn (mctx->cpy_sk). Falls back to recomputing
            // sketch_wk^T @ K_full only when no cache is allocated (e.g. an
            // older config or test path) — that's the original O(n_kv) cost.
            ggml_tensor * sk = nullptr;
            {
                const auto * iswa_ctx = dynamic_cast<const llama_kv_cache_iswa_context *>(mctx);
                const auto * kv_ctx   = iswa_ctx ? iswa_ctx->get_base()
                                                 : dynamic_cast<const llama_kv_cache_context *>(mctx);
                if (kv_ctx) {
                    ggml_tensor * sk_cache_view = kv_ctx->get_sk(ctx0, il);
                    if (sk_cache_view) {
                        // get_sk returns [d_sketch, n_head_kv, n_kv, n_stream];
                        // permute to [d_sketch, n_kv, n_head_kv, n_stream] to
                        // match sketch_topk's expected layout (mirrors what the
                        // mul_mat path produces).
                        sk = ggml_permute(ctx0, sk_cache_view, 0, 2, 1, 3);
                    }
                }
            }
            if (!sk) {
                ggml_tensor * k_f32 = (k->type != GGML_TYPE_F32) ? ggml_cast(ctx0, k, GGML_TYPE_F32) : k;
                sk = ggml_mul_mat(ctx0, sketch_wk_t, k_f32);
            }
            cb(sk, "sketch_sk", il);

            // Fused sketch top-K. Computes per-position scores (sk^T @ sq + mask)
            // ON-THE-FLY and selects top-K via radix without materializing the
            // [n_kv, n_tokens, n_head] F32 intermediate (which would be ~320 GB
            // at n_kv=5M and a typical 2K-token batch). The kernel handles the
            // mask internally in the same fused pass.
            ggml_tensor * topk_indices = ggml_sketch_topk(ctx0, sk, sq, kq_mask, K_eff);
            cb(topk_indices, "sketch_topk_idx", il);

            // Ensure V is in [D_v, n_kv, n_head_kv, n_stream] layout.
            // Keep native type (F16 from KV cache) — GPU kernel handles F16
            // natively, CPU kernel converts internally.
            ggml_tensor * v_sa = v;
            if (v_trans) {
                v_sa = ggml_cont(ctx0, ggml_transpose(ctx0, v_sa));
            }

            // Pass native-type K/V + causal mask to sparse_attn. The mask is
            // *required* for correctness: top-K may include causally-invalid
            // positions (future tokens, padding) when K exceeds the number of
            // valid positions for a given query — without the mask, sparse_attn
            // would attend to those positions via raw Q·K scores.
            cur = ggml_sparse_attn(ctx0, q_f32, k, v_sa, topk_indices, kq_mask, kq_scale);
            cb(cur, "sparse_attn", il);

            // Output is [D_v, n_tokens, n_head, n_stream]
            // Permute and reshape to match expected output format
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        } else {
            // Standard explicit path: full KQ computation
            if (bias) {
                ggml_tensor * bias_dense = bias;
                if (bias_idxs) {
                    ggml_tensor * bias_table = ggml_cont(ctx0, ggml_permute(ctx0, bias, 1, 0, 2, 3));
                    bias_dense = ggml_get_rows(ctx0, bias_table, bias_idxs);
                    bias_dense = ggml_reshape_4d(ctx0, bias_dense, q->ne[2], bias_idxs->ne[0], q->ne[1], n_stream);
                    bias_dense = ggml_permute(ctx0, bias_dense, 2, 0, 1, 3);
                }
                bias_dense = ggml_cast(ctx0, bias_dense, kq_mask->type);
                cb(bias_dense, "kq_bias", il);
                kq_mask = ggml_add(ctx0, bias_dense, kq_mask);
                cb(kq_mask, "kq_mask_bias", il);
            }
            if ((ggml_needs_scale(k->type) && !k_scale) || (ggml_needs_scale(v->type) && !v_scale)) {
                ggml_tensor * unit_scale = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, 1), 1.0f);
                if (ggml_needs_scale(k->type) && !k_scale) {
                    k_scale = unit_scale;
                }
                if (ggml_needs_scale(v->type) && !v_scale) {
                    v_scale = unit_scale;
                }
            }
            ggml_tensor * kq = ggml_mul_mat_ext(ctx0, k, q, k_scale, nullptr);
            cb(kq, "kq", il);

            ggml_prec_set_acc(kq, GGML_PREC_BF16);

            if (model.arch == LLM_ARCH_GROK) {
                kq = ggml_tanh(ctx0, ggml_scale(ctx0, kq, hparams.f_attn_out_scale / hparams.f_attn_logit_softcapping));
                cb(kq, "kq_tanh", il);
                kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
                cb(kq, "kq_scaled", il);
            }

            if (hparams.attn_soft_cap) {
                kq = ggml_scale(ctx0, kq, 1.0f / hparams.f_attn_logit_softcapping);
                cb(kq, "kq_scaled_1", il);
                kq = ggml_tanh (ctx0, kq);
                cb(kq, "kq_tanh", il);
                kq = ggml_scale(ctx0, kq, hparams.f_attn_logit_softcapping);
                cb(kq, "kq_scaled_2", il);
            }

            if (topk_active) {
                // Oracle path: top-K mask on the real (full) KQ scores.
                ggml_tensor * kq_mask_f32 = nullptr;
                if (kq_mask) {
                    kq_mask_f32 = kq_mask->type == GGML_TYPE_F16
                        ? ggml_cast(ctx0, kq_mask, GGML_TYPE_F32)
                        : kq_mask;
                }

                kq = ggml_scale(ctx0, kq, kq_scale);
                cb(kq, "kq_scaled_for_topk", il);
                if (kq_mask_f32) {
                    kq = ggml_add(ctx0, kq, kq_mask_f32);
                    cb(kq, "kq_masked_for_topk", il);
                }

                kq = ggml_top_k_mask_inplace(ctx0, kq, K_eff);
                cb(kq, "kq_topk_masked", il);

                kq = ggml_soft_max(ctx0, kq);
                cb(kq, "kq_soft_max_topk", il);
            } else {
                kq = ggml_soft_max_ext(ctx0, kq, kq_mask, kq_scale, hparams.f_max_alibi_bias);
                ggml_soft_max_add_sinks(kq, sinks);
                cb(kq, "kq_soft_max", il);
            }

            if (!v_trans) {
                // note: avoid this branch
                v = ggml_cont(ctx0, ggml_transpose(ctx0, v));
                cb(v, "v_cont", il);
            }

            ggml_tensor * kqv = ggml_mul_mat_ext(ctx0, v, kq, v_scale, nullptr);
            cb(kqv, "kqv", il);

            // for MLA with the absorption optimization
            if (v_mla) {
                kqv = build_lora_mm(v_mla, kqv);
                cb(kqv, "kqv_mla", il);
            }

            cur = ggml_permute(ctx0, kqv, 0, 2, 1, 3);
            cur = ggml_cont_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
        }

        if (!cparams.offload_kqv) {
            // all nodes between the KV store and the attention output are run on the CPU
            ggml_backend_sched_set_tensor_backend(sched, cur, backend_cpu);
        }
    }

    ggml_build_forward_expand(gf, cur);

    return cur;
}

llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
    auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const int64_t mask_n_tok = (cparams.n_batch_attn > 1)
        ? (n_tokens / cparams.n_batch_attn)
        : n_tokens;

    // note: there is no KV cache, so the KV values are the tokens of the batch, padded like the KV cache (see llama_kv_cache::get_n_kv)
    const int64_t n_kv = GGML_PAD(mask_n_tok, 256);

    inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, mask_n_tok, 1, 1);
    ggml_set_input(inp->self_attn_mask.raw);
    cb(inp->self_attn_mask.raw, "self_kq_mask", -1);

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, mask_n_tok, 1, 1);
        ggml_set_input(inp->self_attn_mask_swa.raw);
    } else {
        inp->self_attn_mask_swa.raw = nullptr;
    }

    return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_no_cache * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    GGML_UNUSED(n_tokens);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // [TAG_NO_CACHE_PAD]
    // Batch-parallel attention uses ne[3] as the stream/batch dimension below.
    // For non-batch-parallel, the original TODO about equal_seqs streams still applies.

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    // Batch-parallel attention: reshape K and V to use ne[3] as batch dimension.
    if (cparams.n_batch_attn > 1) {
        const int64_t n_ba = cparams.n_batch_attn;
        GGML_ASSERT(k->ne[2] % n_ba == 0 && "n_tokens must be divisible by n_batch_attn");
        const int64_t seq_len = k->ne[2] / n_ba;

        k = ggml_view_4d(ctx0, k, k->ne[0], k->ne[1], seq_len, n_ba,
                          k->nb[1], k->nb[2], seq_len * k->nb[2], 0);
        v = ggml_view_4d(ctx0, v, v->ne[0], v->ne[1], seq_len, n_ba,
                          v->nb[1], v->nb[2], seq_len * v->nb[2], 0);
    }

    // the KV values and the KQ bias are padded with zeros up to the KV dimension of the mask
    const int64_t n_kv_pad = kq_mask->ne[0] - k->ne[2];

    k = ggml_pad(ctx0, k, 0, 0, n_kv_pad, 0);
    v = ggml_pad(ctx0, v, 0, 0, n_kv_pad, 0);

    if (kq_b) {
        kq_b = ggml_pad(ctx0, kq_b, n_kv_pad, 0, 0, 0);
    }

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_kv> build_attn_inp_kv_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_kv>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur, ubatch, cparams);
        if (mctx_cur->has_kv_exact()) {
            inp->self_exact_idxs = mctx_cur->build_input_exact_idxs(ctx0, ubatch);
            inp->self_exact_map  = mctx_cur->build_input_exact_map(ctx0, ubatch, cparams.kv_unified);
        }
        if (mctx_cur->has_duo_attn()) {
            inp->self_duo_stream_mask = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
            ggml_set_name(inp->self_duo_stream_mask, "attn_inp_duo_stream_mask");
        }
    }

    inp->self_rot_is_hadamard = mctx_cur->is_rot_hadamard();
    inp->self_k_rot           = mctx_cur->get_k_rot();
    inp->self_v_rot           = mctx_cur->get_v_rot();
    inp->self_v_rot_inv       = mctx_cur->get_v_rot_inv();

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
}

static void build_attn_scale_kv_inputs(
        ggml_context * ctx,
        const llama_kv_cache_context * mctx,
        ggml_tensor * & k,
        ggml_tensor * & v,
        int32_t il) {
    if (k) {
        if (ggml_tensor * scale = mctx->get_k_scale(il)) {
            k = ggml_div(ctx, k, scale);
        }
    }

    if (v) {
        if (ggml_tensor * scale = mctx->get_v_scale(il)) {
            v = ggml_div(ctx, v, scale);
        }
    }
}

static ggml_tensor * resolve_duo_attn_mask(
        ggml_context * ctx0,
        const llama_kv_cache_context * mctx_cur,
        ggml_tensor * full_mask,
        ggml_tensor * stream_mask,
        int il,
        bool allow_mixed = true) {
    if (!mctx_cur || !mctx_cur->has_duo_attn() || !full_mask || !stream_mask) {
        return full_mask;
    }
    const int mode = mctx_cur->get_duo_layer_mode(il);
    if (mode == 0) {
        return full_mask;
    }
    if (mode == 1) {
        return stream_mask;
    }
    if (!allow_mixed) {
        return full_mask;
    }
    ggml_tensor * head_sel = mctx_cur->get_duo_head_sel(il);
    if (!head_sel || full_mask->ne[3] != 1) {
        return full_mask;
    }
    const int64_t n_kv  = full_mask->ne[0];
    const int64_t n_tps = full_mask->ne[1];
    const int64_t n_hq  = head_sel->ne[0];
    ggml_tensor * pair  = ggml_concat(ctx0, full_mask, stream_mask, 2); // [n_kv, n_tps, 2, 1]
    ggml_tensor * flat  = ggml_reshape_2d(ctx0, pair, n_kv * n_tps, 2);
    ggml_tensor * gath  = ggml_get_rows(ctx0, flat, head_sel);          // F32 [n_kv * n_tps, n_hq]
    if (full_mask->type == GGML_TYPE_F16) {
        gath = ggml_cast(ctx0, gath, GGML_TYPE_F16);
    }
    return ggml_reshape_4d(ctx0, gath, n_kv, n_tps, n_hq, 1);
}

static ggml_tensor * build_attn_2kb_step(
        ggml_context * ctx0,
        ggml_cgraph  * gf,
        const llama_kv_cache_context * mctx_cur,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * k_idxs,
        ggml_tensor * exact_idxs,
        ggml_tensor * exact_map,
        ggml_tensor * kq_mask,
        ggml_tensor * sinks,
        ggml_tensor * & z_acc,
        float kq_scale,
        int il) {
    // Store exact FP16 sink + recent (including all tokens of current ubatch)
    ggml_build_forward_expand(gf, mctx_cur->cpy_k_exact(ctx0, k_cur, exact_idxs, il));
    ggml_build_forward_expand(gf, mctx_cur->cpy_v_exact(ctx0, v_cur, exact_idxs, il));

    // Accumulate cross-layer shared latent z_lat += W_enc_k * k_cur + W_enc_v * v_cur
    const int64_t n_tokens   = k_cur->ne[2];
    const int64_t n_embd_k   = k_cur->ne[0] * k_cur->ne[1];
    const int64_t n_embd_v   = v_cur->ne[0] * v_cur->ne[1];
    ggml_tensor * k_flat     = ggml_is_contiguous(k_cur) ? ggml_reshape_2d(ctx0, k_cur, n_embd_k, n_tokens)
                                                         : ggml_cont_2d   (ctx0, k_cur, n_embd_k, n_tokens);
    ggml_tensor * v_flat     = ggml_is_contiguous(v_cur) ? ggml_reshape_2d(ctx0, v_cur, n_embd_v, n_tokens)
                                                         : ggml_cont_2d   (ctx0, v_cur, n_embd_v, n_tokens);
    ggml_tensor * z_k        = ggml_mul_mat(ctx0, mctx_cur->get_2kb_w_enc_k(il), k_flat);
    ggml_tensor * z_v        = ggml_mul_mat(ctx0, mctx_cur->get_2kb_w_enc_v(il), v_flat);
    ggml_tensor * z_layer    = ggml_add(ctx0, z_k, z_v);
    z_acc = z_acc ? ggml_add(ctx0, z_acc, z_layer) : z_layer;

    // Direct code-space attention over shared codes_2kb + exact FP16 sink/recent bypass
    ggml_tensor * codes = mctx_cur->get_2kb_codes(ctx0);
    const int64_t n_stream = codes->ne[2];
    ggml_tensor * q = ggml_view_4d(ctx0, q_cur, q_cur->ne[0], q_cur->ne[1], q_cur->ne[2] / n_stream, n_stream,
            q_cur->nb[1], q_cur->nb[2], q_cur->nb[2] * (q_cur->ne[2] / n_stream), 0);
    q = ggml_permute(ctx0, q, 0, 2, 1, 3);

    ggml_tensor * k_exact = mctx_cur->get_k_exact(ctx0, il);
    ggml_tensor * v_exact = mctx_cur->get_v_exact(ctx0, il);
    ggml_tensor * cur = ggml_kv_2kb_attn(
            ctx0, q, codes,
            mctx_cur->get_2kb_w_dec_k(il),
            mctx_cur->get_2kb_w_dec_v(il),
            k_exact, v_exact, exact_map,
            kq_mask, sinks,
            kq_scale,
            mctx_cur->get_2kb_sector_off(il),
            mctx_cur->get_2kb_slice_blocks());
    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2] * cur->ne[3]);

    // After the final attention layer, quantize and commit z_acc into the shared codes_2kb cache
    if (il == mctx_cur->get_2kb_last_layer()) {
        ggml_build_forward_expand(gf, mctx_cur->cpy_2kb_codes(ctx0, z_acc, k_idxs));
    }
    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla, // TODO: remove
            float     kq_scale,
            int       il,
        ggml_tensor * mask) const {
    GGML_ASSERT(v_mla == nullptr);

    if (il >= 0 && (size_t) il < inp->self_k_rot.size() && inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_rot(ctx0, q_cur, inp->self_k_rot[il], inp->self_rot_is_hadamard);
        k_cur = llama_mul_mat_rot(ctx0, k_cur, inp->self_k_rot[il], inp->self_rot_is_hadamard);
    }

    if (il >= 0 && (size_t) il < inp->self_v_rot.size() && inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_rot(ctx0, v_cur, inp->self_v_rot[il], inp->self_rot_is_hadamard);
    }

    const auto * mctx_cur = inp->mctx;

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    auto * kq_mask = mask ? mask : resolve_duo_attn_mask(ctx0, mctx_cur, inp->self_attn_mask.raw, inp->self_duo_stream_mask, il);
    const auto & kv_rows = inp->self_attn_mask.rows;

    ggml_tensor * cur = nullptr;
    if (mctx_cur->has_2kb() && !cparams.training) {
        cur = build_attn_2kb_step(ctx0, gf, mctx_cur, q_cur, k_cur, v_cur,
                inp->get_k_idxs(), inp->self_exact_idxs, inp->self_exact_map,
                kq_mask, sinks, inp->self_2kb_z_acc, kq_scale, il);
        cb(cur, "kqv_out", il);
    } else {
        ggml_tensor * q = q_cur;
        ggml_tensor * k;
        ggml_tensor * v;
        ggml_tensor * k_exact = nullptr;
        ggml_tensor * v_exact = nullptr;
        ggml_tensor * exact_map = nullptr;

        ggml_tensor * k_written = nullptr;
        ggml_tensor * v_written = nullptr;
        if (cparams.training && !cparams.kv_grad_passthrough) {
            GGML_ASSERT(mctx_cur->get_n_kv() == n_tokens);

            k = k_cur;
            v = v_cur;
        } else {
            {
                const auto & k_idxs = inp->get_k_idxs();
                const auto & v_idxs = inp->get_v_idxs();

                k_written = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
                ggml_build_forward_expand(gf, k_written);

                v_written = mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il);
                ggml_build_forward_expand(gf, v_written);

                if (mctx_cur->has_kv_exact() && inp->self_exact_idxs) {
                    ggml_build_forward_expand(gf, mctx_cur->cpy_k_exact(ctx0, k_cur, inp->self_exact_idxs, il));
                    ggml_build_forward_expand(gf, mctx_cur->cpy_v_exact(ctx0, v_cur, inp->self_exact_idxs, il));
                    k_exact   = mctx_cur->get_k_exact(ctx0, il);
                    v_exact   = mctx_cur->get_v_exact(ctx0, il);
                    exact_map = inp->self_exact_map;
                }
            }

            k = mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
            v = mctx_cur->get_v(ctx0, il, cparams.kv_grad_passthrough ? v_written : nullptr);
        }

        cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il,
                mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il), k_exact, v_exact, exact_map);
        cb(cur, "kqv_out", il);
    }

    if (il >= 0 && (size_t) il < inp->self_v_rot.size() && inp->self_v_rot[il]) {
        ggml_tensor * v_rot_inv = ((size_t) il < inp->self_v_rot_inv.size() && inp->self_v_rot_inv[il])
            ? inp->self_v_rot_inv[il] : inp->self_v_rot[il];
        cur = llama_mul_mat_rot(ctx0, cur, v_rot_inv, inp->self_rot_is_hadamard);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k> build_attn_inp_k_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur);

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur, ubatch, cparams);
    }

    return inp;
}

llm_graph_input_attn_k * llm_graph_context::build_attn_inp_k() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    ggml_tensor * k_written = nullptr;
    {
        const auto & k_idxs = inp->get_k_idxs();

        k_written = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
        ggml_build_forward_expand(gf, k_written);
    }

    const auto & kq_mask = inp->self_attn_mask.raw;
    const auto & kv_rows = inp->self_attn_mask.rows;

    // see build_attn(llm_graph_input_attn_kv*): in training the read must be a
    // view of the write, or the K projection gets no gradient. Here V is itself
    // a view of K, so it inherits the same dependency.
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_fused_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    top_k = ggml_reshape_4d(ctx0, top_k, top_k->ne[0], kq_mask->ne[1], kq_mask->ne[2], kq_mask->ne[3]);

    ggml_tensor * cur = ggml_top_k_mask(ctx0, kq_mask, top_k, nullptr, nullptr, nullptr);
    res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, cur, il});

    return cur;
}

ggml_tensor * llm_graph_context::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
                int   il) const {
    if (cparams.fused_top_k_mask) {
        return build_fused_top_k_mask(kq_mask, top_k, il);
    }

    // prepare new kq mask - starts filled with -INFINITY
    ggml_tensor * kq_mask_all = ggml_fill(ctx0, kq_mask, -INFINITY);

    // reshape KQ mask into tensor with rows of size 1:
    // [n_kv, n_batch, 1, n_stream] -> [1, n_kv, n_batch, n_stream]
    kq_mask_all = ggml_view_4d(ctx0, kq_mask_all, 1, kq_mask_all->ne[0], kq_mask_all->ne[1], kq_mask_all->ne[3], kq_mask_all->nb[0], kq_mask_all->nb[1], kq_mask_all->nb[2], 0);

    // reshape top_k indices: [n_top_k, n_batch, 1, n_stream] -> [n_top_k, n_batch, n_stream, 1]
    ggml_tensor * top_k_3d = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1, top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    // prepare zero-filled tensor with rows of size 1: [1, n_top_k, n_batch, n_stream]
    // this will be our source of zero values for unmasking top k mask elements
    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, 1, top_k_3d->ne[0], top_k_3d->ne[1], top_k_3d->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    // modify KQ mask by unmasking elements that are in top_k indices
    // ggml_set_rows([1, n_kv, n_batch, n_stream], [1, n_top_k, n_batch, n_stream], [n_top_k, n_batch, n_stream, 1])
    ggml_tensor * kq_mask_top_k = ggml_set_rows(ctx0, kq_mask_all, zeros, top_k_3d);

    // reshape to restore the original shape of KQ mask:
    // [1, n_kv, n_batch, n_stream] -> [n_kv, n_batch, 1, n_stream]
    kq_mask_top_k = ggml_view_4d(ctx0, kq_mask_top_k, kq_mask_top_k->ne[1], kq_mask_top_k->ne[2], 1, kq_mask_top_k->ne[3], kq_mask_top_k->nb[2], kq_mask_top_k->nb[3], kq_mask_top_k->nb[3], 0);

    // combine with the original kq mask
    return ggml_add(ctx0, kq_mask_top_k, kq_mask);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_dsa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
        ggml_tensor * top_k,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_cur = inp->mctx->get_mla();

    // store to KV cache
    // note: k_cur is null for layers that reuse the KV cache of another layer
    if (k_cur) {
        const auto & k_idxs = inp->get_k_idxs_mla();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
    }

    // top_k indexes the cells, and the indexer mask of the same type is built the same way
    // let's use it, so when no other layer reads the MLA mask is not allocated
    ggml_tensor * kq_mask = inp->self_attn_mask_mla.raw;
    if (inp->self_attn_mask_lid.raw->type == kq_mask->type) {
        kq_mask = inp->self_attn_mask_lid.raw;
    }

    ggml_tensor * kq_mask_top_k = build_top_k_mask(kq_mask, top_k, il);

    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il);

    // MLA: V is a view of the first n_embd_v elements of K
    const int64_t n_embd_v = v_cur ? v_cur->ne[0] : v_mla->ne[0];
    ggml_tensor * v = ggml_view_4d(ctx0, k, n_embd_v, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask_top_k, nullptr, kq_b, nullptr, sinks, v_mla, top_k->ne[0], kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

// the iswa build_attn with the KQ mask and kv_rows given by the caller, which has to keep them in sync
static ggml_tensor * build_attn_iswa_impl(
        const llm_graph_context & gctx,
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_mask,
        ggml_tensor * kv_rows,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il,
        ggml_tensor * bias = nullptr,
        ggml_tensor * bias_idxs = nullptr) {
    ggml_context * ctx0 = gctx.ctx0;
    ggml_cgraph  * gf   = gctx.gf;

    const auto & hparams = gctx.hparams;
    const auto & cparams = gctx.cparams;

    const bool is_swa = hparams.is_swa(il);
    const bool rot_is_hdmd = is_swa ? inp->self_rot_is_hadamard_swa : inp->self_rot_is_hadamard;

    const auto rot_at = [&](const std::vector<ggml_tensor *> & v) -> ggml_tensor * {
        return (il >= 0 && (size_t) il < v.size()) ? v[il] : nullptr;
    };
    auto * k_rot     = rot_at(is_swa ? inp->self_k_rot_swa     : inp->self_k_rot);
    auto * v_rot     = rot_at(is_swa ? inp->self_v_rot_swa     : inp->self_v_rot);
    auto * v_rot_inv = rot_at(is_swa ? inp->self_v_rot_inv_swa : inp->self_v_rot_inv);

    if (k_rot) {
        q_cur = llama_mul_mat_rot(ctx0, q_cur, k_rot, rot_is_hdmd);
        if (k_cur) {
            k_cur = llama_mul_mat_rot(ctx0, k_cur, k_rot, rot_is_hdmd);
        }
    }
    if (v_rot) {
        if (v_cur) {
            v_cur = llama_mul_mat_rot(ctx0, v_cur, v_rot, rot_is_hdmd);
        }
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    build_attn_scale_kv_inputs(ctx0, mctx_cur, k_cur, v_cur, il);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    if (!is_swa) {
        kq_mask = resolve_duo_attn_mask(ctx0, mctx_cur, kq_mask, inp->self_duo_stream_mask, il, bias == nullptr);
    }

    // whole seq fits into batch in training mode (unless kv_grad_passthrough routes through cache)
    const bool use_kv_cur = cparams.training && !cparams.kv_grad_passthrough && k_cur && v_cur;
    if (use_kv_cur) {
        GGML_ASSERT(mctx_cur->get_n_kv() == gctx.n_tokens);
    }

    ggml_tensor * cur = nullptr;
    if (!is_swa && mctx_cur->has_2kb() && !use_kv_cur && k_cur && v_cur) {
        cur = build_attn_2kb_step(ctx0, gf, mctx_cur, q_cur, k_cur, v_cur,
                inp->get_k_idxs(), inp->self_exact_idxs, inp->self_exact_map,
                kq_mask, sinks, inp->self_2kb_z_acc, kq_scale, il);
        gctx.cb(cur, "kqv_out", il);
    } else {
        const bool store_kv = !use_kv_cur || hparams.n_layer_kv_from_start >= 0;

        ggml_tensor * exact_idxs = is_swa ? inp->self_exact_idxs_swa : inp->self_exact_idxs;
        ggml_tensor * exact_map  = is_swa ? inp->self_exact_map_swa  : inp->self_exact_map;

        ggml_tensor * k_written = nullptr;
        ggml_tensor * v_written = nullptr;
        if (store_kv && k_cur) {
            const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

            k_written = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
            ggml_build_forward_expand(gf, k_written);
            if (mctx_cur->has_kv_exact() && exact_idxs) {
                ggml_build_forward_expand(gf, mctx_cur->cpy_k_exact(ctx0, k_cur, exact_idxs, il));
            }

            if (!is_swa && gctx.layers && il >= 0 && il < (int) gctx.layers->size() &&
                (*gctx.layers)[il].sketch_wk != nullptr &&
                mctx_cur->get_d_sketch(il) > 0) {
                ggml_tensor * sketch_wk_t = (*gctx.layers)[il].sketch_wk;
                ggml_tensor * k_cur_f32 = (k_cur->type != GGML_TYPE_F32) ? ggml_cast(ctx0, k_cur, GGML_TYPE_F32) : k_cur;
                ggml_tensor * k_perm = ggml_cont(ctx0, ggml_permute(ctx0, k_cur_f32, 0, 2, 1, 3));
                ggml_tensor * sk_cur = ggml_mul_mat(ctx0, sketch_wk_t, k_perm);
                gctx.cb(sk_cur, "sketch_sk_new", il);
                ggml_tensor * sk_cpy = mctx_cur->cpy_sk(ctx0, sk_cur, k_idxs, il);
                if (sk_cpy) {
                    ggml_build_forward_expand(gf, sk_cpy);
                }
            }
        }

        if (store_kv && v_cur) {
            const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

            v_written = mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il);
            ggml_build_forward_expand(gf, v_written);
            if (mctx_cur->has_kv_exact() && exact_idxs) {
                ggml_build_forward_expand(gf, mctx_cur->cpy_v_exact(ctx0, v_cur, exact_idxs, il));
            }
        }

        ggml_tensor * q = q_cur;
        ggml_tensor * k = use_kv_cur ? k_cur : mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
        ggml_tensor * v = use_kv_cur ? v_cur : mctx_cur->get_v(ctx0, il, cparams.kv_grad_passthrough ? v_written : nullptr);
        ggml_tensor * k_exact = (!use_kv_cur && mctx_cur->has_kv_exact() && exact_map) ? mctx_cur->get_k_exact(ctx0, il) : nullptr;
        ggml_tensor * v_exact = (!use_kv_cur && mctx_cur->has_kv_exact() && exact_map) ? mctx_cur->get_v_exact(ctx0, il) : nullptr;

        cur = gctx.build_attn_mha(q, k, v, kq_mask, kv_rows, bias, bias_idxs, sinks, v_mla, 0, kq_scale, il,
                mctx_cur->get_k_scale(il), mctx_cur->get_v_scale(il), k_exact, v_exact, exact_map);
        gctx.cb(cur, "kqv_out", il);
    }

    if (v_rot) {
        cur = llama_mul_mat_rot(ctx0, cur, v_rot_inv ? v_rot_inv : v_rot, rot_is_hdmd);
    }

    if (wo) {
        cur = gctx.build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw  : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    return build_attn_iswa_impl(*this, inp, wo, wo_b, q_cur, k_cur, v_cur, kq_mask, kv_rows, sinks, v_mla, kq_scale, il, kq_b, nullptr);
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_k_iswa * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * k_rot = is_swa ? inp->self_k_rot_swa[il] : inp->self_k_rot[il];

    if (k_rot) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, k_rot);
        if (k_cur) {
            k_cur = llama_mul_mat_hadamard(ctx0, k_cur, k_rot);
        }
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    const auto * mctx_iswa = inp->mctx;
    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    ggml_tensor * k_written = nullptr;
    if (k_cur) {
        const auto & k_idxs = is_swa ? inp->get_k_idxs_swa() : inp->get_k_idxs();

        k_written = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
        ggml_build_forward_expand(gf, k_written);

        // Sketch K-projection incremental update.
        // Only fires for non-SWA layers whose model entry has sketch_wk set
        // AND whose KV cache slot has an sk allocated. Computes sk_cur for
        // the n_tokens new positions only and writes them into the sk cache,
        // so build_attn_mha reads a fully-prefilled sketch view rather than
        // recomputing sketch_wk^T @ K_full per ubatch.
        if (!is_swa && layers && il >= 0 && il < (int) layers->size() &&
            (*layers)[il].sketch_wk != nullptr &&
            mctx_cur->get_d_sketch(il) > 0) {
            ggml_tensor * sketch_wk_t = (*layers)[il].sketch_wk;

            // k_cur has shape [n_embd_head_k, n_head_kv, n_tokens]; permute to
            // [n_embd_head_k, n_tokens, n_head_kv] so the head dim becomes the
            // batch axis that ggml_mul_mat broadcasts over to match
            // sketch_wk_t's [n_embd_head_k, d_sketch, n_head_kv] layout.
            ggml_tensor * k_cur_f32 = (k_cur->type != GGML_TYPE_F32)
                ? ggml_cast(ctx0, k_cur, GGML_TYPE_F32) : k_cur;
            ggml_tensor * k_perm = ggml_cont(ctx0, ggml_permute(ctx0, k_cur_f32, 0, 2, 1, 3));
            // sk_cur shape: [d_sketch, n_tokens, n_head_kv]
            ggml_tensor * sk_cur = ggml_mul_mat(ctx0, sketch_wk_t, k_perm);
            cb(sk_cur, "sketch_sk_new", il);

            ggml_tensor * sk_cpy = mctx_cur->cpy_sk(ctx0, sk_cur, k_idxs, il);
            if (sk_cpy) {
                ggml_build_forward_expand(gf, sk_cpy);
            }
        }
    }

    const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
    const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;

    // MLA-style attention: the cached K is used as V
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (k_rot) {
        cur = llama_mul_mat_hadamard(ctx0, cur, k_rot);
    }

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    // flash attention requires an f16 mask
    const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    inp->cross_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_attn_mask.raw);

    return (llm_graph_input_attn_cross *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_cross * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * kq_b,
        ggml_tensor * sinks,
        ggml_tensor * v_mla,
            float     kq_scale,
            int       il) const {
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, k_cur);
    ggml_build_forward_expand(gf, v_cur);

    const auto & kq_mask = inp->cross_attn_mask.raw;
    const auto & kv_rows = inp->cross_attn_mask.rows;

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
    }

    if (wo_b) {
        //cb(cur, "kqv_wo", il);
    }

    if (wo_b) {
        cur = ggml_add(ctx0, cur, wo_b);
    }

    return cur;
}

static std::unique_ptr<llm_graph_input_attn_k_dsa> build_attn_inp_k_dsa_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_kv_cache_dsa_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs_mla = mctx_cur->get_mla()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_mla.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_mla(), ubatch, cparams);
    }

    {
        inp->self_k_idxs_lid = mctx_cur->get_lid()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_lid.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_lid(), ubatch, cparams, true);

        inp->self_k_rot_lid = mctx_cur->get_lid()->get_k_rot();
    }

    return inp;
}

llm_graph_input_attn_k_dsa * llm_graph_context::build_attn_inp_k_dsa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_context *>(mctx);

    auto inp = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_k_dsa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_dsa_iswa * llm_graph_context::build_attn_inp_k_dsa_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsa_iswa_context *>(mctx);

    auto inp_dsa = build_attn_inp_k_dsa_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_dsa());

    // build_attn_inp_k_impl rejects SWA caches, so construct the input directly
    auto inp_swa = std::make_unique<llm_graph_input_attn_k>(hparams, cparams, mctx_cur->get_swa());

    inp_swa->self_k_idxs = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

    inp_swa->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);

    auto inp = std::make_unique<llm_graph_input_attn_k_dsa_iswa>(std::move(inp_dsa), std::move(inp_swa), mctx_cur);

    return (llm_graph_input_attn_k_dsa_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_kv_msa * llm_graph_context::build_attn_inp_kv_msa(bool msa_enabled) const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_msa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_msa>(hparams, cparams, mctx_cur);

    const auto * mctx_base = mctx_cur->get_base();
    const auto * mctx_idx  = mctx_cur->get_idx();

    {
        GGML_ASSERT(hparams.swa_type == LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache_iswa for SWA");

        inp->self_k_idxs = mctx_base->build_input_k_idxs(ctx0, ubatch);
        inp->self_v_idxs = mctx_base->build_input_v_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_base, ubatch, cparams);
    }

    inp->self_rot_is_hadamard = mctx_base->is_rot_hadamard();
    inp->self_k_rot           = mctx_base->get_k_rot();
    inp->self_v_rot           = mctx_base->get_v_rot();
    inp->self_v_rot_inv       = mctx_base->get_v_rot_inv();

    if (msa_enabled) {
        inp->self_k_idxs_idx = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    }

    return (llm_graph_input_attn_kv_msa *) res->add_input(std::move(inp));
}

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp->self_attn_mask = build_attn_inp_attn_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
        if (mctx_cur->get_base()->has_kv_exact()) {
            inp->self_exact_idxs = mctx_cur->get_base()->build_input_exact_idxs(ctx0, ubatch);
            inp->self_exact_map  = mctx_cur->get_base()->build_input_exact_map(ctx0, ubatch, cparams.kv_unified);
        }
        if (mctx_cur->get_base()->has_duo_attn()) {
            inp->self_duo_stream_mask = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
            ggml_set_name(inp->self_duo_stream_mask, "attn_inp_duo_stream_mask");
        }
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
        if (mctx_cur->get_swa()->has_kv_exact()) {
            inp->self_exact_idxs_swa = mctx_cur->get_swa()->build_input_exact_idxs(ctx0, ubatch);
            inp->self_exact_map_swa  = mctx_cur->get_swa()->build_input_exact_map(ctx0, ubatch, cparams.kv_unified);
        }
    }

    inp->self_rot_is_hadamard     = mctx_cur->get_base()->is_rot_hadamard();
    inp->self_rot_is_hadamard_swa = mctx_cur->get_swa()->is_rot_hadamard();
    inp->self_k_rot               = mctx_cur->get_base()->get_k_rot();
    inp->self_v_rot               = mctx_cur->get_base()->get_v_rot();
    inp->self_v_rot_inv           = mctx_cur->get_base()->get_v_rot_inv();

    inp->self_k_rot_swa           = mctx_cur->get_swa()->get_k_rot();
    inp->self_v_rot_swa           = mctx_cur->get_swa()->get_v_rot();
    inp->self_v_rot_inv_swa       = mctx_cur->get_swa()->get_v_rot_inv();

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_attn_k_iswa * llm_graph_context::build_attn_inp_k_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_k_iswa>(hparams, cparams, mctx_cur);

    {
        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_base(), ubatch, cparams);
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch);

        inp->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, mctx_cur->get_swa(), ubatch, cparams);
    }

    inp->self_k_rot = mctx_cur->get_base()->get_k_rot();

    inp->self_k_rot_swa = mctx_cur->get_swa()->get_k_rot();

    return (llm_graph_input_attn_k_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_dsv4 * llm_graph_context::build_inp_dsv4() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_dsv4_context *>(mctx);
    const auto * raw_ctx  = mctx_cur->get_raw();

    auto inp_raw = std::make_unique<llm_graph_input_dsv4_raw>(cparams, raw_ctx);

    const int64_t n_stream = mctx_cur->get_csa_plan(ubatch).n_stream;

    GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "DSV4 expects SWA raw cache");

    inp_raw->self_k_idxs = raw_ctx->build_input_k_idxs(ctx0, ubatch);
    inp_raw->self_attn_mask.raw = dsv4_build_raw_kq_mask(ctx0, raw_ctx, ubatch, cparams, n_stream);

    inp_raw->self_k_rot = raw_ctx->get_k_rot();
    auto inp = std::make_unique<llm_graph_input_dsv4>(cparams, std::move(inp_raw), mctx_cur);

    dsv4_build_comp_inputs(ctx0, inp->inp_csa, mctx_cur->get_csa_plan(ubatch), "csa", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_hca, mctx_cur->get_hca_plan(ubatch), "hca", cparams, n_stream);
    dsv4_build_comp_inputs(ctx0, inp->inp_lid, mctx_cur->get_lid_plan(ubatch), "lid", cparams, n_stream);
    inp->inp_csa.k_rot = mctx_cur->get_csa()->get_k_rot();
    inp->inp_hca.k_rot = mctx_cur->get_hca()->get_k_rot();
    inp->inp_lid.k_rot = mctx_cur->get_lid()->get_k_rot();

    return (llm_graph_input_dsv4 *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy,
        ggml_tensor * state_copy_main,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   in_place,
               bool   from_cache) const {

    GGML_UNUSED(rs_size);
    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, s->ne[1]);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_fill_inplace(ctx0, state_zero, 0.0f));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // one gather of the states i0..n_rs (ubatch states then extra states), sized by n_rs so the reserve covers every split
    // {state_size, rs_size} -> {state_size, n_rs - i0}
    const int64_t i0 = n_rs - state_copy->ne[0];

    ggml_tensor * states_all = ggml_get_rows(ctx0, states, state_copy);

    ggml_tensor * output_states;
    if (get_state_rows) {
        output_states = get_state_rows(ctx0, states, state_copy_main);
    } else if (!from_cache) {
        // rollback snapshots: the states are never in place, so the readers read the gathered states directly
        output_states = ggml_view_2d(ctx0, states_all, state_size, n_seqs, states_all->nb[1], 0);
    } else {
        // move the gathered states into their cells, the readers then read them from the cache
        // when the states are already in place the gather and the move have no rows, so the graph only changes in size
        const int64_t n_move = in_place ? 0 : n_seqs;
        ggml_build_forward_expand(gf, ggml_cpy(ctx0,
                ggml_view_2d(ctx0, states_all, state_size, n_move, states_all->nb[1], 0),
                ggml_view_2d(ctx0, states,     state_size, n_move, states->nb[1],     rs_head*states->nb[1])));
        // view of the cache: all readers must run after the move and before the new states are stored over it
        output_states = ggml_view_2d(ctx0, states, state_size, n_seqs, states->nb[1], rs_head*states->nb[1]);
    }
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_view_2d(ctx0, states_all, state_size, n_rs - n_seqs, states_all->nb[1], (n_seqs - i0)*states_all->nb[1]);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_2d(ctx0, s, state_size, (n_rs - n_seqs), s->nb[1], (rs_head + n_seqs)*s->nb[1])));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_hparams & hparams,
    const llama_cparams & cparams,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);
    ggml_set_name(inp->s_copy, "rs_s_copy");

    inp->s_copy_main = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_tail = ggml_view_1d(ctx0, inp->s_copy, n_rs - 1, inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();
    inp->rs_in_place = mctx_cur->get_rs_in_place();
    inp->direct_head = (n_rs == 1 && n_seqs == 1 && ubatch.n_tokens == 1 && inp->rs_z < 0 && inp->rs_in_place);
    inp->s_copy_rows = ggml_view_1d(ctx0, inp->s_copy, inp->rs_in_place ? 0 : n_rs, 0);

    inp->has_rep = mctx_cur->get_rs_replay();
    if (inp->has_rep) {
        // the widest conv window of the model: the delta-net conv, or the PLE n-gram conv (qwen4exp)
        const int64_t n_conv_r = hparams.ssm_d_conv - 1;
        const int64_t n_conv_p = hparams.ple_conv_state() > 0 ? (int64_t) (hparams.ple_conv_kernel - 1)*hparams.ple_ngram_size : 0;

        inp->n_conv = std::max(n_conv_r, n_conv_p);
        inp->n_pend = cparams.n_rs_seq + 1;
        inp->n_rep_stride = hparams.ssm_householder_count > 0 ? hparams.ssm_householder_count : 1;

        inp->rep_cols_r = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_conv_r, n_seqs);
        ggml_set_input(inp->rep_cols_r);
        ggml_set_name(inp->rep_cols_r, "rs_rep_cols_r");

        if (n_conv_p > 0) {
            if (n_conv_p == n_conv_r) {
                inp->rep_cols_p = inp->rep_cols_r;
            } else {
                inp->rep_cols_p = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_conv_p, n_seqs);
                ggml_set_input(inp->rep_cols_p);
                ggml_set_name(inp->rep_cols_p, "rs_rep_cols_p");
            }
        } else {
            inp->rep_cols_p = nullptr;
        }
        inp->rep_cols = inp->rep_cols_p ? inp->rep_cols_p : inp->rep_cols_r;

        inp->rep_n = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_seqs);
        ggml_set_input(inp->rep_n);
        ggml_set_name(inp->rep_n, "rs_rep_n");
    }

    inp->spec_tree_n = (n_seqs == 1 && mctx_cur->get_spec_tree_n() > 0 &&
                        mctx_cur->get_spec_tree_n() == (int32_t) ubatch.n_seq_tokens)
                           ? mctx_cur->get_spec_tree_n()
                           : 0;

    if (!cparams.rs_replay && inp->spec_tree_n > 0 && hparams.n_shortconv_l_cache > 1) {
        const int64_t n_conv = hparams.n_shortconv_l_cache;
        inp->n_conv_ink = n_conv;

        inp->tree_lag_ids = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->spec_tree_n, n_conv);
        ggml_set_input(inp->tree_lag_ids);
        ggml_set_name(inp->tree_lag_ids, "rs_tree_lag_ids");

        inp->tree_snap_ids = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_conv - 1, inp->spec_tree_n);
        ggml_set_input(inp->tree_snap_ids);
        ggml_set_name(inp->tree_snap_ids, "rs_tree_snap_ids");
    }

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows,
               bool   gathered) const {
    const auto * kv_state = inp->mctx;

    const bool in_place = inp->rs_in_place && !get_state_rows && !gathered;

    // the snapshot mode is fixed per context, so the graph shape is stable
    const bool from_cache = !gathered && !kv_state->get_rs_snapshots();
    GGML_ASSERT(get_state_rows || !from_cache || s->type == GGML_TYPE_F32); // the states are read from the cache, the gather is F32

    // a custom getter reads the states of the ubatch straight from the cache, so the gather skips the first
    // state: it still holds the n_rs - n_seqs extra states and copies no state of a single sequence ubatch
    ggml_tensor * state_copy = get_state_rows ? inp->s_copy_tail : from_cache ? inp->s_copy_rows : inp->s_copy;

    return build_rs(s, state_copy, inp->s_copy_main, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows, in_place, from_cache);
}

void llm_graph_context::build_conv_state_store(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
        ggml_tensor * conv_x,
            int64_t   n_cols,
             size_t   offs) const {
    const auto * mctx_cur = inp->mctx;

    const int64_t n        = conv_x->ne[0] - n_cols; // n_seq_tokens
    const int64_t channels = conv_x->ne[1];
    const int64_t n_seqs   = conv_x->ne[2];

    const size_t row_size  = s->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size + offs;

    if (inp->spec_tree_n > 0 && !cparams.rs_replay && inp->tree_snap_ids != nullptr) {
        const int64_t K = (int64_t) cparams.n_rs_seq + 1;
        GGML_ASSERT(n_seqs == 1);
        GGML_ASSERT(n == inp->spec_tree_n);
        GGML_ASSERT(n_cols == inp->tree_snap_ids->ne[0]);
        GGML_ASSERT(n <= K);

        // Gather each tree node u's exact post-node conv history [x[p^(n_cols-1)(u)], ..., x[u]]
        // and store it into snapshot slot u (0 <= u < n) for zero-replay commit_spec_tree().
        ggml_tensor * x_t       = ggml_cont(ctx0, ggml_transpose(ctx0, ggml_reshape_2d(ctx0, conv_x, n_cols + n, channels)));
        ggml_tensor * snap_flat = ggml_reshape_1d(ctx0, inp->tree_snap_ids, n_cols * n);
        ggml_tensor * gathered  = ggml_get_rows(ctx0, x_t, snap_flat); // [channels, n_cols * n]
        gathered = ggml_reshape_3d(ctx0, gathered, channels, n_cols, n);

        ggml_tensor * windows = ggml_cont(ctx0, ggml_permute(ctx0, gathered, 2, 0, 1, 3)); // [n_cols, n, channels]
        windows = ggml_reshape_4d(ctx0, windows, n_cols, n, channels, 1);

        ggml_tensor * slot_order = ggml_cast(ctx0, ggml_arange(ctx0, 0.0f, (float) n, 1.0f), GGML_TYPE_I32);
        ggml_tensor * slots = ggml_view_4d(ctx0, s,
                n_cols, K, channels, 1,
                (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
                cell_offs);

        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
        return;
    }

    if (cparams.n_rs_seq == 0) {
        ggml_tensor * last = ggml_view_3d(ctx0, conv_x,
                n_cols, channels, n_seqs,
                conv_x->nb[1], conv_x->nb[2],
                ggml_row_size(conv_x->type, n));

        ggml_tensor * cell = ggml_view_2d(ctx0, s,
                n_cols*channels, n_seqs,
                row_size, cell_offs);

        ggml_build_forward_expand(gf, ggml_cpy(ctx0, last, cell));
        return;
    }

    // [TAG_RECURRENT_ROLLBACK_SPLITS]
    // this logic assumes that the last (n_rs_seq + 1) tokens of a sequence in a batch are inside
    //   the same ubatch, which `split_equal()` guarantees via its n_keep_tail argument
    // a rollback of k tokens reads slot k, and the memory allows k < n only (see rs_max), so slots from n on are left unwritten
    const int64_t K  = (int64_t) cparams.n_rs_seq + 1;
    const int64_t Kw = std::min(n, K);

    // each conv layer builds its own slot order {K-1, ..., 0}, on the device of the layer, and takes its tail
    // {Kw-1, ..., 0}; the size K never depends on the ubatch, so the reserved graph covers them all
    ggml_tensor * s_slot_rev = ggml_arange(ctx0, 0.0f, (float) K, 1.0f);
    s_slot_rev = ggml_scale_bias(ctx0, s_slot_rev, -1.0f, (float) (K - 1));
    s_slot_rev = ggml_cast(ctx0, s_slot_rev, GGML_TYPE_I32);
    cb(s_slot_rev, "s_slot_rev", -1);

    ggml_tensor * slot_order = ggml_view_1d(ctx0, s_slot_rev, Kw, ggml_row_size(GGML_TYPE_I32, K - Kw));

    // window w starts at column n - (Kw - 1) + w (ascending time) and is rollback slot Kw - 1 - w,
    // consecutive windows start one element apart, so they overlap
    ggml_tensor * windows = ggml_view_4d(ctx0, conv_x,
            n_cols, Kw, channels, n_seqs,
            ggml_element_size(conv_x), conv_x->nb[1], conv_x->nb[2],
            ggml_row_size(conv_x->type, n - (Kw - 1)));

    // [n_cols, slot, channel, seq] view of the cells of this ubatch
    ggml_tensor * slots = ggml_view_4d(ctx0, s,
            n_cols, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(s->type, n_cols), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, slot_order));
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_load(
    llm_graph_input_rs * inp,
    const llama_ubatch & ubatch,
                   int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;

    const int64_t n_seqs  = ubatch.n_seqs;

    ggml_tensor * token_shift_all = mctx_cur->get_r_l(il);

    ggml_tensor * token_shift = build_rs(
            inp, token_shift_all,
            hparams.n_embd_r(), n_seqs);

    token_shift = ggml_reshape_3d(ctx0, token_shift, hparams.n_embd, token_shift_count, n_seqs);

    return token_shift;
}

ggml_tensor * llm_graph_context::build_rwkv_token_shift_store(
         ggml_tensor * token_shift,
  const llama_ubatch & ubatch,
                 int   il) const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    const auto token_shift_count = hparams.token_shift_count;
    const auto n_embd = hparams.n_embd;

    const int64_t n_seqs = ubatch.n_seqs;

    const auto kv_head = mctx_cur->get_head();

    return ggml_cpy(
        ctx0,
        ggml_view_1d(ctx0, token_shift, n_embd * n_seqs * token_shift_count, 0),
        ggml_view_1d(ctx0, mctx_cur->get_r_l(il), hparams.n_embd_r()*n_seqs, hparams.n_embd_r()*kv_head*ggml_element_size(mctx_cur->get_r_l(il)))
    );
}

llm_graph_input_mem_hybrid * llm_graph_context::build_inp_mem_hybrid() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp_attn->self_attn_mask = build_attn_inp_attn_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
        if (attn_ctx->get_base()->has_kv_exact()) {
            inp_attn->self_exact_idxs = attn_ctx->get_base()->build_input_exact_idxs(ctx0, ubatch);
            inp_attn->self_exact_map  = attn_ctx->get_base()->build_input_exact_map(ctx0, ubatch, cparams.kv_unified);
        }
        if (attn_ctx->get_base()->has_duo_attn()) {
            inp_attn->self_duo_stream_mask = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
            ggml_set_name(inp_attn->self_duo_stream_mask, "attn_inp_duo_stream_mask");
        }
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp_attn->self_attn_mask_swa = build_attn_inp_attn_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
        if (attn_ctx->get_swa()->has_kv_exact()) {
            inp_attn->self_exact_idxs_swa = attn_ctx->get_swa()->build_input_exact_idxs(ctx0, ubatch);
            inp_attn->self_exact_map_swa  = attn_ctx->get_swa()->build_input_exact_map(ctx0, ubatch, cparams.kv_unified);
        }
    }

    inp_attn->self_rot_is_hadamard     = attn_ctx->get_base()->is_rot_hadamard();
    inp_attn->self_rot_is_hadamard_swa = attn_ctx->get_swa()->is_rot_hadamard();
    inp_attn->self_k_rot               = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot               = attn_ctx->get_base()->get_v_rot();
    inp_attn->self_v_rot_inv           = attn_ctx->get_base()->get_v_rot_inv();

    inp_attn->self_k_rot_swa           = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa           = attn_ctx->get_swa()->get_v_rot();
    inp_attn->self_v_rot_inv_swa       = attn_ctx->get_swa()->get_v_rot_inv();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa_rel * llm_graph_context::build_inp_mem_hybrid_iswa_rel(
        uint32_t extent,
        uint32_t extent_swa) const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_recr());

    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    // dense masks: the bias is gathered by the distance to each cell of the K/V view
    {
        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
        if (attn_ctx->get_base()->has_kv_exact()) {
            inp_attn->self_exact_idxs = attn_ctx->get_base()->build_input_exact_idxs(ctx0, ubatch);
            inp_attn->self_exact_map  = attn_ctx->get_base()->build_input_exact_map(ctx0, ubatch, cparams.kv_unified);
        }
        if (attn_ctx->get_base()->has_duo_attn()) {
            inp_attn->self_duo_stream_mask = build_attn_inp_kq_mask(ctx0, attn_ctx->get_base(), ubatch, cparams);
            ggml_set_name(inp_attn->self_duo_stream_mask, "attn_inp_duo_stream_mask");
        }
    }

    {
        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch);

        inp_attn->self_attn_mask_swa.raw = build_attn_inp_kq_mask(ctx0, attn_ctx->get_swa(), ubatch, cparams);
        if (attn_ctx->get_swa()->has_kv_exact()) {
            inp_attn->self_exact_idxs_swa = attn_ctx->get_swa()->build_input_exact_idxs(ctx0, ubatch);
            inp_attn->self_exact_map_swa  = attn_ctx->get_swa()->build_input_exact_map(ctx0, ubatch, cparams.kv_unified);
        }
    }

    inp_attn->self_rot_is_hadamard     = attn_ctx->get_base()->is_rot_hadamard();
    inp_attn->self_rot_is_hadamard_swa = attn_ctx->get_swa()->is_rot_hadamard();
    inp_attn->self_k_rot               = attn_ctx->get_base()->get_k_rot();
    inp_attn->self_v_rot               = attn_ctx->get_base()->get_v_rot();
    inp_attn->self_v_rot_inv           = attn_ctx->get_base()->get_v_rot_inv();

    inp_attn->self_k_rot_swa           = attn_ctx->get_swa()->get_k_rot();
    inp_attn->self_v_rot_swa           = attn_ctx->get_swa()->get_v_rot();
    inp_attn->self_v_rot_inv_swa       = attn_ctx->get_swa()->get_v_rot_inv();

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa_rel>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur, extent, extent_swa);

    inp->self_rel_pos = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_base()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos);
    ggml_set_name(inp->self_rel_pos, "attn_inp_rel_pos");

    inp->self_rel_pos_swa = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, attn_ctx->get_swa()->get_n_kv(), ubatch.n_tokens);
    ggml_set_input(inp->self_rel_pos_swa);
    ggml_set_name(inp->self_rel_pos_swa, "attn_inp_rel_pos_swa");

    return (llm_graph_input_mem_hybrid_iswa_rel *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_mem_hybrid_iswa_rel * inp,
        ggml_tensor * wo,
        ggml_tensor * wo_b,
        ggml_tensor * q_cur,
        ggml_tensor * k_cur,
        ggml_tensor * v_cur,
        ggml_tensor * bias,
        ggml_tensor * sinks,
            float     kq_scale,
            int       il) const {
    const bool is_swa = hparams.is_swa(il);

    auto * inp_attn = inp->get_attn();

    const auto & attn_mask = is_swa ? inp_attn->self_attn_mask_swa : inp_attn->self_attn_mask;

    GGML_ASSERT(attn_mask.rows == nullptr);
    ggml_tensor * bias_idxs = is_swa ? inp->self_rel_pos_swa : inp->self_rel_pos;

    return build_attn_iswa_impl(*this, inp_attn, wo, wo_b, q_cur, k_cur, v_cur, attn_mask.raw, nullptr,
            sinks, nullptr, kq_scale, il, bias, bias_idxs);
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_2_b,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_2_b || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    const bool is_span = cur == res->t_embd_span;

    if (dense_2) {
        cur = build_lora_mm(dense_2, cur);
    }
    if (dense_2_b) {
        cur = ggml_add(ctx0, cur, dense_2_b);
    }
    if (dense_3) {
        cur = build_lora_mm(dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    if (is_span) {
        res->t_embd_span = cur;
    }
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b,
        ggml_tensor * cls_norm) const {
    const llm_arch arch = model.arch;

    if (!cparams.embeddings) {
        // a graph without logits still computes t_embd, so that it is never empty
        if (res->t_logits == nullptr && res->t_embd != nullptr) {
            ggml_build_forward_expand(gf, res->t_embd);
        }
        return;
    }

    ggml_tensor * inp = res->t_embd;

    //// find result_norm tensor for input
    //for (int i = ggml_graph_n_nodes(gf) - 1; i >= 0; --i) {
    //    inp = ggml_graph_node(gf, i);
    //    if (strcmp(inp->name, "result_norm") == 0 || strcmp(inp->name, "result_embd") == 0) {
    //        break;
    //    }

    //    inp = nullptr;
    //}

    GGML_ASSERT(inp != nullptr && "missing result_norm/result_embd tensor");

    ggml_tensor * cur;

    switch (pooling_type) {
        case LLAMA_POOLING_TYPE_NONE:
            {
                cur = inp;
            } break;
        case LLAMA_POOLING_TYPE_MEAN:
            {
                ggml_tensor * inp_mean = build_inp_mean();
                cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
            } break;
        case LLAMA_POOLING_TYPE_CLS:
        case LLAMA_POOLING_TYPE_LAST:
            {
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);
            } break;
        case LLAMA_POOLING_TYPE_RANK:
            {
                if (hparams.pooling_type_cls == LLAMA_POOLING_TYPE_MEAN) {
                    // modern bert with classifier_pooling = "mean" builds mean first then applies prediction head and classifier
                    // https://github.com/huggingface/transformers/blob/main/src/transformers/models/modernbert/modular_modernbert.py#L1404-1411
                    ggml_tensor * inp_mean = build_inp_mean();
                    cur = ggml_mul_mat(ctx0, ggml_cont(ctx0, ggml_transpose(ctx0, inp)), inp_mean);
                } else {
                    ggml_tensor * inp_cls = build_inp_cls();
                    cur = ggml_get_rows(ctx0, inp, inp_cls);
                }

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = build_lora_mm(cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    cur = ggml_unary(ctx0, cur, hparams.act_cls);
                    if (cls_norm) {
                        // head norm
                        cur = build_norm(cur, cls_norm, NULL, LLM_NORM, -1);
                    }
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = build_lora_mm(cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3 || arch == LLM_ARCH_QWEN3VL) {
                    cur = ggml_soft_max(ctx0, cur);
                }
            } break;
        default:
            {
                GGML_ABORT("unknown pooling type");
            }
    }

    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;

    // a model with its own head has set it already
    if (res->t_embd_span == nullptr && !llm_graph_pooling_spans(cparams, ubatch).empty()) {
        res->t_embd_span = cur;
    }

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_logits() const {
    // a pooled embeddings context outputs one vector per sequence, so its graph skips the LM head
    // the dense modules mark an embedding model: its outputs are the projected rows, see build_dense_out()
    const bool has_dense = model.dense_2_out_layers || model.dense_2_out_layers_b || model.dense_3_out_layers;
    if (cparams.embeddings && (pooling_type != LLAMA_POOLING_TYPE_NONE || has_dense)) {
        res->t_logits = nullptr;
    }

    // the models declare t_logits without expanding it, so the LM head is computed only when it is expanded here
    if (res->t_logits != nullptr) {
        ggml_build_forward_expand(gf, res->t_logits);
    }
}

void llm_graph_context::build_layer_inp_dev() const {
    if (!cparams.embeddings_layer_inp_dev || layer_inp_dev == nullptr) {
        return;
    }

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    // row layout: [layer_0 | layer_1 | ...] in ascending layer id order
    int64_t col = 0;
    for (size_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }

        ggml_tensor * src = res->t_layer_inp[il];
        GGML_ASSERT(src != nullptr && "layer input tensor is null");
        GGML_ASSERT(src->ne[0] == n_embd);

        ggml_tensor * dst = ggml_view_2d(ctx0, layer_inp_dev, n_embd, layer_inp_dev->ne[1], layer_inp_dev->nb[1], col*n_embd*ggml_element_size(layer_inp_dev));
        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, dst, ggml_reshape_2d(ctx0, src, n_embd, n_tokens), inp->idxs));
        col++;
    }
    GGML_ASSERT(col*n_embd == layer_inp_dev->ne[0]);

    res->add_input(std::move(inp));
}

void llm_graph_context::build_h_nextn_dev() const {
    ggml_tensor * src = res->t_h_nextn;
    if (h_nextn_dev == nullptr || src == nullptr) {
        return;
    }

    // the device buffer is only enabled for the unmasked extraction, which has a row per batch token
    GGML_ASSERT(src->ne[0] == h_nextn_dev->ne[0] && ggml_nrows(src) == n_tokens);

    auto inp = std::make_unique<llm_graph_input_batch_idxs>();

    inp->idxs = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp->idxs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, h_nextn_dev, ggml_reshape_2d(ctx0, src, src->ne[0], n_tokens), inp->idxs));

    res->add_input(std::move(inp));
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    std::array<ggml_tensor *, 2> outs;
    outs[0] = res->t_logits;

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    auto * inp_sampling_ptr = inp_sampling.get();
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, std::vector<uint32_t>> sampling_rows;
    uint32_t n_rows = 0;
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        if (ubatch.output[i]) {
            sampling_rows[ubatch.seq_id[i][0]].push_back(n_rows++);
        }
    }

    res->t_sampled.resize(n_rows, nullptr);
    res->t_sampled_probs.resize(n_rows, nullptr);
    res->t_sampled_logits.resize(n_rows, nullptr);
    res->t_candidates.resize(n_rows, nullptr);

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // Batched 2D GPU sampling fast path (100% backend-agnostic: CUDA, KILN, Vulkan, Metal, CPU):
    //   1. Pure greedy across 1..N sequences -> 1 batched 2D ggml_argmax (zero ggml_pad copy)
    //   2. Top-K prefilter (1 <= k_i <= 256, no pre-top-k mutators) -> 1 batched 2D ggml_top_k +
    //      1 batched 2D ggml_get_rows, transferring 2 * K_max * n_rows * 4 B contiguously and
    //      finishing post-top-k sampling (top_k(k_i), typical, top_p, min_p, temp, dist) on CPU.
    //   3. Mixed pure greedy + top-K sequences -> 2D argmax + 2D top_k + 2D get_rows (3 ops total).
    uint32_t n_covered_rows = 0;
    bool     all_2d_ok      = !samplers.empty();
    bool     any_greedy_2d  = false;
    bool     any_topk_2d    = false;
    bool     all_topk_only  = true;
    int32_t  k_max          = 0;

    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it != sampling_rows.end()) {
            n_covered_rows += (uint32_t) it->second.size();
        }
        if (!all_2d_ok) {
            continue;
        }
        if (llama_sampler_chain_is_pure_greedy_2d(sampler)) {
            any_greedy_2d = true;
            all_topk_only = false;
        } else {
            const int32_t k = llama_sampler_chain_topk_2d_k(sampler);
            if (k >= 1 && k <= 256) {
                any_topk_2d = true;
                k_max = std::max(k_max, k);
                if (!llama_sampler_chain_is_topk_only_2d(sampler)) {
                    all_topk_only = false;
                }
            } else {
                all_2d_ok = false;
            }
        }
    }

    // For a single-sequence, single-row chain with post-top-k stages (e.g. [top_k, greedy] or
    // [top_k, dist]), keep the 1D full-backend chain so single-seq callers reading
    // llama_get_sampled_token_ith() directly retain full GPU sampling.
    const bool use_batched_2d =
        all_2d_ok &&
        (any_greedy_2d || any_topk_2d) &&
        (!any_topk_2d || samplers.size() > 1 || n_rows > 1 || all_topk_only);

    const bool logits_2d_valid =
        n_rows > 0 &&
        res->t_logits->ne[0] > 0 &&
        res->t_logits->ne[1] == (int64_t) n_rows &&
        res->t_logits->ne[2] == 1 &&
        res->t_logits->ne[3] == 1 &&
        ggml_is_contiguous(res->t_logits);

    if (use_batched_2d && n_covered_rows == n_rows && logits_2d_valid) {
        inp_sampling_ptr->mode_2d = llm_graph_input_sampling::MODE_2D_ACTIVE;

        if (any_greedy_2d) {
            ggml_tensor * argmax_all = ggml_argmax(ctx0, res->t_logits);
            ggml_set_name(argmax_all, "greedy_argmax_2d");
            ggml_build_forward_expand(gf, argmax_all);
            res->t_sampled_2d = argmax_all;
            res->t_sampling_all.push_back(argmax_all);
        }

        if (any_topk_2d) {
            const int32_t k_eff = std::min<int32_t>(k_max, (int32_t) res->t_logits->ne[0]);
            ggml_tensor * topk_ids = ggml_top_k(ctx0, res->t_logits, k_eff);
            ggml_set_name(topk_ids, "topk_ids_2d");

            ggml_tensor * logits_3d = ggml_reshape_3d(ctx0, res->t_logits, 1, res->t_logits->ne[0], n_rows);
            ggml_tensor * topk_logits_3d = ggml_get_rows(ctx0, logits_3d, topk_ids);
            ggml_set_name(topk_logits_3d, "topk_logits_2d");

            ggml_build_forward_expand(gf, topk_ids);
            ggml_build_forward_expand(gf, topk_logits_3d);

            res->t_candidates_2d     = topk_ids;
            res->t_sampled_logits_2d = topk_logits_3d;
            res->t_sampling_all.push_back(topk_ids);
            res->t_sampling_all.push_back(topk_logits_3d);

            for (const auto & [seq_id, sampler] : samplers) {
                if (llama_sampler_chain_topk_2d_k(sampler) > 0) {
                    llama_sampler_chain_set_topk_2d_prefilter(sampler, true);
                }
            }
        }

        return;
    }

    if (use_batched_2d && n_covered_rows == 0) {
        inp_sampling_ptr->mode_2d = llm_graph_input_sampling::MODE_2D_EMPTY;
        return;
    }

    inp_sampling_ptr->mode_2d = llm_graph_input_sampling::MODE_STANDARD;
    for (const auto & [seq_id, sampler] : samplers) {
        if (llama_sampler_chain_topk_2d_k(sampler) > 0) {
            llama_sampler_chain_set_topk_2d_prefilter(sampler, false);
        }
    }

    // the padding row gives the chains without a row of the ubatch a valid input, even with no output at all
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & entry : samplers) {
        if (entry.second->iface->backend_reset) {
            entry.second->iface->backend_reset(entry.second);
        }
    }

    static const std::vector<uint32_t> no_rows;

    // every sampler builds n_outputs_max_per_seq chains, like the reserve, so the graph keeps its topology
    // whatever rows the ubatch outputs: a chain without a row works on the first row and is not selected
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        const auto & rows = it != sampling_rows.end() ? it->second : no_rows;

        for (uint32_t i = 0; i < cparams.n_outputs_max_per_seq; ++i) {
            const bool     active = i < rows.size();
            const uint32_t row    = active ? rows[i] : 0;
            const int      i_out  = active ? 1       : 0;

            ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row * logits_t->nb[1]);
            ggml_format_name(logits_seq, "logits_seq_%d_%u", seq_id, i);

            struct llama_sampler_data data = {
                /*.logits       =*/ logits_seq,
                /*.probs        =*/ nullptr,
                /*.sampled      =*/ nullptr,
                /*.candidates   =*/ nullptr,
            };

            assert(sampler->iface->backend_apply);
            sampler->iface->backend_apply(sampler, ctx0, gf, &data);

            if (data.sampled     != nullptr) { res->t_sampling_all.push_back(data.sampled);     }
            if (data.probs       != nullptr) { res->t_sampling_all.push_back(data.probs);       }
            if (data.logits      != nullptr) { res->t_sampling_all.push_back(data.logits);      }
            if (data.candidates  != nullptr) { res->t_sampling_all.push_back(data.candidates);  }

            if (data.sampled != nullptr) {
                if (active) {
                    res->t_sampled[row] = data.sampled;
                }
                outs[1] = data.sampled;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.probs != nullptr) {
                if (active) {
                    res->t_sampled_probs[row] = data.probs;
                }
                outs[1] = data.probs;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.logits != nullptr) {
                if (active) {
                    res->t_sampled_logits[row] = data.logits;
                }
                outs[1] = data.logits;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }

            if (data.candidates != nullptr) {
                if (active) {
                    res->t_candidates[row] = data.candidates;
                }
                outs[1] = data.candidates;
                ggml_build_forward_select(gf, outs.data(), outs.size(), i_out);
            }
        }
    }

    // TODO: Call backend_accept after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = sampling_rows.find(seq_id);
        if (it == sampling_rows.end()) {
            continue;
        }

        for (uint32_t row : it->second) {
            ggml_tensor * selected_token = res->t_sampled[row];
            if (selected_token != nullptr && sampler->iface->backend_accept) {
                sampler->iface->backend_accept(sampler, ctx0, gf, selected_token);
            }
        }
    }
    */
}

int32_t llama_relative_position_bucket(llama_pos x, llama_pos y, uint64_t n_buckets, bool bidirectional) {
    // TODO move to hparams if a T5 variant appears that uses a different value
    const int64_t max_distance = 128;

    if (bidirectional) {
        n_buckets >>= 1;
    }

    const int64_t max_exact = n_buckets >> 1;

    int32_t relative_position = x - y;
    int32_t relative_bucket = 0;

    if (bidirectional) {
        relative_bucket += (relative_position > 0) * n_buckets;
        relative_position = std::abs(relative_position);
    } else {
        relative_position = -std::min<int32_t>(relative_position, 0);
    }

    int32_t relative_position_if_large = floorf(max_exact + logf(1.0 * relative_position / max_exact) * (n_buckets - max_exact) / log(1.0 * max_distance / max_exact));
    relative_position_if_large = std::min<int32_t>(relative_position_if_large, n_buckets - 1);
    relative_bucket += (relative_position < max_exact ? relative_position : relative_position_if_large);

    return relative_bucket;
}
