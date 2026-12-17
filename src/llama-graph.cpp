#include "llama-graph.h"
#include "llama-dynaexq-gguf.h"
#include "llama-ep.h"
#include <mutex>
#include "ggml-opt.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-cparams.h"
#include "llama-model.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <numeric>
#include <sstream>
#include <unordered_set>

void llm_graph_input_embd::set_input(const llama_ubatch * ubatch) {
    if (ubatch->token) {
        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(tokens, ubatch->token, 0, n_tokens*ggml_element_size(tokens));
    }

    if (ubatch->embd) {
        GGML_ASSERT(n_embd == embd->ne[0]);

        const int64_t n_tokens = ubatch->n_tokens;

        ggml_backend_tensor_set(embd, ubatch->embd, 0, n_tokens*n_embd*ggml_element_size(embd));
    }
}

bool llm_graph_input_embd::can_reuse(const llm_graph_params & params) {
    bool res = true;

    res &= (!params.ubatch.token) || (tokens && tokens->ne[0] == params.ubatch.n_tokens);
    res &= (!params.ubatch.embd)  || (embd   &&   embd->ne[1] == params.ubatch.n_tokens);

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

void llm_graph_input_pos::set_input(const llama_ubatch * ubatch) {
    if (ubatch->pos && pos) {
        const int64_t n_tokens = ubatch->n_tokens;

        if (ubatch->token && n_pos_per_embd == 4) {
            // in case we're using M-RoPE with text tokens, convert the 1D positions to 4D
            // the 3 first dims are the same, and 4th dim is all 0
            std::vector<llama_pos> pos_data(n_tokens*n_pos_per_embd);
            // copy the first dimension
            for (int i = 0; i < n_tokens; ++i) {
                pos_data[               i] = ubatch->pos[i];
                pos_data[    n_tokens + i] = ubatch->pos[i];
                pos_data[2 * n_tokens + i] = ubatch->pos[i];
                pos_data[3 * n_tokens + i] = 0; // 4th dim is 0
            }
            ggml_backend_tensor_set(pos, pos_data.data(), 0, pos_data.size()*ggml_element_size(pos));
        } else if (ubatch->zaya_sf_n_verify > 0 && ubatch->n_seqs == 1 && n_pos_per_embd == 1 &&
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
        } else {
            ggml_backend_tensor_set(pos, ubatch->pos, 0, n_tokens*n_pos_per_embd*ggml_element_size(pos));
        }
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
        for (int i = 0; i < n_tokens; ++i) {
            const float pos = ubatch->pos[i];
            attn_scale_data[i] = std::log(
                std::floor((pos + f_attn_temp_offset) / n_attn_temp_floor_scale) + 1.0
            ) * f_attn_temp_scale + 1.0;
        }

        ggml_backend_tensor_set(attn_scale, attn_scale_data.data(), 0, n_tokens*ggml_element_size(attn_scale));
    }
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

void llm_graph_input_mean::set_input(const llama_ubatch * ubatch) {
    if (cparams.embeddings && cparams.pooling_type == LLAMA_POOLING_TYPE_MEAN) {
        const int64_t n_tokens     = ubatch->n_tokens;
        const int64_t n_seq_tokens = ubatch->n_seq_tokens;
        const int64_t n_seqs_unq   = ubatch->n_seqs_unq;

        GGML_ASSERT(mean);
        GGML_ASSERT(ggml_backend_buffer_is_host(mean->buffer));

        float * data = (float *) mean->data;
        memset(mean->data, 0, n_tokens*n_seqs_unq*ggml_element_size(mean));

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
        memset(cls->data, 0, n_seqs_unq*ggml_element_size(cls));

        std::vector<int> target_pos(n_seqs_unq, -1);
        std::vector<int> target_row(n_seqs_unq, -1);

        const bool last = (
             cparams.pooling_type == LLAMA_POOLING_TYPE_LAST ||
            (cparams.pooling_type == LLAMA_POOLING_TYPE_RANK && arch == LLM_ARCH_QWEN3) // qwen3 reranking & embedding models use last token
        );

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
    GGML_UNUSED(ubatch);

    const int64_t n_rs = mctx->get_n_rs();

    if (s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(s_copy->buffer));
        int32_t * data = (int32_t *) s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->s_copy(i);
        }
    }
}

bool llm_graph_input_rs::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_recurrent_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= s_copy->ne[0] == mctx->get_n_rs();

    res &= s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= s_copy_extra->ne[0] == mctx->get_n_rs() - params.ubatch.n_seqs;

    res &= head == mctx->get_head();
    res &= rs_z == mctx->get_rs_z();

    const bool cur_direct_head = (mctx->get_n_rs() == 1 && params.ubatch.n_seqs == 1 && params.ubatch.n_tokens == 1 &&
                                  mctx->get_rs_z() < 0 && mctx->s_copy(0) == (int32_t) mctx->get_head());
    res &= direct_head == cur_direct_head;

    return res;
}

void llm_graph_input_cross_embd::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (cross_embd && !cross->v_embd.empty()) {
        assert(cross_embd->type == GGML_TYPE_F32);

        ggml_backend_tensor_set(cross_embd, cross->v_embd.data(), 0, ggml_nbytes(cross_embd));
    }
}

static void print_mask(const float * data, int64_t n_tokens, int64_t n_kv, int64_t n_swa, llama_swa_type swa_type) {
    LLAMA_LOG_DEBUG("%s: === Attention mask ===\n", __func__);
    const char * swa_type_str = "unknown";

    switch (swa_type) {
        case LLAMA_SWA_TYPE_NONE:      swa_type_str = "LLAMA_SWA_TYPE_NONE"; break;
        case LLAMA_SWA_TYPE_STANDARD:  swa_type_str = "LLAMA_SWA_TYPE_STANDARD"; break;
        case LLAMA_SWA_TYPE_CHUNKED:   swa_type_str = "LLAMA_SWA_TYPE_CHUNKED"; break;
        case LLAMA_SWA_TYPE_SYMMETRIC: swa_type_str = "LLAMA_SWA_TYPE_SYMMETRIC"; break;
    };

    LLAMA_LOG_DEBUG("%s: n_swa : %d, n_kv: %d, swq_type: %s\n", __func__, (int)n_swa, (int)n_kv, swa_type_str);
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
            float val = data[i * n_kv + j];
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
    // The mask has shape [seq_len, seq_len, 1, 1] and broadcasts across n_batch_attn
    // windows in ne[3]. No seq_id iteration needed since windows are isolated by batch dim.
    if (cparams.n_batch_attn > 1) {
        const int64_t seq_len = ubatch->n_tokens / cparams.n_batch_attn;

        const auto fill_causal = [&](float * data, int n_swa, llama_swa_type swa_type) {
            for (int64_t i1 = 0; i1 < seq_len; ++i1) {
                for (int64_t i0 = 0; i0 < seq_len; ++i0) {
                    if (cparams.causal_attn && i0 > i1) {
                        continue; // future token, keep -inf
                    }
                    if (llama_hparams::is_masked_swa(n_swa, swa_type, (llama_pos)i0, (llama_pos)i1)) {
                        continue;
                    }
                    data[i1 * seq_len + i0] = 0.0f;
                }
            }
        };

        {
            GGML_ASSERT(self_kq_mask);
            GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask->buffer));
            float * data = (float *) self_kq_mask->data;
            std::fill(data, data + seq_len * seq_len, -INFINITY);
            fill_causal(data, 0, LLAMA_SWA_TYPE_NONE);
        }

        if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
            GGML_ASSERT(self_kq_mask_swa);
            GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask_swa->buffer));
            float * data = (float *) self_kq_mask_swa->data;
            std::fill(data, data + seq_len * seq_len, -INFINITY);
            fill_causal(data, hparams.n_swa, hparams.swa_type);
        }
        return;
    }

    const int64_t n_kv     = ubatch->n_tokens;
    const int64_t n_tokens = ubatch->n_tokens;

    const auto fill_mask = [&](float * data, int n_swa, llama_swa_type swa_type) {
        for (int i1 = 0; i1 < n_tokens; ++i1) {
            const llama_seq_id s1 = ubatch->seq_id[i1][0];
            const llama_pos    p1 = ubatch->pos[i1];

            const uint64_t idst = i1*n_kv;

            for (int i0 = 0; i0 < n_tokens; ++i0) {
                const llama_seq_id s0 = ubatch->seq_id[i0][0];
                const llama_pos p0    = ubatch->pos[i0];

                // mask different sequences
                if (s0 != s1) {
                    continue;
                }

                // mask future tokens
                if (cparams.causal_attn && p0 > p1) {
                    continue;
                }

                // apply SWA if any
                if (llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                    continue;
                }

                data[idst + i0] = hparams.use_alibi ? -std::abs(p0 - p1) : 0.0f;
            }
        }
    };

    {
        GGML_ASSERT(self_kq_mask);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask->buffer));

        float * data = (float *) self_kq_mask->data;

        std::fill(data, data + ggml_nelements(self_kq_mask), -INFINITY);

        fill_mask(data, 0, LLAMA_SWA_TYPE_NONE);

        if (debug) {
            print_mask(data, n_tokens, n_kv, 0, LLAMA_SWA_TYPE_NONE);
        }
    }

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        GGML_ASSERT(self_kq_mask_swa);
        GGML_ASSERT(ggml_backend_buffer_is_host(self_kq_mask_swa->buffer));

        float * data = (float *) self_kq_mask_swa->data;

        std::fill(data, data + ggml_nelements(self_kq_mask_swa), -INFINITY);

        fill_mask(data, hparams.n_swa, hparams.swa_type);

        if (debug) {
            print_mask(data, n_tokens, n_kv, hparams.n_swa, hparams.swa_type);
        }
    }
}

void llm_graph_input_attn_kv::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);
    mctx->set_input_v_idxs(self_v_idxs, ubatch);

    mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_kv::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= self_kq_mask->ne[0] == mctx->get_n_kv();
    res &= self_kq_mask->ne[1] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_attn_k::set_input(const llama_ubatch * ubatch) {
    mctx->set_input_k_idxs(self_k_idxs, ubatch);

    mctx->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= self_kq_mask->ne[0] == mctx->get_n_kv();
    res &= self_kq_mask->ne[1] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_attn_kv_iswa::set_input(const llama_ubatch * ubatch) {
    mctx->get_base()->set_input_k_idxs(self_k_idxs, ubatch);
    mctx->get_base()->set_input_v_idxs(self_v_idxs, ubatch);

    mctx->get_base()->set_input_kq_mask(self_kq_mask, ubatch, cparams.causal_attn);

    mctx->get_swa()->set_input_k_idxs(self_k_idxs_swa, ubatch);
    mctx->get_swa()->set_input_v_idxs(self_v_idxs_swa, ubatch);

    mctx->get_swa()->set_input_kq_mask(self_kq_mask_swa, ubatch, cparams.causal_attn);
}

bool llm_graph_input_attn_kv_iswa::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_kv_cache_iswa_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
  //res &= self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= self_kq_mask->ne[0] == mctx->get_base()->get_n_kv();
    res &= self_kq_mask->ne[1] == params.ubatch.n_tokens;

    res &= self_kq_mask_swa->ne[0] == mctx->get_swa()->get_n_kv();
    res &= self_kq_mask_swa->ne[1] == params.ubatch.n_tokens;

    return res;
}

void llm_graph_input_attn_cross::set_input(const llama_ubatch * ubatch) {
    GGML_ASSERT(cross_kq_mask);

    const int64_t n_enc    = cross_kq_mask->ne[0];
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(ggml_backend_buffer_is_host(cross_kq_mask->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    float * data = (float *) cross_kq_mask->data;

    for (int i = 0; i < n_tokens; ++i) {
        for (int j = 0; j < n_enc; ++j) {
            float f = -INFINITY;

            for (int s = 0; s < ubatch->n_seq_id[i]; ++s) {
                const llama_seq_id seq_id = ubatch->seq_id[i][s];

                if (cross->seq_ids_enc[j].find(seq_id) != cross->seq_ids_enc[j].end()) {
                    f = 0.0f;
                }
            }

            data[i*n_enc + j] = f;
        }
    }
}

void llm_graph_input_mem_hybrid::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
    mctx->get_attn()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

    mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;
  //res &= inp_attn->self_v_idxs->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

    res &= inp_attn->self_kq_mask->ne[0] == mctx->get_attn()->get_n_kv();
    res &= inp_attn->self_kq_mask->ne[1] == params.ubatch.n_tokens;

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();

    const auto * mrecr = mctx->get_recr();
    const bool cur_direct_head = (mrecr->get_n_rs() == 1 && params.ubatch.n_seqs == 1 && params.ubatch.n_tokens == 1 &&
                                  mrecr->get_rs_z() < 0 && mrecr->s_copy(0) == (int32_t) mrecr->get_head());
    res &= inp_rs->direct_head == cur_direct_head;

    return res;
}

// TODO: Hybrid input classes are a bit redundant.
// Instead of creating a hybrid input, the graph can simply create 2 separate inputs.
// Refactoring is required in the future.
void llm_graph_input_mem_hybrid_k::set_input(const llama_ubatch * ubatch) {
    mctx->get_attn()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);

    mctx->get_attn()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);

    const int64_t n_rs = mctx->get_recr()->get_n_rs();

    if (inp_rs->s_copy) {
        GGML_ASSERT(ggml_backend_buffer_is_host(inp_rs->s_copy->buffer));
        int32_t * data = (int32_t *) inp_rs->s_copy->data;

        // assuming copy destinations ALWAYS happen ONLY on the cells between head and head+n
        for (uint32_t i = 0; i < n_rs; ++i) {
            data[i] = mctx->get_recr()->s_copy(i);
        }
    }
}

bool llm_graph_input_mem_hybrid_k::can_reuse(const llm_graph_params & params) {
    const auto * mctx = static_cast<const llama_memory_hybrid_context *>(params.mctx);

    this->mctx = mctx;

    bool res = true;

    res &= inp_attn->self_k_idxs->ne[0] == params.ubatch.n_tokens;

    res &= inp_attn->self_kq_mask->ne[0] == mctx->get_attn()->get_n_kv();
    res &= inp_attn->self_kq_mask->ne[1] == params.ubatch.n_tokens;

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();

    const auto * mrecr = mctx->get_recr();
    const bool cur_direct_head = (mrecr->get_n_rs() == 1 && params.ubatch.n_seqs == 1 && params.ubatch.n_tokens == 1 &&
                                  mrecr->get_rs_z() < 0 && mrecr->s_copy(0) == (int32_t) mrecr->get_head());
    res &= inp_rs->direct_head == cur_direct_head;

    return res;
}

void llm_graph_input_mem_hybrid_iswa::set_input(const llama_ubatch * ubatch) {
    const auto * attn_ctx = mctx->get_attn();

    // base tensors may not be allocated if there are no non-SWA attention layers
    if (inp_attn->self_k_idxs && inp_attn->self_k_idxs->buffer) {
        attn_ctx->get_base()->set_input_k_idxs(inp_attn->self_k_idxs, ubatch);
        attn_ctx->get_base()->set_input_v_idxs(inp_attn->self_v_idxs, ubatch);

        attn_ctx->get_base()->set_input_kq_mask(inp_attn->self_kq_mask, ubatch, cparams.causal_attn);
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        attn_ctx->get_swa()->set_input_k_idxs(inp_attn->self_k_idxs_swa, ubatch);
        attn_ctx->get_swa()->set_input_v_idxs(inp_attn->self_v_idxs_swa, ubatch);

        attn_ctx->get_swa()->set_input_kq_mask(inp_attn->self_kq_mask_swa, ubatch, cparams.causal_attn);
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

        res &= inp_attn->self_kq_mask->ne[0] == attn_ctx->get_base()->get_n_kv();
        res &= inp_attn->self_kq_mask->ne[1] == params.ubatch.n_tokens;
    }

    // swa tensors may not be allocated if there are no SWA attention layers
    if (inp_attn->self_k_idxs_swa && inp_attn->self_k_idxs_swa->buffer) {
        res &= inp_attn->self_k_idxs_swa->ne[0] == params.ubatch.n_tokens;
      //res &= inp_attn->self_v_idxs_swa->ne[0] == params.ubatch.n_tokens; // TODO: need to move this to the unified cache and check there

        res &= inp_attn->self_kq_mask_swa->ne[0] == attn_ctx->get_swa()->get_n_kv();
        res &= inp_attn->self_kq_mask_swa->ne[1] == params.ubatch.n_tokens;
    }

    res &= inp_rs->s_copy->ne[0] == mctx->get_recr()->get_n_rs();

    res &= inp_rs->s_copy_main->ne[0]  == params.ubatch.n_seqs;
    res &= inp_rs->s_copy_extra->ne[0] == mctx->get_recr()->get_n_rs() - params.ubatch.n_seqs;

    res &= inp_rs->head == mctx->get_recr()->get_head();
    res &= inp_rs->rs_z == mctx->get_recr()->get_rs_z();

    const auto * mrecr = mctx->get_recr();
    const bool cur_direct_head = (mrecr->get_n_rs() == 1 && params.ubatch.n_seqs == 1 && params.ubatch.n_tokens == 1 &&
                                  mrecr->get_rs_z() < 0 && mrecr->s_copy(0) == (int32_t) mrecr->get_head());
    res &= inp_rs->direct_head == cur_direct_head;

    return res;
}

void llm_graph_input_sampling::set_input(const llama_ubatch * ubatch) {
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
    t_sampled.clear();
    t_sampled_probs.clear();
    t_sampled_logits.clear();
    t_candidates.clear();
    t_moe_topk.clear();
    t_layer_outputs.clear();
    t_dsv4_dump.clear();
    dsv4_act_sim.clear();

    params = {};

    inputs.clear();

    buf_compute_meta.resize(ggml_tensor_overhead()*max_nodes + ggml_graph_overhead_custom(max_nodes, false));

    ggml_init_params params = {
        /*.mem_size   =*/ buf_compute_meta.size(),
        /*.mem_buffer =*/ buf_compute_meta.data(),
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

void llm_graph_result::set_outputs() {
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
    for (auto & [seq_id, t] : t_sampled) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_sampled_probs) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_sampled_logits) {
        if (t != nullptr) {
            ggml_set_output(t);
        }
    }
    for (auto & [seq_id, t] : t_candidates) {
        if (t != nullptr) {
            ggml_set_output(t);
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

void llm_graph_result::set_params(const llm_graph_params & params) {
    this->params = params;
}

//
// llm_graph_context
//

llm_graph_context::llm_graph_context(const llm_graph_params & params) :
    arch             (params.arch),
    hparams          (params.hparams),
    cparams          (params.cparams),
    ubatch           (params.ubatch),
    n_embd           (hparams.n_embd),
    n_layer          (hparams.n_layer),
    n_rot            (hparams.n_rot),
    n_ctx            (cparams.n_ctx),
    n_head           (hparams.n_head()),
    n_head_kv        (hparams.n_head_kv()),
    n_embd_head_k    (hparams.n_embd_head_k),
    n_embd_k_gqa     (hparams.n_embd_k_gqa()),
    n_embd_head_v    (hparams.n_embd_head_v),
    n_embd_v_gqa     (hparams.n_embd_v_gqa()),
    n_expert         (hparams.n_expert),
    n_expert_used    (cparams.warmup ? hparams.n_expert : hparams.n_expert_used),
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
    samplers         (params.samplers),
    cb_func          (params.cb),
    res              (params.res),
    ctx0             (res->get_ctx()),
    gf               (res->get_gf()) {
        res->set_params(params);
        if (params.zero3_base_model) { zero3_base_swap(params.zero3_base_model); }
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

    // PolarQuant: NO graph-level FWHT. Activation rotation is done inside the kernels:
    // - cuBLAS path: dequant produces original values (IFWHT in dequant kernel)
    // - dp4a path: Q8_1 quantize includes FWHT inline
    // This avoids CUDA graph capture issues with dynamic shared memory.

    ggml_tensor * res = nullptr;

    // Fused LoRA: Y = W^T @ X + scale * B^T @ (A^T @ X)
    // MUL_MAT_LORA produces fewer graph nodes (7,346 vs 7,922) and higher tok/s
    // (5,435 vs 4,589 at ctx=512) compared to the decomposed path.
    bool first = true;
    res = nullptr;
    for (const auto & lora : *loras) {
        llama_adapter_lora_weight * lw = lora.first->get_weight(w);
        if (lw == nullptr) { continue; }
        const float adapter_scale = lora.second;
        const float scale = lw->get_scale(lora.first->alpha, adapter_scale);
        ggml_tensor * la = lora_w(lw->a);   // ZeRO stage 3: the gathered factors (one gather per use)
        ggml_tensor * lb = lora_w(lw->b);
        if (first) {
            ggml_tensor * fused = ggml_mul_mat_lora(ctx0, w, cur, la, lb, scale);
            // the fused kernels read F32 factors; a BF16 / F16 adapter (trained with stochastic rounding / a master copy) takes the decomposed mul_mats
            if (la->type == GGML_TYPE_F32 && lb->type == GGML_TYPE_F32 && lora_op_on_device(w, fused)) {
                res = fused;
            } else {   // the same result from ops the device has (the backward of the fused op is built from the same mul_mats)
                res = ggml_mul_mat(ctx0, w, cur);
                res = ggml_add(ctx0, res, ggml_scale(ctx0, ggml_mul_mat(ctx0, lb, ggml_mul_mat(ctx0, la, cur)), scale));
            }
            first = false;
        } else {
            ggml_tensor * ab_cur = ggml_mul_mat(ctx0, lb, ggml_mul_mat(ctx0, la, cur));
            res = lora_add_scaled(ctx0, w, res, ab_cur, scale);
        }
    }
    if (!res) {
        res = ggml_mul_mat(ctx0, w, cur);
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

ggml_tensor * llm_graph_context::build_lora_mm_id(
          ggml_tensor * w,   // ggml_tensor * as
          ggml_tensor * cur, // ggml_tensor * b
          ggml_tensor * ids,
          bool          skip_tucker,
          ggml_tensor * tucker_y_pre) const {
    ggml_tensor * res = nullptr;
    if (tequila && !tequila->empty()) {
        auto it = tequila->find(w);
        if (it != tequila->end()) {
            res = build_tequila_mm_id(it->second, cur, ids);
        }
    }
    if (!res && littlebit && !littlebit->empty()) {
        auto it = littlebit->find(w);
        if (it != littlebit->end()) {
            res = build_littlebit_mm_id(it->second, cur, ids, skip_tucker, tucker_y_pre);
        }
    }
    if (!res) {
        res = ggml_mul_mat_id(ctx0, w, cur, ids);
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(w);
            if (lw == nullptr) {
                continue;
            }

            const float scale = lw->get_scale(lora.first->alpha, lora.second);

            // LoRA A/B are shared across all experts (2D tensors), so expert routing via ids is
            // unnecessary and a plain mul_mat does the work. The base experts are frozen, so the
            // MUL_MAT_ID src0 backward (MUL_MAT_ID_BACK_W) is never built for them, only the src1
            // gradient (tests/test-mul-mat-id-lora.cpp asserts both).
            ggml_tensor * ab_cur = ggml_mul_mat(
                    ctx0, lora_w(lw->b),
                    ggml_mul_mat(ctx0, lora_w(lw->a), cur)
                    );

            // The up / gate input is ONE activation per token ([n_embd, 1, n_tokens]) that every
            // selected expert reads, so the adapter output has ne[1] == 1 while res has
            // ne[1] == n_expert_used: broadcast it to res (ggml_add_scaled needs equal shapes;
            // the repeat has a backward, the gradient sums over the slots).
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

ggml_tensor * llm_graph_context::build_ffn(
         ggml_tensor * cur,
         ggml_tensor * up,
         ggml_tensor * up_b,
         ggml_tensor * up_s,
         ggml_tensor * gate,
         ggml_tensor * gate_b,
         ggml_tensor * gate_s,
         ggml_tensor * down,
         ggml_tensor * down_b,
         ggml_tensor * down_s,
         ggml_tensor * act_scales,
     llm_ffn_op_type   type_op,
   llm_ffn_gate_type   type_gate,
                 int   il) const {
    ggml_tensor * tmp = up ? build_lora_mm(up, cur) : cur;
    cb(tmp, "ffn_up", il);

    if (up_b) {
        tmp = ggml_add(ctx0, tmp, up_b);
        cb(tmp, "ffn_up_b", il);
    }

    if (up_s) {
        tmp = ggml_mul(ctx0, tmp, up_s);
        cb(tmp, "ffn_up_s", il);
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

        if (gate_s) {
            cur = ggml_mul(ctx0, cur, gate_s);
            cb(cur, "ffn_gate_s", il);
        }

    } else {
        cur = tmp;
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate && type_gate == LLM_FFN_PAR) {
                // Step35: HF clamps gate (after SiLU) and up before multiplication
                if (arch == LLM_ARCH_STEP35 && il >= 0) {
                    const float limit = hparams.swiglu_clamp_shexp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                        cb(gate_act, "ffn_silu", il);
                        gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                        cb(gate_act, "ffn_silu_clamped", il);

                        tmp = ggml_clamp(ctx0, tmp, -limit, limit);
                        cb(tmp, "ffn_up_clamped", il);

                        cur = ggml_mul(ctx0, gate_act, tmp);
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
                cur = ggml_relu(ctx0, cur);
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
        case LLM_FFN_GEGLU:
            {
                cur = ggml_geglu(ctx0, cur);
                cb(cur, "ffn_geglu", il);
            } break;
        case LLM_FFN_REGLU:
            {
                cur = ggml_reglu(ctx0, cur);
                cb(cur, "ffn_reglu", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (gate && type_gate == LLM_FFN_PAR) {
        cur = ggml_mul(ctx0, cur, tmp);
        cb(cur, "ffn_gate_par", il);
    }

    if (down) {
        cur = build_lora_mm(down, cur);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
    }

    if (down_b) {
        cb(cur, "ffn_down", il);
    }

    if (down_b) {
        cur = ggml_add(ctx0, cur, down_b);
    }

    if (down_s) {
        cur = ggml_mul(ctx0, cur, down_s);
        cb(cur, "ffn_down_s", il);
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
                bool   scale_w,
               float   w_scale,
         llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in) const {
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
        scale_w,
        w_scale,
        gating_op,
        il,
        probs_in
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
                bool   scale_w,
               float   w_scale,
        llama_expert_gating_func_type gating_op,
                 int   il,
         ggml_tensor * probs_in) const {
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
        default:
            GGML_ABORT("fatal error");
    }
    cb(probs, "ffn_moe_probs", il);

    // add experts selection bias - introduced in DeepSeek V3
    // leave probs unbiased as it's later used to get expert weights
    ggml_tensor * selection_probs = probs;
    if (exp_probs_b != nullptr) {
        selection_probs = ggml_add(ctx0, probs, exp_probs_b);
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

    // select experts
    ggml_tensor * selected_experts = ggml_argsort_top_k(ctx0, selection_probs, n_expert_used); // [n_expert_used, n_tokens]
    cb(selected_experts->src[0], "ffn_moe_argsort", il);
    cb(selected_experts, "ffn_moe_topk", il);

    if (cparams.track_expert_usage) {
        res->t_moe_topk[il] = selected_experts;
    }

    if (arch == LLM_ARCH_GROVEMOE && n_expert != hparams.n_expert) {
        // TODO: Use scalar div instead when/if implemented
        ggml_tensor * f_sel = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
        selected_experts = ggml_cast(ctx0, ggml_scale(ctx0, f_sel, 1.0f / float(hparams.n_group_experts)), GGML_TYPE_I32);
        probs = ggml_reshape_3d(ctx0, probs, 1, hparams.n_expert, n_tokens);
    } else {
        probs = ggml_reshape_3d(ctx0, probs, 1, n_expert, n_tokens);
    }

    ggml_tensor * weights = ggml_get_rows(ctx0, probs, selected_experts); // [1, n_expert_used, n_tokens]
    cb(weights, "ffn_moe_weights", il);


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

        // Avoid division by zero, clamp to smallest number representable by F16
        weights_sum = ggml_clamp(ctx0, weights_sum, 6.103515625e-5, INFINITY);
        cb(weights_sum, "ffn_moe_weights_sum_clamped", il);

        weights = ggml_div(ctx0, weights, weights_sum); // [n_expert_used, n_tokens]
        cb(weights, "ffn_moe_weights_norm", il);

        weights = ggml_reshape_3d(ctx0, weights, 1, n_expert_used, n_tokens);
    }
    if (scale_w) {
        weights = ggml_scale(ctx0, weights, w_scale);
        cb(weights, "ffn_moe_weights_scaled", il);
    }

    //call early so that topk-moe can be used
    ggml_build_forward_expand(gf, weights);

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

    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);

    if (weight_before_ffn) {
        // repeat cur to [n_embd, n_expert_used, n_tokens]
        ggml_tensor * repeated = ggml_repeat_4d(ctx0, cur, n_embd, n_expert_used, n_tokens, 1);
        cur = ggml_mul(ctx0, repeated, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    ggml_tensor * y_tk_up   = nullptr;
    ggml_tensor * y_tk_gate = nullptr;
    build_tucker_gate_up_pre(up_exps, gate_exps, cur, selected_experts, y_tk_up, y_tk_gate);

    ggml_tensor * up = build_lora_mm_id(up_exps, cur, selected_experts, /*skip_tucker=*/false, y_tk_up); // [n_ff, n_expert_used, n_tokens]
    cb(up, "ffn_moe_up", il);

    if (up_exps_b) {
        up = ggml_add_id(ctx0, up, up_exps_b, selected_experts);
        cb(up, "ffn_moe_up_biased", il);
    }

    ggml_tensor * experts = nullptr;
    if (gate_exps) {
        cur = build_lora_mm_id(gate_exps, cur, selected_experts, /*skip_tucker=*/false, y_tk_gate); // [n_ff, n_expert_used, n_tokens]
        cb(cur, "ffn_moe_gate", il);
    } else {
        cur = up;
    }

    if (gate_exps_b) {
        cur = ggml_add_id(ctx0, cur, gate_exps_b, selected_experts);
        cb(cur, "ffn_moe_gate_biased", il);
    }

    switch (type_op) {
        case LLM_FFN_SILU:
            if (gate_exps) {
                // Inkling-2-Loop: Softcapped SwiGLU where sigmoid sees the raw gate,
                // while tanh softcaps bound the linear gate factor and `up`.
                if (arch == LLM_ARCH_INKLING2_LOOP) {
                    const float g_cap_v = hparams.inkling_mlp_gate_softcap;
                    const float u_cap_v = hparams.inkling_mlp_up_softcap;
                    ggml_tensor * g_sig = ggml_sigmoid(ctx0, cur);
                    ggml_tensor * g_cap = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, cur, 1.0f / g_cap_v)), g_cap_v);
                    ggml_tensor * u_cap = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, up,  1.0f / u_cap_v)), u_cap_v);
                    cur = ggml_mul(ctx0, ggml_mul(ctx0, g_cap, g_sig), u_cap);
                    cb(cur, "ffn_moe_swiglu_softcap", il);
                    break;
                }

                // Step35: per-layer clamp for routed experts
                if (arch == LLM_ARCH_STEP35 && il >= 0) {
                    const float limit = hparams.swiglu_clamp_exp[il];
                    constexpr float eps = 1e-6f;
                    if (limit > eps) {
                        ggml_tensor * gate_act = ggml_silu(ctx0, cur);
                        cb(gate_act, "ffn_moe_silu", il);
                        gate_act = ggml_clamp(ctx0, gate_act, -INFINITY, limit);
                        cb(gate_act, "ffn_moe_silu_clamped", il);

                        up = ggml_clamp(ctx0, up, -limit, limit);
                        cb(up, "ffn_moe_up_clamped", il);

                        cur = ggml_mul(ctx0, gate_act, up);
                        cb(cur, "ffn_moe_swiglu_limited", il);
                        break;
                    }
                }

                cur = ggml_swiglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_swiglu", il);
            } else {
                cur = ggml_silu(ctx0, cur);
                cb(cur, "ffn_moe_silu", il);
            } break;
        case LLM_FFN_GELU:
            if (gate_exps) {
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
            if (gate_exps) {
                cur = ggml_reglu_split(ctx0, cur, up);
                cb(cur, "ffn_moe_reglu", il);
            } else {
                cur = ggml_relu(ctx0, cur);
                cb(cur, "ffn_moe_relu", il);
            } break;
        case LLM_FFN_RELU_SQR:
            if (gate_exps) {
                // TODO: add support for gated squared relu
                GGML_ABORT("fatal error: gated squared relu not implemented");
            } else {
                cur = ggml_relu(ctx0, cur);
                cur = ggml_sqr(ctx0, cur);
                cb(cur, "ffn_moe_relu_sqr", il);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    if (y_tk_up || y_tk_gate) {
        ggml_build_forward_expand(gf, cur);
        if (y_tk_up)   { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk_up,   1, 0)); }
        if (y_tk_gate) { ggml_build_forward_expand(gf, ggml_view_1d(ctx0, y_tk_gate, 1, 0)); }
    }

    ggml_tensor * y_tk_down = !weight_before_ffn
        ? build_tucker_down_hoist(down_exps, cur, selected_experts, weights)
        : nullptr;

    experts = build_lora_mm_id(down_exps, cur, selected_experts, /*skip_tucker=*/(y_tk_down != nullptr)); // [n_embd, n_expert_used, n_tokens]
    cb(experts, "ffn_moe_down", il);

    if (down_exps_b) {
        experts = ggml_add_id(ctx0, experts, down_exps_b, selected_experts);
        cb(experts, "ffn_moe_down_biased", il);
    }

    if (!weight_before_ffn) {
        experts = ggml_mul(ctx0, experts, weights);
        cb(cur, "ffn_moe_weighted", il);
    }

    ggml_tensor * cur_experts[LLAMA_MAX_EXPERTS] = { nullptr };

    assert(n_expert_used > 0);

    // order the views before the adds
    for (uint32_t i = 0; i < hparams.n_expert_used; ++i) {
        cur_experts[i] = ggml_view_2d(ctx0, experts, n_embd, n_tokens, experts->nb[2], i*experts->nb[1]);

        ggml_build_forward_expand(gf, cur_experts[i]);
    }

    // aggregate experts
    // note: here we explicitly use hparams.n_expert_used instead of n_expert_used
    //       to avoid potentially a large number of add nodes during warmup
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14753
    ggml_tensor * moe_out = cur_experts[0];

    for (uint32_t i = 1; i < hparams.n_expert_used; ++i) {
        moe_out = ggml_add(ctx0, moe_out, cur_experts[i]);
    }

    if (hparams.n_expert_used == 1) {
        // avoid returning a non-contiguous tensor
        moe_out = ggml_cont(ctx0, moe_out);
    }

    if (y_tk_down) {
        moe_out = ggml_add(ctx0, moe_out, y_tk_down);
    }

    cb(moe_out, "ffn_moe_out", il);

    return moe_out;
}

// input embeddings with optional lora
ggml_tensor * llm_graph_context::build_inp_embd(ggml_tensor * tok_embd) const {
    const int64_t n_embd_inp = hparams.n_embd_inp();
    const int64_t n_embd     = hparams.n_embd;

    assert(n_embd_inp >= n_embd);

    auto inp = std::make_unique<llm_graph_input_embd>(n_embd_inp);

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_tokens);
    cb(inp->tokens, "inp_tokens", -1);
    ggml_set_input(inp->tokens);
    res->t_inp_tokens = inp->tokens;

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd_inp, ubatch.n_tokens);
    cb(inp->embd, "inp_embd", -1);
    ggml_set_input(inp->embd);

    // select one of the 2 inputs, based on the batch contents
    // ref: https://github.com/ggml-org/llama.cpp/pull/18550
    std::array<ggml_tensor *, 2> inps;

    // token embeddings path (ubatch.token != nullptr)
    {
        auto & cur = inps[0];

        cur = ggml_get_rows(ctx0, tok_embd, inp->tokens);

        // apply lora for embedding tokens if needed
        for (const auto & lora : *loras) {
            llama_adapter_lora_weight * lw = lora.first->get_weight(tok_embd);
            if (lw == nullptr) {
                continue;
            }

            const float adapter_scale = lora.second;
            const float scale = lw->get_scale(lora.first->alpha, adapter_scale);

            ggml_tensor * inpL_delta = ggml_mul_mat(
                        ctx0, lora_w(lw->b), // non-transposed lora_b
                        ggml_get_rows(ctx0, lora_w(lw->a), inp->tokens)
                        );

            cur = ggml_add_scaled(ctx0, cur, inpL_delta, scale);
        }

        if (n_embd_inp != n_embd) {
            cur = ggml_pad(ctx0, cur, hparams.n_embd_inp() - n_embd, 0, 0, 0);
        }
    }

    // vector embeddings path (ubatch.embd != nullptr)
    {
        auto & cur = inps[1];

        cur = inp->embd;
    }

    assert(ggml_are_same_shape (inps[0], inps[1]));
    assert(ggml_are_same_stride(inps[0], inps[1]));

    ggml_tensor * cur = ggml_build_forward_select(gf, inps.data(), inps.size(), ubatch.token ? 0 : 1);

    if (n_embd_inp != n_embd) {
        cur = ggml_view_2d(ctx0, cur, n_embd, n_tokens, cur->nb[1], 0);
    }

    res->t_inp_embd = cur;

    // For Granite architecture
    if (hparams.f_embedding_scale != 0.0f) {
        cur = ggml_scale(ctx0, cur, hparams.f_embedding_scale);
    }

    cb(cur, "embd", -1);

    res->add_input(std::move(inp));

    // make sure the produced embeddings are immediately materialized in the ggml graph
    // ref: https://github.com/ggml-org/llama.cpp/pull/18599
    ggml_build_forward_expand(gf, cur);

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos() const {
    auto inp = std::make_unique<llm_graph_input_pos>(hparams.n_pos_per_embd());

    auto & cur = inp->pos;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, (int64_t)n_tokens*hparams.n_pos_per_embd());
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_attn_scale() const {
    auto inp = std::make_unique<llm_graph_input_attn_temp>(hparams.n_attn_temp_floor_scale, hparams.f_attn_temp_scale, hparams.f_attn_temp_offset);

    auto & cur = inp->attn_scale;

    // this need to be 1x1xN for broadcasting
    cur = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, 1, 1, n_tokens);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_out_ids() const {
    // note: when all tokens are output, we could skip this optimization to spare the ggml_get_rows() calls,
    //       but this would make the graph topology depend on the number of output tokens, which can interere with
    //       features that require constant topology such as pipline parallelism
    //       ref: https://github.com/ggml-org/llama.cpp/pull/14275#issuecomment-2987424471
    //
    // For training (n_outputs == n_tokens always), skip the identity GET_ROWS to avoid
    // a backend scheduler copy issue where the I32 indices tensor on CUDA receives
    // uninitialized data despite the host-side tensor being correctly populated.
    // Training doesn't use pipeline parallelism, so topology changes are fine.
    if (n_outputs == n_tokens) {
        return nullptr;
    }

    auto inp = std::make_unique<llm_graph_input_out_ids>(hparams, cparams, n_outputs);

    auto & cur = inp->out_ids;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_outputs);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_mean() const {
    auto inp = std::make_unique<llm_graph_input_mean>(cparams);

    auto & cur = inp->mean;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_tokens, ubatch.n_seqs_unq);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_cls() const {
    auto inp = std::make_unique<llm_graph_input_cls>(cparams, arch);

    auto & cur = inp->cls;

    cur = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ubatch.n_seqs_unq);
    ggml_set_input(cur);

    res->add_input(std::move(inp));

    return cur;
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

    res->add_input(std::move(inp));

    return cur;
}

ggml_tensor * llm_graph_context::build_inp_pos_bucket_enc() const {
    auto inp = std::make_unique<llm_graph_input_pos_bucket>(hparams);

    auto & cur = inp->pos_bucket;

    cur = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, n_tokens, n_tokens);
    ggml_set_input(cur);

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
         ggml_tensor * kq_b,
         ggml_tensor * kq_mask,
         ggml_tensor * sinks,
         ggml_tensor * v_mla,
               float   kq_scale,
                 int   il) const {
    const bool v_trans = v->nb[1] > v->nb[2];

    // split the batch into streams if needed
    const auto n_stream = k->ne[3];

    q = ggml_view_4d(ctx0, q, q->ne[0], q->ne[1], q->ne[2]/n_stream, n_stream, q->nb[1], q->nb[2], q->nb[3]/n_stream, 0);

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
        && kq_b == nullptr
        && sinks == nullptr
        && hparams.f_max_alibi_bias == 0.0f;

    ggml_tensor * cur;

    if (cparams.flash_attn && kq_b == nullptr && !topk_active) {
        GGML_ASSERT(kq_b == nullptr && "Flash attention does not support KQ bias yet");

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

        cur = ggml_flash_attn_ext(ctx0, q, k, v, kq_mask, kq_scale, hparams.f_max_alibi_bias,
                                  hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f);
        cb(cur, LLAMA_TENSOR_NAME_FATTN, il);

        ggml_flash_attn_ext_add_sinks(cur, sinks);
        ggml_flash_attn_ext_set_prec (cur, GGML_PREC_F32);

        if (v_mla) {
#if 0
            // v_mla can be applied as a matrix-vector multiplication with broadcasting across dimension 3 == n_tokens.
            // However, the code is optimized for dimensions 0 and 1 being large, so this is ineffient.
            cur = ggml_reshape_4d(ctx0, cur, v_mla->ne[0], 1, n_head, n_tokens);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
#else
            // It's preferable to do the calculation as a matrix-matrix multiplication with n_tokens in dimension 1.
            // The permutations are noops and only change how the tensor data is interpreted.
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_mul_mat(ctx0, v_mla, cur);
            cb(cur, "fattn_mla", il);
            cur = ggml_permute(ctx0, cur, 0, 2, 1, 3);
            cur = ggml_cont(ctx0, cur); // Needed because ggml_reshape_2d expects contiguous inputs.
#endif
        }

        cur = ggml_reshape_2d(ctx0, cur, cur->ne[0]*cur->ne[1], cur->ne[2]*cur->ne[3]);
    } else {
        // Phase 3 sparse attention: sketch weights available → skip full KQ.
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
            ggml_tensor * kq = ggml_mul_mat(ctx0, k, q);
            cb(kq, "kq", il);

            // note: this op tends to require high floating point range
            ggml_mul_mat_set_prec(kq, GGML_PREC_F32);

            if (arch == LLM_ARCH_GROK) {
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

            if (kq_b) {
                kq = ggml_add(ctx0, kq, kq_b);
                cb(kq, "kq_plus_kq_b", il);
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

            ggml_tensor * kqv = ggml_mul_mat(ctx0, v, kq);
            cb(kqv, "kqv", il);

            // for MLA with the absorption optimization
            if (v_mla) {
                kqv = ggml_mul_mat(ctx0, v_mla, kqv);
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

    // Batch-parallel attention: mask covers one window [seq_len, seq_len] and broadcasts
    // across n_batch_attn windows via ne[3]. Otherwise: full [n_tokens, n_tokens] mask.
    const int64_t mask_dim = (cparams.n_batch_attn > 1)
        ? (n_tokens / cparams.n_batch_attn)
        : n_tokens;

    inp->self_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, mask_dim, mask_dim, 1, 1);
    ggml_set_input(inp->self_kq_mask);

    inp->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask, GGML_TYPE_F16) : inp->self_kq_mask;

    if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
        inp->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, mask_dim, mask_dim, 1, 1);
        ggml_set_input(inp->self_kq_mask_swa);

        inp->self_kq_mask_swa_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask_swa, GGML_TYPE_F16) : inp->self_kq_mask_swa;
    } else {
        inp->self_kq_mask_swa     = nullptr;
        inp->self_kq_mask_swa_cnv = nullptr;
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

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    // [TAG_NO_CACHE_PAD]
    // Batch-parallel attention uses ne[3] as the stream/batch dimension below.
    // For non-batch-parallel, the original TODO about equal_seqs streams still applies.

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    // Batch-parallel attention: reshape K and V to use ne[3] as batch dimension.
    // K, V go from [D, n_head, n_tokens, 1] → [D, n_head, seq_len, n_batch_attn].
    // Q stays at [D, n_head, n_tokens, 1] — build_attn_mha splits it based on k->ne[3].
    // This is a zero-cost view since packed windows are contiguous in memory.
    if (cparams.n_batch_attn > 1) {
        const int64_t n_ba = cparams.n_batch_attn;
        GGML_ASSERT(k->ne[2] % n_ba == 0 && "n_tokens must be divisible by n_batch_attn");
        const int64_t seq_len = k->ne[2] / n_ba;

        k = ggml_view_4d(ctx0, k, k->ne[0], k->ne[1], seq_len, n_ba,
                          k->nb[1], k->nb[2], seq_len * k->nb[2], 0);
        v = ggml_view_4d(ctx0, v, v->ne[0], v->ne[1], seq_len, n_ba,
                          v->nb[1], v->nb[2], seq_len * v->nb[2], 0);
    }

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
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

        const auto n_kv     = mctx_cur->get_n_kv();
        const auto n_tokens = ubatch.n_tokens;
        const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp->self_v_idxs = mctx_cur->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp->self_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp->self_kq_mask);

        inp->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask, GGML_TYPE_F16) : inp->self_kq_mask;
    }

    return inp;
}

llm_graph_input_attn_kv * llm_graph_context::build_attn_inp_kv() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_context *>(mctx);

    auto inp = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur);

    return (llm_graph_input_attn_kv *) res->add_input(std::move(inp));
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
            int       il) const {
    GGML_ASSERT(v_mla == nullptr);

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    ggml_tensor * k_written = nullptr;
    ggml_tensor * v_written = nullptr;
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        // expand each immediately after building it, preserving the original
        // node order (these are deliberately kept adjacent to limit graph splits)
        k_written = mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il);
        ggml_build_forward_expand(gf, k_written);

        v_written = mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il);
        ggml_build_forward_expand(gf, v_written);
    }

    const auto & kq_mask = inp->get_kq_mask();

    // In training, read K/V as a view of the WRITE result rather than of the raw
    // cache tensor. The two are the same memory, but only the former gives the
    // graph an edge from attention back through ggml_set_rows to k_cur/v_cur --
    // without it the K and V projections receive exactly zero gradient and never
    // train. Inference keeps the plain cache view (nullptr), which is unchanged.
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il, cparams.kv_grad_passthrough ? v_written : nullptr);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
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

        const auto n_kv     = mctx_cur->get_n_kv();
        const auto n_tokens = ubatch.n_tokens;
        const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

        inp->self_k_idxs = mctx_cur->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp->self_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp->self_kq_mask);

        inp->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask, GGML_TYPE_F16) : inp->self_kq_mask;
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

    const auto & kq_mask = inp->get_kq_mask();

    // see build_attn(llm_graph_input_attn_kv*): in training the read must be a
    // view of the write, or the K projection gets no gradient. Here V is itself
    // a view of K, so it inherits the same dependency.
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
    ggml_tensor * v = ggml_view_4d(ctx0, k, v_cur->ne[0], k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
    cb(cur, "kqv_out", il);

    if (wo) {
        cur = build_lora_mm(wo, cur);
        if (arch == LLM_ARCH_GLM4 || arch == LLM_ARCH_GLM4_MOE) {
            // GLM4 and GLM4_MOE seem to have numerical issues with half-precision accumulators
            ggml_mul_mat_set_prec(cur, GGML_PREC_F32);
        }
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
    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    ggml_build_forward_expand(gf, q_cur);

    if (k_cur) {
        ggml_build_forward_expand(gf, k_cur);
    }

    if (v_cur) {
        ggml_build_forward_expand(gf, v_cur);
    }

    const auto * mctx_iswa = inp->mctx;

    const bool is_swa = hparams.is_swa(il);

    const auto * mctx_cur = is_swa ? mctx_iswa->get_swa() : mctx_iswa->get_base();

    // optionally store to KV cache
    ggml_tensor * k_written = nullptr;
    ggml_tensor * v_written = nullptr;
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

    if (v_cur) {
        const auto & v_idxs = is_swa ? inp->get_v_idxs_swa() : inp->get_v_idxs();

        v_written = mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il);
        ggml_build_forward_expand(gf, v_written);
    }

    const auto & kq_mask = is_swa ? inp->get_kq_mask_swa() : inp->get_kq_mask();

    // see build_attn(llm_graph_input_attn_kv*): training reads K/V as a view of
    // the write so gradients can reach the projections. k_cur/v_cur are optional
    // here, so fall back to the plain cache view when nothing was written.
    ggml_tensor * q = q_cur;
    ggml_tensor * k = mctx_cur->get_k(ctx0, il, cparams.kv_grad_passthrough ? k_written : nullptr);
    ggml_tensor * v = mctx_cur->get_v(ctx0, il, cparams.kv_grad_passthrough ? v_written : nullptr);

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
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

llm_graph_input_attn_cross * llm_graph_context::build_attn_inp_cross() const {
    auto inp = std::make_unique<llm_graph_input_attn_cross>(cross);

    const int32_t n_enc = !cross->v_embd.empty() ? cross->n_enc : hparams.n_ctx_train;

    inp->cross_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_enc, n_tokens, 1, 1);
    ggml_set_input(inp->cross_kq_mask);

    inp->cross_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->cross_kq_mask, GGML_TYPE_F16) : inp->cross_kq_mask;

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

    const auto & kq_mask = inp->get_kq_mask_cross();

    ggml_tensor * q = q_cur;
    ggml_tensor * k = k_cur;
    ggml_tensor * v = v_cur;

    ggml_tensor * cur = build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il);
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

// TODO: maybe separate the inner implementation into a separate function
//       like with the non-sliding window equivalent
//       once sliding-window hybrid caches are a thing.
llm_graph_input_attn_kv_iswa * llm_graph_context::build_attn_inp_kv_iswa() const {
    const auto * mctx_cur = static_cast<const llama_kv_cache_iswa_context *>(mctx);

    auto inp = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, mctx_cur);

    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    {
        const auto n_kv = mctx_cur->get_base()->get_n_kv();

        inp->self_k_idxs = mctx_cur->get_base()->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp->self_v_idxs = mctx_cur->get_base()->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp->self_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp->self_kq_mask);
        ggml_set_name(inp->self_kq_mask, "self_kq_mask");

        inp->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask, GGML_TYPE_F16) : inp->self_kq_mask;
        ggml_set_name(inp->self_kq_mask_cnv, "self_kq_mask_cnv");
    }

    {
        GGML_ASSERT(hparams.swa_type != LLAMA_SWA_TYPE_NONE && "Use llama_kv_cache for non-SWA");

        const auto n_kv = mctx_cur->get_swa()->get_n_kv();

        inp->self_k_idxs_swa = mctx_cur->get_swa()->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp->self_v_idxs_swa = mctx_cur->get_swa()->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp->self_kq_mask_swa);
        ggml_set_name(inp->self_kq_mask_swa, "self_kq_mask_swa");

        inp->self_kq_mask_swa_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp->self_kq_mask_swa, GGML_TYPE_F16) : inp->self_kq_mask_swa;
        ggml_set_name(inp->self_kq_mask_swa_cnv, "self_kq_mask_swa_cnv");
    }

    return (llm_graph_input_attn_kv_iswa *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        ggml_tensor * s,
        ggml_tensor * state_copy_main,
        ggml_tensor * state_copy_extra,
            int32_t   state_size,
            int32_t   n_seqs,
           uint32_t   n_rs,
           uint32_t   rs_head,
           uint32_t   rs_size,
            int32_t   rs_zero,
        const llm_graph_get_rows_fn & get_state_rows) const {

    ggml_tensor * states = ggml_reshape_2d(ctx0, s, state_size, rs_size);

    // Clear a single state which will then be copied to the other cleared states.
    // Note that this is a no-op when the view is zero-sized.
    ggml_tensor * state_zero = ggml_view_1d(ctx0, states, state_size*(rs_zero >= 0), rs_zero*states->nb[1]*(rs_zero >= 0));
    ggml_build_forward_expand(gf, ggml_scale_inplace(ctx0, state_zero, 0));

    // copy states
    // NOTE: assuming the copy destinations are ALL contained between rs_head and rs_head + n_rs
    // {state_size, rs_size} -> {state_size, n_seqs}
    ggml_tensor * output_states = get_state_rows(ctx0, states, state_copy_main);
    ggml_build_forward_expand(gf, output_states);

    // copy extra states which won't be changed further (between n_seqs and n_rs)
    ggml_tensor * states_extra = ggml_get_rows(ctx0, states, state_copy_extra);
    ggml_build_forward_expand(gf,
        ggml_cpy(ctx0,
            states_extra,
            ggml_view_1d(ctx0, s, state_size*(n_rs - n_seqs), (rs_head + n_seqs)*state_size*ggml_element_size(s))));

    return output_states;
}

static std::unique_ptr<llm_graph_input_rs> build_rs_inp_impl(
           ggml_context * ctx0,
     const llama_ubatch & ubatch,
    const llama_memory_recurrent_context * mctx_cur) {

    auto inp = std::make_unique<llm_graph_input_rs>(mctx_cur);

    const int64_t n_rs   = mctx_cur->get_n_rs();
    const int64_t n_seqs = ubatch.n_seqs;

    inp->s_copy = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_rs);
    ggml_set_input(inp->s_copy);

    inp->s_copy_main  = ggml_view_1d(ctx0, inp->s_copy, n_seqs, 0);
    inp->s_copy_extra = ggml_view_1d(ctx0, inp->s_copy, n_rs - n_seqs, n_seqs * inp->s_copy->nb[0]);

    inp->head = mctx_cur->get_head();
    inp->rs_z = mctx_cur->get_rs_z();
    inp->direct_head = (n_rs == 1 && n_seqs == 1 && ubatch.n_tokens == 1 && inp->rs_z < 0 && mctx_cur->s_copy(0) == (int32_t) inp->head);

    return inp;
}

llm_graph_input_rs * llm_graph_context::build_rs_inp() const {
    const auto * mctx_cur = static_cast<const llama_memory_recurrent_context *>(mctx);

    auto inp = build_rs_inp_impl(ctx0, ubatch, mctx_cur);

    return (llm_graph_input_rs *) res->add_input(std::move(inp));
}

ggml_tensor * llm_graph_context::build_rs(
        llm_graph_input_rs * inp,
        ggml_tensor * s,
            int32_t   state_size,
            int32_t   n_seqs,
        const llm_graph_get_rows_fn & get_state_rows) const {
    const auto * kv_state = inp->mctx;

    return build_rs(s, inp->s_copy_main, inp->s_copy_extra, state_size, n_seqs,
                    kv_state->get_n_rs(), kv_state->get_head(), kv_state->get_size(), kv_state->get_rs_z(),
                    get_state_rows);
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

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_kv_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_k * llm_graph_context::build_inp_mem_hybrid_k() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_context *>(mctx);

    auto inp_rs   = build_rs_inp_impl     (ctx0, ubatch, mctx_cur->get_recr());
    auto inp_attn = build_attn_inp_k_impl(ctx0, ubatch, hparams, cparams, mctx_cur->get_attn());

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_k>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_k *) res->add_input(std::move(inp));
}

llm_graph_input_mem_hybrid_iswa * llm_graph_context::build_inp_mem_hybrid_iswa() const {
    const auto * mctx_cur = static_cast<const llama_memory_hybrid_iswa_context *>(mctx);

    auto inp_rs = build_rs_inp_impl(ctx0, ubatch, mctx_cur->get_recr());

    // build iswa attention input
    const auto * attn_ctx = mctx_cur->get_attn();

    auto inp_attn = std::make_unique<llm_graph_input_attn_kv_iswa>(hparams, cparams, attn_ctx);

    const auto n_stream = cparams.kv_unified ? 1 : ubatch.n_seqs_unq;

    {
        const auto n_kv = attn_ctx->get_base()->get_n_kv();

        inp_attn->self_k_idxs = attn_ctx->get_base()->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp_attn->self_v_idxs = attn_ctx->get_base()->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp_attn->self_kq_mask = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp_attn->self_kq_mask);

        inp_attn->self_kq_mask_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp_attn->self_kq_mask, GGML_TYPE_F16) : inp_attn->self_kq_mask;
    }

    {
        const auto n_kv = attn_ctx->get_swa()->get_n_kv();

        inp_attn->self_k_idxs_swa = attn_ctx->get_swa()->build_input_k_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);
        inp_attn->self_v_idxs_swa = attn_ctx->get_swa()->build_input_v_idxs(ctx0, ubatch, cparams.kv_grad_passthrough);

        inp_attn->self_kq_mask_swa = ggml_new_tensor_4d(ctx0, GGML_TYPE_F32, n_kv, n_tokens/n_stream, 1, n_stream);
        ggml_set_input(inp_attn->self_kq_mask_swa);

        inp_attn->self_kq_mask_swa_cnv = cparams.flash_attn ? ggml_cast(ctx0, inp_attn->self_kq_mask_swa, GGML_TYPE_F16) : inp_attn->self_kq_mask_swa;
    }

    auto inp = std::make_unique<llm_graph_input_mem_hybrid_iswa>(cparams, std::move(inp_attn), std::move(inp_rs), mctx_cur);

    return (llm_graph_input_mem_hybrid_iswa *) res->add_input(std::move(inp));
}

void llm_graph_context::build_dense_out(
    ggml_tensor * dense_2,
    ggml_tensor * dense_3) const {
    if (!cparams.embeddings || !(dense_2 || dense_3)) {
        return;
    }
    ggml_tensor * cur = res->t_embd_pooled != nullptr ? res->t_embd_pooled : res->t_embd;
    GGML_ASSERT(cur != nullptr && "missing t_embd_pooled/t_embd");

    if (dense_2) {
        cur = ggml_mul_mat(ctx0, dense_2, cur);
    }
    if (dense_3) {
        cur = ggml_mul_mat(ctx0, dense_3, cur);
    }
    cb(cur, "result_embd_pooled", -1);
    res->t_embd_pooled = cur;
    ggml_build_forward_expand(gf, cur);
}


void llm_graph_context::build_pooling(
        ggml_tensor * cls,
        ggml_tensor * cls_b,
        ggml_tensor * cls_out,
        ggml_tensor * cls_out_b) const {
    if (!cparams.embeddings) {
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
                ggml_tensor * inp_cls = build_inp_cls();
                cur = ggml_get_rows(ctx0, inp, inp_cls);

                // classification head
                // https://github.com/huggingface/transformers/blob/5af7d41e49bbfc8319f462eb45253dcb3863dfb7/src/transformers/models/roberta/modeling_roberta.py#L1566
                if (cls) {
                    cur = ggml_mul_mat(ctx0, cls, cur);
                    if (cls_b) {
                        cur = ggml_add(ctx0, cur, cls_b);
                    }
                    cur = ggml_tanh(ctx0, cur);
                }

                // some models don't have `cls_out`, for example: https://huggingface.co/jinaai/jina-reranker-v1-tiny-en
                // https://huggingface.co/jinaai/jina-reranker-v1-tiny-en/blob/cb5347e43979c3084a890e3f99491952603ae1b7/modeling_bert.py#L884-L896
                // Single layer classification head (direct projection)
                // https://github.com/huggingface/transformers/blob/f4fc42216cd56ab6b68270bf80d811614d8d59e4/src/transformers/models/bert/modeling_bert.py#L1476
                if (cls_out) {
                    cur = ggml_mul_mat(ctx0, cls_out, cur);
                    if (cls_out_b) {
                        cur = ggml_add(ctx0, cur, cls_out_b);
                    }
                }

                // softmax for qwen3 reranker
                if (arch == LLM_ARCH_QWEN3) {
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

    ggml_build_forward_expand(gf, cur);
}

void llm_graph_context::build_sampling() const {
    if (samplers.empty() || !res->t_logits) {
        return;
    }

    auto inp_sampling = std::make_unique<llm_graph_input_sampling>(samplers);
    res->add_input(std::move(inp_sampling));

    std::map<llama_seq_id, int32_t> seq_to_logit_row;
    int32_t logit_row_idx = 0;

    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (ubatch.output[i]) {
            llama_seq_id seq_id = ubatch.seq_id[i][0];
            seq_to_logit_row[seq_id] = logit_row_idx;
            logit_row_idx++;
        }
    }

    // res->t_logits will contain logits for all tokens that want the logits calculated (logits=1 or output=1)
    GGML_ASSERT(res->t_logits != nullptr && "missing t_logits tensor");

    // add a dummy row of logits
    // this trick makes the graph static, regardless of which samplers are activated
    // this is important in order to minimize graph reallocations
    // TODO: use `ggml_build_forward_select()` when available (https://github.com/ggml-org/llama.cpp/pull/18550)
    ggml_tensor * logits_t = ggml_pad(ctx0, res->t_logits, 0, 1, 0, 0);

    for (const auto & [seq_id, sampler] : samplers) {
        const auto it = seq_to_logit_row.find(seq_id);

        // inactive samplers always work on the first row
        const auto row_idx = seq_to_logit_row.find(seq_id) != seq_to_logit_row.end() ? it->second : 0;

        ggml_tensor * logits_seq = ggml_view_1d(ctx0, logits_t, logits_t->ne[0], row_idx * logits_t->nb[1]);
        ggml_format_name(logits_seq, "logits_seq_%d", seq_id);

        struct llama_sampler_data data = {
            /*.logits      =*/ logits_seq,
            /*.probs       =*/ nullptr,
            /*.sampled     =*/ nullptr,
            /*.candidates  =*/ nullptr,
        };

        assert(sampler->iface->backend_apply);
        sampler->iface->backend_apply(sampler, ctx0, gf, &data);

        if (data.sampled != nullptr) {
            res->t_sampled[seq_id] = data.sampled;
            ggml_build_forward_expand(gf, data.sampled);
        }

        if (data.probs != nullptr) {
            res->t_sampled_probs[seq_id] = data.probs;
            ggml_build_forward_expand(gf, data.probs);
        }

        if (data.logits != nullptr) {
            res->t_sampled_logits[seq_id] = data.logits;
            ggml_build_forward_expand(gf, data.logits);
        }

        if (data.candidates != nullptr) {
            res->t_candidates[seq_id] = data.candidates;
            ggml_build_forward_expand(gf, data.candidates);
        }
    }

    // TODO: Call llama_sampler_accept_ggml after all samplers have been applied.
    /*
    for (const auto & [seq_id, sampler] : samplers) {
        if (auto it = res->t_sampled.find(seq_id); it != res->t_sampled.end()) {
            ggml_tensor * selected_token = it->second;
            if (selected_token != nullptr) {
                llama_sampler_accept_ggml(sampler, ctx0, gf, selected_token);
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
