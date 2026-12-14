#pragma once

// Native Sparse Attention (NSA, DeepSeek 2025) and Mixture of Block Attention (MoBA, Moonshot 2025):
//
// 1. NSA (`llama_nsa_forward`): 3-branch differentiable ggml sparse attention graph:
//      - Branch 1 (Coarse Compressed): pools KV blocks of size `l_cmp` with stride `d_cmp`
//        via differentiable linear pooling (and optional learned W_k_cmp / W_v_cmp projections)
//        and computes causal global attention over the compressed tokens.
//      - Branch 2 (Fine-Grained Top-K Block Selection): scores selection blocks of size `l_slc`
//        using Branch-1 compressed importance scores (or MoBA centroids), selects top-`k_blk`
//        causal blocks per query (always including the current causal block), and runs exact
//        causal attention on the selected blocks.
//      - Branch 3 (Local Sliding Window): exact causal attention over the recent window `w_loc`.
//      - Learned Per-Head Sigmoid Gating:
//          O = sigmoid(g_cmp) * O_cmp + sigmoid(g_slc) * O_slc + sigmoid(g_win) * O_win
//        100% differentiable via ggml autodiff into Q, K, V, and branch gates g_cmp, g_slc, g_win.
//
// 2. MoBA (`llama_moba_forward` & `llama_moba_forward_sparse_cpu`):
//      - Parameter-less top-k causal block routing via mean-pooled key centroids K_bar_b = mean(K[b])
//        (always including the query's current causal block).
//      - Seamless exact equivalence to full causal SDPA when `top_k >= n_blocks`.
//      - True O(T * top_k * block_size * d_head) block-sparse CPU evaluator skipping unselected blocks.
//
// Tensor layout conventions (matching ggml attention):
//   Q: [d_head, T, n_head,    batch] (F32, contiguous)
//   K: [d_head, T, n_head_kv, batch] (F32, contiguous, n_head % n_head_kv == 0)
//   V: [d_head, T, n_head_kv, batch] (F32, contiguous)
//   O: [d_head, T, n_head,    batch] (F32)

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

// =================================================================================================
// Common helpers & dense causal SDPA reference
// =================================================================================================

namespace llama_nsa_detail {

inline size_t idx4(int64_t i0, int64_t i1, int64_t i2, int64_t i3,
                   int64_t ne0, int64_t ne1, int64_t ne2) {
    return (size_t) ((((i3 * ne2 + i2) * ne1 + i1) * ne0) + i0);
}

inline float dot_f32(const float * a, const float * b, int64_t n) {
    float acc = 0.0f;
    for (int64_t i = 0; i < n; ++i) {
        acc += a[i] * b[i];
    }
    return acc;
}

inline ggml_tensor * reshape_head_gate_4d(ggml_context * ctx, ggml_tensor * g, int64_t n_head) {
    if (!g) {
        throw std::invalid_argument("llama_nsa_forward: null gate tensor");
    }
    if (g->ne[0] == 1 && g->ne[1] == 1 && g->ne[2] == n_head && g->ne[3] == 1) {
        return g;
    }
    if (ggml_nelements(g) != n_head) {
        throw std::invalid_argument("llama_nsa_forward: gate tensor must have exactly n_head elements");
    }
    return ggml_reshape_4d(ctx, g, 1, 1, n_head, 1);
}

} // namespace llama_nsa_detail

// Exact dense causal SDPA on CPU for reference / equivalence verification.
// Q: [d_head, T, n_head, batch], K/V: [d_head, T, n_head_kv, batch].
inline std::vector<float> llama_sdpa_causal_reference_cpu(
        const float * Q,
        const float * K,
        const float * V,
        int64_t d_head,
        int64_t T,
        int64_t n_head,
        int64_t n_head_kv,
        int64_t batch,
        float   scale = 0.0f) {
    if (!Q || !K || !V || d_head <= 0 || T <= 0 || n_head <= 0 || n_head_kv <= 0 || batch <= 0 || (n_head % n_head_kv != 0)) {
        throw std::invalid_argument("llama_sdpa_causal_reference_cpu: invalid dimensions or null pointers");
    }
    const float sc = (scale > 0.0f) ? scale : (1.0f / std::sqrt((float) d_head));
    const int64_t gqa = n_head / n_head_kv;

    std::vector<float> out((size_t) (d_head * T * n_head * batch), 0.0f);
    std::vector<float> scores((size_t) T, 0.0f);

    for (int64_t ib = 0; ib < batch; ++ib) {
        for (int64_t ih = 0; ih < n_head; ++ih) {
            const int64_t ih_kv = ih / gqa;
            for (int64_t q = 0; q < T; ++q) {
                const float * q_ptr = Q + llama_nsa_detail::idx4(0, q, ih, ib, d_head, T, n_head);
                float max_s = -std::numeric_limits<float>::infinity();
                for (int64_t k = 0; k <= q; ++k) {
                    const float * k_ptr = K + llama_nsa_detail::idx4(0, k, ih_kv, ib, d_head, T, n_head_kv);
                    const float s = llama_nsa_detail::dot_f32(q_ptr, k_ptr, d_head) * sc;
                    scores[(size_t) k] = s;
                    if (s > max_s) {
                        max_s = s;
                    }
                }
                float sum_e = 0.0f;
                for (int64_t k = 0; k <= q; ++k) {
                    const float e = std::exp(scores[(size_t) k] - max_s);
                    scores[(size_t) k] = e;
                    sum_e += e;
                }
                const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                float * o_ptr = out.data() + llama_nsa_detail::idx4(0, q, ih, ib, d_head, T, n_head);
                for (int64_t d = 0; d < d_head; ++d) {
                    o_ptr[d] = 0.0f;
                }
                for (int64_t k = 0; k <= q; ++k) {
                    const float w = scores[(size_t) k] * inv_sum;
                    const float * v_ptr = V + llama_nsa_detail::idx4(0, k, ih_kv, ib, d_head, T, n_head_kv);
                    for (int64_t d = 0; d < d_head; ++d) {
                        o_ptr[d] += w * v_ptr[d];
                    }
                }
            }
        }
    }

    return out;
}

// =================================================================================================
// MoBA: Mixture of Block Attention (Moonshot AI 2025)
// =================================================================================================

struct llama_moba_params {
    int32_t block_size = 16;
    int32_t top_k      = 4;     // number of causal blocks per query (always includes current block)
    float   scale      = 0.0f;  // 0.0f -> 1 / sqrt(d_head)
};

struct llama_moba_routing {
    std::vector<float>   mask;               // [T, T, n_head, batch] additive causal mask (0.0f / -INF)
    std::vector<int32_t> selected_blocks;    // [max_k_sel, T, n_head, batch] sorted block IDs, -1 padded
    int32_t              max_k_sel          = 0;
    int64_t              n_blocks           = 0;
    int64_t              active_pairs       = 0;
    int64_t              total_causal_pairs = 0;
    double               active_ratio       = 1.0; // active_pairs / total_causal_pairs
};

struct llama_moba_tensors {
    ggml_tensor * out      = nullptr; // [d_head, T, n_head, batch]
    ggml_tensor * mask     = nullptr; // [T, T, n_head, batch]
    int64_t       n_blocks = 0;
};

// Parameter-less MoBA block router:
//   1. Mean-pool keys per block: K_bar[b] = mean(K[t] for t in block b).
//   2. For each query q in block cur_blk = q / block_size:
//      - Always include cur_blk (causal current block).
//      - Score all past blocks b in [0, cur_blk) via dot(Q[q], K_bar[b]) * scale and pick top-(top_k - 1).
//   3. Emit both the sorted selected block list (for sparse O(T*k*B*d) execution) and the exact
//      additive causal mask [T, T, n_head, batch] (for differentiable ggml graph execution).
// When top_k >= n_blocks, every causal block is selected -> exact equivalence to full causal attention.
inline llama_moba_routing llama_moba_route(
        const float * Q,
        const float * K,
        int64_t d_head,
        int64_t T,
        int64_t n_head,
        int64_t n_head_kv,
        int64_t batch,
        const llama_moba_params & params,
        bool build_dense_mask = true) {
    if (!Q || !K || d_head <= 0 || T <= 0 || n_head <= 0 || n_head_kv <= 0 || batch <= 0 || (n_head % n_head_kv != 0)) {
        throw std::invalid_argument("llama_moba_route: invalid dimensions or null pointers");
    }
    const int64_t blk_sz = std::max<int64_t>(1, params.block_size);
    const int64_t n_blk  = (T + blk_sz - 1) / blk_sz;
    const int64_t top_k  = std::max<int64_t>(1, std::min<int64_t>(n_blk, params.top_k));
    const float   sc     = (params.scale > 0.0f) ? params.scale : (1.0f / std::sqrt((float) d_head));
    const int64_t gqa    = n_head / n_head_kv;
    const float   neg_inf = -std::numeric_limits<float>::infinity();

    // 1. Compute mean-pooled key centroids K_bar [d_head, n_blk, n_head_kv, batch]
    std::vector<float> K_bar((size_t) (d_head * n_blk * n_head_kv * batch), 0.0f);
    for (int64_t ib = 0; ib < batch; ++ib) {
        for (int64_t ih_kv = 0; ih_kv < n_head_kv; ++ih_kv) {
            for (int64_t b = 0; b < n_blk; ++b) {
                const int64_t t0  = b * blk_sz;
                const int64_t t1  = std::min<int64_t>(T, t0 + blk_sz);
                const float   inv = 1.0f / (float) (t1 - t0);
                float * dst = K_bar.data() + llama_nsa_detail::idx4(0, b, ih_kv, ib, d_head, n_blk, n_head_kv);
                for (int64_t t = t0; t < t1; ++t) {
                    const float * src = K + llama_nsa_detail::idx4(0, t, ih_kv, ib, d_head, T, n_head_kv);
                    for (int64_t d = 0; d < d_head; ++d) {
                        dst[d] += src[d];
                    }
                }
                for (int64_t d = 0; d < d_head; ++d) {
                    dst[d] *= inv;
                }
            }
        }
    }

    llama_moba_routing res;
    res.n_blocks  = n_blk;
    res.max_k_sel = (int32_t) top_k;
    res.selected_blocks.assign((size_t) (top_k * T * n_head * batch), -1);
    if (build_dense_mask) {
        res.mask.assign((size_t) (T * T * n_head * batch), neg_inf);
    }

    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve((size_t) n_blk);
    std::vector<int32_t> picked;
    picked.reserve((size_t) top_k);

    int64_t active_pairs = 0;
    int64_t causal_pairs = 0;

    for (int64_t ib = 0; ib < batch; ++ib) {
        for (int64_t ih = 0; ih < n_head; ++ih) {
            const int64_t ih_kv = ih / gqa;
            for (int64_t q = 0; q < T; ++q) {
                const int64_t cur_blk = q / blk_sz;
                causal_pairs += (q + 1);

                picked.clear();
                if (cur_blk + 1 <= top_k) {
                    // All causal blocks fit within top_k -> exact full causal attention
                    for (int64_t b = 0; b <= cur_blk; ++b) {
                        picked.push_back((int32_t) b);
                    }
                } else {
                    const float * q_ptr = Q + llama_nsa_detail::idx4(0, q, ih, ib, d_head, T, n_head);
                    cand.clear();
                    for (int64_t b = 0; b < cur_blk; ++b) {
                        const float * kb = K_bar.data() + llama_nsa_detail::idx4(0, b, ih_kv, ib, d_head, n_blk, n_head_kv);
                        const float score = llama_nsa_detail::dot_f32(q_ptr, kb, d_head) * sc;
                        cand.push_back({score, (int32_t) b});
                    }
                    const int64_t need_past = top_k - 1;
                    if (need_past > 0) {
                        std::partial_sort(
                            cand.begin(), cand.begin() + (std::ptrdiff_t) need_past, cand.end(),
                            [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                                if (a.first != b.first) return a.first > b.first;
                                return a.second < b.second;
                            });
                        for (int64_t j = 0; j < need_past; ++j) {
                            picked.push_back(cand[(size_t) j].second);
                        }
                    }
                    // Always include current causal block
                    picked.push_back((int32_t) cur_blk);
                    std::sort(picked.begin(), picked.end());
                }

                int32_t * sel_dst = res.selected_blocks.data() +
                    llama_nsa_detail::idx4(0, q, ih, ib, top_k, T, n_head);
                float * mask_row = build_dense_mask
                    ? (res.mask.data() + llama_nsa_detail::idx4(0, q, ih, ib, T, T, n_head))
                    : nullptr;

                for (size_t j = 0; j < picked.size(); ++j) {
                    const int32_t b = picked[j];
                    sel_dst[j] = b;
                    const int64_t k0 = (int64_t) b * blk_sz;
                    const int64_t k1 = std::min<int64_t>(q + 1, k0 + blk_sz);
                    active_pairs += std::max<int64_t>(0, k1 - k0);
                    if (mask_row) {
                        for (int64_t k = k0; k < k1; ++k) {
                            mask_row[k] = 0.0f;
                        }
                    }
                }
            }
        }
    }

    res.active_pairs       = active_pairs;
    res.total_causal_pairs = causal_pairs;
    res.active_ratio       = (causal_pairs > 0) ? ((double) active_pairs / (double) causal_pairs) : 1.0;
    return res;
}

// Differentiable ggml graph builder for MoBA.
// If `precomputed_mask` is null, allocates `mask` [T, T, n_head, batch] (marked as graph input)
// and auto-populates it when ctx has backing memory (!no_alloc) and Q->data / K->data are set.
inline llama_moba_tensors llama_moba_forward(
        ggml_context * ctx,
        ggml_tensor  * Q,
        ggml_tensor  * K,
        ggml_tensor  * V,
        const llama_moba_params & params,
        ggml_tensor  * precomputed_mask = nullptr) {
    if (!ctx || !Q || !K || !V) {
        throw std::invalid_argument("llama_moba_forward: null context or input tensor");
    }
    const int64_t d_head    = Q->ne[0];
    const int64_t T         = Q->ne[1];
    const int64_t n_head    = Q->ne[2];
    const int64_t batch     = Q->ne[3];
    const int64_t n_head_kv = K->ne[2];

    if (K->ne[0] != d_head || K->ne[1] != T || K->ne[3] != batch ||
        V->ne[0] != d_head || V->ne[1] != T || V->ne[2] != n_head_kv || V->ne[3] != batch ||
        n_head_kv <= 0 || (n_head % n_head_kv != 0)) {
        throw std::invalid_argument("llama_moba_forward: mismatched Q/K/V tensor dimensions");
    }

    const int64_t blk_sz = std::max<int64_t>(1, params.block_size);
    const int64_t n_blk  = (T + blk_sz - 1) / blk_sz;
    const float   sc     = (params.scale > 0.0f) ? params.scale : (1.0f / std::sqrt((float) d_head));

    // If Q/K/V are leaf PARAM tensors without external backing storage yet, mark INPUT as well so
    // ggml_gallocr pre-allocates them before any intermediate tensor can alias their slots.
    auto ensure_leaf_param_input = [](ggml_tensor * t) {
        if (t && t->op == GGML_OP_NONE && (t->flags & GGML_TENSOR_FLAG_PARAM) && !t->data && !t->buffer) {
            ggml_set_input(t);
        }
    };
    ensure_leaf_param_input(Q);
    ensure_leaf_param_input(K);
    ensure_leaf_param_input(V);

    ggml_tensor * mask = precomputed_mask;
    if (!mask) {
        mask = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T, T, n_head, batch);
        ggml_set_input(mask);
        if (!ggml_get_no_alloc(ctx) && Q->data && K->data && mask->data) {
            const llama_moba_routing route = llama_moba_route(
                (const float *) Q->data, (const float *) K->data,
                d_head, T, n_head, n_head_kv, batch, params, /*build_dense_mask=*/true);
            std::memcpy(mask->data, route.mask.data(), route.mask.size() * sizeof(float));
        }
    }

    ggml_tensor * S   = ggml_mul_mat(ctx, K, Q);                      // [T, T, n_head, batch]
    ggml_tensor * P   = ggml_soft_max_ext(ctx, S, mask, sc, 0.0f);    // [T, T, n_head, batch]
    ggml_tensor * V_c = ggml_cont(ctx, V);                            // ensures contiguous grad_V
    ggml_tensor * V_t = ggml_cont(ctx, ggml_transpose(ctx, V_c));     // [T, d_head, n_head_kv, batch]
    ggml_tensor * O   = ggml_mul_mat(ctx, V_t, P);                    // [d_head, T, n_head, batch]

    llama_moba_tensors out;
    out.out      = O;
    out.mask     = mask;
    out.n_blocks = n_blk;
    return out;
}

// True block-sparse CPU MoBA evaluator running in O(T * top_k * block_size * d_head).
// Skips all unselected KV blocks completely; numerically matches masked MoBA and equals
// full causal SDPA when top_k >= n_blocks.
inline std::vector<float> llama_moba_forward_sparse_cpu(
        const float * Q,
        const float * K,
        const float * V,
        int64_t d_head,
        int64_t T,
        int64_t n_head,
        int64_t n_head_kv,
        int64_t batch,
        const llama_moba_params & params,
        llama_moba_routing * routing_out = nullptr) {
    llama_moba_routing route = llama_moba_route(
        Q, K, d_head, T, n_head, n_head_kv, batch, params, /*build_dense_mask=*/false);

    const int64_t blk_sz = std::max<int64_t>(1, params.block_size);
    const int64_t top_k  = route.max_k_sel;
    const float   sc     = (params.scale > 0.0f) ? params.scale : (1.0f / std::sqrt((float) d_head));
    const int64_t gqa    = n_head / n_head_kv;

    std::vector<float> out((size_t) (d_head * T * n_head * batch), 0.0f);
    std::vector<float> scores((size_t) (top_k * blk_sz), 0.0f);
    std::vector<int64_t> key_ids((size_t) (top_k * blk_sz), 0);

    for (int64_t ib = 0; ib < batch; ++ib) {
        for (int64_t ih = 0; ih < n_head; ++ih) {
            const int64_t ih_kv = ih / gqa;
            for (int64_t q = 0; q < T; ++q) {
                const float * q_ptr = Q + llama_nsa_detail::idx4(0, q, ih, ib, d_head, T, n_head);
                const int32_t * sel = route.selected_blocks.data() +
                    llama_nsa_detail::idx4(0, q, ih, ib, top_k, T, n_head);

                int64_t n_active = 0;
                float max_s = -std::numeric_limits<float>::infinity();
                for (int64_t j = 0; j < top_k; ++j) {
                    const int32_t b = sel[j];
                    if (b < 0) {
                        break;
                    }
                    const int64_t k0 = (int64_t) b * blk_sz;
                    const int64_t k1 = std::min<int64_t>(q + 1, k0 + blk_sz);
                    for (int64_t k = k0; k < k1; ++k) {
                        const float * k_ptr = K + llama_nsa_detail::idx4(0, k, ih_kv, ib, d_head, T, n_head_kv);
                        const float s = llama_nsa_detail::dot_f32(q_ptr, k_ptr, d_head) * sc;
                        scores[(size_t) n_active]  = s;
                        key_ids[(size_t) n_active] = k;
                        if (s > max_s) {
                            max_s = s;
                        }
                        ++n_active;
                    }
                }

                float sum_e = 0.0f;
                for (int64_t m = 0; m < n_active; ++m) {
                    const float e = std::exp(scores[(size_t) m] - max_s);
                    scores[(size_t) m] = e;
                    sum_e += e;
                }
                const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                float * o_ptr = out.data() + llama_nsa_detail::idx4(0, q, ih, ib, d_head, T, n_head);
                for (int64_t d = 0; d < d_head; ++d) {
                    o_ptr[d] = 0.0f;
                }
                for (int64_t m = 0; m < n_active; ++m) {
                    const float w = scores[(size_t) m] * inv_sum;
                    const float * v_ptr = V + llama_nsa_detail::idx4(0, key_ids[(size_t) m], ih_kv, ib, d_head, T, n_head_kv);
                    for (int64_t d = 0; d < d_head; ++d) {
                        o_ptr[d] += w * v_ptr[d];
                    }
                }
            }
        }
    }

    if (routing_out) {
        *routing_out = std::move(route);
    }
    return out;
}

// =================================================================================================
// NSA: Native Sparse Attention (DeepSeek 2025) — 3-Branch Trainable Sparse Attention
// =================================================================================================

struct llama_nsa_params {
    int32_t l_cmp = 8;               // Branch 1: compression block length
    int32_t d_cmp = 4;               // Branch 1: compression block stride (d_cmp <= l_cmp)
    int32_t l_slc = 8;               // Branch 2: fine-grained selection block length
    int32_t k_blk = 4;               // Branch 2: top-k causal blocks per query (includes current block)
    int32_t w_loc = 8;               // Branch 3: local causal sliding window width
    float   scale = 0.0f;            // 0.0f -> 1 / sqrt(d_head)
    bool    use_cmp_importance = true; // true: NSA Branch-1 importance -> Branch-2; false: MoBA centroids
};

struct llama_nsa_host_inputs {
    std::vector<float> P_cmp;    // [T, n_cmp] compression pooling matrix
    std::vector<float> mask_cmp; // [n_cmp, T] causal mask for Branch 1
    std::vector<float> mask_slc; // [T, T, n_head, batch] sparse top-k causal mask for Branch 2
    std::vector<float> mask_win; // [T, T] local sliding window causal mask for Branch 3
    int64_t            n_cmp            = 0;
    int64_t            n_slc            = 0;
    double             slc_active_ratio = 1.0;
};

struct llama_nsa_tensors {
    ggml_tensor * out      = nullptr; // [d_head, T, n_head, batch] gated 3-branch output
    ggml_tensor * O_cmp    = nullptr; // Branch 1: coarse compressed attention output
    ggml_tensor * O_slc    = nullptr; // Branch 2: fine-grained top-k block attention output
    ggml_tensor * O_win    = nullptr; // Branch 3: local sliding window attention output
    ggml_tensor * P_cmp    = nullptr; // [T, n_cmp] input
    ggml_tensor * mask_cmp = nullptr; // [n_cmp, T] input
    ggml_tensor * mask_slc = nullptr; // [T, T, n_head, batch] input
    ggml_tensor * mask_win = nullptr; // [T, T] input
    int64_t       n_cmp    = 0;
    int64_t       n_slc    = 0;
};

inline int64_t llama_nsa_num_cmp_blocks(int64_t T, int32_t l_cmp, int32_t d_cmp) {
    const int64_t L = std::max<int64_t>(1, l_cmp);
    const int64_t D = std::max<int64_t>(1, d_cmp);
    if (T <= L) {
        return 1;
    }
    int64_t n = (T - L) / D + 1;
    // Include one tail block if the last compressed block does not reach the final token T
    if ((n - 1) * D + L < T) {
        ++n;
    }
    return n;
}

// Compute all 4 constant host buffers (P_cmp, mask_cmp, mask_slc, mask_win) for NSA.
// When `use_cmp_importance == true`, Branch 2 selection blocks are ranked by aggregated
// Branch-1 compressed attention probabilities (DeepSeek NSA Eq. 8-9); when false, uses
// MoBA mean-pooled key centroid dot products.
inline llama_nsa_host_inputs llama_nsa_prepare_inputs(
        const float * Q,
        const float * K,
        int64_t d_head,
        int64_t T,
        int64_t n_head,
        int64_t n_head_kv,
        int64_t batch,
        const llama_nsa_params & params) {
    if (!Q || !K || d_head <= 0 || T <= 0 || n_head <= 0 || n_head_kv <= 0 || batch <= 0 || (n_head % n_head_kv != 0)) {
        throw std::invalid_argument("llama_nsa_prepare_inputs: invalid dimensions or null pointers");
    }

    const int64_t l_cmp = std::max<int64_t>(1, params.l_cmp);
    const int64_t d_cmp = std::max<int64_t>(1, params.d_cmp);
    const int64_t l_slc = std::max<int64_t>(1, params.l_slc);
    const int64_t w_loc = std::max<int64_t>(1, params.w_loc);
    const int64_t n_cmp = llama_nsa_num_cmp_blocks(T, (int32_t) l_cmp, (int32_t) d_cmp);
    const int64_t n_slc = (T + l_slc - 1) / l_slc;
    const int64_t k_blk = std::max<int64_t>(1, std::min<int64_t>(n_slc, params.k_blk));
    const float   sc    = (params.scale > 0.0f) ? params.scale : (1.0f / std::sqrt((float) d_head));
    const int64_t gqa   = n_head / n_head_kv;
    const float   neg_inf = -std::numeric_limits<float>::infinity();

    llama_nsa_host_inputs hi;
    hi.n_cmp = n_cmp;
    hi.n_slc = n_slc;

    // 1. Compression pooling matrix P_cmp [T, n_cmp + 1]:
    //    - Rows 0..n_cmp-1 have 1/len on [b*d_cmp, min(T, b*d_cmp + l_cmp)).
    //    - Row n_cmp is an all-zero causal sink slot (K_cmp[:, n_cmp] = 0, V_cmp[:, n_cmp] = 0),
    //      used exclusively for early queries q < cmp_end[0] - 1 so softmax stays finite while
    //      emitting exact 0 with zero future-token leakage in forward and backward passes.
    const int64_t n_cmp_slots = n_cmp + 1;
    hi.P_cmp.assign((size_t) (T * n_cmp_slots), 0.0f);
    std::vector<int64_t> cmp_start((size_t) n_cmp, 0);
    std::vector<int64_t> cmp_end((size_t) n_cmp, 0);
    for (int64_t b = 0; b < n_cmp; ++b) {
        const int64_t s = b * d_cmp;
        const int64_t e = std::min<int64_t>(T, s + l_cmp);
        cmp_start[(size_t) b] = s;
        cmp_end[(size_t) b]   = e;
        const float inv_len = 1.0f / (float) std::max<int64_t>(1, e - s);
        for (int64_t t = s; t < e; ++t) {
            hi.P_cmp[(size_t) (b * T + t)] = inv_len;
        }
    }

    // 2. Branch 1 strictly causal compressed mask mask_cmp [n_cmp + 1, T]:
    // Real block b (0 <= b < n_cmp) is visible to query q iff it finishes by q (cmp_end[b] - 1 <= q).
    // When no compressed block has finished yet (q < cmp_end[0] - 1), ONLY the all-zero sink slot
    // b = n_cmp is unmasked so softmax produces [0, ..., 0, 1] -> O_cmp[:, q] = 0 with no future leak.
    hi.mask_cmp.assign((size_t) (n_cmp_slots * T), neg_inf);
    for (int64_t q = 0; q < T; ++q) {
        bool any_real = false;
        for (int64_t b = 0; b < n_cmp; ++b) {
            if (cmp_end[(size_t) b] - 1 <= q) {
                hi.mask_cmp[(size_t) (q * n_cmp_slots + b)] = 0.0f;
                any_real = true;
            }
        }
        if (!any_real) {
            hi.mask_cmp[(size_t) (q * n_cmp_slots + n_cmp)] = 0.0f;
        }
    }

    // 3. Branch 3 local causal sliding window mask mask_win [T, T]:
    // Key k is visible to query q iff k <= q and k > q - w_loc (includes self k == q).
    hi.mask_win.assign((size_t) (T * T), neg_inf);
    for (int64_t q = 0; q < T; ++q) {
        const int64_t k0 = std::max<int64_t>(0, q - w_loc + 1);
        for (int64_t k = k0; k <= q; ++k) {
            hi.mask_win[(size_t) (q * T + k)] = 0.0f;
        }
    }

    // 4. Branch 2 fine-grained top-k block selection mask mask_slc [T, T, n_head, batch]:
    if (!params.use_cmp_importance) {
        llama_moba_params mp;
        mp.block_size = (int32_t) l_slc;
        mp.top_k      = (int32_t) k_blk;
        mp.scale      = sc;
        llama_moba_routing mr = llama_moba_route(
            Q, K, d_head, T, n_head, n_head_kv, batch, mp, /*build_dense_mask=*/true);
        hi.mask_slc         = std::move(mr.mask);
        hi.slc_active_ratio = mr.active_ratio;
        return hi;
    }

    // Compute compressed keys K_cmp [d_head, n_cmp, n_head_kv, batch]
    std::vector<float> K_cmp((size_t) (d_head * n_cmp * n_head_kv * batch), 0.0f);
    for (int64_t ib = 0; ib < batch; ++ib) {
        for (int64_t ih_kv = 0; ih_kv < n_head_kv; ++ih_kv) {
            for (int64_t b = 0; b < n_cmp; ++b) {
                const int64_t s = cmp_start[(size_t) b];
                const int64_t e = cmp_end[(size_t) b];
                const float inv_len = 1.0f / (float) std::max<int64_t>(1, e - s);
                float * dst = K_cmp.data() + llama_nsa_detail::idx4(0, b, ih_kv, ib, d_head, n_cmp, n_head_kv);
                for (int64_t t = s; t < e; ++t) {
                    const float * src = K + llama_nsa_detail::idx4(0, t, ih_kv, ib, d_head, T, n_head_kv);
                    for (int64_t d = 0; d < d_head; ++d) {
                        dst[d] += src[d];
                    }
                }
                for (int64_t d = 0; d < d_head; ++d) {
                    dst[d] *= inv_len;
                }
            }
        }
    }

    // Precompute overlap weights between compressed blocks b and selection blocks j:
    // overlap_w[j * n_cmp + b] = |slc_j intersect cmp_b| / |slc_j|
    std::vector<float> overlap_w((size_t) (n_slc * n_cmp), 0.0f);
    for (int64_t j = 0; j < n_slc; ++j) {
        const int64_t js = j * l_slc;
        const int64_t je = std::min<int64_t>(T, js + l_slc);
        const float inv_slc = 1.0f / (float) std::max<int64_t>(1, je - js);
        for (int64_t b = 0; b < n_cmp; ++b) {
            const int64_t ov = std::max<int64_t>(0, std::min<int64_t>(je, cmp_end[(size_t) b]) - std::max<int64_t>(js, cmp_start[(size_t) b]));
            overlap_w[(size_t) (j * n_cmp + b)] = (float) ov * inv_slc;
        }
    }

    hi.mask_slc.assign((size_t) (T * T * n_head * batch), neg_inf);
    std::vector<float> p_cmp((size_t) n_cmp, 0.0f);
    std::vector<std::pair<float, int32_t>> slc_cand;
    slc_cand.reserve((size_t) n_slc);
    std::vector<int32_t> picked;
    picked.reserve((size_t) k_blk);

    int64_t active_pairs = 0;
    int64_t causal_pairs = 0;

    for (int64_t ib = 0; ib < batch; ++ib) {
        for (int64_t ih = 0; ih < n_head; ++ih) {
            const int64_t ih_kv = ih / gqa;
            for (int64_t q = 0; q < T; ++q) {
                const int64_t cur_blk = q / l_slc;
                causal_pairs += (q + 1);

                // Compute Branch-1 attention probabilities p_cmp[b] over strictly causal real blocks only
                const float * q_ptr = Q + llama_nsa_detail::idx4(0, q, ih, ib, d_head, T, n_head);
                float max_s = -std::numeric_limits<float>::infinity();
                for (int64_t b = 0; b < n_cmp; ++b) {
                    const float m = hi.mask_cmp[(size_t) (q * n_cmp_slots + b)];
                    if (!std::isfinite(m)) {
                        p_cmp[(size_t) b] = neg_inf;
                        continue;
                    }
                    const float * kc = K_cmp.data() + llama_nsa_detail::idx4(0, b, ih_kv, ib, d_head, n_cmp, n_head_kv);
                    const float s = llama_nsa_detail::dot_f32(q_ptr, kc, d_head) * sc + m;
                    p_cmp[(size_t) b] = s;
                    if (s > max_s) {
                        max_s = s;
                    }
                }
                float sum_e = 0.0f;
                for (int64_t b = 0; b < n_cmp; ++b) {
                    if (!std::isfinite(p_cmp[(size_t) b])) {
                        p_cmp[(size_t) b] = 0.0f;
                    } else {
                        const float e = std::exp(p_cmp[(size_t) b] - max_s);
                        p_cmp[(size_t) b] = e;
                        sum_e += e;
                    }
                }
                const float inv_sum = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                for (int64_t b = 0; b < n_cmp; ++b) {
                    p_cmp[(size_t) b] *= inv_sum;
                }

                // Select top k_blk causal selection blocks (always including cur_blk)
                picked.clear();
                if (cur_blk + 1 <= k_blk) {
                    for (int64_t j = 0; j <= cur_blk; ++j) {
                        picked.push_back((int32_t) j);
                    }
                } else {
                    slc_cand.clear();
                    for (int64_t j = 0; j < cur_blk; ++j) {
                        float imp = 0.0f;
                        const float * ov_row = overlap_w.data() + (size_t) (j * n_cmp);
                        for (int64_t b = 0; b < n_cmp; ++b) {
                            imp += ov_row[b] * p_cmp[(size_t) b];
                        }
                        slc_cand.push_back({imp, (int32_t) j});
                    }
                    const int64_t need_past = k_blk - 1;
                    if (need_past > 0) {
                        std::partial_sort(
                            slc_cand.begin(), slc_cand.begin() + (std::ptrdiff_t) need_past, slc_cand.end(),
                            [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                                if (a.first != b.first) return a.first > b.first;
                                return a.second < b.second;
                            });
                        for (int64_t j = 0; j < need_past; ++j) {
                            picked.push_back(slc_cand[(size_t) j].second);
                        }
                    }
                    picked.push_back((int32_t) cur_blk);
                    std::sort(picked.begin(), picked.end());
                }

                float * mask_row = hi.mask_slc.data() + llama_nsa_detail::idx4(0, q, ih, ib, T, T, n_head);
                for (int32_t blk : picked) {
                    const int64_t k0 = (int64_t) blk * l_slc;
                    const int64_t k1 = std::min<int64_t>(q + 1, k0 + l_slc);
                    active_pairs += std::max<int64_t>(0, k1 - k0);
                    for (int64_t k = k0; k < k1; ++k) {
                        mask_row[k] = 0.0f;
                    }
                }
            }
        }
    }

    hi.slc_active_ratio = (causal_pairs > 0) ? ((double) active_pairs / (double) causal_pairs) : 1.0;
    return hi;
}

// Build the 3-branch differentiable Native Sparse Attention (NSA) ggml graph:
//   O = sigmoid(g_cmp) * O_cmp + sigmoid(g_slc) * O_slc + sigmoid(g_win) * O_win
// Inputs:
//   Q: [d_head, T, n_head,    batch] (F32)
//   K: [d_head, T, n_head_kv, batch] (F32)
//   V: [d_head, T, n_head_kv, batch] (F32)
//   g_cmp, g_slc, g_win: per-head gate logits ([n_head] or [1, 1, n_head, 1], F32)
//   W_k_cmp, W_v_cmp: optional learned compression projections [d_head, d_head] (F32)
// Note:
//   - If ctx is allocating (!ggml_get_no_alloc(ctx)) and Q->data / K->data are non-null,
//     the constant pooling & mask tensors (P_cmp, mask_cmp, mask_slc, mask_win) are
//     populated automatically.
//   - If ctx uses deferred backend allocation (no_alloc == true, e.g. ggml_gallocr), call
//     `llama_nsa_prepare_inputs(...)` and upload P_cmp, mask_cmp, mask_slc, mask_win
//     with `ggml_backend_tensor_set(...)` after graph allocation.
inline llama_nsa_tensors llama_nsa_forward(
        ggml_context * ctx,
        ggml_tensor  * Q,
        ggml_tensor  * K,
        ggml_tensor  * V,
        ggml_tensor  * g_cmp,
        ggml_tensor  * g_slc,
        ggml_tensor  * g_win,
        const llama_nsa_params & params,
        ggml_tensor  * W_k_cmp = nullptr,
        ggml_tensor  * W_v_cmp = nullptr) {
    if (!ctx || !Q || !K || !V || !g_cmp || !g_slc || !g_win) {
        throw std::invalid_argument("llama_nsa_forward: null context or input tensor");
    }

    const int64_t d_head    = Q->ne[0];
    const int64_t T         = Q->ne[1];
    const int64_t n_head    = Q->ne[2];
    const int64_t batch     = Q->ne[3];
    const int64_t n_head_kv = K->ne[2];

    if (K->ne[0] != d_head || K->ne[1] != T || K->ne[3] != batch ||
        V->ne[0] != d_head || V->ne[1] != T || V->ne[2] != n_head_kv || V->ne[3] != batch ||
        n_head_kv <= 0 || (n_head % n_head_kv != 0)) {
        throw std::invalid_argument("llama_nsa_forward: mismatched Q/K/V tensor dimensions");
    }

    const int64_t l_slc = std::max<int64_t>(1, params.l_slc);
    const int64_t n_cmp = llama_nsa_num_cmp_blocks(T, params.l_cmp, params.d_cmp);
    const int64_t n_slc = (T + l_slc - 1) / l_slc;
    const float   sc    = (params.scale > 0.0f) ? params.scale : (1.0f / std::sqrt((float) d_head));

    // If Q/K/V/gates are leaf PARAM tensors without external backing storage yet, mark INPUT too so
    // ggml_gallocr pre-allocates them before the main loop rather than aliasing freed intermediates.
    auto ensure_leaf_param_input = [](ggml_tensor * t) {
        if (t && t->op == GGML_OP_NONE && (t->flags & GGML_TENSOR_FLAG_PARAM) && !t->data && !t->buffer) {
            ggml_set_input(t);
        }
    };
    ensure_leaf_param_input(Q);
    ensure_leaf_param_input(K);
    ensure_leaf_param_input(V);
    ensure_leaf_param_input(g_cmp);
    ensure_leaf_param_input(g_slc);
    ensure_leaf_param_input(g_win);
    ensure_leaf_param_input(W_k_cmp);
    ensure_leaf_param_input(W_v_cmp);

    const int64_t n_cmp_slots = n_cmp + 1;
    ggml_tensor * P_cmp    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, n_cmp_slots);
    ggml_tensor * mask_cmp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_cmp_slots, T);
    ggml_tensor * mask_slc = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, T, T, n_head, batch);
    ggml_tensor * mask_win = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, T, T);

    ggml_set_input(P_cmp);
    ggml_set_input(mask_cmp);
    ggml_set_input(mask_slc);
    ggml_set_input(mask_win);

    if (!ggml_get_no_alloc(ctx) && Q->data && K->data &&
        P_cmp->data && mask_cmp->data && mask_slc->data && mask_win->data) {
        const llama_nsa_host_inputs hi = llama_nsa_prepare_inputs(
            (const float *) Q->data, (const float *) K->data,
            d_head, T, n_head, n_head_kv, batch, params);
        std::memcpy(P_cmp->data,    hi.P_cmp.data(),    hi.P_cmp.size()    * sizeof(float));
        std::memcpy(mask_cmp->data, hi.mask_cmp.data(), hi.mask_cmp.size() * sizeof(float));
        std::memcpy(mask_slc->data, hi.mask_slc.data(), hi.mask_slc.size() * sizeof(float));
        std::memcpy(mask_win->data, hi.mask_win.data(), hi.mask_win.size() * sizeof(float));
    }

    // Wrap K and V in ggml_cont before transposing so backward always produces contiguous gradients.
    ggml_tensor * K_c = ggml_cont(ctx, K);
    ggml_tensor * V_c = ggml_cont(ctx, V);
    ggml_tensor * K_t = ggml_cont(ctx, ggml_transpose(ctx, K_c)); // [T, d_head, n_head_kv, batch]
    ggml_tensor * V_t = ggml_cont(ctx, ggml_transpose(ctx, V_c)); // [T, d_head, n_head_kv, batch]

    // ---- Branch 1: Coarse Compressed Attention ----
    ggml_tensor * K_cmp_t = ggml_mul_mat(ctx, P_cmp, K_t);                // [n_cmp, d_head, n_head_kv, batch]
    ggml_tensor * K_cmp   = ggml_cont(ctx, ggml_transpose(ctx, K_cmp_t)); // [d_head, n_cmp, n_head_kv, batch]
    if (W_k_cmp) {
        K_cmp = ggml_mul_mat(ctx, W_k_cmp, K_cmp);
    }

    ggml_tensor * V_cmp_t = ggml_mul_mat(ctx, P_cmp, V_t);                // [n_cmp, d_head, n_head_kv, batch]
    if (W_v_cmp) {
        ggml_tensor * V_cmp = ggml_cont(ctx, ggml_transpose(ctx, V_cmp_t));
        V_cmp   = ggml_mul_mat(ctx, W_v_cmp, V_cmp);
        V_cmp_t = ggml_cont(ctx, ggml_transpose(ctx, ggml_cont(ctx, V_cmp)));
    }

    ggml_tensor * S_cmp = ggml_mul_mat(ctx, K_cmp, Q);                         // [n_cmp, T, n_head, batch]
    ggml_tensor * A_cmp = ggml_soft_max_ext(ctx, S_cmp, mask_cmp, sc, 0.0f);   // [n_cmp, T, n_head, batch]
    ggml_tensor * O_cmp = ggml_mul_mat(ctx, V_cmp_t, A_cmp);                   // [d_head, T, n_head, batch]

    // Shared QK^T logits for Branch 2 (Selected Blocks) and Branch 3 (Sliding Window):
    ggml_tensor * S_full = ggml_mul_mat(ctx, K, Q);                            // [T, T, n_head, batch]

    // ---- Branch 2: Fine-Grained Top-K Block Selection Attention ----
    ggml_tensor * A_slc = ggml_soft_max_ext(ctx, S_full, mask_slc, sc, 0.0f);  // [T, T, n_head, batch]
    ggml_tensor * O_slc = ggml_mul_mat(ctx, V_t, A_slc);                       // [d_head, T, n_head, batch]

    // ---- Branch 3: Local Sliding Window Attention ----
    ggml_tensor * A_win = ggml_soft_max_ext(ctx, S_full, mask_win, sc, 0.0f);  // [T, T, n_head, batch]
    ggml_tensor * O_win = ggml_mul_mat(ctx, V_t, A_win);                       // [d_head, T, n_head, batch]

    // ---- Learned Per-Head Sigmoid Gating ----
    ggml_tensor * w_cmp = ggml_sigmoid(ctx, llama_nsa_detail::reshape_head_gate_4d(ctx, g_cmp, n_head));
    ggml_tensor * w_slc = ggml_sigmoid(ctx, llama_nsa_detail::reshape_head_gate_4d(ctx, g_slc, n_head));
    ggml_tensor * w_win = ggml_sigmoid(ctx, llama_nsa_detail::reshape_head_gate_4d(ctx, g_win, n_head));

    ggml_tensor * out = ggml_add(ctx,
        ggml_add(ctx,
            ggml_mul(ctx, O_cmp, w_cmp),
            ggml_mul(ctx, O_slc, w_slc)),
        ggml_mul(ctx, O_win, w_win));

    llama_nsa_tensors res;
    res.out      = out;
    res.O_cmp    = O_cmp;
    res.O_slc    = O_slc;
    res.O_win    = O_win;
    res.P_cmp    = P_cmp;
    res.mask_cmp = mask_cmp;
    res.mask_slc = mask_slc;
    res.mask_win = mask_win;
    res.n_cmp    = n_cmp;
    res.n_slc    = n_slc;
    return res;
}
