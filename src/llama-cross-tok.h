#pragma once

// Native C++ Cross-Tokenizer Distillation Bridge:
//   1. Exact Byte-Offset Span Alignment (`llama_xtok_align_spans`):
//        Maps every student position `i` whose UTF-8 prefix end-byte matches a teacher token
//        boundary `j` to exact match `j` (`exact_mask[i] = 1`), and to the nearest-covering
//        teacher step `j_near(i)` (`end_j >= end_i`, clamped to `L_T - 1`) for unaligned subwords.
//   2. Exact-String Vocabulary Bridge (`llama_xtok_build_vocab_bridge` + `llama_xtok_project_topk`):
//        Builds `M: V_T -> V_S U {-1}` matching canonicalized surface pieces across SentencePiece
//        (`▁`), GPT-2/BPE (`Ġ`, `Ċ`, `ĉ`, `č`), and raw UTF-8 strings, then projects cached Top-K
//        teacher probabilities `(ids_T[K], probs_T[K], tail_T)` onto the student vocabulary with
//        duplicate merging and exact tail-mass folding.
//   3. Universal Logit Distillation (`llama_xtok_uld_loss`, arXiv:2402.12030):
//        Differentiable ggml graph builder computing closed-form 1D Wasserstein-1 / L1 distance
//        between sorted Top-K student probabilities (+ tail) and sorted Top-K teacher probabilities
//        (+ tail), giving dense entropy/confidence supervision even on non-boundary-aligned tokens.

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// =================================================================================================
// 1. Exact Byte-Offset Span Alignment
// =================================================================================================

struct llama_byte_span {
    int32_t start = 0; // inclusive UTF-8 byte offset in document
    int32_t end   = 0; // exclusive UTF-8 byte offset in document
};

struct llama_xtok_alignment {
    std::vector<int32_t> teacher_pos; // [L_S]: exact matching j when exact_mask[i]==1, else nearest covering j_near(i)
    std::vector<uint8_t> exact_mask;  // [L_S]: 1 iff student end_i > start_i matches a non-empty teacher end_j == end_i
    int64_t              n_exact    = 0;
    double               exact_frac = 0.0;
};

// Build contiguous UTF-8 byte spans from a sequence of decoded token surface strings.
inline std::vector<llama_byte_span> llama_xtok_spans_from_pieces(
        const std::vector<std::string> & pieces) {
    std::vector<llama_byte_span> spans;
    spans.reserve(pieces.size());
    int32_t cursor = 0;
    for (const std::string & p : pieces) {
        const int32_t len = (int32_t) p.size();
        spans.push_back({ cursor, cursor + len });
        cursor += len;
    }
    return spans;
}

// Align next-token prediction positions between teacher and student encodings of the same UTF-8 text.
// At position `i`, a causal LM has seen bytes up to `end_i = student_spans[i].end` and predicts the
// next token starting at `end_i`. Whenever a non-empty teacher token `j` ends at `end_j == end_i`,
// both models share the exact prefix boundary (`exact_mask[i] = 1`, `teacher_pos[i] = j`).
// For split-subword positions, `teacher_pos[i]` points to the nearest covering teacher step `j_near(i)`
// with `end_j >= end_i` (clamped to `L_T - 1`) so sorted-distribution ULD can still transfer confidence.
inline llama_xtok_alignment llama_xtok_align_spans(
        const std::vector<llama_byte_span> & teacher_spans,
        const std::vector<llama_byte_span> & student_spans) {
    const int64_t L_t = (int64_t) teacher_spans.size();
    const int64_t L_s = (int64_t) student_spans.size();

    llama_xtok_alignment out;
    out.teacher_pos.assign((size_t) L_s, 0);
    out.exact_mask.assign((size_t) L_s, 0);
    if (L_s == 0 || L_t == 0) {
        return out;
    }

    // Map teacher prefix end-byte -> last non-empty teacher index with that end offset.
    std::unordered_map<int32_t, int32_t> end_to_tpos;
    end_to_tpos.reserve((size_t) L_t * 2u);
    for (int64_t j = 0; j < L_t; ++j) {
        if (teacher_spans[(size_t) j].end > teacher_spans[(size_t) j].start) {
            end_to_tpos[teacher_spans[(size_t) j].end] = (int32_t) j;
        }
    }

    int64_t j_cursor = 0;
    int64_t n_exact  = 0;
    for (int64_t i = 0; i < L_s; ++i) {
        const int32_t s_i = student_spans[(size_t) i].start;
        const int32_t e_i = student_spans[(size_t) i].end;
        if (e_i > s_i) {
            auto it = end_to_tpos.find(e_i);
            if (it != end_to_tpos.end()) {
                out.teacher_pos[(size_t) i] = it->second;
                out.exact_mask[(size_t) i]  = 1;
                j_cursor = (int64_t) it->second;
                ++n_exact;
                continue;
            }
        }
        while (j_cursor + 1 < L_t && teacher_spans[(size_t) j_cursor].end < e_i) {
            ++j_cursor;
        }
        out.teacher_pos[(size_t) i] = (int32_t) std::min<int64_t>(j_cursor, L_t - 1);
        out.exact_mask[(size_t) i]  = 0;
    }

    out.n_exact    = n_exact;
    out.exact_frac = (double) n_exact / (double) L_s;
    return out;
}

// =================================================================================================
// 2. Exact-String Vocabulary Bridge & Top-K Probability Projection with Exact Tail-Mass Folding
// =================================================================================================

// Canonicalize a vocabulary piece string across SentencePiece (`▁`), GPT-2/BPE (`Ġ`, `Ċ`, `ĉ`, `č`),
// and raw UTF-8 strings. Returns empty string for empty/unmappable tokens.
inline std::string llama_xtok_normalize_piece(const std::string & raw) {
    if (raw.empty()) {
        return {};
    }
    // Preserve partial UTF-8 replacement markers as tagged raw-byte strings so distinct byte tokens never collide.
    if (raw.find("\xef\xbf\xbd") != std::string::npos) {
        return std::string("__RAW_BYTE__:") + raw;
    }
    std::string out;
    out.reserve(raw.size());
    const size_t n = raw.size();
    for (size_t i = 0; i < n; ) {
        const unsigned char c0 = (unsigned char) raw[i];
        // SentencePiece U+2581 LOWER ONE EIGHTH BLOCK (`▁`): E2 96 81 -> ' '
        if (i + 2 < n && c0 == 0xE2 && (unsigned char) raw[i + 1] == 0x96 && (unsigned char) raw[i + 2] == 0x81) {
            out.push_back(' ');
            i += 3;
            continue;
        }
        // GPT-2/BPE byte-level whitespace encodings:
        //   U+0120 (`Ġ`): C4 A0 -> ' '
        //   U+010A (`Ċ`): C4 8A -> '\n'
        //   U+0109 (`ĉ`): C4 89 -> '\t'
        //   U+010D (`č`): C4 8D -> '\r'
        if (i + 1 < n && c0 == 0xC4) {
            const unsigned char c1 = (unsigned char) raw[i + 1];
            if (c1 == 0xA0) { out.push_back(' ');  i += 2; continue; }
            if (c1 == 0x8A) { out.push_back('\n'); i += 2; continue; }
            if (c1 == 0x89) { out.push_back('\t'); i += 2; continue; }
            if (c1 == 0x8D) { out.push_back('\r'); i += 2; continue; }
        }
        out.push_back(raw[i]);
        ++i;
    }
    return out;
}

struct llama_xtok_vocab_bridge {
    std::vector<int32_t> t2s;          // [V_T]: mapped student ID in [0, V_S) or -1 if unmapped
    int64_t              v_teacher     = 0;
    int64_t              v_student     = 0;
    int64_t              n_matched     = 0;
    double               coverage_frac = 0.0;
};

// Build M: V_T -> V_S U {-1} by matching canonicalized token strings between teacher and student vocabularies.
inline llama_xtok_vocab_bridge llama_xtok_build_vocab_bridge(
        const std::vector<std::string> & teacher_vocab,
        const std::vector<std::string> & student_vocab) {
    llama_xtok_vocab_bridge bridge;
    bridge.v_teacher = (int64_t) teacher_vocab.size();
    bridge.v_student = (int64_t) student_vocab.size();
    bridge.t2s.assign((size_t) bridge.v_teacher, -1);

    std::unordered_map<std::string, int32_t> student_str_to_id;
    student_str_to_id.reserve(student_vocab.size() * 2u);
    for (int64_t sid = 0; sid < bridge.v_student; ++sid) {
        std::string norm = llama_xtok_normalize_piece(student_vocab[(size_t) sid]);
        if (!norm.empty() && student_str_to_id.find(norm) == student_str_to_id.end()) {
            student_str_to_id.emplace(std::move(norm), (int32_t) sid);
        }
    }

    int64_t matched = 0;
    for (int64_t tid = 0; tid < bridge.v_teacher; ++tid) {
        const std::string norm = llama_xtok_normalize_piece(teacher_vocab[(size_t) tid]);
        if (norm.empty()) {
            continue;
        }
        auto it = student_str_to_id.find(norm);
        if (it != student_str_to_id.end()) {
            bridge.t2s[(size_t) tid] = it->second;
            ++matched;
        }
    }

    bridge.n_matched     = matched;
    bridge.coverage_frac = (bridge.v_teacher > 0) ? ((double) matched / (double) bridge.v_teacher) : 0.0;
    return bridge;
}

struct llama_xtok_projected_topk {
    int64_t              n_pos = 0;
    int64_t              k     = 0;
    std::vector<int32_t> student_ids;   // [n_pos, k]: mapped student IDs (>=0); 0 for padded slots
    std::vector<float>   student_probs; // [n_pos, k]: merged probabilities; 0.0f for padded slots
    std::vector<float>   student_logp;  // [n_pos, k]: log(prob) for active slots; -1e9f for padded slots
    std::vector<float>   student_tail;  // [n_pos]: exact tail mass = tail_T + sum_{unmapped} p_T
    std::vector<uint8_t> valid_mask;    // [n_pos]: 1 iff sum(mapped probs) >= min_mapped_mass
};

// Project cached Top-K teacher probabilities `(ids_T[n_pos, K], probs_T[n_pos, K], tail_T_opt[n_pos])`
// onto the student vocabulary using `bridge`.
//   - Multiple teacher IDs mapping to the same student ID have their probabilities summed exactly.
//   - Unmapped teacher tokens (`bridge.t2s[tid] < 0`) have their probability mass folded cleanly
//     into `student_tail`, preserving exact probability conservation when caller rows satisfy
//     `sum_k probs_T[n, k] <= 1.0`:
//       sum_k student_probs[n, k] + student_tail[n] == sum_k probs_T[n, k] + tail_T[n].
//   - If `tail_T_opt == nullptr`, `tail_T[n]` is computed as `max(0, 1 - sum_k probs_T[n, k])`.
inline llama_xtok_projected_topk llama_xtok_project_topk(
        const llama_xtok_vocab_bridge & bridge,
        const int32_t * ids_T,
        const float * probs_T,
        const float * tail_T_opt,
        int64_t n_pos,
        int64_t k,
        float min_mapped_mass = 0.05f) {
    if ((!ids_T || !probs_T) && (n_pos > 0 && k > 0)) {
        throw std::invalid_argument("llama_xtok_project_topk: null input buffer");
    }
    if (n_pos < 0 || k < 0) {
        throw std::invalid_argument("llama_xtok_project_topk: negative dimensions");
    }

    llama_xtok_projected_topk out;
    out.n_pos = n_pos;
    out.k     = k;
    out.student_ids.assign((size_t) (n_pos * k), 0);
    out.student_probs.assign((size_t) (n_pos * k), 0.0f);
    out.student_logp.assign((size_t) (n_pos * k), -1e9f);
    out.student_tail.assign((size_t) n_pos, 1.0f);
    out.valid_mask.assign((size_t) n_pos, 0);

    std::vector<std::pair<int32_t, double>> merged;
    merged.reserve((size_t) k);

    for (int64_t n = 0; n < n_pos; ++n) {
        const int32_t * row_ids = ids_T   + (size_t) (n * k);
        const float   * row_p   = probs_T + (size_t) (n * k);

        merged.clear();
        double sum_t_top     = 0.0;
        double mapped_mass   = 0.0;
        double unmapped_mass = 0.0;

        for (int64_t j = 0; j < k; ++j) {
            const double p = std::max(0.0, (double) row_p[j]);
            sum_t_top += p;
            const int32_t tid = row_ids[j];
            const int32_t sid = (tid >= 0 && tid < bridge.v_teacher) ? bridge.t2s[(size_t) tid] : -1;
            if (sid >= 0 && p > 0.0) {
                bool found = false;
                for (auto & kv : merged) {
                    if (kv.first == sid) {
                        kv.second += p;
                        found = true;
                        break;
                    }
                }
                if (!found) {
                    merged.emplace_back(sid, p);
                }
                mapped_mass += p;
            } else {
                unmapped_mass += p;
            }
        }

        const double base_tail = tail_T_opt
            ? std::max(0.0, (double) tail_T_opt[n])
            : std::max(0.0, 1.0 - sum_t_top);
        const double folded_tail = std::max(0.0, std::min(1.0, base_tail + unmapped_mass));

        // Sort active student slots descending by probability so primary mass occupies leading slots.
        std::sort(merged.begin(), merged.end(), [](const auto & a, const auto & b) {
            if (a.second != b.second) return a.second > b.second;
            return a.first < b.first;
        });

        int32_t * dst_ids   = out.student_ids.data()   + (size_t) (n * k);
        float   * dst_probs = out.student_probs.data() + (size_t) (n * k);
        float   * dst_logp  = out.student_logp.data()  + (size_t) (n * k);
        const int64_t n_keep = std::min<int64_t>((int64_t) merged.size(), k);
        for (int64_t j = 0; j < n_keep; ++j) {
            if (merged[(size_t) j].second > 1e-12) {
                dst_ids[j]   = merged[(size_t) j].first;
                dst_probs[j] = (float) merged[(size_t) j].second;
                dst_logp[j]  = (float) std::log(std::max(merged[(size_t) j].second, 1e-12));
            }
        }
        out.student_tail[(size_t) n] = (float) folded_tail;
        out.valid_mask[(size_t) n]   = (mapped_mass >= (double) min_mapped_mass) ? 1 : 0;
    }

    return out;
}

// Convenience overload accepting log-probabilities `logp_T[n_pos, K]` (tail computed as `1 - sum exp(logp_T)`).
inline llama_xtok_projected_topk llama_xtok_project_topk_logp(
        const llama_xtok_vocab_bridge & bridge,
        const int32_t * ids_T,
        const float * logp_T,
        int64_t n_pos,
        int64_t k,
        float min_mapped_mass = 0.05f) {
    std::vector<float> probs((size_t) (n_pos * k), 0.0f);
    for (int64_t i = 0; i < n_pos * k; ++i) {
        probs[(size_t) i] = (logp_T[i] > -80.0f) ? std::max(0.0f, std::min(1.0f, std::exp(logp_T[i]))) : 0.0f;
    }
    return llama_xtok_project_topk(bridge, ids_T, probs.data(), nullptr, n_pos, k, min_mapped_mass);
}

// =================================================================================================
// 3. Universal Logit Distillation (ULD: Sorted Top-K Wasserstein-1 / L1 Distance in ggml)
// =================================================================================================

struct llama_xtok_uld_targets {
    std::vector<float> sorted_probs; // [n_pos, k] row-major (ggml ne = [k, n_pos]), each row sorted descending
    std::vector<float> tail;         // [n_pos], exact tail mass in [0, 1]
};

// Sort teacher Top-K probabilities descending per position and compute exact tail mass for ULD.
inline llama_xtok_uld_targets llama_xtok_prepare_uld_targets(
        const float * probs_T,
        const float * tail_T_opt,
        int64_t n_pos,
        int64_t k) {
    llama_xtok_uld_targets out;
    out.sorted_probs.assign((size_t) (n_pos * k), 0.0f);
    out.tail.assign((size_t) n_pos, 0.0f);
    for (int64_t n = 0; n < n_pos; ++n) {
        float * dst = out.sorted_probs.data() + (size_t) (n * k);
        double sum = 0.0;
        for (int64_t j = 0; j < k; ++j) {
            const float p = std::max(0.0f, std::min(1.0f, probs_T[(size_t) (n * k + j)]));
            dst[j] = p;
            sum += (double) p;
        }
        std::sort(dst, dst + k, std::greater<float>());
        const double t = tail_T_opt
            ? std::max(0.0, std::min(1.0, (double) tail_T_opt[n]))
            : std::max(0.0, 1.0 - sum);
        out.tail[(size_t) n] = (float) t;
    }
    return out;
}

// Differentiable ggml graph builder for Universal Logit Distillation (ULD, arXiv:2402.12030):
//   Computes the exact 1D Wasserstein-1 / L1 distance between sorted Top-K student probabilities
//   (+ tail) and sorted Top-K teacher probabilities (+ tail):
//     L_ULD(t) = sum_{j=0}^{K-1} |p_S^(j)(t) - p_T^(j)(t)| + |p_S_tail(t) - p_T_tail(t)|
//   Shapes:
//     s_logits:       F32 [V, T]   (student logits; differentiable!)
//     t_sorted_probs: F32 [K_t, T] (teacher Top-K probabilities, sorted descending along dim 0)
//     t_tail:         optional F32 [1, T] or [T] (if nullptr, computed as clamp(1 - sum(t_sorted_probs), 0, 1))
//     row_mask:       optional F32 [1, T] or [T] (if nullptr, uniform mean across all T positions)
//   Returns: scalar F32 [1] differentiable loss tensor.
static inline ggml_tensor * llama_xtok_uld_loss(
        ggml_context * ctx,
        ggml_tensor * s_logits,
        ggml_tensor * t_sorted_probs,
        ggml_tensor * t_tail = nullptr,
        ggml_tensor * row_mask = nullptr,
        float temperature = 1.0f) {
    if (!ctx || !s_logits || !t_sorted_probs) {
        throw std::invalid_argument("llama_xtok_uld_loss: null context or tensor");
    }
    const int64_t V   = s_logits->ne[0];
    const int64_t T   = s_logits->ne[1];
    const int64_t K_t = t_sorted_probs->ne[0];
    if (T <= 0 || V <= 0 || K_t <= 0 || t_sorted_probs->ne[1] != T) {
        throw std::invalid_argument("llama_xtok_uld_loss: incompatible tensor shapes");
    }
    const int64_t K = std::min(V, K_t);

    ggml_tensor * z = (temperature != 1.0f)
        ? ggml_scale(ctx, s_logits, 1.0f / std::max(temperature, 1e-4f))
        : s_logits;
    ggml_tensor * p_s = ggml_soft_max(ctx, z); // [V, T]

    // Sort student probabilities descending along vocab axis and gather Top-K via differentiable 3D get_rows.
    ggml_tensor * top_idx    = ggml_cont(ctx, ggml_argsort_top_k(ctx, p_s, (int) K)); // I32 [K, T]
    ggml_tensor * p_s_3d     = ggml_reshape_3d(ctx, p_s, 1, V, T);
    ggml_tensor * p_s_top_3d = ggml_get_rows(ctx, p_s_3d, top_idx);                   // F32 [1, K, T]
    ggml_tensor * p_s_top    = ggml_reshape_2d(ctx, p_s_top_3d, K, T);                // F32 [K, T]

    ggml_tensor * p_s_sum  = ggml_sum_rows(ctx, p_s_top);                                              // [1, T]
    ggml_tensor * p_s_tail = ggml_clamp(ctx, ggml_scale_bias(ctx, p_s_sum, -1.0f, 1.0f), 0.0f, 1.0f);  // [1, T]

    ggml_tensor * t_top = (K == K_t)
        ? t_sorted_probs
        : ggml_cont(ctx, ggml_view_2d(ctx, t_sorted_probs, K, T, t_sorted_probs->nb[1], 0));

    ggml_tensor * p_t_tail = nullptr;
    if (t_tail) {
        ggml_tensor * tt_c = ggml_is_contiguous(t_tail) ? t_tail : ggml_cont(ctx, t_tail);
        p_t_tail = ggml_reshape_2d(ctx, tt_c, 1, T);
    } else {
        ggml_tensor * p_t_sum = ggml_sum_rows(ctx, t_top);
        p_t_tail = ggml_clamp(ctx, ggml_scale_bias(ctx, p_t_sum, -1.0f, 1.0f), 0.0f, 1.0f);
    }

    ggml_tensor * l1_top  = ggml_sum_rows(ctx, ggml_abs(ctx, ggml_sub(ctx, p_s_top, t_top))); // [1, T]
    ggml_tensor * l1_tail = ggml_abs(ctx, ggml_sub(ctx, p_s_tail, p_t_tail));                 // [1, T]
    ggml_tensor * per_tok = ggml_add(ctx, l1_top, l1_tail);                                   // [1, T]

    if (row_mask) {
        ggml_tensor * rm_c  = ggml_is_contiguous(row_mask) ? row_mask : ggml_cont(ctx, row_mask);
        ggml_tensor * m     = ggml_reshape_2d(ctx, rm_c, 1, T);
        ggml_tensor * denom = ggml_clamp(ctx, ggml_sum(ctx, m), 1.0f, 1e30f);
        return ggml_div(ctx, ggml_sum(ctx, ggml_mul(ctx, per_tok, m)), denom);
    }
    return ggml_scale(ctx, ggml_sum(ctx, per_tok), 1.0f / (float) T);
}

// Differentiable ggml graph builder for matched-vocab projected Top-K + exact tail Forward KL:
//   Uses the outputs of `llama_xtok_project_topk` (student_ids [K, T], student_probs [K, T],
//   student_tail [T], optional row_mask [T]) so unmapped probability mass is folded cleanly into the tail.
static inline ggml_tensor * llama_xtok_projected_kl_loss(
        ggml_context * ctx,
        ggml_tensor * s_logits,
        ggml_tensor * proj_ids,
        ggml_tensor * proj_probs,
        ggml_tensor * proj_tail,
        ggml_tensor * row_mask = nullptr,
        float temperature = 1.0f) {
    if (!ctx || !s_logits || !proj_ids || !proj_probs || !proj_tail) {
        throw std::invalid_argument("llama_xtok_projected_kl_loss: null context or tensor");
    }
    const int64_t V = s_logits->ne[0];
    const int64_t T = s_logits->ne[1];
    const int64_t K = proj_ids->ne[0];
    const float eps = 1e-7f;

    ggml_tensor * z   = (temperature != 1.0f)
        ? ggml_scale(ctx, s_logits, 1.0f / std::max(temperature, 1e-4f))
        : s_logits;
    ggml_tensor * p_s = ggml_soft_max(ctx, z); // [V, T]

    ggml_tensor * p_s_3d  = ggml_reshape_3d(ctx, p_s, 1, V, T);
    ggml_tensor * p_s_top = ggml_reshape_2d(ctx, ggml_get_rows(ctx, p_s_3d, proj_ids), K, T); // [K, T]

    // Active mask: 1 where proj_probs > 0, 0 on padded slots so padded slot 0 isn't subtracted from student tail.
    ggml_tensor * active       = ggml_step(ctx, ggml_scale_bias(ctx, proj_probs, 1.0f, -1e-12f)); // [K, T]
    ggml_tensor * p_s_top_act  = ggml_mul(ctx, p_s_top, active);
    ggml_tensor * p_s_tail_raw = ggml_scale_bias(ctx, ggml_sum_rows(ctx, p_s_top_act), -1.0f, 1.0f);
    ggml_tensor * p_s_tail     = ggml_clamp(ctx, p_s_tail_raw, eps, 1.0f);                       // [1, T]

    ggml_tensor * p_t_top_c  = ggml_clamp(ctx, proj_probs, eps, 1.0f);
    ggml_tensor * p_s_top_c  = ggml_clamp(ctx, p_s_top,    eps, 1.0f);
    ggml_tensor * pt_c       = ggml_is_contiguous(proj_tail) ? proj_tail : ggml_cont(ctx, proj_tail);
    ggml_tensor * p_t_tail   = ggml_reshape_2d(ctx, pt_c, 1, T);
    ggml_tensor * p_t_tail_c = ggml_clamp(ctx, p_t_tail,   eps, 1.0f);

    ggml_tensor * kl_top  = ggml_sum_rows(ctx, ggml_mul(ctx, proj_probs, ggml_sub(ctx, ggml_log(ctx, p_t_top_c),  ggml_log(ctx, p_s_top_c))));
    ggml_tensor * kl_tail = ggml_mul(ctx, p_t_tail, ggml_sub(ctx, ggml_log(ctx, p_t_tail_c), ggml_log(ctx, p_s_tail)));
    ggml_tensor * per_tok = ggml_add(ctx, kl_top, kl_tail); // [1, T]

    ggml_tensor * loss = nullptr;
    if (row_mask) {
        ggml_tensor * rm_c  = ggml_is_contiguous(row_mask) ? row_mask : ggml_cont(ctx, row_mask);
        ggml_tensor * m     = ggml_reshape_2d(ctx, rm_c, 1, T);
        ggml_tensor * denom = ggml_clamp(ctx, ggml_sum(ctx, m), 1.0f, 1e30f);
        loss = ggml_div(ctx, ggml_sum(ctx, ggml_mul(ctx, per_tok, m)), denom);
    } else {
        loss = ggml_scale(ctx, ggml_sum(ctx, per_tok), 1.0f / (float) std::max<int64_t>(1, T));
    }
    if (temperature != 1.0f) {
        loss = ggml_scale(ctx, loss, temperature * temperature);
    }
    return loss;
}
