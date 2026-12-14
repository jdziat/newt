// Comprehensive Native C++ Tests for Recommendation #8:
//   [T1] Cross-Tokenizer Distillation: UTF-8 byte-span alignment, SPM/BPE vocab bridge + exact
//        tail-mass projection, and differentiable ggml Universal Logit Distillation (ULD W1/L1) convergence.
//   [T2] MoE Expert-Stack QAT + Sub-MoE K=2 Shared-Basis forward/backward + EBSS/AGQ Cholesky init +
//        2-layer sequential error-compensating Stage 1 training (advancing X_student via packed 1-bit weights).
//   [T3] FP32-Merged Healing LoRA forward parity before vs after merge (max_err < 1e-5) + backward grads.
//   [T4] FP8 E4M3FN live Stage-1 latent pack/unpack: 100.0% sign preservation across [1e-5, 10.0],
//        < 2% relative Frobenius error, and 2x smaller storage than BF16.
//   [T5] Read-only POSIX mmap frozen PLE embedding lookup parity vs in-memory table (0 GPU VRAM).

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../src/llama-cross-tok.h"
#include "../src/llama-lbqat-moe.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <utility>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

static int g_fail = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fail++; \
    } \
} while (0)

// =================================================================================================
// [T1] Cross-Tokenizer Byte-Span Alignment, Vocab Bridge, & ULD W1/L1 Convergence
// =================================================================================================

static void test_1_cross_tokenizer_distill(ggml_backend_t be, const char * bname) {
    printf("[T1] Cross-tokenizer span alignment, vocab bridge, & ULD W1 convergence (%s)\n", bname);

    // 1a. Byte-offset span alignment on the same UTF-8 document tokenized differently
    // Document (30 bytes): "def solve(x):\n    return x + 1"
    const std::vector<std::string> teacher_pieces = {
        "",        // 0-width BOS special (0, 0)
        "def",     // [0, 3)
        " solve",  // [3, 9)
        "(",       // [9, 10)
        "x",       // [10, 11)
        "):\n",    // [11, 14)
        "    ",    // [14, 18)
        "return",  // [18, 24)
        " x",      // [24, 26)
        " +",      // [26, 28)
        " 1",      // [28, 30)
    };
    const std::vector<std::string> student_pieces = {
        "",        // 0-width BOS special (0, 0) -> not exact
        "def",     // [0, 3)   -> exact teacher 1
        " sol",    // [3, 7)   -> split subword, nearest covering teacher 2 ([3, 9))
        "ve",      // [7, 9)   -> exact teacher 2
        "(x",      // [9, 11)  -> exact teacher 4
        "):",      // [11, 13) -> split subword, nearest covering teacher 5 ([11, 14))
        "\n",      // [13, 14) -> exact teacher 5
        "  ",      // [14, 16) -> split subword, nearest covering teacher 6 ([14, 18))
        "  ",      // [16, 18) -> exact teacher 6
        "re",      // [18, 20) -> split subword, nearest covering teacher 7 ([18, 24))
        "turn",    // [20, 24) -> exact teacher 7
        " x",      // [24, 26) -> exact teacher 8
        " + 1",    // [26, 30) -> exact teacher 10
    };
    const auto t_spans = llama_xtok_spans_from_pieces(teacher_pieces);
    const auto s_spans = llama_xtok_spans_from_pieces(student_pieces);
    const auto align   = llama_xtok_align_spans(t_spans, s_spans);

    CHECK(align.teacher_pos.size() == student_pieces.size(), "alignment size mismatch");
    CHECK(align.exact_mask[0] == 0, "0-width BOS must not be exact");
    CHECK(align.exact_mask[1] == 1 && align.teacher_pos[1] == 1,  "pos 1 ('def') expected exact->1, got %d/%d", align.exact_mask[1], align.teacher_pos[1]);
    CHECK(align.exact_mask[2] == 0 && align.teacher_pos[2] == 2,  "pos 2 (' sol') expected near->2, got %d/%d", align.exact_mask[2], align.teacher_pos[2]);
    CHECK(align.exact_mask[3] == 1 && align.teacher_pos[3] == 2,  "pos 3 ('ve') expected exact->2, got %d/%d", align.exact_mask[3], align.teacher_pos[3]);
    CHECK(align.exact_mask[4] == 1 && align.teacher_pos[4] == 4,  "pos 4 ('(x') expected exact->4, got %d/%d", align.exact_mask[4], align.teacher_pos[4]);
    CHECK(align.exact_mask[5] == 0 && align.teacher_pos[5] == 5,  "pos 5 ('):') expected near->5, got %d/%d", align.exact_mask[5], align.teacher_pos[5]);
    CHECK(align.exact_mask[6] == 1 && align.teacher_pos[6] == 5,  "pos 6 ('\\n') expected exact->5, got %d/%d", align.exact_mask[6], align.teacher_pos[6]);
    CHECK(align.exact_mask[7] == 0 && align.teacher_pos[7] == 6,  "pos 7 ('  ') expected near->6, got %d/%d", align.exact_mask[7], align.teacher_pos[7]);
    CHECK(align.exact_mask[8] == 1 && align.teacher_pos[8] == 6,  "pos 8 ('  ') expected exact->6, got %d/%d", align.exact_mask[8], align.teacher_pos[8]);
    CHECK(align.exact_mask[9] == 0 && align.teacher_pos[9] == 7,  "pos 9 ('re') expected near->7, got %d/%d", align.exact_mask[9], align.teacher_pos[9]);
    CHECK(align.exact_mask[10] == 1 && align.teacher_pos[10] == 7,  "pos 10 ('turn') expected exact->7");
    CHECK(align.exact_mask[11] == 1 && align.teacher_pos[11] == 8,  "pos 11 (' x') expected exact->8");
    CHECK(align.exact_mask[12] == 1 && align.teacher_pos[12] == 10, "pos 12 (' + 1') expected exact->10");
    CHECK(align.n_exact == 8, "expected 8 exact boundary matches, got %lld", (long long) align.n_exact);

    // 1b. Exact-string vocabulary bridge across BPE (Ġ, Ċ, ĉ) and SentencePiece (▁) + Top-K projection
    const std::vector<std::string> teacher_vocab = {
        "\xC4\xA0hello",  // 0: BPE "Ġhello" -> " hello"
        "\xC4\x8A",       // 1: BPE "Ċ"      -> "\n"
        "\xC4\x89",       // 2: BPE "ĉ"      -> "\t"
        "\xC4\xA0world",  // 3: BPE "Ġworld" -> " world"
        "<teacher_only>", // 4: unmapped
        " hello",         // 5: duplicate canonical " hello" -> merges with id 0!
        "def",            // 6: exact ASCII
    };
    const std::vector<std::string> student_vocab = {
        "<pad>",          // 0
        "\xE2\x96\x81hello", // 1: SPM "▁hello" -> " hello"
        "\n",             // 2
        "\t",             // 3
        "\xE2\x96\x81world", // 4: SPM "▁world" -> " world"
        "def",            // 5
        "<student_only>", // 6
    };
    const auto bridge = llama_xtok_build_vocab_bridge(teacher_vocab, student_vocab);
    CHECK(bridge.t2s[0] == 1, "BPE 'Ġhello' must map to SPM '▁hello' (1), got %d", bridge.t2s[0]);
    CHECK(bridge.t2s[1] == 2, "BPE 'Ċ' must map to '\\n' (2), got %d", bridge.t2s[1]);
    CHECK(bridge.t2s[2] == 3, "BPE 'ĉ' must map to '\\t' (3), got %d", bridge.t2s[2]);
    CHECK(bridge.t2s[3] == 4, "BPE 'Ġworld' must map to SPM '▁world' (4), got %d", bridge.t2s[3]);
    CHECK(bridge.t2s[4] == -1, "<teacher_only> must be unmapped (-1), got %d", bridge.t2s[4]);
    CHECK(bridge.t2s[5] == 1, "duplicate ' hello' must map to 1, got %d", bridge.t2s[5]);
    CHECK(bridge.t2s[6] == 5, "'def' must map to 5, got %d", bridge.t2s[6]);

    // Project 2 positions with K=4:
    //   pos 0: teacher ids {0 (0.40), 5 (0.20, dup->sid 1!), 4 (0.25, unmapped->tail), 6 (0.05)} + tail 0.10
    //          => sid 1 gets 0.60, sid 5 gets 0.05, tail = 0.10 + 0.25 = 0.35, total = 1.00, valid = 1
    //   pos 1: teacher ids {4 (0.90, unmapped), 4 (0.04, unmapped), 6 (0.02), 1 (0.01)} + tail 0.03
    //          => mapped mass = 0.03 < 0.05 -> valid = 0, tail = 0.03 + 0.94 = 0.97
    const int32_t ids_T[8]   = { 0, 5, 4, 6,  4, 4, 6, 1 };
    const float   probs_T[8] = { 0.40f, 0.20f, 0.25f, 0.05f,  0.90f, 0.04f, 0.02f, 0.01f };
    const float   tail_T[2]  = { 0.10f, 0.03f };
    const auto proj = llama_xtok_project_topk(bridge, ids_T, probs_T, tail_T, 2, 4, 0.05f);

    CHECK(proj.student_ids[0] == 1 && std::fabs(proj.student_probs[0] - 0.60f) < 1e-6f,
          "duplicate teacher merge failed: id=%d prob=%.4f", proj.student_ids[0], proj.student_probs[0]);
    CHECK(proj.student_ids[1] == 5 && std::fabs(proj.student_probs[1] - 0.05f) < 1e-6f,
          "second mapped slot mismatch: id=%d prob=%.4f", proj.student_ids[1], proj.student_probs[1]);
    CHECK(proj.student_probs[2] == 0.0f && proj.student_logp[2] <= -1e8f, "padded slot must have 0 prob and -1e9 logp");
    CHECK(std::fabs(proj.student_tail[0] - 0.35f) < 1e-6f, "exact tail folding pos 0: got %.6f, expected 0.35", proj.student_tail[0]);
    CHECK(std::fabs(proj.student_tail[1] - 0.97f) < 1e-6f, "exact tail folding pos 1: got %.6f, expected 0.97", proj.student_tail[1]);
    CHECK(proj.valid_mask[0] == 1 && proj.valid_mask[1] == 0, "valid_mask mismatch: (%u, %u)", proj.valid_mask[0], proj.valid_mask[1]);
    for (int p = 0; p < 2; ++p) {
        double s = proj.student_tail[(size_t) p];
        for (int j = 0; j < 4; ++j) s += proj.student_probs[(size_t) (p * 4 + j)];
        CHECK(std::fabs(s - 1.0) < 1e-5, "probability conservation failed at pos %d: sum=%.6f", p, s);
    }

    // 1c. Differentiable ULD W1/L1 loss in ggml: verify forward parity and gradient-descent convergence
    const int64_t V_s = 16, T = 6, K = 4;
    // Diverse teacher Top-K distributions (sharp confident tokens + diffuse high-entropy tokens)
    const float raw_t_probs[T * K] = {
        0.75f, 0.12f, 0.06f, 0.03f, // sharp (tail 0.04)
        0.40f, 0.30f, 0.15f, 0.05f, // medium (tail 0.10)
        0.22f, 0.20f, 0.18f, 0.10f, // flat (tail 0.30)
        0.85f, 0.08f, 0.04f, 0.02f, // very sharp (tail 0.01)
        0.50f, 0.25f, 0.10f, 0.08f, // medium-sharp (tail 0.07)
        0.30f, 0.25f, 0.20f, 0.15f, // broad (tail 0.10)
    };
    const auto uld_tgt = llama_xtok_prepare_uld_targets(raw_t_probs, nullptr, T, K);

    std::mt19937 rng(801);
    std::normal_distribution<float> nd(0.0f, 0.4f);
    std::vector<float> s_logits_h((size_t) (T * V_s));
    for (float & v : s_logits_h) v = nd(rng);

    // Host exact W1 reference for step 0
    auto compute_uld_ref = [&](const std::vector<float> & lg) {
        double total = 0.0;
        for (int64_t t = 0; t < T; ++t) {
            std::vector<double> p((size_t) V_s);
            double mx = -1e30;
            for (int64_t v = 0; v < V_s; ++v) mx = std::max(mx, (double) lg[(size_t) (t * V_s + v)]);
            double z = 0.0;
            for (int64_t v = 0; v < V_s; ++v) { p[(size_t) v] = std::exp((double) lg[(size_t) (t * V_s + v)] - mx); z += p[(size_t) v]; }
            for (double & x : p) x /= z;
            std::sort(p.begin(), p.end(), std::greater<double>());
            double ps_sum = 0.0, l1 = 0.0;
            for (int64_t j = 0; j < K; ++j) {
                ps_sum += p[(size_t) j];
                l1 += std::fabs(p[(size_t) j] - (double) uld_tgt.sorted_probs[(size_t) (t * K + j)]);
            }
            const double ps_tail = std::max(0.0, 1.0 - ps_sum);
            l1 += std::fabs(ps_tail - (double) uld_tgt.tail[(size_t) t]);
            total += l1;
        }
        return total / (double) T;
    };
    const double uld_ref0 = compute_uld_ref(s_logits_h);

    ggml_backend_t cpu = ggml_backend_is_cpu(be) ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (cpu) bks.push_back(cpu);

    std::vector<float> m_opt(s_logits_h.size(), 0.0f), v_opt(s_logits_h.size(), 0.0f);
    double uld_first = 0.0, uld_last = 0.0;
    const int n_steps = 50;
    for (int step = 0; step < n_steps; ++step) {
        const size_t max_nodes = 512;
        ggml_context * ctx = ggml_init({ 512 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(max_nodes, true) + 16384, nullptr, true });
        ggml_tensor * g_lg   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V_s, T); ggml_set_param(g_lg); ggml_set_input(g_lg);
        ggml_tensor * g_tp   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K,   T); ggml_set_input(g_tp);
        ggml_tensor * g_tail = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, T);      ggml_set_input(g_tail);

        ggml_tensor * loss = llama_xtok_uld_loss(ctx, g_lg, g_tp, g_tail, nullptr, 1.0f);
        ggml_set_output(loss);
        ggml_set_loss(loss);

        ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, true);
        ggml_build_forward_expand(gf, loss);
        ggml_cgraph * gb = ggml_graph_dup(ctx, gf, false);
        ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);

        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), max_nodes, false, false);
        CHECK(ggml_backend_sched_alloc_graph(sched, gb), "[%s] ULD sched alloc", bname);
        ggml_backend_tensor_set(g_lg,   s_logits_h.data(),           0, s_logits_h.size()           * sizeof(float));
        ggml_backend_tensor_set(g_tp,   uld_tgt.sorted_probs.data(), 0, uld_tgt.sorted_probs.size() * sizeof(float));
        ggml_backend_tensor_set(g_tail, uld_tgt.tail.data(),         0, uld_tgt.tail.size()         * sizeof(float));
        const float one = 1.0f;
        ggml_backend_tensor_set(ggml_graph_get_grad(gb, loss), &one, 0, sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gb) == GGML_STATUS_SUCCESS, "[%s] ULD compute", bname);

        float lv = 0.0f;
        ggml_backend_tensor_get(loss, &lv, 0, sizeof(float));
        if (step == 0) {
            uld_first = (double) lv;
            CHECK(std::fabs(uld_first - uld_ref0) < 1e-4, "[%s] ULD forward mismatch vs host: %.6f vs %.6f", bname, uld_first, uld_ref0);
        }
        uld_last = (double) lv;

        std::vector<float> grad(s_logits_h.size());
        ggml_backend_tensor_get(ggml_graph_get_grad(gb, g_lg), grad.data(), 0, grad.size() * sizeof(float));
        const float lr = 0.15f, b1 = 0.9f, b2 = 0.999f;
        const float bc1 = 1.0f - std::pow(b1, (float) (step + 1));
        const float bc2 = 1.0f - std::pow(b2, (float) (step + 1));
        for (size_t i = 0; i < s_logits_h.size(); ++i) {
            m_opt[i] = b1 * m_opt[i] + (1.0f - b1) * grad[i];
            v_opt[i] = b2 * v_opt[i] + (1.0f - b2) * grad[i] * grad[i];
            s_logits_h[i] -= lr * (m_opt[i] / bc1) / (std::sqrt(v_opt[i] / bc2) + 1e-8f);
        }

        ggml_backend_sched_free(sched);
        ggml_free(ctx);
    }
    if (cpu) ggml_backend_free(cpu);

    CHECK(uld_last < uld_first * 0.15, "[%s] ULD W1 loss failed to converge: %.4f -> %.4f", bname, uld_first, uld_last);
    CHECK(uld_last < 0.05, "[%s] ULD W1 final loss too high: %.4f", bname, uld_last);
    printf("  [%s] align exact=%lld/%zu | bridge matched=%lld/%lld | ULD W1 %.4f -> %.4f OK\n",
           bname, (long long) align.n_exact, student_pieces.size(),
           (long long) bridge.n_matched, (long long) bridge.v_teacher, uld_first, uld_last);
}

// =================================================================================================
// [T2] MoE Expert-Stack QAT + Sub-MoE K=2 Shared-Basis + Error-Compensating Stage 1
// =================================================================================================

static llama_lb_moe_dense_teacher make_clustered_moe_teacher(
        int64_t d_model, int64_t d_ff, int64_t n_expert, int64_t top_k, int64_t n_clusters, uint64_t seed) {
    std::mt19937 rng((uint32_t) seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    llama_lb_moe_dense_teacher t;
    t.d_model           = d_model;
    t.d_ff              = d_ff;
    t.n_expert          = n_expert;
    t.top_k             = top_k;
    t.has_shared_expert = true;
    t.d_ff_shared       = d_ff / 2;

    t.router_w.resize((size_t) (n_expert * d_model));
    for (float & v : t.router_w) v = 0.4f * nd(rng);

    auto make_clustered_stack = [&](int64_t d_out, int64_t d_in) {
        const int64_t msz = d_out * d_in;
        const float inv_s = 1.0f / std::sqrt((float) d_in);
        std::vector<float> bases((size_t) (n_clusters * msz), 0.0f);
        for (int64_t c = 0; c < n_clusters; ++c) {
            const int64_t r_base = 4;
            std::vector<float> U((size_t) (d_out * r_base)), V((size_t) (d_in * r_base));
            for (float & v : U) v = nd(rng);
            for (float & v : V) v = nd(rng);
            for (int64_t o = 0; o < d_out; ++o) {
                for (int64_t i = 0; i < d_in; ++i) {
                    float s = 0.0f;
                    for (int64_t k = 0; k < r_base; ++k) s += U[(size_t) (o * r_base + k)] * V[(size_t) (i * r_base + k)];
                    bases[(size_t) (c * msz + o * d_in + i)] = s * inv_s * 0.45f;
                }
            }
        }
        std::vector<float> W((size_t) (n_expert * msz));
        const int64_t per_c = std::max<int64_t>(1, n_expert / n_clusters);
        for (int64_t e = 0; e < n_expert; ++e) {
            const int64_t c = std::min(n_clusters - 1, e / per_c);
            const float sc  = (e % 2 == 0) ? 1.0f : -0.85f;
            for (int64_t i = 0; i < msz; ++i) {
                W[(size_t) (e * msz + i)] = sc * bases[(size_t) (c * msz + i)] + 0.08f * inv_s * nd(rng);
            }
        }
        return W;
    };

    t.W_gate = make_clustered_stack(d_ff, d_model);
    t.W_up   = make_clustered_stack(d_ff, d_model);
    t.W_down = make_clustered_stack(d_model, d_ff);

    t.shared_gate_w.resize((size_t) (t.d_ff_shared * d_model));
    t.shared_up_w.resize((size_t) (t.d_ff_shared * d_model));
    t.shared_down_w.resize((size_t) (d_model * t.d_ff_shared));
    for (float & v : t.shared_gate_w) v = 0.15f * nd(rng) / std::sqrt((float) d_model);
    for (float & v : t.shared_up_w)   v = 0.15f * nd(rng) / std::sqrt((float) d_model);
    for (float & v : t.shared_down_w) v = 0.15f * nd(rng) / std::sqrt((float) t.d_ff_shared);
    return t;
}

static void test_2_moe_submoe_stage1(ggml_backend_t be, const char * bname) {
    printf("[T2] MoE Expert-Stack QAT + Sub-MoE K=2 + Error-Compensating Stage 1 (%s)\n", bname);

    const int64_t d_model = 24, d_ff = 32, n_expert = 6, top_k = 2, n_tok = 24;
    std::mt19937 rng(802);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> X0((size_t) (n_tok * d_model));
    for (float & v : X0) v = 0.6f * nd(rng);

    const auto teacher_L0 = make_clustered_moe_teacher(d_model, d_ff, n_expert, top_k, /*n_clusters=*/2, 1001);
    const auto teacher_L1 = make_clustered_moe_teacher(d_model, d_ff, n_expert, top_k, /*n_clusters=*/2, 2002);

    // 2a. Initialize Layer 0 with Sub-MoE K=2 clustered shared bases + EBSS + AGQ Cholesky refinement
    llama_lb_moe_init_cfg init_sub;
    init_sub.rank_shared      = 4;
    init_sub.rank_expert      = 2;
    init_sub.n_groups         = 2;
    init_sub.residual         = false;
    init_sub.use_agq_cholesky = true;
    init_sub.refine_hg        = 2;
    init_sub.ebss_seq_len     = 4;
    init_sub.ebss_n_select    = 5;
    init_sub.seed             = 1337;

    auto layer0 = llama_lb_moe_init_from_teacher(teacher_L0, X0.data(), n_tok, init_sub);
    CHECK(layer0.gate_proj.n_groups == 2 && layer0.gate_proj.shared_paths.size() == 2, "Sub-MoE K=2 gate shared bases missing");
    CHECK(layer0.down_proj.shared_alpha.size() == (size_t) n_expert, "Sub-MoE shared_alpha size mismatch");
    CHECK(layer0.gate_proj.group_ids[0] == layer0.gate_proj.group_ids[1] &&
          layer0.gate_proj.group_ids[1] == layer0.gate_proj.group_ids[2], "Sub-MoE failed to group cluster 0 experts");
    CHECK(layer0.gate_proj.group_ids[3] == layer0.gate_proj.group_ids[4] &&
          layer0.gate_proj.group_ids[4] == layer0.gate_proj.group_ids[5], "Sub-MoE failed to group cluster 1 experts");
    CHECK(layer0.gate_proj.group_ids[0] != layer0.gate_proj.group_ids[3], "Sub-MoE failed to separate clusters 0 and 1");

    // 2b. Run Stage 1 on Layer 0 (Sub-MoE K=2 forward/backward + packed 1-bit X_student advance)
    llama_lb_moe_stage1_cfg st_cfg;
    st_cfg.steps               = 30;
    st_cfg.lr                  = 2.0e-2f;
    st_cfg.scale_lr            = 2.0e-2f;
    st_cfg.anchor_weight       = 0.25f;
    st_cfg.residual_connection = true;
    st_cfg.error_compensate    = true;
    st_cfg.gsq_anneal          = true;
    st_cfg.gsq_k_start         = 8.0f;
    st_cfg.gsq_k_end           = 40.0f;
    st_cfg.ste.exact_f32       = true;

    const auto res0 = llama_lb_moe_stage1_step(layer0, teacher_L0, X0.data(), X0.data(), n_tok, st_cfg, be);
    CHECK(std::isfinite(res0.loss_first) && std::isfinite(res0.loss_last), "[%s] Layer 0 non-finite loss", bname);
    CHECK(res0.loss_last < res0.loss_first * 0.65,
          "[%s] Sub-MoE K=2 Stage 1 training loss did not drop enough: %.4f -> %.4f", bname, res0.loss_first, res0.loss_last);
    CHECK(res0.rel_mse_after < res0.rel_mse_before,
          "[%s] Sub-MoE K=2 packed RelMSE did not drop: %.4f -> %.4f", bname, res0.rel_mse_before, res0.rel_mse_after);
    CHECK(res0.cos_after > res0.cos_before,
          "[%s] Sub-MoE K=2 packed cosine did not improve: %.4f -> %.4f", bname, res0.cos_before, res0.cos_after);

    // 2c. Layer 1 sequential error compensation: compare error_compensate=true vs false on drifted X_student!
    // Inject small upstream quantization drift on top of res0.X_student_next so compensation effect is clear.
    std::vector<float> X_student_L1_in = res0.X_student_next;
    for (size_t i = 0; i < X_student_L1_in.size(); ++i) {
        X_student_L1_in[i] += 0.08f * nd(rng);
    }

    llama_lb_moe_init_cfg init_std;
    init_std.rank_expert      = 4;
    init_std.n_groups         = 0; // standard per-expert AGQ Cholesky
    init_std.residual         = false;
    init_std.use_agq_cholesky = true;
    init_std.refine_hg        = 2;
    init_std.seed             = 2026;

    auto layer1_comp   = llama_lb_moe_init_from_teacher(teacher_L1, X_student_L1_in.data(), n_tok, init_std);
    auto layer1_nocomp = layer1_comp;

    llama_lb_moe_stage1_cfg cfg_comp = st_cfg;
    cfg_comp.steps            = 35;
    cfg_comp.anchor_weight    = 0.10f;
    cfg_comp.error_compensate = true;

    llama_lb_moe_stage1_cfg cfg_nocomp = cfg_comp;
    cfg_nocomp.error_compensate = false;

    const auto res1_comp   = llama_lb_moe_stage1_step(layer1_comp,   teacher_L1, res0.X_teacher_next.data(), X_student_L1_in.data(), n_tok, cfg_comp,   be);
    const auto res1_nocomp = llama_lb_moe_stage1_step(layer1_nocomp, teacher_L1, res0.X_teacher_next.data(), X_student_L1_in.data(), n_tok, cfg_nocomp, be);

    CHECK(res1_comp.rel_mse_after < res1_comp.rel_mse_before,
          "[%s] Layer 1 Stage 1 packed RelMSE did not drop: %.4f -> %.4f", bname, res1_comp.rel_mse_before, res1_comp.rel_mse_after);
    CHECK(res1_comp.cum_rel_err_after < res1_comp.cum_rel_err_before,
          "[%s] Layer 1 error compensation failed to reduce cumulative error: %.4f -> %.4f",
          bname, res1_comp.cum_rel_err_before, res1_comp.cum_rel_err_after);
    CHECK(res1_comp.cum_rel_err_after < res1_nocomp.cum_rel_err_after,
          "[%s] Error-compensating Stage 1 (%.4f) must beat non-compensating (%.4f) on drifted X_student",
          bname, res1_comp.cum_rel_err_after, res1_nocomp.cum_rel_err_after);

    printf("  [%s] L0 Sub-MoE K=2: loss %.4f->%.4f relMSE %.4f->%.4f cos %.4f->%.4f | L1 cum_err comp=%.4f vs nocomp=%.4f OK\n",
           bname, res0.loss_first, res0.loss_last, res0.rel_mse_before, res0.rel_mse_after,
           res0.cos_before, res0.cos_after, res1_comp.cum_rel_err_after, res1_nocomp.cum_rel_err_after);
}

// =================================================================================================
// [T3] FP32-Merged Healing LoRA Forward Parity Before vs After Merge (max_err < 1e-5)
// =================================================================================================

static void test_3_healing_lora_merge_parity(ggml_backend_t be, const char * bname) {
    printf("[T3] FP32-merged Healing LoRA forward parity & backward grads (%s)\n", bname);

    const int64_t d_out = 48, d_in = 32, rank = 8, n_tok = 16;
    std::mt19937 rng(803);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    std::vector<float> W_dense((size_t) (d_out * d_in));
    std::vector<float> X((size_t) (n_tok * d_in));
    for (float & v : W_dense) v = nd(rng);
    for (float & v : X)       v = nd(rng);

    auto lora = llama_healing_lora_init(d_out, d_in, rank, /*alpha=*/16.0f, 42);

    // Step-0 identity check (B == 0 => merged == W_dense identically)
    const auto W_init_merged = llama_healing_lora_merge_fp32(W_dense.data(), lora);
    double init_err = 0.0;
    for (size_t i = 0; i < W_dense.size(); ++i) init_err = std::max(init_err, std::fabs((double) W_dense[i] - (double) W_init_merged[i]));
    CHECK(init_err == 0.0, "Healing LoRA B=0 init must be exact identity, got %.3g", init_err);

    // Populate non-zero trained B weights and merge in exact FP32
    for (float & v : lora.B) v = 0.15f * nd(rng);
    const auto W_healed = llama_healing_lora_merge_fp32(W_dense.data(), lora);
    const auto Y_host   = llama_healing_lora_forward_host(W_dense.data(), lora, X.data(), n_tok);

    // Allocate trainable LoRA params (A, B) in their own backend buffer (standard ggml training
    // pattern: GGML_TENSOR_FLAG_PARAM tensors are graph nodes rather than leafs, so allocating them
    // in a dedicated buffer prevents sched->galloc from aliasing them onto earlier freed inputs like g_wh).
    ggml_context * pctx = ggml_init({ 16 * ggml_tensor_overhead() + 1024, nullptr, true });
    ggml_tensor * g_A = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, d_in, rank);  ggml_set_param(g_A);
    ggml_tensor * g_B = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, rank, d_out); ggml_set_param(g_B);
    ggml_backend_buffer_t pbuf = ggml_backend_alloc_ctx_tensors(pctx, be);
    CHECK(pbuf != nullptr, "[%s] Healing LoRA param buffer alloc", bname);

    // Build ggml graph computing BOTH unmerged (`W_dense x + scale * B (A x)`) and merged (`W_healed x`),
    // plus backward pass verifying non-zero gradients on A and B.
    const size_t max_nodes = 256;
    ggml_context * ctx = ggml_init({ 256 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(max_nodes, true) + 16384, nullptr, true });
    ggml_tensor * g_x  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n_tok);  ggml_set_input(g_x);
    ggml_tensor * g_wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out);  ggml_set_input(g_wd);
    ggml_tensor * g_wh = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, d_out);  ggml_set_input(g_wh);

    llama_healing_lora_ggml g_lora = { g_A, g_B, lora.scale };
    ggml_tensor * g_y_unmerged = llama_healing_lora_forward(ctx, g_wd, g_lora, g_x);
    ggml_tensor * g_y_merged   = ggml_mul_mat(ctx, g_wh, g_x);
    ggml_mul_mat_set_prec(g_y_merged, GGML_PREC_F32);
    ggml_set_output(g_y_unmerged);
    ggml_set_output(g_y_merged);

    ggml_tensor * loss = ggml_sum(ctx, ggml_sqr(ctx, g_y_unmerged));
    ggml_set_output(loss);
    ggml_set_loss(loss);

    ggml_cgraph * gf = ggml_new_graph_custom(ctx, max_nodes, true);
    ggml_build_forward_expand(gf, g_y_merged);
    ggml_build_forward_expand(gf, loss);
    ggml_cgraph * gb = ggml_graph_dup(ctx, gf, false);
    ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);

    ggml_backend_t cpu = ggml_backend_is_cpu(be) ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    std::vector<ggml_backend_t> bks = { be };
    if (cpu) bks.push_back(cpu);
    ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), max_nodes, false, false);
    CHECK(ggml_backend_sched_alloc_graph(sched, gb), "[%s] Healing LoRA alloc", bname);

    ggml_backend_tensor_set(g_x,  X.data(),        0, X.size()        * sizeof(float));
    ggml_backend_tensor_set(g_wd, W_dense.data(),  0, W_dense.size()  * sizeof(float));
    ggml_backend_tensor_set(g_wh, W_healed.data(), 0, W_healed.size() * sizeof(float));
    ggml_backend_tensor_set(g_A,  lora.A.data(),   0, lora.A.size()   * sizeof(float));
    ggml_backend_tensor_set(g_B,  lora.B.data(),   0, lora.B.size()   * sizeof(float));
    const float one = 1.0f;
    ggml_backend_tensor_set(ggml_graph_get_grad(gb, loss), &one, 0, sizeof(float));
    CHECK(ggml_backend_sched_graph_compute(sched, gb) == GGML_STATUS_SUCCESS, "[%s] Healing LoRA compute", bname);

    std::vector<float> Y_unm(Y_host.size()), Y_mrg(Y_host.size());
    ggml_backend_tensor_get(g_y_unmerged, Y_unm.data(), 0, Y_unm.size() * sizeof(float));
    ggml_backend_tensor_get(g_y_merged,   Y_mrg.data(), 0, Y_mrg.size() * sizeof(float));

    double max_merge_err = 0.0, max_host_err = 0.0;
    for (size_t i = 0; i < Y_host.size(); ++i) {
        max_merge_err = std::max(max_merge_err, std::fabs((double) Y_unm[i] - (double) Y_mrg[i]));
        max_host_err  = std::max(max_host_err,  std::fabs((double) Y_unm[i] - (double) Y_host[i]));
    }
    CHECK(max_merge_err < 1e-5, "[%s] Healing LoRA unmerged vs FP32-merged mismatch: %.3g", bname, max_merge_err);
    CHECK(max_host_err  < 1e-5, "[%s] Healing LoRA ggml vs host mismatch: %.3g", bname, max_host_err);

    std::vector<float> grad_A(lora.A.size()), grad_B(lora.B.size());
    ggml_backend_tensor_get(ggml_graph_get_grad(gb, g_A), grad_A.data(), 0, grad_A.size() * sizeof(float));
    ggml_backend_tensor_get(ggml_graph_get_grad(gb, g_B), grad_B.data(), 0, grad_B.size() * sizeof(float));
    double norm_gA = 0.0, norm_gB = 0.0;
    for (float v : grad_A) norm_gA += (double) v * (double) v;
    for (float v : grad_B) norm_gB += (double) v * (double) v;
    CHECK(std::isfinite(norm_gA) && norm_gA > 1e-4, "[%s] Healing LoRA grad_A missing/zero", bname);
    CHECK(std::isfinite(norm_gB) && norm_gB > 1e-4, "[%s] Healing LoRA grad_B missing/zero", bname);

    ggml_backend_sched_free(sched);
    if (cpu) ggml_backend_free(cpu);
    ggml_free(ctx);
    ggml_backend_buffer_free(pbuf);
    ggml_free(pctx);

    printf("  [%s] merge_max_err=%.2g host_err=%.2g |grad_A|=%.2f |grad_B|=%.2f OK\n",
           bname, max_merge_err, max_host_err, std::sqrt(norm_gA), std::sqrt(norm_gB));
}

// =================================================================================================
// [T4] FP8 E4M3FN Live Stage-1 Latent Checkpoints (100% Sign Preservation & < 2% Rel Frob Error)
// =================================================================================================

static void test_4_fp8_e4m3_live_latents() {
    printf("[T4] FP8 E4M3FN live latent pack/unpack (100%% sign preservation, < 2%% rel Frob, 2x smaller than BF16)\n");

    const int64_t rows = 128, cols = 32;
    std::mt19937 rng(804);
    std::uniform_real_distribution<double> u_exp(-5.0, 1.0); // 10^[-5, 1] = [1e-5, 10.0]
    std::uniform_int_distribution<int>     u_sgn(0, 1);

    std::vector<float> lat((size_t) (rows * cols));
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            const float mag = (float) std::pow(10.0, u_exp(rng));
            lat[(size_t) (r * cols + c)] = u_sgn(rng) ? mag : -mag;
        }
        // Explicitly inject extreme dynamic-range stress values in the same row:
        lat[(size_t) (r * cols + 0)] =  1e-5f;
        lat[(size_t) (r * cols + 1)] = -1e-5f;
        lat[(size_t) (r * cols + 2)] =  1e-4f;
        lat[(size_t) (r * cols + 3)] = -1e-4f;
        lat[(size_t) (r * cols + 4)] =  10.0f;
        lat[(size_t) (r * cols + 5)] = -10.0f;
        if (r % 8 == 0) {
            lat[(size_t) (r * cols + 6)] = 0.0f;
        }
    }

    const auto packed   = llama_fp8_e4m3_pack_latents(lat.data(), rows, cols, /*per_row=*/true, /*optimize_scale=*/true);
    const auto unpacked = llama_fp8_e4m3_unpack_latents(packed);

    int64_t n_nonzero = 0, n_sign_ok = 0, n_zero_ok = 0, n_zero = 0;
    double err2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < lat.size(); ++i) {
        const float x = lat[i], y = unpacked[i];
        if (x == 0.0f) {
            ++n_zero;
            if (y == 0.0f) ++n_zero_ok;
        } else {
            ++n_nonzero;
            if ((x > 0.0f && y > 0.0f) || (x < 0.0f && y < 0.0f)) {
                ++n_sign_ok;
            }
        }
        const double d = (double) x - (double) y;
        err2 += d * d;
        ref2 += (double) x * (double) x;
    }
    const double rel_frob = std::sqrt(err2 / std::max(ref2, 1e-24));
    const size_t bf16_bytes = (size_t) (rows * cols) * 2u;
    const size_t f32_bytes  = (size_t) (rows * cols) * 4u;

    CHECK(n_sign_ok == n_nonzero, "FP8 E4M3 sign preservation failed: %lld/%lld matched", (long long) n_sign_ok, (long long) n_nonzero);
    CHECK(n_zero_ok == n_zero, "FP8 E4M3 zero preservation failed: %lld/%lld", (long long) n_zero_ok, (long long) n_zero);
    CHECK(rel_frob < 0.02, "FP8 E4M3 relative Frobenius error too high: %.4f%% (limit < 2.0%%)", rel_frob * 100.0);
    CHECK(packed.payload_bytes() * 2u == bf16_bytes, "FP8 payload must be exact 2x smaller than BF16 (%zu vs %zu)", packed.payload_bytes(), bf16_bytes);
    CHECK(packed.payload_bytes() * 4u == f32_bytes,  "FP8 payload must be exact 4x smaller than F32 (%zu vs %zu)", packed.payload_bytes(), f32_bytes);

    // Also verify per-tensor scale mode preserves 100% of signs across [1e-5, 10.0] with < 2% error and ~2x total compression
    const auto packed_t   = llama_fp8_e4m3_pack_latents(lat.data(), rows, cols, /*per_row=*/false, /*optimize_scale=*/true);
    const auto unpacked_t = llama_fp8_e4m3_unpack_latents(packed_t);
    int64_t n_sign_ok_t = 0;
    double err2_t = 0.0;
    for (size_t i = 0; i < lat.size(); ++i) {
        if (lat[i] != 0.0f && ((lat[i] > 0.0f) == (unpacked_t[i] > 0.0f))) ++n_sign_ok_t;
        const double d = (double) lat[i] - (double) unpacked_t[i];
        err2_t += d * d;
    }
    const double rel_frob_t = std::sqrt(err2_t / std::max(ref2, 1e-24));
    CHECK(n_sign_ok_t == n_nonzero, "per-tensor FP8 E4M3 sign preservation failed: %lld/%lld", (long long) n_sign_ok_t, (long long) n_nonzero);
    CHECK(rel_frob_t < 0.02, "per-tensor FP8 E4M3 rel Frob error too high: %.4f%%", rel_frob_t * 100.0);
    CHECK(packed_t.total_bytes() < bf16_bytes / 2u + 16u, "per-tensor total bytes must be ~2x smaller than BF16 (%zu vs %zu)", packed_t.total_bytes(), bf16_bytes);

    printf("  per_row: signs=%lld/%lld (100.0%%) rel_frob=%.3f%% payload=%zuB (BF16=%zuB) | per_tensor: rel_frob=%.3f%% total=%zuB OK\n",
           (long long) n_sign_ok, (long long) n_nonzero, rel_frob * 100.0,
           packed.payload_bytes(), bf16_bytes, rel_frob_t * 100.0, packed_t.total_bytes());
}

// =================================================================================================
// [T5] POSIX mmap Frozen PLE Embedding Lookup Parity vs In-Memory Table
// =================================================================================================

static void test_5_mmap_ple_embedding() {
    printf("[T5] POSIX mmap frozen PLE embedding offload parity (0 GPU VRAM)\n");

    const int64_t n_vocab = 2048, dim = 64, n_query = 128;
    std::mt19937 rng(805);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    std::vector<float> table((size_t) (n_vocab * dim));
    for (float & v : table) v = nd(rng);

    std::vector<int32_t> q_ids((size_t) n_query);
    std::uniform_int_distribution<int32_t> uid(0, (int32_t) (n_vocab - 1));
    for (int64_t i = 0; i < n_query; ++i) q_ids[(size_t) i] = uid(rng);
    q_ids[0] = 0;
    q_ids[1] = (int32_t) (n_vocab - 1);
    q_ids[2] = q_ids[1]; // duplicate lookup
    q_ids[3] = -1;       // padding sentinel

    long pid_val = 0;
#if defined(__unix__) || defined(__APPLE__)
    pid_val = (long) ::getpid();
#endif
    const std::string path_f32  = "/tmp/llama_test_ple_f32_"  + std::to_string(pid_val) + ".bin";
    const std::string path_bf16 = "/tmp/llama_test_ple_bf16_" + std::to_string(pid_val) + ".bin";

    // Unaligned non-zero offset (137 bytes) exercises page-aligned POSIX mmap offset calculation!
    const size_t off_f32  = 137u;
    const size_t off_bf16 = 4096u;
    llama_mmap_embedding::write_table_file(path_f32,  table.data(), n_vocab, dim, GGML_TYPE_F32,  off_f32);
    llama_mmap_embedding::write_table_file(path_bf16, table.data(), n_vocab, dim, GGML_TYPE_BF16, off_bf16);

    {
        auto emb_f32 = llama_mmap_embedding::open(path_f32, n_vocab, dim, GGML_TYPE_F32, off_f32);
        CHECK(emb_f32.is_open(), "F32 mmap failed to open");
        CHECK(emb_f32.gpu_vram_bytes() == 0u, "mmap embedding must consume 0 GPU VRAM");
        CHECK(emb_f32.row_ptr(0) != nullptr, "zero-copy row_ptr(0) is null");

        std::vector<float> gathered((size_t) (n_query * dim), -999.0f);
        emb_f32.gather_f32(q_ids.data(), n_query, gathered.data(), /*allow_neg1_pad=*/true);

        double max_f32_err = 0.0;
        for (int64_t t = 0; t < n_query; ++t) {
            const int32_t id = q_ids[(size_t) t];
            for (int64_t d = 0; d < dim; ++d) {
                const float ref = (id == -1) ? 0.0f : table[(size_t) (id * dim + d)];
                max_f32_err = std::max(max_f32_err, std::fabs((double) ref - (double) gathered[(size_t) (t * dim + d)]));
            }
        }
        CHECK(max_f32_err == 0.0, "F32 mmap gather mismatch vs in-memory table: %.3g", max_f32_err);

        // BF16 mmap parity
        auto emb_bf16 = llama_mmap_embedding::open(path_bf16, n_vocab, dim, GGML_TYPE_BF16, off_bf16);
        CHECK(emb_bf16.is_open() && emb_bf16.gpu_vram_bytes() == 0u, "BF16 mmap open/vram check failed");
        std::vector<float> gathered_bf16((size_t) (n_query * dim), -999.0f);
        emb_bf16.gather_f32(q_ids.data(), n_query, gathered_bf16.data(), /*allow_neg1_pad=*/true);

        double max_bf16_exact_err = 0.0;
        for (int64_t t = 0; t < n_query; ++t) {
            const int32_t id = q_ids[(size_t) t];
            for (int64_t d = 0; d < dim; ++d) {
                const float ref = (id == -1) ? 0.0f : ggml_bf16_to_fp32(ggml_fp32_to_bf16(table[(size_t) (id * dim + d)]));
                max_bf16_exact_err = std::max(max_bf16_exact_err, std::fabs((double) ref - (double) gathered_bf16[(size_t) (t * dim + d)]));
            }
        }
        CHECK(max_bf16_exact_err == 0.0, "BF16 mmap gather mismatch vs bf16 reference: %.3g", max_bf16_exact_err);

        // Verify gather_to_ggml_tensor transfers only the batch into a ggml backend tensor
        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        ggml_context * ctx = ggml_init({ 16 * ggml_tensor_overhead() + 1024, nullptr, true });
        ggml_tensor * g_act = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, n_query);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        emb_f32.gather_to_ggml_tensor(q_ids.data(), n_query, g_act, /*allow_neg1_pad=*/true);
        std::vector<float> got_ggml((size_t) (n_query * dim));
        ggml_backend_tensor_get(g_act, got_ggml.data(), 0, got_ggml.size() * sizeof(float));
        double ggml_err = 0.0;
        for (size_t i = 0; i < gathered.size(); ++i) ggml_err = std::max(ggml_err, std::fabs((double) gathered[i] - (double) got_ggml[i]));
        CHECK(ggml_err == 0.0, "gather_to_ggml_tensor mismatch: %.3g", ggml_err);
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        ggml_backend_free(cpu);

        printf("  F32_err=%.2g (offset=%zu) BF16_err=%.2g ggml_err=%.2g gpu_vram=%zuB OK\n",
               max_f32_err, off_f32, max_bf16_exact_err, ggml_err, emb_f32.gpu_vram_bytes());
    }

    std::remove(path_f32.c_str());
    std::remove(path_bf16.c_str());
}

int main() {
    ggml_backend_load_all();

    test_4_fp8_e4m3_live_latents();
    test_5_mmap_ple_embedding();

    std::vector<std::pair<ggml_backend_t, std::string>> bes = {
        { ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), "CPU" }
    };
    const char * env_dev = getenv("LB_TEST_BACKEND");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            (!env_dev || strcmp(env_dev, ggml_backend_dev_name(d)) == 0)) {
            if (ggml_backend_t b = ggml_backend_dev_init(d, nullptr)) {
                bes.push_back({ b, ggml_backend_dev_name(d) });
            }
        }
    }

    for (auto & [be, bname] : bes) {
        test_1_cross_tokenizer_distill(be, bname.c_str());
        test_2_moe_submoe_stage1(be, bname.c_str());
        test_3_healing_lora_merge_parity(be, bname.c_str());
    }

    for (auto & [be, _] : bes) {
        ggml_backend_free(be);
    }

    if (g_fail) {
        printf("test-lbqat-moe-pipeline: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-lbqat-moe-pipeline: ALL OK\n");
    return 0;
}
