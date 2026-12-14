// GLM-5.3 MoE Scale Architecture Validation + Stage-3 OPD/RLVR + Cross-Tokenizer + Tequila Parity Test
//
// Validates:
//   [G1] GLM-5.3-scale MoE pipeline (n_expert=256, top_k=8, n_groups=16 Sub-MoE clusters,
//        d_model=64, d_ff=128, n_tok=64): full 256-expert routing, 16-group Sub-MoE clustering,
//        AGQ Cholesky whitening, FP8 E4M3FN latent packing (100% sign preservation & compression),
//        Stage-1 error-compensating QAT, and FP32-merged Healing LoRA parity.
//   [G2] Stage-3 On-Policy Distillation (OPD) + DAPO / Dr.GRPO + UTF-8 JSON/tool-call & math
//        RLVR verifiers + --stop-token-boost gradient scaling & zero prompt drift end-to-end.
//   [G3] Cross-tokenizer UTF-8 byte-span alignment, Top-K projection with exact tail folding,
//        differentiable ULD W1 + projected KL convergence, and Tequila 1.58-bit (TQ1_58)
//        export vs ggml ternary-linear parity + ParetoQ monotonic MSE ladder.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "llama-lbqat-moe.h"
#include "llama-rlvr.h"
#include "llama-cross-tok.h"
#include "llama-tequila.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

static int g_fail = 0;
#define CHECK(cond, ...) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s -- ", __FILE__, __LINE__, #cond); \
        fprintf(stderr, __VA_ARGS__); \
        fprintf(stderr, "\n"); \
        g_fail++; \
    } \
} while (0)

static std::vector<float> host_log_softmax_cols(const std::vector<float> & logits, int64_t V, int64_t T) {
    std::vector<float> lp((size_t) (V * T), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        float mx = logits[(size_t) (t * V)];
        for (int64_t v = 1; v < V; ++v) mx = std::max(mx, logits[(size_t) (t * V + v)]);
        double sum = 0.0;
        for (int64_t v = 0; v < V; ++v) sum += std::exp((double) (logits[(size_t) (t * V + v)] - mx));
        const double lse = (double) mx + std::log(sum);
        for (int64_t v = 0; v < V; ++v) lp[(size_t) (t * V + v)] = (float) ((double) logits[(size_t) (t * V + v)] - lse);
    }
    return lp;
}

// =================================================================================================
// [G1] GLM-5.3 MoE Scale Architecture Validation (256 experts, top-8, 16 Sub-MoE clusters)
// =================================================================================================

static void test_g1_glm53_moe_scale(const std::vector<std::pair<ggml_backend_t, std::string>> & backends) {
    printf("[G1] GLM-5.3 MoE scale validation (E=256, top_k=8, groups=16, d=64, ff=128, tok=64)\n");

    const int64_t n_expert    = 256;
    const int64_t top_k       = 8;
    const int64_t n_groups    = 16;
    const int64_t d_model     = 64;
    const int64_t d_ff        = 128;
    const int64_t d_ff_shared = 64;
    const int64_t n_tok       = 64;
    const int64_t rank_shared = 4;
    const int64_t rank_expert = 2;

    std::mt19937_64 rng(20260503ull);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.85f, 1.15f);

    // 1. Construct realistic GLM-5.3-scale dense MoE teacher with 16 functional expert clusters + shared expert
    llama_lb_moe_dense_teacher teacher;
    teacher.d_model           = d_model;
    teacher.d_ff              = d_ff;
    teacher.n_expert          = n_expert;
    teacher.top_k             = top_k;
    teacher.has_shared_expert = true;
    teacher.d_ff_shared       = d_ff_shared;
    teacher.router_w.resize((size_t) (n_expert * d_model));
    teacher.W_gate.resize((size_t) (n_expert * d_ff * d_model));
    teacher.W_up.resize((size_t) (n_expert * d_ff * d_model));
    teacher.W_down.resize((size_t) (n_expert * d_model * d_ff));
    teacher.shared_gate_w.resize((size_t) (d_ff_shared * d_model));
    teacher.shared_up_w.resize((size_t) (d_ff_shared * d_model));
    teacher.shared_down_w.resize((size_t) (d_model * d_ff_shared));

    const float r_sc = 1.0f / std::sqrt((float) d_model);
    for (float & v : teacher.router_w) v = nd(rng) * r_sc;

    auto fill_clustered = [&](std::vector<float> & W, int64_t rows, int64_t cols) {
        const int64_t mat_sz = rows * cols;
        const float sc = 1.0f / std::sqrt((float) cols);
        std::vector<float> bases((size_t) (n_groups * mat_sz));
        for (float & v : bases) v = nd(rng) * sc;
        for (int64_t e = 0; e < n_expert; ++e) {
            const int64_t c = e % n_groups;
            const float alpha = ud(rng);
            const float * bc = bases.data() + (size_t) (c * mat_sz);
            float * dst = W.data() + (size_t) (e * mat_sz);
            for (int64_t i = 0; i < mat_sz; ++i) {
                dst[i] = alpha * bc[i] + 0.25f * nd(rng) * sc;
            }
        }
    };
    fill_clustered(teacher.W_gate, d_ff,    d_model);
    fill_clustered(teacher.W_up,   d_ff,    d_model);
    fill_clustered(teacher.W_down, d_model, d_ff);

    const float s_in  = 1.0f / std::sqrt((float) d_model);
    const float s_mid = 1.0f / std::sqrt((float) d_ff_shared);
    for (float & v : teacher.shared_gate_w) v = nd(rng) * s_in;
    for (float & v : teacher.shared_up_w)   v = nd(rng) * s_in;
    for (float & v : teacher.shared_down_w) v = nd(rng) * s_mid;

    std::vector<float> X_teacher((size_t) (n_tok * d_model));
    for (float & v : X_teacher) v = nd(rng);
    // Upstream quantization drift injected into X_student to verify error-compensating Stage-1 QAT
    std::vector<float> X_student = X_teacher;
    for (float & v : X_student) v += 0.12f * nd(rng);

    // 2. Verify full 256-expert top-8 routing invariants
    const auto route = llama_moe_route_host(X_teacher.data(), teacher.router_w.data(), n_tok, d_model, n_expert, top_k);
    CHECK((int64_t) route.topk_ids.size() == n_tok * top_k, "routing ids size mismatch");
    CHECK((int64_t) route.topk_w.size()   == n_tok * top_k, "routing weights size mismatch");
    std::set<int32_t> unique_experts;
    for (int64_t t = 0; t < n_tok; ++t) {
        double wsum = 0.0;
        std::set<int32_t> tok_set;
        for (int64_t s = 0; s < top_k; ++s) {
            const int32_t e = route.topk_ids[(size_t) (t * top_k + s)];
            const float   w = route.topk_w[(size_t) (t * top_k + s)];
            CHECK(e >= 0 && e < n_expert, "routed expert id out of range: %d", e);
            CHECK(w > 0.0f && std::isfinite(w), "invalid routing weight %.6f", w);
            tok_set.insert(e);
            unique_experts.insert(e);
            wsum += (double) w;
        }
        CHECK((int64_t) tok_set.size() == top_k, "duplicate expert in top-8 routing at token %lld", (long long) t);
        CHECK(std::fabs(wsum - 1.0) < 1e-5, "top-8 routing weights must sum to 1.0, got %.6f", wsum);
    }
    CHECK(unique_experts.size() >= 128u, "expected broad 256-expert routing coverage (>=128), got %zu", unique_experts.size());

    // 3. Initialize with 16-group Sub-MoE clustering + AGQ Cholesky whitening
    llama_lb_moe_init_cfg init_cfg;
    init_cfg.rank_expert      = rank_expert;
    init_cfg.rank_shared      = rank_shared;
    init_cfg.n_groups         = n_groups;
    init_cfg.residual         = false;
    init_cfg.use_agq_cholesky = true;
    init_cfg.refine_hg        = 1;
    init_cfg.seed             = 1337ull;

    const auto t_init0 = std::chrono::steady_clock::now();
    const llama_lb_moe_layer base_layer = llama_lb_moe_init_from_teacher(teacher, X_teacher.data(), n_tok, init_cfg);
    const auto t_init1 = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t_init1 - t_init0).count();

    CHECK(base_layer.n_expert == n_expert && base_layer.top_k == top_k && base_layer.n_groups == n_groups,
          "layer metadata mismatch: E=%lld K=%lld G=%lld",
          (long long) base_layer.n_expert, (long long) base_layer.top_k, (long long) base_layer.n_groups);

    auto check_submoe_proj = [&](const llama_lb_moe_proj_host & p, const char * name) {
        CHECK((int64_t) p.shared_paths.size() == n_groups, "%s shared_paths size != 16", name);
        CHECK((int64_t) p.shared_alpha.size() == n_expert, "%s shared_alpha size != 256", name);
        CHECK((int64_t) p.expert_paths.size() == n_expert, "%s expert_paths size != 256", name);
        CHECK((int64_t) p.group_ids.size()    == n_expert, "%s group_ids size != 256", name);
        std::vector<int> counts((size_t) n_groups, 0);
        for (int32_t g : p.group_ids) {
            CHECK(g >= 0 && g < n_groups, "%s group_id out of range: %d", name, g);
            if (g >= 0 && g < n_groups) counts[(size_t) g]++;
        }
        int non_empty = 0;
        for (int c : counts) if (c > 0) ++non_empty;
        CHECK(non_empty == n_groups, "%s expected all 16 Sub-MoE clusters non-empty, got %d", name, non_empty);
    };
    check_submoe_proj(base_layer.gate_proj, "gate_proj");
    check_submoe_proj(base_layer.up_proj,   "up_proj");
    check_submoe_proj(base_layer.down_proj, "down_proj");

    // 4. FP8 E4M3FN live latent packing across all 256 experts + 16 shared bases
    llama_lb_moe_layer fp8_layer = base_layer;
    size_t f32_bytes = 0, bf16_bytes = 0, fp8_total_bytes = 0;
    uint64_t nz_cnt = 0, sign_ok = 0;
    double err2 = 0.0, ref2 = 0.0;
    auto pack_check = [&](std::vector<float> & mat, int64_t rows, int64_t cols) {
        const bool per_row = (cols >= 32);
        const auto pk  = llama_fp8_e4m3_pack_latents(mat.data(), rows, cols, per_row, /*optimize_scale=*/true);
        const auto rec = llama_fp8_e4m3_unpack_latents(pk);
        f32_bytes       += mat.size() * sizeof(float);
        bf16_bytes      += mat.size() * sizeof(uint16_t);
        fp8_total_bytes += pk.total_bytes();
        for (size_t i = 0; i < mat.size(); ++i) {
            if (mat[i] != 0.0f) {
                ++nz_cnt;
                if ((mat[i] > 0.0f) == (rec[i] > 0.0f)) ++sign_ok;
            }
            const double d = (double) mat[i] - (double) rec[i];
            err2 += d * d;
            ref2 += (double) mat[i] * (double) mat[i];
        }
        mat = rec;
    };
    auto pack_proj = [&](llama_lb_moe_proj_host & p) {
        for (auto & sp : p.shared_paths) { pack_check(sp.u, sp.d_out, sp.r); pack_check(sp.v, sp.d_in, sp.r); }
        for (auto & el : p.expert_paths) for (auto & ep : el) { pack_check(ep.u, ep.d_out, ep.r); pack_check(ep.v, ep.d_in, ep.r); }
    };
    pack_proj(fp8_layer.gate_proj);
    pack_proj(fp8_layer.up_proj);
    pack_proj(fp8_layer.down_proj);

    const double fp8_ratio_f32  = (double) f32_bytes  / (double) std::max<size_t>(1, fp8_total_bytes);
    const double fp8_ratio_bf16 = (double) bf16_bytes / (double) std::max<size_t>(1, fp8_total_bytes);
    const double fp8_rel_frob   = std::sqrt(err2 / std::max(ref2, 1e-24));
    CHECK(sign_ok == nz_cnt, "FP8 E4M3FN sign preservation failed: %llu/%llu", (unsigned long long) sign_ok, (unsigned long long) nz_cnt);
    CHECK(fp8_rel_frob < 0.025, "FP8 E4M3FN rel Frobenius error too high: %.4f", fp8_rel_frob);
    CHECK(fp8_ratio_f32 > 3.5 && fp8_ratio_bf16 > 1.75, "FP8 compression ratio too low: %.2fx vs F32, %.2fx vs BF16", fp8_ratio_f32, fp8_ratio_bf16);

    // Exact 0.0 drift when evaluating packed 1-bit layer before vs after FP8 latent round-trip
    std::vector<float> y_base_pk, y_fp8_pk;
    base_layer.pack().eval_routed(X_student.data(), route.topk_ids.data(), route.topk_w.data(), n_tok, y_base_pk);
    fp8_layer.pack().eval_routed(X_student.data(),  route.topk_ids.data(), route.topk_w.data(), n_tok, y_fp8_pk);
    double fp8_eval_diff = 0.0;
    for (size_t i = 0; i < y_base_pk.size(); ++i) {
        fp8_eval_diff = std::max(fp8_eval_diff, std::fabs((double) y_base_pk[i] - (double) y_fp8_pk[i]));
    }
    CHECK(fp8_eval_diff == 0.0, "FP8 latent round-trip changed 1-bit packed eval by %.3g", fp8_eval_diff);

    // 5. Stage-1 error-compensating QAT on CPU (and GPU if available)
    for (const auto & [be, bname] : backends) {
        llama_lb_moe_layer work_layer = base_layer;
        llama_lb_moe_stage1_cfg s1;
        s1.steps            = 20;
        s1.lr               = 3.0e-3f;
        s1.scale_lr         = 3.0e-3f;
        s1.error_compensate = true;
        s1.comp_weight      = 1.0f;
        s1.gsq_anneal       = true;
        s1.ste.seed         = 777u;

        const auto ts0 = std::chrono::steady_clock::now();
        const auto res = llama_lb_moe_stage1_step(work_layer, teacher, X_teacher.data(), X_student.data(), n_tok, s1, be);
        const auto ts1 = std::chrono::steady_clock::now();
        const double train_ms = std::chrono::duration<double, std::milli>(ts1 - ts0).count();

        CHECK(std::isfinite(res.loss_first) && std::isfinite(res.loss_last), "[%s] non-finite Stage-1 loss", bname.c_str());
        CHECK(res.loss_last < res.loss_first, "[%s] Stage-1 loss did not decrease: %.5f -> %.5f", bname.c_str(), res.loss_first, res.loss_last);
        CHECK(res.rel_mse_after < res.rel_mse_before, "[%s] Stage-1 RelMSE did not drop: %.5f -> %.5f", bname.c_str(), res.rel_mse_before, res.rel_mse_after);
        CHECK(res.cos_after > res.cos_before, "[%s] Stage-1 cosine did not improve: %.5f -> %.5f", bname.c_str(), res.cos_before, res.cos_after);
        CHECK(res.cum_rel_err_after < res.cum_rel_err_before,
              "[%s] Stage-1 error compensation failed to reduce cumulative error: %.5f -> %.5f",
              bname.c_str(), res.cum_rel_err_before, res.cum_rel_err_after);

        // 6. Healing LoRA on shared dense expert: ggml forward vs FP32-merged dense forward parity
        const int64_t lora_rank = 8;
        llama_healing_lora lora = llama_healing_lora_init(d_ff_shared, d_model, lora_rank, 16.0f, 909u);
        for (float & v : lora.B) v = 0.05f * nd(rng);
        const auto y_host_unmerged = llama_healing_lora_forward_host(teacher.shared_gate_w.data(), lora, X_student.data(), n_tok);
        const auto W_merged        = llama_healing_lora_merge_fp32(teacher.shared_gate_w.data(), lora);

        ggml_context * ctx = ggml_init({ 64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false) + 4096, nullptr, true });
        ggml_tensor * gw = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_model, d_ff_shared); ggml_set_input(gw);
        ggml_tensor * ga = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_model, lora_rank);   ggml_set_input(ga);
        ggml_tensor * gb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, lora_rank, d_ff_shared); ggml_set_input(gb);
        ggml_tensor * gx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_model, n_tok);       ggml_set_input(gx);
        llama_healing_lora_ggml glora{ ga, gb, lora.scale };
        ggml_tensor * gy = llama_healing_lora_forward(ctx, gw, glora, gx);          ggml_set_output(gy);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 64, false);
        ggml_build_forward_expand(gf, gy);

        ggml_backend_t cpu_fb = ggml_backend_is_cpu(be) ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        std::vector<ggml_backend_t> bks = { be };
        if (cpu_fb) bks.push_back(cpu_fb);
        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 64, false, false);
        CHECK(ggml_backend_sched_alloc_graph(sched, gf), "[%s] healing lora graph alloc", bname.c_str());
        ggml_backend_tensor_set(gw, teacher.shared_gate_w.data(), 0, teacher.shared_gate_w.size() * sizeof(float));
        ggml_backend_tensor_set(ga, lora.A.data(), 0, lora.A.size() * sizeof(float));
        ggml_backend_tensor_set(gb, lora.B.data(), 0, lora.B.size() * sizeof(float));
        ggml_backend_tensor_set(gx, X_student.data(), 0, X_student.size() * sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "[%s] healing lora compute", bname.c_str());
        std::vector<float> y_ggml(y_host_unmerged.size());
        ggml_backend_tensor_get(gy, y_ggml.data(), 0, y_ggml.size() * sizeof(float));
        ggml_backend_sched_free(sched);
        if (cpu_fb) ggml_backend_free(cpu_fb);
        ggml_free(ctx);

        double lora_ggml_err = 0.0, lora_merge_err = 0.0;
        for (int64_t t = 0; t < n_tok; ++t) {
            for (int64_t o = 0; o < d_ff_shared; ++o) {
                double m_acc = 0.0;
                for (int64_t i = 0; i < d_model; ++i) {
                    m_acc += (double) W_merged[(size_t) (o * d_model + i)] * (double) X_student[(size_t) (t * d_model + i)];
                }
                const size_t idx = (size_t) (t * d_ff_shared + o);
                lora_ggml_err  = std::max(lora_ggml_err,  std::fabs((double) y_ggml[idx] - (double) y_host_unmerged[idx]));
                lora_merge_err = std::max(lora_merge_err, std::fabs(m_acc - (double) y_ggml[idx]));
            }
        }
        CHECK(lora_ggml_err  < 1e-4, "[%s] Healing LoRA ggml vs host mismatch %.3e", bname.c_str(), lora_ggml_err);
        CHECK(lora_merge_err < 1e-4, "[%s] Healing LoRA FP32 merge parity mismatch %.3e", bname.c_str(), lora_merge_err);

        printf("  [%s] routed=%zu/256 init=%.1fms train=%.1fms | RelMSE %.4f->%.4f cos %.4f->%.4f cumErr %.4f->%.4f | FP8 %.2fx/F32 sign=100%% | LoRA err=%.2e OK\n",
               bname.c_str(), unique_experts.size(), init_ms, train_ms,
               res.rel_mse_before, res.rel_mse_after, res.cos_before, res.cos_after,
               res.cum_rel_err_before, res.cum_rel_err_after, fp8_ratio_f32, lora_merge_err);
    }
}

// =================================================================================================
// [G2] Stage-3 OPD + DAPO / Dr.GRPO + UTF-8 JSON/Tool-Call & Math RLVR Verifiers + Stop-Token Boost
// =================================================================================================

static void test_g2_stage3_rlvr_opd(const std::vector<std::pair<ggml_backend_t, std::string>> & backends) {
    printf("[G2] Stage-3 OPD + DAPO/Dr.GRPO + UTF-8 JSON/tool/math verifiers + stop-token-boost\n");

    // 1. Verifier suite: UTF-8 JSON escapes (BMP + surrogate pair), math fractions, format/stop shaping
    llama_rlvr_format_cfg fmt;
    fmt.require_think_close = true;
    fmt.require_im_end      = true;

    // UTF-8 BMP (\u00e9 -> "é") + surrogate pair (\uD83D\uDE80 -> "🚀" F0 9F 9A 80)
    const std::string utf8_ok =
        "<think>Invoke launch_order</think>"
        "<tool_call>{\"name\":\"launch_order\",\"arguments\":{\"cafe\":\"Caf\\u00e9\",\"icon\":\"\\uD83D\\uDE80\",\"qty\":3}}</tool_call>"
        "<|im_end|>";
    const auto v_utf8 = llama_rlvr_verifier::verify_json_tool(
        utf8_ok, "launch_order", { "cafe", "icon", "qty" },
        { { "cafe", "Caf\xC3\xA9" }, { "icon", "\xF0\x9F\x9A\x80" }, { "qty", "3" } },
        &fmt);
    CHECK(v_utf8.passed && v_utf8.correctness == 1.0f && v_utf8.format_reward > 0.19f,
          "UTF-8 JSON/tool verifier failed: passed=%d corr=%.2f fmt=%.2f reason=%s",
          (int) v_utf8.passed, v_utf8.correctness, v_utf8.format_reward, v_utf8.reason.c_str());

    const auto v_bad_tool = llama_rlvr_verifier::verify_json_tool(
        "<tool_call>{\"name\":\"wrong\",\"arguments\":{\"cafe\":\"x\"}}</tool_call><|im_end|>",
        "launch_order", { "cafe" }, {}, &fmt);
    CHECK(!v_bad_tool.passed && v_bad_tool.correctness == 0.0f, "wrong tool name must fail");

    const auto v_unclosed = llama_rlvr_verifier::verify_math(
        "<think>rambling forever without closing...", "1.25", 1e-6f, &fmt);
    CHECK(!v_unclosed.passed && v_unclosed.format_reward < -0.2f,
          "unclosed <think> must receive negative format penalty, got %.3f", v_unclosed.format_reward);

    const auto v_math_frac = llama_rlvr_verifier::verify_math(
        "<think>15/12 = 5/4 = 1.25</think> \\boxed{\\frac{15}{12}}<|im_end|>", "1.25", 1e-6f, &fmt);
    CHECK(v_math_frac.passed && v_math_frac.reward > 1.19f,
          "nested fraction math verifier failed: reward=%.3f reason=%s", v_math_frac.reward, v_math_frac.reason.c_str());

    const auto v_gsm8k = llama_rlvr_verifier::verify_math("work\n#### 42<|im_end|>", "42", 1e-6f, &fmt);
    CHECK(v_gsm8k.passed, "GSM8K #### verifier failed");

    // 2. Dynamic sampling skip check on zero-variance group
    {
        llama_grpo_cfg dapo_cfg;
        dapo_cfg.algo = LLAMA_RLVR_DAPO;
        const auto zero_var = llama_grpo_compute_advantages({ 1.2f, 1.2f, 1.2f, 1.2f }, dapo_cfg);
        CHECK(zero_var.skipped, "DAPO must skip zero-variance group");
        for (float a : zero_var.advantages) CHECK(a == 0.0f, "skipped group advantage must be 0");
    }

    // 3. Build a ChatML multi-rollout batch with stop_token_boost = 4.0f and verify gradient boost + Stage-3 convergence
    constexpr int32_t V = 24;
    constexpr int32_t PAD = 0, IM_START = 1, USER = 2, ASST = 3, NL = 4, IM_END = 5, THINK_END = 6;
    const std::vector<std::vector<int32_t>> seqs = {
        // Rollout 0 (high reward, clean </think> + <|im_end|>)
        { IM_START, USER, NL, 7, 8, IM_END, IM_START, ASST, NL, 9, THINK_END, 10, 11, IM_END },
        // Rollout 1 (low reward, wrong answer)
        { IM_START, USER, NL, 7, 8, IM_END, IM_START, ASST, NL, 12, THINK_END, 13, 14, IM_END },
        // Rollout 2 (high reward, clean </think> + <|im_end|>)
        { IM_START, USER, NL, 7, 8, IM_END, IM_START, ASST, NL, 15, THINK_END, 16, 17, IM_END },
        // Rollout 3 (unclosed think, no <|im_end|>, padded)
        { IM_START, USER, NL, 7, 8, IM_END, IM_START, ASST, NL, 18, 19, 20, 21, PAD },
    };
    const std::vector<float> rewards = { v_math_frac.reward, 0.20f, v_utf8.reward, v_unclosed.reward };
    const std::vector<uint8_t> passed = { 1u, 0u, 1u, 0u };

    llama_rlvr_mask_cfg mcfg;
    mcfg.assistant_prefix_ids = { IM_START, ASST, NL };
    mcfg.im_end_id            = IM_END;
    mcfg.think_end_id         = THINK_END;
    mcfg.pad_id               = PAD;
    mcfg.stop_token_boost     = 4.0f;
    mcfg.shift_for_next_token = true;

    std::vector<std::vector<float>> masks_boost4(seqs.size()), masks_boost1(seqs.size());
    for (size_t i = 0; i < seqs.size(); ++i) {
        mcfg.stop_token_boost = 4.0f;
        auto m4 = llama_rlvr_build_assistant_mask(seqs[i], mcfg);
        m4.pop_back();
        masks_boost4[i] = std::move(m4);

        mcfg.stop_token_boost = 1.0f;
        auto m1 = llama_rlvr_build_assistant_mask(seqs[i], mcfg);
        m1.pop_back();
        masks_boost1[i] = std::move(m1);
    }

    // Verify exact 4.0x stop-token boost in masks_boost4
    CHECK(masks_boost4[0][9]  == 4.0f, "shifted </think> mask must be 4.0, got %.2f", masks_boost4[0][9]);
    CHECK(masks_boost4[0][12] == 4.0f, "shifted <|im_end|> mask must be 4.0, got %.2f", masks_boost4[0][12]);
    CHECK(masks_boost4[0][0]  == 0.0f && masks_boost4[0][7] == 0.0f, "prompt/prefix mask must be 0.0");

    // Verify --stop-token-boost produces exact 4x gradient magnitude on <|im_end|> position in ggml autodiff
    {
        ggml_backend_t cpu = backends[0].first;
        const int64_t T0 = (int64_t) masks_boost4[0].size();
        std::vector<int32_t> tgt0((size_t) T0);
        for (int64_t t = 0; t < T0; ++t) tgt0[(size_t) t] = seqs[0][(size_t) (t + 1)];

        auto grad_norm_at = [&](const std::vector<float> & mask_vec, int64_t pos) -> double {
            ggml_context * pc = ggml_init({ 8 * ggml_tensor_overhead() + 512, nullptr, true });
            ggml_tensor * sl = ggml_new_tensor_2d(pc, GGML_TYPE_F32, V, T0);
            ggml_set_param(sl);
            ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, cpu);
            std::vector<float> l0((size_t) (V * T0), 0.1f);
            ggml_backend_tensor_set(sl, l0.data(), 0, l0.size() * sizeof(float));

            ggml_context * gc = ggml_init({ 512 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(512, true) + 16384, nullptr, true });
            ggml_tensor * gi = ggml_new_tensor_1d(gc, GGML_TYPE_I32, T0); ggml_set_input(gi);
            ggml_tensor * gm = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T0); ggml_set_input(gm);
            ggml_tensor * loss = llama_rlvr_masked_sft_loss(gc, sl, gi, gm, /*normalizer=*/1.0f);
            ggml_set_output(loss);
            ggml_set_loss(loss);
            ggml_cgraph * gf = ggml_new_graph_custom(gc, 512, true);
            ggml_build_forward_expand(gf, loss);
            ggml_cgraph * gb = ggml_graph_dup(gc, gf, false);
            ggml_build_backward_expand(gc, gb, nullptr, GGML_TYPE_F32, nullptr);

            ggml_backend_sched_t sched = ggml_backend_sched_new(&cpu, nullptr, 1, 512, false, false);
            ggml_backend_sched_alloc_graph(sched, gb);
            ggml_backend_tensor_set(gi, tgt0.data(), 0, tgt0.size() * sizeof(int32_t));
            ggml_backend_tensor_set(gm, mask_vec.data(), 0, mask_vec.size() * sizeof(float));
            const float one = 1.0f;
            ggml_backend_tensor_set(ggml_graph_get_grad(gb, loss), &one, 0, sizeof(float));
            ggml_backend_sched_graph_compute(sched, gb);

            std::vector<float> gbuf((size_t) (V * T0), 0.0f);
            ggml_backend_tensor_get(ggml_graph_get_grad(gb, sl), gbuf.data(), 0, gbuf.size() * sizeof(float));
            double sq = 0.0;
            for (int32_t v = 0; v < V; ++v) sq += (double) gbuf[(size_t) (pos * V + v)] * (double) gbuf[(size_t) (pos * V + v)];

            ggml_backend_sched_free(sched);
            ggml_free(gc);
            ggml_backend_buffer_free(pb);
            ggml_free(pc);
            return std::sqrt(sq);
        };
        const double g_stop_1 = grad_norm_at(masks_boost1[0], 12);
        const double g_stop_4 = grad_norm_at(masks_boost4[0], 12);
        const double g_prm_4  = grad_norm_at(masks_boost4[0], 2);
        CHECK(g_prm_4 == 0.0, "prompt token gradient must be exact 0.0, got %.3e", g_prm_4);
        CHECK(std::fabs((g_stop_4 / std::max(g_stop_1, 1e-12)) - 4.0) < 1e-4,
              "stop-token-boost=4.0 must scale <|im_end|> grad by 4x, got %.4fx", g_stop_4 / std::max(g_stop_1, 1e-12));
    }

    // 4. End-to-end differentiable Stage-3 OPD + DAPO and OPD + Dr.GRPO training on CPU & GPU
    const llama_rlvr_algo algos[2] = { LLAMA_RLVR_DAPO, LLAMA_RLVR_DR_GRPO };
    const char * algo_names[2]          = { "dapo", "dr_grpo" };

    for (const auto & [be, bname] : backends) {
        ggml_backend_t cpu_fb = ggml_backend_is_cpu(be) ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        std::vector<ggml_backend_t> bks = { be };
        if (cpu_fb) bks.push_back(cpu_fb);

        for (int ai = 0; ai < 2; ++ai) {
            llama_grpo_cfg gcfg;
            gcfg.algo             = algos[ai];
            gcfg.kl_beta          = 0.04f;
            gcfg.dynamic_sampling = true;

            const auto grp = llama_grpo_compute_advantages(rewards, gcfg);
            CHECK(!grp.skipped, "[%s/%s] mixed-reward group must not be skipped", bname.c_str(), algo_names[ai]);

            std::vector<float> flat_adv, flat_w, flat_opd_mask;
            std::vector<int32_t> flat_ids;
            std::vector<uint8_t> flat_pass, flat_prompt;
            llama_grpo_pack_group_weights(grp, masks_boost4, gcfg, flat_adv, flat_w);
            for (size_t i = 0; i < seqs.size(); ++i) {
                for (size_t t = 0; t < masks_boost4[i].size(); ++t) {
                    flat_ids.push_back(seqs[i][t + 1]);
                    flat_opd_mask.push_back(masks_boost4[i][t]);
                    flat_pass.push_back(passed[i]);
                    flat_prompt.push_back(masks_boost4[i][t] == 0.0f ? 1u : 0u);
                }
            }
            const int64_t T = (int64_t) flat_ids.size();

            std::mt19937_64 rng(9911ull + (uint64_t) ai);
            std::normal_distribution<float> nd(0.0f, 0.3f);
            std::vector<float> init_l((size_t) (V * T));
            for (float & v : init_l) v = nd(rng);
            std::vector<float> teacher_l = init_l;
            for (int64_t t = 0; t < T; ++t) {
                if (flat_opd_mask[(size_t) t] > 0.0f) {
                    teacher_l[(size_t) (t * V + flat_ids[(size_t) t])] += flat_pass[(size_t) t] ? 2.5f : -1.0f;
                }
            }

            const auto lp0_all = host_log_softmax_cols(init_l, V, T);
            std::vector<float> old_lp((size_t) T);
            for (int64_t t = 0; t < T; ++t) old_lp[(size_t) t] = lp0_all[(size_t) (t * V + flat_ids[(size_t) t])];

            auto mean_pass_prob = [&](const std::vector<float> & logits) {
                const auto lpa = host_log_softmax_cols(logits, V, T);
                double num = 0.0, den = 0.0;
                for (int64_t t = 0; t < T; ++t) {
                    if (flat_opd_mask[(size_t) t] > 0.0f && flat_pass[(size_t) t]) {
                        num += (double) flat_opd_mask[(size_t) t] * std::exp((double) lpa[(size_t) (t * V + flat_ids[(size_t) t])]);
                        den += (double) flat_opd_mask[(size_t) t];
                    }
                }
                return num / std::max(den, 1e-12);
            };
            const double p_before = mean_pass_prob(init_l);

            ggml_context * pc = ggml_init({ 8 * ggml_tensor_overhead() + 512, nullptr, true });
            ggml_tensor * sl = ggml_new_tensor_2d(pc, GGML_TYPE_F32, V, T);
            ggml_set_param(sl);
            ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, be);
            std::vector<float> w_host = init_l, am(w_host.size(), 0.0f), av(w_host.size(), 0.0f), gbuf(w_host.size(), 0.0f);
            ggml_backend_tensor_set(sl, w_host.data(), 0, w_host.size() * sizeof(float));

            llama_opd_cfg opd_cfg;
            opd_cfg.mode = LLAMA_OPD_RKL;
            const float opd_weight = 0.5f;
            const int n_steps = 18;
            double tot_first = 0.0, tot_last = 0.0, opd_first = 0.0, opd_last = 0.0, kl_last = 0.0;

            for (int step = 0; step < n_steps; ++step) {
                const size_t max_nodes = 2048;
                ggml_context * gc = ggml_init({ 2048 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(max_nodes, true) + 32768, nullptr, true });
                ggml_tensor * g_ids  = ggml_new_tensor_1d(gc, GGML_TYPE_I32, T);    ggml_set_input(g_ids);
                ggml_tensor * g_old  = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T);    ggml_set_input(g_old);
                ggml_tensor * g_ref  = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T);    ggml_set_input(g_ref);
                ggml_tensor * g_adv  = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T);    ggml_set_input(g_adv);
                ggml_tensor * g_w    = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T);    ggml_set_input(g_w);
                ggml_tensor * g_tlog = ggml_new_tensor_2d(gc, GGML_TYPE_F32, V, T); ggml_set_input(g_tlog);
                ggml_tensor * g_omsk = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T);    ggml_set_input(g_omsk);

                ggml_tensor * kl_t   = nullptr;
                ggml_tensor * l_grpo = llama_grpo_loss(gc, sl, g_ids, g_old, g_ref, g_adv, g_w, gcfg, 1.0f, nullptr, &kl_t);
                ggml_tensor * l_opd  = llama_opd_loss(gc, sl, g_tlog, g_omsk, opd_cfg, g_ids);
                ggml_tensor * l_tot  = ggml_add(gc, l_grpo, ggml_scale(gc, l_opd, opd_weight));
                ggml_set_output(l_tot);
                ggml_set_output(l_opd);
                if (kl_t) ggml_set_output(kl_t);
                ggml_set_loss(l_tot);

                ggml_cgraph * gf = ggml_new_graph_custom(gc, max_nodes, true);
                ggml_build_forward_expand(gf, l_tot);
                ggml_cgraph * gb = ggml_graph_dup(gc, gf, false);
                ggml_build_backward_expand(gc, gb, nullptr, GGML_TYPE_F32, nullptr);

                ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), max_nodes, false, false);
                CHECK(ggml_backend_sched_alloc_graph(sched, gb), "[%s/%s] alloc", bname.c_str(), algo_names[ai]);
                ggml_backend_tensor_set(g_ids,  flat_ids.data(),      0, flat_ids.size() * sizeof(int32_t));
                ggml_backend_tensor_set(g_old,  old_lp.data(),        0, old_lp.size() * sizeof(float));
                ggml_backend_tensor_set(g_ref,  old_lp.data(),        0, old_lp.size() * sizeof(float));
                ggml_backend_tensor_set(g_adv,  flat_adv.data(),      0, flat_adv.size() * sizeof(float));
                ggml_backend_tensor_set(g_w,    flat_w.data(),        0, flat_w.size() * sizeof(float));
                ggml_backend_tensor_set(g_tlog, teacher_l.data(),     0, teacher_l.size() * sizeof(float));
                ggml_backend_tensor_set(g_omsk, flat_opd_mask.data(), 0, flat_opd_mask.size() * sizeof(float));
                const float one = 1.0f;
                ggml_backend_tensor_set(ggml_graph_get_grad(gb, l_tot), &one, 0, sizeof(float));
                CHECK(ggml_backend_sched_graph_compute(sched, gb) == GGML_STATUS_SUCCESS, "[%s/%s] compute", bname.c_str(), algo_names[ai]);

                float lv = 0.0f, ov = 0.0f, kv = 0.0f;
                ggml_backend_tensor_get(l_tot, &lv, 0, sizeof(float));
                ggml_backend_tensor_get(l_opd, &ov, 0, sizeof(float));
                if (kl_t) ggml_backend_tensor_get(kl_t, &kv, 0, sizeof(float));
                if (step == 0) { tot_first = lv; opd_first = ov; }
                tot_last = lv; opd_last = ov; kl_last = kv;

                ggml_backend_tensor_get(ggml_graph_get_grad(gb, sl), gbuf.data(), 0, gbuf.size() * sizeof(float));
                const float lr = 0.10f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
                const float bc1 = 1.0f - std::pow(b1, (float) (step + 1));
                const float bc2 = 1.0f - std::pow(b2, (float) (step + 1));
                for (size_t i = 0; i < w_host.size(); ++i) {
                    const float gi = gbuf[i];
                    am[i] = b1 * am[i] + (1.0f - b1) * gi;
                    av[i] = b2 * av[i] + (1.0f - b2) * gi * gi;
                    w_host[i] -= lr * (am[i] / bc1) / (std::sqrt(av[i] / bc2) + eps);
                }
                ggml_backend_tensor_set(sl, w_host.data(), 0, w_host.size() * sizeof(float));

                ggml_backend_sched_free(sched);
                ggml_free(gc);
            }

            ggml_backend_buffer_free(pb);
            ggml_free(pc);

            const double p_after = mean_pass_prob(w_host);
            double prompt_drift = 0.0;
            for (int64_t t = 0; t < T; ++t) {
                if (!flat_prompt[(size_t) t]) continue;
                for (int32_t v = 0; v < V; ++v) {
                    const size_t idx = (size_t) (t * V + v);
                    prompt_drift = std::max(prompt_drift, std::fabs((double) w_host[idx] - (double) init_l[idx]));
                }
            }

            CHECK(tot_last < tot_first, "[%s/%s] Stage-3 total loss must decrease: %.4f -> %.4f", bname.c_str(), algo_names[ai], tot_first, tot_last);
            CHECK(opd_last < opd_first, "[%s/%s] Stage-3 OPD RKL must decrease: %.4f -> %.4f", bname.c_str(), algo_names[ai], opd_first, opd_last);
            CHECK(kl_last >= -1e-6,     "[%s/%s] Schulman K3 KL must be >= 0, got %.4f", bname.c_str(), algo_names[ai], kl_last);
            CHECK(p_after > p_before + 0.05, "[%s/%s] pass token prob must increase: %.4f -> %.4f", bname.c_str(), algo_names[ai], p_before, p_after);
            CHECK(prompt_drift < 1e-6,  "[%s/%s] prompt logits drifted by %.3e", bname.c_str(), algo_names[ai], prompt_drift);

            printf("  [%s/%s] loss %.4f->%.4f opd %.4f->%.4f kl=%.4f | pass_prob %.3f->%.3f prompt_drift=%.1e OK\n",
                   bname.c_str(), algo_names[ai], tot_first, tot_last, opd_first, opd_last, kl_last, p_before, p_after, prompt_drift);
        }

        if (cpu_fb) ggml_backend_free(cpu_fb);
    }
}

// =================================================================================================
// [G3] Cross-Tokenizer Top-K Projection + ULD Loss + Tequila 1.58-bit TQ1_58 Export Parity
// =================================================================================================

static void test_g3_xtok_and_tequila(const std::vector<std::pair<ggml_backend_t, std::string>> & backends) {
    printf("[G3] Cross-tokenizer Top-K projection + ULD loss + Tequila 1.58-bit TQ1_58 export parity\n");

    // 1. Multi-byte UTF-8 (Chinese + ASCII code) span alignment
    // Document: "你好 world\nreturn 42"
    const std::vector<std::string> t_pieces = { "", "\xE4\xBD\xA0\xE5\xA5\xBD", " world", "\n", "return", " 42" };
    const std::vector<std::string> s_pieces = { "", "\xE4\xBD\xA0", "\xE5\xA5\xBD", " wo", "rld\n", "return", " 4", "2" };
    const auto align = llama_xtok_align_spans(
        llama_xtok_spans_from_pieces(t_pieces),
        llama_xtok_spans_from_pieces(s_pieces));
    CHECK(align.exact_mask[0] == 0, "BOS not exact");
    CHECK(align.exact_mask[1] == 0 && align.teacher_pos[1] == 1, "split CJK byte span should cover teacher pos 1");
    CHECK(align.exact_mask[2] == 1 && align.teacher_pos[2] == 1, "end of CJK phrase should exact-align to teacher pos 1");
    CHECK(align.exact_mask[4] == 1 && align.teacher_pos[4] == 3, "end of 'rld\\n' should exact-align to teacher pos 3");
    CHECK(align.exact_mask[5] == 1 && align.teacher_pos[5] == 4, "'return' should exact-align to teacher pos 4");
    CHECK(align.exact_mask[7] == 1 && align.teacher_pos[7] == 5, "end of ' 42' should exact-align to teacher pos 5");

    // 2. Cross-tokenizer BPE <-> SPM vocabulary bridge + Top-K projection with duplicate merge & tail folding
    const std::vector<std::string> t_vocab = {
        "\xC4\xA0world",      // 0 -> " world"
        "\xC4\x8A",           // 1 -> "\n"
        "return",             // 2 -> "return"
        " world",             // 3 -> duplicate " world" (merges with 0!)
        "<glm_special>",      // 4 -> unmapped
        "\xE4\xBD\xA0\xE5\xA5\xBD", // 5 -> "你好"
    };
    const std::vector<std::string> s_vocab = {
        "<pad>",              // 0
        "\xE2\x96\x81world",  // 1 -> " world"
        "\n",                 // 2 -> "\n"
        "return",             // 3 -> "return"
        "\xE4\xBD\xA0\xE5\xA5\xBD", // 4 -> "你好"
        "other_a",            // 5
        "other_b",            // 6
        "other_c",            // 7
    };
    const auto bridge = llama_xtok_build_vocab_bridge(t_vocab, s_vocab);
    CHECK(bridge.t2s[0] == 1 && bridge.t2s[3] == 1, "BPE 'Ġworld' and ' world' must both map to SPM '▁world' (1)");
    CHECK(bridge.t2s[1] == 2 && bridge.t2s[2] == 3 && bridge.t2s[5] == 4 && bridge.t2s[4] == -1, "vocab bridge mapping mismatch");

    const int64_t T_x = 4, K_x = 4, V_s = (int64_t) s_vocab.size();
    const int32_t ids_T[T_x * K_x] = {
        0, 3, 4, 2,   // pos 0: sid1=0.45+0.15=0.60, unmapped=0.20, sid3=0.10, tail=0.10 -> folded_tail=0.30
        5, 1, 2, 4,   // pos 1: sid4=0.50, sid2=0.25, sid3=0.10, unmapped=0.05, tail=0.10 -> folded_tail=0.15
        2, 0, 1, 5,   // pos 2: all mapped, tail=0.08
        4, 4, 4, 1,   // pos 3: mostly unmapped -> mapped=0.02 < 0.05 -> valid=0
    };
    const float probs_T[T_x * K_x] = {
        0.45f, 0.15f, 0.20f, 0.10f,
        0.50f, 0.25f, 0.10f, 0.05f,
        0.40f, 0.30f, 0.12f, 0.10f,
        0.50f, 0.30f, 0.15f, 0.02f,
    };
    const auto proj = llama_xtok_project_topk(bridge, ids_T, probs_T, nullptr, T_x, K_x, 0.05f);
    CHECK(proj.student_ids[0] == 1 && std::fabs(proj.student_probs[0] - 0.60f) < 1e-6f, "duplicate merge mismatch");
    CHECK(std::fabs(proj.student_tail[0] - 0.30f) < 1e-6f, "tail folding pos 0 mismatch: %.5f", proj.student_tail[0]);
    CHECK(proj.valid_mask[0] == 1 && proj.valid_mask[1] == 1 && proj.valid_mask[2] == 1 && proj.valid_mask[3] == 0, "valid_mask mismatch");
    for (int64_t p = 0; p < T_x; ++p) {
        double s = proj.student_tail[(size_t) p];
        for (int64_t k = 0; k < K_x; ++k) s += proj.student_probs[(size_t) (p * K_x + k)];
        CHECK(std::fabs(s - 1.0) < 1e-5, "projected probability conservation failed at pos %lld: sum=%.6f", (long long) p, s);
    }

    const auto uld_tgt = llama_xtok_prepare_uld_targets(probs_T, nullptr, T_x, K_x);
    std::vector<float> valid_f((size_t) T_x);
    for (int64_t t = 0; t < T_x; ++t) valid_f[(size_t) t] = (float) proj.valid_mask[(size_t) t];

    // 3. Tequila 1.58-bit TQ1_58 export + pack/unpack + ggml ternary-linear parity + ParetoQ MSE ladder
    const int64_t d_out = 128, d_in = 256;
    const size_t  N_tq  = (size_t) d_out * (size_t) d_in;
    const float   tq_lam = 1e-3f;
    std::mt19937_64 rng_tq(4242ull);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> W_tq(N_tq), x_tq((size_t) d_in);
    for (float & v : W_tq) v = nd(rng_tq) / std::sqrt((float) d_in);
    for (float & v : x_tq) v = nd(rng_tq);

    const auto tq_exp = llama_tequila_export_ternary(W_tq.data(), d_out, d_in, tq_lam, 1e-6f, /*per_row_scale=*/true);
    const auto tq_unp = llama_tequila_unpack_trits(tq_exp.packed.data(), tq_exp.packed.size(), N_tq);
    size_t trit_err = 0;
    for (size_t i = 0; i < N_tq; ++i) if (tq_unp[i] != tq_exp.trits[i]) ++trit_err;
    const double tq_bpw = 8.0 * (double) tq_exp.packed.size() / (double) N_tq;
    CHECK(trit_err == 0, "TQ1_58 pack/unpack had %zu trit mismatches", trit_err);
    CHECK(std::fabs(tq_bpw - 1.60) < 0.01, "expected TQ1_58 ~1.60 bpw, got %.4f", tq_bpw);

    std::vector<float> y_tq((size_t) d_out, 0.0f);
    llama_tequila_tq158_matvec(tq_exp, x_tq.data(), y_tq.data(), /*include_dead_bias=*/true);

    // ParetoQ monotonic MSE reduction across 1 -> 1.58 -> 2 -> 3 -> 4 bit
    const double mse_1b = llama_paretoq_quantize_host(W_tq.data(), d_out, d_in, PARETOQ_1BIT).mse;
    const double mse_t  = llama_paretoq_quantize_host(W_tq.data(), d_out, d_in, PARETOQ_1_58BIT).mse;
    const double mse_2b = llama_paretoq_quantize_host(W_tq.data(), d_out, d_in, PARETOQ_2BIT).mse;
    const double mse_3b = llama_paretoq_quantize_host(W_tq.data(), d_out, d_in, PARETOQ_3BIT).mse;
    const double mse_4b = llama_paretoq_quantize_host(W_tq.data(), d_out, d_in, PARETOQ_4BIT).mse;
    CHECK(mse_1b > mse_t && mse_t > mse_2b && mse_2b > mse_3b && mse_3b > mse_4b,
          "ParetoQ MSE not strictly monotonic: %.5g > %.5g > %.5g > %.5g > %.5g", mse_1b, mse_t, mse_2b, mse_3b, mse_4b);

    // 4. Backend tests (CPU + GPU): ULD + Projected-KL convergence AND ggml Tequila ternary-linear vs TQ1_58 parity
    for (const auto & [be, bname] : backends) {
        ggml_backend_t cpu_fb = ggml_backend_is_cpu(be) ? nullptr : ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        std::vector<ggml_backend_t> bks = { be };
        if (cpu_fb) bks.push_back(cpu_fb);

        // 4a. Combined ULD + Projected-KL optimization convergence
        {
            ggml_context * pc = ggml_init({ 8 * ggml_tensor_overhead() + 512, nullptr, true });
            ggml_tensor * sl = ggml_new_tensor_2d(pc, GGML_TYPE_F32, V_s, T_x);
            ggml_set_param(sl);
            ggml_backend_buffer_t pb = ggml_backend_alloc_ctx_tensors(pc, be);
            std::vector<float> w_host((size_t) (V_s * T_x), 0.0f), am(w_host.size(), 0.0f), av(w_host.size(), 0.0f), gbuf(w_host.size(), 0.0f);
            ggml_backend_tensor_set(sl, w_host.data(), 0, w_host.size() * sizeof(float));

            double uld_first = 0.0, uld_last = 0.0, kl_first = 0.0, kl_last = 0.0;
            for (int step = 0; step < 30; ++step) {
                const size_t max_nodes = 1024;
                ggml_context * gc = ggml_init({ 1024 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(max_nodes, true) + 16384, nullptr, true });
                ggml_tensor * g_usort = ggml_new_tensor_2d(gc, GGML_TYPE_F32, K_x, T_x); ggml_set_input(g_usort);
                ggml_tensor * g_utail = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T_x);      ggml_set_input(g_utail);
                ggml_tensor * g_pids  = ggml_new_tensor_2d(gc, GGML_TYPE_I32, K_x, T_x); ggml_set_input(g_pids);
                ggml_tensor * g_pprob = ggml_new_tensor_2d(gc, GGML_TYPE_F32, K_x, T_x); ggml_set_input(g_pprob);
                ggml_tensor * g_ptail = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T_x);      ggml_set_input(g_ptail);
                ggml_tensor * g_rmask = ggml_new_tensor_1d(gc, GGML_TYPE_F32, T_x);      ggml_set_input(g_rmask);

                ggml_tensor * l_uld = llama_xtok_uld_loss(gc, sl, g_usort, g_utail, nullptr, 1.0f);
                ggml_tensor * l_kl  = llama_xtok_projected_kl_loss(gc, sl, g_pids, g_pprob, g_ptail, g_rmask, 1.0f);
                ggml_tensor * l_tot = ggml_add(gc, l_uld, l_kl);
                ggml_set_output(l_tot);
                ggml_set_output(l_uld);
                ggml_set_output(l_kl);
                ggml_set_loss(l_tot);

                ggml_cgraph * gf = ggml_new_graph_custom(gc, max_nodes, true);
                ggml_build_forward_expand(gf, l_tot);
                ggml_cgraph * gb = ggml_graph_dup(gc, gf, false);
                ggml_build_backward_expand(gc, gb, nullptr, GGML_TYPE_F32, nullptr);

                ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), max_nodes, false, false);
                CHECK(ggml_backend_sched_alloc_graph(sched, gb), "[%s] xtok alloc", bname.c_str());
                ggml_backend_tensor_set(g_usort, uld_tgt.sorted_probs.data(), 0, uld_tgt.sorted_probs.size() * sizeof(float));
                ggml_backend_tensor_set(g_utail, uld_tgt.tail.data(),         0, uld_tgt.tail.size() * sizeof(float));
                ggml_backend_tensor_set(g_pids,  proj.student_ids.data(),     0, proj.student_ids.size() * sizeof(int32_t));
                ggml_backend_tensor_set(g_pprob, proj.student_probs.data(),   0, proj.student_probs.size() * sizeof(float));
                ggml_backend_tensor_set(g_ptail, proj.student_tail.data(),    0, proj.student_tail.size() * sizeof(float));
                ggml_backend_tensor_set(g_rmask, valid_f.data(),              0, valid_f.size() * sizeof(float));
                const float one = 1.0f;
                ggml_backend_tensor_set(ggml_graph_get_grad(gb, l_tot), &one, 0, sizeof(float));
                CHECK(ggml_backend_sched_graph_compute(sched, gb) == GGML_STATUS_SUCCESS, "[%s] xtok compute", bname.c_str());

                float uv = 0.0f, kv = 0.0f;
                ggml_backend_tensor_get(l_uld, &uv, 0, sizeof(float));
                ggml_backend_tensor_get(l_kl,  &kv, 0, sizeof(float));
                if (step == 0) { uld_first = uv; kl_first = kv; }
                uld_last = uv; kl_last = kv;

                ggml_backend_tensor_get(ggml_graph_get_grad(gb, sl), gbuf.data(), 0, gbuf.size() * sizeof(float));
                const float lr = 0.15f, b1 = 0.9f, b2 = 0.999f, eps = 1e-8f;
                const float bc1 = 1.0f - std::pow(b1, (float) (step + 1));
                const float bc2 = 1.0f - std::pow(b2, (float) (step + 1));
                for (size_t i = 0; i < w_host.size(); ++i) {
                    const float gi = gbuf[i];
                    am[i] = b1 * am[i] + (1.0f - b1) * gi;
                    av[i] = b2 * av[i] + (1.0f - b2) * gi * gi;
                    w_host[i] -= lr * (am[i] / bc1) / (std::sqrt(av[i] / bc2) + eps);
                }
                ggml_backend_tensor_set(sl, w_host.data(), 0, w_host.size() * sizeof(float));
                ggml_backend_sched_free(sched);
                ggml_free(gc);
            }
            ggml_backend_buffer_free(pb);
            ggml_free(pc);

            CHECK(uld_last < uld_first * 0.5, "[%s] ULD W1 loss failed to converge: %.4f -> %.4f", bname.c_str(), uld_first, uld_last);
            CHECK(kl_last  < kl_first  * 0.5, "[%s] Projected-KL loss failed to converge: %.4f -> %.4f", bname.c_str(), kl_first, kl_last);

            // 4b. Tequila ggml ternary-linear (dynamic bias mode) vs TQ1_58 exported matvec parity
            ggml_context * tc = ggml_init({ 128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(128, false) + 8192, nullptr, true });
            ggml_tensor * gw = ggml_new_tensor_2d(tc, GGML_TYPE_F32, d_in, d_out); ggml_set_input(gw);
            ggml_tensor * gx = ggml_new_tensor_2d(tc, GGML_TYPE_F32, d_in, 1);     ggml_set_input(gx);
            llama_tequila_cfg tcfg;
            tcfg.lambda        = tq_lam;
            tcfg.eps           = 1e-6f;
            tcfg.per_row_scale = true;
            tcfg.bias_mode     = true;
            tcfg.use_ste       = true;
            tcfg.exact_f32     = true;
            ggml_tensor * gy = llama_tequila_ternary_linear(tc, gw, gx, tq_lam, 1e-6f, &tcfg);
            ggml_set_output(gy);
            ggml_cgraph * gf = ggml_new_graph_custom(tc, 128, false);
            ggml_build_forward_expand(gf, gy);

            ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 128, false, false);
            CHECK(ggml_backend_sched_alloc_graph(sched, gf), "[%s] tequila alloc", bname.c_str());
            ggml_backend_tensor_set(gw, W_tq.data(), 0, W_tq.size() * sizeof(float));
            ggml_backend_tensor_set(gx, x_tq.data(), 0, x_tq.size() * sizeof(float));
            CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS, "[%s] tequila compute", bname.c_str());
            std::vector<float> y_ggml((size_t) d_out, 0.0f);
            ggml_backend_tensor_get(gy, y_ggml.data(), 0, y_ggml.size() * sizeof(float));
            ggml_backend_sched_free(sched);
            ggml_free(tc);

            double tq_max_err = 0.0;
            for (int64_t r = 0; r < d_out; ++r) {
                tq_max_err = std::max(tq_max_err, std::fabs((double) y_ggml[(size_t) r] - (double) y_tq[(size_t) r]));
            }
            CHECK(tq_max_err < 1e-4, "[%s] Tequila TQ1_58 export vs ggml linear parity mismatch %.3e", bname.c_str(), tq_max_err);

            printf("  [%s] ULD %.4f->%.4f ProjKL %.4f->%.4f | TQ1_58 %.2f bpw ggml_parity=%.2e | ParetoQ MSE %.2e>%.2e>%.2e>%.2e>%.2e OK\n",
                   bname.c_str(), uld_first, uld_last, kl_first, kl_last, tq_bpw, tq_max_err,
                   mse_1b, mse_t, mse_2b, mse_3b, mse_4b);
        }

        if (cpu_fb) ggml_backend_free(cpu_fb);
    }
}

int main() {
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
    ggml_backend_load_all();

    std::vector<std::pair<ggml_backend_t, std::string>> backends = {
        { ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr), "CPU" }
    };
    const char * env_dev = getenv("LB_TEST_BACKEND");
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            (!env_dev || strcmp(env_dev, ggml_backend_dev_name(d)) == 0)) {
            if (ggml_backend_t b = ggml_backend_dev_init(d, nullptr)) {
                backends.push_back({ b, ggml_backend_dev_name(d) });
            }
        }
    }

    test_g1_glm53_moe_scale(backends);
    test_g2_stage3_rlvr_opd(backends);
    test_g3_xtok_and_tequila(backends);

    for (auto & [be, _] : backends) {
        ggml_backend_free(be);
    }

    if (g_fail) {
        printf("test-lbqat-moe-cli: %d FAILED\n", g_fail);
        return 1;
    }
    printf("test-lbqat-moe-cli: ALL OK\n");
    return 0;
}
