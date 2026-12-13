// tests/test-krea2-train-spike.cpp — throwaway feasibility probe (Task 1)
//
// ONE question: can ggml's autograd run through the Krea-2 graph, with a frozen
// Q8 base and LoRA A/B as the only trainable tensors?
//
// Two halves, both CPU-only:
//   spike_toy() — ggml_mul_mat_lora over a frozen Q8_0 weight. Proves the LoRA
//     WIRING in two parts, because the fused op's backward emits a transposed
//     MUL_MAT the CPU kernel refuses (it is written for cuBLAS): toy A expands
//     its backward and checks who got a gradient; toy B runs the same math with
//     plain ops under ggml_opt/AdamW and checks that the loss falls, A and B
//     carry gradient accumulators, and the base weight's bytes never change.
//   spike_dit() — the REAL Krea-2 forward, rebuilt here from the loaded GGUF's
//     own weights (patch embed -> text-fusion refiner -> txtmlp -> 28 blocks ->
//     final AdaLN + proj), with a sum-of-squares loss, then
//     ggml_build_backward_expand over the whole thing. Proves OP COVERAGE: any op
//     in the Krea-2 forward without a backward aborts here, naming itself.
//     Gradients are taken w.r.t. the INPUT latent patches and tap 0 (a spike
//     shortcut — the point is which ops have a backward, not the LoRA wiring,
//     which the toy half already settled). Runs only when
//     LLAMA_KREA2_BASE_GGUF is set.
//
// This file is a record of the spike, not a maintained test.

#include "llama-dit.h"
#include "../src/llama-dit-internal.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-opt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include <unistd.h>

// ---------------------------------------------------------------- helpers ---

static uint64_t g_rng = 1234567u;
static float frand() {   // uniform in [-1, 1)
    g_rng = g_rng * 6364136223846793005ull + 1442695040888963407ull;
    return (float)((int32_t)(g_rng >> 32)) / 2147483648.0f;
}
static void fill_rand(std::vector<float> & v, float s) {
    for (auto & x : v) x = frand() * s;
}

static double now_s() {
    return std::chrono::duration<double>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static long peak_rss_kb() {
    FILE * f = fopen("/proc/self/status", "r");
    if (!f) return -1;
    char line[256];
    long kb = -1;
    while (fgets(line, sizeof(line), f)) {
        if (!strncmp(line, "VmHWM:", 6)) { sscanf(line + 6, "%ld", &kb); break; }
    }
    fclose(f);
    return kb;
}

// ------------------------------------------------------------- toy half -----

// The CPU mul_mat kernel refuses a transposed src0
// (ggml-cpu.c: GGML_ASSERT(nb00 == ggml_type_size(src0->type))). Several ggml
// backward rules emit exactly that, deliberately, because cuBLAS takes it for
// free via CUBLAS_OP_N. Report such nodes instead of aborting on them.
static int scan_cpu_unsupported(struct ggml_cgraph * g, int from, const char * what) {
    int bad = 0;
    for (int i = from; i < ggml_graph_n_nodes(g); i++) {
        struct ggml_tensor * n = ggml_graph_node(g, i);
        const bool binary = n->op == GGML_OP_ADD || n->op == GGML_OP_SUB ||
                            n->op == GGML_OP_MUL || n->op == GGML_OP_DIV;
        if (n->op != GGML_OP_MUL_MAT && !binary) continue;
        struct ggml_tensor * s0 = n->src[0];
        if (s0->nb[0] == ggml_type_size(s0->type)) continue;
        if (bad < 8) {
            printf("  %s: CPU-unsupported node %d: %s with row-strided src0 "
                   "'%s' (%s ne=[%lld,%lld,%lld,%lld] nb0=%zu op=%s)\n", what, i,
                   ggml_op_name(n->op), ggml_get_name(s0), ggml_type_name(s0->type),
                   (long long)s0->ne[0], (long long)s0->ne[1], (long long)s0->ne[2],
                   (long long)s0->ne[3], s0->nb[0], ggml_op_name(s0->op));
        }
        bad++;
    }
    printf("  %s: %d node(s) the CPU kernels cannot run (row-strided src0)\n", what, bad);
    return bad;
}

// Graph-level probe of the FUSED op: build ggml_mul_mat_lora + its backward and
// look at who got a gradient. No compute — see scan_cpu_unsupported above.
static int toy_lora_graph_probe() {
    printf("--- toy A: ggml_mul_mat_lora backward graph (construction only) ---\n");
    const int64_t n_in = 64, n_out = 128, rank = 4, seq = 16;

    struct ggml_init_params ip = { (size_t)64*1024*1024, nullptr, /*no_alloc=*/true };
    struct ggml_context * c = ggml_init(ip);

    struct ggml_tensor * w = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, n_in, n_out);
    struct ggml_tensor * a = ggml_new_tensor_2d(c, GGML_TYPE_F32,  n_in, rank);
    struct ggml_tensor * b = ggml_new_tensor_2d(c, GGML_TYPE_F32,  rank, n_out);
    struct ggml_tensor * x = ggml_new_tensor_2d(c, GGML_TYPE_F32,  n_in, seq);
    struct ggml_tensor * y = ggml_new_tensor_2d(c, GGML_TYPE_F32,  n_out, seq);
    ggml_set_name(w, "base.weight"); ggml_set_name(a, "lora_a"); ggml_set_name(b, "lora_b");
    ggml_set_param(a); ggml_set_param(b);
    ggml_set_input(x); ggml_set_input(y);

    struct ggml_tensor * out  = ggml_mul_mat_lora(c, w, x, a, b, 1.0f);
    struct ggml_tensor * loss = ggml_sum(c, ggml_sqr(c, ggml_sub(c, out, y)));
    ggml_set_loss(loss);

    struct ggml_cgraph * g = ggml_new_graph_custom(c, 2048, /*grads=*/true);
    ggml_build_forward_expand(g, loss);
    const int n_fwd = ggml_graph_n_nodes(g);
    ggml_build_backward_expand(c, g, nullptr, GGML_TYPE_F32, nullptr);
    const int n_all = ggml_graph_n_nodes(g);

    struct ggml_tensor * ga = ggml_graph_get_grad(g, a);
    struct ggml_tensor * gb = ggml_graph_get_grad(g, b);
    struct ggml_tensor * gw = ggml_graph_get_grad(g, w);
    printf("  fwd=%d nodes, +bwd=%d nodes; grad(A)=%p grad(B)=%p grad(W)=%p\n",
           n_fwd, n_all - n_fwd, (void*)ga, (void*)gb, (void*)gw);
    const int bad = scan_cpu_unsupported(g, n_fwd, "mul_mat_lora backward");

    const bool ok = ga && gb && !gw;
    printf("  toy A: %s (frozen Q8_0 base carries no gradient)%s\n",
           ok ? "PASS" : "FAIL",
           bad ? "  [NOTE: this backward needs CUDA; the CPU cannot run it]" : "");
    ggml_free(c);
    return ok ? 0 : 1;
}

// Numeric probe of the MECHANISM on CPU: the same math as ggml_mul_mat_lora
// written with plain ops (frozen Q8_0 base + scale * B^T @ (A^T @ x)), driven by
// ggml_opt/AdamW. Shows the loss falling and the gradients landing on A and B
// only. Used because the fused op's backward is CUDA-only (toy A).
static int toy_opt_explicit() {
    printf("--- toy B: frozen Q8_0 base + trainable A/B under ggml_opt AdamW (CPU) ---\n");
    const int64_t n_in = 64, n_out = 128, rank = 4, seq = 16;
    const float   lora_scale = 1.0f;

    ggml_backend_t be = ggml_backend_cpu_init();
    ggml_backend_sched_t sched = ggml_backend_sched_new(&be, nullptr, 1, 2048, false, true);

    struct ggml_init_params sp = { (size_t)16*1024*1024, nullptr, /*no_alloc=*/true };
    struct ggml_context * ctx_static = ggml_init(sp);
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx_static, GGML_TYPE_Q8_0, n_in, n_out);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32,  n_in, rank);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx_static, GGML_TYPE_F32,  rank, n_out);
    ggml_set_name(w, "base.weight"); ggml_set_name(a, "lora_a"); ggml_set_name(b, "lora_b");
    ggml_set_param(a);
    ggml_set_param(b);
    ggml_backend_buffer_t sbuf = ggml_backend_alloc_ctx_tensors(ctx_static, be);
    if (!sbuf) { fprintf(stderr, "  toy B: static alloc failed\n"); return 1; }

    {   // frozen base: random F32 quantised to Q8_0
        std::vector<float> wf((size_t)n_in*n_out);
        fill_rand(wf, 0.1f);
        std::vector<uint8_t> wq(ggml_nbytes(w));
        ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, n_out, n_in, nullptr);
        ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    }
    // B is NON-zero here on purpose: the real trainer inits B = 0, which makes
    // dL/dA identically 0 on step 0 and would read here as "A has no gradient".
    { std::vector<float> v((size_t)n_in*rank);  fill_rand(v, 1.0f/(float)rank); ggml_backend_tensor_set(a, v.data(), 0, v.size()*sizeof(float)); }
    { std::vector<float> v((size_t)rank*n_out); fill_rand(v, 0.05f);            ggml_backend_tensor_set(b, v.data(), 0, v.size()*sizeof(float)); }

    struct ggml_init_params cp = { (size_t)64*1024*1024, nullptr, /*no_alloc=*/true };
    struct ggml_context * ctx_compute = ggml_init(cp);

    struct ggml_tensor * x = ggml_new_tensor_2d(ctx_compute, GGML_TYPE_F32, n_in, seq);
    ggml_set_name(x, "x");
    ggml_set_input(x);

    struct ggml_tensor * base = ggml_mul_mat(ctx_compute, w, x);                       // [n_out, seq]
    struct ggml_tensor * ax   = ggml_mul_mat(ctx_compute, a, x);                       // [rank, seq]
    struct ggml_tensor * bax  = ggml_mul_mat(ctx_compute, b, ax);                      // [n_out, seq]
    struct ggml_tensor * out  = ggml_add(ctx_compute, base, ggml_scale(ctx_compute, bax, lora_scale));
    ggml_set_name(out, "out");
    ggml_set_output(out);

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, 2048, /*grads=*/true);
    ggml_build_forward_expand(gf, out);

    ggml_opt_params p = ggml_opt_default_params(sched, GGML_OPT_LOSS_TYPE_MEAN_SQUARED_ERROR);
    p.optimizer      = GGML_OPT_OPTIMIZER_TYPE_ADAMW;
    p.max_graph_size = 2048;
    ggml_opt_context_t opt = ggml_opt_init(p);
    ggml_opt_prepare_alloc(opt, ctx_compute, gf, x, out);
    ggml_opt_set_reuse_graphs(opt, true);

    std::vector<float> xv((size_t)n_in*seq);  fill_rand(xv, 1.0f);
    std::vector<float> yv((size_t)n_out*seq); fill_rand(yv, 1.0f);

    // Snapshot the frozen base so "never written" is checked, not assumed.
    std::vector<uint8_t> w_before(ggml_nbytes(w));
    ggml_backend_tensor_get(w, w_before.data(), 0, w_before.size());

    double loss0 = 0.0, lossN = 0.0;
    const int steps = 30;
    for (int step = 0; step < steps; step++) {
        ggml_opt_alloc(opt, /*backward=*/true);
        if (ggml_opt_alloc_failed(opt)) { fprintf(stderr, "  toy B: ggml_opt_alloc failed\n"); return 1; }
        ggml_backend_tensor_set(ggml_opt_inputs(opt), xv.data(), 0, xv.size()*sizeof(float));
        ggml_backend_tensor_set(ggml_opt_labels(opt), yv.data(), 0, yv.size()*sizeof(float));
        ggml_opt_result_t res = ggml_opt_result_init();
        ggml_opt_eval(opt, res);
        const double l = (double)ggml_opt_result_loss_last(res);
        if (step == 0)         loss0 = l;
        if (step == steps - 1) lossN = l;
        ggml_opt_result_free(res);
    }

    struct ggml_tensor * ga = ggml_opt_grad_acc(opt, a);
    struct ggml_tensor * gb = ggml_opt_grad_acc(opt, b);
    struct ggml_tensor * gw = ggml_opt_grad_acc(opt, w);
    auto absmax = [](struct ggml_tensor * t) -> double {
        if (!t) return -1.0;
        std::vector<float> v((size_t)ggml_nelements(t));
        ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
        double m = 0.0;
        for (float f : v) m = std::max(m, (double)fabsf(f));
        return m;
    };

    std::vector<uint8_t> w_after(ggml_nbytes(w));
    ggml_backend_tensor_get(w, w_after.data(), 0, w_after.size());
    const bool w_untouched = memcmp(w_before.data(), w_after.data(), w_after.size()) == 0;

    printf("  loss[0]=%g loss[%d]=%g\n", loss0, steps-1, lossN);
    printf("  grad_acc(A)=%p |g|max=%g | grad_acc(B)=%p |g|max=%g | grad_acc(W)=%p | base bytes unchanged=%s\n",
           (void*)ga, absmax(ga), (void*)gb, absmax(gb), (void*)gw, w_untouched ? "yes" : "NO");

    const bool ok = (lossN < loss0) && ga && gb && !gw && absmax(ga) > 0.0 && absmax(gb) > 0.0 && w_untouched;
    printf("  toy B: %s\n", ok ? "PASS" : "FAIL");

    ggml_opt_free(opt);
    ggml_free(ctx_compute);
    ggml_backend_buffer_free(sbuf);
    ggml_free(ctx_static);
    ggml_backend_sched_free(sched);
    ggml_backend_free(be);
    return ok ? 0 : 1;
}

static int spike_toy() {
    printf("=== toy half: LoRA autograd over a frozen Q8_0 base ===\n");
    int rc = toy_lora_graph_probe();
    rc |= toy_opt_explicit();
    return rc;
}

// ------------------------------------------------------------- DiT half -----

typedef std::map<std::string, struct ggml_tensor *> tmap;

static struct ggml_tensor * T(const tmap & m, const std::string & n) {
    auto it = m.find(n);
    if (it != m.end()) return it->second;
    it = m.find("diffusion.dit." + n);
    return it != m.end() ? it->second : nullptr;
}

// GELU-tanh + linear, mirroring dit_gelu / dit_linear in llama-dit.cpp.
static struct ggml_tensor * lin(struct ggml_context * c, struct ggml_tensor * x,
                                struct ggml_tensor * w, struct ggml_tensor * bias) {
    struct ggml_tensor * y = ggml_mul_mat(c, w, x);
    if (bias) {
        struct ggml_tensor * bb = bias;
        if (bb->type != GGML_TYPE_F32) bb = ggml_cast(c, bb, GGML_TYPE_F32);
        y = ggml_add(c, y, bb);
    }
    return y;
}

static int spike_dit(const char * gguf) {
    printf("=== DiT half: backward through the real Krea-2 forward ===\n");
    printf("dit: gguf=%s\n", gguf);

    const int64_t lat_hw   = getenv("SPIKE_LAT") ? atoll(getenv("SPIKE_LAT")) : 8;
    const int64_t txt_seq  = getenv("SPIKE_TXT") ? atoll(getenv("SPIKE_TXT")) : 40;
    const bool    want_fa  = getenv("SPIKE_KREA2_FA") != nullptr;

    struct llama_dit_ctx * dit = llama_dit_load(gguf);
    if (!dit) { fprintf(stderr, "dit: load failed\n"); return 1; }
    if (llama_dit_krea2_missing_tensors(dit) != 0) {
        fprintf(stderr, "dit: krea2 GGUF has missing tensors\n"); return 1;
    }
    struct llama_dit_params P = llama_dit_get_params(dit);

    tmap M;
    {
        const int n = llama_dit_get_num_tensors(dit);
        std::vector<const char *>       names((size_t)n);
        std::vector<struct ggml_tensor*> ts((size_t)n);
        llama_dit_get_all_tensors(dit, names.data(), ts.data());
        for (int i = 0; i < n; i++) M[names[i]] = ts[i];
    }

    const int   n_blocks_all = P.num_mmdit_blocks;
    const int   n_blocks     = getenv("SPIKE_BLOCKS") ? atoi(getenv("SPIKE_BLOCKS")) : n_blocks_all;
    const int   hidden       = P.hidden_size;
    const int   num_heads    = P.num_heads;
    const int   num_kv       = P.num_kv_heads > 0 ? P.num_kv_heads : P.num_heads;
    const int   head_dim     = P.head_dim;
    const int   p            = P.patch_size;
    const float eps          = P.norm_eps;
    const int   n_taps       = P.refiner_taps;
    const int   rdim         = P.refiner_dim;
    const int   rheads       = P.refiner_heads;
    const int   rhead_dim    = rdim / (rheads > 0 ? rheads : 1);
    const int64_t img_seq    = (lat_hw / p) * (lat_hw / p);

    printf("dit: hidden=%d heads=%d kv=%d head_dim=%d blocks=%d/%d patch=%d eps=%g\n",
           hidden, num_heads, num_kv, head_dim, n_blocks, n_blocks_all, p, eps);
    printf("dit: refiner taps=%d dim=%d heads=%d ffn=%d | latent=[%d,%lld,%lld] img_seq=%lld txt_seq=%lld\n",
           n_taps, rdim, rheads, P.refiner_ffn_hidden,
           P.in_channels, (long long)lat_hw, (long long)lat_hw,
           (long long)img_seq, (long long)txt_seq);

    // --- reassemble the weight structs from the GGUF names (same map the
    //     loader uses; see the krea2 branch of dit_load_tensors) ---
    dit_krea2_refiner refiner;
    auto load_rblock = [&](dit_krea2_refiner_block & b, const std::string & pre) {
        b.prenorm  = T(M, pre + ".prenorm.scale");   b.postnorm  = T(M, pre + ".postnorm.scale");
        b.q_proj   = T(M, pre + ".attn.wq.weight");  b.k_proj    = T(M, pre + ".attn.wk.weight");
        b.v_proj   = T(M, pre + ".attn.wv.weight");  b.out_proj  = T(M, pre + ".attn.wo.weight");
        b.attn_gate= T(M, pre + ".attn.gate.weight");
        b.norm_q   = T(M, pre + ".attn.qknorm.qnorm.scale");
        b.norm_k   = T(M, pre + ".attn.qknorm.knorm.scale");
        b.ffn_w1   = T(M, pre + ".mlp.gate.weight");  b.ffn_w3   = T(M, pre + ".mlp.up.weight");
        b.ffn_w2   = T(M, pre + ".mlp.down.weight");
    };
    refiner.layerwise.resize((size_t)P.refiner_layerwise_layers);
    refiner.token.resize((size_t)P.refiner_token_layers);
    for (size_t i = 0; i < refiner.layerwise.size(); i++)
        load_rblock(refiner.layerwise[i], "txtfusion.layerwise_blocks." + std::to_string(i));
    for (size_t i = 0; i < refiner.token.size(); i++)
        load_rblock(refiner.token[i], "txtfusion.refiner_blocks." + std::to_string(i));
    refiner.projector = T(M, "txtfusion.projector.weight");

    std::vector<dit_krea2_block> blocks((size_t)n_blocks);
    for (int i = 0; i < n_blocks; i++) {
        const std::string pre = "blocks." + std::to_string(i);
        dit_krea2_block & b = blocks[(size_t)i];
        b.norm1    = T(M, pre + ".prenorm.scale");   b.norm2    = T(M, pre + ".postnorm.scale");
        b.q_proj   = T(M, pre + ".attn.wq.weight");  b.k_proj   = T(M, pre + ".attn.wk.weight");
        b.v_proj   = T(M, pre + ".attn.wv.weight");  b.out_proj = T(M, pre + ".attn.wo.weight");
        b.attn_gate= T(M, pre + ".attn.gate.weight");
        b.norm_q   = T(M, pre + ".attn.qknorm.qnorm.scale");
        b.norm_k   = T(M, pre + ".attn.qknorm.knorm.scale");
        b.ffn_w1   = T(M, pre + ".mlp.gate.weight");  b.ffn_w3  = T(M, pre + ".mlp.up.weight");
        b.ffn_w2   = T(M, pre + ".mlp.down.weight");
        b.scale_shift_table = T(M, pre + ".mod.lin");
    }

    dit_krea2_head head = {};
    head.t_mod        = T(M, "tproj.1.weight");
    head.t_mod_bias   = T(M, "tproj.1.bias");
    head.final_norm   = T(M, "last.norm.scale");
    head.final_table  = T(M, "last.modulation.lin");
    head.final_proj   = T(M, "last.linear.weight");
    head.final_proj_b = T(M, "last.linear.bias");

    struct ggml_tensor * first_w   = T(M, "first.weight");
    struct ggml_tensor * first_b   = T(M, "first.bias");
    struct ggml_tensor * tmlp0     = T(M, "tmlp.0.weight");
    struct ggml_tensor * tmlp0b    = T(M, "tmlp.0.bias");
    struct ggml_tensor * tmlp2     = T(M, "tmlp.2.weight");
    struct ggml_tensor * tmlp2b    = T(M, "tmlp.2.bias");
    struct ggml_tensor * txtnorm   = T(M, "txtmlp.0.scale");
    struct ggml_tensor * txt1      = T(M, "txtmlp.1.weight");
    struct ggml_tensor * txt1b     = T(M, "txtmlp.1.bias");
    struct ggml_tensor * txt3      = T(M, "txtmlp.3.weight");
    struct ggml_tensor * txt3b     = T(M, "txtmlp.3.bias");
    if (!first_w || !tmlp0 || !tmlp2 || !txtnorm || !txt1 || !txt3 || !refiner.projector) {
        fprintf(stderr, "dit: could not reassemble the krea2 weight structs from names\n");
        return 1;
    }
    const int64_t patch_dim = first_w->ne[0];
    const int64_t t_sin_dim = tmlp0->ne[0];
    const int64_t out_dim   = head.final_proj->ne[1];
    printf("dit: patch_dim=%lld t_sin_dim=%lld out_dim=%lld base weight type=%s\n",
           (long long)patch_dim, (long long)t_sin_dim, (long long)out_dim,
           ggml_type_name(blocks[0].q_proj->type));

    // Two passes over the SAME loaded weights:
    //   pass 1 (taps_param=true, compute=false) — graph construction only, with the
    //     text-fusion refiner live in the backward too. This is the op-coverage
    //     question: any Krea-2 op without a backward aborts inside
    //     ggml_build_backward_expand, naming itself.
    //   pass 2 (taps_param=false, compute=true) — actually run forward+backward for
    //     the timing / memory datapoint. The refiner half is dropped here only
    //     because one node of ITS backward (an ADD accumulating into a permuted
    //     grad) is a CPU-kernel gap, not an autograd gap; see pass 1's scan.
    auto run = [&](bool taps_param, bool do_compute) -> int {
        // --- build the forward graph in a context we own ---
        struct ggml_init_params gp = { (size_t)1024*1024*1024, nullptr, /*no_alloc=*/true };
        struct ggml_context * G = ggml_init(gp);
        struct ggml_cgraph * gf = ggml_new_graph_custom(G, 262144, /*grads=*/true);

        std::vector<struct ggml_tensor *> taps((size_t)n_taps);
        for (int i = 0; i < n_taps; i++) {
            taps[(size_t)i] = ggml_new_tensor_2d(G, GGML_TYPE_F32, rdim, txt_seq);
            ggml_set_name(taps[(size_t)i], ("tap" + std::to_string(i)).c_str());
            ggml_set_input(taps[(size_t)i]);
        }
        if (taps_param) ggml_set_param(taps[0]);  // spike shortcut: puts the txtfusion half in the backward

        struct ggml_tensor * patches = ggml_new_tensor_2d(G, GGML_TYPE_F32, patch_dim, img_seq);
        ggml_set_name(patches, "latent_patches");
        ggml_set_input(patches);
        ggml_set_param(patches);   // spike shortcut: gradient target for the image half

        struct ggml_tensor * t_sin   = ggml_new_tensor_2d(G, GGML_TYPE_F32, t_sin_dim, 1);
        struct ggml_tensor * jcos    = ggml_new_tensor_2d(G, GGML_TYPE_F32, head_dim/2, txt_seq + img_seq);
        struct ggml_tensor * jsin    = ggml_new_tensor_2d(G, GGML_TYPE_F32, head_dim/2, txt_seq + img_seq);
        struct ggml_tensor * abias   = ggml_new_tensor_1d(G, GGML_TYPE_F32, txt_seq + img_seq);
        struct ggml_tensor * tokbias = ggml_new_tensor_1d(G, GGML_TYPE_F32, txt_seq);
        struct ggml_tensor * target  = ggml_new_tensor_2d(G, GGML_TYPE_F32, out_dim, img_seq);
        for (struct ggml_tensor * t : { t_sin, jcos, jsin, abias, tokbias, target }) ggml_set_input(t);

        // text-fusion refiner (txtfusion.*), then the txtmlp 2560 -> 6144 projection
        struct ggml_tensor * fused = dit_build_krea2_refiner(G, &refiner, taps.data(), n_taps,
            rheads, rhead_dim, rdim, P.refiner_ffn_hidden, eps, tokbias);
        if (!fused) { fprintf(stderr, "dit: refiner build failed\n"); return 1; }

        struct ggml_tensor * txt = ggml_rms_norm(G, fused, eps);
        txt = ggml_mul(G, txt, txtnorm->type == GGML_TYPE_F32 ? txtnorm : ggml_cast(G, txtnorm, GGML_TYPE_F32));
        txt = lin(G, txt, txt1, txt1b);
        txt = ggml_gelu(G, txt);
        txt = lin(G, txt, txt3, txt3b);

        // patch embed (`first`) and timestep embed (`tmlp`)
        struct ggml_tensor * img   = lin(G, patches, first_w, first_b);
        struct ggml_tensor * t_emb = lin(G, t_sin, tmlp0, tmlp0b);
        t_emb = ggml_gelu(G, t_emb);
        t_emb = lin(G, t_emb, tmlp2, tmlp2b);

        const bool use_fa = want_fa;
        struct ggml_tensor * out = dit_build_krea2_stream(G, img, txt, t_emb, &head,
            blocks.data(), n_blocks, jcos, jsin, num_heads, num_kv, head_dim, hidden, eps,
            use_fa, want_fa ? nullptr : abias, /*n_ref_tokens=*/0);
        if (!out) { fprintf(stderr, "dit: stream build failed\n"); return 1; }
        printf("dit: forward out shape [%lld,%lld] (expected [%lld,%lld]); attention path = %s\n",
               (long long)out->ne[0], (long long)out->ne[1], (long long)out_dim, (long long)img_seq,
               want_fa ? "flash_attn_ext" : "manual soft_max (production default)");

        struct ggml_tensor * diff = ggml_sub(G, out, target);
        struct ggml_tensor * loss = ggml_sum(G, ggml_sqr(G, diff));
        ggml_set_name(loss, "loss");
        ggml_set_loss(loss);
        ggml_build_forward_expand(gf, loss);
        const int n_fwd = ggml_graph_n_nodes(gf);
        printf("dit: forward graph built: %d nodes\n", n_fwd);
        fflush(stdout);

        // THE question. Any Krea-2 op without a backward aborts here, naming itself.
        printf("dit: calling ggml_build_backward_expand ...\n");
        fflush(stdout);
        ggml_build_backward_expand(G, gf, nullptr, GGML_TYPE_F32, nullptr);
        const int n_all = ggml_graph_n_nodes(gf);
        printf("dit: backward graph built: %d nodes total (%d backward)\n", n_all, n_all - n_fwd);
        fflush(stdout);

        struct ggml_tensor * g_patches = ggml_graph_get_grad(gf, patches);
        struct ggml_tensor * g_tap0    = taps_param ? ggml_graph_get_grad(gf, taps[0]) : nullptr;
        struct ggml_tensor * g_wq      = ggml_graph_get_grad(gf, blocks[0].q_proj);
        printf("dit: grad(latent_patches)=%p grad(tap0)=%p grad(blocks.0.attn.wq.weight)=%p\n",
               (void*)g_patches, (void*)g_tap0, (void*)g_wq);
        if (!g_patches || (taps_param && !g_tap0)) {
            fprintf(stderr, "dit: FAIL — no gradient node for an input\n"); ggml_free(G); return 1;
        }
        if (g_wq) { fprintf(stderr, "dit: FAIL — a frozen base weight got a gradient\n"); ggml_free(G); return 1; }
        const int cpu_bad = scan_cpu_unsupported(gf, n_fwd, "dit backward");
        if (!do_compute) {
            printf("dit: construction-only pass OK (%d CPU-kernel gap(s) listed above)\n", cpu_bad);
            ggml_free(G);
            return 0;
        }
        if (cpu_bad) {
            printf("dit: STOPPING before compute — %d backward node(s) the CPU cannot run\n", cpu_bad);
            ggml_free(G);
            return 1;
        }

        // --- allocate and actually run forward + backward once ---
        ggml_backend_t be = ggml_backend_cpu_init();
        ggml_backend_cpu_set_n_threads(be, (int)sysconf(_SC_NPROCESSORS_ONLN));
        ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(be));
        const double t_alloc0 = now_s();
        if (!ga || !ggml_gallocr_reserve(ga, gf) || !ggml_gallocr_alloc_graph(ga, gf)) {
            fprintf(stderr, "dit: graph allocation failed\n"); return 1;
        }
        printf("dit: compute buffer = %.2f MiB (alloc %.2fs)\n",
               ggml_gallocr_get_buffer_size(ga, 0) / 1048576.0, now_s() - t_alloc0);
        fflush(stdout);

        ggml_graph_reset(gf);   // zero grads, set d(loss) = 1

        auto up = [&](struct ggml_tensor * t, float s) {
            std::vector<float> v((size_t)ggml_nelements(t));
            fill_rand(v, s);
            ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(float));
        };
        for (int i = 0; i < n_taps; i++) up(taps[(size_t)i], 0.5f);
        up(patches, 1.0f);
        up(t_sin, 1.0f);
        up(target, 1.0f);
        {   // RoPE cos/sin must be a real rotation, not noise
            std::vector<float> c((size_t)(head_dim/2)*(txt_seq+img_seq)), s(c.size());
            for (size_t i = 0; i < c.size(); i++) { const float th = 0.001f*(float)i; c[i] = cosf(th); s[i] = sinf(th); }
            ggml_backend_tensor_set(jcos, c.data(), 0, c.size()*sizeof(float));
            ggml_backend_tensor_set(jsin, s.data(), 0, s.size()*sizeof(float));
        }
        {   // no PAD tokens in the spike: bias is all zeros, but the tensor is PRESENT,
            // which is what forces the production (manual soft_max) attention path
            std::vector<float> z((size_t)(txt_seq+img_seq), 0.0f);
            if (!want_fa) ggml_backend_tensor_set(abias, z.data(), 0, z.size()*sizeof(float));
            ggml_backend_tensor_set(tokbias, z.data(), 0, (size_t)txt_seq*sizeof(float));
        }

        const double t0 = now_s();
        const enum ggml_status st = ggml_backend_graph_compute(be, gf);
        const double t1 = now_s();
        printf("dit: forward+backward compute status=%d, wall=%.2fs\n", (int)st, t1 - t0);
        if (st != GGML_STATUS_SUCCESS) { fprintf(stderr, "dit: compute failed\n"); return 1; }

        auto stat = [&](const char * what, struct ggml_tensor * t) -> bool {
            std::vector<float> v((size_t)ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
            double m = 0.0; bool finite = true;
            for (float f : v) { if (!std::isfinite(f)) finite = false; m = std::max(m, (double)fabsf(f)); }
            printf("dit: %s: n=%zu |max|=%g finite=%s\n", what, v.size(), m, finite ? "yes" : "NO");
            return finite && m > 0.0;
        };
        float lv = 0.0f;
        ggml_backend_tensor_get(loss, &lv, 0, sizeof(float));
        printf("dit: loss = %g\n", lv);
        bool ok = std::isfinite(lv);
        ok &= stat("grad(latent_patches)", g_patches);
        if (g_tap0) ok &= stat("grad(tap0)", g_tap0);

        printf("dit: peak RSS so far = %.2f GiB\n", peak_rss_kb() / 1048576.0);
        printf("dit: %s\n", ok ? "PASS" : "FAIL");
        fflush(stdout);

        ggml_gallocr_free(ga);
        ggml_backend_free(be);
        ggml_free(G);
        return ok ? 0 : 1;
    };

    printf("\n-- pass 1: full graph (image + text-fusion), construction only --\n");
    int rc = run(/*taps_param=*/true, /*do_compute=*/false);
    printf("\n-- pass 2: image-side backward, computed --\n");
    rc |= run(/*taps_param=*/false, /*do_compute=*/true);

    llama_dit_free(dit);
    return rc;
}

int main() {
    int rc = spike_toy();
    fflush(stdout);
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (gguf && *gguf) {
        rc |= spike_dit(gguf);
    } else {
        printf("dit: SKIPPED (set LLAMA_KREA2_BASE_GGUF)\n");
    }
    printf("spike: peak RSS = %.2f GiB\n", peak_rss_kb() / 1048576.0);
    return rc;
}
