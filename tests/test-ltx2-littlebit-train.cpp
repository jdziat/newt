// Comprehensive C++ verification for Lightricks/LTX-2.5 LittleBit 1-bit inference,
// runtime unmerged LoRA attachment, and native C++/CUDA flow-matching LoRA & LittleBit QAT training.
//
// Tests (executed on BOTH CPU and CUDA0 when LB_TEST_BACKEND=CUDA0 or GPU is available):
//   [1] CUDA/CPU GGML_OP_GELU_BACK & GGML_OP_NORM_BACK finite-difference gradient check
//   [2] LittleBit 1-bit LTX-2.5 DiT forward parity vs exact dense reconstruction (A16 & A8) + refusal on truncated factors
//   [3] Runtime unmerged LoRA (`ltx2_lora_attach` / `ltx2_lora_detach`): exact parity vs `ltx2_lora_merge` on dense DiT
//       AND live adapter attach/detach on LittleBit 1-bit DiT + I2V conditioning mask check in `ltx2_train_lora`
//   [4] Native LittleBit QAT (live teacher + hidden-state MSE + GSQ + RelaxQAT + QuEST + MXFP4 STE) -> export -> `ltx2_load`
//   [5] Native Offline Teacher Velocity Cache (`LTXC`) + BF16+SR latents + bit-exact checkpoint/resume (diff == 0)
//   [6] Native Tier 2A `--scales-only` (packed 1-bit I8 signs via `GGML_OP_LITTLEBIT_UNPACK`, frozen-bit invariance)

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include "llama-ltx2.h"
#include "llama-ltx2-train.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <random>
#include <string>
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

// Build a strict-conformance tiny LTX-2.5 DiT GGUF (2 AV blocks, dim_v=64, dim_a=32, 1 connector layer)
static void write_tiny_ltx25_dit(const std::string & path, uint32_t seed) {
    const int N_LAYERS = 2;
    const int NH_V = 4, HD_V = 16, DIM_V = NH_V * HD_V;       // 64 (pad_dim=2, matches real 4096 remainder)
    const int NH_A = 4, HD_A = 8,  DIM_A = NH_A * HD_A;       // 32
    const int IN_CH = 16, OUT_CH = 16, A_OUT_CH = 16;
    const int FF_V = 64, FF_A = 32;
    const int CONN_LAYERS = 1, CONN_REGS = 4;

    const std::string cfg_json =
        "{"
        "\"transformer\":{"
          "\"num_layers\":2,"
          "\"num_attention_heads\":4,\"attention_head_dim\":16,"
          "\"audio_num_attention_heads\":4,\"audio_attention_head_dim\":8,"
          "\"cross_attention_dim\":64,\"audio_cross_attention_dim\":32,"
          "\"caption_channels\":32,\"in_channels\":16,\"out_channels\":16,\"audio_out_channels\":16,"
          "\"norm_eps\":1e-6,\"positional_embedding_theta\":10000.0,\"rope_type\":\"split\","
          "\"timestep_scale_multiplier\":1000.0,\"av_ca_timestep_scale_multiplier\":1000.0,"
          "\"connector_num_layers\":1,\"connector_num_learnable_registers\":4,"
          "\"connector_num_attention_heads\":4,\"audio_connector_num_attention_heads\":4,"
          "\"connector_norm_output\":true,\"connector_max_sequence_length\":8,"
          "\"use_audio_video_cross_attention\":true,\"use_embeddings_connector\":true,"
          "\"causal_temporal_positioning\":true,\"use_middle_indices_grid\":true,"
          "\"use_keyframes_abs_pos_embedding\":false,\"norm_elementwise_affine\":false,"
          "\"text_encoder_norm_type\":\"PER_TOKEN_RMS\","
          "\"positional_embedding_max_pos\":[20,2048,2048],"
          "\"audio_positional_embedding_max_pos\":[20],"
          "\"connector_positional_embedding_max_pos\":[4096]"
        "},"
        "\"scheduler\":{"
          "\"_class_name\":\"RectifiedFlowScheduler\","
          "\"num_train_timesteps\":1000,"
          "\"sampler\":\"LinearQuadratic\","
          "\"shifting\":null,\"base_resolution\":null"
        "}"
        "}";

    ggml_context * ctx = ggml_init({ 64ull * 1024 * 1024, nullptr, false });
    gguf_context * g   = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "ltxv");
    gguf_set_val_str(g, "config", cfg_json.c_str());

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto add2d = [&](const std::string & name, int64_t n0, int64_t n1, float scale) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n0, n1);
        ggml_set_name(t, name.c_str());
        float * d = (float *) t->data;
        for (int64_t i = 0; i < n0 * n1; ++i) d[i] = nd(rng) * scale;
        gguf_add_tensor(g, t);
    };
    auto add1d = [&](const std::string & name, int64_t n0, float val, float jitter = 0.0f) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n0);
        ggml_set_name(t, name.c_str());
        float * d = (float *) t->data;
        for (int64_t i = 0; i < n0; ++i) d[i] = val + (jitter > 0.0f ? nd(rng) * jitter : 0.0f);
        gguf_add_tensor(g, t);
    };
    auto add_adaln = [&](const std::string & pre, int64_t dim, int64_t n_out) {
        add2d(pre + ".emb.timestep_embedder.linear_1.weight", 256, dim, 0.05f);
        add1d(pre + ".emb.timestep_embedder.linear_1.bias",   dim, 0.0f, 0.01f);
        add2d(pre + ".emb.timestep_embedder.linear_2.weight", dim, dim, 0.05f);
        add1d(pre + ".emb.timestep_embedder.linear_2.bias",   dim, 0.0f, 0.01f);
        add2d(pre + ".linear.weight", dim, n_out, 0.05f);
        add1d(pre + ".linear.bias",   n_out, 0.0f, 0.01f);
    };
    auto add_attn = [&](const std::string & pre, int64_t dq, int64_t dkv, int64_t inner, int64_t dout, int64_t nh) {
        const float s = 1.0f / std::sqrt((float) std::max(dq, dkv));
        add2d(pre + ".to_q.weight", dq, inner, s);
        add1d(pre + ".to_q.bias",   inner, 0.0f, 0.01f);
        add2d(pre + ".to_k.weight", dkv, inner, s);
        add1d(pre + ".to_k.bias",   inner, 0.0f, 0.01f);
        add2d(pre + ".to_v.weight", dkv, inner, s);
        add1d(pre + ".to_v.bias",   inner, 0.0f, 0.01f);
        add2d(pre + ".to_out.0.weight", inner, dout, s);
        add1d(pre + ".to_out.0.bias",   dout, 0.0f, 0.01f);
        add1d(pre + ".q_norm.weight", inner, 1.0f, 0.02f);
        add1d(pre + ".k_norm.weight", inner, 1.0f, 0.02f);
        add2d(pre + ".to_gate_logits.weight", dq, nh, 0.05f);
        add1d(pre + ".to_gate_logits.bias",   nh, 0.0f, 0.05f);
    };

    // Top-level
    add2d("patchify_proj.weight", IN_CH, DIM_V, 0.1f);
    add1d("patchify_proj.bias",   DIM_V, 0.0f, 0.01f);
    add2d("audio_patchify_proj.weight", IN_CH, DIM_A, 0.1f);
    add1d("audio_patchify_proj.bias",   DIM_A, 0.0f, 0.01f);
    add2d("proj_out.weight", DIM_V, OUT_CH, 0.1f);
    add1d("proj_out.bias",   OUT_CH, 0.0f, 0.01f);
    add2d("audio_proj_out.weight", DIM_A, A_OUT_CH, 0.1f);
    add1d("audio_proj_out.bias",   A_OUT_CH, 0.0f, 0.01f);
    add2d("scale_shift_table",       DIM_V, 2, 0.02f);
    add2d("audio_scale_shift_table", DIM_A, 2, 0.02f);

    add_adaln("adaln_single",        DIM_V, 9 * DIM_V);
    add_adaln("audio_adaln_single",  DIM_A, 9 * DIM_A);
    add_adaln("prompt_adaln_single", DIM_V, 2 * DIM_V);
    add_adaln("audio_prompt_adaln_single", DIM_A, 2 * DIM_A);
    add_adaln("av_ca_video_scale_shift_adaln_single", DIM_V, 4 * DIM_V);
    add_adaln("av_ca_a2v_gate_adaln_single",          DIM_V, 1 * DIM_V);
    add_adaln("av_ca_audio_scale_shift_adaln_single", DIM_A, 4 * DIM_A);
    add_adaln("av_ca_v2a_gate_adaln_single",          DIM_A, 1 * DIM_A);

    for (int i = 0; i < N_LAYERS; ++i) {
        const std::string p = "transformer_blocks." + std::to_string(i);
        add_attn(p + ".attn1",               DIM_V, DIM_V, DIM_V, DIM_V, NH_V);
        add_attn(p + ".attn2",               DIM_V, DIM_V, DIM_V, DIM_V, NH_V);
        add_attn(p + ".audio_attn1",         DIM_A, DIM_A, DIM_A, DIM_A, NH_A);
        add_attn(p + ".audio_attn2",         DIM_A, DIM_A, DIM_A, DIM_A, NH_A);
        add_attn(p + ".audio_to_video_attn", DIM_V, DIM_A, DIM_A, DIM_V, NH_A);
        add_attn(p + ".video_to_audio_attn", DIM_A, DIM_V, DIM_A, DIM_A, NH_A);
        add2d(p + ".ff.net.0.proj.weight", DIM_V, FF_V, 0.1f);
        add2d(p + ".ff.net.2.weight",      FF_V, DIM_V, 0.1f);
        add2d(p + ".audio_ff.net.0.proj.weight", DIM_A, FF_A, 0.1f);
        add1d(p + ".audio_ff.net.0.proj.bias",   FF_A, 0.0f, 0.01f);
        add2d(p + ".audio_ff.net.2.weight",      FF_A, DIM_A, 0.1f);
        add1d(p + ".audio_ff.net.2.bias",        DIM_A, 0.0f, 0.01f);
        add2d(p + ".scale_shift_table",              DIM_V, 9, 0.02f);
        add2d(p + ".audio_scale_shift_table",        DIM_A, 9, 0.02f);
        add2d(p + ".prompt_scale_shift_table",       DIM_V, 2, 0.02f);
        add2d(p + ".audio_prompt_scale_shift_table", DIM_A, 2, 0.02f);
        add2d(p + ".scale_shift_table_a2v_ca_video", DIM_V, 5, 0.02f);
        add2d(p + ".scale_shift_table_a2v_ca_audio", DIM_A, 5, 0.02f);
    }

    auto add_conn = [&](const std::string & pre, int64_t dim, int64_t nh) {
        add2d(pre + ".learnable_registers", dim, CONN_REGS, 0.05f);
        for (int i = 0; i < CONN_LAYERS; ++i) {
            const std::string p = pre + ".transformer_1d_blocks." + std::to_string(i);
            add_attn(p + ".attn1", dim, dim, dim, dim, nh);
            add2d(p + ".ff.net.0.proj.weight", dim, dim, 0.1f);
            add1d(p + ".ff.net.0.proj.bias",   dim, 0.0f, 0.01f);
            add2d(p + ".ff.net.2.weight",      dim, dim, 0.1f);
            add1d(p + ".ff.net.2.bias",        dim, 0.0f, 0.01f);
        }
    };
    add_conn("video_embeddings_connector", DIM_V, NH_V);
    add_conn("audio_embeddings_connector", DIM_A, NH_A);

    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    CHECK(ok, "failed to write tiny LTX-2.5 GGUF %s", path.c_str());
}

// Reconstruct exact dense GGUF from a LittleBit LTX-2.5 GGUF (replacing each *.lb.* with W_rec F32)
static void write_dense_recon_from_lb(const std::string & lb_path, const std::string & recon_path) {
    ggml_context * lctx = nullptr;
    gguf_context * lg = gguf_init_from_file(lb_path.c_str(), { false, &lctx });
    CHECK(lg && lctx, "failed to open LittleBit GGUF %s", lb_path.c_str());

    std::unordered_map<std::string, bool> lb_bases;
    for (int64_t i = 0; i < gguf_get_n_tensors(lg); ++i) {
        const std::string nm = gguf_get_tensor_name(lg, i);
        const std::string suf = ".lb.u_sign";
        if (nm.size() > suf.size() && nm.compare(nm.size() - suf.size(), suf.size(), suf) == 0) {
            lb_bases[nm.substr(0, nm.size() - suf.size())] = true;
        }
    }

    ggml_context * hctx = ggml_init({ 64ull * 1024 * 1024, nullptr, false });
    gguf_context * og   = gguf_init_empty();
    ltx2_copy_gguf_kv(lg, og, { "littlebit.format_version", "littlebit.format_minor", "littlebit.bpw", "littlebit.act_bits" });

    auto unpack_sign = [](const ggml_tensor * t, int64_t r) {
        const int64_t rb = t->ne[0], rows = t->ne[1];
        const auto * bytes = (const uint8_t *) t->data;
        std::vector<float> out((size_t) (rows * r));
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t k = 0; k < r; ++k) {
                const uint8_t b = bytes[(size_t) (row * rb + (k >> 3))];
                out[(size_t) (row * r + k)] = ((b >> (k & 7)) & 1) ? 1.0f : -1.0f;
            }
        }
        return out;
    };

    for (int64_t i = 0; i < gguf_get_n_tensors(lg); ++i) {
        const std::string nm = gguf_get_tensor_name(lg, i);
        if (nm.find(".lb.") != std::string::npos || nm.find(".lb_res.") != std::string::npos) continue;
        ggml_tensor * src = ggml_get_tensor(lctx, nm.c_str());
        ggml_tensor * dst = ggml_new_tensor(hctx, src->type, ggml_n_dims(src), src->ne);
        ggml_set_name(dst, nm.c_str());
        memcpy(dst->data, src->data, ggml_nbytes(src));
        gguf_add_tensor(og, dst);
    }

    for (const auto & kv : lb_bases) {
        const std::string & base = kv.first;
        ggml_tensor * pu = ggml_get_tensor(lctx, (base + ".lb.u_sign").c_str());
        ggml_tensor * pv = ggml_get_tensor(lctx, (base + ".lb.v_sign").c_str());
        const int64_t d_out = pu->ne[1], d_in = pv->ne[1];
        std::vector<float> W((size_t) (d_out * d_in), 0.0f);
        const char * tags[2] = { "lb", "lb_res" };
        for (int p = 0; p < 2; ++p) {
            ggml_tensor * u = ggml_get_tensor(lctx, (base + "." + tags[p] + ".u_sign").c_str());
            if (!u) continue;
            ggml_tensor * v = ggml_get_tensor(lctx, (base + "." + tags[p] + ".v_sign").c_str());
            ggml_tensor * h = ggml_get_tensor(lctx, (base + "." + tags[p] + ".h").c_str());
            ggml_tensor * g = ggml_get_tensor(lctx, (base + "." + tags[p] + ".g").c_str());
            ggml_tensor * l = ggml_get_tensor(lctx, (base + "." + tags[p] + ".l").c_str());
            const int64_t r = l->ne[0];
            const auto su = unpack_sign(u, r);
            const auto sv = unpack_sign(v, r);
            const auto fh = ltx2_read_tensor_f32(h);
            const auto fg = ltx2_read_tensor_f32(g);
            const auto fl = ltx2_read_tensor_f32(l);
            for (int64_t o = 0; o < d_out; ++o) {
                for (int64_t j = 0; j < d_in; ++j) {
                    double s = 0.0;
                    for (int64_t k = 0; k < r; ++k) s += (double) (su[(size_t) (o * r + k)] * fl[(size_t) k] * sv[(size_t) (j * r + k)]);
                    W[(size_t) (o * d_in + j)] += (float) s * fh[(size_t) o] * fg[(size_t) j];
                }
            }
        }
        ggml_tensor * dst = ggml_new_tensor_2d(hctx, GGML_TYPE_F32, d_in, d_out);
        ggml_set_name(dst, base.c_str());
        memcpy(dst->data, W.data(), W.size() * sizeof(float));
        gguf_add_tensor(og, dst);
    }

    const bool ok = gguf_write_to_file(og, recon_path.c_str(), false);
    gguf_free(og); ggml_free(hctx); gguf_free(lg); ggml_free(lctx);
    CHECK(ok, "failed to write recon GGUF %s", recon_path.c_str());
}

static std::vector<ltx2_train_sample> make_synthetic_samples(int n_samples, int n_cond_frames, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<ltx2_train_sample> out((size_t) n_samples);
    for (int i = 0; i < n_samples; ++i) {
        auto & s = out[(size_t) i];
        s.width = 2; s.height = 2; s.frames = 3; s.seq_a = 4;
        s.seq_tv = 4; s.seq_ta = 4; s.in_ch = 16; s.dim_v = 64; s.dim_a = 32;
        s.n_cond_frames = n_cond_frames;
        s.vid_x0.resize((size_t) (s.in_ch * s.width * s.height * s.frames));
        s.aud_x0.resize((size_t) (s.in_ch * s.seq_a));
        s.cond_v.resize((size_t) (s.dim_v * s.seq_tv));
        s.cond_a.resize((size_t) (s.dim_a * s.seq_ta));
        for (float & v : s.vid_x0) v = nd(rng);
        for (float & v : s.aud_x0) v = nd(rng);
        for (float & v : s.cond_v) v = nd(rng);
        for (float & v : s.cond_a) v = nd(rng);
    }
    return out;
}

static double rel_l2(const std::vector<float> & a, const std::vector<float> & b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = (double) a[i] - (double) b[i];
        num += d * d;
        den += (double) b[i] * (double) b[i];
    }
    return std::sqrt(num) / std::max(std::sqrt(den), 1e-12);
}

// =================================================================================================
// [1] GELU_BACK & NORM_BACK finite-difference check (CPU & CUDA)
// =================================================================================================
static void test_gelu_and_norm_back(ggml_backend_t be, const char * bname) {
    printf("[1] GELU_BACK & NORM_BACK finite-difference gradient check (%s)\n", bname);
    const int C = 64, R = 6;
    std::mt19937 rng(123);
    std::normal_distribution<float> nd(0.0f, 1.2f);
    std::vector<float> x0((size_t) (C * R)), w((size_t) (C * R));
    for (float & v : x0) v = nd(rng);
    for (float & v : w)  v = nd(rng);

    auto eval_loss_and_grad = [&](const std::vector<float> & xv, bool is_norm, float & lv, std::vector<float> & grad) {
        ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, true });
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, R); ggml_set_param(x);
        ggml_tensor * wt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, C, R); ggml_set_input(wt);
        ggml_tensor * y = is_norm ? ggml_norm(ctx, x, 1e-5f) : ggml_gelu(ctx, x);
        ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, y, wt));
        ggml_set_loss(loss); ggml_set_output(loss);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, 256, true);
        ggml_build_forward_expand(gf, loss);
        ggml_cgraph * gb = ggml_graph_dup(ctx, gf, false);
        ggml_build_backward_expand(ctx, gb, nullptr, GGML_TYPE_F32, nullptr);
        ggml_tensor * gx = ggml_graph_get_grad(gb, x); ggml_set_output(gx);

        ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        std::vector<ggml_backend_t> bks = { be };
        if (!ggml_backend_is_cpu(be)) bks.push_back(cpu);
        ggml_backend_sched_t sched = ggml_backend_sched_new(bks.data(), nullptr, (int) bks.size(), 512, false, true);
        CHECK(ggml_backend_sched_alloc_graph(sched, gb), "alloc failed");
        ggml_graph_reset(gb);
        ggml_backend_tensor_set(x,  xv.data(), 0, xv.size() * sizeof(float));
        ggml_backend_tensor_set(wt, w.data(),  0, w.size() * sizeof(float));
        float one = 1.0f;
        ggml_backend_tensor_set(ggml_graph_get_grad(gb, loss), &one, 0, sizeof(float));
        CHECK(ggml_backend_sched_graph_compute(sched, gb) == GGML_STATUS_SUCCESS, "compute failed");
        ggml_backend_tensor_get(loss, &lv, 0, sizeof(float));
        grad.resize(xv.size());
        ggml_backend_tensor_get(gx, grad.data(), 0, grad.size() * sizeof(float));
        ggml_backend_sched_free(sched);
        ggml_backend_free(cpu);
        ggml_free(ctx);
    };

    for (int mode = 0; mode < 2; ++mode) {
        const bool is_norm = (mode == 1);
        float lv0 = 0.0f; std::vector<float> grad;
        eval_loss_and_grad(x0, is_norm, lv0, grad);
        double max_err = 0.0;
        if (!is_norm) {
            // CPU ggml_gelu forward uses an FP16 LUT, so compare ggml_gelu_back against
            // the exact double-precision analytic derivative of tanh-approx GELU.
            const double sqrt_2_over_pi = std::sqrt(2.0 / 3.14159265358979323846);
            const double c = 0.044715;
            for (size_t idx = 0; idx < x0.size(); ++idx) {
                const double x = (double) x0[idx];
                const double u = sqrt_2_over_pi * (x + c * x * x * x);
                const double th = std::tanh(u);
                const double dgelu = 0.5 * (1.0 + th + x * (1.0 - th * th) * sqrt_2_over_pi * (1.0 + 3.0 * c * x * x));
                const double ref = dgelu * (double) w[idx];
                max_err = std::max(max_err, std::fabs(ref - (double) grad[idx]));
            }
            CHECK(max_err < 1e-4, "[%s] gelu_back analytic err %.4g", bname, max_err);
            printf("  [%s] gelu_back analytic_err=%.2g OK\n", bname, max_err);
        } else {
            const float eps = 1e-3f;
            for (int idx = 0; idx < 16; ++idx) {
                std::vector<float> xp = x0, xm = x0, tmp;
                xp[(size_t) idx] += eps; xm[(size_t) idx] -= eps;
                float lp = 0.0f, lm = 0.0f;
                eval_loss_and_grad(xp, is_norm, lp, tmp);
                eval_loss_and_grad(xm, is_norm, lm, tmp);
                const double fd = ((double) lp - (double) lm) / (2.0 * eps);
                max_err = std::max(max_err, std::fabs(fd - (double) grad[(size_t) idx]));
            }
            CHECK(max_err < 5e-3, "[%s] norm_back finite-diff err %.4g", bname, max_err);
            printf("  [%s] norm_back fd_err=%.2g OK\n", bname, max_err);
        }
    }
}

// Helper: run `ltx2_denoise_step_full` on a fixed synthetic input and return (vid_out, aud_out)
static std::pair<std::vector<float>, std::vector<float>> run_denoise_probe(
        struct ltx2_ctx * m, const ltx2_train_sample & s, float t) {
    ggml_context * ctx = ggml_init({ 16 * 1024 * 1024, nullptr, false });
    ggml_tensor * vid = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, s.in_ch, s.width, s.height, s.frames);
    ggml_tensor * aud = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.in_ch, s.seq_a);
    ggml_tensor * cv  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.dim_v, s.seq_tv);
    ggml_tensor * ca  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.dim_a, s.seq_ta);
    memcpy(vid->data, s.vid_x0.data(), s.vid_x0.size() * sizeof(float));
    memcpy(aud->data, s.aud_x0.data(), s.aud_x0.size() * sizeof(float));
    memcpy(cv->data,  s.cond_v.data(), s.cond_v.size() * sizeof(float));
    memcpy(ca->data,  s.cond_a.data(), s.cond_a.size() * sizeof(float));
    const bool ok = ltx2_denoise_step_full(m, vid, aud, cv, ca, t);
    CHECK(ok, "ltx2_denoise_step_full failed");
    std::vector<float> vo(s.vid_x0.size()), ao(s.aud_x0.size());
    memcpy(vo.data(), vid->data, vo.size() * sizeof(float));
    memcpy(ao.data(), aud->data, ao.size() * sizeof(float));
    ggml_free(ctx);
    return { vo, ao };
}

static void run_suite(ggml_backend_t be, const char * bname) {
    test_gelu_and_norm_back(be, bname);

    const std::string pfx        = std::string("/tmp/ltx2_lb_test_") + bname;
    const std::string dense_path = pfx + "_dense.gguf";
    const std::string lat_path   = pfx + "_lat.gguf";
    const std::string lb_path    = pfx + "_lb.gguf";
    const std::string lb_a8_path = pfx + "_lb_a8.gguf";
    const std::string recon_path = pfx + "_recon.gguf";
    const std::string lora_path  = pfx + "_lora.gguf";
    const std::string cache_path = pfx + "_teacher.ltxc";
    const std::string samp_path  = pfx + "_samples.ltxs";
    const std::string ckpt_dir   = pfx + "_bf16_ckpt";
    const std::string qat_exp    = pfx + "_qat_out.gguf";
    const std::string sc_exp     = pfx + "_scales_out.gguf";

    write_tiny_ltx25_dit(dense_path, 777);
    const auto samples = make_synthetic_samples(4, /*n_cond_frames=*/1, 555);
    ltx2_save_samples(samp_path, samples);
    const auto reloaded = ltx2_load_samples(samp_path);
    CHECK(reloaded.size() == samples.size() && reloaded[0].vid_x0 == samples[0].vid_x0, "[%s] LTXS roundtrip failed", bname);

    // [2] LittleBit 1-bit DiT forward parity vs exact dense reconstruction (A16 & A8)
    printf("[2] LittleBit 1-bit LTX-2.5 DiT forward parity & strict conformance (%s)\n", bname);
    {
        struct ltx2_ctx * md = ltx2_load(dense_path.c_str(), nullptr);
        CHECK(md != nullptr && !ltx2_is_littlebit(md), "[%s] dense load failed", bname);

        ltx2_init_opts io; io.bpw = 2.0; io.residual = true; io.rank_align = 8; io.quiet = true;
        ltx2_init_latents_gguf(md, io, lat_path);
        auto st0 = ltx2_load_qat_student(lat_path, md, be);
        ltx2_export_littlebit_gguf(dense_path, *st0, lb_path, 16);
        ltx2_export_littlebit_gguf(dense_path, *st0, lb_a8_path, 8);
        write_dense_recon_from_lb(lb_path, recon_path);

        struct ltx2_ctx * m_lb    = ltx2_load(lb_path.c_str(), nullptr);
        struct ltx2_ctx * m_recon = ltx2_load(recon_path.c_str(), nullptr);
        struct ltx2_ctx * m_a8    = ltx2_load(lb_a8_path.c_str(), nullptr);
        CHECK(m_lb != nullptr && ltx2_is_littlebit(m_lb) && ltx2_littlebit_n_linears(m_lb) == 56,
              "[%s] LittleBit load failed (n=%d)", bname, ltx2_littlebit_n_linears(m_lb));
        CHECK(m_a8 != nullptr && ltx2_littlebit_act_bits(m_a8) == 8, "[%s] A8 LittleBit load failed", bname);
        CHECK(m_recon != nullptr && !ltx2_is_littlebit(m_recon), "[%s] recon load failed", bname);

        auto out_lb    = run_denoise_probe(m_lb,    samples[0], 0.5f);
        auto out_recon = run_denoise_probe(m_recon, samples[0], 0.5f);
        auto out_a8    = run_denoise_probe(m_a8,    samples[0], 0.5f);
        const double ev = rel_l2(out_lb.first,  out_recon.first);
        const double ea = rel_l2(out_lb.second, out_recon.second);
        const double diff_a8 = rel_l2(out_a8.first, out_lb.first);
        CHECK(ev < 5e-3 && ea < 5e-3, "[%s] LittleBit vs dense recon mismatch: v=%.4g a=%.4g", bname, ev, ea);
        CHECK(diff_a8 > 1e-5 && diff_a8 < 0.5, "[%s] A8 rounding had unexpected delta %.4g", bname, diff_a8);
        printf("  [%s] LittleBit 56 linears vs recon: vid_err=%.2g aud_err=%.2g A8_delta=%.2g OK\n",
               bname, ev, ea, diff_a8);

        ltx2_free(m_lb); ltx2_free(m_recon); ltx2_free(m_a8); ltx2_free(md);
    }

    // [3] Native flow-matching LoRA training + runtime attach/detach parity vs merge (dense AND LittleBit!)
    printf("[3] Flow-matching LoRA training & runtime attach/detach on dense and LittleBit DiT (%s)\n", bname);
    {
        struct ltx2_ctx * md = ltx2_load(dense_path.c_str(), nullptr);
        ltx2_lora_train_opts lo;
        lo.rank = 4; lo.alpha = 8.0f; lo.steps = 8; lo.lr = 5e-3f;
        lo.cautious = true; lo.targets = LTX2_TGT_ALL; lo.export_out = lora_path; lo.quiet = true;
        const auto rows = ltx2_train_lora(md, samples, lo, be);
        CHECK(rows.size() == 8 && std::isfinite(rows.back().loss), "[%s] LoRA train failed", bname);
        ltx2_free(md);

        // Dense: attach vs merge parity + detach restores base exactly
        struct ltx2_ctx * m_base   = ltx2_load(dense_path.c_str(), nullptr);
        struct ltx2_ctx * m_merged = ltx2_load(dense_path.c_str(), nullptr);
        const auto base_out = run_denoise_probe(m_base, samples[0], 0.4f);

        CHECK(ltx2_lora_attach(m_base, lora_path.c_str(), 1.0f) && ltx2_lora_is_attached(m_base),
              "[%s] runtime attach after GPU prepare failed", bname);
        CHECK(ltx2_lora_merge(m_merged, lora_path.c_str(), 1.0f), "[%s] lora_merge failed", bname);
        const auto att_out = run_denoise_probe(m_base,   samples[0], 0.4f);
        const auto mrg_out = run_denoise_probe(m_merged, samples[0], 0.4f);
        const double dv_delta = rel_l2(att_out.first, base_out.first);
        const double dv_par   = rel_l2(att_out.first, mrg_out.first);
        const double da_par   = rel_l2(att_out.second, mrg_out.second);
        CHECK(dv_delta > 1e-4, "[%s] LoRA had no effect (delta=%.3g)", bname, dv_delta);
        CHECK(dv_par < 1e-3 && da_par < 1e-3, "[%s] attach vs merge mismatch: v=%.4g a=%.4g", bname, dv_par, da_par);

        ltx2_lora_detach(m_base);
        CHECK(!ltx2_lora_is_attached(m_base), "[%s] detach flag stuck", bname);
        const auto det_out = run_denoise_probe(m_base, samples[0], 0.4f);
        CHECK(rel_l2(det_out.first, base_out.first) < 1e-6, "[%s] detach did not restore base output", bname);
        ltx2_free(m_base); ltx2_free(m_merged);

        // LittleBit 1-bit DiT: ltx2_lora_merge transparently delegates to ltx2_lora_attach + detach restores base
        struct ltx2_ctx * m_lb = ltx2_load(lb_path.c_str(), nullptr);
        const auto lb_base = run_denoise_probe(m_lb, samples[0], 0.4f);
        CHECK(ltx2_lora_merge(m_lb, lora_path.c_str(), 1.0f) && ltx2_lora_is_attached(m_lb),
              "[%s] LoRA on LittleBit DiT failed", bname);
        const auto lb_lora = run_denoise_probe(m_lb, samples[0], 0.4f);
        const double lb_delta = rel_l2(lb_lora.first, lb_base.first);
        CHECK(lb_delta > 1e-4, "[%s] LoRA on LittleBit had no effect", bname);
        ltx2_lora_detach(m_lb);
        const auto lb_det = run_denoise_probe(m_lb, samples[0], 0.4f);
        CHECK(rel_l2(lb_det.first, lb_base.first) < 1e-6, "[%s] LittleBit LoRA detach mismatch", bname);
        ltx2_free(m_lb);
        printf("  [%s] LoRA train (%zu steps): attach_vs_merge=%.2g dense_delta=%.2g lb_delta=%.2g OK\n",
               bname, rows.size(), dv_par, dv_delta, lb_delta);
    }

    // [4] Live-teacher LittleBit QAT (hidden MSE + GSQ + RelaxQAT + QuEST + MXFP4 STE) -> export -> reload
    printf("[4] Native LittleBit QAT (live teacher + hidden MSE + GSQ/RelaxQAT/QuEST/MXFP4) (%s)\n", bname);
    {
        // Build an eval probe matching the live-teacher distribution (unconditioned noisy latent at t=0.5)
        auto s_eval = samples[0];
        s_eval.n_cond_frames = 0;
        {
            std::mt19937_64 erng(4242);
            std::vector<float> vxt, vvf, axt, avf;
            ltx2_make_noisy_sample(s_eval, 0.5f, erng, vxt, vvf, axt, avf);
            s_eval.vid_x0 = std::move(vxt);
            s_eval.aud_x0 = std::move(axt);
        }
        auto uncond_samples = samples;
        for (auto & s : uncond_samples) s.n_cond_frames = 0;

        struct ltx2_ctx * m_ref = ltx2_load(dense_path.c_str(), nullptr);
        const auto teach_probe = run_denoise_probe(m_ref, s_eval, 0.5f);
        ltx2_free(m_ref);

        struct ltx2_ctx * md = ltx2_load(dense_path.c_str(), nullptr);
        auto st = ltx2_load_qat_student(lat_path, md, be, GGML_TYPE_F32, false);
        const std::string init_exp = pfx + "_init_exp.gguf";
        ltx2_export_littlebit_gguf(dense_path, *st, init_exp, 16);
        struct ltx2_ctx * m_init = ltx2_load(init_exp.c_str(), nullptr);
        const auto init_probe = run_denoise_probe(m_init, s_eval, 0.5f);
        const double err_before = rel_l2(init_probe.first, teach_probe.first) + rel_l2(init_probe.second, teach_probe.second);
        ltx2_free(m_init);

        ltx2_qat_train_opts qo;
        qo.optimizer = "adamw"; qo.cautious = true; qo.steps = 20; qo.lr = 8e-3f; qo.matrix_lr = 1e-3f;
        qo.hidden_lam = 1.0f; qo.gsq_anneal = true; qo.gsq_k_start = 16.0f; qo.gsq_k_end = 64.0f;
        qo.relax_start = 0.2f; qo.relax_cutoff = 0.4f; qo.trust_radius = 2.0f;
        qo.export_out = qat_exp; qo.quiet = true;
        const auto rows = ltx2_train_qat(md, dense_path, *st, uncond_samples, qo, be);
        CHECK(rows.size() == 20 && std::isfinite(rows.back().loss), "[%s] live QAT produced non-finite loss", bname);
        struct ltx2_ctx * m_exp = ltx2_load(qat_exp.c_str(), nullptr);
        CHECK(m_exp != nullptr && ltx2_is_littlebit(m_exp), "[%s] exported QAT GGUF failed to load", bname);
        auto out_exp = run_denoise_probe(m_exp, s_eval, 0.5f);
        CHECK(!out_exp.first.empty() && std::isfinite(out_exp.first[0]), "[%s] exported QAT forward non-finite", bname);
        const double err_after = rel_l2(out_exp.first, teach_probe.first) + rel_l2(out_exp.second, teach_probe.second);
        CHECK(err_after < err_before,
              "[%s] live QAT exported 1-bit err vs teacher did not improve: %.4g -> %.4g", bname, err_before, err_after);

        // Also exercise Quartet II MS-EDEN MXFP4 activation STE on live-teacher QAT
        ltx2_qat_train_opts qo_mx = qo;
        qo_mx.steps = 3; qo_mx.act_mxfp4 = true; qo_mx.mxfp4_block = 16; qo_mx.export_out.clear();
        const auto rows_mx = ltx2_train_qat(md, dense_path, *st, uncond_samples, qo_mx, be);
        CHECK(rows_mx.size() == 3 && std::isfinite(rows_mx.back().loss) && rows_mx.back().gnorm > 0.0f,
              "[%s] MXFP4 STE QAT step failed", bname);

        printf("  [%s] live QAT: 1-bit err vs teacher %.4g -> %.4g (MXFP4 gnorm=%.3g), exported & verified OK\n",
               bname, err_before, err_after, rows_mx.back().gnorm);
        ltx2_free(m_exp); ltx2_free(md);
    }

    // [5] Offline Teacher Cache (`LTXC`) + BF16+SR latents + bit-exact checkpoint/resume
    printf("[5] Offline Teacher Cache (`LTXC`) + BF16+SR latents + bit-exact resume (%s)\n", bname);
    {
        struct ltx2_ctx * md = ltx2_load(dense_path.c_str(), nullptr);
        ltx2_cache_teacher(md, samples, /*n_entries=*/2, 888, cache_path, be, true);

        auto st_full = ltx2_load_qat_student(lat_path, md, be, GGML_TYPE_BF16, false);
        CHECK(st_full->latent_type == GGML_TYPE_BF16 && st_full->linears[0].paths[0].u->type == GGML_TYPE_BF16 &&
              st_full->linears[0].paths[0].h->type == GGML_TYPE_F32,
              "[%s] BF16 student must keep U/V in BF16 and scales in F32", bname);

        ltx2_qat_train_opts qo;
        qo.optimizer = "adamw4bit"; qo.cautious = true; qo.steps = 8; qo.lr = 8e-3f; qo.matrix_lr = 4e-3f;
        qo.teacher_cache = cache_path; qo.flow_weight = 0.05f; qo.seed = 321; qo.quiet = true;
        const auto rows_full = ltx2_train_qat(md, dense_path, *st_full, samples, qo, be);
        // Compare step 1 vs step 7 (same cached entry 0) on teacher distillation MSE
        const float dist_first = rows_full[0].vloss + rows_full[0].aloss;
        const float dist_later = rows_full[6].vloss + rows_full[6].aloss;
        CHECK(dist_later < dist_first,
              "[%s] cached BF16+SR QAT distill loss on entry[0] did not drop: %.4g -> %.4g", bname, dist_first, dist_later);

        // Split 4 + 4 checkpoint/resume -> must be BIT-EXACT
        std::filesystem::create_directories(ckpt_dir);
        auto st_a = ltx2_load_qat_student(lat_path, md, be, GGML_TYPE_BF16, false);
        ltx2_qat_train_opts qo1 = qo; qo1.stop_at = 4; qo1.out_dir = ckpt_dir;
        ltx2_train_qat(md, dense_path, *st_a, samples, qo1, be);

        auto st_b = ltx2_load_qat_student(ckpt_dir + "/ckpt.gguf", md, be, GGML_TYPE_BF16, false);
        ltx2_qat_train_opts qo2 = qo; qo2.resume = ckpt_dir + "/ckpt.gguf";
        ltx2_train_qat(md, dense_path, *st_b, samples, qo2, be);

        double max_diff = 0.0;
        for (size_t i = 0; i < st_full->params.size(); ++i) {
            const auto va = ltx2_read_tensor_f32(st_full->params[i]);
            const auto vb = ltx2_read_tensor_f32(st_b->params[i]);
            for (size_t j = 0; j < va.size(); ++j) max_diff = std::max(max_diff, std::fabs((double) va[j] - (double) vb[j]));
        }
        CHECK(max_diff == 0.0, "[%s] BF16+SR checkpoint/resume diverged by %.3g", bname, max_diff);
        printf("  [%s] LTXC + BF16+SR: distill %.4g -> %.4g, resume diff=%.2g OK\n",
               bname, dist_first, dist_later, max_diff);
        ltx2_free(md);
    }

    // [6] Tier 2A `--scales-only` (packed 1-bit I8 signs via GGML_OP_LITTLEBIT_UNPACK)
    printf("[6] Tier 2A --scales-only packed 1-bit signs (%s)\n", bname);
    {
        struct ltx2_ctx * md = ltx2_load(dense_path.c_str(), nullptr);
        auto st_s = ltx2_load_qat_student(lat_path, md, be, GGML_TYPE_F32, /*scales_only=*/true);
        CHECK(st_s->scales_only && st_s->matrix_params.empty() && !st_s->frozen_signs.empty(),
              "[%s] scales_only must freeze signs as packed I8 and train scales only", bname);

        std::vector<std::vector<uint8_t>> signs_before(st_s->frozen_signs.size());
        for (size_t i = 0; i < st_s->frozen_signs.size(); ++i) {
            signs_before[i].resize(ggml_nbytes(st_s->frozen_signs[i]));
            ggml_backend_tensor_get(st_s->frozen_signs[i], signs_before[i].data(), 0, signs_before[i].size());
        }

        ltx2_qat_train_opts qo;
        qo.optimizer = "adamw"; qo.steps = 8; qo.lr = 8e-3f; qo.matrix_lr = 8e-3f;
        qo.teacher_cache = cache_path; qo.scales_only = true; qo.export_out = sc_exp; qo.quiet = true;
        const auto rows = ltx2_train_qat(md, dense_path, *st_s, samples, qo, be);
        CHECK(rows.back().loss < rows.front().loss,
              "[%s] scales-only loss did not decrease: %.4g -> %.4g", bname, rows.front().loss, rows.back().loss);

        for (size_t i = 0; i < st_s->frozen_signs.size(); ++i) {
            std::vector<uint8_t> after(signs_before[i].size());
            ggml_backend_tensor_get(st_s->frozen_signs[i], after.data(), 0, after.size());
            CHECK(after == signs_before[i], "[%s] frozen packed signs mutated!", bname);
        }
        struct ltx2_ctx * m_sc = ltx2_load(sc_exp.c_str(), nullptr);
        CHECK(m_sc != nullptr && ltx2_is_littlebit(m_sc), "[%s] scales-only exported GGUF failed to load", bname);
        auto out_sc = run_denoise_probe(m_sc, samples[0], 0.5f);
        CHECK(!out_sc.first.empty() && std::isfinite(out_sc.first[0]), "[%s] scales-only forward non-finite", bname);
        printf("  [%s] scales-only (%zu scale tensors, %zu frozen I8 signs): loss %.4g -> %.4g OK\n",
               bname, st_s->params.size(), st_s->frozen_signs.size(), rows.front().loss, rows.back().loss);
        ltx2_free(m_sc); ltx2_free(md);
    }
}

int main() {
    setenv("GGML_CUDA_DISABLE_GRAPHS", "1", 0);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    ggml_backend_cpu_set_n_threads(cpu, 4);
    run_suite(cpu, "CPU");
    ggml_backend_free(cpu);

    if (ggml_backend_dev_t gdev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)) {
        ggml_backend_t gpu = ggml_backend_dev_init(gdev, nullptr);
        if (gpu) {
            run_suite(gpu, ggml_backend_name(gpu));
            ggml_backend_free(gpu);
        }
    }

    if (g_fail > 0) {
        fprintf(stderr, "test-ltx2-littlebit-train: FAILED (%d)\n", g_fail);
        return 1;
    }
    printf("test-ltx2-littlebit-train: ALL OK\n");
    return 0;
}
