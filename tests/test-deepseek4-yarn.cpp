// DeepSeek V4 Flash RoPE / YaRN at PRODUCTION values (Task 12.5 step 2): the rotation our graph applies (dsv4_rope_probe = dsv4_rope_for + ggml_rope_ext, the
// parameters of every q / window kv / compressed entry / inverse-RoPE call) against a table generated from the reference `precompute_freqs_cis`
// (tests/deepseek4/gen_yarn_table.py: rope_head_dim 64, original context 65536, factor 16, beta 32 / 1, compress_rope_theta 160000; ratio-0 layers rope_theta 10000
// with NO YaRN) at positions 0, 1, 255, 65535, 65536, 262143.
//
// Needs DSV4_YARN_DIR = the directory written by `gen_yarn_table.py OUT_DIR SRC_GGUF` (yarn_table.json, dsv4-prodrope.gguf); prints SKIP without it.
// The GGUF goes through the REAL loader (the tiny f32 model with original_context_length patched to 65536), so the key -> hparams mapping is part of the
// check; the production head geometry cannot be loaded here (tiny head_dim 48 < 64), so rope.dimension_count is the one hparam the test overrides (n_rot = 64).
//
// What "equal" means: a rotation angle is p * freq, and at p = 262143 a float32 angle has an ulp of 0.03 rad, so the float32 reference itself is 6e-3 away from the
// exact (float64) value there. Every pair is therefore compared with a tolerance of 1e-5 + 4 ulp32(angle of that pair): both implementations are float32 and each is
// within an ulp or two of the exact angle. A wrong ramp, base, factor, original length or a missing / extra YaRN moves the angle of the affected pairs by far
// more than that (they scale the frequency by up to 16x), and the magnitude check (|rotated pair| == |probe pair|, the YaRN attn_factor must cancel) catches the
// mscale. The measured worst errors are printed per position. DSV4_TEST_ONLY=<substring> selects one test.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include "../src/llama-model.h"
#include "../src/models/models.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <unistd.h>

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d)\n", #cond, __FILE__, __LINE__); fflush(stderr); _exit(1); } } while (0)
#define CHECKF(cond, ...) do { if (!(cond)) { fprintf(stderr, "CHECK failed: %s (%s:%d): ", #cond, __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fputc('\n', stderr); fflush(stderr); _exit(1); } } while (0)

static bool want(const char * name) {
    const char * only = getenv("DSV4_TEST_ONLY");
    return !only || !*only || strstr(name, only) != nullptr;
}

// ggml graph of one rope probe: x [rd, 1, 1] at one position, CPU
static std::vector<float> run_probe(const llama_hparams & hp, uint32_t ratio, const std::vector<float> & x, int32_t pos) {
    ggml_init_params ip = { 16u * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    CHECK(ctx);
    ggml_tensor * tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, (int64_t) x.size(), 1, 1);
    ggml_tensor * tp = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_set_input(tx); ggml_set_input(tp);
    ggml_tensor * out = dsv4_rope_probe(ctx, tx, tp, hp, ratio);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    CHECK(cpu);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    CHECK(buf);
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(tp, &pos, 0, sizeof(pos));
    CHECK(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
    std::vector<float> y(x.size());
    ggml_backend_tensor_get(out, y.data(), 0, y.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_backend_free(cpu);
    ggml_free(ctx);
    return y;
}

static double ulp32(double v) {
    v = std::fabs(v);
    if (v < 1.2e-38) return 1.4e-45;
    int e; std::frexp(v, &e);
    return std::ldexp(1.0, e - 24);
}

struct yarn_ctx {
    std::string                dir;
    nlohmann::json             tab;
    llama_model *         model = nullptr;
    llama_hparams         hp;     // the loaded hparams with n_rot overridden
    std::vector<float>         probe;
    std::vector<int>           pos;
};

struct class_result { double worst32 = 0, worst64 = 0, worst_mag = 0, worst_emu = 0; double worst_ratio32 = 0, worst_ratio64 = 0; };

// compares one layer class at every position; returns the worst error and the worst error / tolerance ratio (a pass needs ratio < 1)
static class_result compare_class(yarn_ctx & Y, const char * cls, uint32_t ratio, bool verbose) {
    const auto & rec = Y.tab["classes"][cls];
    class_result res;
    const int rd = (int) Y.probe.size();
    for (size_t pi = 0; pi < Y.pos.size(); ++pi) {
        const std::vector<float> y = run_probe(Y.hp, ratio, Y.probe, Y.pos[pi]);
        const auto ref32 = rec["ref32"][pi].get<std::vector<double>>();
        const auto ref64 = rec["ref64"][pi].get<std::vector<double>>();
        const auto ang   = rec["angle64"][pi].get<std::vector<double>>();
        const auto emu   = rec["ggml32"][pi].get<std::vector<double>>();
        double w32 = 0, w64 = 0, wmag = 0, r32 = 0, r64 = 0, wemu = 0;
        for (int i = 0; i < rd / 2; ++i) {
            // error budget of a float32 angle: ggml builds pair i's angle by i multiplications by theta_scale (each rounds, relative 2^-24) plus the powf, the
            // freq_scale product and the ramp mix; the reference rounds p * freq once. So |angle error| <= angle * (i + 4) * 2^-23 + a few ulp, and the rotated
            // pair moves by at most that much (|pair| ~ 1). The reference's own float32 error is inside the same budget.
            const double tol = 1e-5 + 2.0 * ulp32(ang[i]) + std::fabs(ang[i]) * (i + 4) * std::ldexp(1.0, -23);
            for (int k = 0; k < 2; ++k) {
                const double a = y[2 * i + k];
                w32 = std::max(w32, std::fabs(a - ref32[2 * i + k]));
                w64 = std::max(w64, std::fabs(a - ref64[2 * i + k]));
                wemu = std::max(wemu, std::fabs(a - emu[2 * i + k]));
                r32 = std::max(r32, std::fabs(a - ref32[2 * i + k]) / tol);
                r64 = std::max(r64, std::fabs(a - ref64[2 * i + k]) / tol);
            }
            const double m0 = std::hypot((double) Y.probe[2 * i], (double) Y.probe[2 * i + 1]);
            const double m1 = std::hypot((double) y[2 * i], (double) y[2 * i + 1]);
            wmag = std::max(wmag, std::fabs(m1 - m0));
        }
        if (verbose) {
            printf("    %-10s pos %-7d max|ours-ref32| %.3e  max|ours-ref64| %.3e  max|ours-ggml32 emulation| %.2e  magnitude drift %.1e  (err/budget: %.3f ref32, %.3f ref64)\n",
                   cls, Y.pos[pi], w32, w64, wemu, wmag, r32, r64);
        }
        res.worst32 = std::max(res.worst32, w32); res.worst64 = std::max(res.worst64, w64); res.worst_mag = std::max(res.worst_mag, wmag); res.worst_emu = std::max(res.worst_emu, wemu);
        res.worst_ratio32 = std::max(res.worst_ratio32, r32); res.worst_ratio64 = std::max(res.worst_ratio64, r64);
    }
    return res;
}

static void test_hparams_are_production(yarn_ctx & Y) {
    printf("hparams_are_production\n");
    const auto & h = Y.model->hparams;
    printf("    loaded: n_ctx_train %u, rope_freq_base %.1f, compress_rope_theta %.1f, freq_scale %.6f (1/%.1f), n_ctx_orig_yarn %u, beta %.1f / %.1f, n_rot override %u\n",
           h.n_ctx_train, h.rope_freq_base_train, h.dsv4_compress_rope_theta, h.rope_freq_scale_train, 1.0 / h.rope_freq_scale_train, h.n_ctx_orig_yarn,
           h.yarn_beta_fast, h.yarn_beta_slow, Y.hp.n_rot());
    CHECK(h.n_ctx_train == 1048576);
    CHECK(h.rope_freq_base_train == 10000.0f);
    CHECK(h.dsv4_compress_rope_theta == 160000.0f);
    CHECK(std::fabs(1.0 / h.rope_freq_scale_train - 16.0) < 1e-6);
    CHECK(h.n_ctx_orig_yarn == 65536);
    CHECK(h.yarn_beta_fast == 32.0f && h.yarn_beta_slow == 1.0f);
    CHECK(Y.hp.n_rot() == 64);
    // the loaded model really has compressed layers (otherwise the loader would not have kept the YaRN keys)
    bool any = false;
    for (uint32_t i = 0; i < h.n_layer(); ++i) any = any || h.dsv4_compress_ratio[i] != 0;
    CHECK(any);
}

// the float32 noise floor of the reference itself: the table at 262143 is up to ~6e-3 from the exact value, so a tolerance below that would only test float32 luck
static void test_yarn_production(yarn_ctx & Y) {
    printf("yarn_production (rd 64, original ctx 65536, theta 160000, factor 16, beta 32/1)\n");
    for (const char * cls : { "compressed", "ratio0" }) {
        const uint32_t ratio = std::string(cls) == "ratio0" ? 0 : 4;
        const class_result r = compare_class(Y, cls, ratio, true);
        printf("  %s: worst |ours - ref32| %.3e, worst |ours - ref64| %.3e, worst |ours - ggml32 emulation| %.2e, magnitude drift %.2e; worst err/budget %.3f (ref32), %.3f (ref64)\n",
               cls, r.worst32, r.worst64, r.worst_emu, r.worst_mag, r.worst_ratio32, r.worst_ratio64);
        // (A) ggml's formulas in float64 equal the reference's (asserted by gen_yarn_table.py, 1e-11); (B) our output IS those formulas in float32, op for op
        CHECKF(r.worst_emu < 2e-6, "%s: ours differs from the float32 emulation of ggml's rope (%.2e): the parameters passed are not the ones the table assumes", cls, r.worst_emu);
        // (C) and therefore within the float32 error budget of both references
        CHECKF(r.worst_ratio32 < 1.0, "%s: ours differs from the reference table beyond float32 noise (err/budget %.3f)", cls, r.worst_ratio32);
        CHECKF(r.worst_ratio64 < 1.0, "%s: ours differs from the exact value beyond float32 noise (err/budget %.3f)", cls, r.worst_ratio64);
        CHECKF(r.worst_mag < 1e-5, "%s: the YaRN attention factor does not cancel (pair magnitude drift %.2e)", cls, r.worst_mag);
    }
    // ratio 128 uses the same table as ratio 4 (the class is "compressed")
    const class_result r128 = compare_class(Y, "compressed", 128, false);
    CHECK(r128.worst_ratio32 < 1.0 && r128.worst_ratio64 < 1.0 && r128.worst_emu < 2e-6);
}

// the two classes really are different tables (so neither can pass by being compared with the other's reference)
static void test_classes_differ(yarn_ctx & Y) {
    printf("classes_differ\n");
    // ratio-0 layers against the COMPRESSED reference must fail the tolerance by a wide margin, and the other way round: the check can fail
    const auto & saved = Y.tab;
    nlohmann::json swapped = saved;
    swapped["classes"]["ratio0"] = saved["classes"]["compressed"];
    swapped["classes"]["compressed"] = saved["classes"]["ratio0"];
    yarn_ctx Z = Y;
    Z.tab = swapped;
    const class_result a = compare_class(Z, "ratio0", 0, false);
    const class_result b = compare_class(Z, "compressed", 4, false);
    printf("    ratio-0 rope vs the compressed table: err/budget %.0f; compressed rope vs the ratio-0 table: err/budget %.0f\n", a.worst_ratio32, b.worst_ratio32);
    CHECK(a.worst_ratio32 > 100.0 && b.worst_ratio32 > 100.0);
    // YaRN really changes the slow pairs: the compressed class is theta 160000 + YaRN, so its slowest pair is far slower than ratio 0's (theta 10000 and no YaRN)
    const auto f0 = Y.tab["classes"]["ratio0"]["freqs64"].get<std::vector<double>>();
    const auto fc = Y.tab["classes"]["compressed"]["freqs64"].get<std::vector<double>>();
    CHECK(fc.size() == f0.size() && f0.size() == 32);
    CHECK(fc[0] == f0[0]);                      // pair 0 has frequency 1 in both (exponent 0, and the ramp keeps the fast pairs un-interpolated)
    CHECK(fc.back() < f0.back() * 0.01);        // the slowest pair: theta 16x (160000 / 10000 to the power 62/64) and YaRN 1/16
}

int main() {
    const char * dir = getenv("DSV4_YARN_DIR");
    if (!dir || !*dir) {
        printf("test-deepseek4-yarn: SKIP (DSV4_YARN_DIR not set)\n");
        return 0;
    }
    setvbuf(stdout, nullptr, _IOLBF, 0);
    llama_backend_init();
    yarn_ctx Y;
    Y.dir = dir;
    {
        std::ifstream js(Y.dir + "/yarn_table.json");
        CHECK(js.good());
        Y.tab = nlohmann::json::parse(js);
    }
    Y.pos = Y.tab["positions"].get<std::vector<int>>();
    const auto pv = Y.tab["probe"].get<std::vector<double>>();
    for (double v : pv) Y.probe.push_back((float) v);
    CHECK(Y.tab["rope_head_dim"].get<int>() == 64 && Y.probe.size() == 64);
    CHECK((Y.pos == std::vector<int>{ 0, 1, 255, 65535, 65536, 262143 }));

    llama_model_params mp = llama_model_default_params();
    mp.load_mode = LLAMA_LOAD_MODE_NONE; mp.n_gpu_layers = 0; mp.vocab_only = false;
    Y.model = llama_model_load_from_file((Y.dir + "/dsv4-prodrope.gguf").c_str(), mp);
    CHECK(Y.model);
    Y.hp = Y.model->hparams;
    Y.hp.n_rot_full = Y.hp.n_rot_swa = 64;   // the tiny head_dim (48) caps the loader's rope.dimension_count; the production value, applied to the otherwise loader-derived hparams

    if (want("hparams")) test_hparams_are_production(Y);
    if (want("yarn_production")) test_yarn_production(Y);
    if (want("classes_differ")) test_classes_differ(Y);
    llama_model_free(Y.model);
    printf("ALL PASSED\n");
    return 0;
}
