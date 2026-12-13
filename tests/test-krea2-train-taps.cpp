// Tests for TAPS-MODE training and scope "full" -- the text-fusion capability.
//
// Kept out of tests/test-diffusion-train.cpp because the interesting cases here
// need a CUDA backend, while that binary's model-gated tests are deliberately
// CPU-only and CPU-affordable.
//
// WHAT THE MODEL-GATED TEST IS ACTUALLY FOR. The failure this whole capability
// exists to prevent is TRAINING NOTHING: the 38 extra text-side pairs get
// created, `init` reports 264, the job succeeds, and the loss moves -- because
// the other 226 pairs are learning -- while the text-fusion layers never
// change. A pair count cannot see that. So the assertion is on the GRADIENT:
// every pair's B matrix starts at EXACTLY zero and AdamW leaves a
// zero-gradient parameter at exactly zero, so a non-zero max|B| after a step is
// proof a gradient reached those pairs.
//
// AND IT IS ASSERTED ON `txtfusion.` ALONE, not on "the text side". The 38
// text-side pairs are four unrelated groups: `tmlp.`, `txtmlp.` and `tproj.`
// live in the transformer graph and receive gradients in EVERY mode, refiner or
// not. Only the 33 `txtfusion.*` pairs depend on the refiner being wired into
// the training graph with this context as its LoRA owner. A probe run that
// dropped exactly that wiring (`lora_owner = nullptr`) still showed the
// text-side group at max|B| = 1e-3, carried entirely by the other five pairs --
// so an assertion at that granularity would have passed on the very bug this
// file exists to catch.
//
//   # weight-free refusals only (no GPU, no model):
//   ./build/bin/test-krea2-train-taps
//
//   # the real thing, on a CUDA host:
//   LLAMA_KREA2_BASE_GGUF=$HOME/models/krea2-turbo/krea2-turbo-q8_0.gguf
//     ./build/bin/test-krea2-train-taps
//
// KREA2_TAPS_TEST_RES (default 128) and KREA2_TAPS_TEST_ROWS (default 8) keep
// the GPU run tiny; the point is the gradient, not the loss curve.

#include "llama-diffusion-train.h"
#include "llama-dit.h"
#include "../src/llama-dit-internal.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <unistd.h>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

static uint64_t rng_state = 0x2026090712345678ULL;
static float next_normal() {
    // splitmix64 + Box-Muller; self-contained so the test has no RNG deps.
    auto nextu = []() -> double {
        uint64_t z = (rng_state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return (double)((z >> 11) + 1) * (1.0 / 9007199254740993.0);
    };
    const double u1 = nextu(), u2 = nextu();
    return (float)(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
}
static void fill_normal(std::vector<float> & v, float sd) {
    for (float & x : v) x = next_normal() * sd;
}

// Mirrors tools/server/server-diffusion-train.cpp's train_have_cuda_backend():
// walk EVERY registered device, not just ggml_backend_dev_by_type()'s first
// GPU. A host can register a non-CUDA GPU ahead of a CUDA one (this fleet has
// Vulkan and ROCm boxes), and stopping at the first GPU would make this test
// silently SKIP the CUDA case on such a host instead of running it.
static bool have_cuda_device() {
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (!dev || ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) { continue; }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        const char * n = reg ? ggml_backend_reg_name(reg) : nullptr;
        if (n && strncmp(n, "CUDA", 4) == 0) { return true; }
    }
    return false;
}

// ─────────────────────────────────────────────────────────────────────────────
// Weight-free: the argument refusals that do not need a checkpoint
// ─────────────────────────────────────────────────────────────────────────────

// Run `fn` with stderr captured into `out`. dup/dup2 rather than freopen so the
// original stderr is restored exactly, whatever it was pointing at. Mirrors
// tests/test-ltx2.cpp's helper of the same name.
template <typename F>
static bool capture_stderr(std::string & out, F fn) {
    const char * tmp = "./krea2-taps-stderr-capture.txt";
    fflush(stderr);
    const int saved = dup(fileno(stderr));
    FILE * f = fopen(tmp, "w");
    if (!f || saved < 0) { if (f) { fclose(f); } return false; }
    dup2(fileno(f), fileno(stderr));
    fn();
    fflush(stderr);
    dup2(saved, fileno(stderr));
    close(saved);
    fclose(f);
    out.clear();
    FILE * r = fopen(tmp, "r");
    if (r) {
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), r)) > 0) { out.append(buf, n); }
        fclose(r);
    }
    remove(tmp);
    return true;
}

// Pin exact membership, not just a pair count: attention gate is included,
// similarly named MLP/text-fusion gates and non-matmul tensors are excluded.
static int test_attention_scope_targets() {
    int targets = 0;
    for (int block = 0; block < 28; ++block) {
        const std::string prefix = "blocks." + std::to_string(block) + ".";
        for (const char * module : {"wq", "wk", "wv", "wo", "gate"}) {
            const std::string name = prefix + "attn." + module + ".weight";
            TEST_ASSERT(dit_krea2_lora_target_attention(name), "missing attention target");
            ++targets;
            TEST_ASSERT(!dit_krea2_lora_target_attention(name + ".lora_a"), "no adapter tensors");
        }
        for (const char * module : {"gate", "up", "down"}) {
            TEST_ASSERT(!dit_krea2_lora_target_attention(prefix + "mlp." + module + ".weight"),
                        "block MLP must remain frozen");
        }
    }
    TEST_ASSERT(targets == 140, "28 blocks times five attention targets");
    for (const char * name : {
            "first.weight", "last.linear.weight", "tmlp.0.weight", "tmlp.2.weight",
            "tproj.1.weight", "txtmlp.1.weight", "txtmlp.3.weight", "txtfusion.projector.weight",
            "txtfusion.layerwise_blocks.0.attn.wq.weight", "txtfusion.refiner_blocks.0.attn.gate.weight",
            "blocks.0.attn.wq.bias", "blocks.0.attn.q_norm.weight", "blocks.x.attn.wq.weight",
            "prefix.blocks.0.attn.wq.weight", "blocks.0.attn.wq.weight.suffix"}) {
        TEST_ASSERT(!dit_krea2_lora_target_attention(name), "unexpected attention target");
    }
    TEST_PASS("test_attention_scope_targets");
    return 0;
}

static int test_scope_argument_refusals() {
    llama_dit_train_params p = llama_dit_train_default_params();

    // The v1 default must not have changed underneath this capability.
    TEST_ASSERT(p.scope && strcmp(p.scope, "official") == 0, "default scope is \"official\"");
    TEST_ASSERT(p.text_taps == 0, "default text_taps is 0 (pre-fused text)");

    // A nonexistent path is refused too, at model load, so `== nullptr` alone
    // cannot tell "the argument validation ran" from "the argument validation
    // is gone and the load failed instead" -- both return nullptr. Capture
    // stderr and check WHICH message fired: the argument-refusal text must be
    // present, and "failed to load DiT" (the load-stage message) must be
    // absent, which is only true if the refusal happened before the load was
    // even attempted.
    struct llama_dit_train_ctx * ctx = nullptr;
    std::string err;

    p.scope = "sideways";
    TEST_ASSERT(capture_stderr(err, [&]() {
                    ctx = llama_dit_train_init("/nonexistent/krea2.gguf", &p);
                }),
                "stderr capture setup failed");
    TEST_ASSERT(ctx == nullptr, "an unknown scope is refused");
    TEST_ASSERT(err.find("unknown scope") != std::string::npos,
                "refusal names the unknown-scope validation");
    TEST_ASSERT(err.find("failed to load DiT") == std::string::npos,
                "refusal fires before any load is attempted (unknown scope)");

    // "full" with pre-fused text: refused on the REQUEST (text_taps = 0), which
    // is checked before the model load and so is reachable here.
    p.scope     = "full";
    p.text_taps = 0;
    TEST_ASSERT(capture_stderr(err, [&]() {
                    ctx = llama_dit_train_init("/nonexistent/krea2.gguf", &p);
                }),
                "stderr capture setup failed");
    TEST_ASSERT(ctx == nullptr, "scope \"full\" with text_taps=0 is refused");
    TEST_ASSERT(err.find("needs the text-fusion refiner") != std::string::npos,
                "refusal names the full+text_taps=0 validation");
    TEST_ASSERT(err.find("failed to load DiT") == std::string::npos,
                "refusal fires before any load is attempted (full, text_taps=0)");

    p.text_taps = -1;
    p.scope     = "official";
    TEST_ASSERT(capture_stderr(err, [&]() {
                    ctx = llama_dit_train_init("/nonexistent/krea2.gguf", &p);
                }),
                "stderr capture setup failed");
    TEST_ASSERT(ctx == nullptr, "a negative text_taps is refused");
    TEST_ASSERT(err.find("text_taps must be >= 0") != std::string::npos,
                "refusal names the negative-text_taps validation");
    TEST_ASSERT(err.find("failed to load DiT") == std::string::npos,
                "refusal fires before any load is attempted (negative text_taps)");

    // Attention has no text-side trainables: fused and taps both pass scope
    // validation on CPU, reaching the deliberately nonexistent model path.
    p.scope = "attention";
    p.force_cpu = true;
    for (int taps : {0, 12}) {
        p.text_taps = taps;
        TEST_ASSERT(capture_stderr(err, [&]() {
                        ctx = llama_dit_train_init("/nonexistent/krea2.gguf", &p);
                    }), "stderr capture setup failed");
        TEST_ASSERT(ctx == nullptr, "nonexistent model refused");
        TEST_ASSERT(err.find("failed to load DiT") != std::string::npos,
                    "attention reaches model loading with fused or taps on CPU");
    }

    TEST_PASS("test_scope_argument_refusals");
    return 0;
}

// ─────────────────────────────────────────────────────────────────────────────
// Model-gated
// ─────────────────────────────────────────────────────────────────────────────

// scope "full" on a CPU backend must be refused, and the refusal must be about
// the BACKEND. This runs anywhere a checkpoint is present -- including a CUDA
// host, because force_cpu pins the context to the CPU regardless.
static int test_full_scope_refused_on_cpu() {
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (!gguf) {
        printf("SKIPPED: test_full_scope_refused_on_cpu (set LLAMA_KREA2_BASE_GGUF)\n");
        return 0;
    }
    llama_dit_train_params p = llama_dit_train_default_params();
    p.rank       = 2;
    p.alpha      = 2.0f;
    p.scope      = "full";
    p.text_taps  = 12;
    p.accum      = 1;
    p.resolution = 128;
    p.text_rows  = 8;
    p.caption_dropout = 0.0f;
    p.force_cpu  = true;

    llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
    TEST_ASSERT(c == nullptr,
                "scope \"full\" must be refused on a CPU backend -- the text-fusion backward's "
                "strided ADD has no CPU kernel");

    // ...and the SAME geometry in scope "official" must still come up on CPU,
    // so the refusal above is provably about the scope's gradient path and not
    // about taps mode being broken on CPU.
    p.scope = "official";
    llama_dit_train_ctx * ok = llama_dit_train_init(gguf, &p);
    TEST_ASSERT(ok != nullptr,
                "taps mode with scope \"official\" must still initialise on CPU (the refiner runs "
                "forward-only there; no txtfusion parameter means no strided backward)");
    printf("  taps + official on CPU: %d pairs, text_dim=%d, backend=%s\n",
           llama_dit_train_pair_count(ok), llama_dit_train_text_dim(ok),
           llama_dit_train_backend_name(ok));
    TEST_ASSERT(llama_dit_train_pair_count(ok) == 226, "official scope is 226 pairs");
    llama_dit_train_free(ok);

    TEST_PASS("test_full_scope_refused_on_cpu");
    return 0;
}

// THE TEST THAT MATTERS. scope "full" on CUDA: 264 pairs, and the text-side
// pairs actually receive a gradient.
static int test_full_scope_trains_txtfusion_on_cuda() {
    const char * gguf = getenv("LLAMA_KREA2_BASE_GGUF");
    if (!gguf) {
        printf("SKIPPED: test_full_scope_trains_txtfusion_on_cuda (set LLAMA_KREA2_BASE_GGUF)\n");
        return 0;
    }
    if (!have_cuda_device()) {
        printf("SKIPPED: test_full_scope_trains_txtfusion_on_cuda (no CUDA backend registered)\n");
        return 0;
    }

    const int res  = getenv("KREA2_TAPS_TEST_RES")  ? atoi(getenv("KREA2_TAPS_TEST_RES"))  : 128;
    const int rows = getenv("KREA2_TAPS_TEST_ROWS") ? atoi(getenv("KREA2_TAPS_TEST_ROWS")) : 8;

    llama_dit_train_params p = llama_dit_train_default_params();
    p.rank            = 4;
    p.alpha           = 4.0f;
    p.scope           = "full";
    p.text_taps       = 12;
    p.lr              = 1e-3f;
    p.warmup_steps    = 1;
    p.total_steps     = 2;
    p.accum           = 1;
    p.resolution      = res;
    p.text_rows       = rows;
    p.caption_dropout = 0.0f;
    p.seed            = 4242;
    p.force_cpu       = false;

    llama_dit_train_ctx * c = llama_dit_train_init(gguf, &p);
    TEST_ASSERT(c != nullptr, "scope \"full\" + taps must initialise on a CUDA backend");

    const char * be = llama_dit_train_backend_name(c);
    printf("  backend=%s\n", be ? be : "(null)");
    TEST_ASSERT(be && strncmp(be, "CUDA", 4) == 0, "the trainer really got a CUDA backend");

    const int n_pairs  = llama_dit_train_pair_count(c);
    const int text_dim = llama_dit_train_text_dim(c);
    printf("  pairs=%d text_dim=%d\n", n_pairs, text_dim);
    TEST_ASSERT(n_pairs == 264, "scope \"full\" is 264 pairs on the shipped 28-block checkpoint");
    // 12 taps x 2560 refiner dim: the trainer takes the RAW tap stack, not the
    // 2560-wide fused stream. This is the wire contract the taps cache writes.
    TEST_ASSERT(text_dim == 12 * 2560, "taps mode widens the text input to n_taps * refiner_dim");

    // BEFORE: every B is exactly zero, by construction.
    float fus_b = -1.0f, all_b = -1.0f;
    const int n_fus = llama_dit_train_pair_b_absmax(c, "txtfusion.", &fus_b);
    const int n_all = llama_dit_train_pair_b_absmax(c, nullptr, &all_b);
    printf("  txtfusion pairs=%d (of %d), max|B| before any step: txtfusion=%.9g all=%.9g\n",
           n_fus, n_all, (double)fus_b, (double)all_b);
    // 4 refiner blocks x 8 matmul weights + the 12->1 projector.
    TEST_ASSERT(n_fus == 33, "33 of the 264 pairs are txtfusion.*");
    TEST_ASSERT(n_all == 264, "the prefix-free query sees every pair");
    TEST_ASSERT(all_b == 0.0f, "every B starts at exactly zero");

    const int lat_elems = llama_dit_train_latent_elems(c);
    std::vector<float> lat((size_t)lat_elems);
    fill_normal(lat, 1.0f);
    std::vector<float> taps((size_t)text_dim * rows);
    fill_normal(taps, 0.5f);

    const float * lp = lat.data();
    const float * tp = taps.data();
    const int     tr = rows;
    float loss = 0.0f;
    TEST_ASSERT(llama_dit_train_step(c, &lp, &tp, &tr, 1, nullptr, 0, &loss),
                "one taps-mode training step on CUDA");
    TEST_ASSERT(std::isfinite(loss), "loss is finite");
    printf("  step 1 loss=%.6f\n", (double)loss);

    // AFTER: the whole point. A zero gradient leaves AdamW's update at exactly
    // zero (m = v = 0), so a non-zero B is only reachable through a gradient.
    float img_b = -1.0f;
    const int n_fus2 = llama_dit_train_pair_b_absmax(c, "txtfusion.", &fus_b);
    llama_dit_train_pair_b_absmax(c, "blocks.", &img_b);
    printf("  max|B| after one step: txtfusion=%.9g image-blocks=%.9g\n",
           (double)fus_b, (double)img_b);
    TEST_ASSERT(n_fus2 == n_fus, "the txtfusion pair set did not change");
    TEST_ASSERT(img_b > 0.0f,
                "the image blocks learned nothing either -- this step did not train at all, so "
                "the txtfusion assertion below would be meaningless");
    TEST_ASSERT(fus_b > 0.0f,
                "THE TXTFUSION PAIRS RECEIVED NO GRADIENT: their B matrices are still exactly "
                "zero after a completed step, so scope \"full\" trained nothing in the "
                "text-fusion refiner even though the pairs exist and the loss moved");

    llama_dit_train_free(c);
    TEST_PASS("test_full_scope_trains_txtfusion_on_cuda");
    return 0;
}

int main() {
    printf("=== krea2 taps-mode / scope \"full\" tests ===\n");
    int failed = 0;
    failed += test_attention_scope_targets();
    failed += test_scope_argument_refusals();
    failed += test_full_scope_refused_on_cpu();
    failed += test_full_scope_trains_txtfusion_on_cuda();
    if (failed) {
        printf("\n%d test(s) FAILED\n", failed);
        return 1;
    }
    printf("\nAll tests passed\n");
    return 0;
}
