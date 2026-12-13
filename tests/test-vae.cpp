// Test program for llama-vae module
// Tests VAE encoder and decoder for diffusion models

#include "llama-vae.h"
#include "llama-ltx2.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <utility>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test default parameters for different VAE types
static int test_default_params() {
    // SD 1.5
    {
        struct llama_vae_params params = llama_vae_default_params(LLAMA_VAE_TYPE_SD15);
        TEST_ASSERT(params.vae_type == LLAMA_VAE_TYPE_SD15, "Wrong VAE type");
        TEST_ASSERT(params.in_channels == 3, "Wrong in_channels");
        TEST_ASSERT(params.out_channels == 3, "Wrong out_channels");
        TEST_ASSERT(params.latent_channels == 4, "Wrong latent_channels for SD15");
        TEST_ASSERT(fabsf(params.scaling_factor - 0.18215f) < 1e-5f, "Wrong scaling factor for SD15");
        TEST_ASSERT(params.shift_factor == 0.0f, "SD15 should have no shift factor");
        printf("  SD 1.5: scaling=%.5f, latent_channels=%d\n", params.scaling_factor, params.latent_channels);
    }

    // SDXL
    {
        struct llama_vae_params params = llama_vae_default_params(LLAMA_VAE_TYPE_SDXL);
        TEST_ASSERT(params.vae_type == LLAMA_VAE_TYPE_SDXL, "Wrong VAE type");
        TEST_ASSERT(params.latent_channels == 4, "Wrong latent_channels for SDXL");
        TEST_ASSERT(fabsf(params.scaling_factor - 0.13025f) < 1e-5f, "Wrong scaling factor for SDXL");
        printf("  SDXL: scaling=%.5f, latent_channels=%d\n", params.scaling_factor, params.latent_channels);
    }

    // SD3
    {
        struct llama_vae_params params = llama_vae_default_params(LLAMA_VAE_TYPE_SD3);
        TEST_ASSERT(params.vae_type == LLAMA_VAE_TYPE_SD3, "Wrong VAE type");
        TEST_ASSERT(params.latent_channels == 16, "Wrong latent_channels for SD3");
        TEST_ASSERT(params.shift_factor != 0.0f, "SD3 should have shift factor");
        printf("  SD3: scaling=%.5f, shift=%.5f, latent_channels=%d\n",
               params.scaling_factor, params.shift_factor, params.latent_channels);
    }

    // FLUX
    {
        struct llama_vae_params params = llama_vae_default_params(LLAMA_VAE_TYPE_FLUX);
        TEST_ASSERT(params.vae_type == LLAMA_VAE_TYPE_FLUX, "Wrong VAE type");
        TEST_ASSERT(params.latent_channels == 16, "Wrong latent_channels for FLUX");
        TEST_ASSERT(params.shift_factor != 0.0f, "FLUX should have shift factor");
        printf("  FLUX: scaling=%.5f, shift=%.5f, latent_channels=%d\n",
               params.scaling_factor, params.shift_factor, params.latent_channels);
    }

    TEST_PASS("test_default_params");
    return 0;
}

// Test VAE type names
static int test_type_names() {
    const char * names[] = {
        llama_vae_type_name(LLAMA_VAE_TYPE_SD15),
        llama_vae_type_name(LLAMA_VAE_TYPE_SD20),
        llama_vae_type_name(LLAMA_VAE_TYPE_SDXL),
        llama_vae_type_name(LLAMA_VAE_TYPE_SD3),
        llama_vae_type_name(LLAMA_VAE_TYPE_FLUX),
        llama_vae_type_name(LLAMA_VAE_TYPE_UNKNOWN),
    };

    const char * expected[] = {
        "SD 1.5",
        "SD 2.0/2.1",
        "SDXL",
        "SD3",
        "FLUX",
        "Unknown",
    };

    int n = sizeof(names) / sizeof(names[0]);
    for (int i = 0; i < n; i++) {
        TEST_ASSERT(strcmp(names[i], expected[i]) == 0, "VAE type name mismatch");
        printf("  Type %d: %s\n", i, names[i]);
    }

    TEST_PASS("test_type_names");
    return 0;
}

// Test VAE creation and destruction
static int test_create_free() {
    struct llama_vae_params params = llama_vae_default_params(LLAMA_VAE_TYPE_SD15);

    struct llama_vae_ctx * ctx = llama_vae_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create VAE context");

    // Check getters
    float scaling = llama_vae_get_scaling_factor(ctx);
    TEST_ASSERT(fabsf(scaling - params.scaling_factor) < 1e-5f, "Scaling factor mismatch");

    int downscale = llama_vae_get_downscale_factor(ctx);
    TEST_ASSERT(downscale == 8, "Downscale factor should be 8");

    int latent_ch = llama_vae_get_latent_channels(ctx);
    TEST_ASSERT(latent_ch == params.latent_channels, "Latent channels mismatch");

    struct llama_vae_params retrieved = llama_vae_get_params(ctx);
    TEST_ASSERT(retrieved.vae_type == params.vae_type, "Retrieved params VAE type mismatch");

    llama_vae_free(ctx);
    llama_vae_free(nullptr);  // Should not crash

    TEST_PASS("test_create_free");
    return 0;
}

// Test latent scaling/shifting utilities
static int test_latent_utilities() {
    struct llama_vae_params params = llama_vae_default_params(LLAMA_VAE_TYPE_SD3);
    struct llama_vae_ctx * ctx = llama_vae_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create VAE context");

    // Create a small test tensor
    struct ggml_init_params gparams = {
        /* .mem_size   = */ 1024 * 1024,
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    struct ggml_context * gctx = ggml_init(gparams);
    TEST_ASSERT(gctx != nullptr, "Failed to create GGML context");

    struct ggml_tensor * latent = ggml_new_tensor_4d(gctx, GGML_TYPE_F32, 8, 8, 4, 1);
    float * data = (float *)latent->data;

    // Initialize with known values
    for (int i = 0; i < 8 * 8 * 4; i++) {
        data[i] = 1.0f;
    }

    // Test scaling
    llama_vae_scale_latents(ctx, latent);
    TEST_ASSERT(fabsf(data[0] - params.scaling_factor) < 1e-5f, "Scale latents failed");

    llama_vae_unscale_latents(ctx, latent);
    TEST_ASSERT(fabsf(data[0] - 1.0f) < 1e-5f, "Unscale latents failed");

    // Test shifting (SD3 has shift factor)
    llama_vae_shift_latents(ctx, latent);
    TEST_ASSERT(fabsf(data[0] - (1.0f - params.shift_factor)) < 1e-5f, "Shift latents failed");

    llama_vae_unshift_latents(ctx, latent);
    TEST_ASSERT(fabsf(data[0] - 1.0f) < 1e-5f, "Unshift latents failed");

    ggml_free(gctx);
    llama_vae_free(ctx);

    TEST_PASS("test_latent_utilities");
    return 0;
}

// Test null handling
static int test_null_handling() {
    // These should not crash with null inputs
    llama_vae_free(nullptr);

    float s = llama_vae_get_scaling_factor(nullptr);
    TEST_ASSERT(fabsf(s - 0.18215f) < 1e-5f, "Default scaling factor for null ctx");

    float sh = llama_vae_get_shift_factor(nullptr);
    TEST_ASSERT(sh == 0.0f, "Default shift factor for null ctx");

    int ds = llama_vae_get_downscale_factor(nullptr);
    TEST_ASSERT(ds == 8, "Downscale factor should be 8 for null ctx");

    int lc = llama_vae_get_latent_channels(nullptr);
    TEST_ASSERT(lc == 4, "Default latent channels for null ctx");

    struct llama_vae_params params = llama_vae_get_params(nullptr);
    TEST_ASSERT(params.vae_type == LLAMA_VAE_TYPE_SD15, "Default params for null ctx");

    const char * name = llama_vae_type_name((enum llama_vae_type)999);
    TEST_ASSERT(strcmp(name, "Invalid") == 0, "Invalid type should return 'Invalid'");

    TEST_PASS("test_null_handling");
    return 0;
}

// Test all VAE types can be created
static int test_all_vae_types() {
    enum llama_vae_type types[] = {
        LLAMA_VAE_TYPE_SD15,
        LLAMA_VAE_TYPE_SD20,
        LLAMA_VAE_TYPE_SDXL,
        LLAMA_VAE_TYPE_SD3,
        LLAMA_VAE_TYPE_FLUX,
    };

    int n_types = sizeof(types) / sizeof(types[0]);

    for (int i = 0; i < n_types; i++) {
        struct llama_vae_params params = llama_vae_default_params(types[i]);
        struct llama_vae_ctx * ctx = llama_vae_create(params);
        TEST_ASSERT(ctx != nullptr, "Failed to create VAE context");

        const char * name = llama_vae_type_name(types[i]);
        printf("  Created VAE: %s (scaling=%.5f, latent_ch=%d)\n",
               name, params.scaling_factor, params.latent_channels);

        llama_vae_free(ctx);
    }

    TEST_PASS("test_all_vae_types");
    return 0;
}

// Test encode API (without actual weights)
static int test_encode_api() {
    struct llama_vae_params params = llama_vae_default_params(LLAMA_VAE_TYPE_SD15);
    struct llama_vae_ctx * ctx = llama_vae_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create VAE context");

    // Test null inputs
    struct ggml_tensor * result = llama_vae_encode(nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Encode should return null for null ctx");

    result = llama_vae_encode(ctx, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Encode should return null for null gctx");

    llama_vae_free(ctx);

    TEST_PASS("test_encode_api");
    return 0;
}

// Test decode API (without actual weights)
static int test_decode_api() {
    struct llama_vae_params params = llama_vae_default_params(LLAMA_VAE_TYPE_SD15);
    struct llama_vae_ctx * ctx = llama_vae_create(params);
    TEST_ASSERT(ctx != nullptr, "Failed to create VAE context");

    // Test null inputs
    struct ggml_tensor * result = llama_vae_decode(nullptr, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Decode should return null for null ctx");

    result = llama_vae_decode(ctx, nullptr, nullptr);
    TEST_ASSERT(result == nullptr, "Decode should return null for null gctx");

    llama_vae_free(ctx);

    TEST_PASS("test_decode_api");
    return 0;
}


// ---------------------------------------------------------------------------
// The Qwen-Image 3D VAE's ggml_conv_3d dispatch bound.
//
// ggml_conv_3d materialises an OW*OH*OD x IC*KD*KH*KW im2col in ONE tensor and
// multiplies it in ONE dispatch. ggml-vulkan refuses any op above the device's
// max_buffer_size (4 GiB) and it falls back to the CPU -- slow but correct. The
// band JUST UNDER that is the dangerous one: a 2-4 GiB im2col runs on-device as
// a single dispatch, ~1.95 s was measured at 4 GiB, and the amdgpu compute ring
// gives up at ~2.0 s. A killed dispatch has its fence FORCE-SIGNALLED, so ggml
// sees success and the output buffer holds garbage -- a 200 with a corrupt
// image. These tests pin the two halves of the fix: the budget, and the split.
static int test_conv3d_dispatch_bound() {
    // ---- 1. THE BUDGET IS THE SAME NUMBER AS THE LTX-2.5 VAE'S --------------
    //
    // `llama_vae_device_im2col_budget` is a deliberate duplicate of
    // `ltx2_vae_device_im2col_budget`: llama-vae links only the base
    // library, and pulling in the LTX-2.5 stack for thirty lines of device
    // query would be worse. This is the guard that makes the duplication safe
    // -- if either measured constant drifts, this fails.
    // Direct constant comparison -- the assertions below this one all compare
    // backend-derived values that degenerate to 0/SIZE_MAX on machines without
    // a ceiling-declaring device, so they cannot catch a drifted cap there
    // (review r3: a ~127 MiB drift passed on a ROCm box). This one bites on
    // every machine: it compares the two stacks' cap constants themselves.
    TEST_ASSERT(llama_vae_conv3d_dispatch_cap_bytes() ==
                ltx2_vae_conv3d_dispatch_cap_bytes(),
                "the two conv-dispatch cap constants have drifted apart");
    TEST_ASSERT(llama_vae_device_im2col_budget(nullptr) ==
                ltx2_vae_device_im2col_budget(nullptr),
                "the two im2col budgets must agree with no backend");
    {
        ggml_backend_t cpu = ggml_backend_cpu_init();
        TEST_ASSERT(cpu != nullptr, "the CPU backend must initialise");
        const size_t a = llama_vae_device_im2col_budget(cpu);
        const size_t b = ltx2_vae_device_im2col_budget(cpu);
        TEST_ASSERT(a == b, "the two im2col budgets must agree on the CPU backend");
        TEST_ASSERT(a == SIZE_MAX,
                    "the CPU declares no allocation ceiling, so it must get no chunking -- this "
                    "VAE's DEFAULT backend must be bit-for-bit unchanged by the bound");
        ggml_backend_free(cpu);
    }
    // The device this box actually has, when there is one. Skipped rather than
    // faked on a machine with no accelerator.
    {
        ggml_backend_t dev = ggml_backend_init_best();
        if (dev && strcmp(ggml_backend_name(dev), "CPU") != 0) {
            const size_t a = llama_vae_device_im2col_budget(dev);
            const size_t b = ltx2_vae_device_im2col_budget(dev);
            printf("  backend %s: budget %zu (LTX-2.5: %zu)\n", ggml_backend_name(dev), a, b);
            TEST_ASSERT(a == b, "the two im2col budgets must agree on the real device");
            TEST_ASSERT(a == SIZE_MAX || a <= 256ull * 1024 * 1024,
                        "a device that declares a ceiling must be capped at or below 256 MiB");
        }
        if (dev) { ggml_backend_free(dev); }
    }

    // ---- 2. THE SPLIT ACTUALLY BOUNDS THE EXPOSED CONVS ---------------------
    //
    // This VAE decodes a still image: the graph runs at T=1 throughout, so the
    // LTX-2.5 time-axis split would produce exactly one chunk and bound
    // nothing. Height is the axis with room. At 512x512 -- the resolution where
    // the exposure is worst -- the six 96-channel 3x3x3 convs of the last
    // up-block and conv_out each materialise 512*512 * 96*27 * 4 B = 2.53 GiB,
    // squarely in the 2-4 GiB band. The bound must split them.
    {
        // The SHIPPED cap, read from the code rather than restated here -- a
        // test that hardcodes 256 MiB passes happily while the real constant is
        // raised to the 4 GiB that caused the defect.
        const size_t CAP = llama_vae_conv3d_dispatch_cap_bytes();
        printf("  shipped dispatch cap: %.0f MiB\n", (double) CAP / (1024.0 * 1024.0));
        TEST_ASSERT(CAP == 256ull * 1024 * 1024,
                    "the shipped per-dispatch cap must be 256 MiB -- the 400 ms / 0.787 ms-per-MiB "
                    "derivation rounded down to a power of two. 4 GiB is the ~1.95 s dispatch that "
                    "resets the ring.");
        const int64_t OW = 512, OH = 512, OD = 1;
        const int64_t row = (int64_t) 96 * 3 * 3 * 3;
        const size_t per_row = (size_t) OW * (size_t) OD * (size_t) row * sizeof(float);
        const double whole_gib = (double) per_row * (double) OH / (1024.0 * 1024.0 * 1024.0);
        printf("  512x512 conv_out im2col: %.2f GiB whole\n", whole_gib);
        TEST_ASSERT(whole_gib > 2.0 && whole_gib < 4.0,
                    "the 512x512 96-channel conv must be IN the 2-4 GiB on-device band -- if it "
                    "is not, this test is pinning the wrong conv");

        const int64_t chunk = llama_vae_conv3d_chunk_rows(OH, per_row, CAP);
        TEST_ASSERT(chunk < OH, "the 2.53 GiB conv must be split, not emitted whole");
        const double chunk_mib = (double) per_row * (double) chunk / (1024.0 * 1024.0);
        printf("  -> %lld rows per chunk, %.1f MiB per dispatch, %lld dispatches\n",
               (long long) chunk, chunk_mib, (long long) ((OH + chunk - 1) / chunk));
        TEST_ASSERT(chunk_mib <= 256.0, "no chunk may exceed the budget");
        // The whole point: bytes per dispatch, and therefore time, is bounded.
        // 4 GiB was ~1.95 s; 256 MiB is ~1/16 of that.
        TEST_ASSERT((double) per_row * (double) chunk <= (double) CAP,
                    "the per-dispatch im2col must be at or under the cap");
    }

    // ---- 3. NO CEILING MEANS NO CHANGE -------------------------------------
    {
        const size_t per_row = 1024 * 1024;
        TEST_ASSERT(llama_vae_conv3d_chunk_rows(512, per_row, SIZE_MAX) == 512,
                    "SIZE_MAX (CUDA, CPU) must emit the conv whole");
        TEST_ASSERT(llama_vae_conv3d_chunk_rows(512, per_row, 0) == 512,
                    "a zero budget must emit the conv whole");
        TEST_ASSERT(llama_vae_conv3d_chunk_rows(512, 0, 64 * 1024 * 1024) == 512,
                    "a zero per-row cost cannot be divided by and must emit whole");
    }

    // ---- 4. THE EDGES -------------------------------------------------------
    {
        // A single row bigger than the entire budget still has to be emitted:
        // one row is the smallest thing that can be dispatched. Returning 0
        // would be an infinite loop in the caller.
        TEST_ASSERT(llama_vae_conv3d_chunk_rows(64, 1024ull * 1024 * 1024, 1) == 1,
                    "a row larger than the budget must still yield a chunk of 1, not 0");
        TEST_ASSERT(llama_vae_conv3d_chunk_rows(8, 1024, 1024ull * 1024 * 1024) == 8,
                    "a budget larger than the whole conv must not exceed the row count");
        TEST_ASSERT(llama_vae_conv3d_chunk_rows(0, 1024, 4096) == 0,
                    "no output rows is no chunk");
        // Monotone in the budget: more budget is never fewer rows.
        int64_t prev = 0;
        for (size_t mb = 1; mb <= 512; mb *= 2) {
            const int64_t c = llama_vae_conv3d_chunk_rows(4096, 2ull * 1024 * 1024,
                                                               mb * 1024 * 1024);
            TEST_ASSERT(c >= prev, "chunk rows must be monotone non-decreasing in the budget");
            prev = c;
        }
    }

    // ---- 5. THE PIECE COUNT IS CAPPED, OR THE GRAPH ABORTS ------------------
    //
    // Each piece is ~9 graph nodes across ~22 convs. An unbounded split is an
    // unbounded graph: LLAMA_VAE_CONV_CHUNK_MB=8 at 512x512 asked for 512
    // one-row pieces per conv and killed graph construction inside
    // ggml_visit_parents_graph -- measured, before the cap existed. Reaching
    // the cap deliberately EXCEEDS the per-dispatch budget: an over-budget
    // dispatch is a risk, an aborted graph is a certainty.
    {
        const int64_t OH = 512;
        // A budget so small every row is its own piece, absent the cap.
        const int64_t c = llama_vae_conv3d_chunk_rows(OH, 64ull * 1024 * 1024, 1024);
        const int64_t pieces = (OH + c - 1) / c;
        printf("  1 KiB budget on 512 rows: %lld rows/piece, %lld pieces\n",
               (long long) c, (long long) pieces);
        TEST_ASSERT(pieces <= 256, "no conv may be split into more than 256 pieces");
        TEST_ASSERT(c >= 1, "a piece is at least one row");
        // A big output with a tiny budget must still be capped.
        const int64_t c2 = llama_vae_conv3d_chunk_rows(4096, 1024ull * 1024 * 1024, 1);
        TEST_ASSERT((4096 + c2 - 1) / c2 <= 256, "the cap must hold at any output height");
        // ... and the cap must NOT bite at the shipped budget, which is the
        // whole point of choosing 256: the bound stays honest in production.
        const size_t per_row_512  = (size_t) 512  * 96 * 27 * sizeof(float);
        const size_t per_row_1024 = (size_t) 1024 * 96 * 27 * sizeof(float);
        const size_t CAP = llama_vae_conv3d_dispatch_cap_bytes();
        for (auto pr : { std::make_pair(per_row_512, (int64_t) 512),
                         std::make_pair(per_row_1024, (int64_t) 1024) }) {
            const int64_t ch = llama_vae_conv3d_chunk_rows(pr.second, pr.first, CAP);
            TEST_ASSERT((double) pr.first * (double) ch <= (double) CAP,
                        "at the shipped budget the cap must not force an over-budget dispatch");
        }
    }

    TEST_PASS("test_conv3d_dispatch_bound");
    return 0;
}

// ── THE 1024x1024 CUDA ABORT ────────────────────────────────────────────────
//
// A 1024x1024 Qwen-Image render aborted llama-server on the CUDA host with
// "CUDA error: an illegal memory access was encountered" inside the VAE decode
// graph, right after a 12,683 MiB compute-buffer allocation. All 8 DiT steps
// finished with finite statistics and the CPU VAE decoded the same latent
// perfectly, so the fault is the decode graph, not the numerics.
//
// The graph's largest object is one conv's im2col. ggml_conv_3d lowers to
// im2col + mul_mat, and the CUDA mul_mat for F32 x F32 is
// `cublasSgemm(OP_T, OP_N, m=OC, n=OW*OH*OD, k=IC*KD*KH*KW)` with the im2col as
// B at `ldb = k`. cuBLAS takes m/n/k/ld as `int`, so B lives in a 32-bit
// element index space. ggml's own im2col_3d CUDA kernel is 64-bit clean
// throughout -- it is the GEMM's index space that runs out.
//
// This test is the shape arithmetic that identified it, kept as a test so the
// numbers cannot rot. It needs no GPU: it is the dispatch DECISION.
static int test_conv3d_index_space_bound() {
    const int64_t INT32_ELEMS = 2147483647ll;
    const int64_t CAP  = llama_vae_conv3d_max_im2col_elements();
    const size_t  TS   = sizeof(float);   // vae_cast_f32 makes every conv F32

    TEST_ASSERT(CAP > 0 && CAP <= INT32_ELEMS,
                "the index-space ceiling must be positive and under INT32_MAX");

    // Every 3x3x3 conv site in the Qwen-Image 3D decoder, at both output
    // geometries, as {output edge, input channels}. T=1 for a still, so
    // OD = KD = 3 collapses to one output depth and the im2col row is IC*27.
    struct site { const char * what; int64_t edge; int64_t ic; };
    const site at_512[] = {
        { "up-block 0 (64x64, 384ch)",   64, 384 },
        { "up-block 1 (128x128, 384ch)", 128, 384 },
        { "up-block 2 (256x256, 192ch)", 256, 192 },
        { "up-block 3 (512x512, 96ch)",  512,  96 },
        { "conv_out   (512x512, 96ch)",  512,  96 },
    };
    const site at_1024[] = {
        { "up-block 0 (128x128, 384ch)",  128, 384 },
        { "up-block 1 (256x256, 384ch)",  256, 384 },
        { "up-block 2 (512x512, 192ch)",  512, 192 },
        { "up-block 3 (1024x1024, 96ch)", 1024, 96 },
        { "conv_out   (1024x1024, 96ch)", 1024, 96 },
    };

    // ---- 1. 512x512 IS UNTOUCHED -------------------------------------------
    //
    // The largest im2col at 512x512 is 512*512*96*27 = 679,477,248 elements.
    // Everything below the ceiling must still be emitted as ONE dispatch, or
    // this fix would have changed the one geometry that was verified working.
    for (const auto & s : at_512) {
        const int64_t row     = s.ic * 27;
        const int64_t elems   = s.edge * s.edge * row;
        const size_t per_row  = (size_t) s.edge * (size_t) row * TS;
        const size_t budget   = llama_vae_conv3d_effective_budget(SIZE_MAX, TS);
        const int64_t chunk   = llama_vae_conv3d_chunk_rows(s.edge, per_row, budget);
        printf("  512^2 %-32s im2col %10lld elements -> %lld chunk rows of %lld\n",
               s.what, (long long) elems, (long long) chunk, (long long) s.edge);
        TEST_ASSERT(elems < CAP, "no 512x512 conv may reach the index-space ceiling");
        TEST_ASSERT(chunk == s.edge, "512x512 must still emit every conv whole");
    }

    // ---- 2. 1024x1024 CROSSES INT32_MAX AND MUST SPLIT ----------------------
    bool saw_overflow = false;
    for (const auto & s : at_1024) {
        const int64_t row     = s.ic * 27;
        const int64_t elems   = s.edge * s.edge * row;
        const size_t per_row  = (size_t) s.edge * (size_t) row * TS;
        const size_t budget   = llama_vae_conv3d_effective_budget(SIZE_MAX, TS);
        const int64_t chunk   = llama_vae_conv3d_chunk_rows(s.edge, per_row, budget);
        const int64_t per_dispatch = chunk * s.edge * row;
        printf("  1024^2 %-32s im2col %10lld elements -> %lld chunk rows, %lld per dispatch\n",
               s.what, (long long) elems, (long long) chunk, (long long) per_dispatch);
        if (elems > INT32_ELEMS) { saw_overflow = true; }
        // Whatever the site, no single dispatch may exceed the ceiling.
        TEST_ASSERT(per_dispatch <= CAP,
                    "a conv dispatch exceeded the index-space ceiling");
        TEST_ASSERT(per_dispatch < INT32_ELEMS,
                    "a conv dispatch is still addressable in 32 bits");
    }
    TEST_ASSERT(saw_overflow,
                "the 1024x1024 shape table must contain the >INT32_MAX conv this fix is for");

    // The exact number from the crash, pinned: 1024*1024*96*27.
    TEST_ASSERT(1024ll * 1024 * 96 * 27 == 2717908992ll, "shape arithmetic drifted");
    {
        const size_t per_row = (size_t) 1024 * 96 * 27 * TS;
        const size_t budget  = llama_vae_conv3d_effective_budget(SIZE_MAX, TS);
        const int64_t chunk  = llama_vae_conv3d_chunk_rows(1024, per_row, budget);
        TEST_ASSERT(chunk < 1024, "the 1024x1024 96-channel conv must be split");
        TEST_ASSERT(chunk >= 1, "a split must still cover at least one row");
    }

    // ---- 3. THE CEILING BINDS EVEN WHEN THE DEVICE ASKS FOR NOTHING ---------
    //
    // CPU and CUDA both report SIZE_MAX from llama_vae_device_im2col_budget
    // ("no ceiling"), and 0 is the "no backend" answer. Neither may disable the
    // index-space bound -- that was exactly the hole the abort fell through.
    TEST_ASSERT(llama_vae_conv3d_effective_budget(SIZE_MAX, TS) == (size_t) CAP * TS,
                "SIZE_MAX must still be clamped to the index-space ceiling");
    TEST_ASSERT(llama_vae_conv3d_effective_budget(0, TS) == (size_t) CAP * TS,
                "0 must still be clamped to the index-space ceiling");
    // A device that asks for LESS still wins -- the Vulkan 256 MiB budget is
    // tighter than the ceiling and must not be loosened by it.
    const size_t vk = llama_vae_conv3d_dispatch_cap_bytes();
    TEST_ASSERT(llama_vae_conv3d_effective_budget(vk, TS) == vk,
                "a tighter device budget must survive the clamp");
    // Narrower element types get proportionally more elements per byte, so the
    // clamp is expressed in bytes-of-that-type.
    TEST_ASSERT(llama_vae_conv3d_effective_budget(SIZE_MAX, 2) == (size_t) CAP * 2,
                "the ceiling is an element count, not a byte count");

    // ---- 4. THE DEBUG OVERRIDE REJECTS GARBAGE -----------------------------
    //
    // LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS=0 disables the ceiling, which on
    // CUDA restores an illegal memory access. A parser that answered 0 for
    // "abc" would let a typo do that silently.
    {
        const int64_t shipped = CAP;
        struct { const char * v; int64_t want; } cases[] = {
            { "0",        0        },   // the explicit, documented disable
            { "1048576",  1048576  },   // an explicit smaller ceiling
            { "abc",      shipped  },   // not a number at all
            { "12x",      shipped  },   // trailing garbage
            { "-1",       shipped  },   // negative is not a count
            { " 8",       shipped  },   // leading space: strtoll would take it, we do not
            { "",         shipped  },   // set but empty
        };
        for (auto & c : cases) {
            setenv("LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS", c.v, 1);
            const int64_t got = llama_vae_conv3d_max_im2col_elements();
            printf("  override \"%s\" -> %lld (want %lld)\n", c.v,
                   (long long) got, (long long) c.want);
            TEST_ASSERT(got == c.want, "the ceiling override mis-parsed a value");
        }
        unsetenv("LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS");
        TEST_ASSERT(llama_vae_conv3d_max_im2col_elements() == shipped,
                    "unsetting the override must restore the shipped ceiling");
        // A disabled ceiling must hand back the device's own answer untouched,
        // including "no ceiling".
        setenv("LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS", "0", 1);
        TEST_ASSERT(llama_vae_conv3d_effective_budget(SIZE_MAX, TS) == SIZE_MAX,
                    "a disabled ceiling must not clamp SIZE_MAX");
        unsetenv("LLAMA_VAE_CONV_MAX_IM2COL_ELEMENTS");
    }

    TEST_PASS("test_conv3d_index_space_bound");
    return 0;
}

// LLAMA_VAE_GPU used to be a PRESENCE check, so `LLAMA_VAE_GPU=0`
// enabled the GPU VAE. The value is parsed now.
static int test_env_flag_parsing() {
    TEST_ASSERT(!llama_vae_env_enabled(nullptr), "unset is off");
    TEST_ASSERT(!llama_vae_env_enabled(""),      "empty is off");
    TEST_ASSERT(!llama_vae_env_enabled("0"),     "0 is off");
    TEST_ASSERT(!llama_vae_env_enabled("false"), "false is off");
    TEST_ASSERT(!llama_vae_env_enabled("off"),   "off is off");
    TEST_ASSERT(!llama_vae_env_enabled("no"),    "no is off");
    TEST_ASSERT(!llama_vae_env_enabled("2"),     "an unrecognised value is off");
    TEST_ASSERT(llama_vae_env_enabled("1"),       "1 is on");
    TEST_ASSERT(llama_vae_env_enabled("t"),       "t is on");
    TEST_ASSERT(llama_vae_env_enabled("T"),       "T is on");
    TEST_ASSERT(llama_vae_env_enabled("y"),       "y is on");
    TEST_ASSERT(llama_vae_env_enabled("Y"),       "Y is on");
    TEST_ASSERT(llama_vae_env_enabled("true"),    "true is on");
    TEST_ASSERT(llama_vae_env_enabled("TRUE"),    "TRUE is on");
    TEST_ASSERT(llama_vae_env_enabled("yes"),     "yes is on");
    TEST_ASSERT(llama_vae_env_enabled("on"),      "on is on");
    TEST_ASSERT(llama_vae_env_enabled("enabled"), "enabled is on");
    TEST_PASS("test_env_flag_parsing");
    return 0;
}

// The cached training target must be the posterior mean, not the decoder's
// post_quant_conv(mean). Check the real encoder's dependencies and ensure the
// same loaded transform remains present in the decoder. No graph compute is
// necessary; the regression is a wrong edge in the production graph.
static int test_qwen_encoder_excludes_decoder_transform() {
    const char * path = getenv("LLAMA_QWEN_VAE_GGUF");
    if (!path || !path[0]) {
        printf("SKIPPED: test_qwen_encoder_excludes_decoder_transform (set LLAMA_QWEN_VAE_GGUF)\n");
        return 0;
    }
    llama_vae_ctx * vae = llama_vae_load_with_params(
        path, llama_vae_default_params(LLAMA_VAE_TYPE_QWEN_IMAGE));
    TEST_ASSERT(vae != nullptr, "load real Qwen-Image VAE");
    TEST_ASSERT(llama_vae_get_params(vae).is_3d, "exercise 3D encoder branch");
    ggml_init_params ip = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    TEST_ASSERT(ctx != nullptr, "graph metadata allocation");
    ggml_cgraph * encoder = ggml_new_graph_custom(ctx, 65536, false);
    ggml_tensor * image = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 16, 16, 3, 1);
    ggml_tensor * mean = llama_vae_build_encoder_graph(vae, ctx, encoder, image);
    TEST_ASSERT(mean && mean->ne[0] == 2 && mean->ne[1] == 2 && mean->ne[2] == 16,
                "encoder returns spatially compressed 16-channel posterior mean");
    TEST_ASSERT(ggml_graph_get_tensor(encoder, "diffusion.vae.quant_conv.weight") != nullptr,
                "posterior retains the encoder quant_conv projection");
    TEST_ASSERT(ggml_graph_get_tensor(encoder, "diffusion.vae.post_quant_conv.weight") == nullptr &&
                ggml_graph_get_tensor(encoder, "diffusion.vae.post_quant_conv.bias") == nullptr,
                "encoded posterior must not depend on decoder post_quant_conv");
    ggml_cgraph * decoder = ggml_new_graph_custom(ctx, 65536, false);
    ggml_tensor * latent = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, 16, 1);
    ggml_tensor * decoded = llama_vae_build_decoder_graph(vae, ctx, decoder, latent);
    TEST_ASSERT(decoded != nullptr, "build decoder graph");
    TEST_ASSERT(ggml_graph_get_tensor(decoder, "diffusion.vae.post_quant_conv.weight") != nullptr &&
                ggml_graph_get_tensor(decoder, "diffusion.vae.post_quant_conv.bias") != nullptr,
                "decoder still applies its loaded post_quant_conv exactly where needed");
    ggml_free(ctx);
    llama_vae_free(vae);
    TEST_PASS("test_qwen_encoder_excludes_decoder_transform");
    return 0;
}

int main() {
    printf("===== llama-vae tests =====\n\n");

    int failed = 0;

    failed += test_default_params();
    failed += test_type_names();
    failed += test_create_free();
    failed += test_latent_utilities();
    failed += test_null_handling();
    failed += test_all_vae_types();
    failed += test_encode_api();
    failed += test_decode_api();
    failed += test_conv3d_dispatch_bound();
    failed += test_conv3d_index_space_bound();
    failed += test_env_flag_parsing();
    failed += test_qwen_encoder_excludes_decoder_transform();

    printf("\n===== Results =====\n");
    if (failed == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed\n", failed);
    return 1;
}
