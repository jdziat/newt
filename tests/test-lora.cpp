// Test program for llama-lora module
// Tests LoRA loading infrastructure for diffusion models

#include "llama-lora.h"
#include "ggml.h"
#include "ggml-backend-impl.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <csetjmp>
#include <csignal>
#include <sys/mman.h>
#include <unistd.h>

#define TEST_ASSERT(cond, msg) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAILED: %s\n  %s\n", #cond, msg); \
        return 1; \
    } \
} while(0)

#define TEST_PASS(name) printf("PASSED: %s\n", name)

// Test that loading with null path returns null
static int test_lora_null_path() {
    struct llama_lora_ctx * ctx = llama_lora_load(nullptr);
    TEST_ASSERT(ctx == nullptr, "Loading null path should return nullptr");

    TEST_PASS("test_lora_null_path");
    return 0;
}

// Test that loading nonexistent file returns null
static int test_lora_nonexistent() {
    struct llama_lora_ctx * ctx = llama_lora_load("/nonexistent/path/to/lora.gguf");
    TEST_ASSERT(ctx == nullptr, "Loading nonexistent file should return nullptr");

    TEST_PASS("test_lora_nonexistent");
    return 0;
}

// Test that freeing null does not crash
static int test_lora_free_null() {
    llama_lora_free(nullptr);  // Should not crash

    TEST_PASS("test_lora_free_null");
    return 0;
}

// Test getter functions with null context
static int test_lora_getters_null() {
    const char * name = llama_lora_get_name(nullptr);
    TEST_ASSERT(name == nullptr, "get_name with null should return nullptr");

    int rank = llama_lora_get_rank(nullptr);
    TEST_ASSERT(rank == 0, "get_rank with null should return 0");

    float alpha = llama_lora_get_alpha(nullptr);
    TEST_ASSERT(alpha == 0.0f, "get_alpha with null should return 0.0f");

    int num_pairs = llama_lora_get_num_pairs(nullptr);
    TEST_ASSERT(num_pairs == 0, "get_num_pairs with null should return 0");

    const char * pair_name = llama_lora_get_pair_name(nullptr, 0);
    TEST_ASSERT(pair_name == nullptr, "get_pair_name with null should return nullptr");

    struct ggml_tensor * tensor_a = llama_lora_get_tensor_a(nullptr, 0);
    TEST_ASSERT(tensor_a == nullptr, "get_tensor_a with null should return nullptr");

    struct ggml_tensor * tensor_b = llama_lora_get_tensor_b(nullptr, 0);
    TEST_ASSERT(tensor_b == nullptr, "get_tensor_b with null should return nullptr");

    TEST_PASS("test_lora_getters_null");
    return 0;
}

// Test invalid index access
static int test_lora_invalid_index() {
    // Even with a valid context, invalid indices should return null/safe values
    // Since we can't easily create a real context without a file, we test the bounds
    // checking logic indirectly through the null checks above

    // Test negative index
    const char * name = llama_lora_get_pair_name(nullptr, -1);
    TEST_ASSERT(name == nullptr, "get_pair_name with negative index should return nullptr");

    struct ggml_tensor * tensor_a = llama_lora_get_tensor_a(nullptr, -1);
    TEST_ASSERT(tensor_a == nullptr, "get_tensor_a with negative index should return nullptr");

    struct ggml_tensor * tensor_b = llama_lora_get_tensor_b(nullptr, -1);
    TEST_ASSERT(tensor_b == nullptr, "get_tensor_b with negative index should return nullptr");

    TEST_PASS("test_lora_invalid_index");
    return 0;
}

// A SYNTHETIC ADAPTER ON DISK: one pair (or an unpaired half) against a target
// named `blk.w.weight` of [IN, OUT]. Written through gguf.h so the loader reads
// exactly what the converter would have produced.
static const int64_t LORA_IN   = 256;   // one Q4_K block per row
static const int64_t LORA_OUT  = 8;
static const int     LORA_RANK = 4;

static bool write_synthetic_lora(const std::string & path, bool with_b, bool with_orphan = false, bool diffusers_names = false) {
    struct ggml_init_params ip = { 16 * 1024 * 1024, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, LORA_IN, LORA_RANK);
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, LORA_RANK, LORA_OUT);
    ggml_set_name(a, diffusers_names ? "blk.w.lora_down.weight" : "blk.w.weight.lora_a");
    ggml_set_name(b, diffusers_names ? "blk.w.lora_up.weight"   : "blk.w.weight.lora_b");
    // The damaged-adapter shape from the LTX-2.5 contract run: every pair intact
    // except one whose `lora_b` half went missing (renamed, corrupted, dropped).
    struct ggml_tensor * orphan = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, LORA_IN, LORA_RANK);
    ggml_set_name(orphan, "blk.v.weight.lora_a");
    for (int64_t i = 0; i < ggml_nelements(orphan); i++) { ((float *) orphan->data)[i] = 0.01f; }
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 0.05f);
    for (int64_t i = 0; i < ggml_nelements(a); i++) { ((float *) a->data)[i] = nd(rng); }
    for (int64_t i = 0; i < ggml_nelements(b); i++) { ((float *) b->data)[i] = nd(rng); }

    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "lora");
    gguf_set_val_str(g, "lora.name", "synthetic");
    gguf_set_val_i32(g, "lora.rank", LORA_RANK);
    gguf_set_val_f32(g, "lora.alpha", (float) LORA_RANK);
    gguf_add_tensor(g, a);
    if (with_b) { gguf_add_tensor(g, b); }
    if (with_orphan) { gguf_add_tensor(g, orphan); }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

// A Q4_K target on a CPU backend buffer, quantised from random floats.
struct q4k_target {
    struct ggml_context *  ctx = nullptr;
    ggml_backend_buffer_t  buf = nullptr;
    struct ggml_tensor *   w   = nullptr;
    bool                   lossy_round_trip = false;   // informational, see below
};

// A quantised target on a CPU backend buffer, quantised from random floats
// WITH an importance matrix as shipped checkpoints are.
//
// ON WHAT THIS PROVES. The defect this guards against is a dequantise-then-
// requantise round trip that lands on different bits when nothing was added.
// Q4_K on this synthetic data happens to be a fixed point of that round trip
// (with and without an imatrix), which is why an earlier version of this test
// passed with and without the fix. Q5_K and Q6_K are NOT fixed points here
// (measured: Q5_K moved 28 of 1408 bytes at scale 0 on the unfixed library),
// and the caller asserts that at least one type in the sweep is lossy, so the
// scale-0 assertion cannot go vacuous if a quantiser changes underneath it.
static bool make_q4k_target(q4k_target & t, enum ggml_type type) {
    struct ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, true };
    t.ctx = ggml_init(ip);
    t.w   = ggml_new_tensor_2d(t.ctx, type, LORA_IN, LORA_OUT);
    ggml_set_name(t.w, "blk.w.weight");
    t.buf = ggml_backend_alloc_ctx_tensors_from_buft(t.ctx, ggml_backend_cpu_buffer_type());
    if (!t.buf) { return false; }
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> f((size_t) LORA_IN * LORA_OUT);
    for (auto & x : f) { x = nd(rng); }
    std::vector<float> imatrix((size_t) LORA_IN);
    std::uniform_real_distribution<float> ud(0.1f, 4.0f);
    for (auto & x : imatrix) { x = ud(rng); }
    std::vector<uint8_t> q(ggml_nbytes(t.w));
    if (type == GGML_TYPE_F16) {
        for (int64_t i = 0; i < (int64_t) f.size(); i++) { ((ggml_fp16_t *) q.data())[i] = ggml_fp32_to_fp16(f[i]); }
    } else {
        ggml_quantize_chunk(type, f.data(), q.data(), 0, LORA_OUT, LORA_IN, imatrix.data());
    }
    ggml_backend_tensor_set(t.w, q.data(), 0, q.size());

    if (type != GGML_TYPE_F16) {
        const struct ggml_type_traits *     tr  = ggml_get_type_traits(type);
        const struct ggml_type_traits_cpu * trc = ggml_get_type_traits_cpu(type);
        std::vector<float>   deq(f.size());
        std::vector<uint8_t> req(q.size());
        tr->to_float(q.data(), deq.data(), (int64_t) deq.size());
        trc->from_float(deq.data(), req.data(), (int64_t) deq.size());
        t.lossy_round_trip = (req != q);
    }
    return true;
}

static void free_q4k_target(q4k_target & t) {
    if (t.buf) { ggml_backend_buffer_free(t.buf); }
    if (t.ctx) { ggml_free(t.ctx); }
}

static std::vector<uint8_t> tensor_bytes(struct ggml_tensor * w) {
    std::vector<uint8_t> out(ggml_nbytes(w));
    ggml_backend_tensor_get(w, out.data(), 0, out.size());
    return out;
}

// SCALE 0 IS AN IDENTITY ON A QUANTISED TARGET, BIT FOR BIT.
//
// The per-element zero skips kept F32/F16/BF16 exact, but a quantised target
// was dequantised and then requantised whether or not anything changed, and
// Q4_K block scales and minima do not round-trip. On LTX-2.5 the adapter
// contract's scale-0 render differed from the base for exactly this reason.
// Scale 0 is the identity control the whole merge contract rests on.
static int test_lora_zero_scale_leaves_quantized_weights_untouched() {
    const std::string path = "/tmp/llama-test-lora-synthetic.gguf";
    TEST_ASSERT(write_synthetic_lora(path, true), "could not write the synthetic adapter");
    struct llama_lora_ctx * lora = llama_lora_load(path.c_str());
    TEST_ASSERT(lora != nullptr, "synthetic adapter failed to load");
    TEST_ASSERT(llama_lora_get_num_pairs(lora) == 1, "expected one pair");

    const enum ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16 };
    bool any_lossy = false;
    for (enum ggml_type type : types) {
        q4k_target t;
        TEST_ASSERT(make_q4k_target(t, type), "could not build the quantised target");
        const std::vector<uint8_t> before = tensor_bytes(t.w);
        const char * names[1] = { "blk.w.weight" };
        struct ggml_tensor * tensors[1] = { t.w };

        // scale 0: applied, and NOTHING moved
        TEST_ASSERT(llama_lora_apply(lora, names, tensors, 1, 0.0f) == 1,
                    "the pair must still count as applied at scale 0");
        {
            const std::vector<uint8_t> after = tensor_bytes(t.w);
            size_t diff = 0;
            for (size_t i = 0; i < after.size(); i++) { diff += after[i] != before[i]; }
            if (diff) {
                fprintf(stderr, "  %s: scale-0 merge changed %zu of %zu bytes\n",
                        ggml_type_name(type), diff, after.size());
            }
            TEST_ASSERT(diff == 0, "a scale-0 merge changed the bytes of a quantised target");
        }

        // scale 1: the same pair does move the weights, so the check above has teeth
        TEST_ASSERT(llama_lora_apply(lora, names, tensors, 1, 1.0f) == 1, "scale-1 apply failed");
        TEST_ASSERT(tensor_bytes(t.w) != before, "a scale-1 merge left the target unchanged");
        printf("  %s: scale 0 untouched, scale 1 changed (round trip %s)\n",
               ggml_type_name(type), t.lossy_round_trip ? "LOSSY" : "exact");
        any_lossy = any_lossy || t.lossy_round_trip;
        free_q4k_target(t);
    }
    // THE PRECONDITION THAT KEEPS THIS TEST HONEST: if no type's round trip is
    // lossy, "scale 0 changed nothing" is satisfied by the unfixed code too.
    TEST_ASSERT(any_lossy, "no quantised type had a lossy round trip; the scale-0 assertion would be vacuous");
    llama_lora_free(lora);
    remove(path.c_str());
    TEST_PASS("test_lora_zero_scale_leaves_quantized_weights_untouched");
    return 0;
}

// AN UNPAIRED HALF IS DROPPED BY THE LOADER, NOT MERGED. This pins the
// behaviour the LTX-2.5 merge has to defend against: a file with a corrupted
// or renamed half loads as a SMALLER adapter with no error, so a caller that
// trusts "applied N of N" has to compare N to what the file holds.
static int test_lora_unpaired_half_is_dropped_by_the_loader() {
    const std::string path = "/tmp/llama-test-lora-unpaired.gguf";
    TEST_ASSERT(write_synthetic_lora(path, false), "could not write the unpaired adapter");
    struct llama_lora_ctx * lora = llama_lora_load(path.c_str());
    // The loader may answer null or an empty adapter; either way there is no
    // pair to merge, and neither is an error a caller can rely on.
    if (lora) {
        TEST_ASSERT(llama_lora_get_num_pairs(lora) == 0,
                    "an unpaired lora_a must not become a pair");
        llama_lora_free(lora);
    }
    remove(path.c_str());
    TEST_PASS("test_lora_unpaired_half_is_dropped_by_the_loader");
    return 0;
}

// THE REFUSAL'S DISCRIMINATOR. A file with one full pair plus an orphan half
// loads as ONE pair (the loader drops the orphan), so "applied 1 of 1" would
// be reported for an adapter that is not the one converted. The file count
// must disagree with 2 * pairs for that file, and agree for an intact one, in
// both tensor spellings the loader accepts. ltx2_lora_merge refuses on the
// disagreement; this pins the arithmetic it refuses on.
static int test_lora_file_half_count_exposes_an_orphan() {
    const std::string intact  = "/tmp/llama-test-lora-intact.gguf";
    const std::string damaged = "/tmp/llama-test-lora-damaged.gguf";
    const std::string diffus  = "/tmp/llama-test-lora-diffusers.gguf";
    TEST_ASSERT(write_synthetic_lora(intact,  true, false, false), "could not write the intact adapter");
    TEST_ASSERT(write_synthetic_lora(damaged, true, true,  false), "could not write the damaged adapter");
    TEST_ASSERT(write_synthetic_lora(diffus,  true, false, true),  "could not write the diffusers-named adapter");

    for (const std::string & path : { intact, diffus }) {
        struct llama_lora_ctx * lora = llama_lora_load(path.c_str());
        TEST_ASSERT(lora != nullptr, "intact adapter failed to load");
        const int pairs  = llama_lora_get_num_pairs(lora);
        const int halves = llama_lora_count_halves_in_file(path.c_str());
        llama_lora_free(lora);
        TEST_ASSERT(pairs == 1, "intact adapter must load as one pair");
        TEST_ASSERT(halves == 2 * pairs, "intact adapter's file count must agree with its pairs");
    }
    {
        struct llama_lora_ctx * lora = llama_lora_load(damaged.c_str());
        TEST_ASSERT(lora != nullptr, "damaged adapter failed to load");
        const int pairs  = llama_lora_get_num_pairs(lora);
        const int halves = llama_lora_count_halves_in_file(damaged.c_str());
        llama_lora_free(lora);
        TEST_ASSERT(pairs == 1, "the orphan must be dropped, leaving one pair (the silent failure)");
        TEST_ASSERT(halves == 3, "the file holds three halves");
        TEST_ASSERT(halves != 2 * pairs, "the count must disagree with the pairs so the merge refuses");
    }
    TEST_ASSERT(llama_lora_count_halves_in_file("/tmp/llama-test-lora-missing.gguf") == -1,
                "an unreadable file must report -1, never 0");
    remove(intact.c_str()); remove(damaged.c_str()); remove(diffus.c_str());
    TEST_PASS("test_lora_file_half_count_exposes_an_orphan");
    return 0;
}

// A MERGE TARGET THAT LIVES ON A DEVICE MUST NOT BE DEREFERENCED BY THE HOST.
//
// The merge has a host fast path for weights that are plain CPU memory, and it
// decided membership with a pointer-range test: is ->data inside its own
// buffer? That is true of every correctly allocated tensor, a CUDA weight
// included, because ggml_backend_buffer_get_base returns the DEVICE base for a
// device buffer. So every offloaded weight took the host path and the merge
// read and wrote a device address from the CPU. On the server that is a
// SIGSEGV: a Krea-2 image request naming krea2-identity-edit-r64 killed the
// whole process inside lora_merge_host_tensor on blocks.0.attn.gate.weight
// (2026-09-15, -ngl 99).
//
// THIS TEST MODELS A DEVICE BUFFER WITHOUT A DEVICE. Its base address is a
// PROT_NONE mapping -- memory the host may not touch, exactly like a CUDA
// pointer -- and the real bytes live in a shadow array reachable only through
// the buffer's get_tensor/set_tensor, exactly like a CUDA buffer's copies. A
// merge that respects the backend boundary never faults and leaves the merged
// weights in the shadow; a merge that dereferences ->data faults, and the
// handler below turns that fault into a named failure instead of a crash.
struct fake_device_buffer {
    void *               unreadable_base = nullptr;   // PROT_NONE, never valid to read
    size_t               map_size        = 0;
    std::vector<uint8_t> shadow;                      // the real bytes, backend-only access
};

static const char * fake_dev_buft_name(ggml_backend_buffer_type_t) { return "FAKE_DEVICE"; }
static size_t       fake_dev_buft_align(ggml_backend_buffer_type_t) { return 32; }
// iface.is_host is left null on purpose: ggml defaults it to false, which is
// what a real device buffer type reports.
static struct ggml_backend_buffer_type fake_dev_buft = {
    /* .iface = */ {
        /* .get_name         = */ fake_dev_buft_name,
        /* .alloc_buffer     = */ nullptr,
        /* .alloc_buffer_n   = */ nullptr,
        /* .get_alignment    = */ fake_dev_buft_align,
        /* .get_max_size     = */ nullptr,
        /* .get_alloc_size   = */ nullptr,
        /* .get_alloc_size_n = */ nullptr,
        /* .is_host          = */ nullptr,
    },
    /* .device  = */ nullptr,
    /* .context = */ nullptr,
};

static void * fake_dev_get_base(ggml_backend_buffer_t buf) {
    return ((fake_device_buffer *) buf->context)->unreadable_base;
}
static void fake_dev_set_tensor(ggml_backend_buffer_t buf, struct ggml_tensor *,
                                const void * data, size_t offset, size_t size) {
    auto * fb = (fake_device_buffer *) buf->context;
    memcpy(fb->shadow.data() + offset, data, size);
}
static void fake_dev_get_tensor(ggml_backend_buffer_t buf, const struct ggml_tensor *,
                                void * data, size_t offset, size_t size) {
    auto * fb = (fake_device_buffer *) buf->context;
    memcpy(data, fb->shadow.data() + offset, size);
}
static void fake_dev_clear(ggml_backend_buffer_t buf, uint8_t value) {
    auto * fb = (fake_device_buffer *) buf->context;
    memset(fb->shadow.data(), value, fb->shadow.size());
}

static sigjmp_buf          g_lora_segv_jmp;
static volatile sig_atomic_t g_lora_segv_hit = 0;
static void lora_segv_handler(int) {
    g_lora_segv_hit = 1;
    siglongjmp(g_lora_segv_jmp, 1);
}

static int test_lora_device_target_is_not_dereferenced_by_the_host() {
    const std::string path = "/tmp/llama-test-lora-device.gguf";
    TEST_ASSERT(write_synthetic_lora(path, true), "could not write the synthetic adapter");
    struct llama_lora_ctx * lora = llama_lora_load(path.c_str());
    TEST_ASSERT(lora != nullptr, "synthetic adapter failed to load");
    TEST_ASSERT(llama_lora_get_num_pairs(lora) == 1, "expected one pair");

    // The target: F16 [LORA_IN, LORA_OUT], the same type and role as the Krea-2
    // tensor that faulted, but a page's worth instead of 75 MB.
    struct ggml_init_params ip = { ggml_tensor_overhead() * 4, nullptr, /*no_alloc=*/true };
    struct ggml_context * tctx = ggml_init(ip);
    struct ggml_tensor *  w    = ggml_new_tensor_2d(tctx, GGML_TYPE_F16, LORA_IN, LORA_OUT);
    ggml_set_name(w, "blk.w.weight");

    const size_t nbytes   = ggml_nbytes(w);
    const size_t pagesize = (size_t) sysconf(_SC_PAGESIZE);
    fake_device_buffer fb;
    fb.map_size = ((nbytes + pagesize - 1) / pagesize) * pagesize;
    fb.unreadable_base = mmap(nullptr, fb.map_size, PROT_NONE,
                              MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    TEST_ASSERT(fb.unreadable_base != MAP_FAILED, "could not map the unreadable device base");
    fb.shadow.assign(nbytes, 0);
    const std::vector<ggml_fp16_t> before((size_t) LORA_IN * LORA_OUT, ggml_fp32_to_fp16(0.25f));
    memcpy(fb.shadow.data(), before.data(), nbytes);

    struct ggml_backend_buffer_i iface = {
        /* .free_buffer   = */ nullptr,
        /* .get_base      = */ fake_dev_get_base,
        /* .init_tensor   = */ nullptr,
        /* .memset_tensor = */ nullptr,
        /* .set_tensor    = */ fake_dev_set_tensor,
        /* .get_tensor    = */ fake_dev_get_tensor,
        /* .set_tensor_2d = */ nullptr,
        /* .get_tensor_2d = */ nullptr,
        /* .cpy_tensor    = */ nullptr,
        /* .clear         = */ fake_dev_clear,
        /* .reset         = */ nullptr,
        /* .set_tensor_n  = */ nullptr,
        /* .get_tensor_n  = */ nullptr,
        /* .cpy_tensor_n  = */ nullptr,
    };
    ggml_backend_buffer_t buf = ggml_backend_buffer_init(&fake_dev_buft, iface, &fb, nbytes);
    TEST_ASSERT(buf != nullptr, "could not build the fake device buffer");
    w->buffer = buf;
    w->data   = fb.unreadable_base;     // a pointer the host must never follow

    const char *         names[]   = { "blk.w.weight" };
    struct ggml_tensor * tensors[] = { w };

    struct sigaction sa {}, old {};
    sa.sa_handler = lora_segv_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_NODEFER;
    sigaction(SIGSEGV, &sa, &old);

    volatile int applied = -1;
    g_lora_segv_hit = 0;
    if (sigsetjmp(g_lora_segv_jmp, 1) == 0) {
        applied = llama_lora_apply(lora, names, tensors, 1, 1.0f);
    }
    sigaction(SIGSEGV, &old, nullptr);

    TEST_ASSERT(g_lora_segv_hit == 0,
                "the merge dereferenced the device pointer -- this is the server SIGSEGV");
    TEST_ASSERT(applied == 1, "the device-resident pair must merge through the backend");

    std::vector<ggml_fp16_t> after((size_t) LORA_IN * LORA_OUT);
    memcpy(after.data(), fb.shadow.data(), nbytes);
    TEST_ASSERT(after != before, "the merge wrote nothing into the device buffer");

    // The merged weights must be the base plus B@A, read back through the
    // backend, so a merge that quietly skipped the tensor cannot pass either.
    struct ggml_tensor * a = llama_lora_get_tensor_a(lora, 0);
    struct ggml_tensor * b = llama_lora_get_tensor_b(lora, 0);
    const float * ad = (const float *) a->data;
    const float * bd = (const float *) b->data;
    const float lscale = (llama_lora_get_alpha(lora) / (float) llama_lora_get_rank(lora)) * 1.0f;
    double worst = 0.0;
    for (int64_t j = 0; j < LORA_OUT; j++) {
        for (int64_t i = 0; i < LORA_IN; i++) {
            float d = 0.0f;
            for (int64_t k = 0; k < LORA_RANK; k++) {
                d += bd[j * LORA_RANK + k] * ad[k * LORA_IN + i];
            }
            const float want = 0.25f + lscale * d;
            const float got  = ggml_fp16_to_fp32(after[j * LORA_IN + i]);
            worst = std::max(worst, (double) fabsf(want - got));
        }
    }
    TEST_ASSERT(worst < 1e-3, "the merged device weights do not equal base + scale*(B@A)");

    ggml_backend_buffer_free(buf);
    munmap(fb.unreadable_base, fb.map_size);
    ggml_free(tctx);
    llama_lora_free(lora);
    remove(path.c_str());
    TEST_PASS("test_lora_device_target_is_not_dereferenced_by_the_host");
    return 0;
}

int main(int argc, char ** argv) {
    (void)argc;
    (void)argv;

    printf("=== Llama LoRA Tests ===\n\n");

    int failures = 0;

    failures += test_lora_null_path();
    failures += test_lora_nonexistent();
    failures += test_lora_free_null();
    failures += test_lora_getters_null();
    failures += test_lora_invalid_index();
    failures += test_lora_zero_scale_leaves_quantized_weights_untouched();
    failures += test_lora_unpaired_half_is_dropped_by_the_loader();
    failures += test_lora_file_half_count_exposes_an_orphan();
    failures += test_lora_device_target_is_not_dereferenced_by_the_host();

    printf("\n=== Test Summary ===\n");
    if (failures == 0) {
        printf("All tests passed!\n");
        return 0;
    }
    printf("%d test(s) failed.\n", failures);
    return 1;
}
