// Shared GPU offload plumbing for the LTX-2.5 stages. See the header for why
// this is one file rather than four copies.

#include "llama-ltx2-gpu.h"

#include "ggml-alloc.h"
#include "ggml-cpu.h"
#include "kiln-kernels-ltx2-sparse.hpp"
#include "sageattn3-fp4.cuh"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cctype>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <unordered_set>

// ---------------------------------------------------------------------------
// Fault injection
// ---------------------------------------------------------------------------
//
// WHY THIS IS IN THE SHIPPING FILE. Two of this file's promises -- "a failed
// weight upload rolls every tensor back to host memory" and "every stage
// degrades to its CPU path" -- are about paths that only run when something
// goes wrong, and neither had ever executed: no fleet render has ever logged
// the "retrying on the CPU" line. An argued invariant is what this project's
// signature defect looks like from the inside, so the failures are made
// reachable on demand rather than reasoned about.
//
//   LLAMA_LTX2_FAULT_ALLOC_AT=<n>  ltx2_ctx_to_buft's n-th (0-based)
//                                       ggml_backend_tensor_alloc fails, as a
//                                       driver refusing a chunk part-way in.
//   LLAMA_LTX2_FAULT_RUN=1         every ltx2_gpu_run fails after the
//                                       graph is staged and allocated, which is
//                                       the worst case for the caller: the
//                                       graph has to be handed back exactly as
//                                       unallocated as it was built.
//
// Both are read per call, so a test can arm and disarm them around one
// operation. Neither is referenced by anything but tests.
static long ltx2_gpu_fault_alloc_at(void) {
    const char * e = getenv("LLAMA_LTX2_FAULT_ALLOC_AT");
    return (e && e[0]) ? strtol(e, nullptr, 10) : -1;
}

static bool ltx2_gpu_fault_alloc_fails(size_t k) {
    const long at = ltx2_gpu_fault_alloc_at();
    return at >= 0 && (size_t) at == k;
}

static bool ltx2_gpu_fault_run(void) {
    const char * e = getenv("LLAMA_LTX2_FAULT_RUN");
    return e && e[0] && e[0] != '0';
}

// Counts every ltx2_gpu_run that came back false, injected or real. A test
// asserting "the CPU retry produced the right answer" needs this to know the
// retry was what produced it.
static int g_ltx2_gpu_run_failures = 0;

int ltx2_gpu_run_failures(void) { return g_ltx2_gpu_run_failures; }

// The last accelerated run's node census. See the comment at the census in
// ltx2_gpu_run for why a refusal count is worth keeping.
static int g_ltx2_gpu_last_nodes      = 0;
static int g_ltx2_gpu_last_refused    = -1;
static int g_ltx2_gpu_last_off_device = -1;

int ltx2_gpu_last_run_nodes     (void) { return g_ltx2_gpu_last_nodes; }
int ltx2_gpu_last_run_refused   (void) { return g_ltx2_gpu_last_refused; }
int ltx2_gpu_last_run_off_device(void) { return g_ltx2_gpu_last_off_device; }

// CUMULATIVE across every accelerated run since the last reset, so a caller can
// assert about a WHOLE render rather than about whichever graph happened to run
// last. The per-run numbers above cannot express "no LTX-2.5 stage fell back",
// which is the property that actually matters and the one that was false for
// this project's entire history.
static int g_ltx2_gpu_total_runs       = 0;
static int g_ltx2_gpu_total_refused    = 0;
static int g_ltx2_gpu_total_off_device = 0;
static std::map<std::string, int> g_ltx2_gpu_refused_by_tag;

int ltx2_gpu_refused_total   (void) { return g_ltx2_gpu_total_refused; }
int ltx2_gpu_off_device_total(void) { return g_ltx2_gpu_total_off_device; }
int ltx2_gpu_accel_runs      (void) { return g_ltx2_gpu_total_runs; }

void ltx2_gpu_census_reset(void) {
    g_ltx2_gpu_total_runs       = 0;
    g_ltx2_gpu_total_refused    = 0;
    g_ltx2_gpu_total_off_device = 0;
    g_ltx2_gpu_refused_by_tag.clear();
}

void ltx2_gpu_census_report(void) {
    fprintf(stderr, "ltx2_gpu_census: %d accelerated run(s), %d refused node(s), "
                    "%d node(s) off the device\n",
            g_ltx2_gpu_total_runs, g_ltx2_gpu_total_refused, g_ltx2_gpu_total_off_device);
    for (const auto & kv : g_ltx2_gpu_refused_by_tag) {
        fprintf(stderr, "ltx2_gpu_census:   %-12s %d refused\n", kv.first.c_str(), kv.second);
    }
}

ggml_backend_dev_t ltx2_pick_device(void) {
    const char * env = getenv("LLAMA_LTX2_DEVICE");
    if (env && env[0]) {
        if (!strcmp(env, "CPU") || !strcmp(env, "cpu") || !strcmp(env, "none")) {
            return nullptr;
        }
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t d = ggml_backend_dev_get(i);
            if (!strcmp(ggml_backend_dev_name(d), env)) { return d; }
        }
        fprintf(stderr, "ltx2: LLAMA_LTX2_DEVICE=%s matches no ggml device; "
                        "falling back to automatic selection\n", env);
    }

    ggml_backend_dev_t best = nullptr;
    int best_rank = -1;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        const enum ggml_backend_dev_type ty = ggml_backend_dev_type(d);
        if (ty != GGML_BACKEND_DEVICE_TYPE_GPU && ty != GGML_BACKEND_DEVICE_TYPE_IGPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
        const std::string  nm  = reg ? ggml_backend_reg_name(reg) : "";
        if (nm == "RPC") { continue; }              // never reach off-box implicitly
        const int rank = (nm == "Vulkan") ? 3 : (nm == "CUDA") ? 2 : (nm == "ROCm" || nm == "HIP") ? 1 : 0;
        if (rank > best_rank) { best_rank = rank; best = d; }
    }
    return best;
}

bool ltx2_ctx_to_buft(
    struct ggml_context * c,
    ggml_backend_buffer_type_t buft,
    std::vector<ggml_backend_buffer_t> & out,
    size_t * total_bytes
) {
    if (!c) { if (total_bytes) { *total_bytes = 0; } return true; }

    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t chunk_cap = 1024ull * 1024 * 1024;
    if (const char * e = getenv("LLAMA_LTX2_CHUNK_MB")) {
        const unsigned long long mb = strtoull(e, nullptr, 10);
        if (mb > 0) { chunk_cap = (size_t) mb * 1024ull * 1024ull; }
    }
    const size_t bmax = ggml_backend_buft_get_max_size(buft);
    if (bmax > 0 && bmax < chunk_cap) { chunk_cap = bmax; }

    std::vector<struct ggml_tensor *> ts;
    std::vector<void *>               host;
    for (struct ggml_tensor * t = ggml_get_first_tensor(c); t; t = ggml_get_next_tensor(c, t)) {
        if (!t->data || t->buffer || t->view_src) { continue; }
        // gguf_init_from_file(no_alloc=false) puts the ENTIRE file payload in one
        // I8 tensor and points every weight at an offset inside it. That blob is
        // never referenced by a graph, and it is 14.9 GiB in one piece -- exactly
        // the allocation this driver refuses. Migrate the weights, leave the blob
        // in host memory as the copy source.
        if (strcmp(ggml_get_name(t), "GGUF tensor data binary blob") == 0) { continue; }
        ts.push_back(t);
        host.push_back(t->data);
    }

    auto rollback = [&](size_t upto) {
        for (size_t k = 0; k < upto; k++) { ts[k]->data = host[k]; ts[k]->buffer = nullptr; }
        for (ggml_backend_buffer_t b : out) { ggml_backend_buffer_free(b); }
        out.clear();
    };

    size_t total = 0, i = 0;
    while (i < ts.size()) {
        size_t j = i, sz = 0;
        while (j < ts.size()) {
            const size_t s = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, ts[j]), align);
            if (sz > 0 && sz + s > chunk_cap) { break; }
            sz += s;
            j++;
        }
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, sz);
        if (!buf) { rollback(i); return false; }
        char * base = (char *) ggml_backend_buffer_get_base(buf);
        size_t off  = 0;
        for (size_t k = i; k < j; k++) {
            void * h = host[k];
            ts[k]->data = nullptr;
            if (ltx2_gpu_fault_alloc_fails(k) ||
                ggml_backend_tensor_alloc(buf, ts[k], base + off) != GGML_STATUS_SUCCESS) {
                ts[k]->data = h;
                ggml_backend_buffer_free(buf);
                // rollback(k), NOT rollback(i). By the time we are here, tensors
                // [i, k) have already been pointed into `buf` -- which the line
                // above just freed. Restoring only [0, i) left every tensor of
                // this chunk with ->data and ->buffer aimed at freed device
                // memory, and the whole promise of this function's `false` is
                // that the caller can go back to the CPU path over those exact
                // tensors. The sibling ltx2_stage_tensors and
                // ltx2_gguf_stream_to_buft both restore the whole prefix; this
                // one did not, from f005a76ce:src/llama-ltx2.cpp:2548.
                //
                // The other exit at `if (!buf)` above is correctly rollback(i):
                // nothing in this chunk has been touched there.
                rollback(k);
                return false;
            }
            off += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, ts[k]), align);
            ggml_backend_tensor_set(ts[k], h, 0, ggml_nbytes(ts[k]));
        }
        out.push_back(buf);
        total += sz;
        i = j;
    }
    if (total_bytes) { *total_bytes = total; }
    return true;
}

ggml_backend_buffer_t ltx2_stage_tensors(
    const std::vector<struct ggml_tensor *> & ts,
    ggml_backend_buffer_type_t buft,
    std::vector<ltx2_staged> & out
) {
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t total = 0;
    for (struct ggml_tensor * t : ts) {
        if (!t || t->buffer || !t->data) { continue; }
        total += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    }
    if (total == 0) { return nullptr; }
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, total);
    if (!buf) { return nullptr; }
    char * base  = (char *) ggml_backend_buffer_get_base(buf);
    size_t off   = 0;
    for (struct ggml_tensor * t : ts) {
        if (!t || t->buffer || !t->data) { continue; }
        void * host = t->data;
        t->data = nullptr;
        if (ggml_backend_tensor_alloc(buf, t, base + off) != GGML_STATUS_SUCCESS) {
            t->data = host;
            ltx2_restore_staged(out);
            ggml_backend_buffer_free(buf);
            return nullptr;
        }
        off += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
        out.push_back({ t, host });
        ggml_backend_tensor_set(t, host, 0, ggml_nbytes(t));
    }
    return buf;
}

void ltx2_restore_staged(std::vector<ltx2_staged> & v) {
    for (size_t i = v.size(); i-- > 0; ) {
        v[i].t->data   = v[i].host;
        v[i].t->buffer = nullptr;
    }
    v.clear();
}

bool ltx2_gpu_stage_on_cpu(const char * key) {
    const char * e = getenv("LLAMA_LTX2_CPU_STAGES");
    if (!e || !e[0] || !key) { return false; }
    const std::string list = e;
    const std::string k    = key;
    size_t pos = 0;
    while (pos <= list.size()) {
        size_t end = list.find(',', pos);
        if (end == std::string::npos) { end = list.size(); }
        std::string tok = list.substr(pos, end - pos);
        // trim
        while (!tok.empty() && isspace((unsigned char) tok.front())) { tok.erase(tok.begin()); }
        while (!tok.empty() && isspace((unsigned char) tok.back()))  { tok.pop_back(); }
        if (tok == k) { return true; }
        pos = end + 1;
    }
    return false;
}

// Every reason a stage is kept host-side, in one place so ltx2_gpu_prepare,
// ltx2_gpu_prepare_streamed and ltx2_audio_would_use_gpu cannot drift apart on
// it.
//
// THIS COMMENT USED TO SAY "one place" AND BE WRONG. The audio chain had a
// SECOND, older host-pin -- aud_cuda_concat_would_break in
// llama-ltx2-audio.cpp -- evaluated at its own call site and invisible
// here. The consequence was not a wrong render (both pins produced the correct
// CPU path) but a BLIND TEST: ltx2_audio_would_use_gpu asked only this function,
// so on the CUDA fleet host it answered "yes, the chain is accelerated" while
// the chain in fact ran host-side. test_audio_decode_backend_parity then
// compared the CPU against itself and reported a green pass having measured
// nothing -- exactly the blindness the skip-with-reason was added to remove,
// fixed on Vulkan and still live on CUDA. Both reasons now live here.
//
// ---- reason 1: the audio chain on the CUDA family, on a kernel limit --------
//
// ggml-cuda's CONCAT launches one grid row per output row and the grid's y/z
// dimensions cap at 65535. A long clip's audio concat exceeds that, and the
// launch fails:
//
//     ggml_cuda_compute_forward: CONCAT failed
//     CUDA error: invalid argument
//
// A CUDA error is a GGML_ABORT, so ltx2_gpu_run's per-graph CPU fallback never
// runs -- the process dies. That killed the first two 60-second renders on the
// Blackwell box, both times immediately after the video decode. There is no way
// to try-and-recover, so the decision has to be made before the launch. Every
// backend built from ggml-cuda's sources shares concat.cu and so shares the cap:
// GGML_CUDA_NAME is "CUDA", "ROCm" or "MUSA" depending on the build
// (ggml/include/ggml-cuda.h), and "HIP" is accepted for older registrations.
//
// The real fix belongs in ggml-cuda's CONCAT (fold the overflowing axis into
// grid.x, which is 2^31-1) and is not attempted here.
// LLAMA_LTX2_AUDIO_CUDA=1 forces it back on for anyone fixing the kernel.
//
// ---- reason 2: the audio chain on Vulkan, on numerics ----------------------
//
// THE AUDIO CHAIN IS KEPT HOST-SIDE ON VULKAN, ON NUMERICS, AND HERE IS THE
// MEASUREMENT.
//
// Adding the missing BF16->F32 copy kernel to ggml-vulkan (this branch) took the
// audio graphs from 56-558 refused nodes each -- with the refusals dragging much
// of the chain onto the CPU -- to zero. That is the right fix and it stays. But
// it also meant the accelerated audio path RAN for the first time, and
// test_audio_decode_backend_parity immediately failed:
//
//     CPU vs accelerated: mel 2.111e-03, pcm16 6.905e-04, pcm48 4.013e-03
//                                                   (bar 1.0e-03)
//
// The bar is not a fitted number and is not being moved: that check's own
// comment records that it exists because an earlier offload moved pcm16 by
// 6.6e-05, and the response then was to pin the REFERENCE check to the CPU
// rather than loosen anything. mel at 2.1e-03 is ten times the 2.0e-04 the mel's
// own PyTorch golden is held to, so the accelerated mel would fail that golden.
//
// THE OP IS MUL_MAT, AND THE PREVIOUS ROUND'S REFUTATION OF IT WAS VACUOUS.
//
// That round concluded "it is NOT the coopmat fp16 accumulator -- with
// GGML_VK_DISABLE_COOPMAT=1 the three numbers are BIT-IDENTICAL, so the
// divergent op is not a matmul". The premise is true and the conclusion does not
// follow: coopmat is not selected for this graph in EITHER configuration, so
// turning it off was never capable of changing the answer. It ruled out nothing.
//
// Bisected per node (LLAMA_LTX2_BISECT=audio, see ltx2_gpu_census_graph's
// neighbour ltx2_bisect_run) against the CPU, and then each divergent node
// against a FLOAT64 recomputation of the same operands -- because CPU-vs-GPU
// alone cannot distinguish a broken kernel from ordinary reassociation, and a
// third, more accurate opinion can:
//
//   node 32 MUL_MAT  K=4608  max|gpu-ref| 1.153e-03   max|cpu-ref| 9.868e-06
//   node 85 MUL_MAT  K=2304  max|gpu-ref| 2.168e-05   max|cpu-ref| 2.369e-08
//   node 84 MUL_MAT  K=768   max|gpu-ref| 1.009e-05   max|cpu-ref| 1.057e-08
//
// The CPU sits at ~1 ULP of F32. The device sits 117x to 954x further out, at
// ~600 ULP. Everything downstream -- the SILUs, the SIN in the bandwidth
// extender, the CONTs -- merely inherits it; each was checked and none adds
// error of its own.
//
// CAUSE: ggml-vulkan compiles the F32 x F32 matmul (mul_mm.comp, pipeline
// `matmul_f32_f32`) with FLOAT_TYPE = float16_t on any device advertising fp16
// (vulkan-shaders-gen.cpp, the FLOAT_TYPE lambda: `if (coopmat2 || fp16) return
// "float16_t"`). Both operands are staged through fp16 before an fp32
// accumulate, so an all-F32 graph silently gets ~1e-3 relative products. And
// ggml_vk_get_mul_mat_mat_pipeline returns `pipeline_matmul_f32` for F32 x F32
// BEFORE it looks at `prec`, so ggml_mul_mat_set_prec(GGML_PREC_F32) cannot ask
// for the accurate result -- there is no full-precision F32 pipeline registered
// on an fp16 device to ask for.
//
// PROOF, and the reason the bar was right all along: with GGML_VK_DISABLE_F16=1
// -- which forces the `_fp32` shader variants that are already compiled and
// otherwise only wired up on non-fp16 devices -- the same chain gives
//
//     mel 5.245e-06, pcm16 1.051e-06, pcm48 1.080e-06   (bar 1.0e-03)
//
// i.e. test_audio_decode_backend_parity PASSES at its ORIGINAL tolerance,
// 400x-3700x better. The bar was never too tight; the matmul was wrong.
//
// WHY THE PIN STAYS ANYWAY. GGML_VK_DISABLE_F16=1 is a whole-device switch: it
// would take fp16 off the LLM decode and the DiT on the same host to buy an
// audio chain worth 1.3-1.9% of a render. The proportionate fix is upstream --
// register the existing matmul_f32_f32_fp32 shader alongside the fp16 one and
// honour GGML_PREC_F32 for F32 x F32 -- and until that exists the shipped path
// is the validated one. LLAMA_LTX2_AUDIO_ON_GPU=1 takes it back for anyone
// measuring the fix.
static bool ltx2_stage_forced_to_cpu(const char * key, const char * label) {
    if (ltx2_gpu_stage_on_cpu(key)) {
        fprintf(stderr, "ltx2: LLAMA_LTX2_CPU_STAGES pins the %s to the CPU\n", label);
        return true;
    }
    if (key && !strcmp(key, "audio")) {
        const char * opt = getenv("LLAMA_LTX2_AUDIO_ON_GPU");
        const bool forced_on = opt && opt[0] && opt[0] != '0';
        ggml_backend_dev_t d = ltx2_pick_device();
        const char * dev = d ? ggml_backend_dev_name(d) : "";

        // Reason 1: the CUDA-family CONCAT grid cap. NOT overridable by
        // LLAMA_LTX2_AUDIO_ON_GPU, deliberately: that env is the numerics
        // override, and this pin is the difference between a CPU render and a
        // dead process. Its own escape hatch is LLAMA_LTX2_AUDIO_CUDA.
        if (d && !getenv("LLAMA_LTX2_AUDIO_CUDA")) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(d);
            const char * nm = reg ? ggml_backend_reg_name(reg) : "";
            if (!strcmp(nm, "CUDA") || !strcmp(nm, "ROCm") ||
                !strcmp(nm, "HIP")  || !strcmp(nm, "MUSA")) {
                static bool said = false;
                if (!said) {
                    said = true;
                    fprintf(stderr, "ltx2: the %s stays on the CPU on %s -- its CONCAT grid "
                                    "dimension overflows 65535 on a long clip and a CUDA error "
                                    "aborts the process; set LLAMA_LTX2_AUDIO_CUDA=1 to "
                                    "override\n", label, nm);
                }
                return true;
            }
        }

        // Reason 2: the Vulkan numerics divergence.
        if (forced_on) { return false; }
        if (d && !strncmp(dev, "Vulkan", 6)) {
            fprintf(stderr, "ltx2: the %s stays on the CPU on Vulkan -- the accelerated chain "
                            "diverges from it by mel 2.1e-03 / pcm48 4.0e-03 against a 1.0e-03 "
                            "bar (LLAMA_LTX2_AUDIO_ON_GPU=1 overrides)\n", label);
            return true;
        }
    }
    return false;
}

// Would the audio chain actually reach the accelerator on this host? Exposed so
// a parity check can SKIP rather than compare the CPU against itself and call it
// a pass. It asks ltx2_stage_forced_to_cpu, so it cannot drift from the pin.
bool ltx2_audio_would_use_gpu(void) {
    if (ltx2_pick_device() == nullptr) { return false; }
    return !ltx2_stage_forced_to_cpu("audio", "audio chain");
}

bool ltx2_gpu_prepare(struct ltx2_gpu_state & g,
                      struct ggml_context * ctx_w,
                      int n_threads,
                      const char * key,
                      const char * label) {
    if (g.tried) { return g.gpu != nullptr; }
    g.tried = true;

    if (ltx2_stage_forced_to_cpu(key, label)) {
        return false;
    }

    // Vulkan's cooperative-matrix path accumulates in fp16. Measured against the
    // CPU F32 reference on one full DiT forward (48 blocks, Q4_K, seq_v 1536):
    //
    //   coopmat on   rel L2 0.1478   cosine 0.98950   rms 0.9097 (CPU 0.8914)
    //   coopmat off  rel L2 0.0743   cosine 0.99724   rms 0.8900 (CPU 0.8914)
    //
    // Halving the divergence and recovering the OUTPUT SCALE to 0.15% is worth
    // more here than the throughput. setenv rather than a hard-coded flag
    // because the switch lives in the Vulkan backend; set GGML_VK_DISABLE_COOPMAT
    // yourself (or unset it with LLAMA_LTX2_COOPMAT=1) to override.
    //
    // THIS setenv DOES NOTHING IN llama-server, AND THE NUMBERS ABOVE HAVE
    // NEVER APPLIED TO A FLEET RENDER. Measured 2026-08-28 on worker-003: the
    // Vulkan device is created when the backend registry is enumerated at
    // process start -- long before any LTX-2.5 model is loaded -- and
    // `ggml_vk_get_device` reads GGML_VK_DISABLE_COOPMAT once, there. The
    // journal proves the ordering and the outcome:
    //
    //   00:00:59  ggml_vulkan: 0 = ... | matrix cores: KHR_coopmat
    //   00:01:31  load_ltx2_with_sidecars: LTX-2.5 ... (this code runs here)
    //
    // So every LTX-2.5 render this project has measured on Vulkan ran WITH
    // coopmat, in the configuration the table above calls worse. Setting it
    // early enough would mean setting it before the LLM side initialises
    // Vulkan, i.e. disabling matrix cores for token generation too -- which is
    // not this module's call to make. It is left in place because it IS
    // effective in the standalone test binaries (where nothing has touched
    // Vulkan yet), which is where the table above was measured, and removing it
    // would silently change what `test-ltx2` compares.
    //
    // To actually disable coopmat for a server, put GGML_VK_DISABLE_COOPMAT=1
    // in the unit's Environment= -- systemd sets it before the process starts,
    // which is early enough. Note that this disables matrix cores for the WHOLE
    // process, LLM decoding included; it is not an LTX-2.5-only switch and
    // there is no way to make it one from here. See vulkan-perf.md.
    if (!getenv("LLAMA_LTX2_COOPMAT")) {
#ifdef _WIN32
        if (!getenv("GGML_VK_DISABLE_COOPMAT")) { _putenv_s("GGML_VK_DISABLE_COOPMAT", "1"); }
#else
        setenv("GGML_VK_DISABLE_COOPMAT", "1", /*overwrite=*/ 0);
#endif
    }

    ggml_backend_dev_t dev = ltx2_pick_device();
    if (!dev) {
        fprintf(stderr, "ltx2: no GPU device selected; the %s runs on the CPU\n", label);
        return false;
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        fprintf(stderr, "ltx2: %s failed to initialise; the %s falls back to the CPU\n",
                ggml_backend_dev_name(dev), label);
        return false;
    }
    size_t wbytes = 0;
    if (!ltx2_ctx_to_buft(ctx_w, ggml_backend_get_default_buffer_type(be), g.bufs, &wbytes)) {
        fprintf(stderr, "ltx2: could not place the %s weights on %s (%s); falling back to the CPU\n",
                label, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        ggml_backend_free(be);
        return false;
    }
    g.gpu    = be;
    g.wbytes = wbytes;
    if (!g.cpu) { g.cpu = ggml_backend_cpu_init(); }
    if (g.cpu)  { ggml_backend_cpu_set_n_threads(g.cpu, n_threads); }
    if (!g.cpu) {
        // sched needs a fallback backend for any op the device cannot do.
        fprintf(stderr, "ltx2: no CPU backend for the %s scheduler; falling back to the CPU path\n", label);
        for (ggml_backend_buffer_t b : g.bufs) { ggml_backend_buffer_free(b); }
        g.bufs.clear();
        ggml_backend_free(be);
        g.gpu = nullptr;
        return false;
    }
    fprintf(stderr, "ltx2: %s on %s (%s), weights %.2f GiB device-resident in %zu buffers\n",
            label, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
            wbytes / 1024.0 / 1024.0 / 1024.0, g.bufs.size());
    return true;
}

// Chunked device allocation fed by pread from the GGUF, one tensor at a time.
// Mirrors ltx2_ctx_to_buft's chunking (same driver limitation, same env knob)
// but never materialises the model in host memory.
static bool ltx2_gguf_stream_to_buft(
    const char * path,
    struct gguf_context * gguf,
    struct ggml_context * ctx,
    ggml_backend_buffer_type_t buft,
    std::vector<ggml_backend_buffer_t> & out,
    size_t * total_bytes
) {
    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t chunk_cap = 1024ull * 1024 * 1024;
    if (const char * e = getenv("LLAMA_LTX2_CHUNK_MB")) {
        const unsigned long long mb = strtoull(e, nullptr, 10);
        if (mb > 0) { chunk_cap = (size_t) mb * 1024ull * 1024ull; }
    }
    const size_t bmax = ggml_backend_buft_get_max_size(buft);
    if (bmax > 0 && bmax < chunk_cap) { chunk_cap = bmax; }

    const int64_t n_t  = gguf_get_n_tensors(gguf);
    const size_t  base_off = gguf_get_data_offset(gguf);

    std::vector<struct ggml_tensor *> ts;
    std::vector<size_t>               foff;
    ts.reserve((size_t) n_t);
    foff.reserve((size_t) n_t);
    for (int64_t i = 0; i < n_t; i++) {
        const char * nm = gguf_get_tensor_name(gguf, i);
        struct ggml_tensor * t = ggml_get_tensor(ctx, nm);
        if (!t || t->buffer) { continue; }
        ts.push_back(t);
        foff.push_back(base_off + gguf_get_tensor_offset(gguf, i));
    }
    if (ts.empty()) { if (total_bytes) { *total_bytes = 0; } return true; }

    FILE * f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ltx2: cannot reopen %s to stream its weights\n", path);
        return false;
    }

    // Bounded staging window. 64 MiB keeps the host cost of a 2 GiB embedding
    // table to 64 MiB, which is the entire point of this function.
    std::vector<char> stage(64ull * 1024 * 1024);

    auto rollback = [&]() {
        for (struct ggml_tensor * t : ts) { t->data = nullptr; t->buffer = nullptr; }
        for (ggml_backend_buffer_t b : out) { ggml_backend_buffer_free(b); }
        out.clear();
        fclose(f);
    };

    size_t total = 0, i = 0;
    while (i < ts.size()) {
        size_t j = i, sz = 0;
        while (j < ts.size()) {
            const size_t s = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, ts[j]), align);
            if (sz > 0 && sz + s > chunk_cap) { break; }
            sz += s;
            j++;
        }
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, sz);
        if (!buf) { rollback(); return false; }
        out.push_back(buf);
        char * bbase = (char *) ggml_backend_buffer_get_base(buf);
        size_t off   = 0;
        for (size_t k = i; k < j; k++) {
            if (ggml_backend_tensor_alloc(buf, ts[k], bbase + off) != GGML_STATUS_SUCCESS) {
                rollback();
                return false;
            }
            off += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, ts[k]), align);

            const size_t nbytes = ggml_nbytes(ts[k]);
#ifdef _WIN32
            if (_fseeki64(f, (int64_t) foff[k], SEEK_SET) != 0) { rollback(); return false; }
#else
            if (fseeko(f, (off_t) foff[k], SEEK_SET) != 0) { rollback(); return false; }
#endif
            for (size_t done = 0; done < nbytes; ) {
                const size_t want = std::min(stage.size(), nbytes - done);
                if (fread(stage.data(), 1, want, f) != want) {
                    fprintf(stderr, "ltx2: short read streaming \"%s\" from %s\n",
                            ggml_get_name(ts[k]), path);
                    rollback();
                    return false;
                }
                ggml_backend_tensor_set(ts[k], stage.data(), done, want);
                done += want;
            }
        }
        total += sz;
        i = j;
    }
    fclose(f);
    if (total_bytes) { *total_bytes = total; }
    return true;
}

bool ltx2_gpu_prepare_streamed(struct ltx2_gpu_state & g,
                               const char * path,
                               struct gguf_context * gguf,
                               struct ggml_context * ctx,
                               int n_threads,
                               const char * key,
                               const char * label) {
    if (g.tried) { return g.gpu != nullptr; }
    if (!path || !gguf || !ctx) { return false; }
    if (ltx2_stage_forced_to_cpu(key, label)) {
        return false;
    }
    g.tried = true;

    if (!getenv("LLAMA_LTX2_COOPMAT")) {
#ifdef _WIN32
        if (!getenv("GGML_VK_DISABLE_COOPMAT")) { _putenv_s("GGML_VK_DISABLE_COOPMAT", "1"); }
#else
        setenv("GGML_VK_DISABLE_COOPMAT", "1", /*overwrite=*/ 0);
#endif
    }

    ggml_backend_dev_t dev = ltx2_pick_device();
    if (!dev) { return false; }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) {
        fprintf(stderr, "ltx2: %s failed to initialise; the %s falls back to the CPU\n",
                ggml_backend_dev_name(dev), label);
        return false;
    }
    size_t wbytes = 0;
    if (!ltx2_gguf_stream_to_buft(path, gguf, ctx, ggml_backend_get_default_buffer_type(be),
                                  g.bufs, &wbytes)) {
        fprintf(stderr, "ltx2: could not stream the %s weights onto %s (%s); "
                        "falling back to a host-resident load\n",
                label, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        ggml_backend_free(be);
        g.tried = false;                 // the caller reloads and may try again
        return false;
    }
    g.gpu    = be;
    g.wbytes = wbytes;
    g.cpu    = ggml_backend_cpu_init();
    if (!g.cpu) {
        for (ggml_backend_buffer_t b : g.bufs) { ggml_backend_buffer_free(b); }
        g.bufs.clear();
        ggml_backend_free(be);
        g.gpu   = nullptr;
        g.tried = false;
        return false;
    }
    ggml_backend_cpu_set_n_threads(g.cpu, n_threads);
    fprintf(stderr, "ltx2: %s on %s (%s), weights %.2f GiB streamed device-resident in %zu buffers "
                    "(never held in host memory)\n",
            label, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev),
            wbytes / 1024.0 / 1024.0 / 1024.0, g.bufs.size());
    return true;
}

void ltx2_gpu_free(struct ltx2_gpu_state & g) {
    // The weight buffers outlive the ggml context's tensors only in the sense
    // that they point into them; free the buffers before the caller frees the
    // context that names them.
    for (ggml_backend_buffer_t b : g.bufs) { ggml_backend_buffer_free(b); }
    g.bufs.clear();
    if (g.gpu) { ggml_backend_free(g.gpu); g.gpu = nullptr; }
    if (g.cpu) { ggml_backend_free(g.cpu); g.cpu = nullptr; }
    g.tried  = false;
    g.wbytes = 0;
}

// ---------------------------------------------------------------------------
// Per-node profiling
// ---------------------------------------------------------------------------

bool ltx2_gpu_profile_enabled(void) {
    const char * e = getenv("LLAMA_LTX2_GPU_PROFILE");
    return e && e[0] && e[0] != '0';
}

namespace {

struct ltx2_prof_row {
    double ms = 0.0;
    int    n  = 0;
    size_t bytes_out = 0;
};

struct ltx2_prof {
    std::chrono::steady_clock::time_point mark;
    std::map<std::string, ltx2_prof_row> by_op;     // "MUL_MAT f32"
    std::map<std::string, ltx2_prof_row> by_shape;  // op + the dst shape
    double total_ms = 0.0;
};

// The label an op is accounted under. The dst TYPE is part of it on purpose:
// "MUL_MAT f32" and "MUL_MAT f16" are different kernels on every backend this
// project runs on, and a table that merges them cannot name a dtype pathology.
std::string ltx2_prof_op_key(const struct ggml_tensor * t) {
    std::string k = ggml_op_name(t->op);
    if (t->op == GGML_OP_UNARY) {
        k += std::string("/") + ggml_unary_op_name(ggml_get_unary_op(t));
    }
    k += " ";
    k += ggml_type_name(t->type);
    if (t->src[0]) { k += std::string("<-") + ggml_type_name(t->src[0]->type); }
    return k;
}

std::string ltx2_prof_shape_key(const struct ggml_tensor * t) {
    char buf[192];
    snprintf(buf, sizeof(buf), "%s [%lld,%lld,%lld,%lld]",
             ltx2_prof_op_key(t).c_str(),
             (long long) t->ne[0], (long long) t->ne[1],
             (long long) t->ne[2], (long long) t->ne[3]);
    return buf;
}

bool ltx2_prof_cb(struct ggml_tensor * t, bool ask, void * ud) {
    ltx2_prof * p = (ltx2_prof *) ud;
    const auto now = std::chrono::steady_clock::now();
    if (ask) {
        p->mark = now;
        return true;   // time every node individually
    }
    const double ms = std::chrono::duration<double, std::milli>(now - p->mark).count();
    p->total_ms += ms;
    for (auto * m : { &p->by_op, &p->by_shape }) {
        const std::string k = (m == &p->by_op) ? ltx2_prof_op_key(t) : ltx2_prof_shape_key(t);
        ltx2_prof_row & r = (*m)[k];
        r.ms += ms;
        r.n  += 1;
        r.bytes_out += ggml_nbytes(t);
    }
    return true;
}

void ltx2_prof_report(const char * tag, const ltx2_prof & p,
                      const std::map<std::string, int> & census, int n_nodes) {
    fprintf(stderr, "ltx2_gpu_profile[%s]: %d nodes, %.2f s serialised (node-by-node with a "
                    "sync after each; the unprofiled run is faster -- the SHARES are the "
                    "measurement, not this total)\n",
            tag, n_nodes, p.total_ms / 1000.0);
    fprintf(stderr, "ltx2_gpu_profile[%s]: backend placement:", tag);
    for (const auto & kv : census) {
        fprintf(stderr, " %s=%d", kv.first.c_str(), kv.second);
    }
    fprintf(stderr, "\n");

    auto dump = [&](const char * what, const std::map<std::string, ltx2_prof_row> & m, size_t top) {
        std::vector<std::pair<std::string, ltx2_prof_row>> v(m.begin(), m.end());
        std::sort(v.begin(), v.end(),
                  [](const auto & a, const auto & b) { return a.second.ms > b.second.ms; });
        fprintf(stderr, "ltx2_gpu_profile[%s]: %s\n", tag, what);
        for (size_t i = 0; i < v.size() && i < top; i++) {
            fprintf(stderr, "ltx2_gpu_profile[%s]:   %8.2f s  %5.1f%%  n=%-5d  %6.2f GiB out  %s\n",
                    tag, v[i].second.ms / 1000.0,
                    p.total_ms > 0 ? 100.0 * v[i].second.ms / p.total_ms : 0.0,
                    v[i].second.n,
                    (double) v[i].second.bytes_out / (1024.0 * 1024.0 * 1024.0),
                    v[i].first.c_str());
        }
    };
    dump("by op", p.by_op, 64);
    dump("by op x dst shape (top 20)", p.by_shape, 20);
}

// ---- the per-op backend bisect ---------------------------------------------
//
// Diagnostic, off unless LLAMA_LTX2_BISECT names a stage tag. See the call
// site in ltx2_gpu_run for what it is for and how to read the output.
bool ltx2_bisect_wants(const char * tag) {
    const char * e = getenv("LLAMA_LTX2_BISECT");
    if (!e || !e[0]) { return false; }
    if (!strcmp(e, "1") || !strcmp(e, "all")) { return true; }
    return tag && strstr(e, tag) != nullptr;
}

struct ltx2_bisect_state {
    const char * tag  = nullptr;
    double worst_rel  = 0.0;    // running max relative RMS seen so far
    int    n_reported = 0;
};

static bool ltx2_bisect_cb(int idx, struct ggml_tensor * t1, struct ggml_tensor * t2, void * ud) {
    ltx2_bisect_state * s = (ltx2_bisect_state *) ud;
    if (!t1 || !t2 || t1->type != GGML_TYPE_F32 || t2->type != GGML_TYPE_F32) { return true; }

    const size_t n = (size_t) ggml_nelements(t1);
    if (n == 0 || n != (size_t) ggml_nelements(t2)) { return true; }

    std::vector<float> a(n), b(n);
    ggml_backend_tensor_get(t1, a.data(), 0, n * sizeof(float));
    ggml_backend_tensor_get(t2, b.data(), 0, n * sizeof(float));

    double se = 0.0, sr = 0.0, maxabs = 0.0;
    for (size_t i = 0; i < n; i++) {
        const double d = (double) a[i] - (double) b[i];
        se += d * d;
        sr += (double) b[i] * (double) b[i];
        maxabs = std::max(maxabs, std::fabs(d));
    }
    const double rel = sr > 0.0 ? std::sqrt(se / sr) : (se > 0.0 ? 1.0 : 0.0);

    // Report only nodes that RAISE the running maximum, and by a real margin.
    // Everything downstream of a divergence inherits it, so printing every
    // non-zero node buries the one that caused it in its own consequences.
    const bool jump = rel > s->worst_rel * 1.5 + 1e-9;
    if (jump && rel > 1e-7) {
        // The op's own name, not just "UNARY" -- which unary it is decides
        // whether a divergence is a precision question or a formula one.
        char opname[64];
        if (t1->op == GGML_OP_UNARY) {
            snprintf(opname, sizeof(opname), "UNARY/%s", ggml_unary_op_name(ggml_get_unary_op(t1)));
        } else {
            snprintf(opname, sizeof(opname), "%s", ggml_op_name(t1->op));
        }

        // THE OPERAND RANGE IS THE POINT for a transcendental: GLSL's sin/cos
        // are only required to be accurate over a limited argument range, so a
        // large |x| is the difference between "float noise" and "the kernel is
        // wrong". Read from the CPU copy (t2's sources), which is host memory.
        char srcinfo[128] = "";
        if (t2->src[0] && t2->src[0]->type == GGML_TYPE_F32) {
            const size_t sn = (size_t) ggml_nelements(t2->src[0]);
            std::vector<float> sv(sn);
            ggml_backend_tensor_get(t2->src[0], sv.data(), 0, sn * sizeof(float));
            double lo = sv.empty() ? 0.0 : sv[0], hi = lo, amax = 0.0;
            for (size_t i = 0; i < sn; i++) {
                lo = std::min(lo, (double) sv[i]);
                hi = std::max(hi, (double) sv[i]);
                amax = std::max(amax, std::fabs((double) sv[i]));
            }
            snprintf(srcinfo, sizeof(srcinfo), "  src0 in [%.4g, %.4g] |max| %.4g", lo, hi, amax);
        }

        // The operand TYPES and shapes. A divergence in an op whose sources are
        // not the types you assumed is a different bug from a divergence in one
        // whose sources are exactly right.
        char shapes[192] = "";
        {
            size_t off = 0;
            for (int k = 0; k < 2 && t1->src[k]; k++) {
                off += snprintf(shapes + off, sizeof(shapes) - off,
                                "  src%d %s[%lld,%lld,%lld,%lld]", k,
                                ggml_type_name(t1->src[k]->type),
                                (long long) t1->src[k]->ne[0], (long long) t1->src[k]->ne[1],
                                (long long) t1->src[k]->ne[2], (long long) t1->src[k]->ne[3]);
                if (off >= sizeof(shapes)) { break; }
            }
        }

        fprintf(stderr, "ltx2_bisect[%s]: node %-5d %-18s rel_rms %.3e  max|d| %.3e  "
                        "(was %.3e)  ne=[%lld,%lld,%lld,%lld]%s\n",
                s->tag ? s->tag : "?", idx, opname, rel, maxabs, s->worst_rel,
                (long long) t1->ne[0], (long long) t1->ne[1],
                (long long) t1->ne[2], (long long) t1->ne[3], srcinfo);
        fprintf(stderr, "ltx2_bisect[%s]:        %s\n", s->tag ? s->tag : "?", shapes);

        // IS THIS A DEFECT OR IS IT REASSOCIATION? The only way to tell is a
        // more accurate third opinion. For an escalating MUL_MAT, recompute a
        // SAMPLE of output elements in double precision from the same operands
        // and report how far each backend sits from it. Reassociation puts both
        // backends at a comparable distance; a broken kernel puts one of them
        // far out while the other stays close.
        if (t1->op == GGML_OP_MUL_MAT && t2->src[0] && t2->src[1] &&
            t2->src[0]->type == GGML_TYPE_F32 && t2->src[1]->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(t2->src[0]) && ggml_is_contiguous(t2->src[1])) {
            const int64_t K = t2->src[0]->ne[0];
            const int64_t M = t2->src[0]->ne[1];
            const int64_t N = t2->src[1]->ne[1];
            if (t1->ne[0] == M && t1->ne[1] == N && t1->ne[2] == 1 && t1->ne[3] == 1) {
                std::vector<float> A((size_t) K * M), B((size_t) K * N);
                ggml_backend_tensor_get(t2->src[0], A.data(), 0, A.size() * sizeof(float));
                ggml_backend_tensor_get(t2->src[1], B.data(), 0, B.size() * sizeof(float));

                double d_gpu = 0.0, d_cpu = 0.0, refmag = 0.0;
                uint32_t rs = 99991u;
                const int SAMPLES = 256;
                for (int q = 0; q < SAMPLES; q++) {
                    rs = rs * 1664525u + 1013904223u;
                    const int64_t m = (int64_t) ((rs >> 9) % (uint64_t) M);
                    rs = rs * 1664525u + 1013904223u;
                    const int64_t n = (int64_t) ((rs >> 9) % (uint64_t) N);
                    long double acc = 0.0L;
                    for (int64_t k = 0; k < K; k++) {
                        acc += (long double) A[(size_t) m * K + k] * (long double) B[(size_t) n * K + k];
                    }
                    const double ref = (double) acc;
                    const size_t off = (size_t) n * M + m;
                    d_gpu  = std::max(d_gpu, std::fabs((double) a[off] - ref));
                    d_cpu  = std::max(d_cpu, std::fabs((double) b[off] - ref));
                    refmag = std::max(refmag, std::fabs(ref));
                }
                fprintf(stderr, "ltx2_bisect[%s]:        f64 ref (K=%lld, %d samples): "
                                "max|gpu-ref| %.3e, max|cpu-ref| %.3e, |ref|max %.3e"
                                "  -> gpu/cpu distance ratio %.2f\n",
                        s->tag ? s->tag : "?", (long long) K, SAMPLES,
                        d_gpu, d_cpu, refmag, d_cpu > 0 ? d_gpu / d_cpu : 0.0);
            }
        }
        s->n_reported++;
    }
    if (rel > s->worst_rel) { s->worst_rel = rel; }
    return true;
}

void ltx2_bisect_run(ggml_backend_t gpu, ggml_backend_t cpu,
                     struct ggml_cgraph * gf, const char * tag) {
    if (!gpu || !cpu || !gf) { return; }

    // WORK ON A COPY, ALLOCATED WHOLLY ON THE DEVICE. The caller's graph was
    // allocated by ggml_backend_sched, which spreads tensors across {gpu, cpu}
    // buffers; ggml_backend_compare_graph_backend drives backend1 node by node
    // with a bare ggml_backend_graph_compute, which is only valid if every
    // tensor it touches lives in that backend's own buffers. Handing it the
    // sched-allocated graph segfaults -- measured, not feared.
    //
    // ggml_backend_graph_copy gives a graph allocated entirely on `gpu` with the
    // weights and the already-set inputs copied across, and leaves the caller's
    // graph untouched so the real run still happens afterwards.
    struct ggml_backend_graph_copy copy = ggml_backend_graph_copy(gpu, gf);
    if (!copy.buffer) {
        fprintf(stderr, "ltx2_bisect[%s]: could not copy the graph onto %s; skipping\n",
                tag ? tag : "?", ggml_backend_name(gpu));
        return;
    }

    ltx2_bisect_state st;
    st.tag = tag;
    fprintf(stderr, "ltx2_bisect[%s]: comparing %d nodes, %s vs %s -- reporting only nodes "
                    "that RAISE the running max relative RMS by >1.5x\n",
            tag ? tag : "?", ggml_graph_n_nodes(copy.graph),
            ggml_backend_name(gpu), ggml_backend_name(cpu));
    ggml_backend_compare_graph_backend(gpu, cpu, copy.graph, ltx2_bisect_cb, &st, nullptr, 0);
    fprintf(stderr, "ltx2_bisect[%s]: done -- %d escalating node(s), final rel_rms %.3e\n",
            tag ? tag : "?", st.n_reported, st.worst_rel);

    ggml_backend_graph_copy_free(copy);
}

}  // namespace

// ---- the refusal census, which is NOT behind the profile env ---------------
//
// WHY IT IS ALWAYS ON. A single op the device refuses does not cost one op:
// ggml_backend_sched expands the CPU assignment along the graph to keep the
// split count down, so one refusal in a chain drags its neighbours with it.
// That is not a hypothesis -- it is what the video VAE decode did on every
// Vulkan render this project has ever measured. 84 refused BF16->F32 casts and
// 18 oversized im2cols put ALL 1093 nodes on the CPU and cost 37 s of a 143 s
// render, while the log line said "video VAE decode on Vulkan0".
//
// The count is two cheap switch dispatches per node against a stage measured in
// seconds, and it turns the next occurrence of this failure from a silent 3x
// into a line in the journal.
//
// WHY IT IS A FREE FUNCTION AND NOT INLINE IN ltx2_gpu_run. It used to be
// inline, which meant the census covered exactly the three stages that call
// ltx2_gpu_run -- the encoder, the video VAE and the audio chain. The DiT, at
// 58% of the render, and the connectors both drive ggml_backend_sched directly
// and were STRUCTURALLY INVISIBLE to it, so test_ltx2_no_stage_falls_back
// asserted a whole-pipeline property while measuring at most three fifths of
// the pipeline. Both sched sites in llama-ltx2.cpp now call this, so the
// assertion's name is true.
//
// Call it AFTER ggml_backend_sched_alloc_graph (that is when sched has assigned
// backends) and BEFORE compute, so a fallback the render pays for is named even
// if the run then fails.
void ltx2_gpu_census_graph(ggml_backend_sched_t sched,
                           struct ggml_cgraph * gf,
                           ggml_backend_t       gpu,
                           const char *         tag) {
    if (!sched || !gf || !gpu) { return; }

    const auto _t0 = std::chrono::steady_clock::now();
    const int n_nodes_g = ggml_graph_n_nodes(gf);

    // SKIP THE SCAN FOR A (tag, shape) ALREADY PROVED CLEAN, and here is the
    // measurement that forced it. The scan is ggml_backend_supports_op per node:
    // 0.05-0.08 ms on the VAE/encoder/connector graphs, and 3.67 ms on the DiT's
    // 23234 nodes. The DiT runs 8 steps x 15 segments in a 60-second render, and
    // 3.67 ms against a CUDA step of 371 ms is a 1.0% regression on the render's
    // dominant stage -- paid forever, to re-derive an answer that cannot have
    // changed. On Vulkan (9310 ms/step) it is 0.04% and would never have shown up
    // here, which is exactly why it is worth measuring on the fast machine.
    //
    // Keying on the NODE COUNT rather than just the tag is what keeps this
    // honest: a refusal on SIZE (ggml-vulkan rejects any op over
    // max_buffer_size) appears when the geometry changes, and a geometry change
    // moves the node count -- so every distinct shape is still scanned once. Only
    // exact repeats of an already-clean shape are skipped, and a shape that was
    // NOT clean is re-scanned every time so it keeps being reported.
    static std::map<std::string, std::pair<int, int>> clean;   // tag#nodes -> {refused=0, off_device}
    const std::string key = std::string(tag ? tag : "(untagged)") + "#" + std::to_string(n_nodes_g);
    auto hit = clean.find(key);
    if (hit != clean.end()) {
        g_ltx2_gpu_last_nodes      = n_nodes_g;
        g_ltx2_gpu_last_refused    = hit->second.first;
        g_ltx2_gpu_last_off_device = hit->second.second;
        g_ltx2_gpu_total_runs       += 1;
        g_ltx2_gpu_total_off_device += hit->second.second;
        return;
    }

    std::map<std::string, int> refused;
    int can = 0, off_device = 0;
    for (int i = 0; i < n_nodes_g; i++) {
        struct ggml_tensor * n = ggml_graph_node(gf, i);
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched, n);
        if (b && b != gpu) { off_device++; }
        if (ggml_backend_supports_op(gpu, n)) { can++; }
        else { refused[ltx2_prof_op_key(n)]++; }
    }

    g_ltx2_gpu_last_nodes      = n_nodes_g;
    g_ltx2_gpu_last_refused    = n_nodes_g - can;
    g_ltx2_gpu_last_off_device = off_device;

    g_ltx2_gpu_total_runs       += 1;
    g_ltx2_gpu_total_refused    += n_nodes_g - can;
    g_ltx2_gpu_total_off_device += off_device;
    if (n_nodes_g - can > 0) {
        g_ltx2_gpu_refused_by_tag[tag ? tag : "(untagged)"] += n_nodes_g - can;
    }

    if (n_nodes_g - can == 0) { clean[key] = { 0, off_device }; }
    if (getenv("LLAMA_LTX2_CENSUS_COST")) {
        fprintf(stderr, "ltx2_census_cost[%s]: %d nodes in %.3f ms\n", tag?tag:"?", n_nodes_g,
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-_t0).count());
    }
    if (!refused.empty()) {
        fprintf(stderr, "ltx2_gpu_run%s%s: %s REFUSED %d of %d graph nodes, and %d nodes "
                        "ran off the device -- a refused op pulls its neighbours onto the "
                        "CPU with it, so this is a whole-stage slowdown, not a per-op one\n",
                tag ? " " : "", tag ? tag : "",
                ggml_backend_name(gpu), n_nodes_g - can, n_nodes_g, off_device);
        for (const auto & kv : refused) {
            fprintf(stderr, "ltx2_gpu_run:   refused: n=%-4d %s\n",
                    kv.second, kv.first.c_str());
        }
    }
}

bool ltx2_gpu_run(struct ltx2_gpu_state & g,
                  struct ggml_cgraph * gf,
                  const std::vector<std::pair<struct ggml_tensor *, const void *>> & inputs,
                  const std::vector<std::pair<struct ggml_tensor *, void *>> & outputs,
                  const char * profile_tag) {
    if (!g.gpu || !g.cpu || !gf) { return false; }

    // Find the graph's host-resident leaves by walking the nodes' sources.
    // ggml exposes no public leaf accessor, and every leaf is by construction a
    // source of some node, so this is complete. `unalloc` records the leaves the
    // graph left for the allocator (the ggml_set_input tensors): sched will give
    // them buffers, and those buffers die with sched, so a failed run has to put
    // them back to null before the caller retries on the CPU.
    std::vector<struct ggml_tensor *> host_leaves;
    std::vector<struct ggml_tensor *> unalloc;
    std::unordered_set<struct ggml_tensor *> seen;
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        struct ggml_tensor * n = ggml_graph_node(gf, i);
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            struct ggml_tensor * t = n->src[s];
            if (!t || t->view_src || !seen.insert(t).second) { continue; }
            if (t->buffer) { continue; }              // already device-resident
            if (t->data)   { host_leaves.push_back(t); }
            else           { unalloc.push_back(t); }
        }
    }

    std::vector<ltx2_staged> staged;
    std::unordered_set<struct ggml_tensor *> staged_set;
    for (struct ggml_tensor * t : host_leaves) { staged_set.insert(t); }
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(g.gpu);
    ggml_backend_buffer_t stage_buf = ltx2_stage_tensors(host_leaves, buft, staged);
    if (!host_leaves.empty() && !stage_buf) { return false; }

    const bool profiling = profile_tag && ltx2_gpu_profile_enabled();
    ltx2_prof prof;

    bool ok = false;
    ggml_backend_t bes[2] = { g.gpu, g.cpu };
    ggml_backend_sched_t sched =
        ggml_backend_sched_new(bes, nullptr, 2, (size_t) ggml_graph_n_nodes(gf) + 512, false, false);
    if (sched) {
        if (profiling) { ggml_backend_sched_set_eval_callback(sched, ltx2_prof_cb, &prof); }
        if (ggml_backend_sched_alloc_graph(sched, gf)) {
            for (const auto & in : inputs) {
                if (in.first && in.second) {
                    ggml_backend_tensor_set(in.first, in.second, 0, ggml_nbytes(in.first));
                }
            }
            // The census has to be read after alloc (that is when sched has
            // assigned backends) and before compute, so a fallback the render
            // pays for is named even if the run then fails.
            ltx2_gpu_census_graph(sched, gf, g.gpu, profile_tag);

            std::map<std::string, int> census;
            if (profiling) {
                for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
                    ggml_backend_t b =
                        ggml_backend_sched_get_tensor_backend(sched, ggml_graph_node(gf, i));
                    census[b ? ggml_backend_name(b) : "(unassigned)"]++;
                }
            }
            // ---- the per-op backend bisect ---------------------------------
            //
            // LLAMA_LTX2_BISECT=<tag> runs this graph node by node on the
            // device AND on the CPU and prints where the two first part company.
            // It exists because "the accelerated audio chain diverges from the
            // CPU one by mel 2.1e-03" is a statement about a whole chain, and a
            // whole chain is not something you can fix.
            //
            // ggml_backend_compare_graph_backend advances BOTH backends one node
            // at a time from their own accumulated state, so the error at node i
            // includes everything inherited from upstream. The signal is
            // therefore the first JUMP, not the first non-zero -- which is why
            // the callback prints a per-node delta against the running maximum
            // rather than just the value.
            if (ltx2_bisect_wants(profile_tag)) {
                ltx2_bisect_run(g.gpu, g.cpu, gf, profile_tag);
            }
            ok = ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS;
            if (profiling) {
                ltx2_prof_report(profile_tag, prof, census, ggml_graph_n_nodes(gf));
            }
            // Injected here, not earlier: this is the point at which the graph
            // is fully staged AND fully allocated out of sched's buffers, so it
            // is the hardest state for the reset below to hand back.
            if (ok && ltx2_gpu_fault_run()) { ok = false; }
        }
        if (ok) {
            // Read the outputs BEFORE anything is torn down -- they live in
            // sched's buffers, which die with it.
            for (const auto & o : outputs) {
                if (o.first && o.second) {
                    ggml_backend_tensor_get(o.first, o.second, 0, ggml_nbytes(o.first));
                }
            }
        }
        ggml_backend_sched_free(sched);
    }

    ltx2_restore_staged(staged);
    if (stage_buf) { ggml_backend_buffer_free(stage_buf); }

    if (!ok) {
        g_ltx2_gpu_run_failures++;
        // sched's buffers are gone, so every allocated tensor points at freed
        // memory. gallocr treats a non-null ->data as "already allocated", so a
        // CPU retry would compute into dangling pointers unless the graph is
        // handed back exactly as unallocated as it was built. The staged leaves
        // were just restored above and must NOT be cleared here.
        for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
            struct ggml_tensor * t = ggml_graph_node(gf, i);
            if (staged_set.count(t) != 0) { continue; }
            t->data   = nullptr;
            t->buffer = nullptr;
        }
        for (struct ggml_tensor * t : unalloc) {
            t->data   = nullptr;
            t->buffer = nullptr;
        }
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Cross-Platform LTX-2.5 3D Block-Sparse & SageAttention3 FP4 Dispatch
// ---------------------------------------------------------------------------

namespace {

std::mutex                 g_ltx2_attn_telem_mtx;
struct ltx2_attn_telemetry g_ltx2_attn_telem = {};

// Unsigned FP8 E4M3FN decode matching NVFP4 / SageAttention3 micro-scale layout.
static inline float ltx2_ue4m3_to_f32(uint8_t u) {
    if (u == 0 || u == 0x7Fu) {
        return 0.0f;
    }
    const int exp = (u >> 3) & 0x0F;
    const int man = u & 0x07;
    if (exp == 0) {
        return std::ldexp((float) man, -9);
    }
    return std::ldexp(1.0f + (float) man * 0.125f, exp - 7);
}

// Unsigned FP8 E4M3FN encode from positive FP32 scale in [0, 448].
static inline uint8_t ltx2_f32_to_ue4m3(float x) {
    if (!(x > 0.0f)) {
        return 0u;
    }
    if (x >= 448.0f) {
        return 0x7Eu;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const int fp32_exp = (int) ((bits >> 23) & 0xFFu) - 127;
    const int fp32_man = (int) ((bits >> 20) & 0x07u);
    const int ue_exp   = fp32_exp + 7;
    if (ue_exp <= 0) {
        int sub = (int) (x * 512.0f + 0.5f);
        sub = std::max(0, std::min(7, sub));
        return (uint8_t) sub;
    }
    const int round_bit = (int) ((bits >> 19) & 1u);
    int man = fp32_man + round_bit;
    int exp = ue_exp;
    if (man > 7) {
        man = 0;
        exp += 1;
    }
    if (exp >= 15) {
        return 0x7Eu;
    }
    return (uint8_t) ((exp << 3) | man);
}

static inline uint8_t ltx2_f32_to_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = std::fabs(v);
    uint8_t code;
    if      (a < 0.25f) code = 0u;
    else if (a < 0.75f) code = 1u;
    else if (a < 1.25f) code = 2u;
    else if (a < 1.75f) code = 3u;
    else if (a < 2.50f) code = 4u;
    else if (a < 3.50f) code = 5u;
    else if (a < 5.00f) code = 6u;
    else                code = 7u;
    return sign | code;
}

static inline float ltx2_e2m1_to_f32(uint8_t code) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[code & 0x0Fu];
}

// Microscaled FP4 (E2M1 + per-16 FP8 E4M3FN scale) dot product for one 16-element chunk.
static inline float ltx2_dot16_sage3_fp4(const float * q16, const float * k16) {
    float qmax = 0.0f;
    float kmax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        qmax = std::max(qmax, std::fabs(q16[i]));
        kmax = std::max(kmax, std::fabs(k16[i]));
    }
    const uint8_t qs_u8 = ltx2_f32_to_ue4m3(qmax / 6.0f);
    const uint8_t ks_u8 = ltx2_f32_to_ue4m3(kmax / 6.0f);
    const float qs = ltx2_ue4m3_to_f32(qs_u8);
    const float ks = ltx2_ue4m3_to_f32(ks_u8);
    if (qs == 0.0f || ks == 0.0f) {
        return 0.0f;
    }
    const float qinv = 1.0f / qs;
    const float kinv = 1.0f / ks;
    float acc = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const uint8_t qn = ltx2_f32_to_e2m1(q16[i] * qinv);
        const uint8_t kn = ltx2_f32_to_e2m1(k16[i] * kinv);
        acc += ltx2_e2m1_to_f32(qn) * ltx2_e2m1_to_f32(kn);
    }
    return acc * (qs * ks);
}

// Fused tiled SageAttention3 FP4 / FP32 Light Forcing 3D block-sparse online-softmax kernel
// with native guard-frame / conditioning `attn_mask` support (zero silent fallback).
static bool ltx2_fused_sparse_online_softmax_host(
        const float   * q,
        const float   * k,
        const float   * v,
        const float   * attn_mask,
        const uint8_t * block_mask,
        float         * out,
        int             batch,
        int             n_heads,
        int             seq_q,
        int             seq_kv,
        int             head_dim,
        int             block_q,
        int             block_kv,
        int             n_guard_tokens,
        float           scale,
        bool            use_fp4_qk,
        uint64_t      * blocks_eval_out,
        uint64_t      * blocks_total_out) {
    const int bq   = block_q  > 0 ? block_q  : 16;
    const int bk   = block_kv > 0 ? block_kv : 16;
    const int n_qb = (seq_q  + bq - 1) / bq;
    const int n_kb = (seq_kv + bk - 1) / bk;
    const int n_d16 = head_dim / 16;

    std::vector<float> acc((size_t) head_dim);
    uint64_t blk_eval  = 0;
    uint64_t blk_total = 0;

    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t bh_q  = ((size_t) b * (size_t) n_heads + (size_t) h) * (size_t) seq_q  * (size_t) head_dim;
            const size_t bh_kv = ((size_t) b * (size_t) n_heads + (size_t) h) * (size_t) seq_kv * (size_t) head_dim;

            const float * q_bh = q + bh_q;
            const float * k_bh = k + bh_kv;
            const float * v_bh = v + bh_kv;
            float       * o_bh = out + bh_q;

            for (int qb = 0; qb < n_qb; ++qb) {
                const int q_start = qb * bq;
                const int q_end   = std::min(q_start + bq, seq_q);

                for (int kb = 0; kb < n_kb; ++kb) {
                    blk_total++;
                    const int k_start = kb * bk;
                    const bool guard  = (k_start < n_guard_tokens);
                    if (!guard && block_mask && block_mask[(size_t) qb * (size_t) n_kb + (size_t) kb] == 0u) {
                        continue;
                    }
                    blk_eval++;
                }

                for (int qi = q_start; qi < q_end; ++qi) {
                    std::fill(acc.begin(), acc.end(), 0.0f);
                    float m_i = -FLT_MAX;
                    float l_i = 0.0f;
                    const float * qr = q_bh + (size_t) qi * (size_t) head_dim;

                    for (int kb = 0; kb < n_kb; ++kb) {
                        const int k_start = kb * bk;
                        const int k_end   = std::min(k_start + bk, seq_kv);
                        const bool guard  = (k_start < n_guard_tokens);
                        if (!guard && block_mask && block_mask[(size_t) qb * (size_t) n_kb + (size_t) kb] == 0u) {
                            continue;
                        }

                        for (int ki = k_start; ki < k_end; ++ki) {
                            float mv = 0.0f;
                            if (attn_mask) {
                                mv = attn_mask[(size_t) qi * (size_t) seq_kv + (size_t) ki];
                                if (!std::isfinite(mv) || mv <= -1.0e8f) {
                                    continue;
                                }
                            }
                            const float * kr = k_bh + (size_t) ki * (size_t) head_dim;
                            const float * vr = v_bh + (size_t) ki * (size_t) head_dim;

                            float dot = 0.0f;
                            if (use_fp4_qk) {
                                for (int blk = 0; blk < n_d16; ++blk) {
                                    dot += ltx2_dot16_sage3_fp4(qr + blk * 16, kr + blk * 16);
                                }
                                for (int d = n_d16 * 16; d < head_dim; ++d) {
                                    dot += qr[d] * kr[d];
                                }
                            } else {
                                for (int d = 0; d < head_dim; ++d) {
                                    dot += qr[d] * kr[d];
                                }
                            }

                            const float s     = dot * scale + mv;
                            const float m_new = std::max(m_i, s);
                            const float alpha = (l_i > 0.0f) ? std::exp(m_i - m_new) : 0.0f;
                            const float p     = std::exp(s - m_new);
                            for (int d = 0; d < head_dim; ++d) {
                                acc[d] = acc[d] * alpha + p * vr[d];
                            }
                            l_i = l_i * alpha + p;
                            m_i = m_new;
                        }
                    }

                    const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
                    float * orow = o_bh + (size_t) qi * (size_t) head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        orow[d] = acc[d] * inv_l;
                    }
                }
            }
        }
    }

    if (blocks_eval_out)  { *blocks_eval_out  = blk_eval; }
    if (blocks_total_out) { *blocks_total_out = blk_total; }
    return true;
}

} // namespace

void ltx2_attn_telemetry_reset(void) {
    std::lock_guard<std::mutex> lk(g_ltx2_attn_telem_mtx);
    g_ltx2_attn_telem = {};
}

struct ltx2_attn_telemetry ltx2_attn_telemetry_get(void) {
    std::lock_guard<std::mutex> lk(g_ltx2_attn_telem_mtx);
    return g_ltx2_attn_telem;
}

enum ltx2_attn_backend ltx2_pick_attn_backend(ggml_backend_dev_t dev) {
    if (!dev) {
        return LTX2_ATTN_BACKEND_CPU;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    const char * rname = reg ? ggml_backend_reg_name(reg) : "";
    const char * dname = ggml_backend_dev_name(dev);
    if (rname && !std::strcmp(rname, "CUDA")) {
        return LTX2_ATTN_BACKEND_CUDA;
    }
    if ((rname && !std::strcmp(rname, "KILN")) || (dname && !std::strncmp(dname, "KILN", 6))) {
        return LTX2_ATTN_BACKEND_KILN;
    }
    if (rname && !std::strcmp(rname, "Metal")) {
        return LTX2_ATTN_BACKEND_METAL;
    }
    return LTX2_ATTN_BACKEND_CPU;
}

bool ltx2_build_3d_block_mask(const float * q,
                              const float * k,
                              int seq_q,
                              int seq_kv,
                              int head_dim,
                              const struct ltx2_sparse_3d_config & cfg,
                              std::vector<uint8_t> & block_mask_out) {
    if (seq_q <= 0 || seq_kv <= 0 || head_dim <= 0) {
        return false;
    }
    const int bq   = cfg.block_q  > 0 ? cfg.block_q  : 16;
    const int bk   = cfg.block_kv > 0 ? cfg.block_kv : 16;
    const int n_qb = (seq_q  + bq - 1) / bq;
    const int n_kb = (seq_kv + bk - 1) / bk;

    block_mask_out.assign((size_t) n_qb * (size_t) n_kb, 0u);

    const int spatial = std::max(1, cfg.height) * std::max(1, cfg.width);
    const int guard_tokens = std::max(0, cfg.n_guard_frames) * spatial;

    // Pooled block centroids for Sparse VideoGen2 top-k block ranking when q & k are supplied
    std::vector<float> q_cent;
    std::vector<float> k_cent;
    const bool use_centroid = (q != nullptr && k != nullptr && cfg.topk_ratio > 0.0f && cfg.topk_ratio < 1.0f);
    if (use_centroid) {
        q_cent.assign((size_t) n_qb * (size_t) head_dim, 0.0f);
        k_cent.assign((size_t) n_kb * (size_t) head_dim, 0.0f);
        for (int qb = 0; qb < n_qb; ++qb) {
            const int s0 = qb * bq;
            const int s1 = std::min(s0 + bq, seq_q);
            const float inv = 1.0f / (float) (s1 - s0);
            float * dst = q_cent.data() + (size_t) qb * (size_t) head_dim;
            for (int s = s0; s < s1; ++s) {
                const float * src = q + (size_t) s * (size_t) head_dim;
                for (int d = 0; d < head_dim; ++d) { dst[d] += src[d] * inv; }
            }
        }
        for (int kb = 0; kb < n_kb; ++kb) {
            const int s0 = kb * bk;
            const int s1 = std::min(s0 + bk, seq_kv);
            const float inv = 1.0f / (float) (s1 - s0);
            float * dst = k_cent.data() + (size_t) kb * (size_t) head_dim;
            for (int s = s0; s < s1; ++s) {
                const float * src = k + (size_t) s * (size_t) head_dim;
                for (int d = 0; d < head_dim; ++d) { dst[d] += src[d] * inv; }
            }
        }
    }

    const int topk_budget = std::max(1, (int) std::ceil((double) n_kb * (double) std::clamp(cfg.topk_ratio, 0.0f, 1.0f)));

    for (int qb = 0; qb < n_qb; ++qb) {
        const int q_tok_mid = std::min(seq_q - 1, qb * bq + bq / 2);
        const int q_frame   = q_tok_mid / spatial;

        int active_count = 0;
        std::vector<std::pair<float, int>> candidates;
        candidates.reserve((size_t) n_kb);

        for (int kb = 0; kb < n_kb; ++kb) {
            const int k_start   = kb * bk;
            const int k_tok_mid = std::min(seq_kv - 1, k_start + bk / 2);
            const int k_frame   = k_tok_mid / spatial;

            // 1. Guard/conditioning frames are ALWAYS attended.
            // 2. Local Light Forcing 3D spatio-temporal window is ALWAYS attended.
            // 3. Full topk_ratio >= 1.0 activates all blocks.
            const bool is_guard = (k_start < guard_tokens);
            const bool is_local = (cfg.temporal_window < 0) || (std::abs(q_frame - k_frame) <= cfg.temporal_window);
            if (is_guard || is_local || cfg.topk_ratio >= 1.0f) {
                block_mask_out[(size_t) qb * (size_t) n_kb + (size_t) kb] = 1u;
                active_count++;
            } else if (use_centroid) {
                const float * qc = q_cent.data() + (size_t) qb * (size_t) head_dim;
                const float * kc = k_cent.data() + (size_t) kb * (size_t) head_dim;
                float sim = 0.0f;
                for (int d = 0; d < head_dim; ++d) { sim += qc[d] * kc[d]; }
                candidates.push_back({ sim, kb });
            }
        }

        if (use_centroid && active_count < topk_budget && !candidates.empty()) {
            std::sort(candidates.begin(), candidates.end(),
                      [](const auto & a, const auto & b) { return a.first > b.first; });
            const int need = std::min((int) candidates.size(), topk_budget - active_count);
            for (int c = 0; c < need; ++c) {
                block_mask_out[(size_t) qb * (size_t) n_kb + (size_t) candidates[(size_t) c].second] = 1u;
            }
        }
    }
    return true;
}

bool ltx2_dense_attention_ref(const float * q,
                              const float * k,
                              const float * v,
                              const float * attn_mask,
                              float       * out,
                              int batch, int n_heads, int seq_q, int seq_kv, int head_dim,
                              float scale) {
    if (!q || !k || !v || !out || batch <= 0 || n_heads <= 0 ||
        seq_q <= 0 || seq_kv <= 0 || head_dim <= 0) {
        return false;
    }

    std::vector<double> scores((size_t) seq_kv);
    std::vector<double> acc((size_t) head_dim);

    for (int b = 0; b < batch; ++b) {
        for (int h = 0; h < n_heads; ++h) {
            const size_t bh_q  = ((size_t) b * (size_t) n_heads + (size_t) h) * (size_t) seq_q  * (size_t) head_dim;
            const size_t bh_kv = ((size_t) b * (size_t) n_heads + (size_t) h) * (size_t) seq_kv * (size_t) head_dim;

            const float * q_bh = q + bh_q;
            const float * k_bh = k + bh_kv;
            const float * v_bh = v + bh_kv;
            float       * o_bh = out + bh_q;

            for (int qi = 0; qi < seq_q; ++qi) {
                const float * qr = q_bh + (size_t) qi * (size_t) head_dim;
                double m_i = -1e300;
                for (int ki = 0; ki < seq_kv; ++ki) {
                    double mv = 0.0;
                    if (attn_mask) {
                        mv = (double) attn_mask[(size_t) qi * (size_t) seq_kv + (size_t) ki];
                        if (!std::isfinite(mv) || mv <= -1.0e8) {
                            scores[(size_t) ki] = -1e300;
                            continue;
                        }
                    }
                    const float * kr = k_bh + (size_t) ki * (size_t) head_dim;
                    double dot = 0.0;
                    for (int d = 0; d < head_dim; ++d) {
                        dot += (double) qr[d] * (double) kr[d];
                    }
                    const double s = dot * (double) scale + mv;
                    scores[(size_t) ki] = s;
                    if (s > m_i) { m_i = s; }
                }

                std::fill(acc.begin(), acc.end(), 0.0);
                double l_i = 0.0;
                for (int ki = 0; ki < seq_kv; ++ki) {
                    if (scores[(size_t) ki] <= -1e200) { continue; }
                    const double p = std::exp(scores[(size_t) ki] - m_i);
                    l_i += p;
                    const float * vr = v_bh + (size_t) ki * (size_t) head_dim;
                    for (int d = 0; d < head_dim; ++d) {
                        acc[(size_t) d] += p * (double) vr[d];
                    }
                }
                const double inv_l = (l_i > 0.0) ? (1.0 / l_i) : 0.0;
                float * orow = o_bh + (size_t) qi * (size_t) head_dim;
                for (int d = 0; d < head_dim; ++d) {
                    orow[d] = (float) (acc[(size_t) d] * inv_l);
                }
            }
        }
    }
    return true;
}

bool ltx2_gpu_sparse_attention(const float * q,
                               const float * k,
                               const float * v,
                               const float * attn_mask,
                               const uint8_t * block_mask,
                               float       * out,
                               int batch, int n_heads, int seq_q, int seq_kv, int head_dim,
                               float scale,
                               const struct ltx2_sparse_3d_config & cfg) {
    if (!q || !k || !v || !out || batch <= 0 || n_heads <= 0 ||
        seq_q <= 0 || seq_kv <= 0 || head_dim <= 0) {
        return false;
    }

    if (cfg.mode == LTX2_ATTN_DENSE_REF) {
        const bool ok = ltx2_dense_attention_ref(q, k, v, attn_mask, out,
                                                 batch, n_heads, seq_q, seq_kv, head_dim, scale);
        if (ok) {
            std::lock_guard<std::mutex> lk(g_ltx2_attn_telem_mtx);
            g_ltx2_attn_telem.naive_fallbacks++;
        }
        return ok;
    }

    const int spatial = std::max(1, cfg.height) * std::max(1, cfg.width);
    const int n_guard_tokens = std::max(0, cfg.n_guard_frames) * spatial;
    const int bq = cfg.block_q  > 0 ? cfg.block_q  : 16;
    const int bk = cfg.block_kv > 0 ? cfg.block_kv : 16;

    // Auto-build 3D spatio-temporal Light Forcing block mask if caller omitted one
    std::vector<uint8_t> auto_bmask;
    const uint8_t * active_bmask = block_mask;
    if (!active_bmask) {
        if (!ltx2_build_3d_block_mask(q, k, seq_q, seq_kv, head_dim, cfg, auto_bmask)) {
            return false;
        }
        active_bmask = auto_bmask.data();
    }

    uint64_t blk_eval  = 0;
    uint64_t blk_total = 0;
    bool ok = false;
    bool dispatched_on_gpu = false;

    const int n_qb = (seq_q  + bq - 1) / bq;
    const int n_kb = (seq_kv + bk - 1) / bk;

    // 1. Genuine CUDA GPU dispatch via ggml_backend_reg_get_proc_address (plugin/shared-lib safe,
    //    zero CUDA SDK header or libcudart dependency in libllama-ltx2).
    if (cfg.backend == LTX2_ATTN_BACKEND_CUDA && cfg.mode == LTX2_ATTN_SAGE3_FP4_SPARSE && head_dim <= 256) {
        using sage3_host_fn_t = int (*)(const ggml_sageattn3_fp4_params *);
        ggml_backend_reg_t cuda_reg = ggml_backend_reg_by_name("CUDA");
        sage3_host_fn_t sage3_fn = cuda_reg
            ? reinterpret_cast<sage3_host_fn_t>(ggml_backend_reg_get_proc_address(cuda_reg, "ggml_cuda_sageattn3_fp4_sparse_host"))
            : nullptr;
        if (sage3_fn != nullptr) {
            ggml_sageattn3_fp4_params sp = {};
            sp.q              = q;
            sp.k              = k;
            sp.v              = v;
            sp.attn_mask      = attn_mask;
            sp.block_mask     = active_bmask;
            sp.out            = out;
            sp.batch          = batch;
            sp.n_heads        = n_heads;
            sp.seq_q          = seq_q;
            sp.seq_kv         = seq_kv;
            sp.head_dim       = head_dim;
            sp.block_q        = bq;
            sp.block_kv       = bk;
            sp.n_guard_tokens = n_guard_tokens;
            sp.scale          = scale;
            sp.stream         = nullptr;
            if (sage3_fn(&sp) == 0) {
                ok = true;
                dispatched_on_gpu = true;
                blk_total = (uint64_t) batch * (uint64_t) n_heads * (uint64_t) n_qb * (uint64_t) n_kb;
                uint64_t per_bh_eval = 0;
                for (int qb = 0; qb < n_qb; ++qb) {
                    for (int kb = 0; kb < n_kb; ++kb) {
                        const bool guard = (kb * bk < n_guard_tokens);
                        if (guard || !active_bmask || active_bmask[(size_t) qb * (size_t) n_kb + (size_t) kb] != 0u) {
                            per_bh_eval++;
                        }
                    }
                }
                blk_eval = (uint64_t) batch * (uint64_t) n_heads * per_bh_eval;
            }
        }
    }

    // 2. Host fused masked-sparse / FP4 / INT8 execution when no live GPU kernel ran.
    //    Honest telemetry: counts under host_fallbacks (NEVER fakes fast_dispatches!),
    //    while keeping naive_fallbacks == 0 because the fused masked-sparse path runs directly.
    if (!dispatched_on_gpu) {
        if (cfg.mode == LTX2_ATTN_SPARSE_3D && (cfg.use_int8_qk ||
            cfg.backend == LTX2_ATTN_BACKEND_KILN || cfg.backend == LTX2_ATTN_BACKEND_METAL)) {
            ok = ggml_kiln::ltx2_kiln_int8_qk_sparse_attn(
                q, k, v, attn_mask, active_bmask, out,
                batch, n_heads, seq_q, seq_kv, head_dim,
                bq, bk, n_guard_tokens, scale,
                &blk_eval, &blk_total);
        } else {
            const bool use_fp4 = (cfg.mode == LTX2_ATTN_SAGE3_FP4_SPARSE) && cfg.use_fp4_qk;
            ok = ltx2_fused_sparse_online_softmax_host(
                q, k, v, attn_mask, active_bmask, out,
                batch, n_heads, seq_q, seq_kv, head_dim,
                bq, bk, n_guard_tokens, scale,
                use_fp4, &blk_eval, &blk_total);
        }
    }

    if (ok) {
        std::lock_guard<std::mutex> lk(g_ltx2_attn_telem_mtx);
        if (dispatched_on_gpu) {
            g_ltx2_attn_telem.fast_dispatches++;
            if (attn_mask != nullptr) {
                g_ltx2_attn_telem.masked_fast_dispatches++;
            }
        } else {
            g_ltx2_attn_telem.host_fallbacks++;
            if (attn_mask != nullptr) {
                g_ltx2_attn_telem.masked_host_fallbacks++;
            }
        }
        g_ltx2_attn_telem.blocks_evaluated += blk_eval;
        g_ltx2_attn_telem.blocks_total     += blk_total;
    }
    return ok;
}
