// Shared GPU offload plumbing for the four LTX-2.5 stages.
//
// WHY THIS FILE EXISTS. Commit 72a61ccd9 moved the DiT forward onto a
// ggml_backend_sched over {GPU, CPU} with its weights migrated once into device
// buffers. The other three stages -- the Gemma-4 text tower, the conv video VAE
// decode and the audio chain -- each kept a hardcoded ggml_backend_cpu_init().
// On a machine with far more VRAM than system RAM (the fleet's RTX PRO 6000 has
// 96 GiB against 60 GiB of host memory) that split is not a missed speedup, it
// is the reason a long render dies: the 26 GB bf16 encoder and the video VAE's
// working set both land in the 60 GiB.
//
// Rather than paste the DiT's machinery three more times, the machinery moved
// here and the DiT calls it too. Nothing about the DiT's behaviour changes.
//
// PORTABILITY IS THE POINT. ltx2_pick_device() is the single device choice for
// every stage: CUDA on the Blackwell box, Vulkan on the worker hosts (where
// memory is unified and this whole exercise is a near-no-op), CPU everywhere
// else and whenever anything fails. Every entry point below degrades to the
// old CPU path rather than failing the render.

#pragma once

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <utility>
#include <vector>

// One host-side graph leaf that had to be moved onto the device. `host` is the
// original pointer; restoring it puts caller-owned tensors back exactly as they
// arrived.
struct ltx2_staged {
    struct ggml_tensor * t    = nullptr;
    void *               host = nullptr;
};

// Per-stage accelerator state. Default-constructed means "not tried yet"; a
// stage that has tried and failed keeps gpu == nullptr and every later call is
// a cheap no-op that routes to the CPU.
struct ltx2_gpu_state {
    ggml_backend_t gpu = nullptr;
    ggml_backend_t cpu = nullptr;
    std::vector<ggml_backend_buffer_t> bufs;   // device buffers holding the weights
    bool   tried  = false;
    size_t wbytes = 0;
};

// LLAMA_LTX2_DEVICE picks a device by ggml name ("Vulkan0", "CUDA0", ...);
// "CPU"/"none" forces the CPU-only path. With nothing set the choice is
// automatic: the first GPU/IGPU device, preferring Vulkan over the others
// because that is what this box's gfx1151 measures fastest on for inference.
ggml_backend_dev_t ltx2_pick_device(void);

// Move every data-backed tensor of `c` into device buffers of `buft`, in
// CHUNKS. The chunking is ours rather than
// ggml_backend_alloc_ctx_tensors_from_buft's because that function trusts the
// buffer type's get_max_size, and this box's Vulkan driver reports a maximum it
// will not actually honour -- a single 15.7 GiB request comes back
// ErrorOutOfDeviceMemory. 1 GiB pieces are accepted; LLAMA_LTX2_CHUNK_MB
// exists so that is tunable without a rebuild.
//
// The host copies stay owned by the ggml context and are freed with it -- only
// ->data/->buffer move.
bool ltx2_ctx_to_buft(struct ggml_context * c,
                      ggml_backend_buffer_type_t buft,
                      std::vector<ggml_backend_buffer_t> & out,
                      size_t * total_bytes);

// Place host-resident graph leaves into one device buffer. Everything already
// on a buffer -- notably migrated weights -- is skipped. Returns the buffer, or
// null when there was nothing to stage or the allocation failed.
ggml_backend_buffer_t ltx2_stage_tensors(const std::vector<struct ggml_tensor *> & ts,
                                         ggml_backend_buffer_type_t buft,
                                         std::vector<ltx2_staged> & out);

void ltx2_restore_staged(std::vector<ltx2_staged> & v);

// Idempotent. Selects a device, migrates `ctx_w` onto it and brings up the CPU
// backend that ggml_backend_sched falls back to. Returns true when `g.gpu` is
// usable AFTER the call. `label` names the stage in the one log line emitted on
// success ("DiT", "text encoder", "video VAE", "audio chain").
//
// `ctx_w` may be null for a stage with no weights to migrate; the backends
// still come up.
// `key` is the stage's short name -- "dit", "encoder", "vae", "audio" -- and is
// what LLAMA_LTX2_CPU_STAGES matches against; `label` is the human phrase
// used in the one log line. See ltx2_gpu_stage_on_cpu.
bool ltx2_gpu_prepare(struct ltx2_gpu_state & g,
                      struct ggml_context * ctx_w,
                      int n_threads,
                      const char * key,
                      const char * label);

// LLAMA_LTX2_CPU_STAGES is a comma-separated list of stage keys to KEEP on
// the CPU: "encoder,vae,audio" reproduces exactly the pre-offload behaviour
// (DiT on the device, everything else host-side), which is what makes the
// before/after measurable on one host without redeploying an older build. Empty
// or unset means every stage goes to the device. `LLAMA_LTX2_DEVICE=CPU`
// still overrides everything.
bool ltx2_gpu_stage_on_cpu(const char * key);

// How many ltx2_gpu_run calls have returned false in this process -- injected by
// LLAMA_LTX2_FAULT_RUN or genuine. Exists so a test can prove that a
// correct result came out of the CPU retry rather than out of the device.
int ltx2_gpu_run_failures(void);

// As ltx2_gpu_prepare, but the weights are STREAMED OUT OF THE FILE rather than
// migrated from a host copy.
//
// WHY THIS EXISTS AND WHEN TO USE IT. ltx2_gpu_prepare's input is a ggml_context
// loaded with gguf no_alloc=false, i.e. the whole file is already in one host
// malloc; the migration then holds host AND device copies at once. For the DiT
// (15.7 GiB Q4_K) that peak fits. For the bf16 Gemma tower it does not: 26 GiB
// host + 26 GiB device is 52 GiB on a box with 60 GiB of system RAM, which is
// the OOM this whole change exists to avoid. So the caller opens the encoder
// GGUF with no_alloc=TRUE -- tensor structs, no bytes -- and this reads each
// tensor's bytes from the file in bounded pieces straight into the device
// buffer. Peak host cost is the staging window, not the model.
//
// `ctx` must be the no_alloc context from `gguf`, and `path` the file it was
// opened from. On failure nothing is left allocated and the caller should
// reopen the file host-resident.
bool ltx2_gpu_prepare_streamed(struct ltx2_gpu_state & g,
                               const char * path,
                               struct gguf_context * gguf,
                               struct ggml_context * ctx,
                               int n_threads,
                               const char * key,
                               const char * label);

void ltx2_gpu_free(struct ltx2_gpu_state & g);

// Run `gf` across {gpu, cpu} with ggml_backend_sched, which splits the graph so
// any op the device cannot do falls back to the CPU instead of failing the
// forward.
//
// Host-resident leaves are found by walking the graph (data set, no buffer, not
// a view) and staged automatically -- no caller-maintained list to fall out of
// date. `inputs` are (tensor, host source) pairs written AFTER allocation, for
// the ggml_set_input tensors the graph left unallocated. `outputs` are
// (tensor, host destination) pairs read back BEFORE teardown.
//
// On failure the graph is handed back exactly as unallocated as it was built
// (gallocr treats a non-null ->data as "already allocated", so a CPU retry over
// a half-allocated graph would compute into freed memory) and the caller should
// run its CPU path.
bool ltx2_gpu_run(struct ltx2_gpu_state & g,
                  struct ggml_cgraph * gf,
                  const std::vector<std::pair<struct ggml_tensor *, const void *>> & inputs,
                  const std::vector<std::pair<struct ggml_tensor *, void *>> & outputs,
                  const char * profile_tag = nullptr);

// LLAMA_LTX2_GPU_PROFILE=1 makes any ltx2_gpu_run that was given a
// `profile_tag` print two tables: which backend ggml_backend_sched put each node
// on, and where the time went per op.
//
// WHY IT IS NOT FREE AND SO NOT DEFAULT. ggml_backend_sched's eval callback
// computes and SYNCHRONISES one node at a time, so a profiled graph is serialised
// -- the per-op shares are honest, the total is inflated, and both are printed so
// the inflation is visible rather than assumed away. The stage clock in
// llama-video-diffusion.cpp is the always-on measurement; this is the one
// you switch on when the stage clock has already named the stage.
bool ltx2_gpu_profile_enabled(void);

// The most recent ltx2_gpu_run's node census, always recorded (not gated on the
// profile env). `refused` is how many nodes the DEVICE said it cannot do;
// `off_device` is how many ggml_backend_sched actually placed elsewhere, which
// is the larger number because sched propagates a refusal to its neighbours.
// -1 means no accelerated run has happened yet.
//
// A stage whose graph is entirely device-supported has refused == 0. That is a
// property worth asserting: the video VAE decode failed it for the whole life of
// this project while logging that it was running on Vulkan.
int ltx2_gpu_last_run_nodes(void);
int ltx2_gpu_last_run_refused(void);
int ltx2_gpu_last_run_off_device(void);

// The same census, CUMULATIVE over every accelerated run since the last reset.
// The per-run numbers cannot express "no LTX-2.5 stage fell back over a whole
// render", which is the property that matters and that was false for this
// project's entire history. A stage deliberately kept host-side
// (LLAMA_LTX2_CPU_STAGES, or the audio chain on CUDA) never reaches
// ltx2_gpu_run at all, so it is excluded by construction rather than by an
// exception list that could drift.
// Would the audio chain reach the accelerator here? True whenever a GPU device
// is selected and the audio stage is not explicitly pinned host-side via
// LLAMA_LTX2_CPU_STAGES=audio, LLAMA_LTX2_AUDIO_CPU=1, or
// LLAMA_LTX2_AUDIO_ON_GPU=0.
bool ltx2_audio_would_use_gpu(void);

// Resolve the effective block-sparse top-K ratio when TaylorSeer forecasting
// and GPU sparse attention are stacked on short distilled schedules
// (n_steps <= 12). Preserves `base_topk` unchanged when TaylorSeer is OFF or
// on full schedules, keeps the final refinement step (N-1) 100% dense (using
// fast F16 KV FlashAttention), and raises intermediate Taylor anchor steps to
// at least 0.72 so sparse approximation error does not corrupt extrapolated
// derivatives.
float ltx2_stacked_taylor_sparse_topk(float base_topk,
                                      int   taylor_profile,
                                      int   step,
                                      int   n_steps,
                                      float sigma);

// Fold one scheduled graph into the census above, and print any refusals.
//
// ltx2_gpu_run calls this for the three stages that go through it. The DiT and
// the connectors drive ggml_backend_sched themselves and call it directly --
// without that the census covered at most three fifths of the render while
// test_ltx2_no_stage_falls_back claimed to assert a whole-pipeline property.
//
// Call it after ggml_backend_sched_alloc_graph and before compute: the backend
// assignment only exists after alloc, and a refusal the render will pay for
// should be named even if the compute then fails. `tag` names the stage in the
// per-tag totals; nullptr counts as "(untagged)".
void ltx2_gpu_census_graph(ggml_backend_sched_t sched,
                           struct ggml_cgraph * gf,
                           ggml_backend_t       gpu,
                           const char *         tag);

int  ltx2_gpu_refused_total(void);
int  ltx2_gpu_off_device_total(void);
int  ltx2_gpu_accel_runs(void);
void ltx2_gpu_census_reset(void);
void ltx2_gpu_census_report(void);

// ---------------------------------------------------------------------------
// Cross-Platform LTX-2.5 3D Block-Sparse & SageAttention3 FP4 Dispatch
//
// Dispatches fused Light Forcing / Sparse VideoGen2 3D block-sparse attention
// and SageAttention3 microscaled FP4 (E2M1 + per-16 FP8 E4M3FN) directly from
// llama-ltx2-gpu.cpp without touching ggml-kiln.cpp or ggml-cuda.cu.
//
// Zero Silent Fallback Rule:
//   Guard-frame and conditioning additive attention masks (`attn_mask`) ALWAYS
//   route through the fused masked-sparse/FP4 path; `naive_fallbacks` remains
//   strictly 0 whenever fast sparse/FP4 mode is active.
// ---------------------------------------------------------------------------

enum ltx2_attn_mode {
    LTX2_ATTN_DENSE_REF        = 0,  // reference FP32 dense attention
    LTX2_ATTN_SPARSE_3D        = 1,  // Light Forcing / Sparse VideoGen2 3D block-sparse (+ optional INT8 QK)
    LTX2_ATTN_SAGE3_FP4_SPARSE = 2,  // SageAttention3 microscaled FP4 + 3D block-sparse
};

enum ltx2_attn_backend {
    LTX2_ATTN_BACKEND_CPU    = 0,
    LTX2_ATTN_BACKEND_CUDA   = 1,    // Blackwell sm_120 / DGX Spark sm_121
    LTX2_ATTN_BACKEND_KILN = 2,    // Strix Halo gfx1151 KILN0
    LTX2_ATTN_BACKEND_METAL  = 3,    // Apple M5 Pro Metal 4
};

struct ltx2_sparse_3d_config {
    enum ltx2_attn_mode    mode            = LTX2_ATTN_SAGE3_FP4_SPARSE;
    enum ltx2_attn_backend backend         = LTX2_ATTN_BACKEND_CPU;
    int   n_frames        = 1;     // T (latent frames)
    int   height          = 1;     // H (latent height)
    int   width           = 1;     // W (latent width)
    int   block_q         = 16;    // query block size
    int   block_kv        = 16;    // key/value block size
    int   temporal_window = 1;     // Light Forcing local temporal frame window
    float topk_ratio      = 1.0f;  // Sparse VideoGen2 top-k block keep ratio in (0, 1]
    int   n_guard_frames  = 1;     // Leading guard/conditioning frames NEVER pruned
    bool  use_fp4_qk      = true;  // Microscaled FP4 (E2M1 + per-16 E4M3FN) Q/K
    bool  use_int8_qk     = false; // Symmetric per-token INT8 Q/K (KILN / Metal 4)
};

struct ltx2_attn_telemetry {
    uint64_t fast_dispatches        = 0; // Genuine GPU kernel dispatches (CUDA/KILN/Metal)
    uint64_t masked_fast_dispatches = 0; // Genuine GPU masked-sparse/FP4 kernel dispatches
    uint64_t host_fallbacks         = 0; // CPU/host fused sparse/FP4/INT8 dispatches (honest telemetry)
    uint64_t masked_host_fallbacks  = 0; // CPU/host masked fused sparse/FP4/INT8 dispatches
    uint64_t naive_fallbacks        = 0; // Unfused naive dense reference fallbacks
    uint64_t blocks_evaluated       = 0;
    uint64_t blocks_total           = 0;
};

void ltx2_attn_telemetry_reset(void);
struct ltx2_attn_telemetry ltx2_attn_telemetry_get(void);

// Auto-select the preferred LTX-2.5 attention backend for the active ggml device.
enum ltx2_attn_backend ltx2_pick_attn_backend(ggml_backend_dev_t dev);

// Build Light Forcing / Sparse VideoGen2 chunk-aware 3D spatio-temporal block mask
// [n_q_blocks * n_kv_blocks] (1 = active, 0 = skipped). Leading `n_guard_frames`
// and local `temporal_window` blocks are always active; remaining blocks are ranked
// by pooled centroid Q-K similarity and kept according to `topk_ratio`.
bool ltx2_build_3d_block_mask(const float * q,
                              const float * k,
                              int seq_q,
                              int seq_kv,
                              int head_dim,
                              const struct ltx2_sparse_3d_config & cfg,
                              std::vector<uint8_t> & block_mask_out);

// Exact FP32 dense reference attention (for numerical parity validation).
// Layout: [batch, n_heads, seq, head_dim] contiguous FP32; optional attn_mask [seq_q, seq_kv].
bool ltx2_dense_attention_ref(const float * q,
                              const float * k,
                              const float * v,
                              const float * attn_mask,
                              float       * out,
                              int batch, int n_heads, int seq_q, int seq_kv, int head_dim,
                              float scale);

// Fused Cross-Platform Light Forcing 3D Block-Sparse / SageAttention3 FP4 Attention.
// Routes masked (`attn_mask != nullptr`) calls directly through the fused masked-sparse/FP4
// path with zero silent fallback (`naive_fallbacks == 0`).
bool ltx2_gpu_sparse_attention(const float * q,
                               const float * k,
                               const float * v,
                               const float * attn_mask,
                               const uint8_t * block_mask,
                               float       * out,
                               int batch, int n_heads, int seq_q, int seq_kv, int head_dim,
                               float scale,
                               const struct ltx2_sparse_3d_config & cfg);
