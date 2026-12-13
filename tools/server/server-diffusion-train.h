#pragma once

#include "server-http.h"
#include "server-training.h"   // training_sse_queue -- reused verbatim, not re-invented

#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

//
// Diffusion training batches (Task 4 of the Krea-2 LoRA training plan).
//
// A "batch" is a named, on-disk collection of (image, caption, references[])
// items that a later training job (Task 6) consumes. Items are appended
// across as many requests as the caller needs -- uploading is not one big
// request. Batches survive a server restart: the store loads every
// `<models_dir>/training/batches/<id>/manifest.jsonl` on construction.
//
// This file implements ONLY the batch resource (create/append/get/list/
// delete). Job plumbing (Task 6) will add a `post_jobs` handler elsewhere and
// call into `diffusion_train_store` to read batch items; the `jobs` set on
// `diffusion_train_batch` and the refusal check in `remove()` are the hooks
// left for that task.
//

// One item inside a training batch: the decoded image (persisted as a PNG
// file beside the manifest), its caption, any reference images (also
// persisted as PNGs), and the dimensions + hash recorded at append time.
struct diffusion_train_item {
    std::string file;                    // filename under items/, e.g. "0.png"
    std::string caption;
    std::vector<std::string> references; // filenames under items/, e.g. "0_ref0.png"
    int width  = 0;
    int height = 0;
    std::string sha256;                  // of the decoded image file bytes
};

// A named batch: its defaults (used by a job unless overridden), its items,
// and the set of training job ids that have consumed it (empty until Task 6).
struct diffusion_train_batch {
    std::string id;
    std::string name;
    int64_t created = 0; // unix seconds
    int resolution_default = 512;
    float caption_dropout_default = 0.1f;
    std::vector<diffusion_train_item> items;
    std::set<std::string> jobs;
};

// On-disk store rooted at `<models_dir>/training/batches/`. Thread-safe: all
// public methods take an internal mutex.
struct diffusion_train_store {
    explicit diffusion_train_store(std::string models_dir);

    // Create a new batch directory + empty manifest. Returns the new id.
    std::string create(const std::string & name, int resolution, float dropout);

    // Validate and append `items` (a JSON array of {image, caption,
    // references?}) to batch `id`. On success, writes the decoded images and
    // manifest lines, returns the batch's total item count, and appends any
    // non-fatal notices (e.g. an overlong caption) to `warnings` (one string
    // per affected item, indexed within THIS call's `items` array).
    // On the first hard validation failure, nothing is written, `err` is set
    // naming the problem and the item index, and -1 is returned.
    int append(const std::string & id, const nlohmann::ordered_json & items,
               std::string & err, std::vector<std::string> & warnings);

    // Look up a batch by id. Returns false (out untouched) if not found.
    bool get(const std::string & id, diffusion_train_batch & out) const;

    // All batches, most-recently-created first.
    std::vector<diffusion_train_batch> list() const;

    // Delete a batch's directory and forget it. Refuses (returns false, `err`
    // set) if any job id is recorded against it, or if the id is unknown.
    bool remove(const std::string & id, std::string & err);

    // Record / forget a training job id against a batch. This is the hook
    // `remove()` checks: a batch a job is CURRENTLY reading cannot be deleted.
    // The job id is dropped again when the job reaches a terminal state, so a
    // finished run does not pin the batch forever. Persisted in batch.json.
    bool add_job(const std::string & batch_id, const std::string & job_id);
    void remove_job(const std::string & batch_id, const std::string & job_id);

    // Absolute path to item `i`'s image file inside `batch`.
    std::string item_path(const diffusion_train_batch & batch, size_t i) const;

    // TOKEN-AWARE CAPTION WARNING (Task 7 review, routed here).
    //
    // `append()` warns about an overlong caption. Characters are the wrong
    // unit: what the encoder actually enforces is a TOKEN budget, and the two
    // disagree by an order of magnitude between languages and scripts, so a
    // fixed character threshold both misses captions that will be truncated
    // and cries wolf over ones that will not.
    //
    // The counter is injected because the store is constructed before any
    // model is, and a server with nothing resident has no tokenizer to ask.
    // It must return false when it cannot answer (no model, no vocab, a
    // tokenizer failure), in which case `append()` falls back to the character
    // heuristic and says so in the warning text. `budget` is the encoder's
    // own cap on the caption's tokens.
    //
    // LOCK ORDER: the store's mutex is held while the counter runs, so the
    // counter must never block. The installed one takes the resident
    // pipeline's lock with try_lock and answers false when it cannot have it
    // (a render or a preprocessing pass holds it for minutes), which is the
    // same "cannot answer" the character fallback already handles.
    using token_counter_t = std::function<bool(const std::string & caption,
                                               int & tokens, int & budget)>;
    void set_token_counter(token_counter_t fn);

private:
    std::string models_dir_;
    std::string root_() const; // <models_dir>/training/batches
    std::string batch_dir_(const std::string & id) const;

    mutable std::mutex mtx_;
    std::vector<diffusion_train_batch> batches_; // insertion order == creation order
    token_counter_t token_counter_;              // see set_token_counter()

    void load_from_disk_();
    diffusion_train_batch * find_(const std::string & id);
    const diffusion_train_batch * find_(const std::string & id) const;
    void write_meta_(const diffusion_train_batch & b) const;
    void append_manifest_line_(const diffusion_train_batch & b, const diffusion_train_item & item) const;
};

// ── Preprocessing (Task 5) ───────────────────────────────────────────────
//
// A training job's caches are built ONCE, before the first step, into
// `<models_dir>/training/jobs/<job id>/`:
//
//   plan.json          {cache_mode, resolution, seed, text_dim, encode_model,
//                       encode_model_sha256, items[]}
//   latents/<i>.bin    F32, 16 * (res/8) * (res/8) floats, [W, H, C] W fastest
//   text/<i>.<ext>     F32, text_dim * rows floats, text_dim fastest
//   text/<i>.rows      the decimal row count of text/<i>.<ext>, one line
//   text/empty.<ext>   the stream for the EMPTY prompt (caption dropout
//   text/empty.rows    and CFG-friendly training), same layout
//
// TWO CACHE MODES, and the difference is WHERE FUSION HAPPENS.
//
//   fused (`.bin`, the default) caches the stream the DiT's text-fusion refiner
//     already produced: `text_dim` is the refiner width (2560 on the shipped
//     checkpoints), which is what llama_dit_train_text_dim() reports. The
//     refiner's weights (`txtfusion.*`) are PER-CHECKPOINT, so this cache only
//     describes the conditioning of the checkpoint that wrote it -- which is
//     why a fused-mode job must train the RESIDENT checkpoint.
//
//   taps (`.taps`) caches the PRE-FUSION 12-layer encoder capture, after the
//     same 34-row system-prefix drop: `text_dim` is the stacked tap width
//     (taps * tap_dim = 12 * 2560 = 30720), and fusion moves INSIDE the
//     training graph, where it runs with the TRAINED checkpoint's own weights.
//     Taps come from the text encoder, which every krea2 checkpoint shares, so
//     this cache is checkpoint-independent and a job may train a checkpoint
//     other than the resident one. Each item also gets
//
//       text/<i>.mask    F32, one float per row (1.0 = valid key)
//
//     which is all-ones today -- the interior-PAD prompt layout is refused in
//     BOTH modes, since the trainer's text mask is a strict suffix mask -- and
//     exists so a consumer reads the mask rather than assuming it.
//
// `text_dim` is read back from the stream in both modes, never assumed.

// Which of the two streams above the caches hold. Serialised into plan.json as
// `cache_mode` and accepted on the job request under the same name.
enum class diffusion_train_cache_mode {
    FUSED = 0,   // "fused": [refiner_dim, rows], post-refiner. Resident checkpoint only.
    TAPS  = 1,   // "taps":  [taps * tap_dim, rows], pre-refiner. Any checkpoint.
};

// v1 incorrectly applied decoder post_quant_conv while encoding Wan/Qwen latents.
// Weight hashes cannot identify that software-dependent representation change.
inline constexpr const char * TRAIN_LATENT_ENCODING = "qwen-vae-mean-v2";
// Geometry lineage is separate from the VAE representation. Older plans keep
// their explicit bucket dimensions; this marker describes newly encoded images.
inline constexpr const char * TRAIN_IMAGE_PREPROCESSING = "bucket-cover-v2";

// Keep this small validation independent of model loading so both rejected
// legacy plans and accepted current plans can be checked without a GPU.
inline bool diffusion_train_validate_latent_encoding(
    const nlohmann::ordered_json & plan, std::string & err
) {
    if (!plan.is_object() || !plan.contains("latent_encoding") ||
        !plan["latent_encoding"].is_string() ||
        plan["latent_encoding"].get<std::string>() != TRAIN_LATENT_ENCODING) {
        err = "latent cache uses an older or unknown VAE encoding; preprocess the original "
              "images again before training (expected " + std::string(TRAIN_LATENT_ENCODING) + ")";
        return false;
    }
    err.clear();
    return true;
}

const char * diffusion_train_cache_mode_name(diffusion_train_cache_mode m);

// Parse a `cache_mode` string. Returns false (leaving `out` untouched) for
// anything that is not exactly "fused" or "taps"; the caller answers 400
// naming the two legal values rather than defaulting silently.
bool diffusion_train_cache_mode_parse(const std::string & s, diffusion_train_cache_mode & out);

// One aspect bucket, mirrored from src/llama-diffusion-internal.h's
// `krea2_train_bucket`. Mirrored rather than included: that header is a src/
// internal, and pulling it into a server header would put every DiT internal on
// the include path of everything that touches training routes. The conversion
// is two ints and happens once, in diffusion_train_preprocess.
struct diffusion_train_bucket { int w = 0; int h = 0; };

// The bucket set a plan.json describes, plus one index per item.
//
// THE LEGACY CASE IS THE REASON THIS EXISTS: a plan.json written before aspect
// bucketing has no "buckets" key and no per-item "bucket". That is not a
// malformed geometry, it describes a SQUARE single-bucket cache -- so it
// resolves to one bucket of `resolution` x
// `resolution` with every item pointing at index 0. Returns false only when the
// plan is missing `resolution` or `items`, or when a recorded bucket index is
// out of range for the recorded set. This helper validates geometry only:
// before consuming cached latents, callers must also validate latent_encoding.
bool diffusion_train_plan_buckets(
    const nlohmann::ordered_json & plan,
    std::vector<diffusion_train_bucket> & buckets,
    std::vector<int> & item_buckets,
    std::string & err);

// What preprocessing produced. Every path is ABSOLUTE; the plan.json copies
// are relative to the job directory.
struct diffusion_train_preprocess_result {
    std::string job_dir;
    std::string plan_path;

    diffusion_train_cache_mode cache_mode = diffusion_train_cache_mode::FUSED;

    int resolution   = 0;
    int latent_elems = 0;   // 16 * (res/8) * (res/8) -- the SQUARE alias only.
                            // Other buckets may be larger or smaller; read
                            // `buckets[item_buckets[i]]` for per-item shape.

    // ASPECT BUCKETS. `buckets` is the resolved set for `resolution` (seven
    // entries when `resolution` is a multiple of128, otherwise the single
    // square bucket -- all legacy dimensions must stay on the /16 grid). `item_buckets` is one index into it per item, in
    // item order. Both are mirrored into plan.json as "buckets" and each
    // item's "bucket".
    //
    // A plan.json written BEFORE aspect bucketing has no "buckets" key at all;
    // diffusion_train_plan_buckets() below resolves that to the single square
    // bucket so an old cache keeps training unchanged.
    std::vector<diffusion_train_bucket> buckets;
    std::vector<int>                    item_buckets;   // item order
    int text_dim     = 0;   // floats per text ROW: refiner width (fused) or taps*tap_dim (taps)
    int text_taps    = 0;   // captured layers, TAPS mode only (12); 0 in fused mode
    int text_tap_dim = 0;   // text_dim / text_taps, TAPS mode only (2560); 0 in fused mode

    std::vector<std::string> latent_files;  // item order
    std::vector<std::string> text_files;    // item order
    std::vector<std::string> mask_files;    // item order, TAPS mode only (empty in fused mode)
    std::vector<int>         text_rows;     // item order
    int                      max_text_rows = 0;  // the padded geometry a job needs

    std::string empty_text_file;
    std::string empty_mask_file;   // TAPS mode only
    int         empty_rows = 0;

    // THE FILE THAT BUILT THE CACHES, which is NOT necessarily the file that
    // will train -- and which file that IS depends on the cache mode. In FUSED
    // mode it is the resident DiT checkpoint, whose refiner produced the stream.
    // In TAPS mode the DiT contributed nothing, so it is the resident pipeline's
    // Qwen3-VL TEXT ENCODER GGUF instead: recording the checkpoint there would
    // assert a provenance the cache does not have.
    //
    // Preprocessing must run on the RESIDENT diffusion context either way (it
    // needs that pipeline's VAE and text encoder), while a job's `base_model`
    // selects what the TRAINER loads -- Turbo resident while training Base is a
    // real combination, supported in TAPS mode (the two share the VAE and the
    // text encoder) and refused in FUSED mode (they do not share the refiner).
    //
    // Naming this `base_model_*` made the adapter's `lora.base_model` KV assert
    // the wrong file; the worker hashes the file it actually trained.
    std::string encode_model;          // filename of the file that encoded
    std::string encode_model_sha256;
};

// Build those caches. `dctx` is the RESIDENT diffusion context, borrowed: it
// must be a loaded Krea-2 pipeline with its VAE and text encoder present (the
// caller answers 400 otherwise -- this returns false with `err` set). The
// caller is responsible for holding whatever lock keeps the context resident
// for the duration.
//
// `merged_lora_path` is the adapter merged into those weights at load
// (`server_diffusion_ctx::lora_path`), or empty. A NON-EMPTY value is REFUSED:
// the resident weights are then not the ones `base_model_path` hashes to, so
// plan.json could not honestly record provenance, and training on top of a
// merged adapter is not a v1 use case. Read it under the same lock as
// `base_model_path` -- the two together are the identity of what is resident.
//
// `cache_mode` selects which text stream is cached (see the layout above). It
// also decides what `encode_model`/`encode_model_sha256` name: the resident
// checkpoint in FUSED mode, the resident text encoder in TAPS mode.
//
// `progress_cb` (optional) is called with (items done, items total) after each
// item's latent+text pair lands.
//
// Returns false with `err` set on the first failure; partial files may be left
// in `job_dir` for inspection.
struct llama_diffusion_ctx;
bool diffusion_train_preprocess(
    const diffusion_train_store & store,
    const diffusion_train_batch & batch,
    struct llama_diffusion_ctx * dctx,
    const std::string & base_model_path,
    const std::string & merged_lora_path,
    const std::string & job_dir,
    int resolution,
    uint32_t seed,
    diffusion_train_cache_mode cache_mode,
    const std::function<void(int, int)> & progress_cb,
    diffusion_train_preprocess_result & out,
    std::string & err);

// SHA-256 of a file's bytes, streamed. Exposed because plan.json records the
// base model's hash and a job may want to check it without re-preprocessing.
// SHA-256 of uploaded file bytes, before any media decoding.
std::string diffusion_train_bytes_sha256(const std::string & bytes);
bool diffusion_train_file_sha256(const std::string & path, std::string & out_hex, std::string & err);

// ── Training jobs (Task 6) ───────────────────────────────────────────────

enum class diffusion_train_job_status {
    PENDING,        // accepted, worker not yet in the preprocess phase
    PREPROCESSING,  // building the latent + fused-text caches (holds the model lock)
    TRAINING,       // stepping the optimizer
    COMPLETED,
    FAILED,
    CANCELLED,
};

const char * diffusion_train_status_to_string(diffusion_train_job_status s);

// Everything a job records. Mirrors `training_job` (server-training.h:272):
// atomics for what the worker writes and HTTP threads read, one mutex for the
// strings/vectors, and one shared `training_sse_queue` for the event stream.
struct diffusion_train_job {
    std::string id;
    std::string batch_id;
    std::string base_model;    // ABSOLUTE path to the base GGUF the trainer loads
    std::string output_name;   // <models_dir>/gen/loras/<output_name>.gguf
    nlohmann::ordered_json config;   // the validated request body, echoed back

    int64_t created = 0;

    std::atomic<int> status{(int) diffusion_train_job_status::PENDING};
    std::atomic<int64_t> started_at{0};
    std::atomic<int64_t> training_started_at{0};   // when stepping began (eta base)
    std::atomic<int64_t> finished_at{0};

    std::atomic<int>   step{0};
    std::atomic<int>   total_steps{0};
    std::atomic<int>   epoch{0};
    std::atomic<int>   total_epochs{0};
    std::atomic<float> last_loss{0.0f};
    std::atomic<float> last_lr{0.0f};
    std::atomic<int>   preprocess_done{0};
    std::atomic<int>   preprocess_total{0};

    // WHAT ACTUALLY RAN, filled once the trainer is up. `config.scope` is what
    // was ASKED for; these two are what the trainer reports back, and they are
    // the pair that makes a scope claim checkable: "full" is 264 pairs on a
    // CUDA backend, "official" is 226. A job that says scope "full" with 226
    // pairs, or with a CPU backend, is a bug -- not something to read past.
    std::atomic<int>   lora_pairs{0};

    // WHAT THE WORKER'S MEMORY GATE COMPUTED, published on the job so the
    // arithmetic is observable on a job that STARTED, not only in the message
    // of one that was refused. `gate_refiner_bytes` is non-zero exactly when
    // the text-fusion refiner was charged for -- i.e. in cache_mode "taps",
    // whatever the scope -- which is the one thing a reader cannot otherwise
    // check. Zero until the gate has run.
    std::atomic<int64_t> gate_modelled_bytes{0};   // estimator + refiner, no margin
    std::atomic<int64_t> gate_refiner_bytes{0};    // the refiner part of that
    std::atomic<int64_t> gate_text_side_bytes{0};  // scope "full"'s 38 text-side pairs
    std::atomic<int64_t> gate_need_bytes{0};       // modelled * margin + base weights
    // WHICH ASPECT BUCKET WAS CHARGED, and what the cheapest bucket would have
    // cost. Aspect bucketing gave one job several graph shapes; the gate is
    // sized on the largest by image tokens, and these two fields are what makes
    // that claim checkable from outside -- `gate_modelled_bytes` alone cannot
    // distinguish "charged the largest bucket" from "charged a constant".
    // `gate_modelled_min_bucket_bytes` is NEVER charged; it is published only
    // as the comparison. Both are zero until a gate has run.
    std::atomic<int>     gate_bucket_w{0};
    std::atomic<int>     gate_bucket_h{0};
    std::atomic<int64_t> gate_modelled_min_bucket_bytes{0};
    // Guarded by state_mtx (below): the ggml backend name, e.g. "CUDA0"/"CPU".

    // Guarded by state_mtx.
    mutable std::mutex       state_mtx;
    std::string              error;
    std::vector<std::string> checkpoints;   // absolute paths, in write order
    std::string              output_path;   // the final GGUF, once written
    std::string              job_dir;
    std::string              training_backend;   // see lora_pairs above
    // Latest successful step, kept independently of the bounded SSE replay.
    nlohmann::ordered_json   telemetry = nullptr;

    std::shared_ptr<training_sse_queue> sse;
    std::atomic<int64_t> event_seq{0};
    int64_t next_event_seq() { return event_seq.fetch_add(1); }

    std::atomic<bool> cancel{false};

    // TRUE for a job with no worker thread behind it: the startup test hook
    // (LLAMA_TEST_FAKE_TRAINING_JOB). Cancel is COOPERATIVE -- it sets a
    // flag the worker notices and answers by finishing the job, which is what
    // releases the exclusivity latch. With no worker, nothing ever noticed, so
    // the latch stayed held and every /v1/images/* request answered 503 for the
    // life of the process. The cancel handler finishes such a job itself.
    // Set once at construction and never mutated, so it needs no lock.
    bool no_worker = false;

    diffusion_train_job_status get_status() const {
        return (diffusion_train_job_status) status.load();
    }
};

// The id of the training job that currently holds the GPU, or "" when none.
//
// This is a PROCESS-WIDE latch rather than a member, because the reader is
// `/v1/images/*` in server-diffusion.cpp, which has no handle on the training
// routes and should not grow one just to ask this question. Exactly one job may
// hold it at a time; that is the exclusivity rule.
std::string diffusion_train_active_job();
// Shared admission for external video trainers. Release only the owning job.
std::string diffusion_train_try_claim_job(const std::string & id);
void diffusion_train_release_job(const std::string & id);

// HTTP route handlers for the batch endpoints. Registered in server.cpp the
// same way `server_diffusion_routes` is.
struct server_diffusion_routes;
struct server_diffusion_train_routes {
    explicit server_diffusion_train_routes(const std::string & models_dir);
    ~server_diffusion_train_routes();

    // POST   /v1/diffusion/training/batches
    server_http_context::handler_t post_batches;
    // POST   /v1/diffusion/training/batches/:id/items
    server_http_context::handler_t post_batch_items;
    // GET    /v1/diffusion/training/batches/:id
    server_http_context::handler_t get_batch;
    // GET    /v1/diffusion/training/batches
    server_http_context::handler_t get_batches;
    // DELETE /v1/diffusion/training/batches/:id
    server_http_context::handler_t delete_batch;

    // GET /v1/diffusion/training/recipes and /recipes/:model
    // Read-only model-specific LoRA procedures for automated clients.
    server_http_context::handler_t get_recipes;

    // POST /v1/diffusion/training/jobs
    //
    // Two forms. `"dry_run": true` runs preprocessing against the resident
    // model and answers 200 with the cache manifest -- the only way to inspect
    // the caches without paying for a training run. Anything else validates the
    // whole body, claims the GPU, starts the worker and answers 202 {id,
    // status:"pending"}.
    server_http_context::handler_t post_jobs;

    // GET  /v1/diffusion/training/jobs
    server_http_context::handler_t get_jobs;
    // GET  /v1/diffusion/training/jobs/:id
    server_http_context::handler_t get_job;
    // GET  /v1/diffusion/training/jobs/:id/events   (SSE, `?seq=` resume, [DONE])
    server_http_context::handler_t get_job_events;
    // POST /v1/diffusion/training/jobs/:id/cancel
    server_http_context::handler_t post_job_cancel;
    // DELETE /v1/diffusion/training/jobs/:id
    //
    // Forgets a TERMINAL job: its row, its state.json and its job directory
    // (the latent/text caches, which are the bulk of the bytes), and the pin it
    // holds on its batch. A running job is refused with 409 -- cancel it first.
    // Adapters are NOT deleted: they live in <models_dir>/gen/loras, are
    // registered models, and outliving the job that made them is the point.
    server_http_context::handler_t delete_job;

    // Borrow the server's resident diffusion context. Preprocessing needs the
    // loaded Krea-2 VAE + text encoder, and these routes are constructed before
    // the diffusion routes are wired up, so it is injected rather than owned.
    void set_diffusion_ctx(struct server_diffusion_ctx * ctx);

    // Borrow the image routes, ONLY so a finished adapter can be handed to
    // `add_model()` and appear in GET /v1/diffusion/models without a rescan.
    void set_diffusion_routes(struct server_diffusion_routes * r) { diffusion_routes = r; }

private:
    diffusion_train_store store;
    std::string models_dir_;
    struct server_diffusion_ctx    * diffusion_ctx    = nullptr;
    struct server_diffusion_routes * diffusion_routes = nullptr;

    // The vocab used to warn about overlong captions in TOKENS, loaded lazily
    // (vocab only, no weights) from the resident Krea-2 pipeline's text-encoder
    // GGUF and cached until that file changes. Guarded by tok_mtx_, and NO
    // other lock is taken while tok_mtx_ is held -- the pipeline lock is
    // released before it is acquired -- so it can never be half of a cycle.
    mutable std::mutex     tok_mtx_;
    struct llama_model * tok_model_ = nullptr;
    std::string               tok_path_;
    int                       tok_budget_ = 0;   // caption tokens the encoder keeps
    bool caption_token_count_(const std::string & caption, int & tokens, int & budget);

    mutable std::mutex jobs_mtx_;
    std::vector<std::shared_ptr<diffusion_train_job>> jobs_;   // creation order
    std::thread worker_;                                       // at most one, joined in the dtor

    std::shared_ptr<diffusion_train_job> find_job_(const std::string & id) const;

    // The real (non-dry-run) POST /v1/diffusion/training/jobs path: validate
    // every field, claim exclusivity, spawn the worker. `body` has already been
    // parsed and `batch_id` pulled out of it.
    server_http_res_ptr start_job_(const nlohmann::ordered_json & body,
                                   const std::string & batch_id);

    // The worker thread entry point: an exception barrier around run_job_body_,
    // because an exception escaping a bare std::thread is std::terminate and
    // would take the whole server down instead of failing one job.
    void run_job_(const std::shared_ptr<diffusion_train_job> & job);
    // The actual work: preprocess -> train -> checkpoint -> final GGUF.
    void run_job_body_(const std::shared_ptr<diffusion_train_job> & job);

    // Persist / restore <models_dir>/training/jobs/<id>/state.json. The restart
    // sweep rewrites any state.json still claiming to be running as
    // `failed: server restarted` and keeps its checkpoint list.
    void write_state_(const diffusion_train_job & job) const;
    void load_jobs_from_disk_();

    void push_event_(diffusion_train_job & job, const nlohmann::ordered_json & ev,
                     bool backlog = true);

    // CHECKPOINT PRUNING. Keeps the newest `keep` entries of `job->checkpoints`
    // and deletes the files of the ones that fall out, oldest first. `keep <= 0`
    // keeps every checkpoint (the caller asked for the whole history).
    //
    // The measured reason: at rank 32 one checkpoint is 431 MB, so a
    // 150-epoch job checkpointing every epoch writes ~64 GB. The newest file is
    // never a candidate, and neither is the job's final adapter, which is not
    // in this list.
    void prune_checkpoints_(const std::shared_ptr<diffusion_train_job> & job, int keep);
    void finish_job_(const std::shared_ptr<diffusion_train_job> & job,
                     diffusion_train_job_status status, const std::string & error);

    static server_http_res_ptr make_error(const std::string & message, int status);
};
