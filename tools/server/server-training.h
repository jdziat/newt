#pragma once

#include "server-http.h"
#include "llama.h"
#include "common.h"

#include <string>
#include <mutex>
#include <atomic>
#include <memory>
#include <vector>
#include <queue>
#include <map>
#include <condition_variable>
#include <chrono>

struct common_params;
struct server_context;

// Multi-subscriber broadcaster for training SSE events.
//
// Every event carries a per-job monotonically increasing `seq` (assigned from
// training_job::event_seq). `push(seq, payload, backlog)` fans the raw JSON
// payload out to ALL live subscribers; `finish()` marks the stream done and
// wakes them all.
//
// Each `/events` connection calls `subscribe()` to get its OWN queue+cv, so two
// concurrent readers no longer split a single consume-once queue. subscribe()
// also SEEDS the new connection with the in-memory backlog (job_start, per-epoch
// events, terminal — the same epoch-granularity set persisted to the DB), so a
// reader that connects mid-run, reconnects, or connects after completion always
// receives the full history followed by the live tail. Seeding + registration
// happen atomically under `mtx`, so no event is lost or duplicated across the
// subscribe boundary. High-volume `batch_done` events are fanned out live only
// (backlog=false) to bound memory — replay is epoch-granularity, the live tail
// is window-granularity.
//
// This in-memory backlog is the race-free replacement for DB-read-on-connect:
// DB event writes are async (writer thread), so a fast reconnect could read the
// DB before job_start landed and miss it. /events is only served for in-memory
// jobs, so the backlog is authoritative. DB persistence is retained for
// durability / GET-job history / the restart sweep.
//
// Lock ordering (deadlock-free): push()/finish()/subscribe() take the
// queue-level `mtx` then briefly a subscriber's `s->mtx`. subscriber::pop()
// takes only its own `s->mtx`. No path holds a subscriber lock while acquiring
// the queue lock.
struct training_sse_queue {
    // Per-connection queue of (seq, raw-JSON-payload) entries.
    struct subscriber {
        std::queue<std::pair<int64_t, std::string>> q;
        std::mutex              mtx;
        std::condition_variable cv;
        bool                    done = false;

        // Pop one entry; returns false on timeout with no entry.
        bool pop(int64_t & seq, std::string & payload, int timeout_ms = 200) {
            std::unique_lock<std::mutex> lock(mtx);
            cv.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                [this]{ return !q.empty() || done; });
            if (!q.empty()) {
                seq     = q.front().first;
                payload = q.front().second;
                q.pop();
                return true;
            }
            return false;
        }

        bool empty() {
            std::lock_guard<std::mutex> lock(mtx);
            return q.empty();
        }
        bool is_done() {
            std::lock_guard<std::mutex> lock(mtx);
            return done;
        }
    };

    std::mutex                                    mtx;   // protects subs + backlog + done
    std::vector<std::weak_ptr<subscriber>>        subs;
    std::vector<std::pair<int64_t, std::string>>  backlog;  // epoch-granularity history
    bool                                          done = false;

    // Register a new subscriber, seeding it with the current backlog atomically
    // (under mtx) with registration so no event straddling the join is lost or
    // duplicated. A subscriber that joins an already-finished stream is marked
    // done so it drains the seeded backlog and then terminates.
    //
    // `after_seq` supports reconnect dedup: backlog entries with seq <=
    // after_seq are skipped when seeding (the caller has already seen them).
    // The default of -1 seeds the full backlog. Live-tail events pushed after
    // registration are always delivered regardless of after_seq.
    std::shared_ptr<subscriber> subscribe(int64_t after_seq = -1) {
        auto s = std::make_shared<subscriber>();
        std::lock_guard<std::mutex> lock(mtx);
        for (const auto & e : backlog) {
            if (e.first <= after_seq) { continue; }
            s->q.emplace(e.first, e.second);
        }
        if (done) { s->done = true; }
        subs.push_back(s);
        return s;
    }

    // Fan a raw JSON payload out to every live subscriber. When `backlog` is
    // true the event is also retained for future subscribers (job_start / epoch
    // / terminal); high-volume batch_done events pass backlog=false. Dead
    // (expired) subscribers are pruned lazily here.
    void push(int64_t seq, const std::string & payload, bool backlog = true) {
        std::lock_guard<std::mutex> lock(mtx);
        if (backlog) { this->backlog.emplace_back(seq, payload); }
        for (auto it = subs.begin(); it != subs.end(); ) {
            auto sp = it->lock();
            if (!sp) { it = subs.erase(it); continue; }
            {
                std::lock_guard<std::mutex> slock(sp->mtx);
                sp->q.emplace(seq, payload);
            }
            sp->cv.notify_one();
            ++it;
        }
    }

    void finish() {
        std::lock_guard<std::mutex> lock(mtx);
        done = true;
        for (auto it = subs.begin(); it != subs.end(); ) {
            auto sp = it->lock();
            if (!sp) { it = subs.erase(it); continue; }
            {
                std::lock_guard<std::mutex> slock(sp->mtx);
                sp->done = true;
            }
            sp->cv.notify_all();
            ++it;
        }
    }

    bool is_done() {
        std::lock_guard<std::mutex> lock(mtx);
        return done;
    }
};

// Status of a fine-tuning job
enum class training_job_status {
    PENDING,
    QUEUED,     // waiting in queue while another job runs
    RUNNING,
    COMPLETED,
    FAILED,
    CANCELLED,
};

// Metrics snapshot for a training job
struct training_metrics {
    double  train_loss     = 0.0;
    double  train_loss_unc = 0.0;
    double  eval_loss      = 0.0;
    double  eval_loss_unc  = 0.0;
    double  accuracy       = 0.0;
    double  accuracy_unc   = 0.0;
    int64_t ndata_train    = 0;
    int64_t ndata_eval     = 0;

    double  gradient_norm    = 0.0;
    double  tokens_per_sec   = 0.0;  // training throughput
    double  gpu_memory_used  = 0.0;  // bytes
    double  gpu_memory_total = 0.0;  // bytes
    double  gpu_utilization  = 0.0;  // 0-100%
};

// A single training event (for event log and SSE)
struct training_event {
    std::string type;    // "epoch_start", "batch_done", "epoch_done", "completed", "failed", "cancelled"
    int64_t     created; // unix timestamp
    std::string message;
    int         epoch         = -1;
    int         total_epochs  = -1;
    int         batch         = -1;
    int         total_batches = -1;
    training_metrics metrics;
};

// Training job configuration (from POST request)
struct training_job_config {
    std::string                  training_text;   // raw text for training
    std::vector<llama_token> training_tokens; // pre-tokenized alternative
    std::string                  training_file;   // local file path (streamed line-by-line)

    int         epochs          = 2;
    float       learning_rate   = 1e-5f;
    float       lr_min          = -1.0f;
    float       lr_decay_epochs = -1.0f;
    float       weight_decay    = 0.0f;
    std::string optimizer       = "adamw"; // adamw | sgd | sgdm | lion | adafactor | adamw8bit | adamw4bit | lion8bit | lion4bit | adopt | apollo | dion | resqadam | meqmuon | normuon (docs/training-optimizers.md)
    std::string master_weights  = "none";  // "none" (BF16 / F16 parameters: stochastic rounding) | "fp32" (F32 master copy)
    std::string adapter_dtype   = "f32";   // LoRA A / B dtype: f32 | bf16 | f16
    uint32_t    sr_seed         = 0;       // stochastic rounding seed
    int         resqadam_rank   = 0;       // ResQAdam principal subspace rank (1..1024; 0 = 32)
    bool        cautious        = false;   // cautious sign-alignment update mask (arXiv:2411.16085)
    float       val_split       = 0.05f;
    int         stride          = 0;       // 0 = n_ctx/2
    std::string save_path;                 // path for checkpoint save

    // Context override for training (0 = use model's current n_ctx)
    int         context_length  = 0;

    // Chunked training (for large datasets that exceed available memory)
    // 0 = auto (enables chunking for datasets > 2M tokens)
    // >0 = explicit chunk size in tokens
    int         chunk_tokens    = 0;

    // LoRA fine-tuning (used automatically for large models)
    bool        use_lora        = false;   // force LoRA mode
    int         lora_rank       = 16;      // LoRA rank (default: 16)
    float       lora_alpha      = 0.0f;    // LoRA alpha (0 = same as rank)

    // Sequence packing: pack multiple short sequences into single n_ctx windows
    // using best-fit-decreasing bin packing. Eliminates padding waste for
    // instruction datasets (2-4x throughput improvement).
    bool        packing         = false;

    // Completion-only training: only compute loss on assistant response tokens.
    // System prompts, user messages, and formatting tokens are masked (label=-1).
    // Detects chat template boundaries automatically (ChatML, Llama-3, Gemma, etc.).
    bool        completion_only = true;

    // Task type: "causal_lm" (default) or "embedding" (contrastive InfoNCE
    // fine-tuning of embedding models from triplet JSONL data).
    std::string task            = "causal_lm";

    // --- embedding task only ---
    std::string pooling                  = "last";  // v1: only "last" accepted
    float       temperature              = 0.05f;   // InfoNCE temperature
    int         max_negatives_per_query  = 4;
    bool        in_batch_negatives       = true;
    std::string query_prefix;                        // prepended to queries before tokenization
    std::string document_prefix;                     // prepended to positives/negatives

    // Tensor-parallel training only (deepseek4 LoRA, docs/multi-gpu-training.md): periodic resumable checkpoints and a starting adapter
    int         checkpoint_every_steps = 0;   // write <save_path>.ckpt every N steps (0 = only at the end)
    std::string lora_init;                    // a FULL adapter GGUF to start from (a checkpoint of an earlier job with resume = true)
    bool        resume = false;               // continue at the step stored in lora_init

    // Gradient checkpointing: trade compute for memory by only keeping
    // layer boundary activations and recomputing intermediates during backward.
    // Reduces peak activation memory by 30-50% at ~20-33% compute overhead.
    bool        gradient_checkpointing = false;

    // Micro-batch size override (0 = auto-scale based on model size).
    // Larger values = fewer forward/backward passes per sample = higher GPU
    // utilization and throughput, but more VRAM. Auto: <=8B→512, <=15B→256, >15B→64.
    int         ubatch_size     = 0;

    // Flash attention override for training (-1 = inherit from server,
    // 0 = disabled, 1 = auto/enabled). Disabling FA can improve throughput
    // on GPUs where cuBLAS attention backward outperforms FA backward (e.g. Blackwell).
    int         flash_attn      = -1;

    // Auto LR: run LR finder before training, apply cosine schedule + early stopping.
    // Overrides learning_rate with the found optimal value.
    bool        auto_lr                  = false;

    // Linear warmup steps (0 = none, or auto: 10 when auto_lr is enabled)
    int         warmup_steps             = 0;

    // Early stopping: stop after N epochs without eval loss improvement (0 = disabled)
    int         early_stopping_patience  = 0;

    // Global gradient norm clipping threshold (0.0 = disabled).
    // Set to 1.0 for packed training to prevent gradient explosions.
    float       max_grad_norm            = 0.0f;

    // Free VRAM: unload all other models on the router before training,
    // restore them after training completes. Only works when running under router.
    bool        free_vram                = false;
};

// A fine-tuning job
struct training_job {
    std::string         id;
    training_job_config config;
    int64_t             created_at  = 0;

    // Chronos-2 collections training (Phase 3, Task 7). "llm" for the LLM
    // fine-tuning path (default, all existing callers); "chronos" for a job
    // driven by the collections train worker. The chronos worker reuses this
    // struct's atomics (status/progress/cancel_requested), sse_queue and
    // status enum — see server-collections.cpp.
    std::string         job_kind      = "llm";
    std::string         collection_id;              // set for chronos jobs (empty for llm)
    std::string         model_id;                   // chronos_models.id after a successful train

    // Thread-safe fields (written by training thread, read by HTTP threads)
    std::atomic<int> status{static_cast<int>(training_job_status::PENDING)};
    std::atomic<int64_t> started_at{0};
    std::atomic<int64_t> finished_at{0};

    // Progress tracking
    std::atomic<int> current_epoch{0};
    std::atomic<int> total_epochs{0};
    std::atomic<int> current_batch{0};
    std::atomic<int> total_batches{0};

    // Mutable state protected by state_mtx (metrics, error string)
    mutable std::mutex state_mtx;
    training_metrics   latest_metrics;
    std::string        error;

    // Embedding-task retrieval metrics from the latest eval pass (guarded by
    // state_mtx; valid when retrieval_n_queries > 0). Plain doubles rather than
    // embed_retrieval_metrics to keep embed-eval.h out of this header.
    double  retrieval_recall_at_1 = 0.0;
    double  retrieval_recall_at_5 = 0.0;
    double  retrieval_mrr         = 0.0;
    int64_t retrieval_n_queries   = 0;
    // Epoch whose weights were saved (best-MRR checkpoint restore):
    // -2 = not tracked (no val split), -1 = pre-training baseline, >=0 = epoch index.
    int     retrieval_best_epoch  = -2;

    // Event log
    std::vector<training_event> events;
    std::mutex                  events_mtx;

    // SSE queue for streaming events (multi-subscriber broadcaster)
    std::shared_ptr<training_sse_queue> sse_queue;

    // Monotonically increasing per-job event sequence number. Every SSE event
    // pushed for this job is stamped with next_event_seq() BEFORE its JSON is
    // dumped, so persisted events carry their seq in the stored payload. On
    // reconnect, replayed (DB) events and live events dedup by this seq.
    std::atomic<int64_t> event_seq{0};
    int64_t next_event_seq() { return event_seq.fetch_add(1); }

    // Cancellation flag
    std::atomic<bool> cancel_requested{false};

    // Training mode (set by training thread after LoRA decision)
    std::atomic<bool> used_lora{false};  // true = LoRA adapter, false = full fine-tuning

    // Output paths (set after training completes)
    std::string saved_path;        // local path where adapter/model was saved
    std::string s3_uri;            // S3 URI if uploaded
    std::string preset_name;       // name of auto-created model preset (router mode)
    std::string metrics_log_path;  // JSONL metrics log file path (set at training start)

    // Queue and sweep metadata
    std::string sweep_id;       // sweep this job belongs to (empty = standalone)
    int         queue_position = -1;  // position in queue (-1 = not queued)

    // Helper accessors for atomic status
    training_job_status get_status() const {
        return static_cast<training_job_status>(status.load());
    }
    void set_status(training_job_status s) {
        status.store(static_cast<int>(s));
    }
    void set_error(const std::string & err) {
        std::lock_guard<std::mutex> lock(state_mtx);
        error = err;
    }
    std::string get_error() const {
        std::lock_guard<std::mutex> lock(state_mtx);
        return error;
    }
};

// A hyperparameter sweep (generates multiple jobs)
struct training_sweep {
    std::string         id;
    std::string         status;     // "pending", "running", "completed", "cancelled"
    training_job_config base_params;
    std::map<std::string, std::vector<float>> sweep_params;
    std::vector<std::string> job_ids;
    int64_t             created_at  = 0;
    int64_t             completed_at = 0;
};

// Training server context
struct server_training_ctx {
    std::mutex        mtx;  // global training mutex - only one job at a time
    std::atomic<bool> is_training{false};

    // Job storage (keyed by job ID)
    std::map<std::string, std::shared_ptr<training_job>> jobs;
    std::mutex jobs_mtx;

    // Job queue (ordered by position)
    std::vector<std::string> job_queue;
    std::mutex queue_mtx;

    // Sweeps
    std::map<std::string, std::shared_ptr<training_sweep>> sweeps;
    std::mutex sweeps_mtx;

    std::shared_ptr<training_job> get_job(const std::string & id);
    std::string create_job(const training_job_config & config);
};

// Training routes handler
struct server_training_routes {
    server_training_routes(common_params & params, server_context & ctx_server);

    // POST /v1/fine-tuning/jobs           - Start a fine-tuning job
    server_http_context::handler_t post_finetuning_jobs;

    // GET  /v1/fine-tuning/jobs           - List all fine-tuning jobs
    server_http_context::handler_t get_finetuning_jobs;

    // GET  /v1/fine-tuning/jobs/:job_id   - Get job status
    server_http_context::handler_t get_finetuning_job;

    // GET  /v1/fine-tuning/jobs/:job_id/events - SSE stream of training events
    server_http_context::handler_t get_finetuning_job_events;

    // POST /v1/fine-tuning/jobs/:job_id/cancel - Cancel a running job
    server_http_context::handler_t post_finetuning_job_cancel;

    // POST /v1/fine-tuning/jobs/:job_id/save - Save model weights
    server_http_context::handler_t post_finetuning_job_save;

    // DELETE /v1/fine-tuning/jobs/:job_id  - Delete a job
    server_http_context::handler_t delete_finetuning_job;

    // GET  /v1/fine-tuning/jobs/:job_id/metrics - JSONL training metrics
    server_http_context::handler_t get_finetuning_job_metrics;

    // GET  /v1/fine-tuning/jobs/:job_id/download - Download adapter GGUF
    server_http_context::handler_t get_finetuning_job_download;

    // POST /v1/fine-tuning/jobs/:job_id/apply - Hot-load adapter
    server_http_context::handler_t post_finetuning_job_apply;

    // POST /v1/fine-tuning/jobs/reorder - Reorder queue
    server_http_context::handler_t post_finetuning_jobs_reorder;

    // GET  /v1/fine-tuning/files - List files for file browser
    server_http_context::handler_t get_finetuning_files;

    // POST /v1/fine-tuning/sweeps - Create a sweep
    server_http_context::handler_t post_finetuning_sweeps;

    // GET  /v1/fine-tuning/sweeps - List all sweeps
    server_http_context::handler_t get_finetuning_sweeps;

    // GET  /v1/fine-tuning/sweeps/:sweep_id - Get sweep status
    server_http_context::handler_t get_finetuning_sweep;

    // POST /v1/fine-tuning/sweeps/:sweep_id/cancel - Cancel sweep
    server_http_context::handler_t post_finetuning_sweep_cancel;

    // POST /v1/expert-profile - Profile MoE expert activation
    server_http_context::handler_t post_expert_profile;

    // Set optional database context for persistence
    void set_db(struct server_db_ctx * db_ctx) { db = db_ctx; }

    // Expose the shared training context so the Chronos-2 collections routes can
    // reuse the single global training slot (is_training + mtx) — chronos and LLM
    // training are mutually exclusive (one training job at a time). See
    // server_collections_routes::set_training_ctx (Phase 3, Task 7).
    server_training_ctx * get_training_ctx() { return &training_ctx; }

private:
    common_params    & params;
    server_context   & ctx_server;
    server_training_ctx training_ctx;
    struct server_db_ctx * db = nullptr;

    static server_http_res_ptr make_error(const std::string & message, int status);

public:
    static std::string status_to_string(training_job_status status);
};
