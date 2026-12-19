#include "server-training.h"
#include "server-common.h"
#include "server-context.h"
#include "server-db.h"
#include "common.h"
#include "log.h"
#include "s3-client.h"
#include "ggml.h"
#include "embed-train-data.h"
#include "embed-eval.h"
#include "../../src/llama-tp-cmd.h"
#include "../../src/llama-tp-train.h"

#include <cpp-httplib/httplib.h>
#include <chrono>
#include <thread>
#include <sstream>
#include <set>
#include <fstream>
#include <cmath>
#include <cstring>
#include <csignal>
#include <filesystem>
#include <fcntl.h>
#include <sys/stat.h>
#ifndef _WIN32
#include <unistd.h>
#include <dirent.h>
#endif
#include <climits>
#include <algorithm>
#include <numeric>
#include <random>

// ============================================================================
// Helpers
// ============================================================================

// Param filter that rejects all base model tensors — only LoRA A/B tensors get trained.
// Used with llama_opt_init so that opt_init skips marking base weights as PARAM,
// while the separate LoRA marking code in opt_init still marks A/B tensors as trainable.
static bool lora_only_param_filter(const struct ggml_tensor * /*tensor*/, void * /*userdata*/) {
    return false;
}

static int64_t now_unix() {
    return std::chrono::duration_cast<std::chrono::seconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

static std::string generate_job_id() {
    return "ftjob-" + random_string();
}

// Split a flat token array into sequences at EOS token boundaries.
// Each EOS-terminated run becomes one sequence (EOS included in the sequence).
// Trailing tokens without EOS become a final sequence.
static std::vector<std::vector<llama_token>> split_tokens_by_eos(
        const std::vector<llama_token> & tokens,
        llama_token eos_token) {
    std::vector<std::vector<llama_token>> sequences;
    std::vector<llama_token> current;
    for (llama_token tok : tokens) {
        current.push_back(tok);
        if (tok == eos_token) {
            sequences.push_back(std::move(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        sequences.push_back(std::move(current));
    }
    return sequences;
}

// Create sliding windows from a flat token array for multi-window packing.
// Each window includes window_size+1 tokens so that common_opt_dataset_init_packed
// can compute labels for all window_size positions (label[i] = token[i+1]).
static std::vector<std::vector<llama_token>> create_sliding_windows(
        const std::vector<llama_token> & tokens,
        int64_t window_size,
        int64_t stride) {
    std::vector<std::vector<llama_token>> windows;
    for (int64_t i = 0; i + window_size < (int64_t)tokens.size(); i += stride) {
        // Include window_size+1 tokens for label computation at the last position.
        // If at the end of the token array, include what's available.
        int64_t end = std::min(i + window_size + 1, (int64_t)tokens.size());
        windows.emplace_back(tokens.begin() + i, tokens.begin() + end);
    }
    return windows;
}

// Like common_opt_dataset_init, but uses an explicit n_ctx instead of
// llama_n_ctx(ctx). This is critical for training: the model context may
// be 262144 but the training context (n_ctx_train) may be 2048.
static ggml_opt_dataset_t training_dataset_init(
        const struct llama_vocab * vocab,
        const std::vector<llama_token> & tokens,
        int64_t n_ctx_train,
        int64_t stride,
        bool completion_only) {
    const int64_t ne_datapoint = n_ctx_train;
    const int64_t ndata = ((int64_t)tokens.size() - ne_datapoint - 1) / stride;
    if (ndata <= 0) {
        return nullptr;
    }

    ggml_opt_dataset_t result = ggml_opt_dataset_init(
        GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint, ne_datapoint, ndata, /*ndata_shard =*/ 1);

    llama_token * data   = (llama_token *) ggml_opt_dataset_data(result)->data;
    llama_token * labels = (llama_token *) ggml_opt_dataset_labels(result)->data;

    for (int64_t idata = 0; idata < ndata; ++idata) {
        memcpy(data   + idata*ne_datapoint, tokens.data() + idata*stride + 0, ne_datapoint*sizeof(llama_token));
        memcpy(labels + idata*ne_datapoint, tokens.data() + idata*stride + 1, ne_datapoint*sizeof(llama_token));
    }

    if (completion_only) {
        int64_t total_valid = 0, total_labels = 0;
        bool template_found = true;
        for (int64_t idata = 0; idata < ndata; ++idata) {
            int64_t n = common_opt_mask_completions(
                vocab,
                data + idata * ne_datapoint,
                labels + idata * ne_datapoint,
                ne_datapoint);
            if (n < 0 && idata == 0) {
                LOG_WRN("training: no chat template detected, completion_only masking disabled\n");
                template_found = false;
                break;
            }
            total_valid += (n > 0 ? n : 0);
            total_labels += ne_datapoint;
        }
        if (total_labels > 0 && total_valid > 0) {
            LOG_INF("training: completion masking: %lld valid / %lld total (%.1f%% trained)\n",
                (long long)total_valid, (long long)total_labels,
                100.0 * total_valid / total_labels);
        }

        // Compact: remove windows where ALL labels are masked (no trainable tokens).
        // These windows waste compute — forward+backward pass with zero gradient.
        if (template_found) {
            // First pass: count valid windows
            int64_t ndata_valid = 0;
            for (int64_t idata = 0; idata < ndata; ++idata) {
                const llama_token * wlabels = labels + idata * ne_datapoint;
                for (int64_t j = 0; j < ne_datapoint; ++j) {
                    if (wlabels[j] != COMMON_PACKED_LABEL_IGNORE) {
                        ndata_valid++;
                        break;
                    }
                }
            }

            if (ndata_valid < ndata && ndata_valid > 0) {
                LOG_INF("training: skipped %lld/%lld all-masked windows (%.0f%% compute saved)\n",
                    (long long)(ndata - ndata_valid), (long long)ndata,
                    100.0 * (ndata - ndata_valid) / ndata);

                // Build a new compacted dataset with only valid windows
                ggml_opt_dataset_t compacted = ggml_opt_dataset_init(
                    GGML_TYPE_I32, GGML_TYPE_I32, ne_datapoint, ne_datapoint, ndata_valid, /*ndata_shard =*/ 1);

                llama_token * new_data   = (llama_token *) ggml_opt_dataset_data(compacted)->data;
                llama_token * new_labels = (llama_token *) ggml_opt_dataset_labels(compacted)->data;

                int64_t dst = 0;
                for (int64_t idata = 0; idata < ndata; ++idata) {
                    bool has_valid = false;
                    const llama_token * wlabels = labels + idata * ne_datapoint;
                    for (int64_t j = 0; j < ne_datapoint; ++j) {
                        if (wlabels[j] != COMMON_PACKED_LABEL_IGNORE) {
                            has_valid = true;
                            break;
                        }
                    }
                    if (has_valid) {
                        memcpy(new_data   + dst * ne_datapoint,
                               data   + idata * ne_datapoint,
                               ne_datapoint * sizeof(llama_token));
                        memcpy(new_labels + dst * ne_datapoint,
                               labels + idata * ne_datapoint,
                               ne_datapoint * sizeof(llama_token));
                        dst++;
                    }
                }

                ggml_opt_dataset_free(result);
                result = compacted;
            } else if (ndata_valid == 0) {
                LOG_WRN("training: all %lld windows fully masked — no trainable data\n",
                    (long long)ndata);
                ggml_opt_dataset_free(result);
                return nullptr;
            }
        }
    }

    return result;
}

// Format a JSONL messages array into chat-templated text using the model's template.
// Returns the formatted string, or empty string if formatting fails.
static std::string format_jsonl_messages(
        const llama_model * model,
        const json & messages) {
    if (!messages.is_array() || messages.empty()) {
        return "";
    }

    // Build llama_chat_message array
    std::vector<std::string> roles, contents;
    std::vector<llama_chat_message> msgs;
    for (const auto & m : messages) {
        roles.push_back(m.value("role", ""));
        contents.push_back(m.value("content", ""));
    }
    for (size_t i = 0; i < roles.size(); ++i) {
        msgs.push_back({roles[i].c_str(), contents[i].c_str()});
    }

    // Get model's chat template
    const char * tmpl = llama_model_chat_template(model, nullptr);

    // Apply template (add_ass=false: include all messages, don't add assistant prefix)
    std::string buf(4096, '\0');
    int32_t n = llama_chat_apply_template(
        tmpl, msgs.data(), msgs.size(), false, buf.data(), (int32_t)buf.size());
    if (n < 0) {
        return ""; // template not supported
    }
    if (n > (int32_t)buf.size()) {
        buf.resize(n + 1);
        n = llama_chat_apply_template(
            tmpl, msgs.data(), msgs.size(), false, buf.data(), (int32_t)buf.size());
    }
    if (n > 0) {
        buf.resize(n);
        return buf;
    }
    return "";
}

// Stream-tokenize a text file line-by-line, accumulating into chunks.
// Each line is tokenized independently (correct for training data where each
// line is an independent example — no cross-line BPE context needed).
// Supports JSONL format: {"messages": [...]} lines are auto-formatted with the
// model's chat template. {"text": "..."} lines use the text directly.
// Plain text lines are tokenized as-is.
// The callback receives each chunk and returns false to stop early.
// Returns total tokens processed, or -1 on error.
static int64_t stream_tokenize_file(
        llama_context * ctx,
        const std::string & file_path,
        int64_t chunk_size,
        int64_t overlap,
        const std::function<bool(std::vector<llama_token> &)> & chunk_callback,
        llama_token line_delimiter = -1) {

    std::ifstream file(file_path);
    if (!file.is_open()) {
        LOG_ERR("training: failed to open training file: %s\n", file_path.c_str());
        return -1;
    }

    const llama_model * model = llama_get_model(ctx);

    // Detect file format from first non-empty line
    enum { FMT_PLAIN, FMT_JSONL_MESSAGES, FMT_JSONL_TEXT } file_format = FMT_PLAIN;
    bool format_detected = false;

    int64_t total_tokens = 0;
    int64_t lines_read = 0;
    int64_t jsonl_formatted = 0;
    std::vector<llama_token> chunk_tokens;
    std::vector<llama_token> overlap_tokens;

    std::string line;
    while (std::getline(file, line)) {
        // Skip empty lines
        if (line.empty()) {
            continue;
        }

        // Auto-detect format on first line
        if (!format_detected && line.size() > 1 && line[0] == '{') {
            try {
                auto j = json::parse(line);
                if (j.contains("messages") && j["messages"].is_array()) {
                    file_format = FMT_JSONL_MESSAGES;
                    LOG_INF("training: detected JSONL messages format, applying chat template\n");
                } else if (j.contains("text") && j["text"].is_string()) {
                    file_format = FMT_JSONL_TEXT;
                    LOG_INF("training: detected JSONL text format\n");
                }
            } catch (...) {
                // Not JSON, treat as plain text
            }
            format_detected = true;
        }

        // Convert JSONL to formatted text before tokenization
        std::string text_to_tokenize;
        if (file_format == FMT_JSONL_MESSAGES || file_format == FMT_JSONL_TEXT) {
            try {
                auto j = json::parse(line);
                if (file_format == FMT_JSONL_MESSAGES && j.contains("messages")) {
                    text_to_tokenize = format_jsonl_messages(model, j["messages"]);
                    if (!text_to_tokenize.empty()) {
                        jsonl_formatted++;
                    }
                } else if (file_format == FMT_JSONL_TEXT && j.contains("text")) {
                    text_to_tokenize = j["text"].get<std::string>();
                }
            } catch (...) {
                // Parse failure, fall through to raw tokenization
            }
        }

        // Tokenize: use formatted text if available, otherwise raw line
        std::vector<llama_token> line_tokens;
        if (!text_to_tokenize.empty()) {
            line_tokens = common_tokenize(ctx, text_to_tokenize, lines_read == 0, true);
        } else {
            line_tokens = common_tokenize(ctx, line, lines_read == 0, true);
        }

        // Start new chunk with overlap from previous chunk
        if (chunk_tokens.empty() && !overlap_tokens.empty()) {
            chunk_tokens = overlap_tokens;
        }

        chunk_tokens.insert(chunk_tokens.end(), line_tokens.begin(), line_tokens.end());
        if (line_delimiter >= 0) {
            chunk_tokens.push_back(line_delimiter);
        }
        lines_read++;

        // Emit chunk when it reaches target size
        if ((int64_t)chunk_tokens.size() >= chunk_size) {
            if (!chunk_callback(chunk_tokens)) {
                break;
            }

            total_tokens += (int64_t)chunk_tokens.size();

            // Save overlap for next chunk
            if (overlap > 0 && (int64_t)chunk_tokens.size() >= overlap) {
                overlap_tokens.assign(
                    chunk_tokens.end() - overlap,
                    chunk_tokens.end());
            } else {
                overlap_tokens.clear();
            }

            chunk_tokens.clear();
        }
    }

    // Process final partial chunk
    if (!chunk_tokens.empty()) {
        if (chunk_callback(chunk_tokens)) {
            total_tokens += (int64_t)chunk_tokens.size();
        }
    }

    if (jsonl_formatted > 0) {
        LOG_INF("training: formatted %lld/%lld JSONL messages with chat template\n",
                (long long)jsonl_formatted, (long long)lines_read);
    }
    LOG_INF("training: streamed %lld lines, %lld total tokens from '%s'\n",
            (long long)lines_read, (long long)total_tokens, file_path.c_str());
    return total_tokens;
}

// Sanitize NaN/Inf doubles for JSON (JSON has no NaN representation).
// nlohmann::json serializes NaN as null which confuses API consumers.
static json safe_double(double v) {
    if (std::isnan(v) || std::isinf(v)) {
        return 0.0;
    }
    return v;
}

static json metrics_to_json(const training_metrics & m) {
    return {
        {"train_loss",     safe_double(m.train_loss)},
        {"train_loss_unc", safe_double(m.train_loss_unc)},
        {"eval_loss",      safe_double(m.eval_loss)},
        {"eval_loss_unc",  safe_double(m.eval_loss_unc)},
        {"accuracy",       safe_double(m.accuracy)},
        {"accuracy_unc",   safe_double(m.accuracy_unc)},
        {"ndata_train",    m.ndata_train},
        {"ndata_eval",     m.ndata_eval},
        {"gradient_norm",    safe_double(m.gradient_norm)},
        {"tokens_per_sec",   safe_double(m.tokens_per_sec)},
        {"gpu_memory_used",  safe_double(m.gpu_memory_used)},
        {"gpu_memory_total", safe_double(m.gpu_memory_total)},
        {"gpu_utilization",  safe_double(m.gpu_utilization)},
    };
}

static json event_to_json(const training_event & ev) {
    json j = {
        {"type",       ev.type},
        {"created_at", ev.created},
    };
    if (!ev.message.empty()) {
        j["message"] = ev.message;
    }
    if (ev.epoch >= 0) {
        j["epoch"] = ev.epoch;
        j["total_epochs"] = ev.total_epochs;
    }
    if (ev.batch >= 0) {
        j["batch"]         = ev.batch;
        j["total_batches"] = ev.total_batches;
    }
    if (ev.type == "batch_done" || ev.type == "epoch_done" || ev.type == "completed") {
        j["metrics"] = metrics_to_json(ev.metrics);
    }
    return j;
}

static json job_to_json(const training_job & job) {
    json j = {
        {"id",          job.id},
        {"object",      "fine_tuning.job"},
        {"status",      server_training_routes::status_to_string(job.get_status())},
        {"created_at",  job.created_at},
        {"task",        job.config.task},
    };

    {
        int64_t sa = job.started_at.load();
        j["started_at"] = (sa > 0) ? json(sa) : json(nullptr);
    }

    {
        int64_t fa = job.finished_at.load();
        j["finished_at"] = (fa > 0) ? json(fa) : json(nullptr);
    }

    {
        std::string err = job.get_error();
        j["error"] = !err.empty() ? json(err) : json(nullptr);
    }

    // Progress
    {
        int ce = job.current_epoch.load();
        int te = job.total_epochs.load();
        int cb = job.current_batch.load();
        int tb = job.total_batches.load();

        double pct = 0.0;
        if (te > 0 && tb > 0) {
            pct = 100.0 * ((double)ce * tb + cb) / ((double)te * tb);
        }

        j["progress"] = {
            {"current_epoch",  ce},
            {"total_epochs",   te},
            {"current_batch",  cb},
            {"total_batches",  tb},
            {"percent",        pct},
        };
    }

    // Latest metrics (protected by state_mtx)
    {
        std::lock_guard<std::mutex> mlock(job.state_mtx);
        j["metrics"] = metrics_to_json(job.latest_metrics);
    }

    // Hyperparameters
    json hp = {
        {"n_epochs",          job.config.epochs},
        {"learning_rate",     job.config.learning_rate},
        {"optimizer",         job.config.optimizer},
        {"cautious",          job.config.cautious},
        {"master_weights",    job.config.master_weights},
        {"adapter_dtype",     job.config.adapter_dtype},
        {"resqadam_rank",     job.config.resqadam_rank},
        {"cautious",          job.config.cautious},
        {"validation_split",  job.config.val_split},
        {"weight_decay",      job.config.weight_decay},
        {"use_lora",          job.config.use_lora},
        {"lora_rank",         job.config.lora_rank},
        {"lora_alpha",        job.config.lora_alpha},
        {"packing",           job.config.packing},
        {"completion_only",   job.config.completion_only},
        {"warmup_steps",      job.config.warmup_steps},
        {"max_grad_norm",     job.config.max_grad_norm},
        {"gradient_checkpointing", job.config.gradient_checkpointing},
        {"auto_lr",           job.config.auto_lr},
        {"early_stopping_patience", job.config.early_stopping_patience},
        {"stride",            job.config.stride},
        {"learning_rate_min", job.config.lr_min},
        {"learning_rate_decay_epochs", job.config.lr_decay_epochs},
        {"context_length",    job.config.context_length},
        {"chunk_tokens",      job.config.chunk_tokens},
        {"ubatch_size",       job.config.ubatch_size},
        {"flash_attn",        job.config.flash_attn},
    };
    if (job.config.context_length > 0) {
        hp["context_length"] = job.config.context_length;
    }
    if (job.config.chunk_tokens > 0) {
        hp["chunk_tokens"] = job.config.chunk_tokens;
    }
    if (job.config.ubatch_size > 0) {
        hp["ubatch_size"] = job.config.ubatch_size;
    }
    if (job.config.flash_attn >= 0) {
        hp["flash_attn"] = job.config.flash_attn;
    }
    if (job.config.task == "embedding") {
        hp["pooling"]                 = job.config.pooling;
        hp["temperature"]             = job.config.temperature;
        hp["max_negatives_per_query"] = job.config.max_negatives_per_query;
        hp["in_batch_negatives"]      = job.config.in_batch_negatives;
        if (!job.config.query_prefix.empty()) {
            hp["query_prefix"] = job.config.query_prefix;
        }
        if (!job.config.document_prefix.empty()) {
            hp["document_prefix"] = job.config.document_prefix;
        }
    }
    j["hyperparameters"] = hp;
    // Retain the source and output configuration so clients can repeat a job
    // without silently substituting another dataset or training configuration.
    if (!job.config.training_file.empty()) {
        j["training_file"] = job.config.training_file;
    } else if (!job.config.training_text.empty()) {
        j["training_data"] = job.config.training_text;
    }
    j["save_path"] = job.config.save_path;
    j["used_lora"] = job.used_lora.load();

    // Embedding jobs: retrieval metrics from the latest eval pass
    if (job.config.task == "embedding") {
        std::lock_guard<std::mutex> mlock(job.state_mtx);
        if (job.retrieval_n_queries > 0) {
            j["retrieval_metrics"] = {
                {"recall_at_1", safe_double(job.retrieval_recall_at_1)},
                {"recall_at_5", safe_double(job.retrieval_recall_at_5)},
                {"mrr",         safe_double(job.retrieval_mrr)},
                {"n_queries",   job.retrieval_n_queries},
            };
            // Best-checkpoint info: when a val split exists, the saved weights
            // are the best-MRR checkpoint (restored before the save block) and
            // the metrics above describe exactly those weights. -1 = baseline.
            if (job.retrieval_best_epoch >= -1) {
                j["retrieval_metrics"]["best_epoch"] = job.retrieval_best_epoch;
                j["retrieval_metrics"]["best_mrr"]   = safe_double(job.retrieval_mrr);
            }
        }
    }

    // Queue and sweep metadata
    if (!job.sweep_id.empty()) {
        j["sweep_id"] = job.sweep_id;
    }
    if (job.queue_position >= 0) {
        j["queue_position"] = job.queue_position;
    }

    // Output paths (set after training completes)
    {
        std::lock_guard<std::mutex> lock(job.state_mtx);
        if (!job.saved_path.empty()) {
            j["saved_path"] = job.saved_path;
        }
        if (!job.s3_uri.empty()) {
            j["s3_uri"] = job.s3_uri;
        }
        if (!job.preset_name.empty()) {
            j["preset_name"] = job.preset_name;
        }
    }

    return j;
}

static std::string format_sse(const json & data) {
    return "data: " + safe_json_to_str(data) + "\n\n";
}

// Stamp a per-job seq onto the event and fan the raw JSON payload out to every
// subscriber. Mirrors the chronos path so both training kinds share the
// multi-subscriber broadcaster + seq contract. The /events endpoint wraps the
// raw payload as an SSE frame.
static void sse_push(training_job * job, json ev) {
    if (!job || !job->sse_queue) return;
    const int64_t seq = job->next_event_seq();
    ev["seq"] = seq;
    // High-volume, per-batch events are fanned out live only (not retained in
    // the in-memory backlog) to bound memory on long runs. Milestone events
    // (job_start / epoch_* / terminal / lr_finder / early_stopping) are kept so
    // a reconnecting reader replays the run's shape.
    const std::string type = ev.value("type", std::string());
    const bool backlog = !(type == "batch_done" || type == "gpu_stats" || type == "log");
    job->sse_queue->push(seq, safe_json_to_str(ev), backlog);
}

// Emit a log-level SSE event for the training UI to display in a log panel.
static void emit_log_event(training_job * job, const std::string & message, const std::string & level = "info") {
    if (!job || !job->sse_queue) return;
    json ev = {
        {"type",       "log"},
        {"job_id",     job->id},
        {"message",    message},
        {"level",      level},
        {"created_at", now_unix()},
    };
    sse_push(job, ev);
}

// ============================================================================
// Epoch callback — C-style function pointer, uses thread_local for job state
// ============================================================================

static thread_local training_job * s_active_job = nullptr;
static thread_local int64_t s_batch_offset = 0;           // accumulated batch offset across chunks
static thread_local int64_t s_total_batches_override = 0;  // pre-computed total batches across all chunks (0 = use per-chunk)
static thread_local double  s_best_loss = 1e30;            // best training loss seen (for divergence detection)
static thread_local int     s_diverge_count = 0;           // consecutive batches where loss > 2x best
static thread_local int64_t s_tokens_per_batch = 0;        // tokens processed per ibatch step (n_ubatch or n_ctx)
static thread_local int64_t s_training_start_us = 0;       // microsecond timestamp when current epoch started (reset per-epoch)
static thread_local int64_t s_job_start_us = 0;            // microsecond timestamp when training job started (never reset)
static thread_local int64_t s_total_train_tokens = 0;      // cumulative training tokens across all epochs
static thread_local int64_t s_train_elapsed_us = 0;        // cumulative training-only time (excludes eval passes)
static thread_local int64_t s_last_train_batch_us = 0;     // timestamp of last training batch (for elapsed tracking)
static thread_local FILE *  s_metrics_log = nullptr;       // JSONL metrics file handle (crash-safe, append-only)
static thread_local lr_opt * s_lr_ptr = nullptr;           // pointer to LR schedule for current job

// ============================================================================
// LR Finder — exponential sweep to find optimal learning rate
// ============================================================================

struct lr_finder_state {
    lr_opt * lr;                                         // shared LR schedule (modified in-place)
    std::vector<std::pair<float, double>> samples;       // (lr, loss) pairs
    double initial_loss = 0;
    bool   started = false;
};

static thread_local lr_finder_state * s_lr_finder = nullptr;

static void lr_finder_callback(
        bool               /*train*/,
        ggml_opt_context_t /*opt_ctx*/,
        ggml_opt_dataset_t /*dataset*/,
        ggml_opt_result_t  result,
        int64_t            /*ibatch*/,
        int64_t            /*ibatch_max*/,
        int64_t            /*t_start_us*/) {
    if (!s_lr_finder) return;
    auto & state = *s_lr_finder;

    // Record loss for the step that just completed
    double loss = 0;
    ggml_opt_result_loss(result, &loss, nullptr);

    if (!state.started) {
        state.initial_loss = loss;
        state.started = true;
    }

    state.samples.push_back({state.lr->lr0, loss});

    // Advance LR exponentially for the next step.
    // lr.step is already incremented by common_opt_lr_pars, use it as step index.
    const float lr_min = 1e-7f;
    const float lr_max = 1e-1f;
    const int n_steps  = 50;
    float progress = (float)state.lr->step / (float)n_steps;
    state.lr->lr0 = lr_min * powf(lr_max / lr_min, std::min(progress, 1.0f));

    // Reset result so next step gives per-step loss (not cumulative)
    ggml_opt_result_reset(result);
}

// Analyze (lr, loss) curve to find optimal LR.
// Returns the LR at the steepest negative slope / 10, or fallback if no clear descent.
static float lr_finder_analyze(const std::vector<std::pair<float, double>> & samples, float fallback = 1e-5f) {
    if (samples.size() < 10) return fallback;

    // Filter out NaN/inf losses
    std::vector<std::pair<float, double>> valid;
    for (const auto & [lr, loss] : samples) {
        if (std::isfinite(loss) && loss > 0) {
            valid.push_back({lr, loss});
        }
    }
    if (valid.size() < 10) return fallback;

    // Smooth losses with moving average (window=5)
    const int window = 5;
    std::vector<double> smoothed(valid.size());
    for (size_t i = 0; i < valid.size(); ++i) {
        double sum = 0;
        int count = 0;
        for (int j = -(window/2); j <= window/2; ++j) {
            int idx = (int)i + j;
            if (idx >= 0 && idx < (int)valid.size()) {
                sum += valid[idx].second;
                count++;
            }
        }
        smoothed[i] = sum / count;
    }

    // Find steepest negative gradient: d(smoothed_loss) / d(log_lr)
    float best_lr = fallback;
    double steepest = 0;
    for (size_t i = 1; i < valid.size(); ++i) {
        double d_loss  = smoothed[i] - smoothed[i-1];
        double d_log_lr = logf(valid[i].first) - logf(valid[i-1].first);
        if (d_log_lr == 0) continue;
        double gradient = d_loss / d_log_lr;
        if (gradient < steepest) {
            steepest = gradient;
            best_lr = valid[i].first;
        }
    }

    if (steepest >= 0) {
        LOG_WRN("training: LR finder found no descending region, using fallback LR=%.2e\n", fallback);
        if (s_active_job) {
            char buf[128];
            snprintf(buf, sizeof(buf), "LR finder: no descending region found, using fallback LR=%.2e", fallback);
            emit_log_event(s_active_job, buf, "warn");
        }
        return fallback;
    }

    // Use LR at steepest descent / 10 (conservative, before divergence)
    float optimal = best_lr / 10.0f;
    // Clamp to reasonable range
    optimal = std::max(1e-7f, std::min(optimal, 1e-2f));
    return optimal;
}

static void write_metrics_jsonl(
        int epoch, int64_t batch,
        double train_loss, double eval_loss,
        double tok_sec, float lr, float grad_norm,
        double gpu_mem_mb, int64_t tokens_seen,
        const char * event_type) {
    if (!s_metrics_log) {
        return;
    }

    fprintf(s_metrics_log,
        "{\"ts\":%.3f,\"epoch\":%d,\"batch\":%" PRId64,
        ggml_time_us() / 1e6, epoch, batch);

    if (std::isfinite(train_loss)) {
        fprintf(s_metrics_log, ",\"train_loss\":%.6f", train_loss);
    } else {
        fprintf(s_metrics_log, ",\"train_loss\":null");
    }
    if (std::isfinite(eval_loss)) {
        fprintf(s_metrics_log, ",\"eval_loss\":%.6f", eval_loss);
    } else {
        fprintf(s_metrics_log, ",\"eval_loss\":null");
    }

    fprintf(s_metrics_log, ",\"tok_sec\":%.0f,\"lr\":%.6g", tok_sec, (double)lr);

    if (std::isfinite(grad_norm)) {
        fprintf(s_metrics_log, ",\"grad_norm\":%.6f", grad_norm);
    } else {
        fprintf(s_metrics_log, ",\"grad_norm\":null");
    }

    fprintf(s_metrics_log, ",\"gpu_mem_mb\":%.0f,\"tokens_seen\":%" PRId64, gpu_mem_mb, tokens_seen);

    if (event_type) {
        fprintf(s_metrics_log, ",\"event\":\"%s\"", event_type);
    }
    fprintf(s_metrics_log, "}\n");
    fflush(s_metrics_log);
}

static void training_epoch_callback(
        bool               train,
        ggml_opt_context_t opt_ctx,
        ggml_opt_dataset_t /*dataset*/,
        ggml_opt_result_t  result,
        int64_t            ibatch,
        int64_t            ibatch_max,
        int64_t            t_start_us) {
    if (!s_active_job) {
        return;
    }

    // Only update progress counters for training batches — eval batches should not
    // inflate current_batch or total_batches, which caused progress to exceed 100%.
    double tok_per_sec = 0.0;
    if (train) {
        s_active_job->current_batch.store((int)(ibatch + s_batch_offset));
        s_active_job->total_batches.store(s_total_batches_override > 0
            ? (int)s_total_batches_override : (int)(ibatch_max + s_batch_offset));

        // Track training-only elapsed time (excludes eval passes)
        const int64_t now_us = ggml_time_us();
        if (s_last_train_batch_us > 0) {
            s_train_elapsed_us += now_us - s_last_train_batch_us;
        }
        s_last_train_batch_us = now_us;
        s_total_train_tokens += s_tokens_per_batch;

        // Compute per-epoch tok/s (resets each epoch for responsive reporting)
        if (s_tokens_per_batch > 0 && s_training_start_us > 0) {
            const int64_t epoch_tokens = (ibatch + s_batch_offset) * s_tokens_per_batch;
            const int64_t epoch_elapsed = now_us - s_training_start_us;
            if (epoch_elapsed > 0) {
                tok_per_sec = (double)epoch_tokens / ((double)epoch_elapsed / 1e6);
            }
        }
    } else {
        // Reset the train batch timestamp during eval so the eval gap isn't counted
        s_last_train_batch_us = 0;
    }

    // Push events at meaningful intervals (every 10 batches or at the end)
    bool should_report = (ibatch % 10 == 0) || (ibatch == ibatch_max);
    if (!should_report) {
        return;
    }

    // Per-batch loss for logging/events (what just happened), cumulative for divergence detection
    const float batch_loss = ggml_opt_result_loss_last(result);
    double loss_avg = 0.0, unc = 0.0;
    ggml_opt_result_loss_valid(result, &loss_avg, &unc);
    const double loss = (double)batch_loss;  // use per-batch for events and diagnostics

    // Log gradient norm and tok/s periodically for diagnostics (every 100 batches when training)
    if (train && (ibatch % 100 == 0)) {
        float grad_norm = ggml_opt_grad_norm(opt_ctx);
        if (std::isnan(grad_norm) || std::isinf(grad_norm)) {
            LOG_INF("training: batch %lld/%lld loss=%.4f avg=%.4f tok/s=%.0f\n",
                    (long long)(ibatch + s_batch_offset),
                    (long long)(s_total_batches_override > 0 ? s_total_batches_override : (ibatch_max + s_batch_offset)),
                    batch_loss, loss_avg, tok_per_sec);
        } else {
            LOG_INF("training: batch %lld/%lld loss=%.4f avg=%.4f grad_norm=%.4f tok/s=%.0f\n",
                    (long long)(ibatch + s_batch_offset),
                    (long long)(s_total_batches_override > 0 ? s_total_batches_override : (ibatch_max + s_batch_offset)),
                    batch_loss, loss_avg, grad_norm, tok_per_sec);
        }
    }

    // NaN/Inf loss → cancel training immediately to prevent crash cascade
    if (std::isnan(loss) || std::isinf(loss)) {
        LOG_ERR("training: NaN/Inf loss detected at ibatch=%lld (train=%d), cancelling training\n",
                (long long)ibatch, (int)train);
        emit_log_event(s_active_job,
            "NaN/Inf loss at batch " + std::to_string(ibatch) + " — training cancelled to prevent crash", "error");
        s_active_job->cancel_requested.store(true);
        return;
    }

    // Loss divergence detection: if cumulative avg exceeds 5x the best for 20+
    // consecutive batches, cancel training. Uses cumulative avg (not per-batch)
    // for stability — per-batch loss is too noisy for divergence detection.
    // Skip first half of training (warmup + early memorization can set artificially
    // low best_loss, causing false positives on small/diverse datasets).
    if (train && loss_avg > 0.0 && ibatch + s_batch_offset >= std::max((int64_t)200, ibatch_max / 2)) {
        if (loss_avg < s_best_loss) {
            s_best_loss = loss_avg;
            s_diverge_count = 0;
        } else if (s_best_loss < 1e29 && loss_avg > s_best_loss * 5.0) {
            s_diverge_count++;
            if (s_diverge_count >= 20) {
                LOG_ERR("training: loss divergence detected (avg=%.4f, best=%.4f, ratio=%.1fx) "
                        "— cancelling training\n", loss_avg, s_best_loss, loss_avg / s_best_loss);
                emit_log_event(s_active_job,
                    "Loss diverged: " + std::to_string(loss_avg) + " > 5x best " +
                    std::to_string(s_best_loss) + " — training cancelled", "error");
                s_active_job->cancel_requested.store(true);
                return;
            }
        } else {
            s_diverge_count = 0;
        }
    }

    training_event ev;
    ev.type          = "batch_done";
    ev.created       = now_unix();
    ev.epoch         = s_active_job->current_epoch.load();
    ev.total_epochs  = s_active_job->total_epochs.load();
    if (train) {
        ev.batch         = (int)(ibatch + s_batch_offset);
        ev.total_batches = s_total_batches_override > 0
            ? (int)s_total_batches_override : (int)(ibatch_max + s_batch_offset);
    } else {
        ev.batch         = (int)ibatch;
        ev.total_batches = (int)ibatch_max;
    }

    const float grad_norm_for_metrics = train ? ggml_opt_grad_norm(opt_ctx) : 0.0f;

    if (train) {
        ev.metrics.train_loss     = loss;
        ev.metrics.train_loss_unc = unc;
        ev.metrics.tokens_per_sec = tok_per_sec;
        ev.metrics.gradient_norm  = std::isfinite(grad_norm_for_metrics) ? grad_norm_for_metrics : 0.0;
    } else {
        ev.metrics.eval_loss     = loss;
        ev.metrics.eval_loss_unc = unc;
    }

    // Update job-level metrics so the status API reflects real-time loss
    // (finish_epoch updates these with full epoch aggregates, but during
    //  the first epoch the status endpoint would otherwise return zeros)
    {
        std::lock_guard<std::mutex> mlock(s_active_job->state_mtx);
        if (train) {
            s_active_job->latest_metrics.train_loss     = loss;
            s_active_job->latest_metrics.train_loss_unc = unc;
            s_active_job->latest_metrics.tokens_per_sec = tok_per_sec;
            s_active_job->latest_metrics.gradient_norm  = std::isfinite(grad_norm_for_metrics)
                ? grad_norm_for_metrics : 0.0;
        } else {
            s_active_job->latest_metrics.eval_loss     = loss;
            s_active_job->latest_metrics.eval_loss_unc = unc;
        }
    }

    // Push to SSE queue
    if (s_active_job->sse_queue) {
        sse_push(s_active_job, event_to_json(ev));
    }

    // Store in event log (limit to last 1000 events)
    {
        std::lock_guard<std::mutex> lock(s_active_job->events_mtx);
        if (s_active_job->events.size() < 1000) {
            s_active_job->events.push_back(ev);
        }
    }

    // Emit GPU stats periodically (every 50 batches during training)
    if (train && ibatch > 0 && ibatch % 50 == 0 && s_active_job->sse_queue) {
        json gpu_ev = {
            {"type",             "gpu_stats"},
            {"job_id",           s_active_job->id},
            {"created_at",       now_unix()},
            {"gpu_memory_used",  0.0},
            {"gpu_memory_total", 0.0},
            {"gpu_utilization",  0.0},
        };

        // Try to query actual GPU memory from the backend device
        auto * gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu_dev) {
            size_t free_mem = 0, total_mem = 0;
            ggml_backend_dev_memory(gpu_dev, &free_mem, &total_mem);
            if (total_mem > 0) {
                gpu_ev["gpu_memory_used"]  = (double)(total_mem - free_mem);
                gpu_ev["gpu_memory_total"] = (double)total_mem;
                gpu_ev["gpu_utilization"]  = (double)(total_mem - free_mem) * 100.0 / (double)total_mem;
            }
        }

        sse_push(s_active_job, gpu_ev);
    }

    // Write JSONL metrics log (crash-safe, append-only)
    if (s_metrics_log) {
        const float lr = s_lr_ptr ? s_lr_ptr->get_lr() : 0.0f;
        const float grad_norm_val = train ? ggml_opt_grad_norm(opt_ctx) : NAN;

        double gpu_mem_mb = 0.0;
        auto * gpu_dev2 = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu_dev2) {
            size_t free_mem2 = 0, total_mem2 = 0;
            ggml_backend_dev_memory(gpu_dev2, &free_mem2, &total_mem2);
            gpu_mem_mb = (double)(total_mem2 - free_mem2) / (1024.0 * 1024.0);
        }

        write_metrics_jsonl(
            s_active_job->current_epoch.load(),
            train ? (int64_t)(ibatch + s_batch_offset) : ibatch,
            train ? loss : NAN,
            train ? NAN  : loss,
            tok_per_sec, lr, grad_norm_val,
            gpu_mem_mb, s_total_train_tokens,
            train ? nullptr : "eval");
    }
}

// ============================================================================
// Embedding fine-tuning (task = "embedding"): contrastive InfoNCE training on
// triplet JSONL data via llama_opt_embd_{init,step,encode}.
//
// Runs inside the training thread's try block after the shared setup (model
// reload with kv_unified + f32 KV + full-bin ubatch, LoRA decision/attach, LR
// schedule, optimizer type). Throws std::runtime_error on failure (the caller's
// catch marks the job FAILED); on cancel/early-stop it sets cancel_requested
// and returns, matching the LM path. The shared tail then handles the save
// block, DB persistence, model restore and terminal events.
// ============================================================================
static void run_embedding_training(
        training_job         * job,
        llama_context   * lctx,
        llama_model     * model,
        bool                   use_lora,
        enum ggml_opt_optimizer_type opt_type,
        lr_opt               & lr,
        common_params        * params_ptr,
        server_db_ctx        * db_ptr,
        int64_t                train_n_ctx) {
    const auto & config = job->config;

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const llama_token   eos   = llama_vocab_eos(vocab);
    if (eos == LLAMA_TOKEN_NULL) {
        throw std::runtime_error("embedding training requires a model with an EOS token "
                                 "(used as the sequence terminator and pooling anchor)");
    }

    // Full fine-tuning on a non-F32 GGUF only trains F32 tensors (the norm
    // scales) — llama_set_param skips any tensor whose type isn't F32,
    // which includes F16/BF16 weights, not just quantized ones. Detect via
    // bytes-per-parameter: F32 = 4.0, F16/BF16 = 2.0, quantized < ~1.9.
    // (A per-tensor type check would be more direct, but llama_model is
    // opaque to server code and the C API exposes no tensor iteration; the
    // aggregate heuristic is unambiguous at the 3.9 threshold in practice —
    // only F32-dominant checkpoints land above it.)
    if (!use_lora) {
        const uint64_t n_params = llama_model_n_params(model);
        const double bytes_per_param = n_params > 0
            ? (double) llama_model_size(model) / (double) n_params : 0.0;
        if (bytes_per_param > 0.0 && bytes_per_param < 3.9) {
            LOG_WRN("training: embedding full fine-tune on a non-F32 model trains "
                    "norm scales only (~0.01%% of params) — use an F32 GGUF or LoRA "
                    "for meaningful fine-tuning (%.2f bytes/param)\n",
                    bytes_per_param);
            emit_log_event(job,
                "full fine-tune on a non-F32 model trains norm scales only (~0.01% of params) — "
                "use an F32 GGUF or LoRA for meaningful fine-tuning", "warn");
        }
    }

    // Known CUDA-graph-capture livelock: embedding LoRA training hangs on the
    // second opt_embd_step (CUDA graph capture over the LoRA-pair subgraph
    // never signals completion; GPU sits at 0% SM). Full fine-tuning is
    // unaffected — only the LoRA path with CUDA graphs enabled hangs.
    // GGML_CUDA_DISABLE_GRAPHS=1 fully avoids it. Root cause (CUDA graph
    // capture vs the LoRA training graph) is tracked as a follow-up, not
    // fixed here — this just warns loudly so a stalled job is diagnosable.
    if (use_lora && getenv("GGML_CUDA_DISABLE_GRAPHS") == nullptr) {
        bool cuda_backend_in_use = false;
        auto * gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
        if (gpu_dev) {
            auto * reg = ggml_backend_dev_backend_reg(gpu_dev);
            const char * reg_name = reg ? ggml_backend_reg_name(reg) : "";
            cuda_backend_in_use = strcmp(reg_name, "CUDA") == 0;
        }
        if (cuda_backend_in_use) {
            LOG_WRN("training: embedding LoRA training on CUDA is known to hang with CUDA "
                    "graphs enabled — if this job stalls, restart the server with "
                    "GGML_CUDA_DISABLE_GRAPHS=1 (see docs/embedding-finetune.md)\n");
            emit_log_event(job,
                "embedding LoRA training on CUDA is known to hang with CUDA graphs enabled — "
                "if this job stalls, restart the server with GGML_CUDA_DISABLE_GRAPHS=1 "
                "(see docs/embedding-finetune.md)", "warn");
        }
    }

    // ------------------------------------------------------------------
    // Load + pack triplets
    // ------------------------------------------------------------------
    embed_dataset_params dp;
    dp.bin_size                = (int32_t) train_n_ctx;
    dp.max_negatives_per_query = config.max_negatives_per_query;
    dp.in_batch_negatives      = config.in_batch_negatives;
    dp.query_prefix            = config.query_prefix;
    dp.document_prefix         = config.document_prefix;

    auto tok = [&](const std::string & s, bool add_special) {
        return common_tokenize(lctx, s, add_special, /*parse_special =*/ true);
    };

    std::vector<embed_seq> seqs;
    embed_parse_error perr;
    if (!embed_load_triplets_jsonl(config.training_file, dp, tok, eos, seqs, perr)) {
        throw std::runtime_error(perr.message + " (line " + std::to_string(perr.line) + ")");
    }

    std::vector<embed_bin> bins;
    if (!embed_pack_bins(seqs, dp, eos, bins, perr)) {
        throw std::runtime_error(perr.message + " (line " + std::to_string(perr.line) + ")");
    }

    // With in_batch_negatives=false a query only scores its own group's
    // candidates — groups without explicit negatives rank a single candidate
    // (their positive), contributing zero loss and zero gradient.
    if (!config.in_batch_negatives) {
        std::set<int32_t> groups_all, groups_with_neg;
        for (const auto & s : seqs) {
            groups_all.insert(s.group_id);
            if (s.role == EMBED_ROLE_NEGATIVE) {
                groups_with_neg.insert(s.group_id);
            }
        }
        const size_t n_no_neg = groups_all.size() - groups_with_neg.size();
        if (n_no_neg > 0) {
            LOG_WRN("training: in_batch_negatives=false and %zu/%zu triplet groups have no "
                    "explicit negatives — those queries have no contrastive signal\n",
                    n_no_neg, groups_all.size());
            emit_log_event(job,
                std::to_string(n_no_neg) + "/" + std::to_string(groups_all.size()) +
                " triplet groups have no explicit negatives while in_batch_negatives=false "
                "— those queries have no contrastive signal", "warn");
        }
    }

    // Degenerate bins: a bin with < 2 groups and no explicit negatives gives
    // every query exactly one candidate (its positive) — InfoNCE is trivially
    // zero with zero gradient. Skip such bins with a warning.
    {
        size_t n_skipped = 0;
        std::vector<embed_bin> kept;
        kept.reserve(bins.size());
        for (auto & b : bins) {
            const std::set<int32_t> groups(b.group_ids.begin(), b.group_ids.end());
            const bool has_neg = std::any_of(b.roles.begin(), b.roles.end(),
                [](embed_seq_role r) { return r == EMBED_ROLE_NEGATIVE; });
            if (groups.size() < 2 && !has_neg) {
                n_skipped++;
                continue;
            }
            kept.push_back(std::move(b));
        }
        if (n_skipped > 0) {
            LOG_WRN("training: skipped %zu degenerate bin(s) (< 2 groups, no explicit negatives)\n",
                    n_skipped);
            emit_log_event(job,
                "Skipped " + std::to_string(n_skipped) +
                " degenerate bin(s) with a single group and no explicit negatives", "warn");
        }
        bins = std::move(kept);
    }
    if (bins.empty()) {
        throw std::runtime_error("no trainable bins: every packed bin was degenerate "
                                 "(single group, no explicit negatives)");
    }

    // ------------------------------------------------------------------
    // Group-wise val split: groups never span bins, so a bin-level split
    // preserves group integrity. Deterministic seeded shuffle, val from the end.
    // ------------------------------------------------------------------
    std::mt19937 rng(0x5EEDED42u);
    std::shuffle(bins.begin(), bins.end(), rng);

    size_t n_val = 0;
    if (config.val_split > 0.0f && bins.size() >= 2) {
        n_val = std::max<size_t>(1, (size_t)(bins.size() * config.val_split));
        n_val = std::min(n_val, bins.size() - 1); // keep at least one train bin
    }
    const size_t n_train = bins.size() - n_val;

    LOG_INF("training: embedding task: %zu sequences, %zu bins (%zu train, %zu val), bin_size=%lld\n",
            seqs.size(), bins.size(), n_train, n_val, (long long) train_n_ctx);
    emit_log_event(job,
        "Embedding dataset: " + std::to_string(seqs.size()) + " sequences packed into " +
        std::to_string(bins.size()) + " bins (" + std::to_string(n_train) + " train, " +
        std::to_string(n_val) + " val)");

    // ------------------------------------------------------------------
    // Padded maxima over ALL bins (train + val) — the training graph is built
    // once per job with static shapes, so eval bins must fit it too.
    // ------------------------------------------------------------------
    int32_t ns = 0, nq = 0, nc = 0;
    for (const auto & b : bins) {
        ns = std::max(ns, b.n_seqs);
        nq = std::max(nq, (int32_t) b.query_seqs.size());
        nc = std::max(nc, (int32_t) b.cand_seqs.size());
    }

    // Per-bin real (non-pad) token counts for tok/s reporting
    std::vector<int64_t> bin_real_tokens(bins.size(), 0);
    for (size_t i = 0; i < bins.size(); ++i) {
        const auto & b = bins[i];
        bin_real_tokens[i] = std::count_if(b.seq_ids.begin(), b.seq_ids.end(),
            [&](int32_t sid) { return sid < b.n_seqs; });
    }

    // ------------------------------------------------------------------
    // LR schedule tweaks + optimizer init
    // ------------------------------------------------------------------
    const int64_t total_steps = (int64_t) n_train * lr.epochs;
    if (config.warmup_steps > 0) {
        lr.warmup_steps = config.warmup_steps;
    } else {
        // Embedding jobs take one optimizer step per bin, so datasets can have
        // very few total steps — the LM default of 100 warmup steps would keep
        // the LR near zero for an entire small job. Warm up over ~10% of total
        // steps, capped at the LM default.
        lr.warmup_steps = (int) std::min<int64_t>(100, total_steps / 10);
        LOG_INF("training: embedding warmup_steps=%d (auto, %lld total steps)\n",
                lr.warmup_steps, (long long) total_steps);
    }

    // Packed contrastive training is sensitive to gradient spikes (same as LM
    // packing — see training-grad-clip notes); default to clipping at 1.0.
    float max_grad_norm = config.max_grad_norm;
    if (max_grad_norm <= 0.0f) {
        max_grad_norm = 1.0f;
        LOG_INF("training: embedding task defaulting max_grad_norm=1.0\n");
    }

    struct llama_opt_params lopt_params {
        /*n_ctx_train     =*/ (uint32_t) train_n_ctx,
        /*param_filter    =*/ use_lora ? lora_only_param_filter : llama_opt_param_filter_all,
        /*param_filter_ud =*/ nullptr,
        /*get_opt_pars    =*/ common_opt_lr_pars,
        /*get_opt_pars_ud =*/ &lr,
        /*optimizer_type  =*/ opt_type,
        /*gradient_checkpointing =*/ config.gradient_checkpointing,
        /*max_grad_norm   =*/ max_grad_norm,
        /*n_batch_attn    =*/ 0,
    };
    lopt_params.master_weights      = config.master_weights == "fp32" ? GGML_OPT_MASTER_FP32 : GGML_OPT_MASTER_NONE;
    lopt_params.sr_seed             = config.sr_seed;
    lopt_params.resqadam_rank       = config.resqadam_rank;
    lopt_params.cautious            = config.cautious;
    lopt_params.train_low_precision = config.adapter_dtype != "f32";

    struct llama_opt_embd_params embd_params = {
        /*temperature   =*/ config.temperature,
        /*n_seq_max_bin =*/ ns,
        /*n_q_max       =*/ nq,
        /*n_c_max       =*/ nc,
    };

    // Throws with a clear message if kv_unified is off or the context cannot
    // process a full bin per ubatch (both are forced by the training reload).
    llama_opt_embd_init(lctx, model, lopt_params, embd_params);

    // ------------------------------------------------------------------
    // Metrics log (JSONL, crash-safe append) — reuses the shared writer
    // ------------------------------------------------------------------
    struct metrics_log_guard {
        ~metrics_log_guard() {
            if (s_metrics_log) { fclose(s_metrics_log); s_metrics_log = nullptr; }
        }
    } metrics_guard;
    {
        std::string log_path;
        if (!config.save_path.empty()) {
            log_path = config.save_path + ".metrics.jsonl";
        } else {
            std::string prefix = use_lora ? "embed-lora-" : "embed-finetune-";
            log_path = prefix + job->id + ".metrics.jsonl";
            if (!params_ptr->models_dir.empty()) {
                log_path = params_ptr->models_dir + "/" + log_path;
            }
        }
        s_metrics_log = fopen(log_path.c_str(), "a");
        if (s_metrics_log) {
            LOG_INF("training: metrics log → %s\n", log_path.c_str());
            job->metrics_log_path = log_path;
        } else {
            LOG_WRN("training: failed to open metrics log '%s': %s\n",
                    log_path.c_str(), strerror(errno));
        }
    }

    // ------------------------------------------------------------------
    // Shared per-bin step machinery
    // ------------------------------------------------------------------
    std::vector<int32_t> pool_idx, query_idx, cand_idx;
    std::vector<float>   labels, sim_mask;

    auto run_bin = [&](const embed_bin & b, bool train, float & out_loss_sum) -> bool {
        embed_bin_fill_loss_inputs(b, config.in_batch_negatives, ns, nq, nc,
                                   pool_idx, query_idx, cand_idx, labels, sim_mask);
        llama_opt_embd_bin sbin = {
            /*tokens    =*/ b.tokens.data(),
            /*seq_ids   =*/ b.seq_ids.data(),
            /*positions =*/ b.positions.data(),
            /*pool_idx  =*/ pool_idx.data(),
            /*query_idx =*/ query_idx.data(),
            /*cand_idx  =*/ cand_idx.data(),
            /*labels    =*/ labels.data(),
            /*sim_mask  =*/ sim_mask.data(),
            /*n_real_q  =*/ (int32_t) b.query_seqs.size(),
        };
        return llama_opt_embd_step(lctx, &sbin, train, &out_loss_sum);
    };

    const int32_t n_embd = llama_model_n_embd(model);
    std::vector<float> embd((size_t) ns * n_embd);

    auto encode_bin = [&](const embed_bin & b) -> bool {
        embed_bin_fill_loss_inputs(b, config.in_batch_negatives, ns, nq, nc,
                                   pool_idx, query_idx, cand_idx, labels, sim_mask);
        llama_opt_embd_bin sbin = {
            b.tokens.data(), b.seq_ids.data(), b.positions.data(),
            pool_idx.data(), query_idx.data(), cand_idx.data(),
            labels.data(), sim_mask.data(),
            (int32_t) b.query_seqs.size(),
        };
        return llama_opt_embd_encode(lctx, &sbin, embd.data());
    };

    // Eval pass over the val bins: forward-only loss + pooled-embedding
    // retrieval metrics (each query ranked against its bin's candidate pool).
    auto run_eval = [&](double & out_val_loss, embed_retrieval_metrics & out_metrics) -> bool {
        if (n_val == 0) {
            return false;
        }
        double  loss_sum = 0.0;
        int64_t q_sum    = 0;
        std::vector<embed_ranking_case> cases;
        for (size_t i = n_train; i < bins.size(); ++i) {
            const auto & b = bins[i];
            float ls = 0.0f;
            if (!run_bin(b, /*train =*/ false, ls)) {
                throw std::runtime_error("embedding eval step failed "
                                         "(non-finite loss or allocation failure)");
            }
            loss_sum += ls;
            q_sum    += (int64_t) b.query_seqs.size();

            if (!encode_bin(b)) {
                throw std::runtime_error("embedding eval encode failed");
            }
            for (size_t qi = 0; qi < b.query_seqs.size(); ++qi) {
                embed_ranking_case c;
                c.positive = b.positive_cand[qi];
                const float * qv = embd.data() + (size_t) b.query_seqs[qi] * n_embd;
                c.sims.reserve(b.cand_seqs.size());
                for (int32_t cs : b.cand_seqs) {
                    c.sims.push_back(embed_cosine_sim(qv, embd.data() + (size_t) cs * n_embd, n_embd));
                }
                cases.push_back(std::move(c));
            }
        }
        out_val_loss = q_sum > 0 ? loss_sum / (double) q_sum : 0.0;
        out_metrics  = embed_compute_retrieval_metrics(cases);
        return true;
    };

    auto store_retrieval_metrics = [&](double val_loss, const embed_retrieval_metrics & m) {
        std::lock_guard<std::mutex> mlock(job->state_mtx);
        job->latest_metrics.eval_loss = val_loss;
        // The dashboard plots latest_metrics.accuracy; MRR is the embedding
        // task's headline quality metric, so surface it there.
        job->latest_metrics.accuracy   = m.mrr;
        job->latest_metrics.ndata_eval = m.n_queries;
        job->retrieval_recall_at_1 = m.recall_at_1;
        job->retrieval_recall_at_5 = m.recall_at_5;
        job->retrieval_mrr         = m.mrr;
        job->retrieval_n_queries   = m.n_queries;
    };

    auto format_retrieval = [](const embed_retrieval_metrics & m) {
        char buf[128];
        snprintf(buf, sizeof(buf), "recall@1=%.3f recall@5=%.3f mrr=%.3f (%lld queries)",
                 m.recall_at_1, m.recall_at_5, m.mrr, (long long) m.n_queries);
        return std::string(buf);
    };

    job->total_batches.store((int) n_train);

    // ------------------------------------------------------------------
    // Best-checkpoint tracking (val split only): whenever a new best MRR is
    // recorded, snapshot the PARAM-flagged tensors to host RAM (same API the
    // auto-LR finder uses for probe-then-discard). The best snapshot is
    // restored after the epoch loop, so the shared save block writes the
    // best-MRR weights — both on early stop and on normal completion.
    // ------------------------------------------------------------------
    double best_mrr = -1.0;                                      // higher is better
    llama_opt_param_snapshot * best_snapshot = nullptr;
    struct snapshot_guard {
        llama_opt_param_snapshot *& s;
        ~snapshot_guard() { if (s) { llama_opt_free_snapshot(s); s = nullptr; } }
    } snap_guard{best_snapshot};
    int    best_epoch    = -1; // -1 = pre-training baseline
    double best_val_loss = 0.0;
    embed_retrieval_metrics best_metrics;

    auto record_best = [&](int epoch, double val_loss, const embed_retrieval_metrics & m) {
        if (best_snapshot) {
            llama_opt_free_snapshot(best_snapshot);
            best_snapshot = nullptr;
        }
        best_snapshot = llama_opt_snapshot_params(lctx);
        if (!best_snapshot) {
            LOG_WRN("training: embedding best-checkpoint snapshot allocation failed — "
                    "tracking disabled, last-epoch weights will be saved\n");
            emit_log_event(job,
                "best-checkpoint snapshot allocation failed — tracking disabled, "
                "last-epoch weights will be saved", "warn");
        }
        best_epoch    = epoch;
        best_val_loss = val_loss;
        best_metrics  = m;
    };

    // ------------------------------------------------------------------
    // Epoch-0 baseline: eval the base model BEFORE training so the event
    // stream starts with the pre-finetune retrieval metrics (cheap: one
    // forward-only pass over the val bins).
    // ------------------------------------------------------------------
    if (n_val > 0) {
        double val_loss = 0.0;
        embed_retrieval_metrics m;
        if (run_eval(val_loss, m)) {
            store_retrieval_metrics(val_loss, m);
            // The baseline is a checkpoint candidate too: if no epoch beats it,
            // the saved artifact honestly reverts to the base weights.
            best_mrr = m.mrr;
            record_best(/*epoch =*/ -1, val_loss, m);
            const std::string msg = "Baseline (before training): val_loss=" +
                std::to_string(val_loss) + " " + format_retrieval(m);
            LOG_INF("training: embedding %s\n", msg.c_str());
            training_event ev;
            ev.type    = "baseline_eval";
            ev.created = now_unix();
            ev.message = msg;
            if (job->sse_queue) {
                sse_push(job, event_to_json(ev));
            }
            std::lock_guard<std::mutex> elock(job->events_mtx);
            job->events.push_back(ev);
        }
    }

    // ------------------------------------------------------------------
    // Epoch loop
    // ------------------------------------------------------------------
    const int    early_patience = config.early_stopping_patience;
    const double min_delta      = 0.001;
    double best_train_loss  = std::numeric_limits<double>::max(); // fallback when no val split
    int    patience_counter = 0;
    bool   early_stopped    = false;

    std::vector<size_t> order(n_train);
    std::iota(order.begin(), order.end(), (size_t) 0);

    int64_t total_tokens_seen = 0;

    for (lr.epoch = 0; lr.epoch < lr.epochs; ++lr.epoch) {
        if (job->cancel_requested.load()) {
            break;
        }

        job->current_epoch.store(lr.epoch);
        job->current_batch.store(0);

        {
            training_event ev;
            ev.type    = "epoch_start";
            ev.created = now_unix();
            ev.epoch   = lr.epoch;
            ev.message = "Epoch " + std::to_string(lr.epoch + 1) + "/" +
                         std::to_string(lr.epochs) + " (embedding)";
            if (job->sse_queue) {
                sse_push(job, event_to_json(ev));
            }
            std::lock_guard<std::mutex> elock(job->events_mtx);
            job->events.push_back(ev);
        }

        std::shuffle(order.begin(), order.end(), rng);

        double  epoch_loss_sum = 0.0;
        int64_t epoch_q        = 0;
        int64_t epoch_tokens   = 0;
        const int64_t epoch_t0 = ggml_time_us();
        bool cancelled = false;

        for (size_t k = 0; k < order.size(); ++k) {
            if (job->cancel_requested.load()) {
                cancelled = true;
                break;
            }

            const size_t ib = order[k];
            const auto & b  = bins[ib];

            float loss_sum = 0.0f;
            if (!run_bin(b, /*train =*/ true, loss_sum)) {
                // Same failure style as the LM NaN guard: surface the bin and stop.
                emit_log_event(job,
                    "NaN/Inf loss or allocation failure at bin " + std::to_string(k) +
                    " (epoch " + std::to_string(lr.epoch + 1) + ") — training stopped", "error");
                throw std::runtime_error(
                    "embedding training step failed at bin " + std::to_string(k) +
                    " of epoch " + std::to_string(lr.epoch + 1) +
                    " (non-finite loss or allocation failure)");
            }

            epoch_loss_sum += loss_sum;
            epoch_q        += (int64_t) b.query_seqs.size();
            epoch_tokens   += bin_real_tokens[ib];
            total_tokens_seen += bin_real_tokens[ib];
            job->current_batch.store((int) (k + 1));

            const bool should_report = (k % 10 == 0) || (k + 1 == order.size());
            if (!should_report) {
                continue;
            }

            const double epoch_mean = epoch_q > 0 ? epoch_loss_sum / (double) epoch_q : 0.0;
            const int64_t elapsed_us = ggml_time_us() - epoch_t0;
            const double tok_per_sec = elapsed_us > 0
                ? (double) epoch_tokens / ((double) elapsed_us / 1e6) : 0.0;

            training_event ev;
            ev.type          = "batch_done";
            ev.created       = now_unix();
            ev.epoch         = lr.epoch;
            ev.total_epochs  = job->total_epochs.load();
            ev.batch         = (int) (k + 1);
            ev.total_batches = (int) n_train;
            ev.metrics.train_loss     = epoch_mean;
            ev.metrics.tokens_per_sec = tok_per_sec;

            {
                std::lock_guard<std::mutex> mlock(job->state_mtx);
                job->latest_metrics.train_loss     = epoch_mean;
                job->latest_metrics.tokens_per_sec = tok_per_sec;
            }

            if (job->sse_queue) {
                sse_push(job, event_to_json(ev));
            }
            {
                std::lock_guard<std::mutex> elock(job->events_mtx);
                if (job->events.size() < 1000) {
                    job->events.push_back(ev);
                }
            }

            write_metrics_jsonl(lr.epoch, (int64_t) (k + 1),
                                epoch_mean, NAN, tok_per_sec, lr.get_lr(), NAN,
                                0.0, total_tokens_seen, nullptr);
        }

        if (cancelled) {
            break;
        }

        const double train_loss = epoch_q > 0 ? epoch_loss_sum / (double) epoch_q : 0.0;

        // Eval pass: val loss + retrieval metrics over pooled embeddings
        double val_loss = 0.0;
        embed_retrieval_metrics m;
        const bool has_val = run_eval(val_loss, m);

        {
            std::lock_guard<std::mutex> mlock(job->state_mtx);
            job->latest_metrics.train_loss  = train_loss;
            job->latest_metrics.ndata_train = epoch_q;
        }
        std::string retrieval_msg;
        if (has_val) {
            store_retrieval_metrics(val_loss, m);
            retrieval_msg = format_retrieval(m);
        }

        {
            training_event ev;
            ev.type         = "epoch_done";
            ev.created      = now_unix();
            ev.epoch        = lr.epoch;
            ev.total_epochs = job->total_epochs.load();
            ev.message      = retrieval_msg;
            {
                std::lock_guard<std::mutex> mlock(job->state_mtx);
                ev.metrics = job->latest_metrics;
            }
            if (job->sse_queue) {
                sse_push(job, event_to_json(ev));
            }
            std::lock_guard<std::mutex> elock(job->events_mtx);
            job->events.push_back(ev);
        }

        db_training_job_update_progress(
            db_ptr, job->id,
            lr.epoch + 1, lr.epochs,
            job->current_batch.load(), job->total_batches.load(),
            train_loss, val_loss);

        write_metrics_jsonl(lr.epoch, (int64_t) n_train,
                            train_loss, has_val ? val_loss : NAN,
                            0.0, lr.get_lr(), NAN, 0.0, total_tokens_seen, "eval");

        LOG_INF("training: embedding epoch %d/%d done, train_loss=%.4f, val_loss=%.4f%s%s\n",
                lr.epoch + 1, lr.epochs, train_loss, val_loss,
                has_val ? ", " : "", has_val ? retrieval_msg.c_str() : "");
        {
            char buf[320];
            snprintf(buf, sizeof(buf), "Epoch %d/%d done: train_loss=%.4f%s%s",
                     lr.epoch + 1, lr.epochs, train_loss,
                     has_val ? ", " : "", has_val ? retrieval_msg.c_str() : "");
            emit_log_event(job, buf);
        }

        // Best-checkpoint tracking + early stopping on MRR (higher is better).
        // Without a val split, early stopping falls back to train loss like
        // the LM path (no checkpoint tracking — last-epoch weights are saved).
        // Early stop does NOT set cancel_requested: it just exits the epoch
        // loop so the shared save block still runs and the job completes.
        bool improved;
        if (has_val) {
            improved = m.mrr > best_mrr + min_delta;
            if (improved) {
                best_mrr = m.mrr;
                record_best((int) lr.epoch, val_loss, m);
            }
        } else {
            improved = train_loss < best_train_loss - min_delta;
            if (improved) {
                best_train_loss = train_loss;
            }
        }
        if (improved) {
            patience_counter = 0;
        } else if (early_patience > 0) {
            patience_counter++;
            LOG_INF("training: embedding early stopping patience %d/%d (%s)\n",
                    patience_counter, early_patience,
                    has_val ? ("mrr=" + std::to_string(m.mrr) +
                               ", best=" + std::to_string(best_mrr)).c_str()
                            : ("train_loss=" + std::to_string(train_loss) +
                               ", best=" + std::to_string(best_train_loss)).c_str());
            if (patience_counter >= early_patience) {
                LOG_INF("training: embedding early stopping triggered at epoch %d\n",
                        lr.epoch + 1);
                emit_log_event(job,
                    "Early stopping triggered at epoch " + std::to_string(lr.epoch + 1) +
                    (has_val ? " (MRR not improving) — saving best checkpoint from epoch " +
                               std::to_string(best_epoch + 1)
                             : " (train loss not improving)"), "warn");
                if (job->sse_queue) {
                    training_event es_ev;
                    es_ev.type    = "early_stopping";
                    es_ev.created = now_unix();
                    es_ev.epoch   = lr.epoch;
                    es_ev.message = has_val ? "Early stopping: MRR not improving"
                                            : "Early stopping: train loss not improving";
                    sse_push(job, event_to_json(es_ev));
                    std::lock_guard<std::mutex> el(job->events_mtx);
                    job->events.push_back(es_ev);
                }
                early_stopped = true;
            }
        }
        if (early_stopped) {
            break;
        }
    }

    // ------------------------------------------------------------------
    // Restore the best-MRR checkpoint (val-split jobs) so the shared save
    // block writes the best weights rather than the last epoch's — on early
    // stop AND on normal completion. The stored retrieval metrics are reset
    // to the best eval so the result JSON describes exactly the saved
    // weights. Skipped on user cancel (no save happens then anyway) and
    // when there is no val split (last-epoch weights are saved as-is).
    // ------------------------------------------------------------------
    if (best_snapshot && !job->cancel_requested.load()) {
        llama_opt_restore_params(best_snapshot);
        store_retrieval_metrics(best_val_loss, best_metrics);
        {
            std::lock_guard<std::mutex> mlock(job->state_mtx);
            job->retrieval_best_epoch = best_epoch;
        }
        const std::string which = best_epoch < 0
            ? "pre-training baseline"
            : "epoch " + std::to_string(best_epoch + 1);
        LOG_INF("training: embedding restored best checkpoint (%s, mrr=%.3f) for saving\n",
                which.c_str(), best_metrics.mrr);
        emit_log_event(job, "Restored best checkpoint (" + which + ", " +
                            format_retrieval(best_metrics) + ") for saving");
    }
}

// ============================================================================
// server_training_ctx
// ============================================================================

std::shared_ptr<training_job> server_training_ctx::get_job(const std::string & id) {
    std::lock_guard<std::mutex> lock(jobs_mtx);
    auto it = jobs.find(id);
    if (it != jobs.end()) {
        return it->second;
    }
    return nullptr;
}

std::string server_training_ctx::create_job(const training_job_config & config) {
    auto job       = std::make_shared<training_job>();
    job->id        = generate_job_id();
    job->config    = config;
    job->set_status(training_job_status::PENDING);
    job->created_at = now_unix();
    job->total_epochs.store(config.epochs);
    job->sse_queue = std::make_shared<training_sse_queue>();

    std::lock_guard<std::mutex> lock(jobs_mtx);
    jobs[job->id] = job;
    return job->id;
}

// ============================================================================
// server_training_routes
// ============================================================================


// ============================================================================
// Tensor-parallel training (deepseek4 LoRA): the symmetric driver of src/llama-tp-train.h run through the TP command layer.
// Every rank runs the same job; this process (rank 0) owns the corpus, the status, the cancel flag and the exported adapter. One job at a time, no queue: the command
// layer is held for the whole run (a decode on this group would wait for it), and a failed rank takes the whole group down (the server then exits, as for any
// group failure). The single-process training thread is untouched.
// ============================================================================

// "" when the request can run under tensor parallelism, else why not (a message for the client). *window is the training window (tokens) the job will use.
static std::string tp_training_refusal_for_job(const common_params & params, const training_job_config & c, llama_context * lctx, int * window) {
    if (c.task != "causal_lm") {
        return "tensor-parallel training supports task 'causal_lm' only (embedding fine-tuning is not implemented under tensor parallelism)";
    }
    if (c.packing) {
        return "tensor-parallel training does not support 'packing' (the window is one plain token sequence)";
    }
    if (c.auto_lr) {
        return "tensor-parallel training does not support 'auto_lr' (the learning-rate finder runs probe steps on rank 0 only); pass a learning_rate";
    }
    if (c.gradient_checkpointing) {
        return "tensor-parallel training does not support 'gradient_checkpointing'";
    }
    if (c.chunk_tokens > 0) {
        return "tensor-parallel training does not support 'chunk_tokens' (the corpus is tokenized once on rank 0)";
    }
    if (c.resume && c.lora_init.empty()) {
        return "'resume' needs 'lora_init' (the checkpoint to continue from)";
    }
    char arch[64] = { 0 };
    llama_model_meta_val_str(llama_get_model(lctx), "general.architecture", arch, sizeof arch);
    if (strcmp(arch, "deepseek4") != 0) {
        return std::string("fine-tuning is not supported under tensor parallelism for architecture '") + arch + "' (only DeepSeek V4 LoRA training is implemented: the server runs the job on every rank in lockstep)";
    }
    const int n_ubatch = (int) llama_n_ubatch(lctx), n_ctx = (int) llama_n_ctx(lctx);
    const int w = c.context_length > 0 ? c.context_length : std::min(n_ubatch, n_ctx);
    if (w > n_ctx) {
        return "'context_length' " + std::to_string(w) + " exceeds the server's context (" + std::to_string(n_ctx) + " tokens)";
    }
    if (w > n_ubatch) {
        return "'context_length' " + std::to_string(w) + " exceeds the server's micro-batch (" + std::to_string(n_ubatch) + " tokens): a DeepSeek V4 training window must fit one micro-batch; start the server with --ubatch-size " + std::to_string(w) + " or lower the context_length";
    }
    *window = w;
    // the library gate: F32 wire, hub all-reduce, no GPU layers (unless LLAMA_TP_TRAIN_GPU), a LoRA adapter
    char why[512];
    if (!llama_opt_supported(lctx, (uint32_t) w, /*use_lora=*/ true, why, sizeof why)) {
        return why;
    }
    (void) params;
    return "";
}

static std::vector<llama_token> tp_job_tokens(llama_context * lctx, const training_job_config & c, std::string * err) {
    if (!c.training_tokens.empty()) {
        return c.training_tokens;
    }
    std::string text = c.training_text;
    if (!c.training_file.empty()) {
        std::ifstream f(c.training_file, std::ios::binary);
        if (!f.good()) {
            *err = "cannot read " + c.training_file;
            return {};
        }
        std::stringstream ss;
        ss << f.rdbuf();
        text = ss.str();
    }
    std::vector<llama_token> tokens;
    // chunked at newlines, as llama-finetune: a whole-string tokenize of a large file is super-linear
    size_t pos = 0;
    bool first = true;
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        end = end == std::string::npos ? text.size() : end + 1;
        while (end < text.size() && end - pos < 16 * 1024) {
            size_t next = text.find('\n', end);
            next = next == std::string::npos ? text.size() : next + 1;
            if (next - pos > 32 * 1024) break;
            end = next;
        }
        const auto chunk = common_tokenize(lctx, text.substr(pos, end - pos), /*add_special=*/ first, /*parse_special=*/ true);
        tokens.insert(tokens.end(), chunk.begin(), chunk.end());
        pos = end;
        first = false;
    }
    return tokens;
}

// the training thread of a tensor-parallel job (the slot is already claimed: training_ctx.is_training is true)
static void run_tp_training_job(std::shared_ptr<training_job> job, server_training_ctx * tctx, server_context * sctx, common_params * params, server_db_ctx * db, int window) {
    job->set_status(training_job_status::RUNNING);
    job->started_at.store(now_unix());
    job->used_lora.store(true);
    const training_job_config & c = job->config;
    auto push = [&](const std::string & type, const std::string & msg) {
        training_event ev;
        ev.type = type; ev.created = now_unix(); ev.message = msg;
        if (job->sse_queue) sse_push(job.get(), event_to_json(ev));
        std::lock_guard<std::mutex> elock(job->events_mtx);
        job->events.push_back(ev);
    };
    push("job_start", "Tensor-parallel training job started");
    auto finish = [&](training_job_status st, const std::string & err) {
        if (!err.empty()) job->set_error(err);
        job->set_status(st);
    };
    bool in_training_mode = false;
    do {
        llama_context * lctx = sctx->get_llama_context();
        if (!lctx) { finish(training_job_status::FAILED, "no model loaded"); break; }
        if (!sctx->try_enter_training_mode(30)) { finish(training_job_status::FAILED, "Could not pause inference within timeout"); break; }
        in_training_mode = true;
        std::string err;
        std::vector<llama_token> tokens = tp_job_tokens(lctx, c, &err);
        if (!err.empty()) { finish(training_job_status::FAILED, err); break; }

        tp_train_job tj;
        tj.n_ctx_train   = window;
        tj.lora_rank     = c.lora_rank;
        tj.lora_alpha    = c.lora_alpha;
        tj.epochs        = c.epochs;
        tj.stride        = c.stride;
        tj.optimizer     = common_opt_get_optimizer(c.optimizer.c_str());
        tj.cautious      = c.cautious;
        tj.master_weights = c.master_weights == "fp32" ? 1 : 0;
        tj.sr_seed       = c.sr_seed;
        tj.resqadam_rank = c.resqadam_rank;
        tj.cautious      = c.cautious;
        tj.adapter_dtype = c.adapter_dtype == "bf16" ? GGML_TYPE_BF16 : (c.adapter_dtype == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32);
        tj.lr0           = c.learning_rate;
        tj.lr_min        = c.lr_min;
        tj.decay_epochs  = c.lr_decay_epochs;
        tj.wd            = c.weight_decay;
        tj.max_grad_norm = c.max_grad_norm;
        tj.val_split     = c.val_split;
        tj.ckpt_every    = c.checkpoint_every_steps;
        tj.timeout_ms    = 600000;
        tj.restore_timeout_ms = params->tp_collective_timeout_ms;
        tj.init_path     = c.lora_init;
        tj.resume        = c.resume;
        tj.tokens.assign(tokens.begin(), tokens.end());
        {
            std::string save_path = c.save_path;
            if (save_path.empty()) {
                const std::string filename = "lora-" + job->id + ".gguf";
                if (!params->models_dir.empty()) {
                    save_path = params->models_dir + "/" + filename;
                } else {
                    const auto slash = params->model.path.rfind('/');
                    save_path = slash == std::string::npos ? filename : params->model.path.substr(0, slash + 1) + filename;
                }
            }
            tj.out_path = save_path;
        }
        job->total_epochs.store(c.epochs);

        tp_train_hooks hooks;
        hooks.on_step = [&](const tp_train_progress & p) {
            job->current_epoch.store(p.epoch + 1);
            job->current_batch.store((int) p.step);
            job->total_batches.store((int) p.total_steps);
            training_event ev;
            ev.type = "batch_done"; ev.created = now_unix(); ev.epoch = p.epoch + 1; ev.total_epochs = c.epochs; ev.batch = (int) p.step; ev.total_batches = (int) p.total_steps;
            ev.metrics.train_loss = p.loss;
            {
                std::lock_guard<std::mutex> lock(job->state_mtx);
                job->latest_metrics = ev.metrics;
            }
            if (job->sse_queue) sse_push(job.get(), event_to_json(ev));
        };
        hooks.on_checkpoint = [&](const std::string & path) { LOG_INF("training: tensor-parallel checkpoint %s\n", path.c_str()); };
        hooks.should_cancel = [&]() { return job->cancel_requested.load(); };

        LOG_INF("training: job %s: tensor-parallel LoRA training, window %d tokens, %zu corpus tokens, rank %d, %d epochs -> %s\n", job->id.c_str(), window, tokens.size(),
                tj.lora_rank, tj.epochs, tj.out_path.c_str());
        tp_train_result res;
        const int32_t rc = tp_hub_train(lctx, tj, &hooks, &res);
        {
            std::lock_guard<std::mutex> lock(job->state_mtx);
            job->saved_path = res.out_path;
        }
        if (rc == TP_TRAIN_OK) {
            finish(training_job_status::COMPLETED, "");
        } else if (rc == TP_TRAIN_CANCELLED) {
            finish(training_job_status::CANCELLED, "");
        } else {
            finish(training_job_status::FAILED, res.error.empty() ? "tensor-parallel training failed (status " + std::to_string(rc) + ")" : res.error);
            LOG_ERR("training: job %s failed: %s\n", job->id.c_str(), job->get_error().c_str());
        }
    } while (false);

    job->finished_at.store(now_unix());
    db_training_job_update_status(db, job->id, server_training_routes::status_to_string(job->get_status()), job->finished_at.load(), job->get_error(), job->saved_path, job->s3_uri,
                                  job->preset_name, job->used_lora.load());
    if (in_training_mode) sctx->exit_training_mode();
    tctx->is_training.store(false);
    {
        training_event ev;
        ev.created = now_unix();
        const auto st = job->get_status();
        if (st == training_job_status::COMPLETED) { ev.type = "completed"; ev.message = "Training completed successfully"; std::lock_guard<std::mutex> l(job->state_mtx); ev.metrics = job->latest_metrics; }
        else if (st == training_job_status::CANCELLED) { ev.type = "cancelled"; ev.message = "Training was cancelled"; }
        else { ev.type = "failed"; ev.message = "Training failed: " + job->get_error(); }
        if (job->sse_queue) { sse_push(job.get(), event_to_json(ev)); job->sse_queue->finish(); }
        std::lock_guard<std::mutex> elock(job->events_mtx);
        job->events.push_back(ev);
    }
}

server_http_res_ptr server_training_routes::make_error(const std::string & message, int status) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data = safe_json_to_str(format_error_response(message, ERROR_TYPE_INVALID_REQUEST));
    return res;
}

std::string server_training_routes::status_to_string(training_job_status status) {
    switch (status) {
        case training_job_status::PENDING:   return "pending";
        case training_job_status::QUEUED:    return "queued";
        case training_job_status::RUNNING:   return "running";
        case training_job_status::COMPLETED: return "completed";
        case training_job_status::FAILED:    return "failed";
        case training_job_status::CANCELLED: return "cancelled";
    }
    return "unknown";
}

static std::string validate_optimizer_config(const training_job_config & cfg) {
    if (common_opt_get_optimizer(cfg.optimizer.c_str()) == GGML_OPT_OPTIMIZER_TYPE_COUNT) {
        return "'optimizer' must be one of adamw, sgd, sgdm, lion, adafactor, adamw8bit, adamw4bit, lion8bit, lion4bit, adopt, apollo, dion, resqadam, meqmuon, normuon";
    }
    if (cfg.resqadam_rank != 0 && (cfg.resqadam_rank < 1 || cfg.resqadam_rank > 1024)) {
        return "'resqadam_rank' must be 0 (default) or in [1, 1024]";
    }
    if (cfg.master_weights != "none" && cfg.master_weights != "fp32") {
        return "'master_weights' must be 'none' or 'fp32'";
    }
    if (cfg.adapter_dtype != "f32" && cfg.adapter_dtype != "bf16" && cfg.adapter_dtype != "f16") {
        return "'adapter_dtype' must be 'f32', 'bf16' or 'f16'";
    }
    return {};
}

server_training_routes::server_training_routes(common_params & params, server_context & ctx_server)
        : params(params), ctx_server(ctx_server) {

    // ========================================================================
    // POST /v1/fine-tuning/jobs — Start a fine-tuning job
    // ========================================================================
    this->post_finetuning_jobs = [this](const server_http_req & req) -> server_http_res_ptr {
        // Under tensor parallelism the job goes to the symmetric TP driver (every rank runs it; DeepSeek V4 LoRA only); everything it cannot run is refused below with its reason.
        const bool tp_mode = this->params.tp_enabled();
        // Check router mode — training requires a local model
        if (this->params.model.path.empty()) {
            return make_error("Fine-tuning is not available in router mode", 501);
        }

        // Check if model is loaded (needed before queuing or running)
        llama_context * lctx = this->ctx_server.get_llama_context();
        if (!lctx) {
            return make_error("No model loaded", 503);
        }
        if (tp_mode) {
            // the single-process checks below do not apply (and its model reload cannot run on the workers): the TP path is validated after the request is parsed
        } else {
            // a model the training graph cannot honour (today: deepseek4 outside its LoRA-only configuration) is refused here, not in the middle of a run.
            // A model that large is always trained with LoRA (the job auto-selects it), so the check assumes an adapter.
            char why[512];
            if (!llama_opt_supported(lctx, 0, /*use_lora=*/ true, why, sizeof why)) {
                return make_error(why, 400);
            }
        }

        // Note: mmap and KV cache type constraints are handled automatically —
        // the model is reloaded with training-compatible settings when the
        // training thread starts (and restored after training completes).
        // Flash attention stays enabled (FLASH_ATTN_EXT has a backward pass).

        // Parse request body
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        // Parse training config
        training_job_config config;

        // Training data: "training_file" (local path), "training_data" (text), or "training_tokens" (array)
        if (body.contains("training_file") && body["training_file"].is_string()) {
            config.training_file = body["training_file"].get<std::string>();

            // Validate file exists and is readable
            std::ifstream test_file(config.training_file);
            if (!test_file.good()) {
                return make_error("training_file not found or not readable: " + config.training_file, 400);
            }
            test_file.close();

            LOG_INF("training: using file-based streaming from '%s'\n", config.training_file.c_str());
        } else if (body.contains("training_data") && body["training_data"].is_string()) {
            config.training_text = body["training_data"].get<std::string>();
        } else if (body.contains("training_tokens") && body["training_tokens"].is_array()) {
            for (auto & tok : body["training_tokens"]) {
                config.training_tokens.push_back(tok.get<llama_token>());
            }
        } else {
            return make_error("One of 'training_file', 'training_data', or 'training_tokens' is required", 400);
        }

        // Parse hyperparameters
        json hp = body.value("hyperparameters", json::object());
        config.epochs          = hp.value("n_epochs",              2);
        config.learning_rate   = hp.value("learning_rate",         1e-5f);
        config.lr_min          = hp.value("learning_rate_min",     -1.0f);
        config.lr_decay_epochs = hp.value("learning_rate_decay_epochs", -1.0f);
        config.weight_decay    = hp.value("weight_decay",          0.0f);
        config.optimizer       = hp.value("optimizer",             std::string("adamw"));
        config.cautious        = hp.value("cautious",              false);
        config.master_weights  = hp.value("master_weights",        std::string("none"));
        config.adapter_dtype   = hp.value("adapter_dtype",         std::string("f32"));
        config.sr_seed         = hp.value("sr_seed",               0u);
        config.resqadam_rank   = hp.value("resqadam_rank",         0);
        config.cautious        = hp.value("cautious",              false);
        config.val_split       = hp.value("validation_split",      0.05f);
        config.stride          = hp.value("stride",                0);

        config.save_path = body.value("save_path", std::string());

        // Context length override for training (smaller = less memory, faster)
        config.context_length = hp.value("context_length", 0);
        if (config.context_length != 0 && config.context_length < 256) {
            return make_error("'context_length' must be 0 (automatic) or at least 256 tokens", 400);
        }

        // Chunked training for large datasets (0 = no chunking)
        config.chunk_tokens = hp.value("chunk_tokens", 0);

        // LoRA config
        config.use_lora   = hp.value("use_lora",    false);
        config.lora_rank  = hp.value("lora_rank",   16);
        config.lora_alpha = hp.value("lora_alpha",   0.0f);

        // Sequence packing (for instruction datasets)
        config.packing = hp.value("packing", false);

        // Completion-only training (mask non-assistant tokens)
        config.completion_only = hp.value("completion_only", true);

        // Gradient checkpointing (trade compute for memory)
        config.gradient_checkpointing = hp.value("gradient_checkpointing", false);

        // Micro-batch size for training (0 = auto based on model size)
        config.ubatch_size = hp.value("ubatch_size", 0);

        // Tensor-parallel jobs: resumable checkpoints (docs/multi-gpu-training.md)
        config.checkpoint_every_steps = hp.value("checkpoint_every_steps", 0);
        config.lora_init              = body.value("lora_init", std::string());
        config.resume                 = body.value("resume", false);

        // Flash attention override (-1 = inherit, 0 = disabled, 1 = auto/enabled)
        config.flash_attn = hp.value("flash_attn", -1);

        // Auto LR: find optimal learning rate, apply cosine schedule + early stopping
        config.auto_lr = hp.value("auto_lr", false);
        config.warmup_steps = hp.value("warmup_steps", 0);
        config.early_stopping_patience = hp.value("early_stopping_patience", 0);
        config.max_grad_norm = hp.value("max_grad_norm", 0.0f);

        // Free VRAM: unload other router models before training, restore after
        config.free_vram = hp.value("free_vram", false);

        // Task type + embedding-task hyperparameters
        config.task                    = body.value("task", std::string("causal_lm"));
        config.pooling                 = hp.value("pooling",                 std::string("last"));
        config.temperature             = hp.value("temperature",             0.05f);
        config.max_negatives_per_query = hp.value("max_negatives_per_query", 4);
        config.in_batch_negatives      = hp.value("in_batch_negatives",      true);
        config.query_prefix            = hp.value("query_prefix",            std::string());
        config.document_prefix         = hp.value("document_prefix",         std::string());

        // Validate
        if (config.task != "causal_lm" && config.task != "embedding") {
            return make_error("task must be 'causal_lm' or 'embedding'", 400);
        }
        if (config.task == "embedding") {
            if (config.pooling != "last") {
                return make_error("embedding task supports only pooling='last' in v1", 400);
            }
            if (config.training_file.empty()) {
                return make_error("embedding task requires 'training_file' (triplet JSONL)", 400);
            }
            if (!(config.temperature > 0.0f)) {
                return make_error("temperature must be > 0", 400);
            }
            config.packing         = true;   // forced: design depends on packed attention isolation
            config.completion_only = false;  // not meaningful for embedding task
        }
        if (config.epochs < 1) {
            return make_error("'n_epochs' must be >= 1", 400);
        }
        if (!config.auto_lr && config.learning_rate <= 0.0f) {
            return make_error("'learning_rate' must be > 0", 400);
        }
        if (config.val_split < 0.0f || config.val_split >= 1.0f) {
            return make_error("'validation_split' must be in [0.0, 1.0)", 400);
        }
        if (const std::string opt_err = validate_optimizer_config(config); !opt_err.empty()) {
            return make_error(opt_err, 400);
        }
        if (config.ubatch_size < 0) {
            return make_error("'ubatch_size' must be >= 0 (0 = auto)", 400);
        }
        if (config.flash_attn < -1 || config.flash_attn > 1) {
            return make_error("'flash_attn' must be -1 (inherit), 0 (disabled), or 1 (enabled)", 400);
        }

        int tp_window = 0;
        if (tp_mode) {
            if (config.checkpoint_every_steps < 0) {
                return make_error("'checkpoint_every_steps' must be >= 0", 400);
            }
            if (const std::string why = tp_training_refusal_for_job(this->params, config, this->ctx_server.get_llama_context(), &tp_window); !why.empty()) {
                return make_error(why, why.find("not supported") != std::string::npos ? 501 : 400);
            }
        } else if (!config.lora_init.empty() || config.resume || config.checkpoint_every_steps != 0) {
            return make_error("'lora_init', 'resume' and 'checkpoint_every_steps' are for tensor-parallel jobs", 400);
        }

        if (tp_mode) {   // one job at a time, claimed before the job exists so a refused request leaves no record
            std::lock_guard<std::mutex> lock(training_ctx.mtx);
            if (training_ctx.is_training.load()) {
                return make_error("a training job is already running; tensor-parallel training runs one job at a time and does not queue", 409);
            }
            training_ctx.is_training.store(true);
        }

        // Create job
        std::string job_id = training_ctx.create_job(config);
        auto job = training_ctx.get_job(job_id);
        if (!job) {
            if (tp_mode) training_ctx.is_training.store(false);
            return make_error("Failed to create training job", 500);
        }

        // Persist to database
        const std::string primary_alias = this->params.model_alias.empty() ? std::string() : *this->params.model_alias.begin();
        db_training_job_upsert(this->db, job_to_json(*job), primary_alias);

        if (tp_mode) {
            auto * tctx = &this->training_ctx;
            auto * sctx = &this->ctx_server;
            auto * prm  = &this->params;
            auto * dbp  = this->db;
            std::thread([job, tctx, sctx, prm, dbp, tp_window]() {
                run_tp_training_job(job, tctx, sctx, prm, dbp, tp_window);
            }).detach();
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data   = safe_json_to_str(job_to_json(*job));
            return res;
        }

        // Atomically check if training is running and either queue or claim the slot.
        // This must be done under mtx to prevent TOCTOU race where two HTTP requests
        // both see is_training=false and both launch training threads.
        {
            std::lock_guard<std::mutex> lock(training_ctx.mtx);
            if (training_ctx.is_training.load()) {
                // Already running — queue this job
                job->set_status(training_job_status::QUEUED);

                {
                    std::lock_guard<std::mutex> qlock(training_ctx.queue_mtx);
                    if (training_ctx.job_queue.size() >= 100) {
                        std::lock_guard<std::mutex> jlock(training_ctx.jobs_mtx);
                        training_ctx.jobs.erase(job_id);
                        return make_error("Job queue is full (max 100)", 429);
                    }
                    job->queue_position = (int)training_ctx.job_queue.size();
                    training_ctx.job_queue.push_back(job_id);
                }

                auto res = std::make_unique<server_http_res>();
                res->status = 202;
                res->data = safe_json_to_str(job_to_json(*job));
                return res;
            }
            // Claim the training slot before releasing mtx — prevents races
            training_ctx.is_training.store(true);
        }

        // Launch background training thread (is_training is already true, so no other
        // HTTP request can launch a concurrent thread)
        auto * training_ctx_ptr = &this->training_ctx;
        auto * server_ctx_ptr   = &this->ctx_server;
        auto * params_ptr       = &this->params;
        auto * db_ptr           = this->db;

        std::thread train_thread([job, training_ctx_ptr, server_ctx_ptr, params_ptr, db_ptr]() {
            auto current_job = job;

            while (current_job) {
            // Execute the current job inside a lambda so early `return` statements
            // just exit the lambda, and the outer while loop can drain the queue.
            [&]() {
            auto job = current_job;

            job->set_status(training_job_status::RUNNING);
            job->started_at.store(now_unix());

            // Push start event
            {
                training_event ev;
                ev.type    = "job_start";
                ev.created = now_unix();
                ev.message = "Training job started";
                if (job->sse_queue) {
                    sse_push(job.get(), event_to_json(ev));
                }
                std::lock_guard<std::mutex> elock(job->events_mtx);
                job->events.push_back(ev);
            }

            // Free VRAM: unload all other models on the router before training
            std::vector<std::string> freed_models;
            if (job->config.free_vram) {
                const char * router_port_str = std::getenv("LLAMA_SERVER_ROUTER_PORT");
                if (router_port_str) {
                    int rport = std::atoi(router_port_str);
                    if (rport > 0) {
                        try {
                            httplib::Client cli("127.0.0.1", rport);
                            cli.set_connection_timeout(10, 0);
                            cli.set_read_timeout(120, 0); // models may take time to unload
                            auto result = cli.Post("/models/free-vram", "", "application/json");
                            if (result && result->status == 200) {
                                auto resp = json::parse(result->body);
                                for (const auto & m : resp.value("unloaded", json::array())) {
                                    freed_models.push_back(m.get<std::string>());
                                }
                                LOG_INF("training: freed VRAM by unloading %zu models\n", freed_models.size());
                            } else {
                                LOG_WRN("training: free-vram request failed (status %d)\n",
                                        result ? result->status : -1);
                            }
                        } catch (const std::exception & e) {
                            LOG_WRN("training: free-vram request failed: %s\n", e.what());
                        }
                    }
                }
            }

            // Enter training mode — drain inference slots
            if (!server_ctx_ptr->try_enter_training_mode(30)) {
                job->set_status(training_job_status::FAILED);
                job->set_error("Could not pause inference within timeout");
                job->finished_at.store(now_unix());
                training_ctx_ptr->is_training.store(false);
                if (job->sse_queue) {
                    training_event ev;
                    ev.type    = "failed";
                    ev.created = now_unix();
                    ev.message = job->get_error();
                    sse_push(job.get(), event_to_json(ev));
                    job->sse_queue->finish();
                }
                return;
            }

            // Determine LoRA vs full fine-tuning BEFORE reloading the model.
            // This matters because LoRA keeps base weights frozen (read-only), so
            // mmap can stay enabled — avoiding loading the entire model into RAM.
            // Full fine-tuning modifies base weights, so mmap must be disabled.
            bool use_lora = job->config.use_lora;
            {
                llama_model * model = server_ctx_ptr->get_model();
                if (model) {
                    const uint64_t n_params = llama_model_n_params(model);
                    // parameter + gradient + optimizer state (F32 equivalents): sgd 0, apollo ~0.02, lion / sgdm / dion ~1, adamw / adopt 2, adafactor ~0, adamw8bit / resqadam ~0.53, adamw4bit ~0.27, lion8bit ~0.26, lion4bit ~0.13
                    const std::string & on = job->config.optimizer;
                    const double tensors_per_param = on == "sgd" ? 2.0
                        : (on == "adafactor" || on == "apollo") ? 2.02
                        : (on == "lion" || on == "sgdm" || on == "dion") ? 3.0
                        : (on == "lion4bit") ? 2.13
                        : (on == "lion8bit") ? 2.26
                        : (on == "adamw4bit") ? 2.27
                        : (on == "adamw8bit" || on == "resqadam") ? 2.53
                        : 4.0;
                    const uint64_t training_bytes = n_params * tensors_per_param * sizeof(float);
                    const double training_gb = training_bytes / (1024.0 * 1024.0 * 1024.0);

                    const double max_training_gb = 32.0;
                    if (!use_lora && training_gb > max_training_gb) {
                        LOG_INF("training: model too large for full fine-tuning (%.0f GiB), "
                                "auto-selecting LoRA (rank=%d)\n",
                                training_gb, job->config.lora_rank);
                        use_lora = true;
                    }
                }
            }

            // Persist the final LoRA decision so the /save endpoint knows
            job->used_lora.store(use_lora);

            // Auto-enable gradient checkpointing for large models (>= 10B params).
            // The backward pass compute buffer scales with model size — a 14B Q4_K
            // model needs ~89 GB at n_ubatch=128 without checkpointing. With it,
            // activation memory drops ~30-50%, making training feasible on 96 GB GPUs.
            // TEMPORARILY DISABLED: testing if gradient checkpointing causes mmq.cu
            // crash on Blackwell (non-standard tensor layouts in recomputation subgraphs)
#if 0
            if (!job->config.gradient_checkpointing) {
                llama_model * model_gc = server_ctx_ptr->get_model();
                if (model_gc) {
                    const uint64_t n_params_gc = llama_model_n_params(model_gc);
                    const uint64_t threshold_10b = 10ULL * 1000 * 1000 * 1000;
                    if (n_params_gc >= threshold_10b) {
                        job->config.gradient_checkpointing = true;
                        LOG_INF("training: auto-enabling gradient checkpointing "
                                "(model has %.1fB params >= 10B threshold)\n",
                                n_params_gc / 1e9);
                    }
                }
            }
#endif

            // ---------------------------------------------------------------
            // Compute training context size BEFORE model reload.
            // This is critical: the model context must be resized for training
            // to avoid allocating huge KV caches and compute buffers.
            // E.g. Qwen3-14B default n_ctx=40960 → 12.8 GB KV + 140 GB compute
            // at 2048; resizing to 512 → 160 MB KV + manageable compute.
            // ---------------------------------------------------------------
            const int64_t DEFAULT_TRAIN_CTX = 512; // Matches finetune.cpp default; must be multiple of 256
            int64_t initial_train_n_ctx;

            // Use the actual loaded context size, not params->n_ctx which may be 0 (auto).
            // When n_ctx=0, llama.cpp uses the model's trained context (e.g. 40960 for Qwen3-14B).
            const int64_t actual_n_ctx = (int64_t)llama_n_ctx(server_ctx_ptr->get_llama_context());

            if (job->config.context_length > 0) {
                initial_train_n_ctx = job->config.context_length;
            } else if (actual_n_ctx > DEFAULT_TRAIN_CTX) {
                initial_train_n_ctx = DEFAULT_TRAIN_CTX;
                LOG_INF("training: auto-setting training context to %lld (model n_ctx=%lld is too large)\n",
                        (long long)initial_train_n_ctx, (long long)actual_n_ctx);
            } else {
                initial_train_n_ctx = actual_n_ctx;
            }

            // Reload model with training-compatible settings if needed.
            //
            // Required for ALL training modes:
            //   - f32 KV cache: OUT_PROD backward lacks F16 support
            //   - context resize: training uses much smaller context than inference
            //
            // Required for FULL fine-tuning only:
            //   - mmap off: base weights must be writable for gradient updates
            //
            // NOT required for LoRA:
            //   - mmap stays ON — base weights are frozen (read-only), only the
            //     separate F32 LoRA A/B matrices are updated. This avoids loading
            //     the entire model (potentially 30-50 GB) into physical RAM.
            //
            // Flash attention: FLASH_ATTN_EXT has a backward pass, so it can stay
            // enabled during training. This saves O(N²) memory vs materialized attention.
            bool model_reloaded = false;
            bool multi_window_mode = false;    // set during model reload: pack multiple windows per forward pass
            int64_t window_size = initial_train_n_ctx;  // training window size (always fixed, from config)
            int64_t multi_window_bin_size = 0; // bin size for multi-window (model n_ctx), 0 = not multi-window
            uint32_t n_batch_attn = 0;         // batch-parallel attention: number of windows in ne[3]
            int  train_n_ubatch = 512;  // will be set from training_params.n_ubatch after model reload
            common_params original_params = *params_ptr;

            {
                bool needs_mmap_off  = !use_lora && (params_ptr->load_mode == LLAMA_LOAD_MODE_MMAP || params_ptr->load_mode == LLAMA_LOAD_MODE_MMAP_MLOCK || params_ptr->load_mode == LLAMA_LOAD_MODE_AUTO);
                bool needs_f32_cache = (params_ptr->cache_type_k != GGML_TYPE_F32 ||
                                        params_ptr->cache_type_v != GGML_TYPE_F32);
                bool needs_ctx_resize = (actual_n_ctx != initial_train_n_ctx);

                // Embedding training always reloads: it hard-requires kv_unified
                // (packed bins carry many seq_ids in one stream — opt_embd_init
                // errors otherwise) and full-bin n_ubatch, both set below.
                const bool needs_embd_settings = job->config.task == "embedding";

                if (needs_mmap_off || needs_f32_cache || needs_ctx_resize || needs_embd_settings) {
                    std::string ctx_msg;
                    if (needs_ctx_resize) {
                        ctx_msg = ", n_ctx=" + std::to_string(actual_n_ctx) +
                                  "->" + std::to_string(initial_train_n_ctx);
                    }
                    LOG_INF("training: reloading model with training-compatible settings "
                            "(mmap=%s, cache=%s->f32%s)\n",
                            needs_mmap_off ? "on->off" : (use_lora ? "on(kept for LoRA)" : "off"),
                            needs_f32_cache ? "non-f32" : "f32",
                            ctx_msg.c_str());

                    common_params training_params = *params_ptr;
                    if (needs_mmap_off) {
                        training_params.load_mode = LLAMA_LOAD_MODE_NONE;
                    }
                    training_params.cache_type_k    = GGML_TYPE_F32;
                    training_params.cache_type_v    = GGML_TYPE_F32;

                    // Training only needs 1 slot (no parallel requests during training).
                    // This prevents the server from multiplying n_ctx by n_parallel,
                    // which would give us a larger context than requested.
                    training_params.n_parallel = 1;

                    // Unified KV cache: all sequences share one cache with seq_id masking.
                    // Required for packed training data (multiple sequences per bin).
                    // Without this, the KV cache path creates a per-stream mask with
                    // ne[3]=n_seqs_unq but K from cache has ne[3]=1, causing a dimension
                    // mismatch in ggml_soft_max_ext (mask->ne[1] < a->ne[1]).
                    training_params.kv_unified = true;

                    // Determine training micro-batch size (n_ubatch).
                    // Larger n_ubatch = fewer forward/backward passes per sample = higher
                    // GPU utilization and throughput, but more VRAM for compute buffers.
                    if (job->config.ubatch_size > 0) {
                        training_params.n_ubatch = job->config.ubatch_size;
                        LOG_INF("training: using user-specified n_ubatch=%d\n",
                                training_params.n_ubatch);
                    } else {
                        // Auto-scale based on FREE GPU memory, not just model size.
                        // Training compute buffers scale ~linearly with ubatch: each
                        // doubling of ubatch adds ~1-2 GiB for typical models.
                        // Target: use ~80% of free VRAM for compute, leave 20% headroom.
                        llama_model * model_ub = server_ctx_ptr->get_model();
                        const double model_gib = model_ub
                            ? llama_model_size(model_ub) / (1024.0 * 1024.0 * 1024.0)
                            : 0.0;

                        // Query GPU memory to scale ubatch optimally.
                        double free_gib = 0.0;
                        auto * gpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
                        if (gpu_dev) {
                            size_t free_bytes = 0, total_bytes = 0;
                            ggml_backend_dev_memory(gpu_dev, &free_bytes, &total_bytes);
                            free_gib = free_bytes / (1024.0 * 1024.0 * 1024.0);
                        }

                        // Scale ubatch based on available memory:
                        // - Each ubatch token needs ~2-4 MB of compute buffer (model-dependent)
                        // - Target 60% of free memory for training compute buffers
                        // - The backward pass adds ~3-5x the forward buffer
                        int auto_ubatch;
                        if (free_gib > 60.0) {
                            auto_ubatch = 2048;  // plenty of VRAM
                        } else if (free_gib > 30.0) {
                            auto_ubatch = 1024;
                        } else if (free_gib > 15.0) {
                            auto_ubatch = 512;
                        } else if (free_gib > 8.0) {
                            auto_ubatch = 256;
                        } else {
                            auto_ubatch = 64;    // very tight on memory
                        }

                        training_params.n_ubatch = auto_ubatch;
                        LOG_INF("training: auto-scaled n_ubatch=%d (model %.1f GiB, %.1f GiB free)\n",
                                training_params.n_ubatch, model_gib, free_gib);
                    }

                    // Multi-window batch-parallel mode: when ubatch > training window,
                    // pack multiple equal-length windows into a single forward pass.
                    // Each window gets its own batch dimension (ne[3]) in attention,
                    // enabling true parallel computation via batched GEMM / batched FA.
                    //
                    // Multi-window and packing are mutually exclusive:
                    // - Multi-window: splits one long text into equal-size sliding windows,
                    //   uses batch-parallel attention (ne[3]) for independent per-window compute
                    // - Packing: bins varying-length sequences together, uses seq_id masking
                    //   in attention to prevent cross-sequence attention
                    // When packing is enabled, multi-window is disabled and ubatch is capped
                    // to context_length in the standard path below.
                    const bool multi_window = !job->config.packing &&
                                              (training_params.n_ubatch > (int)initial_train_n_ctx);

                    if (multi_window) {
                        // Each window is (window_size + 1) tokens: window_size for input
                        // plus 1 label-provider token for the packed dataset to derive
                        // next-token labels at every position.
                        const int64_t win_tokens = initial_train_n_ctx + 1;
                        int n_windows = training_params.n_ubatch / win_tokens;
                        if (n_windows < 2) {
                            n_windows = 2; // need at least 2 windows for batch benefit
                        }
                        int bin_size = n_windows * win_tokens;

                        // Model context = bin size. n_batch must also be set to bin_size
                        // so that model loading doesn't cap n_ubatch (it does
                        // n_ubatch = min(n_ubatch, n_batch)). Without this, n_ubatch
                        // gets capped to the server's default n_batch (2048).
                        training_params.n_ctx    = bin_size;
                        training_params.n_batch  = bin_size;
                        training_params.n_ubatch = bin_size;

                        LOG_INF("training: batch-parallel mode: window=%lld (+1 label=%lld), bin=%d (%d windows/bin)\n",
                                (long long)initial_train_n_ctx,
                                (long long)win_tokens,
                                bin_size, n_windows);
                    } else {
                        // Standard mode: clamp ubatch to window size, ensure divisibility
                        training_params.n_ubatch = std::min(training_params.n_ubatch,
                                                            (int)initial_train_n_ctx);
                        int ub = training_params.n_ubatch;
                        while (ub > 1 && ((int)initial_train_n_ctx % ub != 0)) {
                            ub--;
                        }
                        if (ub != training_params.n_ubatch) {
                            LOG_INF("training: adjusted n_ubatch %d->%d "
                                    "(must divide n_ctx_train=%lld)\n",
                                    training_params.n_ubatch, ub,
                                    (long long)initial_train_n_ctx);
                            training_params.n_ubatch = ub;
                        }

                        // Embedding task: the InfoNCE pooling indices are flat
                        // token indices spanning the whole bin, so the entire
                        // bin must be processed as ONE ubatch (opt_embd_init
                        // enforces n_ubatch == n_batch == bin size).
                        if (job->config.task == "embedding") {
                            training_params.n_ubatch = (int)initial_train_n_ctx;
                            LOG_INF("training: embedding task requires full-bin ubatch, "
                                    "n_ubatch=%d\n", training_params.n_ubatch);
                        }

                        if (needs_ctx_resize) {
                            training_params.n_ctx = initial_train_n_ctx;
                        }

                        // n_batch must be >= n_ubatch during model loading (context init
                        // caps n_ubatch to n_batch). Set to n_ctx so the full training
                        // context can be processed in a single micro-batch when requested.
                        training_params.n_batch = std::max(training_params.n_batch, (int)initial_train_n_ctx);
                    }

                    // Flash attention for training: MMA backward kernel (Turing+) is
                    // competitive with cuBLAS at ctx >= 1024 and faster at ctx >= 2048,
                    // plus saves ~1 GB VRAM. At ctx < 1024, cuBLAS is ~34% faster.
                    // Batch-parallel: FA sees per-window seq_len, not full bin_size.
                    const int64_t fa_ctx = multi_window
                        ? (initial_train_n_ctx + 1)  // per-window attention size
                        : initial_train_n_ctx;
                    if (job->config.flash_attn == 0) {
                        training_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                        LOG_INF("training: flash attention disabled by user override\n");
                    } else if (job->config.flash_attn == 1) {
                        training_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
                        LOG_INF("training: flash attention enabled by user override\n");
                    } else {
                        // Auto: enable FA for ctx >= 1024 (MMA backward competitive),
                        // disable for shorter contexts (cuBLAS backward is faster)
                        if (fa_ctx >= 1024) {
                            training_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
                            LOG_INF("training: flash attention enabled (ctx=%lld >= 1024, MMA backward)\n",
                                    (long long)fa_ctx);
                        } else {
                            training_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                            LOG_INF("training: flash attention disabled (ctx=%lld < 1024, cuBLAS backward faster)\n",
                                    (long long)fa_ctx);
                        }
                    }

                    // Embedding task: keep FA off unless explicitly requested —
                    // the InfoNCE backward path is validated with materialized
                    // attention, and CPU-only runs require FA disabled (FA
                    // backward on CPU needs F32 K/V and is unverified here).
                    if (job->config.task == "embedding" && job->config.flash_attn != 1) {
                        training_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
                        LOG_INF("training: flash attention disabled for embedding task "
                                "(set flash_attn=1 to override)\n");
                    }

                    if (!server_ctx_ptr->load_model(training_params)) {
                        job->set_status(training_job_status::FAILED);
                        job->set_error("Failed to reload model with training-compatible settings");
                        job->finished_at.store(now_unix());
                        server_ctx_ptr->exit_training_mode();
                        training_ctx_ptr->is_training.store(false);
                        if (job->sse_queue) {
                            training_event ev;
                            ev.type    = "failed";
                            ev.created = now_unix();
                            ev.message = job->get_error();
                            sse_push(job.get(), event_to_json(ev));
                            job->sse_queue->finish();
                        }
                        return;
                    }

                    model_reloaded = true;
                    multi_window_mode = multi_window;
                    if (multi_window) {
                        multi_window_bin_size = training_params.n_ctx;
                        n_batch_attn = training_params.n_ctx / (initial_train_n_ctx + 1);
                    }

                    // Reconcile: the server may adjust n_ctx (e.g. rounding for slots).
                    const int64_t loaded_n_ctx = (int64_t)llama_n_ctx(server_ctx_ptr->get_llama_context());
                    if (multi_window) {
                        // In multi-window mode, model n_ctx = bin_size. The window size stays fixed.
                        if (loaded_n_ctx != training_params.n_ctx) {
                            LOG_INF("training: note: requested model n_ctx=%d but server loaded n_ctx=%lld\n",
                                    training_params.n_ctx, (long long)loaded_n_ctx);
                        }
                    } else {
                        // Standard mode: model n_ctx = window size.
                        if (loaded_n_ctx != initial_train_n_ctx) {
                            LOG_INF("training: note: requested n_ctx=%lld but server loaded n_ctx=%lld\n",
                                    (long long)initial_train_n_ctx, (long long)loaded_n_ctx);
                            initial_train_n_ctx = loaded_n_ctx;
                            window_size = loaded_n_ctx;
                        }
                    }

                    LOG_INF("training: model reloaded with training-compatible settings\n");
                    // Use the actual post-loading n_ubatch, which may be capped by the
                    // server's model loading pipeline (e.g. min(server_n_batch, requested)).
                    // opt_init further overrides n_batch but preserves n_ubatch.
                    train_n_ubatch = (int)llama_n_ubatch(server_ctx_ptr->get_llama_context());
                }
            }

            // Install signal handlers for crash diagnostics
#ifndef _WIN32
            // Write to a file because stderr might not reach journald before process dies
            auto crash_logger = [](int sig) {
                const char * sig_name = "UNKNOWN";
                switch (sig) {
                    case SIGSEGV: sig_name = "SIGSEGV"; break;
                    case SIGABRT: sig_name = "SIGABRT"; break;
                    case SIGFPE:  sig_name = "SIGFPE";  break;
                    case SIGBUS:  sig_name = "SIGBUS";  break;
                    case SIGILL:  sig_name = "SIGILL";  break;
                }
                // Write to file directly (async-signal-safe)
                int fd = open("/tmp/llama-training-crash.log", O_WRONLY | O_CREAT | O_APPEND, 0644);
                if (fd >= 0) {
                    char buf[256];
                    int len = snprintf(buf, sizeof(buf), "TRAINING CRASH: signal=%s(%d) pid=%d\n",
                                       sig_name, sig, (int)getpid());
                    if (len > 0) write(fd, buf, len);
                    close(fd);
                }
                // Also try stderr
                fprintf(stderr, "training: FATAL SIGNAL %s(%d) received during training!\n", sig_name, sig);
                fflush(stderr);
                // Re-raise to get default handler
                signal(sig, SIG_DFL);
                raise(sig);
            };
            signal(SIGSEGV, crash_logger);
            signal(SIGABRT, crash_logger);
            signal(SIGFPE,  crash_logger);
            signal(SIGBUS,  crash_logger);
#endif

            // Install abort callback for better crash reporting
            // Note: abort() still fires after the callback, killing the process.
            // The systemd watchdog will restart the server in that case.
            auto prev_abort_cb = ggml_set_abort_callback([](const char * msg) {
                LOG_ERR("training: GGML_ASSERT/ABORT fired during training: %s\n", msg);
                LOG_ERR("training: The server process will terminate. "
                        "The systemd watchdog will restart it automatically.\n");
                // Also write to crash log file
                FILE * f = fopen("/tmp/llama-training-crash.log", "a");
                if (f) {
                    fprintf(f, "TRAINING ABORT: %s\n", msg);
                    fclose(f);
                }
                fflush(stderr);
                fflush(stdout);
            });

            // Track LoRA adapter created for training (needs cleanup after try/catch)
            llama_adapter_lora * training_lora = nullptr;

            try {
                llama_context * lctx = server_ctx_ptr->get_llama_context();
                llama_model   * model = server_ctx_ptr->get_model();

                if (!lctx || !model) {
                    throw std::runtime_error("Model or context became unavailable");
                }

                // ---------------------------------------------------------------
                // Shared setup: context params, LR, LoRA, optimizer
                // ---------------------------------------------------------------
                // Set up learning rate schedule
                lr_opt lr;
                lr.lr0          = job->config.learning_rate;
                lr.lr_min       = job->config.lr_min;
                lr.decay_epochs = job->config.lr_decay_epochs;
                lr.wd           = job->config.weight_decay;
                lr.epochs       = job->config.epochs;
                lr.init();

                // Determine optimizer type
                enum ggml_opt_optimizer_type opt_type = common_opt_get_optimizer(job->config.optimizer.c_str());

                // History must describe the effective window after server rounding.
                job->config.context_length = (int)window_size;

                // Log training mode (LoRA vs full was already decided before model reload)
                LOG_INF("training: mode=%s, model_size=%.1f GiB\n",
                        use_lora ? "LoRA" : "full",
                        llama_model_size(model) / (1024.0 * 1024.0 * 1024.0));

                // Create LoRA adapter if needed
                if (use_lora) {
                    LOG_INF("training: creating LoRA adapter (rank=%d, alpha=%.1f)\n",
                            job->config.lora_rank, job->config.lora_alpha);

                    // Respect explicit CPU placement. Merely registering a GPU
                    // backend does not mean this model is using that device.
                    ggml_backend_buffer_type_t lora_buft = nullptr;
                    if (params_ptr->n_gpu_layers != 0) {
                        auto * gpu_dev = params_ptr->devices.empty()
                            ? ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU)
                            : params_ptr->devices.front();
                        if (gpu_dev) {
                            lora_buft = ggml_backend_dev_buffer_type(gpu_dev);
                        }
                    }

                    llama_adapter_lora_set_train_dtype(job->config.adapter_dtype == "bf16" ? GGML_TYPE_BF16 : job->config.adapter_dtype == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32);
                    training_lora = llama_adapter_lora_create(
                        model,
                        job->config.lora_rank,
                        job->config.lora_alpha,
                        nullptr, 0, // null = target all linear layers
                        lora_buft); // nullptr keeps CPU-only training on CPU

                    if (!training_lora) {
                        throw std::runtime_error("Failed to create LoRA adapter");
                    }

                    float training_lora_scale = 1.0f;
                    int32_t rc = llama_set_adapters_lora(lctx, &training_lora, 1, &training_lora_scale);
                    if (rc != 0) {
                        throw std::runtime_error("Failed to attach LoRA adapter to context");
                    }

                    LOG_INF("training: LoRA adapter attached (rank=%d)\n",
                            job->config.lora_rank);
                }

                // ---------------------------------------------------------------
                // Branch: embedding task vs causal-LM task.
                //
                // The embedding path reuses everything set up above (training
                // model reload, LoRA decision + adapter, LR schedule, optimizer
                // type) and everything below the causal-LM block (save, S3
                // upload, preset registration, status/terminal events, cleanup).
                // The causal-LM block is kept at its original indentation.
                // ---------------------------------------------------------------
                if (job->config.task == "embedding") {
                    run_embedding_training(job.get(), lctx, model, use_lora, opt_type, lr,
                                           params_ptr, db_ptr, initial_train_n_ctx);
                } else {
                // === CAUSAL-LM PATH ===

                // Pre-tokenize for in-memory path (before OOM retry loop,
                // since source data is freed after tokenization and can't be re-tokenized)
                const bool use_streaming = !job->config.training_file.empty();
                const bool use_packing = job->config.packing;
                std::vector<llama_token> tokens;
                std::vector<std::vector<llama_token>> packed_sequences; // for packing mode

                if (!use_streaming) {
                    if (use_packing && !job->config.training_text.empty()) {
                        // Packing mode with text: tokenize full text, then split by EOS
                        // to get proper conversation boundaries. Splitting by newline would
                        // fragment ChatML conversations that contain embedded newlines
                        // within messages (e.g. "<|im_start|>system\nYou are..."),
                        // causing completion_only masking to fail on the fragments.
                        tokens = common_tokenize(lctx, job->config.training_text, true, true);
                        const auto * vocab = llama_model_get_vocab(model);
                        llama_token eos = llama_vocab_eos(vocab);
                        packed_sequences = split_tokens_by_eos(tokens, eos);
                        LOG_INF("training: packing mode: %zu sequences from text (split by EOS=%d)\n",
                                packed_sequences.size(), eos);
                    } else if (!job->config.training_text.empty()) {
                        tokens = common_tokenize(lctx, job->config.training_text, true, true);
                    } else {
                        tokens = job->config.training_tokens;
                        if (use_packing && !tokens.empty()) {
                            // Split pre-tokenized data by EOS for packing
                            const auto * vocab = llama_model_get_vocab(model);
                            llama_token eos = llama_vocab_eos(vocab);
                            packed_sequences = split_tokens_by_eos(tokens, eos);
                            LOG_INF("training: packing mode: %zu sequences from tokens (split by EOS=%d)\n",
                                    packed_sequences.size(), eos);
                        }
                    }

                    // Keep the original text for persisted job history and Repeat Last.
                    // Token-only sources cannot be edited by the text training form and
                    // can still release their redundant storage after tokenization.
                    job->config.training_tokens.clear();
                    job->config.training_tokens.shrink_to_fit();

                    LOG_INF("training: tokenized %zu tokens (%.1f MB)\n",
                            tokens.size(),
                            (tokens.size() * sizeof(llama_token)) / (1024.0 * 1024.0));
                    emit_log_event(job.get(), "Loaded " + std::to_string(tokens.size()) + " tokens for training");
                }

                // ---------------------------------------------------------------
                // OOM retry loop: if backward pass graph allocation fails (GPU OOM),
                // halve the training context each attempt and retry until it fits
                // or hits the 256-token minimum (GGML_PAD alignment boundary).
                //
                // In multi-window mode, train_n_ctx is the bin size (e.g. 8192).
                // On OOM, halve the bin size (fewer windows per bin) until it
                // reaches window_size, then fall back to standard mode.
                // ---------------------------------------------------------------
                // In multi-window mode, train_n_ctx is the BIN size (model n_ctx), not n_ubatch.
                // opt_init uses this as n_ctx_train to set n_batch, then n_ubatch < n_batch
                // gives opt_period > 1 for efficient sub-batching.
                int64_t train_n_ctx = multi_window_mode
                    ? multi_window_bin_size  // bin size (e.g. 4096)
                    : initial_train_n_ctx;
                const int MAX_OOM_RETRIES = 10; // halving from 256k→256 ≈ 10 steps

                for (int oom_attempt = 0; oom_attempt <= MAX_OOM_RETRIES; ++oom_attempt) {
                    if (oom_attempt > 0) {
                        llama_opt_cleanup(lctx);

                        if (multi_window_mode) {
                            // Halve windows, keep window size fixed
                            n_batch_attn /= 2;
                            if (n_batch_attn < 2) {
                                // Fell back to ≤1 window — disable batch-parallel
                                multi_window_mode = false;
                                n_batch_attn = 0;
                                train_n_ctx = window_size;
                                LOG_WRN("training: batch-parallel disabled (OOM fallback), "
                                        "using standard mode with n_ctx=%lld\n",
                                        (long long)train_n_ctx);
                            } else {
                                train_n_ctx = n_batch_attn * (window_size + 1);
                                LOG_WRN("training: OOM, reducing to %u windows (bin=%lld)\n",
                                        n_batch_attn, (long long)train_n_ctx);
                            }
                        } else {
                            train_n_ctx /= 2;
                        }

                        if (!multi_window_mode) {
                            // Align to 256 (GGML_PAD requirement)
                            train_n_ctx = std::max(train_n_ctx, (int64_t)256);
                            if (oom_attempt > 1 && train_n_ctx <= 256) {
                                throw std::runtime_error(
                                    "Training backward pass does not fit in GPU memory "
                                    "even with n_ctx_train=256, gradient_checkpointing=on. "
                                    "Model is too large for training on this GPU. "
                                    "Try setting a smaller 'ubatch_size' (e.g. 64).");
                            }
                        }

                        LOG_WRN("training: backward pass OOM, retrying with reduced "
                                "n_ctx_train=%lld%s (attempt %d)\n",
                                (long long)train_n_ctx,
                                multi_window_mode ? " (multi-window)" : "",
                                oom_attempt);
                        emit_log_event(job.get(),
                            "GPU OOM: retrying with n_ctx_train=" + std::to_string(train_n_ctx) +
                            " (attempt " + std::to_string(oom_attempt) + ")", "warn");
                    }

                    // Recalculate stride and min_tokens based on window size (not bin size)
                    int64_t stride = job->config.stride > 0
                        ? std::min((int64_t)job->config.stride, window_size / 2)
                        : window_size / 2;
                    const int64_t min_tokens = window_size + 1 + stride;
                    // Validate against the effective (possibly rounded) window,
                    // before allocating a training graph or attempting OOM retries.
                    if (!use_streaming && (int64_t)tokens.size() < min_tokens) {
                        throw std::runtime_error("Insufficient training data: got " +
                            std::to_string(tokens.size()) + " tokens; need at least " +
                            std::to_string(min_tokens) + " for context_length=" +
                            std::to_string(window_size) + ". Add more training text or reduce context_length (minimum 256).");
                    }

                    // Initialize optimizer with (possibly reduced) training context
                    struct llama_opt_params lopt_params{
                        /*n_ctx_train     =*/ (uint32_t)train_n_ctx,
                        /*param_filter    =*/ use_lora ? lora_only_param_filter : llama_opt_param_filter_all,
                        /*param_filter_ud =*/ nullptr,
                        /*get_opt_pars    =*/ common_opt_lr_pars,
                        /*get_opt_pars_ud =*/ &lr,
                        /*optimizer_type  =*/ opt_type,
                        /*gradient_checkpointing =*/ job->config.gradient_checkpointing,
                        /*max_grad_norm   =*/ job->config.max_grad_norm,
                        /*n_batch_attn    =*/ n_batch_attn,
                    };
                    lopt_params.master_weights      = job->config.master_weights == "fp32" ? GGML_OPT_MASTER_FP32 : GGML_OPT_MASTER_NONE;
                    lopt_params.sr_seed             = job->config.sr_seed;
                    lopt_params.resqadam_rank       = job->config.resqadam_rank;
                    lopt_params.cautious            = job->config.cautious;
                    lopt_params.train_low_precision = job->config.adapter_dtype != "f32";
                    lopt_params.cautious            = job->config.cautious;

                    if (oom_attempt > 0) {
                        LOG_INF("training: reinitializing optimizer with n_ctx_train=%lld\n",
                                (long long)train_n_ctx);
                    }
                    llama_opt_init(lctx, model, lopt_params);

                    if (job->config.max_grad_norm > 0.0f) {
                        LOG_INF("training: gradient clipping enabled (max_grad_norm=%.2f)\n",
                                job->config.max_grad_norm);
                    }

                    // =============================================================
                    // LR Finder phase (auto_lr): probe ~50 steps to find optimal LR
                    // =============================================================
                    if (job->config.auto_lr && !use_streaming) {
                        LOG_INF("training: auto LR finder starting (sweep 1e-7..1e-1, ~50 steps)\n");

                        // Emit SSE event
                        if (job->sse_queue) {
                            training_event ev;
                            ev.type    = "lr_finder";
                            ev.created = now_unix();
                            ev.message = "Finding optimal learning rate...";
                            sse_push(job.get(), event_to_json(ev));
                            std::lock_guard<std::mutex> elock(job->events_mtx);
                            job->events.push_back(ev);
                        }

                        // Snapshot trainable weights
                        auto * snapshot = llama_opt_snapshot_params(lctx);

                        // Create probe dataset (~50 steps worth of data)
                        const int64_t probe_steps = 50;
                        const int64_t probe_token_count = std::min(
                            (int64_t)tokens.size(),
                            probe_steps * window_size * 2 + window_size + 1);
                        ggml_opt_dataset_t probe_dataset = nullptr;

                        if (multi_window_mode && probe_token_count >= min_tokens) {
                            // Multi-window: create sliding windows and pack into bins
                            const auto * voc = llama_model_get_vocab(model);
                            llama_token pad = llama_vocab_pad(voc);
                            if (pad < 0) pad = 0;
                            std::vector<llama_token> probe_tokens(
                                tokens.begin(), tokens.begin() + probe_token_count);
                            auto windows = create_sliding_windows(probe_tokens, window_size, stride);
                            probe_dataset = common_opt_dataset_init_packed(lctx, windows, pad, job->config.completion_only, multi_window_bin_size);
                        } else if (use_packing && !packed_sequences.empty()) {
                            // Use first N sequences that fit ~probe_steps worth
                            const auto * voc = llama_model_get_vocab(model);
                            llama_token pad = llama_vocab_pad(voc);
                            if (pad < 0) pad = 0;
                            int64_t accum = 0;
                            std::vector<std::vector<llama_token>> probe_seqs;
                            for (const auto & seq : packed_sequences) {
                                probe_seqs.push_back(seq);
                                accum += (int64_t)seq.size();
                                if (accum >= probe_token_count) break;
                            }
                            probe_dataset = common_opt_dataset_init_packed(lctx, probe_seqs, pad, job->config.completion_only);
                        } else if (probe_token_count >= min_tokens) {
                            std::vector<llama_token> probe_tokens(
                                tokens.begin(), tokens.begin() + probe_token_count);
                            probe_dataset = training_dataset_init(
                                llama_model_get_vocab(model),
                                probe_tokens, train_n_ctx, stride, job->config.completion_only);
                        }

                        if (probe_dataset) {
                            int64_t probe_ndata = ggml_opt_dataset_ndata(probe_dataset);
                            ggml_opt_result_t probe_result = ggml_opt_result_init();

                            // Configure LR for finder: disable warmup/cosine, start at min
                            const float saved_lr0 = lr.lr0;

                            lr.warmup_steps = 0;
                            lr.use_cosine   = false;
                            lr.step         = 0;
                            lr.lr0          = 1e-7f;

                            // Set up finder state
                            lr_finder_state finder_state;
                            finder_state.lr = &lr;
                            s_lr_finder = &finder_state;

                            // Run probe epoch (all data goes to training, no eval split)
                            llama_opt_epoch(lctx, probe_dataset, probe_result, nullptr,
                                            probe_ndata, lr_finder_callback, nullptr);

                            s_lr_finder = nullptr;
                            ggml_opt_result_free(probe_result);
                            ggml_opt_dataset_free(probe_dataset);

                            if (ggml_opt_last_compute_status(llama_opt_get_context(lctx)) != GGML_STATUS_SUCCESS) {
                                llama_opt_free_snapshot(snapshot);
                                throw std::runtime_error("LR finder backend compute failed; training stopped without saving");
                            }

                            // Analyze loss curve to find optimal LR
                            float found_lr = lr_finder_analyze(finder_state.samples,
                                                               saved_lr0 > 0 ? saved_lr0 : 1e-5f);

                            LOG_INF("training: auto LR finder: optimal=%.2e "
                                    "(%zu samples, sweep 1e-7..1e-1)\n",
                                    found_lr, finder_state.samples.size());

                            {
                                char lr_buf[128];
                                snprintf(lr_buf, sizeof(lr_buf), "LR finder: optimal LR = %.2e", found_lr);
                                emit_log_event(job.get(), lr_buf);
                            }

                            // Log the loss curve for debugging
                            if (finder_state.samples.size() > 0) {
                                LOG_INF("training: LR finder curve: ");
                                for (size_t i = 0; i < finder_state.samples.size(); i += 5) {
                                    LOG_INF("  lr=%.2e loss=%.4f",
                                            finder_state.samples[i].first,
                                            finder_state.samples[i].second);
                                }
                                LOG_INF("\n");
                            }

                            // Restore weights and reset optimizer
                            llama_opt_restore_params(snapshot);
                            ggml_opt_reset(llama_opt_get_context(lctx), true);

                            // Configure real training with found LR + schedule
                            lr.lr0          = found_lr;
                            lr.lr_min       = found_lr / 10.0f;
                            lr.warmup_steps = (job->config.warmup_steps > 0)
                                            ? job->config.warmup_steps : 10;
                            lr.use_cosine   = true;
                            lr.step         = 0;

                            // Estimate total steps for cosine decay
                            // (rough: tokens / stride gives approx steps per epoch)
                            int64_t est_steps_per_epoch = std::max(
                                (int64_t)tokens.size() / std::max(stride, (int64_t)1), (int64_t)1);
                            lr.total_steps = (int)(est_steps_per_epoch * lr.epochs);

                            // Emit SSE event with found LR
                            if (job->sse_queue) {
                                training_event ev;
                                ev.type    = "lr_finder";
                                ev.created = now_unix();
                                char buf[128];
                                snprintf(buf, sizeof(buf), "Found optimal LR: %.2e", found_lr);
                                ev.message = buf;
                                sse_push(job.get(), event_to_json(ev));
                                std::lock_guard<std::mutex> elock(job->events_mtx);
                                job->events.push_back(ev);
                            }
                        } else {
                            LOG_WRN("training: auto LR finder skipped "
                                    "(insufficient data for probe dataset)\n");
                            // Fall back to configured LR with warmup only
                            lr.warmup_steps = (job->config.warmup_steps > 0)
                                            ? job->config.warmup_steps : 10;
                        }

                        llama_opt_free_snapshot(snapshot);

                    } else if (job->config.auto_lr && use_streaming) {
                        LOG_WRN("training: auto LR finder not supported with streaming mode, "
                                "using default LR=%.2e with warmup\n", lr.lr0);
                        lr.warmup_steps = (job->config.warmup_steps > 0)
                                        ? job->config.warmup_steps : 10;
                    } else {
                        // Default warmup: 100 steps unless user explicitly set warmup_steps.
                        // Without warmup, initial gradient updates at full LR often cause
                        // divergence, especially on quantized models (Q4/Q8).
                        const int default_warmup = 100;
                        lr.warmup_steps = (job->config.warmup_steps > 0)
                                        ? job->config.warmup_steps : default_warmup;
                        if (job->config.warmup_steps == 0) {
                            LOG_INF("training: auto-enabling warmup (%d steps)\n", default_warmup);
                        }
                    }

                    ggml_opt_result_t result_train = ggml_opt_result_init();
                    ggml_opt_result_t result_eval  = ggml_opt_result_init();
                    int64_t total_ndata_train = 0; // Track total across epochs (result resets each epoch)

                    s_active_job = job.get();
                    s_best_loss = 1e30;
                    s_diverge_count = 0;

                    // Early stopping state
                    const int early_stopping_patience =
                        job->config.auto_lr ? std::max(job->config.early_stopping_patience, 2)
                                            : job->config.early_stopping_patience;
                    double best_eval_loss = std::numeric_limits<double>::max();
                    int    patience_counter = 0;
                    const double min_delta = 0.001;
                    bool   lm_early_stopped = false;

                    // Helper lambda: extract metrics and push epoch_done event
                    auto finish_epoch = [&](int epoch) {
                        double train_loss = 0, train_unc = 0;
                        double eval_loss = 0, eval_unc = 0;
                        double accuracy = 0, acc_unc = 0;
                        int64_t ndata_train = 0, ndata_eval = 0;

                        // Use valid-only loss to exclude all-masked batches (completion-only training)
                        ggml_opt_result_loss_valid(result_train, &train_loss, &train_unc);
                        ggml_opt_result_ndata(result_train, &ndata_train);

                        if (result_eval) {
                            ggml_opt_result_loss_valid(result_eval, &eval_loss, &eval_unc);
                            ggml_opt_result_accuracy(result_eval, &accuracy, &acc_unc);
                            ggml_opt_result_ndata(result_eval, &ndata_eval);
                        }

                        {
                            std::lock_guard<std::mutex> mlock(job->state_mtx);
                            job->latest_metrics.train_loss     = train_loss;
                            job->latest_metrics.train_loss_unc = train_unc;
                            job->latest_metrics.eval_loss      = eval_loss;
                            job->latest_metrics.eval_loss_unc  = eval_unc;
                            job->latest_metrics.accuracy       = accuracy;
                            job->latest_metrics.accuracy_unc   = acc_unc;
                            job->latest_metrics.ndata_train    = ndata_train;
                            job->latest_metrics.ndata_eval     = ndata_eval;
                        }

                        {
                            training_event ev;
                            ev.type         = "epoch_done";
                            ev.created      = now_unix();
                            ev.epoch        = epoch;
                            ev.total_epochs = job->total_epochs.load();
                            {
                                std::lock_guard<std::mutex> mlock(job->state_mtx);
                                ev.metrics = job->latest_metrics;
                            }
                            if (job->sse_queue) {
                                sse_push(job.get(), event_to_json(ev));
                            }
                            std::lock_guard<std::mutex> elock(job->events_mtx);
                            job->events.push_back(ev);
                        }

                        total_ndata_train += ndata_train;

                        // Persist progress to database
                        db_training_job_update_progress(
                            db_ptr, job->id,
                            epoch + 1, lr.epochs,
                            job->current_batch.load(), job->total_batches.load(),
                            train_loss, eval_loss);

                        ggml_opt_result_reset(result_train);
                        ggml_opt_result_reset(result_eval);

                        LOG_INF("training: epoch %d/%d done, train_loss=%.4f, eval_loss=%.4f, accuracy=%.4f\n",
                                epoch + 1, lr.epochs, train_loss, eval_loss, accuracy);

                        {
                            char epoch_buf[256];
                            snprintf(epoch_buf, sizeof(epoch_buf),
                                     "Epoch %d/%d done: train_loss=%.4f, eval_loss=%.4f, accuracy=%.4f",
                                     epoch + 1, lr.epochs, train_loss, eval_loss, accuracy);
                            emit_log_event(job.get(), epoch_buf);
                        }

                        // Early stopping: check if eval loss has improved
                        if (early_stopping_patience > 0 && eval_loss > 0) {
                            if (eval_loss < best_eval_loss - min_delta) {
                                best_eval_loss = eval_loss;
                                patience_counter = 0;
                            } else {
                                patience_counter++;
                                LOG_INF("training: early stopping patience %d/%d "
                                        "(eval_loss=%.4f, best=%.4f)\n",
                                        patience_counter, early_stopping_patience,
                                        eval_loss, best_eval_loss);
                                if (patience_counter >= early_stopping_patience) {
                                    LOG_INF("training: early stopping triggered at epoch %d\n",
                                            epoch + 1);
                                    emit_log_event(job.get(),
                                        "Early stopping triggered at epoch " + std::to_string(epoch + 1) +
                                        " (eval_loss=" + std::to_string(eval_loss) +
                                        ", best=" + std::to_string(best_eval_loss) + ")", "warn");
                                    if (job->sse_queue) {
                                        training_event es_ev;
                                        es_ev.type    = "early_stopping";
                                        es_ev.created = now_unix();
                                        es_ev.epoch   = epoch;
                                        es_ev.message = "Early stopping: eval loss not improving";
                                        sse_push(job.get(), event_to_json(es_ev));
                                        std::lock_guard<std::mutex> el(job->events_mtx);
                                        job->events.push_back(es_ev);
                                    }
                                    lm_early_stopped = true;
                                }
                            }
                        } else if (early_stopping_patience > 0 && train_loss > 0) {
                            // No eval split — fall back to tracking train_loss
                            if (train_loss < best_eval_loss - min_delta) {
                                best_eval_loss = train_loss;
                                patience_counter = 0;
                            } else {
                                patience_counter++;
                                LOG_INF("training: early stopping patience %d/%d "
                                        "(train_loss=%.4f, best=%.4f)\n",
                                        patience_counter, early_stopping_patience,
                                        train_loss, best_eval_loss);
                                if (patience_counter >= early_stopping_patience) {
                                    LOG_INF("training: early stopping triggered at epoch %d\n",
                                            epoch + 1);
                                    // Do not set cancel_requested here: that would
                                    // make the job report CANCELLED and skip the
                                    // shared save block. Instead flag the loop to
                                    // stop so the best/last weights are written.
                                    lm_early_stopped = true;
                                }
                            }
                        }
                    };

                    try {
                        // ---------------------------------------------------------------
                        // Branch: streaming file path vs in-memory path
                        // ---------------------------------------------------------------
                        if (use_streaming) {
                            // === STREAMING FILE PATH ===
                            std::string file_path = job->config.training_file;
                            int64_t chunk_size = job->config.chunk_tokens;
                            if (chunk_size <= 0) {
                                // Default 64M tokens per chunk — large enough to fit most datasets
                                // in a single chunk, avoiding per-chunk overhead (dataset creation,
                                // eval split, tok/s ramp-up). Memory cost: ~256MB for 64M tokens.
                                chunk_size = 64 * 1024 * 1024;
                            }
                            chunk_size = std::max(chunk_size, min_tokens);

                            LOG_INF("training: streaming mode from file '%s' (chunk_size=%lld, window=%lld%s)\n",
                                    file_path.c_str(), (long long)chunk_size, (long long)window_size,
                                    multi_window_mode ? (", bin=" + std::to_string(train_n_ctx)).c_str() : "");

                            s_total_batches_override = 0; // unknown total for streaming
                            s_tokens_per_batch = train_n_ubatch;
                            s_training_start_us = ggml_time_us();
                            s_job_start_us = s_training_start_us;
                            s_total_train_tokens = 0;
                            s_train_elapsed_us = 0;
                            s_last_train_batch_us = 0;
                            s_lr_ptr = &lr;

                            // Open JSONL metrics log (append mode for crash safety)
                            {
                                std::string log_path;
                                if (!job->config.save_path.empty()) {
                                    log_path = job->config.save_path + ".metrics.jsonl";
                                } else {
                                    std::string prefix = use_lora ? "lora-" : "finetune-";
                                    log_path = prefix + job->id + ".metrics.jsonl";
                                    if (!params_ptr->models_dir.empty()) {
                                        log_path = params_ptr->models_dir + "/" + log_path;
                                    }
                                }
                                s_metrics_log = fopen(log_path.c_str(), "a");
                                if (s_metrics_log) {
                                    LOG_INF("training: metrics log → %s\n", log_path.c_str());
                                    job->metrics_log_path = log_path;
                                } else {
                                    LOG_WRN("training: failed to open metrics log '%s': %s\n",
                                            log_path.c_str(), strerror(errno));
                                }
                            }

                            for (lr.epoch = 0; lr.epoch < lr.epochs; ++lr.epoch) {
                                if (job->cancel_requested.load() || lm_early_stopped) {
                                    break;
                                }

                                job->current_epoch.store(lr.epoch);
                                job->current_batch.store(0);
                                s_batch_offset = 0;
                                s_training_start_us = ggml_time_us(); // reset per-epoch tok/s baseline
                                s_last_train_batch_us = 0;           // reset elapsed tracking for new epoch

                                {
                                    training_event ev;
                                    ev.type    = "epoch_start";
                                    ev.created = now_unix();
                                    ev.epoch   = lr.epoch;
                                    ev.message = "Epoch " + std::to_string(lr.epoch + 1) + "/" +
                                                 std::to_string(lr.epochs) + " (streaming)";
                                    if (job->sse_queue) {
                                        sse_push(job.get(), event_to_json(ev));
                                    }
                                    std::lock_guard<std::mutex> elock(job->events_mtx);
                                    job->events.push_back(ev);
                                }

                                float val_split = job->config.val_split;
                                bool cancelled = false;

                                // For packing mode, pass EOS as line delimiter so
                                // split_tokens_by_eos can find sequence boundaries
                                llama_token stream_eos = -1;
                                if (use_packing) {
                                    const auto * voc = llama_model_get_vocab(model);
                                    stream_eos = llama_vocab_eos(voc);
                                }

                                int64_t epoch_tokens = stream_tokenize_file(
                                    lctx, file_path, chunk_size, window_size,
                                    [&](std::vector<llama_token> & chunk_tokens) -> bool {
                                        if (job->cancel_requested.load()) {
                                            cancelled = true;
                                            return false;
                                        }

                                        if ((int64_t)chunk_tokens.size() < min_tokens) {
                                            LOG_WRN("training: skipping small chunk (%zu tokens < %lld min)\n",
                                                    chunk_tokens.size(), (long long)min_tokens);
                                            return true;
                                        }

                                        ggml_opt_dataset_t dataset;
                                        if (multi_window_mode) {
                                            // Multi-window: create sliding windows and pack
                                            const auto * voc = llama_model_get_vocab(model);
                                            llama_token pad = llama_vocab_pad(voc);
                                            if (pad < 0) pad = 0;
                                            auto windows = create_sliding_windows(chunk_tokens, window_size, stride);
                                            dataset = common_opt_dataset_init_packed(lctx, windows, pad, job->config.completion_only, multi_window_bin_size);
                                            if (!dataset) {
                                                LOG_WRN("training: multi-window packed dataset empty for streaming chunk, skipping\n");
                                                return true;
                                            }
                                        } else if (use_packing) {
                                            const auto * voc = llama_model_get_vocab(model);
                                            llama_token eos = llama_vocab_eos(voc);
                                            llama_token pad = llama_vocab_pad(voc);
                                            if (pad < 0) pad = 0;
                                            auto seqs = split_tokens_by_eos(chunk_tokens, eos);
                                            dataset = common_opt_dataset_init_packed(lctx, seqs, pad, job->config.completion_only);
                                            if (!dataset) {
                                                LOG_WRN("training: packed dataset empty for streaming chunk, skipping\n");
                                                return true;
                                            }
                                        } else {
                                            dataset = training_dataset_init(
                                                llama_model_get_vocab(model),
                                                chunk_tokens, train_n_ctx, stride, job->config.completion_only);
                                            if (!dataset) {
                                                LOG_WRN("training: streaming chunk too small for n_ctx_train=%lld, skipping\n",
                                                        (long long)train_n_ctx);
                                                return true;
                                            }
                                        }
                                        int64_t chunk_ndata = ggml_opt_dataset_ndata(dataset);
                                        int64_t idata_split = chunk_ndata * (1.0f - val_split);
                                        if (idata_split == 0 && chunk_ndata > 0) {
                                            idata_split = 1;
                                        }

                                        LOG_INF("training: streaming chunk (%zu tokens, %lld samples)\n",
                                                chunk_tokens.size(), (long long)chunk_ndata);

                                        llama_opt_epoch(lctx, dataset, result_train, result_eval,
                                                        idata_split,
                                                        training_epoch_callback,
                                                        training_epoch_callback);

                                        if (ggml_opt_last_compute_status(llama_opt_get_context(lctx)) != GGML_STATUS_SUCCESS) {
                                            ggml_opt_dataset_free(dataset);
                                            throw std::runtime_error("Training backend compute failed; refusing to save partial weights");
                                        }

                                        // Accumulate training batches only (matches ibatch units in callback)
                                        const int64_t stream_ubatch_per_ctx = std::max((int64_t)1, train_n_ctx / train_n_ubatch);
                                        s_batch_offset += idata_split * stream_ubatch_per_ctx;
                                        ggml_opt_dataset_free(dataset);
                                        return true;
                                    },
                                    stream_eos);

                                if (epoch_tokens < 0) {
                                    throw std::runtime_error("Failed to read training file: " + file_path);
                                }
                                if (cancelled) {
                                    break;
                                }

                                finish_epoch(lr.epoch);
                            }

                        } else {
                            // === IN-MEMORY PATH ===

                            // Determine chunk size for training data.
                            const int64_t AUTO_CHUNK_THRESHOLD = 8 * 1024 * 1024;
                            const int64_t AUTO_CHUNK_SIZE      = 8 * 1024 * 1024;

                            int64_t chunk_tokens_count = job->config.chunk_tokens;
                            if (chunk_tokens_count <= 0) {
                                if ((int64_t)tokens.size() > AUTO_CHUNK_THRESHOLD) {
                                    chunk_tokens_count = AUTO_CHUNK_SIZE;
                                    LOG_INF("training: large dataset (%zu tokens, %.1f MB), "
                                            "auto-enabling chunking (%lld tokens/chunk)\n",
                                            tokens.size(),
                                            (tokens.size() * sizeof(llama_token)) / (1024.0 * 1024.0),
                                            (long long)chunk_tokens_count);
                                } else {
                                    chunk_tokens_count = (int64_t)tokens.size();
                                }
                            }
                            chunk_tokens_count = std::max(chunk_tokens_count, min_tokens);

                            // Build chunk boundaries with window overlap
                            std::vector<int64_t> chunk_starts;
                            for (int64_t start = 0; start + min_tokens <= (int64_t)tokens.size();
                                 start += chunk_tokens_count - window_size) {
                                chunk_starts.push_back(start);
                            }
                            if (chunk_starts.empty()) {
                                chunk_starts.push_back(0);
                            }

                            // Pre-compute total ndata across all chunks.
                            // In multi-window mode, ndata = #bins (each bin has multiple windows).
                            // In standard mode, ndata = #windows (each window is one sample).
                            int64_t total_ndata = 0;
                            if (multi_window_mode) {
                                // Estimate: total_windows / windows_per_bin
                                int64_t total_windows = 0;
                                for (auto start : chunk_starts) {
                                    int64_t end = std::min(start + chunk_tokens_count, (int64_t)tokens.size());
                                    int64_t chunk_len = end - start;
                                    int64_t chunk_windows = (chunk_len - window_size) / stride;
                                    if (chunk_windows > 0) {
                                        total_windows += chunk_windows;
                                    }
                                }
                                // Each window is ~(window_size+1) tokens, bins are train_n_ctx tokens.
                                // The actual bin count depends on packing, but this is a good estimate.
                                const int64_t windows_per_bin = std::max((int64_t)1, train_n_ctx / (window_size + 1));
                                total_ndata = (total_windows + windows_per_bin - 1) / windows_per_bin;
                            } else {
                                for (auto start : chunk_starts) {
                                    int64_t end = std::min(start + chunk_tokens_count, (int64_t)tokens.size());
                                    int64_t chunk_len = end - start;
                                    int64_t chunk_ndata = (chunk_len - window_size - 1) / stride;
                                    if (chunk_ndata > 0) {
                                        total_ndata += chunk_ndata;
                                    }
                                }
                            }

                            if (chunk_starts.size() > 1) {
                                LOG_INF("training: chunked mode: %zu chunks of ~%lld tokens (window=%lld%s)\n",
                                        chunk_starts.size(), (long long)chunk_tokens_count,
                                        (long long)window_size,
                                        multi_window_mode ? ", multi-window" : "");
                            }

                            // total_ndata = dataset samples (bins in multi-window, windows otherwise).
                            // ubatch_per_ctx = sub-batches per bin (opt_epoch splits each bin).
                            // Multiply by training fraction since ibatch_max in callbacks
                            // only counts training data (not eval split).
                            const int64_t ubatch_per_ctx = std::max((int64_t)1, train_n_ctx / train_n_ubatch);
                            {
                                const int64_t total_train = (int64_t)(total_ndata * (1.0f - job->config.val_split));
                                s_total_batches_override = total_train * ubatch_per_ctx;
                            }

                            // tok/s tracking: each callback step processes n_ubatch tokens
                            s_tokens_per_batch = train_n_ubatch;
                            s_training_start_us = ggml_time_us();
                            s_job_start_us = s_training_start_us;
                            s_total_train_tokens = 0;
                            s_train_elapsed_us = 0;
                            s_last_train_batch_us = 0;
                            s_lr_ptr = &lr;

                            // Open JSONL metrics log (append mode for crash safety)
                            if (!s_metrics_log) {
                                std::string log_path;
                                if (!job->config.save_path.empty()) {
                                    log_path = job->config.save_path + ".metrics.jsonl";
                                } else {
                                    std::string prefix = use_lora ? "lora-" : "finetune-";
                                    log_path = prefix + job->id + ".metrics.jsonl";
                                    if (!params_ptr->models_dir.empty()) {
                                        log_path = params_ptr->models_dir + "/" + log_path;
                                    }
                                }
                                s_metrics_log = fopen(log_path.c_str(), "a");
                                if (s_metrics_log) {
                                    LOG_INF("training: metrics log → %s\n", log_path.c_str());
                                    job->metrics_log_path = log_path;
                                } else {
                                    LOG_WRN("training: failed to open metrics log '%s': %s\n",
                                            log_path.c_str(), strerror(errno));
                                }
                            }

                            for (lr.epoch = 0; lr.epoch < lr.epochs; ++lr.epoch) {
                                if (job->cancel_requested.load() || lm_early_stopped) {
                                    break;
                                }

                                job->current_epoch.store(lr.epoch);
                                job->current_batch.store(0);
                                s_batch_offset = 0;
                                s_training_start_us = ggml_time_us(); // reset per-epoch tok/s baseline
                                s_last_train_batch_us = 0;           // reset elapsed tracking for new epoch

                                {
                                    training_event ev;
                                    ev.type    = "epoch_start";
                                    ev.created = now_unix();
                                    ev.epoch   = lr.epoch;
                                    ev.message = "Epoch " + std::to_string(lr.epoch + 1) + "/" + std::to_string(lr.epochs);
                                    if (chunk_starts.size() > 1) {
                                        ev.message += " (" + std::to_string(chunk_starts.size()) + " chunks)";
                                    }
                                    if (job->sse_queue) {
                                        sse_push(job.get(), event_to_json(ev));
                                    }
                                    std::lock_guard<std::mutex> elock(job->events_mtx);
                                    job->events.push_back(ev);
                                }

                                for (size_t ichunk = 0; ichunk < chunk_starts.size(); ++ichunk) {
                                    if (job->cancel_requested.load()) {
                                        break;
                                    }

                                    int64_t start = chunk_starts[ichunk];
                                    int64_t end   = std::min(start + chunk_tokens_count, (int64_t)tokens.size());

                                    std::vector<llama_token> chunk(tokens.begin() + start, tokens.begin() + end);

                                    ggml_opt_dataset_t dataset;
                                    if (multi_window_mode) {
                                        // Multi-window: create sliding windows and pack into bins
                                        const auto * voc = llama_model_get_vocab(model);
                                        llama_token pad = llama_vocab_pad(voc);
                                        if (pad < 0) pad = 0;
                                        auto windows = create_sliding_windows(chunk, window_size, stride);
                                        dataset = common_opt_dataset_init_packed(lctx, windows, pad, job->config.completion_only, multi_window_bin_size);
                                        if (!dataset) {
                                            LOG_WRN("training: multi-window packed dataset empty for chunk %zu, skipping\n", ichunk);
                                            continue;
                                        }
                                    } else if (use_packing && !packed_sequences.empty()) {
                                        // Packing mode: select sequences whose tokens fall within this chunk
                                        const auto * voc = llama_model_get_vocab(model);
                                        llama_token pad = llama_vocab_pad(voc);
                                        if (pad < 0) pad = 0; // fallback if no pad token
                                        if (chunk_starts.size() == 1) {
                                            // Single chunk: use all packed sequences
                                            dataset = common_opt_dataset_init_packed(lctx, packed_sequences, pad, job->config.completion_only);
                                        } else {
                                            // Multi-chunk: select pre-split sequences that fall within this chunk's token range
                                            std::vector<std::vector<llama_token>> chunk_seqs;
                                            int64_t pos = 0;
                                            for (const auto & seq : packed_sequences) {
                                                int64_t seq_end = pos + (int64_t)seq.size();
                                                // Include sequence if it overlaps with this chunk's range
                                                if (seq_end > start && pos < end) {
                                                    chunk_seqs.push_back(seq);
                                                }
                                                pos = seq_end;
                                            }
                                            dataset = common_opt_dataset_init_packed(lctx, chunk_seqs, pad, job->config.completion_only);
                                        }
                                        if (!dataset) {
                                            LOG_WRN("training: packed dataset empty for chunk %zu, skipping\n", ichunk);
                                            continue;
                                        }
                                    } else {
                                        dataset = training_dataset_init(
                                            llama_model_get_vocab(model),
                                            chunk, train_n_ctx, stride, job->config.completion_only);
                                        if (!dataset) {
                                            LOG_WRN("training: chunk %zu too small for n_ctx_train=%lld, skipping\n",
                                                    ichunk, (long long)train_n_ctx);
                                            continue;
                                        }
                                    }
                                    int64_t chunk_ndata = ggml_opt_dataset_ndata(dataset);
                                    int64_t idata_split = chunk_ndata * (1.0f - job->config.val_split);
                                    // Ensure at least 1 training sample (with very few data
                                    // points, floor() can send everything to eval).
                                    if (idata_split == 0 && chunk_ndata > 0) {
                                        idata_split = 1;
                                    }

                                    if (chunk_starts.size() > 1) {
                                        LOG_INF("training: epoch %d/%d chunk %zu/%zu (%lld tokens, %lld samples)\n",
                                                lr.epoch + 1, lr.epochs,
                                                ichunk + 1, chunk_starts.size(),
                                                (long long)(end - start), (long long)chunk_ndata);
                                    }

                                    llama_opt_epoch(lctx, dataset, result_train, result_eval,
                                                    idata_split,
                                                    training_epoch_callback,
                                                    training_epoch_callback);

                                    if (ggml_opt_last_compute_status(llama_opt_get_context(lctx)) != GGML_STATUS_SUCCESS) {
                                        ggml_opt_dataset_free(dataset);
                                        throw std::runtime_error("Training backend compute failed; refusing to save partial weights");
                                    }

                                    // Accumulate training batches only (not eval split).
                                    // ibatch in the callback counts training micro-batches,
                                    // so s_batch_offset must match that unit.
                                    s_batch_offset += idata_split * ubatch_per_ctx;
                                    ggml_opt_dataset_free(dataset);
                                }

                                // After first epoch, correct the estimated total with actual
                                // training batch count (packing estimate can overshoot 10-20%).
                                if (lr.epoch == 0 && s_total_batches_override > 0) {
                                    const int64_t actual = job->current_batch.load();
                                    if (actual > 0 && actual != s_total_batches_override) {
                                        LOG_INF("training: corrected total batches/epoch: %lld (was %lld estimated)\n",
                                                (long long)actual, (long long)s_total_batches_override);
                                        s_total_batches_override = actual;
                                    }
                                }

                                finish_epoch(lr.epoch);
                            }
                        } // end streaming vs in-memory branch

                        // Check for silent failure: if training "completed" but processed
                        // zero data, it likely means output_reserve failed (can't allocate
                        // output buffer for n_ctx outputs). Trigger OOM retry which will
                        // cleanup, reduce context, and reinitialize.
                        {
                            // Use total_ndata_train (accumulated across epochs) instead of
                            // result_train->ndata, which was reset to 0 after each epoch.
                            if (total_ndata_train == 0 && !job->cancel_requested.load()) {
                                LOG_WRN("training: zero training samples processed "
                                        "(n_ctx_train=%lld), triggering OOM retry\n",
                                        (long long)train_n_ctx);
                                s_active_job = nullptr;
                                s_batch_offset = 0;
                                s_total_batches_override = 0;
                                s_tokens_per_batch = 0;
                                s_training_start_us = 0;
                                s_job_start_us = 0;
                                s_total_train_tokens = 0;
                                s_train_elapsed_us = 0;
                                s_last_train_batch_us = 0;
                                if (s_metrics_log) { fclose(s_metrics_log); s_metrics_log = nullptr; }
                                s_lr_ptr = nullptr;
                                ggml_opt_result_free(result_train);
                                ggml_opt_result_free(result_eval);
                                if (use_streaming) {
                                    throw std::runtime_error(
                                        "No trainable samples in the training file for context_length=" +
                                        std::to_string(window_size) +
                                        ". Check the dataset format, add more text, or reduce context_length (minimum 256).");
                                }
                                // Let the OOM retry at the top of the loop handle
                                // cleanup and context reduction (avoids double cleanup).
                                if (oom_attempt < MAX_OOM_RETRIES) {
                                    continue;
                                }
                                throw std::runtime_error(
                                    "Training completed with zero data processed after all retry attempts. "
                                    "The output buffer could not be allocated.");
                            }
                        }

                        // Training succeeded — clean up and break out of retry loop
                        s_active_job = nullptr;
                        s_batch_offset = 0;
                        s_total_batches_override = 0;
                        s_tokens_per_batch = 0;
                        s_training_start_us = 0;
                        s_job_start_us = 0;
                        s_total_train_tokens = 0;
                        s_train_elapsed_us = 0;
                        s_last_train_batch_us = 0;
                        if (s_metrics_log) { fclose(s_metrics_log); s_metrics_log = nullptr; }
                        s_lr_ptr = nullptr;
                        ggml_opt_result_free(result_train);
                        ggml_opt_result_free(result_eval);
                        break; // success, exit OOM retry loop

                    } catch (const std::runtime_error & e) {
                        // Clean up this attempt's state
                        s_active_job = nullptr;
                        s_batch_offset = 0;
                        s_total_batches_override = 0;
                        s_tokens_per_batch = 0;
                        s_training_start_us = 0;
                        s_job_start_us = 0;
                        s_total_train_tokens = 0;
                        s_train_elapsed_us = 0;
                        s_last_train_batch_us = 0;
                        if (s_metrics_log) { fclose(s_metrics_log); s_metrics_log = nullptr; }
                        s_lr_ptr = nullptr;
                        ggml_opt_result_free(result_train);
                        ggml_opt_result_free(result_eval);

                        // Check if this is a GPU OOM error that we can retry
                        std::string err_msg(e.what());
                        if (err_msg.find("allocation failed") != std::string::npos &&
                            oom_attempt < MAX_OOM_RETRIES) {
                            LOG_WRN("training: GPU OOM detected: %s\n", e.what());
                            continue; // retry with smaller context
                        }

                        throw; // non-OOM error or final attempt, rethrow
                    }
                } // end OOM retry loop
                } // end causal-LM path (else branch of the embedding-task dispatch)

                // Auto-save trained weights if training completed (not cancelled).
                // This MUST happen before model reload, which destroys in-memory weights.
                if (!job->cancel_requested.load()) {
                    // Determine save path: prefer config, then models_dir, then model's directory
                    std::string save_path = job->config.save_path;
                    if (save_path.empty()) {
                        std::string prefix = use_lora ? "lora-" : "finetune-";
                        if (job->config.task == "embedding") {
                            // Embedding jobs with a val split save the best-MRR
                            // checkpoint (restored in run_embedding_training);
                            // without one, last-epoch weights are saved as-is.
                            prefix = "embed-" + prefix; // embed-lora- / embed-finetune-
                        }
                        std::string filename = prefix + job->id + ".gguf";

                        if (!params_ptr->models_dir.empty()) {
                            save_path = params_ptr->models_dir + "/" + filename;
                        } else if (!params_ptr->model.path.empty()) {
                            // Derive save directory from model path (child workers lack --models-dir)
                            std::string model_dir = params_ptr->model.path;
                            auto slash = model_dir.rfind('/');
                            if (slash != std::string::npos) {
                                save_path = model_dir.substr(0, slash + 1) + filename;
                            } else {
                                save_path = filename;
                            }
                        } else {
                            save_path = filename;
                        }
                    }

                    bool saved = false;
                    if (training_lora) {
                        // LoRA: save only the small adapter (not the full model)
                        LOG_INF("training: saving LoRA adapter to '%s'\n", save_path.c_str());
                        saved = llama_adapter_lora_save(training_lora, model, save_path.c_str());
                    } else {
                        // Full fine-tuning: save the modified model weights.
                        // Must happen NOW — model reload below will overwrite trained weights.
                        llama_model * save_model = server_ctx_ptr->get_model();
                        if (save_model) {
                            LOG_INF("training: saving fine-tuned model to '%s'\n", save_path.c_str());
                            llama_model_save_to_file(save_model, save_path.c_str());
                            saved = true;
                        }
                    }

                    if (saved) {
                        LOG_INF("training: saved successfully to '%s'\n", save_path.c_str());
                        {
                            std::lock_guard<std::mutex> lock(job->state_mtx);
                            job->saved_path = save_path;
                        }
                        emit_log_event(job.get(), "Weights saved to " + save_path);
                    } else {
                        LOG_ERR("training: failed to save to '%s'\n", save_path.c_str());
                        emit_log_event(job.get(), "Failed to save weights to " + save_path, "error");
                    }

                    // Upload to S3 if configured
                    if (saved && !params_ptr->s3.endpoint.empty()) {
                        try {
                            s3_config s3cfg;
                            s3cfg.endpoint   = params_ptr->s3.endpoint;
                            s3cfg.region     = params_ptr->s3.region;
                            s3cfg.bucket     = params_ptr->s3.bucket;
                            s3cfg.access_key = params_ptr->s3.access_key;
                            s3cfg.secret_key = params_ptr->s3.secret_key;
                            s3cfg.key_prefix = params_ptr->s3.key_prefix;

                            s3_client client(s3cfg);

                            std::string filename = save_path;
                            auto slash_pos = filename.rfind('/');
                            if (slash_pos != std::string::npos) {
                                filename = filename.substr(slash_pos + 1);
                            }
                            std::string s3_key = s3cfg.key_prefix + "adapters/" + job->id + "/" + filename;

                            LOG_INF("training: uploading to S3 key '%s'\n", s3_key.c_str());
                            if (client.put_object(s3_key, save_path)) {
                                std::string uri = "s3://" + s3cfg.bucket + "/" + s3_key;
                                LOG_INF("training: uploaded to %s\n", uri.c_str());
                                {
                                    std::lock_guard<std::mutex> lock(job->state_mtx);
                                    job->s3_uri = uri;
                                }
                            } else {
                                LOG_WRN("training: failed to upload to S3 key: %s\n", s3_key.c_str());
                            }
                        } catch (const std::exception & e) {
                            LOG_WRN("training: S3 upload failed: %s\n", e.what());
                        }
                    }
                }

                // Register model preset on router (if running as a child under router)
                if (!job->saved_path.empty() && !job->cancel_requested.load()) {
                    const char * router_port_str = std::getenv("LLAMA_SERVER_ROUTER_PORT");
                    if (router_port_str) {
                        int router_port = std::atoi(router_port_str);
                        if (router_port > 0) {
                            try {
                                std::string alias = params_ptr->model_alias.empty() ? std::string() : *params_ptr->model_alias.begin();
                                if (alias.empty()) {
                                    // Fall back to model filename without extension
                                    std::string mp = params_ptr->model.path;
                                    auto slash = mp.find_last_of("/\\");
                                    alias = (slash != std::string::npos) ? mp.substr(slash + 1) : mp;
                                    auto dot = alias.rfind('.');
                                    if (dot != std::string::npos) {
                                        alias = alias.substr(0, dot);
                                    }
                                }
                                std::string pname = alias + "+lora-" + job->id;

                                json settings = json::object();
                                settings["model"] = params_ptr->model.path;
                                settings["lora"]  = job->saved_path;
                                if (params_ptr->n_ctx > 0) {
                                    settings["ctx-size"] = std::to_string(params_ptr->n_ctx);
                                }
                                if (params_ptr->n_gpu_layers > 0) {
                                    settings["n-gpu-layers"] = std::to_string(params_ptr->n_gpu_layers);
                                }

                                json body = {{"name", pname}, {"settings", settings}};

                                httplib::Client cli("127.0.0.1", router_port);
                                cli.set_connection_timeout(5, 0);
                                cli.set_read_timeout(5, 0);
                                auto result = cli.Put("/v1/models/presets",
                                                      body.dump(), "application/json");
                                if (result && result->status == 200) {
                                    LOG_INF("training: registered preset '%s' on router\n", pname.c_str());
                                    std::lock_guard<std::mutex> lock(job->state_mtx);
                                    job->preset_name = pname;
                                } else {
                                    LOG_WRN("training: failed to register preset on router (port %d, status %d)\n",
                                            router_port, result ? result->status : -1);
                                }
                            } catch (const std::exception & e) {
                                LOG_WRN("training: router preset registration failed: %s\n", e.what());
                            }
                        }
                    }
                }

                // Update job status
                if (job->cancel_requested.load()) {
                    job->set_status(training_job_status::CANCELLED);
                } else {
                    job->set_status(training_job_status::COMPLETED);
                }

            } catch (const std::exception & e) {
                s_active_job = nullptr;
                job->set_status(training_job_status::FAILED);
                job->set_error(e.what());
                LOG_ERR("training: job %s failed: %s\n", job->id.c_str(), e.what());
            }

            // Remove LoRA adapter from context if one was created for training.
            // The adapter memory itself is owned by the model (registered via
            // llama_adapter_lora_create) and will be freed when the model
            // is reloaded or destroyed.
            if (training_lora) {
                llama_context * lctx = server_ctx_ptr->get_llama_context();
                if (lctx) {
                    llama_set_adapters_lora(lctx, nullptr, 0, nullptr);
                }
                training_lora = nullptr;
            }

            // Free training optimizer state and restore inference-sized backend scheduler.
            // This releases gradient/momentum GPU memory and resizes the scheduler's
            // hash tables back to inference capacity.
            {
                llama_context * lctx = server_ctx_ptr->get_llama_context();
                if (lctx) {
                    llama_opt_cleanup(lctx);
                }
            }

            // Restore previous abort callback
            ggml_set_abort_callback(prev_abort_cb);

            job->finished_at.store(now_unix());

            // Persist final status to database
            db_training_job_update_status(
                db_ptr, job->id,
                server_training_routes::status_to_string(job->get_status()),
                job->finished_at.load(), job->get_error(),
                job->saved_path, job->s3_uri, job->preset_name,
                job->used_lora.load());

            // Restore original model settings if we reloaded for training
            if (model_reloaded) {
                LOG_INF("training: restoring original model settings...\n");
                if (!server_ctx_ptr->load_model(original_params)) {
                    LOG_ERR("training: CRITICAL - failed to restore original model settings! "
                            "Server may need manual restart.\n");
                } else {
                    LOG_INF("training: original model settings restored\n");
                }
            }

            // Exit training mode — re-enable inference
            server_ctx_ptr->exit_training_mode();
            training_ctx_ptr->is_training.store(false);

            // Restore VRAM: reload models that were unloaded before training
            if (!freed_models.empty()) {
                const char * router_port_str = std::getenv("LLAMA_SERVER_ROUTER_PORT");
                if (router_port_str) {
                    int rport = std::atoi(router_port_str);
                    if (rport > 0) {
                        try {
                            json models_list = json::array();
                            for (const auto & m : freed_models) {
                                models_list.push_back(m);
                            }
                            json body = {{"models", models_list}};
                            httplib::Client cli("127.0.0.1", rport);
                            cli.set_connection_timeout(10, 0);
                            cli.set_read_timeout(300, 0); // models may take time to load
                            auto result = cli.Post("/models/restore-vram",
                                                   body.dump(), "application/json");
                            if (result && result->status == 200) {
                                LOG_INF("training: restored VRAM — reloaded models\n");
                            } else {
                                LOG_WRN("training: restore-vram request failed (status %d)\n",
                                        result ? result->status : -1);
                            }
                        } catch (const std::exception & e) {
                            LOG_WRN("training: restore-vram request failed: %s\n", e.what());
                        }
                    }
                }
            }

            // Auto-load the trained LoRA adapter so it appears in /lora-adapters
            // and is immediately usable for inference (standalone mode).
            // Must happen after exit_training_mode() so the main loop can process the LOAD_LORA task.
            if (job->used_lora.load() && !job->saved_path.empty() &&
                job->get_status() == training_job_status::COMPLETED) {
                try {
                    json lora_req = json::array();
                    lora_req.push_back({{"path", job->saved_path}, {"scale", 1.0}});

                    const std::string host = params_ptr->hostnames.empty() ? std::string("127.0.0.1") : params_ptr->hostnames.front();
                    httplib::Client cli(host, params_ptr->port);
                    cli.set_connection_timeout(10, 0);
                    cli.set_read_timeout(30, 0);
                    auto result = cli.Post("/lora-adapters",
                                           lora_req.dump(), "application/json");
                    if (result && result->status == 200) {
                        LOG_INF("training: auto-loaded LoRA adapter '%s' for inference\n",
                                job->saved_path.c_str());
                    } else {
                        LOG_WRN("training: failed to auto-load LoRA adapter (status %d)\n",
                                result ? result->status : -1);
                    }
                } catch (const std::exception & e) {
                    LOG_WRN("training: failed to auto-load LoRA adapter: %s\n", e.what());
                }
            }

            // Push final event
            {
                training_event ev;
                ev.created = now_unix();
                training_job_status final_status = job->get_status();
                if (final_status == training_job_status::COMPLETED) {
                    ev.type    = "completed";
                    ev.message = "Training completed successfully";
                    {
                        std::lock_guard<std::mutex> mlock(job->state_mtx);
                        ev.metrics = job->latest_metrics;
                    }
                } else if (final_status == training_job_status::CANCELLED) {
                    ev.type    = "cancelled";
                    ev.message = "Training was cancelled";
                } else {
                    ev.type    = "failed";
                    ev.message = "Training failed: " + job->get_error();
                }

                if (job->sse_queue) {
                    sse_push(job.get(), event_to_json(ev));
                    job->sse_queue->finish();
                }
                std::lock_guard<std::mutex> elock(job->events_mtx);
                job->events.push_back(ev);
            }
            }(); // end inner job-execution lambda

            // Job finished — check queue for next job
            current_job = nullptr;
            {
                std::lock_guard<std::mutex> qlock(training_ctx_ptr->queue_mtx);
                while (!training_ctx_ptr->job_queue.empty()) {
                    std::string next_id = training_ctx_ptr->job_queue.front();
                    training_ctx_ptr->job_queue.erase(training_ctx_ptr->job_queue.begin());
                    auto candidate = training_ctx_ptr->get_job(next_id);
                    if (candidate && candidate->get_status() == training_job_status::QUEUED) {
                        current_job = candidate;
                        break;
                    }
                }
                // Update remaining queue positions
                for (size_t i = 0; i < training_ctx_ptr->job_queue.size(); ++i) {
                    auto qj = training_ctx_ptr->get_job(training_ctx_ptr->job_queue[i]);
                    if (qj) qj->queue_position = (int)i;
                }
            }

            if (!current_job) {
                // No more queued jobs — release the training slot
                training_ctx_ptr->is_training.store(false);
            }
            } // end while (current_job)
        });
        train_thread.detach();

        // Return immediate response
        auto res = std::make_unique<server_http_res>();
        res->status = 202;
        res->data   = safe_json_to_str(job_to_json(*job));
        return res;
    };

    // ========================================================================
    // GET /v1/fine-tuning/jobs — List all fine-tuning jobs (with filtering/sort/pagination)
    // ========================================================================
    this->get_finetuning_jobs = [this](const server_http_req & req) -> server_http_res_ptr {
        // Query params
        std::string filter_status = req.get_param("status");
        std::string filter_sweep  = req.get_param("sweep_id");
        std::string sort_by       = req.get_param("sort", "created_at");
        int limit  = 0;
        int offset = 0;
        {
            std::string s = req.get_param("limit");
            if (!s.empty()) {
                try { limit = std::stoi(s); } catch (...) {}
            }
            s = req.get_param("offset");
            if (!s.empty()) {
                try { offset = std::stoi(s); } catch (...) {}
            }
        }

        // Collect all matching jobs
        std::vector<std::shared_ptr<training_job>> matching;
        {
            std::lock_guard<std::mutex> lock(training_ctx.jobs_mtx);
            for (auto & [id, j] : training_ctx.jobs) {
                if (!filter_status.empty() && status_to_string(j->get_status()) != filter_status) continue;
                if (!filter_sweep.empty() && j->sweep_id != filter_sweep) continue;
                matching.push_back(j);
            }
        }

        // Sort
        if (sort_by == "loss") {
            std::sort(matching.begin(), matching.end(), [](const auto & a, const auto & b) {
                std::lock_guard<std::mutex> la(a->state_mtx);
                std::lock_guard<std::mutex> lb(b->state_mtx);
                return a->latest_metrics.train_loss < b->latest_metrics.train_loss;
            });
        } else if (sort_by == "duration") {
            std::sort(matching.begin(), matching.end(), [](const auto & a, const auto & b) {
                int64_t da = a->finished_at.load() - a->started_at.load();
                int64_t db = b->finished_at.load() - b->started_at.load();
                return da < db;
            });
        } else {
            // Default: created_at descending (newest first)
            std::sort(matching.begin(), matching.end(), [](const auto & a, const auto & b) {
                return a->created_at > b->created_at;
            });
        }

        // Pagination
        int total = (int)matching.size();
        if (offset > 0 && offset < total) {
            matching.erase(matching.begin(), matching.begin() + offset);
        } else if (offset >= total) {
            matching.clear();
        }
        if (limit > 0 && (int)matching.size() > limit) {
            matching.resize(limit);
        }

        json jobs_arr = json::array();
        for (auto & j : matching) {
            jobs_arr.push_back(job_to_json(*j));
        }

        // Merge in historical jobs from database (those not currently in memory)
        if (server_db_available(this->db)) {
            std::set<std::string> in_memory_ids;
            {
                std::lock_guard<std::mutex> lock(training_ctx.jobs_mtx);
                for (auto & [id, _] : training_ctx.jobs) {
                    in_memory_ids.insert(id);
                }
            }
            const std::string primary_alias = this->params.model_alias.empty() ? std::string() : *this->params.model_alias.begin();
            auto db_jobs = db_training_jobs_list(this->db, primary_alias);
            for (auto & dj : db_jobs) {
                std::string dj_id = dj.value("id", "");
                if (in_memory_ids.count(dj_id) == 0) {
                    jobs_arr.push_back(std::move(dj));
                }
            }
            total = (int)jobs_arr.size();
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str({
            {"object", "list"},
            {"data",   jobs_arr},
            {"total",  total},
            {"persistence", server_db_available(this->db)},
        });
        return res;
    };

    // ========================================================================
    // GET /v1/fine-tuning/jobs/:job_id — Get job status
    // ========================================================================
    this->get_finetuning_job = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string job_id = req.get_param("job_id");
        if (job_id.empty()) {
            return make_error("Missing job_id parameter", 400);
        }

        auto job = training_ctx.get_job(job_id);
        if (job) {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data   = safe_json_to_str(job_to_json(*job));
            return res;
        }

        // Fall back to database for historical jobs
        if (server_db_available(this->db)) {
            json db_job = db_training_job_get(this->db, job_id);
            if (!db_job.is_null()) {
                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data   = safe_json_to_str(db_job);
                return res;
            }
        }

        return make_error("Fine-tuning job '" + job_id + "' not found", 404);
    };

    // ========================================================================
    // GET /v1/fine-tuning/jobs/:job_id/events — SSE stream of training events
    // ========================================================================
    this->get_finetuning_job_events = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string job_id = req.get_param("job_id");
        if (job_id.empty()) {
            return make_error("Missing job_id parameter", 400);
        }

        auto job = training_ctx.get_job(job_id);
        if (!job) {
            return make_error("Fine-tuning job '" + job_id + "' not found", 404);
        }

        auto sse_queue = job->sse_queue;
        if (!sse_queue) {
            return make_error("No event stream available for this job", 400);
        }

        // Return streaming response. Each connection gets its OWN subscriber, so
        // multiple readers (tabs) no longer split one consume-once queue. Neither
        // the LLM nor the chronos path replays from the DB — /events is served
        // only for in-memory jobs and seeds from the in-memory backlog. The LLM
        // path does not retain event payloads beyond that backlog.
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "text/event-stream";
        res->headers["Cache-Control"] = "no-cache";
        res->headers["Connection"]    = "keep-alive";

        // Optional `?seq=<n>` query param: skip backlog entries with seq <= n
        // when seeding (reconnect dedup). Live-tail events are unaffected.
        int64_t after_seq = -1;
        {
            const std::string seq_str = req.get_param("seq");
            if (!seq_str.empty()) {
                try { after_seq = std::stoll(seq_str); } catch (...) { after_seq = -1; }
            }
        }
        auto sub = sse_queue->subscribe(after_seq);

        res->next = [sub](std::string & output) -> bool {
            int64_t seq = 0;
            std::string payload;
            if (sub->pop(seq, payload, 200)) {
                output = "data: " + payload + "\n\n";
                return true;
            }
            if (sub->is_done() && sub->empty()) {
                output = "data: [DONE]\n\n";
                return false;
            }
            output = ": keep-alive\n\n";
            return true;
        };

        return res;
    };

    // ========================================================================
    // POST /v1/fine-tuning/jobs/:job_id/cancel — Cancel a running job
    // ========================================================================
    this->post_finetuning_job_cancel = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string job_id = req.get_param("job_id");
        if (job_id.empty()) {
            return make_error("Missing job_id parameter", 400);
        }

        auto job = training_ctx.get_job(job_id);
        if (!job) {
            return make_error("Fine-tuning job '" + job_id + "' not found", 404);
        }

        training_job_status cur_status = job->get_status();

        // Handle cancelling a QUEUED job — remove from queue immediately
        if (cur_status == training_job_status::QUEUED) {
            job->set_status(training_job_status::CANCELLED);
            job->finished_at.store(now_unix());
            // Remove from queue
            {
                std::lock_guard<std::mutex> qlock(training_ctx.queue_mtx);
                auto & q = training_ctx.job_queue;
                q.erase(std::remove(q.begin(), q.end(), job_id), q.end());
                for (size_t i = 0; i < q.size(); ++i) {
                    auto qj = training_ctx.get_job(q[i]);
                    if (qj) qj->queue_position = (int)i;
                }
            }
            if (job->sse_queue) job->sse_queue->finish();
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data   = safe_json_to_str(job_to_json(*job));
            return res;
        }

        if (cur_status != training_job_status::RUNNING &&
            cur_status != training_job_status::PENDING) {
            return make_error(
                "Job '" + job_id + "' is not running (status: " +
                status_to_string(cur_status) + ")", 400);
        }

        job->cancel_requested.store(true);

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(job_to_json(*job));
        return res;
    };

    // ========================================================================
    // POST /v1/fine-tuning/jobs/:job_id/save — Get saved weights path
    //
    // Training auto-saves weights immediately after training completes (before
    // the model is reloaded for inference). This endpoint returns the auto-saved
    // path, or copies it to a user-specified path.
    // ========================================================================
    this->post_finetuning_job_save = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string job_id = req.get_param("job_id");
        if (job_id.empty()) {
            return make_error("Missing job_id parameter", 400);
        }

        auto job = training_ctx.get_job(job_id);
        if (!job) {
            return make_error("Fine-tuning job '" + job_id + "' not found", 404);
        }

        training_job_status save_status = job->get_status();
        if (save_status != training_job_status::COMPLETED) {
            return make_error(
                "Job must be completed to save. Current status: " +
                status_to_string(save_status), 400);
        }

        // Check if auto-save produced a file
        std::string auto_saved_path;
        std::string auto_s3_uri;
        {
            std::lock_guard<std::mutex> lock(job->state_mtx);
            auto_saved_path = job->saved_path;
            auto_s3_uri     = job->s3_uri;
        }

        if (auto_saved_path.empty()) {
            return make_error(
                "No saved weights available. Training may have been cancelled or auto-save failed.", 400);
        }

        // If user provided a destination path, copy the auto-saved file there
        std::string dest_path;
        if (!req.body.empty()) {
            try {
                json body = json::parse(req.body);
                dest_path = body.value("path", std::string());
            } catch (...) {
                // ignore parse error
            }
        }

        std::string final_path = auto_saved_path;

        if (!dest_path.empty() && dest_path != auto_saved_path) {
            // Path traversal protection
            if (dest_path.find("..") != std::string::npos) {
                return make_error("Save path must not contain '..'", 400);
            }
            // Require .gguf extension
            if (dest_path.size() < 5 || dest_path.substr(dest_path.size() - 5) != ".gguf") {
                return make_error("Save path must end with '.gguf'", 400);
            }

            // Copy file to destination
            std::ifstream src(auto_saved_path, std::ios::binary);
            if (!src) {
                return make_error("Auto-saved file not found at: " + auto_saved_path, 500);
            }
            std::ofstream dst(dest_path, std::ios::binary);
            if (!dst) {
                return make_error("Cannot write to path: " + dest_path, 400);
            }
            dst << src.rdbuf();
            if (!dst.good()) {
                return make_error("Failed to copy file to: " + dest_path, 500);
            }

            final_path = dest_path;
            LOG_INF("training: copied saved weights from '%s' to '%s'\n",
                    auto_saved_path.c_str(), dest_path.c_str());
        }

        json response = {
            {"id",        job->id},
            {"saved_to",  final_path},
            {"used_lora",  job->used_lora.load()},
            {"status",    status_to_string(job->get_status())},
        };
        if (!auto_s3_uri.empty()) {
            response["s3_uri"] = auto_s3_uri;
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(response);
        return res;
    };

    // ========================================================================
    // DELETE /v1/fine-tuning/jobs/:job_id — Delete a job
    // ========================================================================
    this->delete_finetuning_job = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string job_id = req.get_param("job_id");
        if (job_id.empty()) {
            return make_error("Missing job_id parameter", 400);
        }

        auto job = training_ctx.get_job(job_id);
        if (!job) {
            return make_error("Job not found", 404);
        }

        auto status = job->get_status();
        if (status == training_job_status::RUNNING || status == training_job_status::PENDING) {
            return make_error("Cannot delete a running or pending job", 400);
        }

        // Remove from queue if queued
        if (status == training_job_status::QUEUED) {
            std::lock_guard<std::mutex> qlock(training_ctx.queue_mtx);
            auto & q = training_ctx.job_queue;
            q.erase(std::remove(q.begin(), q.end(), job_id), q.end());
            for (size_t i = 0; i < q.size(); ++i) {
                auto qj = training_ctx.get_job(q[i]);
                if (qj) qj->queue_position = (int)i;
            }
        }

        // Remove from jobs map
        {
            std::lock_guard<std::mutex> jlock(training_ctx.jobs_mtx);
            training_ctx.jobs.erase(job_id);
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str({{"deleted", true}, {"id", job_id}});
        return res;
    };

    // ========================================================================
    // GET /v1/fine-tuning/jobs/:job_id/metrics — JSONL training metrics
    //   ?limit=N   — max lines to return (default: all)
    //   ?offset=N  — skip first N lines (default: 0)
    //   ?tail=N    — return last N lines (overrides limit/offset)
    // ========================================================================
    this->get_finetuning_job_metrics = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string job_id = req.get_param("job_id");
        if (job_id.empty()) {
            return make_error("Missing job_id parameter", 400);
        }

        // Find the job (in-memory or DB)
        std::string log_path;
        auto job = training_ctx.get_job(job_id);
        if (job) {
            std::lock_guard<std::mutex> lock(job->state_mtx);
            log_path = job->metrics_log_path;
        }

        if (log_path.empty()) {
            return make_error("No metrics log available for job '" + job_id + "'", 404);
        }

        // Parse query params
        int limit = 0, offset = 0, tail = 0;
        {
            std::string s = req.get_param("limit");
            if (!s.empty()) {
                try { limit = std::stoi(s); } catch (...) {}
            }
            s = req.get_param("offset");
            if (!s.empty()) {
                try { offset = std::stoi(s); } catch (...) {}
            }
            s = req.get_param("tail");
            if (!s.empty()) {
                try { tail = std::stoi(s); } catch (...) {}
            }
        }

        // Read lines from the JSONL file
        std::ifstream file(log_path);
        if (!file) {
            return make_error("Metrics log file not found on disk", 404);
        }

        std::vector<std::string> lines;
        {
            std::string line;
            while (std::getline(file, line)) {
                if (!line.empty()) {
                    lines.push_back(std::move(line));
                }
            }
        }

        int total = (int)lines.size();

        // Apply tail (last N lines) or offset+limit
        int start = 0, end = total;
        if (tail > 0) {
            start = std::max(0, total - tail);
        } else {
            if (offset > 0) {
                start = std::min(offset, total);
            }
            if (limit > 0) {
                end = std::min(start + limit, total);
            }
        }

        // Build response: JSON object with metadata + data array
        json j;
        j["object"] = "list";
        j["total"]  = total;
        j["offset"] = start;
        j["limit"]  = end - start;

        json data = json::array();
        for (int i = start; i < end; i++) {
            // Parse each JSONL line back into a JSON object
            try {
                data.push_back(json::parse(lines[i]));
            } catch (...) {
                // Skip malformed lines
            }
        }
        j["data"] = std::move(data);

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(j);
        return res;
    };

    // ========================================================================
    // GET /v1/fine-tuning/jobs/:job_id/download — Download adapter GGUF
    // ========================================================================
    this->get_finetuning_job_download = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string job_id = req.get_param("job_id");
        if (job_id.empty()) {
            return make_error("Missing job_id parameter", 400);
        }

        auto job = training_ctx.get_job(job_id);
        if (!job) {
            return make_error("Job not found", 404);
        }

        if (job->get_status() != training_job_status::COMPLETED) {
            return make_error("Job must be completed to download", 400);
        }

        std::string saved_path;
        {
            std::lock_guard<std::mutex> lock(job->state_mtx);
            saved_path = job->saved_path;
        }

        if (saved_path.empty()) {
            return make_error("No saved adapter file available", 404);
        }

        // Read file into response
        std::ifstream file(saved_path, std::ios::binary | std::ios::ate);
        if (!file) {
            return make_error("Saved file not found on disk", 404);
        }

        auto size = file.tellg();
        file.seekg(0);

        std::string content(size, '\0');
        file.read(content.data(), size);

        // Extract filename from path
        std::string filename = saved_path;
        auto slash_pos = filename.find_last_of('/');
        if (slash_pos != std::string::npos) {
            filename = filename.substr(slash_pos + 1);
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->content_type = "application/octet-stream";
        res->headers["Content-Disposition"] = "attachment; filename=\"" + filename + "\"";
        res->data = std::move(content);
        return res;
    };

    // ========================================================================
    // POST /v1/fine-tuning/jobs/:job_id/apply — Hot-load adapter
    // ========================================================================
    this->post_finetuning_job_apply = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string job_id = req.get_param("job_id");
        if (job_id.empty()) {
            return make_error("Missing job_id parameter", 400);
        }

        auto job = training_ctx.get_job(job_id);
        if (!job) {
            return make_error("Job not found", 404);
        }

        if (job->get_status() != training_job_status::COMPLETED) {
            return make_error("Job must be completed to apply", 400);
        }
        if (!job->used_lora.load()) {
            return make_error("Only LoRA adapters can be hot-loaded", 400);
        }

        std::string adapter_path;
        {
            std::lock_guard<std::mutex> lock(job->state_mtx);
            adapter_path = job->saved_path;
        }
        if (adapter_path.empty()) {
            return make_error("No saved adapter file available", 404);
        }

        // Hot-load via internal POST to /lora-adapters (same pattern as auto-load)
        try {
            json lora_req = json::array();
            lora_req.push_back({{"path", adapter_path}, {"scale", 1.0}});

            const std::string host = this->params.hostnames.empty() ? std::string("127.0.0.1") : this->params.hostnames.front();
            httplib::Client cli(host, this->params.port);
            cli.set_connection_timeout(10, 0);
            cli.set_read_timeout(30, 0);
            auto result = cli.Post("/lora-adapters", lora_req.dump(), "application/json");
            if (result && result->status == 200) {
                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({{"applied", true}, {"adapter_path", adapter_path}});
                return res;
            } else {
                return make_error("Failed to apply adapter (status " +
                    std::to_string(result ? result->status : -1) + ")", 500);
            }
        } catch (const std::exception & e) {
            return make_error(std::string("Failed to apply adapter: ") + e.what(), 500);
        }
    };

    // ========================================================================
    // POST /v1/fine-tuning/jobs/reorder — Reorder queue
    // ========================================================================
    this->post_finetuning_jobs_reorder = [this](const server_http_req & req) -> server_http_res_ptr {
        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            return make_error("Invalid JSON", 400);
        }

        if (!body.contains("job_ids") || !body["job_ids"].is_array()) {
            return make_error("'job_ids' array is required", 400);
        }

        std::vector<std::string> new_order;
        for (auto & id : body["job_ids"]) {
            if (!id.is_string()) {
                return make_error("job_ids must be strings", 400);
            }
            new_order.push_back(id.get<std::string>());
        }

        // Validate all IDs are queued
        for (auto & id : new_order) {
            auto j = training_ctx.get_job(id);
            if (!j) {
                return make_error("Job '" + id + "' not found", 404);
            }
            if (j->get_status() != training_job_status::QUEUED) {
                return make_error("Job '" + id + "' is not queued", 400);
            }
        }

        // Update queue
        {
            std::lock_guard<std::mutex> qlock(training_ctx.queue_mtx);
            training_ctx.job_queue = new_order;
            for (size_t i = 0; i < new_order.size(); ++i) {
                auto j = training_ctx.get_job(new_order[i]);
                if (j) j->queue_position = (int)i;
            }
        }

        // Return updated queue
        json queue_arr = json::array();
        for (auto & id : new_order) {
            auto j = training_ctx.get_job(id);
            if (j) queue_arr.push_back(job_to_json(*j));
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str({{"queue", queue_arr}});
        return res;
    };

    // ========================================================================
    // GET /v1/fine-tuning/files — List files for file browser
    // ========================================================================
    this->get_finetuning_files = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string dir = req.get_param("dir");
        if (dir.empty()) {
            // Default to current working directory
            std::error_code cwd_ec;
            auto cwd = std::filesystem::current_path(cwd_ec);
            dir = cwd_ec ? "." : cwd.string();
        }

        // Security: reject path traversal
        if (dir.find("..") != std::string::npos) {
            return make_error("Path must not contain '..'", 400);
        }

        // Canonicalize
        std::error_code canon_ec;
        auto canonical_dir = std::filesystem::canonical(dir, canon_ec);
        if (canon_ec) {
            return make_error("Directory not found: " + dir, 404);
        }
        dir = canonical_dir.string();

        // List directory entries
        std::vector<json> entries_vec;
        std::error_code ec;
        std::filesystem::directory_iterator it(dir, ec);
        if (ec) {
            return make_error("Cannot open directory: " + dir, 400);
        }

        for (const auto & de : it) {
            std::string name = de.path().filename().string();
            if (name == "." || name == "..") continue;

            std::string full_path = dir + "/" + name;
            struct stat st;
            if (stat(full_path.c_str(), &st) != 0) continue;

            const bool is_dir = (st.st_mode & S_IFMT) == S_IFDIR;
            json entry = {
                {"name",     name},
                {"type",     is_dir ? "dir" : "file"},
                {"size",     (int64_t)st.st_size},
                {"modified", (int64_t)st.st_mtime},
            };
            entries_vec.push_back(std::move(entry));
        }

        // Sort: directories first, then alphabetical
        std::sort(entries_vec.begin(), entries_vec.end(), [](const json & a, const json & b) {
            bool a_dir = a["type"] == "dir";
            bool b_dir = b["type"] == "dir";
            if (a_dir != b_dir) return a_dir;
            return a["name"].get<std::string>() < b["name"].get<std::string>();
        });

        json entries = json::array();
        for (auto & e : entries_vec) {
            entries.push_back(std::move(e));
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data = safe_json_to_str({{"path", dir}, {"entries", entries}});
        return res;
    };

    // ========================================================================
    // POST /v1/fine-tuning/sweeps — Create a hyperparameter sweep
    // ========================================================================
    this->post_finetuning_sweeps = [this](const server_http_req & req) -> server_http_res_ptr {
        if (const std::string why = tp_refusal(this->params, "training"); !why.empty()) {
            return make_error(why + " (hyperparameter sweeps run many jobs on rank 0 alone; under tensor parallelism POST /v1/fine-tuning/jobs trains one DeepSeek V4 LoRA adapter on every rank)", 501);
        }
        // Check router mode — training requires a local model
        if (this->params.model.path.empty()) {
            return make_error("Fine-tuning is not available in router mode", 501);
        }

        // Parse request body
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        // Require base_params and sweep_params
        if (!body.contains("base_params") || !body["base_params"].is_object()) {
            return make_error("'base_params' object is required", 400);
        }
        if (!body.contains("sweep_params") || !body["sweep_params"].is_object()) {
            return make_error("'sweep_params' object is required", 400);
        }

        // Parse base config from base_params (same pattern as POST /jobs hyperparameters)
        training_job_config base_config;

        json bp = body["base_params"];

        // Training data source
        if (bp.contains("training_file") && bp["training_file"].is_string()) {
            base_config.training_file = bp["training_file"].get<std::string>();
            std::ifstream test_file(base_config.training_file);
            if (!test_file.good()) {
                return make_error("training_file not found or not readable: " + base_config.training_file, 400);
            }
            test_file.close();
        } else if (bp.contains("training_data") && bp["training_data"].is_string()) {
            base_config.training_text = bp["training_data"].get<std::string>();
        } else if (bp.contains("training_tokens") && bp["training_tokens"].is_array()) {
            for (auto & tok : bp["training_tokens"]) {
                base_config.training_tokens.push_back(tok.get<llama_token>());
            }
        } else {
            return make_error("base_params must contain 'training_file', 'training_data', or 'training_tokens'", 400);
        }

        // Parse hyperparameters from base_params
        json hp = bp.value("hyperparameters", bp);  // allow flat or nested
        base_config.epochs          = hp.value("n_epochs",              2);
        base_config.learning_rate   = hp.value("learning_rate",         1e-5f);
        base_config.lr_min          = hp.value("learning_rate_min",     -1.0f);
        base_config.lr_decay_epochs = hp.value("learning_rate_decay_epochs", -1.0f);
        base_config.weight_decay    = hp.value("weight_decay",          0.0f);
        base_config.optimizer       = hp.value("optimizer",             std::string("adamw"));
        base_config.cautious        = hp.value("cautious",              false);
        base_config.master_weights  = hp.value("master_weights",        std::string("none"));
        base_config.adapter_dtype   = hp.value("adapter_dtype",         std::string("f32"));
        base_config.sr_seed         = hp.value("sr_seed",               0u);
        base_config.resqadam_rank   = hp.value("resqadam_rank",         0);
        base_config.cautious        = hp.value("cautious",              false);
        base_config.val_split       = hp.value("validation_split",      0.05f);
        base_config.stride          = hp.value("stride",                0);
        base_config.save_path       = bp.value("save_path",            std::string());
        base_config.context_length  = hp.value("context_length",        0);
        base_config.chunk_tokens    = hp.value("chunk_tokens",          0);
        base_config.use_lora        = hp.value("use_lora",              false);
        base_config.lora_rank       = hp.value("lora_rank",             16);
        base_config.lora_alpha      = hp.value("lora_alpha",            0.0f);
        base_config.packing         = hp.value("packing",               false);
        base_config.completion_only = hp.value("completion_only",       true);
        base_config.gradient_checkpointing = hp.value("gradient_checkpointing", false);
        base_config.ubatch_size     = hp.value("ubatch_size",           0);
        base_config.flash_attn      = hp.value("flash_attn",            -1);
        base_config.auto_lr         = hp.value("auto_lr",               false);
        base_config.warmup_steps    = hp.value("warmup_steps",          0);
        base_config.early_stopping_patience = hp.value("early_stopping_patience", 0);
        base_config.max_grad_norm   = hp.value("max_grad_norm",         0.0f);

        if (const std::string opt_err = validate_optimizer_config(base_config); !opt_err.empty()) {
            return make_error(opt_err, 400);
        }

        // Parse sweep_params — validate only allowed fields
        std::map<std::string, std::vector<float>> sweep_params;
        static const std::set<std::string> allowed_sweep_fields = {
            "learning_rate", "lora_rank", "lora_alpha", "n_epochs", "weight_decay", "warmup_steps",
            "max_grad_norm", "context_length", "ubatch_size",
        };

        json sp = body["sweep_params"];
        for (auto it = sp.begin(); it != sp.end(); ++it) {
            const std::string & key = it.key();
            if (allowed_sweep_fields.find(key) == allowed_sweep_fields.end()) {
                return make_error("Invalid sweep parameter '" + key +
                    "'. Allowed: learning_rate, lora_rank, lora_alpha, n_epochs, weight_decay, warmup_steps, max_grad_norm, context_length, ubatch_size", 400);
            }
            if (!it.value().is_array() || it.value().empty()) {
                return make_error("sweep_params['" + key + "'] must be a non-empty array of numbers", 400);
            }
            std::vector<float> vals;
            for (auto & v : it.value()) {
                if (!v.is_number()) {
                    return make_error("sweep_params['" + key + "'] contains non-numeric value", 400);
                }
                vals.push_back(v.get<float>());
            }
            sweep_params[key] = vals;
        }

        if (sweep_params.empty()) {
            return make_error("sweep_params must contain at least one parameter to sweep", 400);
        }

        // Generate cartesian product of all sweep param combinations
        // Each combination is a map of param_name → value
        std::vector<std::map<std::string, float>> combinations;
        combinations.push_back({});  // start with one empty combination

        for (const auto & [param_name, values] : sweep_params) {
            std::vector<std::map<std::string, float>> expanded;
            for (const auto & combo : combinations) {
                for (float val : values) {
                    auto new_combo = combo;
                    new_combo[param_name] = val;
                    expanded.push_back(new_combo);
                }
            }
            combinations = std::move(expanded);
        }

        // Cap total jobs
        if (combinations.size() > 100) {
            return make_error("Sweep would create " + std::to_string(combinations.size()) +
                " jobs (max 100). Reduce the number of sweep parameter values.", 400);
        }

        // Create sweep
        auto sweep = std::make_shared<training_sweep>();
        sweep->id         = "sweep_" + random_string();
        sweep->status     = "pending";
        sweep->base_params = base_config;
        sweep->sweep_params = sweep_params;
        sweep->created_at = now_unix();

        // Create a job for each combination
        for (const auto & combo : combinations) {
            training_job_config job_config = base_config;

            // Override swept params
            for (const auto & [param_name, val] : combo) {
                if (param_name == "learning_rate") {
                    job_config.learning_rate = val;
                } else if (param_name == "lora_rank") {
                    job_config.lora_rank = (int)val;
                    job_config.use_lora = true;  // auto-enable LoRA if sweeping rank
                } else if (param_name == "lora_alpha") {
                    job_config.lora_alpha = val;
                } else if (param_name == "n_epochs") {
                    job_config.epochs = (int)val;
                } else if (param_name == "weight_decay") {
                    job_config.weight_decay = val;
                } else if (param_name == "warmup_steps") {
                    job_config.warmup_steps = (int)val;
                } else if (param_name == "max_grad_norm") {
                    job_config.max_grad_norm = val;
                } else if (param_name == "context_length") {
                    job_config.context_length = (int)val;
                } else if (param_name == "ubatch_size") {
                    job_config.ubatch_size = (int)val;
                }
            }

            std::string job_id = training_ctx.create_job(job_config);
            auto job = training_ctx.get_job(job_id);
            if (job) {
                job->sweep_id = sweep->id;
                sweep->job_ids.push_back(job_id);
            }
        }

        // Store the sweep
        {
            std::lock_guard<std::mutex> lock(training_ctx.sweeps_mtx);
            training_ctx.sweeps[sweep->id] = sweep;
        }

        // Queue all sweep jobs
        {
            std::lock_guard<std::mutex> qlock(training_ctx.queue_mtx);
            for (const auto & jid : sweep->job_ids) {
                auto job = training_ctx.get_job(jid);
                if (job) {
                    job->set_status(training_job_status::QUEUED);
                    job->queue_position = (int)training_ctx.job_queue.size();
                    training_ctx.job_queue.push_back(jid);
                }
            }
        }

        // Determine sweep status based on queue state
        if (training_ctx.is_training.load()) {
            sweep->status = "pending";  // jobs are queued, will run after current job
        } else {
            sweep->status = "running";

            // Trigger the queue executor: pop the first sweep job from queue,
            // build a synthetic POST /jobs request with its config, and call
            // the POST /jobs handler directly. This starts the training thread
            // which runs the trigger job and then drains the queue (running
            // all remaining sweep jobs in sequence).
            std::string first_sweep_job_id;
            {
                std::lock_guard<std::mutex> qlock(training_ctx.queue_mtx);
                if (!training_ctx.job_queue.empty()) {
                    first_sweep_job_id = training_ctx.job_queue.front();
                    training_ctx.job_queue.erase(training_ctx.job_queue.begin());
                    for (size_t i = 0; i < training_ctx.job_queue.size(); ++i) {
                        auto qj = training_ctx.get_job(training_ctx.job_queue[i]);
                        if (qj) qj->queue_position = (int)i;
                    }
                }
            }

            auto first_job = training_ctx.get_job(first_sweep_job_id);
            if (first_job) {
                // Remove the first sweep job from the jobs map — the trigger
                // POST /jobs will create a replacement job with the same config
                // and also remove it from the sweep's job_ids.
                {
                    std::lock_guard<std::mutex> jlock(training_ctx.jobs_mtx);
                    training_ctx.jobs.erase(first_sweep_job_id);
                }
                if (!sweep->job_ids.empty()) {
                    sweep->job_ids.erase(sweep->job_ids.begin());
                }

                // Build the POST /jobs body from the first sweep job's config
                json trigger_body;
                const auto & cfg = first_job->config;
                if (!cfg.training_file.empty()) {
                    trigger_body["training_file"] = cfg.training_file;
                } else if (!cfg.training_text.empty()) {
                    trigger_body["training_data"] = cfg.training_text;
                }
                if (!cfg.save_path.empty()) {
                    trigger_body["save_path"] = cfg.save_path;
                }
                json trigger_hp;
                trigger_hp["n_epochs"]       = cfg.epochs;
                trigger_hp["learning_rate"]  = cfg.learning_rate;
                trigger_hp["learning_rate_min"] = cfg.lr_min;
                trigger_hp["learning_rate_decay_epochs"] = cfg.lr_decay_epochs;
                trigger_hp["weight_decay"]   = cfg.weight_decay;
                trigger_hp["use_lora"]       = cfg.use_lora;
                trigger_hp["lora_rank"]      = cfg.lora_rank;
                trigger_hp["lora_alpha"]     = cfg.lora_alpha;
                trigger_hp["warmup_steps"]   = cfg.warmup_steps;
                trigger_hp["optimizer"]      = cfg.optimizer;
                trigger_hp["cautious"]       = cfg.cautious;
                trigger_hp["master_weights"] = cfg.master_weights;
                trigger_hp["adapter_dtype"]  = cfg.adapter_dtype;
                trigger_hp["sr_seed"]        = cfg.sr_seed;
                trigger_hp["resqadam_rank"]  = cfg.resqadam_rank;
                trigger_hp["cautious"]       = cfg.cautious;
                trigger_hp["validation_split"] = cfg.val_split;
                trigger_hp["stride"]         = cfg.stride;
                trigger_hp["chunk_tokens"]   = cfg.chunk_tokens;
                trigger_hp["completion_only"] = cfg.completion_only;
                trigger_hp["auto_lr"]        = cfg.auto_lr;
                trigger_hp["early_stopping_patience"] = cfg.early_stopping_patience;
                trigger_hp["gradient_checkpointing"] = cfg.gradient_checkpointing;
                trigger_hp["max_grad_norm"]  = cfg.max_grad_norm;
                if (cfg.context_length > 0) trigger_hp["context_length"] = cfg.context_length;
                if (cfg.ubatch_size > 0)    trigger_hp["ubatch_size"] = cfg.ubatch_size;
                if (cfg.flash_attn >= 0)    trigger_hp["flash_attn"] = cfg.flash_attn;
                if (cfg.packing)            trigger_hp["packing"] = true;
                trigger_body["hyperparameters"] = trigger_hp;

                // Call POST /jobs handler with synthetic request
                static const std::function<bool()> never_stop = []() { return false; };
                server_http_req syn_req = {
                    {}, // params
                    {}, // headers
                    "/v1/fine-tuning/jobs", // path
                    {}, // query_string
                    trigger_body.dump(), // body
                    {}, // files
                    never_stop, // should_stop
                };
                auto trigger_res = this->post_finetuning_jobs(syn_req);

                if (trigger_res && (trigger_res->status == 200 || trigger_res->status == 202)) {
                    // Parse trigger job ID and add it to the sweep
                    try {
                        json resp = json::parse(trigger_res->data);
                        std::string trigger_job_id = resp.value("id", "");
                        if (!trigger_job_id.empty()) {
                            auto trigger_job = training_ctx.get_job(trigger_job_id);
                            if (trigger_job) {
                                trigger_job->sweep_id = sweep->id;
                            }
                            sweep->job_ids.insert(sweep->job_ids.begin(), trigger_job_id);
                        }
                    } catch (...) {}
                } else {
                    // Trigger failed — sweep stays pending, re-create original job
                    sweep->status = "pending";
                    LOG_WRN("training: failed to trigger sweep %s\n", sweep->id.c_str());
                }
            }
        }

        // Build sweep JSON response
        auto sweep_json = [&]() -> json {
            json j;
            j["id"]     = sweep->id;
            j["status"] = sweep->status;
            json sp_json = json::object();
            for (const auto & [key, vals] : sweep->sweep_params) {
                sp_json[key] = vals;
            }
            j["sweep_params"]   = sp_json;
            j["job_ids"]        = sweep->job_ids;
            j["total_jobs"]     = (int)sweep->job_ids.size();
            j["completed_jobs"] = 0;
            j["created_at"]     = sweep->created_at;
            return j;
        }();

        auto res = std::make_unique<server_http_res>();
        res->status = 201;
        res->data   = safe_json_to_str(sweep_json);
        return res;
    };

    // ========================================================================
    // GET /v1/fine-tuning/sweeps/:sweep_id — Get sweep status
    // ========================================================================
    this->get_finetuning_sweep = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string sweep_id = req.get_param("sweep_id");
        if (sweep_id.empty()) {
            return make_error("Missing sweep_id parameter", 400);
        }

        std::shared_ptr<training_sweep> sweep;
        {
            std::lock_guard<std::mutex> lock(training_ctx.sweeps_mtx);
            auto it = training_ctx.sweeps.find(sweep_id);
            if (it == training_ctx.sweeps.end()) {
                return make_error("Sweep '" + sweep_id + "' not found", 404);
            }
            sweep = it->second;
        }

        // Compute current status from child jobs
        int completed = 0;
        int failed = 0;
        int running = 0;
        int total = (int)sweep->job_ids.size();

        json jobs_arr = json::array();
        for (const auto & jid : sweep->job_ids) {
            auto job = training_ctx.get_job(jid);
            if (!job) continue;
            auto s = job->get_status();
            if (s == training_job_status::COMPLETED) completed++;
            else if (s == training_job_status::FAILED) { completed++; failed++; }
            else if (s == training_job_status::CANCELLED) completed++;
            else if (s == training_job_status::RUNNING) running++;
            jobs_arr.push_back(job_to_json(*job));
        }

        // Update sweep status
        if (running > 0) {
            sweep->status = "running";
        } else if (completed >= total) {
            sweep->status = "completed";
            if (sweep->completed_at == 0) {
                sweep->completed_at = now_unix();
            }
        } else {
            sweep->status = "pending";
        }

        // Build response
        json j;
        j["id"]             = sweep->id;
        j["status"]         = sweep->status;
        json sp_json = json::object();
        for (const auto & [key, vals] : sweep->sweep_params) {
            sp_json[key] = vals;
        }
        j["sweep_params"]   = sp_json;
        j["job_ids"]        = sweep->job_ids;
        j["total_jobs"]     = total;
        j["completed_jobs"] = completed;
        j["created_at"]     = sweep->created_at;
        if (sweep->completed_at > 0) {
            j["completed_at"] = sweep->completed_at;
        }
        j["jobs"] = jobs_arr;

        // Find best job (lowest eval_loss among completed, fallback to train_loss)
        std::string best_job_id;
        double best_loss = std::numeric_limits<double>::max();
        std::vector<std::pair<double, std::string>> ranked;
        for (const auto & jid : sweep->job_ids) {
            auto job = training_ctx.get_job(jid);
            if (!job || job->get_status() != training_job_status::COMPLETED) continue;
            std::lock_guard<std::mutex> mlock(job->state_mtx);
            double loss = (job->latest_metrics.eval_loss > 0.0)
                ? job->latest_metrics.eval_loss
                : job->latest_metrics.train_loss;
            if (loss > 0.0) {
                ranked.push_back({loss, jid});
                if (loss < best_loss) {
                    best_loss = loss;
                    best_job_id = jid;
                }
            }
        }
        if (!best_job_id.empty()) {
            auto best = training_ctx.get_job(best_job_id);
            if (best) {
                j["best_job"] = job_to_json(*best);
            }
        }

        // Sorted results (completed jobs, best loss first)
        std::sort(ranked.begin(), ranked.end());
        json results_arr = json::array();
        for (const auto & [loss, jid] : ranked) {
            auto job = training_ctx.get_job(jid);
            if (job) {
                results_arr.push_back(job_to_json(*job));
            }
        }
        j["results"] = results_arr;

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(j);
        return res;
    };

    // ========================================================================
    // GET /v1/fine-tuning/sweeps — List all sweeps
    // ========================================================================
    this->get_finetuning_sweeps = [this](const server_http_req &) -> server_http_res_ptr {
        json arr = json::array();
        {
            std::lock_guard<std::mutex> lock(training_ctx.sweeps_mtx);
            for (const auto & [id, sweep] : training_ctx.sweeps) {
                int sweep_completed = 0;
                int sweep_total = (int)sweep->job_ids.size();
                for (const auto & jid : sweep->job_ids) {
                    auto job = training_ctx.get_job(jid);
                    if (!job) continue;
                    auto s = job->get_status();
                    if (s == training_job_status::COMPLETED ||
                        s == training_job_status::FAILED ||
                        s == training_job_status::CANCELLED) {
                        sweep_completed++;
                    }
                }
                json sj;
                sj["id"]             = sweep->id;
                sj["status"]         = sweep->status;
                sj["total_jobs"]     = sweep_total;
                sj["completed_jobs"] = sweep_completed;
                sj["created_at"]     = sweep->created_at;
                arr.push_back(sj);
            }
        }
        json j;
        j["data"] = arr;
        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(j);
        return res;
    };

    // ========================================================================
    // POST /v1/fine-tuning/sweeps/:sweep_id/cancel — Cancel a sweep
    // ========================================================================
    this->post_finetuning_sweep_cancel = [this](const server_http_req & req) -> server_http_res_ptr {
        std::string sweep_id = req.get_param("sweep_id");
        if (sweep_id.empty()) {
            return make_error("Missing sweep_id parameter", 400);
        }

        std::shared_ptr<training_sweep> sweep;
        {
            std::lock_guard<std::mutex> lock(training_ctx.sweeps_mtx);
            auto it = training_ctx.sweeps.find(sweep_id);
            if (it == training_ctx.sweeps.end()) {
                return make_error("Sweep '" + sweep_id + "' not found", 404);
            }
            sweep = it->second;
        }

        // Cancel all child jobs that are QUEUED or RUNNING
        for (const auto & jid : sweep->job_ids) {
            auto job = training_ctx.get_job(jid);
            if (!job) continue;

            auto s = job->get_status();
            if (s == training_job_status::QUEUED) {
                job->set_status(training_job_status::CANCELLED);
                job->finished_at.store(now_unix());
                // Remove from queue
                {
                    std::lock_guard<std::mutex> qlock(training_ctx.queue_mtx);
                    auto & q = training_ctx.job_queue;
                    q.erase(std::remove(q.begin(), q.end(), jid), q.end());
                }
                if (job->sse_queue) job->sse_queue->finish();
            } else if (s == training_job_status::RUNNING) {
                job->cancel_requested.store(true);
            }
        }

        // Reindex queue positions after removals
        {
            std::lock_guard<std::mutex> qlock(training_ctx.queue_mtx);
            for (size_t i = 0; i < training_ctx.job_queue.size(); ++i) {
                auto qj = training_ctx.get_job(training_ctx.job_queue[i]);
                if (qj) qj->queue_position = (int)i;
            }
        }

        sweep->status = "cancelled";

        // Build response
        int completed = 0;
        int total = (int)sweep->job_ids.size();
        for (const auto & jid : sweep->job_ids) {
            auto job = training_ctx.get_job(jid);
            if (!job) continue;
            auto s = job->get_status();
            if (s == training_job_status::COMPLETED || s == training_job_status::FAILED || s == training_job_status::CANCELLED) {
                completed++;
            }
        }

        json j;
        j["id"]             = sweep->id;
        j["status"]         = sweep->status;
        json sp_json = json::object();
        for (const auto & [key, vals] : sweep->sweep_params) {
            sp_json[key] = vals;
        }
        j["sweep_params"]   = sp_json;
        j["job_ids"]        = sweep->job_ids;
        j["total_jobs"]     = total;
        j["completed_jobs"] = completed;
        j["created_at"]     = sweep->created_at;

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(j);
        return res;
    };

    // ========================================================================
    // POST /v1/expert-profile — Profile MoE expert activation
    // ========================================================================
    this->post_expert_profile = [this](const server_http_req & req) -> server_http_res_ptr {
        if (const std::string why = tp_refusal(this->params, "expert_profile"); !why.empty()) {
            return make_error(why, 501);
        }
        if (this->params.model.path.empty()) {
            return make_error("Expert profiling is not available in router mode", 501);
        }

        llama_context * lctx = this->ctx_server.get_llama_context();
        if (!lctx) {
            return make_error("No model loaded", 503);
        }

        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        // Parse request
        if (!body.contains("prompts") || !body["prompts"].is_array() || body["prompts"].empty()) {
            return make_error("'prompts' must be a non-empty array of strings", 400);
        }

        std::vector<std::string> prompts;
        for (const auto & p : body["prompts"]) {
            if (!p.is_string()) {
                return make_error("Each prompt must be a string", 400);
            }
            prompts.push_back(p.get<std::string>());
        }

        const int max_tokens = json_value(body, "max_tokens", 1);

        // Enter training mode for exclusive access
        if (!this->ctx_server.try_enter_training_mode(30)) {
            return make_error("Could not acquire exclusive model access (inference slots busy)", 503);
        }

        // Enable expert tracking and clear previous data
        llama_set_expert_tracking(lctx, true);
        llama_clear_expert_usage(lctx);

        int64_t total_tokens = 0;

        // Process each prompt
        for (const auto & prompt : prompts) {
            // Tokenize
            std::vector<llama_token> tokens = common_tokenize(lctx, prompt, true, true);

            if (tokens.empty()) {
                continue;
            }

            // Limit to max_tokens for prompt processing (we want prefill, not generation)
            const int32_t n_tokens = (int32_t) tokens.size();

            // Clear KV cache for each prompt
            llama_memory_t mem = llama_get_memory(lctx);
            if (mem) {
                llama_memory_clear(mem, true);
            }

            // Create batch with all prompt tokens
            llama_batch batch = llama_batch_init(n_tokens, 0, 1);
            for (int32_t i = 0; i < n_tokens; i++) {
                common_batch_add(batch, tokens[i], i, {0}, i == n_tokens - 1);
            }

            // Decode (prefill) — this runs through all MoE layers and accumulates expert usage
            const int rc = llama_decode(lctx, batch);
            llama_batch_free(batch);

            if (rc != 0) {
                LOG_WRN("expert-profile: decode failed for prompt (rc=%d), skipping\n", rc);
                continue;
            }

            total_tokens += n_tokens;

            // Optionally generate tokens to capture generation-phase expert usage too
            if (max_tokens > 1) {
                const llama_model * mdl = llama_get_model(lctx);
                const llama_vocab * vocab = llama_model_get_vocab(mdl);
                const int32_t n_vocab = llama_vocab_n_tokens(vocab);

                for (int t = 0; t < max_tokens - 1; t++) {
                    // Get the last token's logits and pick argmax (greedy)
                    float * logit_data = llama_get_logits_ith(lctx, -1);
                    if (!logit_data) {
                        break;
                    }

                    llama_token next_token = 0;
                    float max_logit = logit_data[0];
                    for (int32_t v = 1; v < n_vocab; v++) {
                        if (logit_data[v] > max_logit) {
                            max_logit = logit_data[v];
                            next_token = v;
                        }
                    }

                    // Check for EOS
                    if (llama_vocab_is_eog(vocab, next_token)) {
                        break;
                    }

                    llama_batch gen_batch = llama_batch_init(1, 0, 1);
                    common_batch_add(gen_batch, next_token, n_tokens + t, {0}, true);
                    const int gen_rc = llama_decode(lctx, gen_batch);
                    llama_batch_free(gen_batch);

                    if (gen_rc != 0) {
                        break;
                    }

                    total_tokens++;
                }
            }
        }

        // Read back expert usage
        // First query to get n_layers and n_expert
        int32_t n_expert = 0;
        const int32_t n_layers = llama_get_expert_usage(lctx, nullptr, nullptr, &n_expert);

        json layer_usage = json::object();
        json global_counts_arr = json::array();
        json active_experts_arr = json::array();
        json inactive_experts_arr = json::array();

        std::vector<int64_t> global_counts(n_expert > 0 ? n_expert : 0, 0);

        if (n_layers > 0 && n_expert > 0) {
            std::vector<int32_t> layer_ids(n_layers);
            std::vector<int64_t> counts(n_layers * n_expert);
            llama_get_expert_usage(lctx, layer_ids.data(), counts.data(), &n_expert);

            for (int32_t l = 0; l < n_layers; l++) {
                json layer_arr = json::array();
                for (int32_t e = 0; e < n_expert; e++) {
                    const int64_t count = counts[l * n_expert + e];
                    layer_arr.push_back(count);
                    global_counts[e] += count;
                }
                layer_usage[std::to_string(layer_ids[l])] = layer_arr;
            }
        }

        // Determine n_expert_used from model metadata (use first layer's top-k from hparams)
        // We can infer it from the context params
        int32_t n_expert_used = 0;

        for (int32_t e = 0; e < n_expert; e++) {
            global_counts_arr.push_back(global_counts[e]);
            if (global_counts[e] > 0) {
                active_experts_arr.push_back(e);
            } else {
                inactive_experts_arr.push_back(e);
            }
        }

        const double coverage = n_expert > 0 ? (double) active_experts_arr.size() / n_expert : 0.0;

        // Disable tracking and exit exclusive mode
        llama_set_expert_tracking(lctx, false);
        llama_clear_expert_usage(lctx);

        // Clear KV cache before returning to normal inference
        {
            llama_memory_t mem2 = llama_get_memory(lctx);
            if (mem2) {
                llama_memory_clear(mem2, true);
            }
        }

        this->ctx_server.exit_training_mode();

        // Build response
        json result;
        result["n_expert"]          = n_expert;
        result["n_expert_used"]     = n_expert_used;
        result["n_layers"]          = n_layers;
        result["total_tokens"]      = total_tokens;
        result["n_prompts"]         = (int) prompts.size();
        result["layer_usage"]       = layer_usage;
        result["global_counts"]     = global_counts_arr;
        result["active_experts"]    = active_experts_arr;
        result["inactive_experts"]  = inactive_experts_arr;
        result["coverage"]          = coverage;

        auto res = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(result);
        return res;
    };
}
