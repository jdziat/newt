#include "server-collections.h"
#include "server-common.h"
#include "server-db.h"
#include "chronos-model-pool.h"
#include "common.h"
#include "log.h"

#include <string>
#include <memory>
#include <ctime>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <fstream>
#include <limits>
#include <vector>
#include <thread>
#include <functional>
#include <unordered_map>
#include <atomic>
#include <filesystem>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

static std::string make_temp_file_path(const char * prefix) {
#ifdef _WIN32
    static std::atomic<uint64_t> counter{0};
    auto dir = std::filesystem::temp_directory_path();
    auto name = std::string(prefix) + "-" + std::to_string((long) _getpid()) + "-" + std::to_string(++counter);
    return (dir / name).string();
#else
    std::string tmpl = std::string("/tmp/") + prefix + "-XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    int fd = ::mkstemp(buf.data());
    if (fd < 0) return {};
    ::close(fd);
    return std::string(buf.data());
#endif
}

// ─────────────────────────────────────────────────────────────────────────────
// parse_role — mirror of server-chronos.cpp's static parse_role().
// Returns -1 for unrecognised role strings.
// ─────────────────────────────────────────────────────────────────────────────
static int parse_dataset_role(const std::string & s) {
    if (s == "target")                                  { return 0; }   // target
    if (s == "past_covariate" || s == "past")           { return 1; }   // past_covariate
    if (s == "future_covariate" ||
        s == "known_covariate"  || s == "future")       { return 2; }   // future_covariate
    return -1;
}

// ─────────────────────────────────────────────────────────────────────────────
// Dataset stats accumulator
// ─────────────────────────────────────────────────────────────────────────────
struct dataset_stats {
    int      n_series    = 0;
    int64_t  n_points    = 0;
    double   val_min     = std::numeric_limits<double>::quiet_NaN();
    double   val_max     = std::numeric_limits<double>::quiet_NaN();
    int64_t  n_null      = 0;
    int64_t  length_min  = std::numeric_limits<int64_t>::max();
    int64_t  length_max  = 0;
    double   length_sum  = 0.0;   // for mean computation

    void accum_series(int64_t len, double smin, double smax, int64_t snull) {
        ++n_series;
        n_points  += len;
        n_null    += snull;
        if (len < length_min) length_min = len;
        if (len > length_max) length_max = len;
        length_sum += static_cast<double>(len);
        if (!std::isnan(smin)) {
            if (std::isnan(val_min) || smin < val_min) val_min = smin;
        }
        if (!std::isnan(smax)) {
            if (std::isnan(val_max) || smax > val_max) val_max = smax;
        }
    }

    json to_json() const {
        json j;
        j["n_series"]     = n_series;
        j["n_points"]     = n_points;
        j["n_null"]       = n_null;
        j["length_min"]   = (n_series > 0 ? length_min : 0LL);
        j["length_max"]   = length_max;
        j["length_mean"]  = (n_series > 0 ? length_sum / n_series : 0.0);
        if (!std::isnan(val_min)) j["min"] = val_min; else j["min"] = nullptr;
        if (!std::isnan(val_max)) j["max"] = val_max; else j["max"] = nullptr;
        return j;
    }
};

// ─────────────────────────────────────────────────────────────────────────────
// chronos_job_to_json — status JSON for GET /v1/collections/:id/jobs/:jid.
// Shape matches the Task 7 contract exactly.
// ─────────────────────────────────────────────────────────────────────────────
static json chronos_job_to_json(const std::shared_ptr<training_job> & job) {
    json j;
    j["object"]        = "chronos.training.job";
    j["job_id"]        = job->id;
    j["collection_id"] = job->collection_id;
    j["job_kind"]      = "chronos";
    j["status"]        = server_training_routes::status_to_string(job->get_status());

    j["progress"] = {
        {"current_epoch",  job->current_epoch.load()},
        {"total_epochs",   job->total_epochs.load()},
        {"current_window", job->current_batch.load()},
        {"total_windows",  job->total_batches.load()},
    };

    double      train_loss = 0.0;
    std::string err, model_id, s3_uri;
    {
        std::lock_guard<std::mutex> lk(job->state_mtx);
        train_loss = job->latest_metrics.train_loss;
        err        = job->error;
        model_id   = job->model_id;
        s3_uri     = job->s3_uri;
    }
    j["metrics"]  = { {"train_loss", train_loss} };
    j["model_id"] = model_id.empty() ? json(nullptr) : json(model_id);
    j["s3_uri"]   = s3_uri.empty()   ? json(nullptr) : json(s3_uri);
    j["error"]    = err.empty()      ? json(nullptr) : json(err);
    j["created_at"] = job->created_at;
    const int64_t fin = job->finished_at.load();
    j["finished_at"] = fin > 0 ? json(fin) : json(nullptr);
    return j;
}

// chronos_db_job_to_json — map a flat training_jobs DB row into the SAME shape
// chronos_job_to_json produces for a live in-memory job (nested progress, the
// metrics.train_loss, model_id/s3_uri/error). Used by the GET job DB fallback so
// a post-restart historical job renders identically to a live one (the round-1
// gate found the DB fallback returned the raw flat "fine_tuning.job" shape,
// which the webui monitor could not parse → stuck "Queued").
static json chronos_db_job_to_json(const json & row) {
    auto num = [&](const char * k) -> int {
        return (row.contains(k) && row[k].is_number()) ? row[k].get<int>() : 0;
    };
    auto str_or_null = [&](const char * k) -> json {
        if (row.contains(k) && row[k].is_string() && !row[k].get<std::string>().empty())
            return row[k];
        return json(nullptr);
    };

    json j;
    j["object"]        = "chronos.training.job";
    j["job_id"]        = row.value("id", std::string());
    j["collection_id"] = row.value("collection_id", std::string());
    j["job_kind"]      = "chronos";
    j["status"]        = row.value("status", std::string());

    j["progress"] = {
        {"current_epoch",  num("current_epoch")},
        {"total_epochs",   num("total_epochs")},
        {"current_window", num("current_batch")},
        {"total_windows",  num("total_batches")},
    };

    double train_loss = (row.contains("train_loss") && row["train_loss"].is_number())
        ? row["train_loss"].get<double>() : 0.0;
    j["metrics"]  = { {"train_loss", train_loss} };
    // training_jobs has no model_id column; a completed chronos model lives in
    // chronos_models. The live job is the source of truth while alive; a
    // restart-swept job is 'failed' with no model → null is the correct shape.
    j["model_id"] = json(nullptr);
    j["s3_uri"]   = str_or_null("s3_uri");
    j["error"]    = str_or_null("error");
    j["created_at"]  = (row.contains("created_at") && row["created_at"].is_number())
        ? row["created_at"] : json(nullptr);
    j["finished_at"] = (row.contains("finished_at") && row["finished_at"].is_number())
        ? row["finished_at"] : json(nullptr);
    return j;
}

// ─────────────────────────────────────────────────────────────────────────────
// server_collections_routes implementation
// ─────────────────────────────────────────────────────────────────────────────

server_collections_routes::server_collections_routes(
        const common_params & params,
        chronos_model_pool  * pool,
        server_db_ctx       * db)
    : db_(db), pool_(pool), s3_(nullptr), params_(params)
{
    // ── PIECE 2: wire s3_client ─────────────────────────────────────────────
    if (!params_.s3.endpoint.empty()) {
        s3_config cfg;
        cfg.endpoint   = params_.s3.endpoint;
        cfg.region     = params_.s3.region;
        cfg.bucket     = params_.s3.bucket;
        cfg.access_key = params_.s3.access_key;
        cfg.secret_key = params_.s3.secret_key;
        cfg.key_prefix = params_.s3.key_prefix;
        s3_ = std::make_unique<s3_client>(cfg);
    }

    // ── Startup sweep: fail any chronos job left 'queued'/'running' ──────────
    // A prior server process may have died mid-training. Those jobs have no
    // worker thread anymore, so without this sweep GET job would report
    // 'running' forever (round-1 gate finding). Mark them failed so the monitor
    // shows a terminal state.
    if (server_db_available(db_)) {
        const int swept = db_training_jobs_sweep_stale(db_, "chronos");
        if (swept > 0) {
            LOG_WRN("chronos: swept %d stale training job(s) on startup (server restarted)\n", swept);
        }
    }

    // ── POST /v1/collections ────────────────────────────────────────────────
    // Create a new collection. Body: { "name": str, "base_model": str? }
    this->post_collections = [this](const server_http_req & req) -> server_http_res_ptr {
        if (!server_db_available(db_)) {
            return make_error("Database not configured (--db-connection required)", 503);
        }

        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        // name is required and must be a non-empty string
        if (!body.contains("name") || body["name"].is_null() || !body["name"].is_string()) {
            return make_error("'name' is required and must be a string", 400);
        }
        const std::string name = body["name"].get<std::string>();
        if (name.empty()) {
            return make_error("'name' must not be empty", 400);
        }

        const std::string base_model = body.contains("base_model") && body["base_model"].is_string()
            ? body["base_model"].get<std::string>() : "";

        const std::string id         = "col_" + random_string();
        const int64_t     created_at = static_cast<int64_t>(std::time(nullptr));

        db_collection_create(db_, id, name, base_model, created_at);

        auto res    = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(json{{"collection_id", id}});
        return res;
    };

    // ── GET /v1/collections ─────────────────────────────────────────────────
    // List all collections.
    this->get_collections = [this](const server_http_req & /*req*/) -> server_http_res_ptr {
        if (!server_db_available(db_)) {
            return make_error("Database not configured (--db-connection required)", 503);
        }

        const auto collections = db_collections_list(db_);
        json arr = json::array();
        for (const auto & c : collections) {
            arr.push_back(c);
        }

        auto res    = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(arr);
        return res;
    };

    // ── GET /v1/collections/:id ─────────────────────────────────────────────
    // Get a single collection by id.  Path param: req.get_param("id")
    this->get_collection = [this](const server_http_req & req) -> server_http_res_ptr {
        if (!server_db_available(db_)) {
            return make_error("Database not configured (--db-connection required)", 503);
        }

        const std::string id  = req.get_param("id");
        const json        col = db_collection_get(db_, id);

        if (col.empty()) {
            return make_error("Collection not found: " + id, 404);
        }

        auto res    = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(col);
        return res;
    };

    // ── DELETE /v1/collections/:id ──────────────────────────────────────────
    // Delete a collection (cascades to datasets).  Path param: req.get_param("id")
    this->delete_collection = [this](const server_http_req & req) -> server_http_res_ptr {
        if (!server_db_available(db_)) {
            return make_error("Database not configured (--db-connection required)", 503);
        }

        const std::string id  = req.get_param("id");
        const json        col = db_collection_get(db_, id);

        if (col.empty()) {
            return make_error("Collection not found: " + id, 404);
        }

        db_collection_delete(db_, id);

        // Evict the pool entry so the model is not served after deletion.
        if (pool_) {
            pool_->evict(id);
        }
        // Purge all S3 objects under the collection's prefix.
        if (s3_) {
            const std::string prefix = "chronos/collections/" + id + "/";
            const auto objects = s3_->list_objects(prefix);
            for (const auto & obj : objects) {
                s3_->delete_object(obj.key);
            }
        }

        auto res    = std::make_unique<server_http_res>();
        res->status = 204;
        res->data   = "";
        return res;
    };

    // ── POST /v1/collections/:id/datasets ──────────────────────────────────
    // Upload a JSONL dataset into a collection.  Path param: req.get_param("id")
    // Body: JSONL, one series per line:
    //   {"id":str, "values":[num|null,...], "start"?:str, "freq"?:str,
    //    "covariates"?:[{"id":str, "role":str, "values":[num|null,...]}]}
    this->post_dataset = [this](const server_http_req & req) -> server_http_res_ptr {
        // ── (a) DB gate ─────────────────────────────────────────────────────
        if (!server_db_available(db_)) {
            return make_error("Database not configured (--db-connection required)", 503);
        }

        // ── (a) body-size cap ────────────────────────────────────────────────
        static constexpr size_t DATASET_MAX_BODY_BYTES = 64u * 1024u * 1024u;  // 64 MiB
        if (req.body.size() > DATASET_MAX_BODY_BYTES) {
            return make_error("request body too large (max 64 MiB)", 400);
        }

        // ── (b) resolve collection ───────────────────────────────────────────
        const std::string col_id = req.get_param("id");
        const json        col    = db_collection_get(db_, col_id);
        if (col.empty()) {
            return make_error("Collection not found: " + col_id, 404);
        }

        // ── (c) S3 required ─────────────────────────────────────────────────
        if (!s3_) {
            return make_error("S3 not configured (--s3-endpoint required for dataset upload)", 503);
        }

        // ── (d) parse JSONL line-by-line ─────────────────────────────────────
        static constexpr int     MAX_SERIES      = 10000;
        static constexpr int64_t MAX_TOTAL_POINTS = 5000000LL;

        dataset_stats stats;
        std::string normalised_jsonl;  // store for tmp-file upload
        normalised_jsonl.reserve(req.body.size());

        std::unordered_map<std::string, int> seen_series_ids;   // id → first line_no

        std::istringstream stream(req.body);
        std::string line;
        int line_no = 0;

        while (std::getline(stream, line)) {
            // skip blank lines
            {
                bool blank = true;
                for (char c : line) { if (c != ' ' && c != '\t' && c != '\r') { blank = false; break; } }
                if (blank) continue;
            }
            ++line_no;

            json obj;
            try {
                obj = json::parse(line);
            } catch (const std::exception &) {
                return make_error("Invalid JSON on line " + std::to_string(line_no), 400);
            }

            // A top-level "role" key means the caller is reusing the flat
            // /v1/forecast series format — the worker would silently train the
            // covariate as a TARGET. Reject up front.
            if (obj.contains("role")) {
                return make_error("line " + std::to_string(line_no) +
                                  ": 'role' is not valid on a series line — covariates go in the "
                                  "nested 'covariates' array (the flat forecast format is not "
                                  "accepted for uploads)", 400);
            }

            // "id" — required, must be a string
            if (!obj.contains("id") || !obj["id"].is_string()) {
                return make_error("series 'id' must be a string (line " +
                                  std::to_string(line_no) + ")", 400);
            }

            // "id" — must be non-empty. The client validator already rejects
            // empty ids; reject here too so the server/client stay in parity.
            if (obj["id"].get<std::string>().empty()) {
                return make_error("series 'id' must not be empty (line " +
                                  std::to_string(line_no) + ")", 400);
            }

            // "id" — must be unique within the upload (the trainer rejects
            // duplicate ids, so catch it here with the line numbers).
            {
                const std::string sid = obj["id"].get<std::string>();
                const auto ins = seen_series_ids.emplace(sid, line_no);
                if (!ins.second) {
                    return make_error("duplicate series id '" + sid + "' (lines " +
                                      std::to_string(ins.first->second) + " and " +
                                      std::to_string(line_no) +
                                      "); each series line must have a unique 'id'", 400);
                }
            }

            // "values" — required, array of number-or-null
            if (!obj.contains("values") || !obj["values"].is_array()) {
                return make_error("'values' must be an array (line " + std::to_string(line_no) + ")", 400);
            }
            const auto & jvals = obj["values"];

            double smin = std::numeric_limits<double>::quiet_NaN();
            double smax = std::numeric_limits<double>::quiet_NaN();
            int64_t snull = 0;
            for (const auto & v : jvals) {
                if (v.is_null()) {
                    ++snull;
                } else if (v.is_number()) {
                    double d = v.get<double>();
                    if (!std::isfinite(d)) {
                        return make_error("non-finite value in 'values' array (line " +
                                          std::to_string(line_no) + ")", 400);
                    }
                    if (std::isnan(smin) || d < smin) smin = d;
                    if (std::isnan(smax) || d > smax) smax = d;
                } else {
                    return make_error("'values' must contain numbers or nulls (line " +
                                      std::to_string(line_no) + ")", 400);
                }
            }

            // covariates — optional
            if (obj.contains("covariates")) {
                if (!obj["covariates"].is_array()) {
                    return make_error("'covariates' must be an array (line " +
                                      std::to_string(line_no) + ")", 400);
                }
                for (const auto & cov : obj["covariates"]) {
                    if (!cov.contains("role") || !cov["role"].is_string()) {
                        return make_error("each covariate must have a 'role' string (line " +
                                          std::to_string(line_no) + ")", 400);
                    }
                    const std::string role_str = cov["role"].get<std::string>();
                    const int cov_role = parse_dataset_role(role_str);
                    if (cov_role < 0) {
                        return make_error("unknown covariate role '" + role_str +
                                          "' (line " + std::to_string(line_no) +
                                          "); expected past_covariate or future_covariate "
                                          "(aliases: past, future, known_covariate)", 400);
                    }
                    // A covariate cannot have role 'target' — only the line's top-level
                    // "values" is the target. Otherwise the covariate would be SCORED as a
                    // training label (silent loss corruption). Reject at ingest.
                    if (cov_role == 0 /* CHRONOS_ROLE_TARGET */) {
                        return make_error("a covariate's role cannot be 'target' (line " +
                                          std::to_string(line_no) +
                                          "); use past_covariate or future_covariate", 400);
                    }
                    if (cov.contains("values") && !cov["values"].is_array()) {
                        return make_error("covariate 'values' must be an array (line " +
                                          std::to_string(line_no) + ")", 400);
                    }
                    // Element-level validation for covariate values: reject non-finite numbers.
                    if (cov.contains("values") && cov["values"].is_array()) {
                        for (const auto & cv : cov["values"]) {
                            if (cv.is_number()) {
                                double d = cv.get<double>();
                                if (!std::isfinite(d)) {
                                    return make_error("non-finite value in covariate 'values' array (line " +
                                                      std::to_string(line_no) + ")", 400);
                                }
                            }
                        }
                    }
                }
            }

            stats.accum_series(static_cast<int64_t>(jvals.size()), smin, smax, snull);

            // ── (e) caps ────────────────────────────────────────────────────
            if (stats.n_series > MAX_SERIES) {
                return make_error("too many series (max " + std::to_string(MAX_SERIES) + ")", 400);
            }
            if (stats.n_points > MAX_TOTAL_POINTS) {
                return make_error("too many total data points (max " +
                                  std::to_string(MAX_TOTAL_POINTS) + ")", 400);
            }

            normalised_jsonl += obj.dump() + "\n";
        }

        if (line_no == 0) {
            return make_error("body must contain at least one series (JSONL)", 400);
        }

        // ── (f) stats already accumulated above ─────────────────────────────

        // ── (g) write to tmp file and upload to S3 ───────────────────────────
        const std::string dataset_id = "ds_" + random_string();
        const std::string s3_key     = "chronos/collections/" + col_id + "/datasets/" +
                                        dataset_id + ".jsonl";

        const std::string tmp_path = make_temp_file_path("chronos-ds");
        if (tmp_path.empty()) {
            return make_error("Failed to create temp file for dataset upload", 500);
        }
        {
            std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
            if (!ofs || !ofs.write(normalised_jsonl.data(), static_cast<std::streamsize>(normalised_jsonl.size())) || !ofs.flush()) {
                ofs.close();
                std::remove(tmp_path.c_str());
                return make_error("Failed to write dataset to temp file", 500);
            }
        }

        const bool put_ok = s3_->put_object(s3_key, tmp_path);
        // Clean up tmp file regardless of outcome
        std::remove(tmp_path.c_str());

        if (!put_ok) {
            return make_error("S3 upload failed for dataset " + dataset_id, 500);
        }

        // s3_uri: store the key (callers can prefix with s3://bucket if needed)
        const std::string s3_uri = s3_key;

        // ── (h) persist dataset record ───────────────────────────────────────
        const int64_t created_at = static_cast<int64_t>(std::time(nullptr));
        const json stats_json = stats.to_json();
        db_dataset_create(db_, dataset_id, col_id, s3_uri,
                          stats.n_series, stats.n_points, stats_json, created_at);

        // ── (i) return summary ───────────────────────────────────────────────
        json resp;
        resp["dataset_id"] = dataset_id;
        resp["n_series"]   = stats.n_series;
        resp["n_points"]   = stats.n_points;
        resp["stats"]      = stats_json;

        auto res    = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(resp);
        return res;
    };

    // ── GET /v1/collections/:id/datasets ───────────────────────────────────
    // List datasets for a collection.  Path param: req.get_param("id")
    this->get_datasets = [this](const server_http_req & req) -> server_http_res_ptr {
        if (!server_db_available(db_)) {
            return make_error("Database not configured (--db-connection required)", 503);
        }

        const std::string col_id = req.get_param("id");
        const json        col    = db_collection_get(db_, col_id);
        if (col.empty()) {
            return make_error("Collection not found: " + col_id, 404);
        }

        const auto datasets = db_datasets_list(db_, col_id);
        json arr = json::array();
        for (const auto & d : datasets) {
            arr.push_back(d);
        }

        auto res    = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(arr);
        return res;
    };

    // ── POST /v1/collections/:id/train ──────────────────────────────────────
    // Start an async Chronos-2 fine-tuning job on the collection's datasets.
    // Body (all optional; defaults from llama_chronos_train_default_params,
    // except epochs=10 and holdout_fraction=0.1 which are server-side defaults):
    //   {"context_length","horizon","epochs","lr","eps","weight_decay",
    //    "max_grad_norm","holdout_fraction","seed","dataset_ids":[...]}
    // "batch" is reserved and rejected with 400.
    // 202 → {job_id,collection_id,job_kind:"chronos",status:"queued",object:...}
    this->post_train = [this](const server_http_req & req) -> server_http_res_ptr {
        // ── gates ────────────────────────────────────────────────────────────
        if (!server_db_available(db_)) {
            return make_error("Database not configured (--db-connection required)", 503);
        }
        const std::string col_id = req.get_param("id");
        const json        col    = db_collection_get(db_, col_id);
        if (col.empty()) {
            return make_error("Collection not found: " + col_id, 404);
        }
        if (!s3_) {
            return make_error("S3 not configured (--s3-endpoint required for training)", 503);
        }
        if (!pool_ || pool_->base_model_path().empty()) {
            return make_error("No base Chronos-2 model configured (--chronos-model required)", 503);
        }
        if (!training_ctx_) {
            return make_error("Training subsystem unavailable", 503);
        }

        // ── parse body ───────────────────────────────────────────────────────
        json body = json::object();
        if (!req.body.empty()) {
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                return make_error(std::string("Invalid JSON: ") + e.what(), 400);
            }
            if (!body.is_object()) {
                return make_error("Request body must be a JSON object", 400);
            }
        }

        // ── hyperparameters (defaults from train_default_params; eps=1e-2, lr=5e-4) ──
        chronos_train_params tp = llama_chronos_train_default_params();
        // Server default: 10 epochs. The core default (100) is a CLI/offline
        // setting — a 120M model overfits in ~5 epochs at higher lr, so the
        // OpenAPI-documented server default is 10.
        tp.epochs = 10;
        // Server default: hold out the last 10% of windows for eval loss.
        // (Core default is 0.0; the trainer silently disables holdout when the
        // split would leave 0 train or 0 eval windows.)
        tp.holdout_fraction = 0.1f;
        // integer fields: [key, dst, lo, hi]
        auto set_int = [&body](const char * key, int & dst, long lo, long hi,
                               std::string & err) -> bool {
            if (!body.contains(key) || body[key].is_null()) return true;
            if (!body[key].is_number()) { err = std::string("'") + key + "' must be a number"; return false; }
            long v = (long) body[key].get<double>();
            if (v < lo || v > hi) {
                err = std::string("'") + key + "' out of range [" + std::to_string(lo) + "," + std::to_string(hi) + "]";
                return false;
            }
            dst = (int) v;
            return true;
        };
        // float fields: lo bound (strict_lo = must be strictly greater), hi bound (inclusive).
        // Pass std::numeric_limits<double>::infinity() for hi to skip upper bound check.
        auto set_float = [&body](const char * key, float & dst,
                                 double lo, bool strict_lo,
                                 double hi,
                                 std::string & err) -> bool {
            if (!body.contains(key) || body[key].is_null()) return true;
            if (!body[key].is_number()) { err = std::string("'") + key + "' must be a number"; return false; }
            double v = body[key].get<double>();
            const bool lo_ok = strict_lo ? v > lo : v >= lo;
            const bool hi_ok = v <= hi;   // works for hi==inf: finite v <= inf is always true
            if (!std::isfinite(v) || !lo_ok || !hi_ok) {
                if (!std::isfinite(v) || !lo_ok) {
                    err = std::string("'") + key + "' must be a finite number " +
                          (strict_lo ? "> " : ">= ") + std::to_string(lo);
                } else {
                    err = std::string("'") + key + "' must be <= " + std::to_string(hi);
                }
                return false;
            }
            dst = (float) v;
            return true;
        };

        std::string verr;
        if (!set_int  ("context_length", tp.context_length, 1, 8192,  verr)) return make_error(verr, 400);
        if (!set_int  ("horizon",        tp.horizon,        1, 1024,  verr)) return make_error(verr, 400);
        if (!set_int  ("epochs",         tp.epochs,         1, 1000,  verr)) return make_error(verr, 400);
        if (body.contains("batch") && !body["batch"].is_null()) {
            return make_error("'batch' is reserved and not yet supported; omit it", 400);
        }
        if (!set_float("lr",             tp.lr,             0.0, true,  1.0,    verr)) return make_error(verr, 400);
        if (!set_float("eps",            tp.eps,            0.0, true,  1.0,    verr)) return make_error(verr, 400);
        if (!set_float("weight_decay",   tp.weight_decay,   0.0, false, 1.0,    verr)) return make_error(verr, 400);
        if (!set_float("max_grad_norm",  tp.max_grad_norm,  0.0, false, 1000.0, verr)) return make_error(verr, 400);
        if (!set_float("holdout_fraction", tp.holdout_fraction, 0.0, false, 0.5, verr)) return make_error(verr, 400);
        if (body.contains("seed") && !body["seed"].is_null()) {
            if (!body["seed"].is_number()) return make_error("'seed' must be a number", 400);
            double sv = body["seed"].get<double>();
            if (!std::isfinite(sv) || sv < 0.0) return make_error("'seed' must be a non-negative number", 400);
            tp.seed = (uint32_t) (unsigned long long) sv;
        }

        // ── dataset_ids (optional; omitted ⇒ all datasets) ───────────────────
        std::vector<std::string> dataset_ids;
        if (body.contains("dataset_ids") && !body["dataset_ids"].is_null()) {
            if (!body["dataset_ids"].is_array()) {
                return make_error("'dataset_ids' must be an array of strings", 400);
            }
            for (const auto & v : body["dataset_ids"]) {
                if (!v.is_string()) return make_error("'dataset_ids' must be an array of strings", 400);
                dataset_ids.push_back(v.get<std::string>());
            }
        }

        // ── cross_learning (optional bool, default false) ─────────────────────
        // When true all target/covariate series share group_id=0 so the trainer
        // enables cross-series GroupSelfAttention across the entire dataset.
        bool cross_learning = false;
        if (body.contains("cross_learning") && !body["cross_learning"].is_null()) {
            if (!body["cross_learning"].is_boolean()) {
                return make_error("'cross_learning' must be a boolean", 400);
            }
            cross_learning = body["cross_learning"].get<bool>();
        }

        // ── pre-spawn validation from dataset DB stats (no S3 fetch) ──────────
        // Reject impossible configurations with a 400 BEFORE claiming the
        // training slot, instead of a 202 that fails minutes later.
        {
            const std::vector<json> all_rows = db_datasets_list(db_, col_id);
            std::vector<json> selected;
            if (dataset_ids.empty()) {
                selected = all_rows;
            } else {
                for (const auto & want : dataset_ids) {
                    const json * found = nullptr;
                    for (const auto & row : all_rows) {
                        if (row.value("id", std::string()) == want) { found = &row; break; }
                    }
                    if (!found) {
                        return make_error("dataset not found in collection " + col_id + ": " + want +
                                          "; list valid ids via GET /v1/collections/" + col_id + "/datasets", 400);
                    }
                    selected.push_back(*found);
                }
            }

            // Checks (a)/(b) below use each row's persisted `stats`
            // (length_min/length_max). Rows without usable stats are skipped
            // here; the worker re-validates from the actual data.
            if (selected.empty()) {
                return make_error(
                    "collection has no datasets to train on; upload one via POST /v1/collections/" +
                    col_id + "/datasets", 400);
            }

            std::string ref_ds;              // first dataset with usable stats
            int64_t     ref_len = -1;        // its (uniform) series length
            for (const auto & row : selected) {
                if (!row.contains("stats") || !row["stats"].is_object()) continue;
                const json & st = row["stats"];
                if (!st.contains("length_min") || !st["length_min"].is_number() ||
                    !st.contains("length_max") || !st["length_max"].is_number()) {
                    continue;
                }
                const int64_t     lmin  = st["length_min"].get<int64_t>();
                const int64_t     lmax  = st["length_max"].get<int64_t>();
                const std::string ds_id = row.value("id", std::string());

                // (a) all series across the selected datasets must have equal length
                if (lmin != lmax) {
                    return make_error(
                        "dataset " + ds_id + " contains series of unequal lengths (min " +
                        std::to_string(lmin) + ", max " + std::to_string(lmax) +
                        "); all series must have equal length — re-upload with equal-length series"
                        " or exclude it via 'dataset_ids'", 400);
                }
                if (ref_len < 0) {
                    ref_len = lmin;
                    ref_ds  = ds_id;
                } else if (lmin != ref_len) {
                    return make_error(
                        "all series across the selected datasets must have equal length; found " +
                        std::to_string(ref_len) + " in " + ref_ds + " vs " +
                        std::to_string(lmin) + " in " + ds_id +
                        "; re-upload with matching lengths or select compatible datasets via 'dataset_ids'", 400);
                }

                // (b) series must fit at least one (context, horizon) window
                const int64_t need = (int64_t) tp.context_length + (int64_t) tp.horizon;
                if (lmin < need) {
                    return make_error(
                        "series length " + std::to_string(lmin) + " in dataset " + ds_id +
                        " is shorter than context_length + horizon = " +
                        std::to_string(tp.context_length) + " + " + std::to_string(tp.horizon) +
                        " = " + std::to_string(need) +
                        "; use a smaller context_length and/or horizon", 400);
                }
            }
        }

        // Build the job id BEFORE claiming the slot: nothing that can throw must
        // sit between the claim and the try (a throw there would leak is_training →
        // 409 forever). random_string()/string alloc happen here, pre-claim.
        const std::string job_id = "cjob_" + random_string();

        // ── claim the single global training slot (TOCTOU lock pattern) ──────
        // Chronos and LLM fine-tuning are mutually exclusive (one training job
        // at a time). Do NOT call try_enter_training_mode — chronos never touches
        // the llama ctx.
        {
            std::lock_guard<std::mutex> lock(training_ctx_->mtx);
            if (training_ctx_->is_training.load()) {
                return make_error("A training job is already running", 409);
            }
            training_ctx_->is_training.store(true);
        }
        // From here the is_training slot is claimed. The very next statement is the
        // try; its catch releases the slot, and once the detached worker is spawned
        // its RAII guard owns releasing is_training on every exit path.
        try {
            auto job = std::make_shared<training_job>();
            job->id            = job_id;
            job->job_kind      = "chronos";
            job->collection_id = col_id;
            job->created_at    = static_cast<int64_t>(std::time(nullptr));
            job->total_epochs.store(tp.epochs);
            job->sse_queue     = std::make_shared<training_sse_queue>();
            job->set_status(training_job_status::QUEUED);

            {
                std::lock_guard<std::mutex> lk(chronos_jobs_mtx_);
                chronos_jobs_[job_id] = job;
            }

            // Persist the job row (job_kind='chronos', collection_id, config=body).
            db_training_job_create_chronos(db_, job_id, col_id, pool_->base_model_path(),
                                           "queued", job->created_at, body);

            // Spawn the detached worker (owns is_training release + ctx free on EVERY exit).
            std::thread([this, job, dataset_ids, tp, cross_learning]() {
                this->run_train_worker(job, dataset_ids, tp, cross_learning);
            }).detach();
        } catch (const std::exception & e) {
            training_ctx_->is_training.store(false);   // release the slot we claimed
            return make_error(std::string("Failed to start training worker: ") + e.what(), 500);
        }

        json resp = {
            {"job_id",        job_id},
            {"collection_id", col_id},
            {"job_kind",      "chronos"},
            {"status",        "queued"},
            {"object",        "chronos.training.job"},
        };
        auto res    = std::make_unique<server_http_res>();
        res->status = 202;
        res->data   = safe_json_to_str(resp);
        return res;
    };

    // ── GET /v1/collections/:id/jobs/:jid ───────────────────────────────────
    this->get_job = [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string col_id = req.get_param("id");
        const std::string jid    = req.get_param("jid");

        auto job = find_job(jid);
        if (job && (col_id.empty() || job->collection_id == col_id)) {
            auto res    = std::make_unique<server_http_res>();
            res->status = 200;
            res->data   = safe_json_to_str(chronos_job_to_json(job));
            return res;
        }

        // Fall back to the DB for historical jobs (post-restart replay).
        if (server_db_available(db_)) {
            json dbjob = db_training_job_get(db_, jid);
            if (!dbjob.is_null() && !dbjob.empty()) {
                auto res    = std::make_unique<server_http_res>();
                res->status = 200;
                // Map the flat DB row into the chronos job shape (parity with
                // chronos_job_to_json) so historical jobs render identically.
                res->data   = safe_json_to_str(chronos_db_job_to_json(dbjob));
                return res;
            }
        }
        return make_error("Job not found: " + jid, 404);
    };

    // ── GET /v1/collections/:id/jobs/:jid/events (SSE) ──────────────────────
    this->get_job_events = [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string col_id = req.get_param("id");
        const std::string jid    = req.get_param("jid");

        auto job = find_job(jid);
        if (!job || (!col_id.empty() && job->collection_id != col_id)) {
            return make_error("Job not found: " + jid, 404);
        }
        auto sse_queue = job->sse_queue;
        if (!sse_queue) {
            return make_error("No event stream available for this job", 400);
        }

        auto res           = std::make_unique<server_http_res>();
        res->status        = 200;
        res->content_type  = "text/event-stream";
        res->headers["Cache-Control"] = "no-cache";
        res->headers["Connection"]    = "keep-alive";

        // subscribe() seeds this connection with the in-memory backlog
        // (job_start + epochs + terminal) atomically with registration, then
        // delivers the live tail. A reader connecting mid-run, reconnecting, or
        // connecting after completion therefore always sees the full history.
        //
        // Optional `?seq=<n>` query param supports reconnect dedup: backlog
        // entries with seq <= n are skipped when seeding (the client has
        // already rendered them). Live-tail events are unaffected.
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
            // Terminal + drained → sentinel. is_done() is only true after
            // finish(); a subscriber that joined a finished job is born done.
            if (sub->is_done() && sub->empty()) {
                output = "data: [DONE]\n\n";
                return false;
            }
            output = ": keep-alive\n\n";
            return true;
        };
        return res;
    };

    // ── POST /v1/collections/:id/jobs/:jid/cancel ───────────────────────────
    this->post_job_cancel = [this](const server_http_req & req) -> server_http_res_ptr {
        const std::string col_id = req.get_param("id");
        const std::string jid    = req.get_param("jid");

        auto job = find_job(jid);
        if (!job || (!col_id.empty() && job->collection_id != col_id)) {
            return make_error("Job not found: " + jid, 404);
        }

        const training_job_status st = job->get_status();
        std::string reported;
        if (st == training_job_status::COMPLETED ||
            st == training_job_status::FAILED    ||
            st == training_job_status::CANCELLED) {
            // Already terminal — report the current status.
            reported = server_training_routes::status_to_string(st);
        } else {
            // Cooperative cancel: the worker's train callback returns false and
            // the run stops after the current window.
            job->cancel_requested.store(true);
            reported = (st == training_job_status::RUNNING) ? "cancelling" : "cancelled";
        }

        json resp = { {"job_id", jid}, {"status", reported} };
        auto res    = std::make_unique<server_http_res>();
        res->status = 202;
        res->data   = safe_json_to_str(resp);
        return res;
    };
}

// ─────────────────────────────────────────────────────────────────────────────
// find_job — look up a chronos job in the dedicated map (thread-safe).
// ─────────────────────────────────────────────────────────────────────────────
std::shared_ptr<training_job> server_collections_routes::find_job(const std::string & jid) {
    std::lock_guard<std::mutex> lk(chronos_jobs_mtx_);
    auto it = chronos_jobs_.find(jid);
    return it != chronos_jobs_.end() ? it->second : nullptr;
}

// ─────────────────────────────────────────────────────────────────────────────
// make_error — mirrors server_chronos_routes::make_error
// ─────────────────────────────────────────────────────────────────────────────

server_http_res_ptr server_collections_routes::make_error(const std::string & message, int status) {
    auto res    = std::make_unique<server_http_res>();
    res->status = status;

    json error_obj = {
        {"error", {
            {"message", message},
            {"type",    status >= 500 ? "server_error" : "invalid_request_error"},
            {"code",    status}
        }}
    };

    res->data = safe_json_to_str(error_obj);
    return res;
}

// ─────────────────────────────────────────────────────────────────────────────
// run_train_worker — the detached Chronos-2 training worker (Phase 3, Task 7).
//
// Sequence:
//   load FRESH copy of base → gather+parse datasets → train (cooperative cancel)
//   → save GGUF → validate against base (hard gate) → upload to S3 → register
//   'ready' (sync) → evict pool entry → mark completed.
//
// CRITICAL invariants:
//   * Trains a fresh loaded COPY of the base model, NEVER a served pool ctx
//     (the trainer mutates weights in place; a partial update would corrupt live
//     forecasts).
//   * A RAII guard releases the global is_training slot AND frees the training
//     ctx on EVERY exit path (success / each failure / cancel / exception).
// ─────────────────────────────────────────────────────────────────────────────
void server_collections_routes::run_train_worker(
        std::shared_ptr<training_job> job,
        std::vector<std::string>      dataset_ids,
        chronos_train_params          tp,
        bool                          cross_learning)
{
    const std::string    job_id        = job->id;
    const std::string    collection_id = job->collection_id;
    auto                 sse           = job->sse_queue;
    server_db_ctx *      db            = db_;
    s3_client *          s3            = s3_.get();
    chronos_model_pool * pool          = pool_;

    // ── RAII: free the training copy AND release the global slot on every exit ──
    chronos_ctx * job_ctx = nullptr;
    struct TrainGuard {
        std::atomic<bool> * is_training;
        chronos_ctx **      ctx;
        ~TrainGuard() {
            if (ctx && *ctx) { llama_chronos_free(*ctx); *ctx = nullptr; }
            if (is_training) { is_training->store(false); }
        }
    } guard{ training_ctx_ ? &training_ctx_->is_training : nullptr, &job_ctx };

    // ── temp-file cleanup on exit ─────────────────────────────────────────────
    std::vector<std::string> tmp_files;
    struct TmpCleanup {
        std::vector<std::string> * files;
        ~TmpCleanup() { if (files) { for (const auto & f : *files) std::remove(f.c_str()); } }
    } tmp_cleanup{ &tmp_files };

    auto now = []() -> int64_t { return static_cast<int64_t>(std::time(nullptr)); };

    // Push an SSE event and optionally persist for replay. Every event is
    // stamped with a per-job monotonic seq BEFORE dump, so the persisted payload
    // (stored in the `message` column) carries its seq for reconnect dedup.
    auto push_event = [&](const std::string & type, json fields, bool persist) {
        const int64_t seq = job->next_event_seq();
        json ev;
        ev["type"] = type;
        ev["seq"]  = seq;
        for (auto it = fields.begin(); it != fields.end(); ++it) {
            ev[it.key()] = it.value();
        }
        const std::string payload = ev.dump();
        if (sse) { sse->push(seq, payload); }
        if (persist && db) {
            db_training_event_insert(db, job_id, type, now(), payload,
                                     job->current_epoch.load(),
                                     job->current_batch.load(),
                                     job->total_batches.load(),
                                     json::object());
        }
    };

    // Terminal failure: mark FAILED, emit failed{error}, persist, finish SSE.
    auto fail = [&](const std::string & msg) {
        job->set_error(msg);
        job->set_status(training_job_status::FAILED);
        job->finished_at.store(now());
        push_event("failed", json{ {"error", msg} }, /*persist=*/true);
        if (db) {
            db_training_job_update_status(db, job_id, "failed", now(), msg, "", "", "", false);
        }
        if (sse) { sse->finish(); }
        LOG_WRN("chronos-train: job=%s collection=%s FAILED: %s\n",
                job_id.c_str(), collection_id.c_str(), msg.c_str());
    };

    // Terminal cancel: mark CANCELLED, emit cancelled event, persist, finish SSE.
    // Used both for the trainer's cooperative-cancel return (rc==2) and for a
    // cancel observed between dataset downloads (before training starts).
    auto finish_cancelled = [&]() {
        job->set_status(training_job_status::CANCELLED);
        job->finished_at.store(now());
        push_event("cancelled", json::object(), /*persist=*/true);
        if (db) {
            db_training_job_update_status(db, job_id, "cancelled", now(), "cancelled by user", "", "", "", false);
        }
        if (sse) { sse->finish(); }
        LOG_INF("chronos-train: job=%s cancelled\n", job_id.c_str());
    };

    try {
        job->set_status(training_job_status::RUNNING);
        job->started_at.store(now());
        push_event("job_start", json{ {"job_id", job_id}, {"total_epochs", tp.epochs} }, /*persist=*/true);

        // ── backend: env override, else server default (params.chronos_backend) ──
        const char * be_env = std::getenv("CHRONOS_TRAIN_BACKEND");
        std::string  backend = (be_env && *be_env) ? std::string(be_env) : params_.chronos_backend;
        if (backend.empty()) { backend = "cpu"; }

        const std::string base_path = pool ? pool->base_model_path() : std::string();
        if (base_path.empty()) { fail("no base Chronos-2 model configured for training"); return; }

        // ── load a FRESH copy of the base model (never a served ctx) ──
        job_ctx = llama_chronos_load_dev(base_path.c_str(), backend.c_str());
        if (!job_ctx) {
            fail("failed to load base model copy for training (backend=" + backend + ")");
            return;
        }

        // ── resolve which datasets to train on ──
        std::vector<json> ds_rows;
        if (dataset_ids.empty()) {
            ds_rows = db ? db_datasets_list(db, collection_id) : std::vector<json>{};
        } else {
            for (const auto & id : dataset_ids) {
                json row = db ? db_dataset_get(db, id) : json::object();
                if (row.empty()) { fail("dataset not found: " + id); return; }
                if (row.value("collection_id", std::string()) != collection_id) {
                    fail("dataset " + id + " does not belong to collection " + collection_id);
                    return;
                }
                ds_rows.push_back(std::move(row));
            }
        }
        if (ds_rows.empty()) { fail("collection has no datasets to train on"); return; }

        // ── download + parse into training series (SERVER JSON lib) ──────────
        // Stable backing storage: pointers in chronos_train_series are raw
        // (const char* / const float*) so they MUST be fixed up AFTER all
        // pushes to id_storage / value_storage — any intervening push could
        // reallocate those vectors and dangle the pointers.
        //
        // Multivariate / covariate layout (Task 1):
        //   * For each dataset line we emit ONE TARGET series plus one entry per
        //     covariate in the line's "covariates" array.
        //   * group_id controls cross-series GroupSelfAttention:
        //       cross_learning=false → each line gets its own distinct group_id
        //                             (isolated; no cross-series attention)
        //       cross_learning=true  → every series gets group_id=0 (full batch
        //                             cross-attention across the dataset)
        //   * All series passed to the native trainer MUST share the same
        //     n_values (validated here before the train call).
        //   * Future covariates: pass full-length `values` with future=NULL /
        //     n_future=0; the trainer reads the horizon region from
        //     values[s+ctx_len:] per window.
        std::vector<chronos_train_series> series;
        std::vector<std::vector<float>>   value_storage;
        std::vector<std::string>          id_storage;
        int32_t next_group    = 0;   // per-line group counter (cross_learning=false)
        int     n_targets     = 0;   // count TARGET series for ≥1 validation

        // Helpers: parse a JSON values array → vector<float>.
        // null → NaN for BOTH targets and covariates: the trainer NaN-masks
        // missing values end-to-end (instance-norm skips NaN, patch features get
        // value=0/mask=0, NaN labels drop out of loss+grad via row_mask).
        // Non-finite NUMBERS (NaN/Inf literals) are still rejected — ingest
        // rejects them too, so hitting one here means a pre-guard dataset.
        auto parse_vals_target = [&](const json & arr, const std::string & ctx_label,
                                     std::vector<float> & out) -> bool {
            out.reserve(arr.size());
            for (const auto & v : arr) {
                if (v.is_null()) {
                    // missing observation → NaN (trainer masks it from features + labels)
                    out.push_back(std::numeric_limits<float>::quiet_NaN());
                    continue;
                }
                if (!v.is_number()) {
                    fail(ctx_label + ": 'values' must contain numbers or nulls");
                    return false;
                }
                double d = v.get<double>();
                if (!std::isfinite(d)) {
                    fail(ctx_label + ": 'values' contains a non-finite number; use null for missing values");
                    return false;
                }
                out.push_back(static_cast<float>(d));
            }
            return true;
        };

        auto parse_vals_covariate = [&](const json & arr, const std::string & ctx_label,
                                        std::vector<float> & out) -> bool {
            out.reserve(arr.size());
            for (const auto & v : arr) {
                if (v.is_null()) {
                    // null in a covariate → NaN (acceptable; trainer treats as missing)
                    out.push_back(std::numeric_limits<float>::quiet_NaN());
                    continue;
                }
                if (!v.is_number()) {
                    fail(ctx_label + ": covariate 'values' must be numbers or null");
                    return false;
                }
                double d = v.get<double>();
                if (!std::isfinite(d)) {
                    fail(ctx_label + ": covariate 'values' contains a non-finite number; use null for missing values");
                    return false;
                }
                out.push_back(static_cast<float>(d));
            }
            return true;
        };

        // Duplicate series ids (targets AND covariates) make the trainer bail
        // with a stderr-only error — pre-replicate the check here with a
        // message that names the id and the dataset(s) involved.
        std::unordered_map<std::string, std::string> id_to_dataset;   // series id → dataset id
        auto check_unique_id = [&](const std::string & sid, const std::string & ds_id) -> bool {
            const auto ins = id_to_dataset.emplace(sid, ds_id);
            if (!ins.second) {
                if (ins.first->second == ds_id) {
                    fail("duplicate series id '" + sid + "' appears twice in dataset " + ds_id +
                         "; re-upload the dataset with unique ids");
                } else {
                    fail("duplicate series id '" + sid + "' appears in datasets " +
                         ins.first->second + " and " + ds_id +
                         "; re-upload or select one via 'dataset_ids'");
                }
                return false;
            }
            return true;
        };

        for (const auto & row : ds_rows) {
            // Honor a cancel between dataset downloads — with many/large
            // datasets a cancel would otherwise not take effect until the
            // first training-callback fires.
            if (job->cancel_requested.load()) {
                finish_cancelled();
                return;
            }

            const std::string ds_id  = row.value("id",     std::string());
            const std::string s3_key = row.value("s3_uri", std::string());   // datasets store the raw key
            if (s3_key.empty()) { fail("dataset " + ds_id + " has no s3_uri"); return; }
            if (!s3)            { fail("S3 not configured (required to fetch datasets)"); return; }

            std::string local = make_temp_file_path("chronos-train-ds");
            if (local.empty()) { fail("failed to create temp file for dataset " + ds_id); return; }
            tmp_files.push_back(local);

            if (!s3->get_object(s3_key, local)) {
                fail("failed to download dataset " + ds_id + " from S3");
                return;
            }

            std::ifstream in(local);
            if (!in) { fail("failed to open downloaded dataset " + ds_id); return; }

            std::string line;
            int line_no = 0;
            while (std::getline(in, line)) {
                bool blank = true;
                for (char c : line) { if (c != ' ' && c != '\t' && c != '\r' && c != '\n') { blank = false; break; } }
                if (blank) continue;
                ++line_no;

                json obj;
                try {
                    obj = json::parse(line);
                } catch (const std::exception &) {
                    fail("dataset " + ds_id + ": invalid JSON on line " + std::to_string(line_no));
                    return;
                }
                // Defense-in-depth (beyond the ingest guard): a top-level "role"
                // key means the flat forecast format — the covariate line would
                // silently be trained as a TARGET. Reject like ingest does.
                if (obj.contains("role")) {
                    fail("dataset " + ds_id + ": 'role' is not valid on a series line — covariates "
                         "go in the nested 'covariates' array (the flat forecast format is not "
                         "accepted for uploads)");
                    return;
                }
                if (!obj.contains("values") || !obj["values"].is_array()) {
                    fail("dataset " + ds_id + ": 'values' must be an array (line " + std::to_string(line_no) + ")");
                    return;
                }

                const std::string line_ctx = "dataset " + ds_id + " line " + std::to_string(line_no);

                // ── TARGET values ────────────────────────────────────────────
                std::vector<float> tgt_vals;
                if (!parse_vals_target(obj["values"], line_ctx + " (target)", tgt_vals)) {
                    return;   // fail() already called
                }
                if (tgt_vals.empty()) { continue; }

                const std::string tgt_id = (obj.contains("id") && obj["id"].is_string())
                    ? obj["id"].get<std::string>()
                    : (ds_id + ":" + std::to_string(line_no));
                if (!check_unique_id(tgt_id, ds_id)) {
                    return;   // fail() already called
                }

                const int32_t line_group = cross_learning ? 0 : next_group++;

                id_storage.push_back(tgt_id);
                value_storage.push_back(std::move(tgt_vals));

                chronos_train_series tgt_ts{};
                tgt_ts.id       = nullptr;   // fixed up after all pushes
                tgt_ts.role     = CHRONOS_ROLE_TARGET;
                tgt_ts.dtype    = 0;
                tgt_ts.values   = nullptr;   // fixed up after all pushes
                tgt_ts.n_values = value_storage.back().size();
                tgt_ts.future   = nullptr;
                tgt_ts.n_future = 0;
                tgt_ts.group_id = line_group;
                series.push_back(tgt_ts);
                ++n_targets;

                // ── COVARIATES (optional) ─────────────────────────────────────
                if (obj.contains("covariates") && obj["covariates"].is_array()) {
                    int cov_idx = 0;
                    for (const auto & cov : obj["covariates"]) {
                        ++cov_idx;
                        const std::string cov_ctx = line_ctx + " covariate[" + std::to_string(cov_idx) + "]";

                        if (!cov.is_object()) {
                            fail(cov_ctx + ": covariate must be a JSON object");
                            return;
                        }
                        if (!cov.contains("role") || !cov["role"].is_string()) {
                            fail(cov_ctx + ": covariate must have a 'role' string");
                            return;
                        }
                        const std::string role_str = cov["role"].get<std::string>();
                        const int cov_role = parse_dataset_role(role_str);
                        if (cov_role < 0) {
                            fail(cov_ctx + ": unknown covariate role '" + role_str + "'");
                            return;
                        }
                        // Defense-in-depth (beyond the ingest guard): a covariate must
                        // never carry role 'target' — it would be SCORED as a training
                        // label (silent loss corruption). Reject here too, so a dataset
                        // persisted before the ingest guard (or via any non-ingest path)
                        // cannot inject an extra scored target into the line's group.
                        if (cov_role == CHRONOS_ROLE_TARGET) {
                            fail(cov_ctx + ": a covariate's role cannot be 'target'");
                            return;
                        }
                        if (!cov.contains("values") || !cov["values"].is_array()) {
                            fail(cov_ctx + ": covariate must have a 'values' array");
                            return;
                        }

                        std::vector<float> cov_vals;
                        if (!parse_vals_covariate(cov["values"], cov_ctx, cov_vals)) {
                            return;   // fail() already called
                        }
                        if (cov_vals.empty()) {
                            // the trainer rejects zero-length series — pre-replicate
                            fail(cov_ctx + ": covariate 'values' is empty; provide one value "
                                 "per target timestep (or drop the covariate)");
                            return;
                        }

                        const std::string cov_id = (cov.contains("id") && cov["id"].is_string())
                            ? cov["id"].get<std::string>()
                            : (tgt_id + ":cov" + std::to_string(cov_idx));
                        if (!check_unique_id(cov_id, ds_id)) {
                            return;   // fail() already called
                        }

                        id_storage.push_back(cov_id);
                        value_storage.push_back(std::move(cov_vals));

                        chronos_train_series cov_ts{};
                        cov_ts.id       = nullptr;   // fixed up after all pushes
                        cov_ts.role     = cov_role;
                        cov_ts.dtype    = 0;
                        cov_ts.values   = nullptr;   // fixed up after all pushes
                        cov_ts.n_values = value_storage.back().size();
                        cov_ts.future   = nullptr;   // future region read from values[s+ctx_len:]
                        cov_ts.n_future = 0;
                        cov_ts.group_id = line_group;   // same group as the target line
                        series.push_back(cov_ts);
                    }
                }
            }
        }

        // ── Pre-train validation ────────────────────────────────────────────
        if (n_targets == 0) {
            fail("no usable training series parsed from the selected datasets; "
                 "each JSONL line needs a non-empty 'values' array (the line's own "
                 "'values' is the training target)");
            return;
        }

        // All series (targets AND covariates) must share the same n_values.
        {
            const size_t expected_len = series[0].n_values;
            // Enumerate offenders only on mismatch, capped at the reference
            // series + the first 5 offenders (a 10k-series dataset must not
            // produce a megabyte error message).
            size_t      n_offenders = 0;
            std::string offenders;
            for (size_t i = 1; i < series.size(); ++i) {
                if (series[i].n_values == expected_len) { continue; }
                ++n_offenders;
                if (n_offenders <= 5) {
                    if (!offenders.empty()) { offenders += ", "; }
                    offenders += id_storage[i] + ":" + std::to_string(series[i].n_values);
                }
            }
            if (n_offenders > 0) {
                std::string msg = "all series (targets and covariates) must have equal length "
                    "for training; reference " + id_storage[0] + ":" + std::to_string(expected_len) +
                    " vs {" + offenders;
                if (n_offenders > 5) {
                    msg += "} … and " + std::to_string(n_offenders - 5) + " more";
                } else {
                    msg += "}";
                }
                msg += "; re-upload with matching lengths";
                fail(msg);
                return;
            }

            // Verify context_length + horizon <= series length.
            const size_t min_len = static_cast<size_t>(tp.context_length + tp.horizon);
            if (expected_len < min_len) {
                fail("series length (" + std::to_string(expected_len) + ") must be >= "
                     "context_length + horizon (" + std::to_string(tp.context_length) + "+"
                     + std::to_string(tp.horizon) + "=" + std::to_string(min_len) +
                     "); use a smaller context_length and/or horizon");
                return;
            }
        }

        // Fix up raw pointers AFTER all storage vectors are final (no more push_back).
        for (size_t i = 0; i < series.size(); ++i) {
            series[i].id     = id_storage[i].c_str();
            series[i].values = value_storage[i].data();
        }

        // ── train the fresh copy (cooperative cancel via callback) ──
        struct CbState {
            training_job *       job;
            training_sse_queue * sse;
            server_db_ctx *      db;
            std::string          job_id;
        } cbst{ job.get(), sse.get(), db, job_id };

        chronos_train_cb cb = [](void * u, const chronos_train_progress * p) -> bool {
            auto * s = static_cast<CbState *>(u);
            s->job->current_epoch.store(p->epoch);
            s->job->total_epochs.store(p->n_epochs);
            s->job->current_batch.store(p->window);
            s->job->total_batches.store(p->n_windows);

            if (p->mean_loss >= 0.0) {
                {
                    std::lock_guard<std::mutex> lk(s->job->state_mtx);
                    // Store per-label loss when available (comparable across configs);
                    // fall back to raw mean when holdout is not active or labels not counted.
                    s->job->latest_metrics.train_loss =
                        (p->mean_loss_per_label >= 0.0) ? p->mean_loss_per_label : p->mean_loss;
                }
                const int64_t seq = s->job->next_event_seq();
                json ev = { {"type", "epoch"}, {"seq", seq}, {"epoch", p->epoch},
                            {"total_epochs", p->n_epochs}, {"mean_loss", p->mean_loss},
                            {"total_windows", p->n_windows} };
                // Emit per-label / eval fields only when valid (>= 0); absent = not applicable.
                if (p->mean_loss_per_label >= 0.0) { ev["mean_loss_per_label"] = p->mean_loss_per_label; }
                if (p->eval_loss           >= 0.0) { ev["eval_loss"]           = p->eval_loss; }
                const std::string payload = ev.dump();
                if (s->sse) { s->sse->push(seq, payload); }
                if (s->db) {
                    db_training_event_insert(s->db, s->job_id, "epoch",
                                             static_cast<int64_t>(std::time(nullptr)), payload,
                                             p->epoch, p->window, p->n_windows, json::object());
                }
            } else {
                const int64_t seq = s->job->next_event_seq();
                json ev = { {"type", "batch_done"}, {"seq", seq}, {"epoch", p->epoch}, {"window", p->window},
                            {"total_windows", p->n_windows}, {"loss", p->last_window_loss} };
                // Emit per-label loss only when valid (>= 0); absent = not applicable.
                if (p->last_window_loss_per_label >= 0.0) { ev["loss_per_label"] = p->last_window_loss_per_label; }
                // batch_done is intentionally NOT persisted (volume) and NOT
                // retained in the in-memory backlog (backlog=false); replay is
                // epoch-granularity, the live tail is window-granularity.
                if (s->sse) { s->sse->push(seq, ev.dump(), /*backlog=*/false); }
            }
            return !s->job->cancel_requested.load();   // false ⇒ cooperative cancel
        };

        const int rc = llama_chronos_train_cb(job_ctx, series.data(), series.size(), &tp, cb, &cbst);

        if (rc == 2) {
            // cancelled cooperatively
            finish_cancelled();
            return;
        }
        if (rc != 0) {
            fail("training failed (engine returned " + std::to_string(rc) + ")");
            return;
        }

        // ── save the fine-tuned weights to a GGUF ──
        std::string out_path = make_temp_file_path("chronos-train-out");
        if (out_path.empty()) { fail("failed to create temp file for trained model"); return; }
        tmp_files.push_back(out_path);

        if (!llama_chronos_save_to_file(job_ctx, out_path.c_str())) {
            fail("failed to save trained model GGUF");
            return;
        }

        // ── validate against base (HARD pre-serve gate) ──
        char verr[512] = {0};
        if (!llama_chronos_validate_file(out_path.c_str(), base_path.c_str(), verr, sizeof(verr))) {
            fail(std::string("trained model failed validation: ") + verr);
            return;
        }

        // ── upload → register 'ready' (sync) → evict ──
        if (!s3) { fail("S3 not configured (required to store trained model)"); return; }
        const std::string model_id = "cm_" + random_string();
        const std::string key      = "chronos/collections/" + collection_id +
                                      "/models/" + job_id + "/" + model_id + ".gguf";
        if (!s3->put_object(key, out_path)) {
            fail("failed to upload trained model to S3");
            return;
        }
        const std::string s3_uri = "s3://" + params_.s3.bucket + "/" + key;

        if (!db_chronos_model_create(db, model_id, collection_id, job_id, s3_uri,
                                     base_path, "ready", now())) {
            fail("failed to register trained model in database");
            return;
        }

        // next forecast lazily reloads the new model
        if (pool) { pool->evict(collection_id); }

        {
            std::lock_guard<std::mutex> lk(job->state_mtx);
            job->model_id = model_id;
            job->s3_uri   = s3_uri;
        }
        job->set_status(training_job_status::COMPLETED);
        job->finished_at.store(now());
        push_event("completed", json{ {"model_id", model_id}, {"s3_uri", s3_uri} }, /*persist=*/true);
        if (db) {
            db_training_job_update_status(db, job_id, "completed", now(), "", out_path, s3_uri, "", false);
        }
        if (sse) { sse->finish(); }
        LOG_INF("chronos-train: job=%s collection=%s COMPLETED model=%s\n",
                job_id.c_str(), collection_id.c_str(), model_id.c_str());
    } catch (const std::exception & e) {
        fail(std::string("training worker exception: ") + e.what());
    } catch (...) {
        fail("training worker exception (unknown)");
    }
    // guard + tmp_cleanup run here: free ctx, release is_training, remove temp files.
}
