#pragma once

#include "server-http.h"
#include "server-db.h"
#include "server-training.h"       // training_job, training_sse_queue, server_training_ctx, status enum
#include "llama-chronos.h"    // chronos_train_params / chronos_train_series
#include "common.h"
#include "s3-client.h"

#include <string>
#include <functional>
#include <memory>
#include <map>
#include <mutex>

// Forward-declare chronos_model_pool (defined in chronos-model-pool.h).
// A real server-owned shared pool is passed in (non-null) as of T5.
struct chronos_model_pool;

//
// Chronos-2 collections HTTP route handlers
//
// Mirrors server_chronos_routes / server_diffusion_routes pattern.
// Handlers are assigned as std::function members in the constructor body.
// Routes are registered in server.cpp via ex_wrapper.
//
// PATH PARAMETER MECHANISM
// ────────────────────────
// The server_http_context router uses httplib ":param" syntax (e.g., ":id").
// Path segment captures are populated into server_http_req::params alongside
// query parameters.  Handlers retrieve them via req.get_param("id").
// This means routes are registered as:
//   ctx_http.get ("/v1/collections/:id",          ...)  // get_collection
//   ctx_http.del ("/v1/collections/:id",          ...)  // delete_collection
//   ctx_http.post("/v1/collections/:id/datasets", ...)  // post_dataset
//   ctx_http.get ("/v1/collections/:id/datasets", ...)  // get_datasets
// T3 handlers extract the collection id with: req.get_param("id")
//

struct server_collections_routes {
    server_collections_routes(const common_params & params,
                              chronos_model_pool  * pool,  // shared server-owned pool (non-null as of T5)
                              server_db_ctx       * db);

    // Wire in the DB context after server_db_init (mirrors set_db pattern used by other routes).
    void set_db(server_db_ctx * db_ctx) { db_ = db_ctx; }

    // Wire in the shared training context (server_training_routes::get_training_ctx)
    // AFTER both route objects are constructed. The chronos train worker claims the
    // single global training slot (is_training + mtx) here so chronos and LLM training
    // stay mutually exclusive. (Phase 3, Task 7.)
    void set_training_ctx(server_training_ctx * t) { training_ctx_ = t; }

    // POST /v1/collections
    server_http_context::handler_t post_collections;

    // GET  /v1/collections
    server_http_context::handler_t get_collections;

    // GET  /v1/collections/:id
    server_http_context::handler_t get_collection;

    // DELETE /v1/collections/:id
    server_http_context::handler_t delete_collection;

    // POST /v1/collections/:id/datasets
    server_http_context::handler_t post_dataset;

    // GET  /v1/collections/:id/datasets
    server_http_context::handler_t get_datasets;

    // ── Chronos-2 training (Phase 3, Task 7) ────────────────────────────────
    // POST /v1/collections/:id/train
    server_http_context::handler_t post_train;

    // GET  /v1/collections/:id/jobs/:jid
    server_http_context::handler_t get_job;

    // GET  /v1/collections/:id/jobs/:jid/events   (SSE)
    server_http_context::handler_t get_job_events;

    // POST /v1/collections/:id/jobs/:jid/cancel
    server_http_context::handler_t post_job_cancel;

private:
    // Error-response helper (mirrors server_chronos_routes::make_error)
    static server_http_res_ptr make_error(const std::string & message, int status);

    // The detached Chronos-2 training worker (load fresh copy → train → save →
    // validate → upload → register 'ready' → evict pool). Defined in the .cpp.
    void run_train_worker(std::shared_ptr<training_job> job,
                          std::vector<std::string>      dataset_ids,
                          chronos_train_params          tp,
                          bool                          cross_learning);

    server_db_ctx               * db_;
    chronos_model_pool          * pool_;
    std::unique_ptr<s3_client>    s3_;   // null if S3 not configured
    common_params                 params_;

    // Shared single global training slot (is_training + mtx). Null until
    // set_training_ctx() is called from server.cpp.
    server_training_ctx         * training_ctx_ = nullptr;

    // Chronos-2 training jobs, keyed by job id. Dedicated to the collections
    // routes (kept separate from the LLM jobs map so the two job lifecycles /
    // queues never interfere). Guarded by chronos_jobs_mtx_.
    std::map<std::string, std::shared_ptr<training_job>> chronos_jobs_;
    std::mutex                                           chronos_jobs_mtx_;

    std::shared_ptr<training_job> find_job(const std::string & jid);
};
