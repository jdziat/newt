#pragma once

#include "server-http.h"
#include "server-db.h"
#include "chronos-model-pool.h"
#include "llama-chronos.h"

#include <string>
#include <memory>
#include <mutex>
#include <atomic>
#include <functional>

struct common_params;

//
// Chronos-2 HTTP route handlers
//
// Mirrors the server_diffusion_routes / server_video_routes pattern.
// Handlers are assigned as std::function members in the constructor body.
// Routes are registered in server.cpp via ex_wrapper.
//
// Holds a reference to the shared chronos_model_pool constructed and owned by
// server.cpp (shared with server_collections_routes).  All four HTTP handlers
// operate on the base entry (collection_id == "") — identical to the previous
// server_chronos_ctx behaviour.  T6 adds per-collection dispatch in the pool.
//

struct server_chronos_routes {
    // Takes a reference to the server-scope shared chronos_model_pool.
    // The pool must outlive this object (owned by server.cpp before route objects).
    explicit server_chronos_routes(chronos_model_pool & pool);

    // Wire DB into the pool so that acquire() can look up trained models.
    // Forwards to the shared pool — calling this from server.cpp is the canonical
    // path; avoid calling from multiple sites to prevent double-set confusion.
    void set_db(server_db_ctx * db) { pool_.set_db(db); }

    // POST /v1/forecast
    server_http_context::handler_t post_forecast;

    // POST /v1/chronos/models/load
    server_http_context::handler_t post_chronos_models_load;

    // POST /v1/chronos/models/unload
    server_http_context::handler_t post_chronos_models_unload;

    // GET  /v1/chronos/models/status
    server_http_context::handler_t get_chronos_models_status;

private:
    chronos_model_pool & pool_;  // shared instance owned by server.cpp (outlives this object)

    // Error-response helper (mirrors server_diffusion_routes::make_error)
    static server_http_res_ptr make_error(const std::string & message, int status);
};
