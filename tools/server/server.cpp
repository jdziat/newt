#include "server-context.h"
#include "server-http.h"
#include "server-models.h"
#include "server-diffusion.h"
#include "server-diffusion-train.h"
#include "server-video.h"
#include "server-ltx2-training.h"
#include "server-chronos.h"
#include "server-collections.h"
#include "server-training.h"
#include "server-downloads.h"
#include "server-common.h"
#include "server-db.h"

#include "arg.h"
#include "common.h"
#include "download.h"
#include "llama.h"
#include "log.h"
#include "s3-client.h"
#include "s3-model-cache.h"

#include <atomic>
#include <exception>
#include <random>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;
static server_download_manager g_download_manager;

static inline void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        fprintf(stderr, "Received second interrupt, terminating immediately.\n");
        exit(1);
    }

    shutdown_handler(signal);
}

// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        // Correlate one logical request across logs, proxies and retries.
        // A client-supplied id wins; otherwise the server mints one. The id
        // travels back on every response, error or success, so fleet routing
        // later has a stable key to place, retry and trace by.
        const std::string request_id = [&] {
            const auto & hdr = req.headers;
            auto it = hdr.find("X-Llama-Request-Id");
            if (it != hdr.end() && !it->second.empty() && it->second.size() <= 128) {
                return it->second;
            }
            static std::atomic<uint64_t> seq{0};
            static const uint64_t boot = std::random_device{}();
            char buf[48];
            snprintf(buf, sizeof(buf), "req-%08x-%llu", (unsigned) (boot & 0xffffffff),
                (unsigned long long) (seq.fetch_add(1) | (boot << 24)));
            return std::string(buf);
        }();

        std::string message;
        error_type error;
        try {
            auto res = func(req);
            res->headers["X-Llama-Request-Id"] = request_id;
            return res;
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const std::exception & e) {
            // treat other exceptions as server error (500)
            error = ERROR_TYPE_SERVER;
            message = e.what();
        } catch (...) {
            error = ERROR_TYPE_SERVER;
            message = "unknown error";
        }

        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        res->headers["X-Llama-Request-Id"] = request_id;
        try {
            json error_data = format_error_response(message, error);
            res->status = json_value(error_data, "code", 500);
            res->data = safe_json_to_str({{ "error", error_data }});
            SRV_WRN("got exception: %s\n", res->data.c_str());
        } catch (const std::exception & e) {
            SRV_ERR("got another exception: %s | while handling exception: %s\n", e.what(), message.c_str());
            res->data = "Internal Server Error";
        }
        return res;
    };
}

int main(int argc, char ** argv) {
    // own arguments required by this example
    common_params params;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    // validate batch size for embeddings
    // embeddings require all tokens to be processed in a single ubatch
    // see https://github.com/ggml-org/llama.cpp/issues/12836
    if (params.embedding && params.n_batch > params.n_ubatch) {
        LOG_WRN("%s: embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", __func__, params.n_batch, params.n_ubatch);
        LOG_WRN("%s: setting n_batch = n_ubatch = %d to avoid assertion failure\n", __func__, params.n_ubatch);
        params.n_batch = params.n_ubatch;
    }

    if (params.n_parallel < 0) {
        LOG_INF("%s: n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n", __func__);

        params.n_parallel = 4;
        params.kv_unified = true;
    }

    // tensor parallelism (rank 0): restrictions the lockstep runtime needs; each one logs "... is disabled under tensor parallelism"
    if (params.tp_enabled()) {
        if (params.tp_rank != 0) {
            LOG_ERR("%s: --tp-rank %d: only rank 0 runs the server; start the other ranks with llama-tp-worker\n", __func__, params.tp_rank);
            return 1;
        }
        const int n_off = tp_apply_server_guards(params);
        LOG_INF("%s: tensor parallelism over %d ranks: %d setting(s) changed (single slot, no --cache-ram / --cache-reuse; prompt reuse through rank-0 KDA checkpoints unless LLAMA_TP_CKPT=0; speculation only --spec-type mtp)\n",
                __func__, params.tp_n_ranks, n_off);
    }

    // DeepSeek V4 DSpark (Task 25B): its draft ring and the target's hidden-row ring are keyed by position, one sequence (build task B7 re-keys them by slot); with several
    // slots it is turned off for the whole server. The other drafters stay (the slot loop pauses them while several slots generate).
    // Update: the target's hidden-row ring is now keyed by (sequence, position) and every slot owns its draft state, so one server can serve both modes: the slot loop drafts only
    // while at most LLAMA_DSV4_SPEC_MAX_ACTIVE (default 1) slots generate and decodes plain batched rows otherwise. It costs one draft handle per slot (not measured on the
    // cluster yet), so it is opt-in with LLAMA_DSV4_DSPARK_MULTI=1; without it the old rule above holds.
    if (params.n_parallel > 1 && params.speculative.type == COMMON_SPECULATIVE_TYPE_DSPARK) {
        const char * multi = getenv("LLAMA_DSV4_DSPARK_MULTI");
        if (multi && strcmp(multi, "1") == 0) {
            LOG_INF("%s: DSpark with --parallel %d (LLAMA_DSV4_DSPARK_MULTI=1): drafting while at most LLAMA_DSV4_SPEC_MAX_ACTIVE (default 1) slots generate\n", __func__, params.n_parallel);
        } else {
            LOG_WRN("%s: DSpark speculative decoding is disabled: --parallel %d (set LLAMA_DSV4_DSPARK_MULTI=1 to draft while one slot generates)\n", __func__, params.n_parallel);
            params.speculative.type = COMMON_SPECULATIVE_TYPE_NONE;
        }
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    if (params.model_alias.empty() && !params.model.name.empty()) {
        params.model_alias = params.model.name;
    }

    common_init();

    // struct that contains llama context and inference
    server_context ctx_server;

    llama_backend_init();
    llama_numa_init(params.numa);

    LOG_INF("system info: n_threads = %d, n_threads_batch = %d, total_threads = %d\n", params.cpuparams.n_threads, params.cpuparams_batch.n_threads, std::thread::hardware_concurrency());
    LOG_INF("\n");
    LOG_INF("%s\n", common_params_get_system_info(params).c_str());
    LOG_INF("\n");

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        LOG_ERR("%s: failed to initialize HTTP server\n", __func__);
        return 1;
    }

    //
    // Router
    //

    // register API routes
    server_routes routes(params, ctx_server);

    // Shared Chronos-2 model pool — constructed BEFORE route objects so its lifetime
    // encloses both chronos_routes and collections_routes (C++ destroys locals in
    // reverse construction order, so pool outlives both route objects).
    // db is null here; set_db() is called below after server_db_init.
    // S3 cache is wired from params.s3 inside the pool constructor.
    chronos_model_pool chronos_pool(params, /*db=*/nullptr);

    // Create diffusion/video/training routes (needed before router mode check for proxy assignment)
    server_diffusion_routes diffusion_routes(params, &g_download_manager);
    // Training batches (Task 4 of the Krea-2 LoRA training plan). Rooted at
    // params.models_dir the same way the diffusion registry is scanned below;
    // it is its own struct because jobs (Task 6) will need a lot more state
    // (an active-job slot, SSE, etc.) that has nothing to do with image gen.
    server_diffusion_train_routes diffusion_train_routes(params.models_dir);
    // Preprocessing borrows the resident model rather than loading its own.
    diffusion_train_routes.set_diffusion_ctx(&diffusion_routes.get_diffusion_ctx());
    // A finished adapter is handed to the registry so it is listed by
    // GET /v1/diffusion/models without waiting for a rescan.
    diffusion_train_routes.set_diffusion_routes(&diffusion_routes);
    server_video_routes     video_routes(params);
    server_ltx2_training_routes ltx2_training_routes(params.models_dir, diffusion_routes.get_diffusion_ctx());
    server_chronos_routes   chronos_routes(chronos_pool);
    // Video routes borrow the diffusion registry rather than scanning a second
    // time, so a /v1/videos/generations request can name a model by its installed
    // filename and have it loaded on demand — the same contract images already
    // have. diffusion_routes is declared above, so it outlives video_routes.
    video_routes.set_model_registry(&diffusion_routes.get_registry());
    video_routes.set_image_generator(diffusion_routes.post_images_generations);
    video_routes.set_image_editor(diffusion_routes.post_images_edits);
    video_routes.set_video_generator(video_routes.post_videos_generations);
    // ── One GPU, two diffusion pipelines ────────────────────────────────────
    //
    // A video render frees the image model's device memory first. Measured on
    // Observed on GPU: with the chat image tool's model resident,
    // 94.4 of 97.9 GiB were taken and the LTX-2.5 DiT fell back to the CPU
    // without failing, turning a 2.5-minute render into an hours-long one with
    // nothing in the response to say so. The image endpoints reload on demand,
    // so the cost of evicting is one model load.
    //
    // The lambda holds the same admission lock the unload ROUTE takes, so a
    // render, a preparation, or a load in flight is left alone: this must never
    // free weights out from under a sampling image render.
    video_routes.set_image_model_evictor(
        [&diffusion_routes]() -> server_video_routes::image_eviction_result {
            server_video_routes::image_eviction_result out;
            auto & dctx = diffusion_routes.get_diffusion_ctx();
            const bool resident = dctx.is_ready();
            const bool busy = dctx.is_generating || dctx.is_preparing_generation || dctx.is_loading;
            const auto decision = video_should_evict_image_model(resident, busy);
            if (!decision.evict) {
                out.reason = decision.reason;
                if (resident) out.model = dctx.get_model_path();
                return out;
            }
            std::unique_lock<std::mutex> admission(dctx.generation_admission_mtx, std::try_to_lock);
            if (!admission) {
                // The lock itself is the last word on "busy": the flags above
                // can go true between the read and here.
                out.reason = "the image pipeline took the device first, so its model was left "
                             "resident; this render may fall back to the CPU";
                out.model  = dctx.get_model_path();
                return out;
            }
            out.model = dctx.get_model_path();
            dctx.unload();
            out.evicted = true;
            return out;
        });
    // training_routes is constructed BEFORE collections_routes so its shared
    // server_training_ctx (is_training slot, reused by the chronos train worker)
    // outlives collections_routes at teardown (reverse-order destruction).
    server_training_routes  training_routes(params, ctx_server);
    // Pass the shared pool so collections_routes can use it for per-collection dispatch (T6).
    // db_ptr is set below after server_db_init; set_db must be called after that block.
    server_collections_routes collections_routes(params, &chronos_pool, /*db=*/nullptr);

    // Initialize database persistence (optional — no-op if not configured)
    server_db_ptr db;
    if (!params.db_connection.empty()) {
        // WHO THIS SERVER IS, in a database it may share. The fleet points four
        // hosts at one PostgreSQL instance, so identity is not a nicety: it is
        // what keeps this process's startup sweep off the other three's live
        // renders (review F11).
        //
        // FROM THE MACHINE, NOT FROM `params.hostname` (review F16). That field
        // is the `--host` BIND ADDRESS, and deployment configs often set the bind host to
        // "0.0.0.0" on every host -- so passing it here gave all four servers the
        // identical owner "0.0.0.0:8080" and reproduced the cross-host clobber
        // under the real deployed config. server_db_owner_id takes no hostname at
        // all now, so the bind address cannot reach it.
        const std::string db_owner = server_db_owner_id(params.port);

        if (db_owner.empty()) {
            LOG_WRN("%s: could not determine this machine's identity (gethostname and "
                    "/etc/machine-id both unavailable); generation rows will be written "
                    "without an owner and the startup sweep will be skipped\n", __func__);
        }

        db = server_db_init(params.db_connection, db_owner);
        if (db) {
            LOG_INF("%s: database persistence enabled (owner '%s')\n",
                    __func__, db_owner.c_str());

            // P1-14. Any generation THIS SERVER still has marked in-flight
            // belongs to a previous incarnation of it -- this one has not served
            // a request yet. Those rows are what a crash leaves behind, and
            // /history reads them, so without this sweep every crash permanently
            // adds a generation to the Library that claims to still be
            // rendering. Before the listener starts, so no /history can observe
            // the poisoned state.
            //
            // Scoped to `db_owner`. An unscoped sweep here would fail every
            // render running on every OTHER fleet host, once per restart, which
            // a rolling deploy performs four times in a row.
            int unowned = 0;
            const int swept = db_generations_reconcile_stale(
                db.get(),
                "Interrupted: the server process ended while this generation was still "
                "running, and did not restart it.",
                (int64_t) time(nullptr),
                &unowned);
            if (swept > 0) {
                LOG_WRN("%s: failed %d generation(s) this server left in flight\n",
                        __func__, swept);
            }
            if (unowned > 0) {
                // Reported apart because the confidence differs: these are
                // pre-ownership rows, cleared on age alone.
                LOG_WRN("%s: failed %d ownerless generation(s) older than %lld h "
                        "(written before per-server ownership existed)\n",
                        __func__, unowned,
                        (long long) (UNOWNED_GENERATION_STALE_SECONDS / 3600));
            }
        } else {
            LOG_WRN("%s: database connection failed, continuing with in-memory only\n", __func__);
        }
    }
    server_db_ctx * db_ptr = db.get();

    // Wire DB into route handlers for persistence
    training_routes.set_db(db_ptr);
    diffusion_routes.set_db(db_ptr);
    video_routes.set_db(db_ptr);
    collections_routes.set_db(db_ptr);
    // Share the single global training slot so chronos + LLM training are mutually
    // exclusive; the chronos train worker claims/releases is_training here (T7).
    collections_routes.set_training_ctx(training_routes.get_training_ctx());
    chronos_routes.set_db(db_ptr);

    // When a GGUF download completes, add it to the diffusion model registry
    // and auto-reload model if it was waiting for missing components
    g_download_manager.set_on_complete([&diffusion_routes](const std::string & path) {
        diffusion_routes.add_model(path);
        diffusion_routes.on_component_downloaded(path);
    });

    bool is_router_server = params.model.path.empty();
    std::optional<server_models_routes> models_routes{};
    if (is_router_server) {
        // setup server instances manager
        try {
            models_routes.emplace(params, argc, argv);
        } catch (const std::exception & e) {
            LOG_ERR("%s: failed to initialize router models: %s\n", __func__, e.what());
            return 1;
        }

        // A VIDEO RENDER OWNS THE DEVICE. The router keeps several chat models
        // resident; putting the LTX-2.5 DiT next to them aborted the whole
        // server on 2026-09-16 08:09:06 with "CUDA error: the resource
        // allocation failed", which ggml raises by killing the process rather
        // than failing the request. The chat models reload on the next request,
        // so the cost of being wrong here is one model load; the cost of not
        // doing it is every chat on the host.
        video_routes.set_llm_model_evictor(
            [&models_routes]() -> server_video_routes::llm_eviction_result {
                server_video_routes::llm_eviction_result out;
                const auto unloaded = models_routes->models.unload_all_and_wait();
                out.evicted = (int) unloaded.size();
                return out;
            });

        // AND THE SAME COURTESY THE OTHER WAY. An image load used to evict
        // nothing while the video path evicted both the image model and every
        // chat model, so it went into whatever was left. On 2026-09-17 the
        // Qwen3-VL-4B text encoder could not get a 2414 MiB context with an
        // IDLE LTX-2.5 and the chat model holding 90.6 of 97.9 GB, and the
        // loader reported it as "the file itself was rejected".
        //
        // Only idle peers go. A video render in flight keeps its weights and
        // the image load takes its chances, which is what it did before.
        diffusion_routes.get_diffusion_ctx().set_peer_evictor(
            [&video_routes, &models_routes]() -> server_diffusion_ctx::peer_eviction_result {
                server_diffusion_ctx::peer_eviction_result out;

                const auto vid = video_routes.evict_video_model_if_idle();
                out.evicted += vid.evicted;
                if (vid.evicted && !vid.model.empty()) {
                    out.reason = "unloaded the idle video model";
                } else if (!vid.reason.empty()) {
                    out.reason = vid.reason;
                }

                const auto unloaded = models_routes->models.unload_all_and_wait();
                out.evicted += (int) unloaded.size();
                if (!unloaded.empty()) {
                    const std::string chat =
                        "stopped " + std::to_string(unloaded.size()) + " chat model instance(s)";
                    out.reason = out.reason.empty() ? chat : out.reason + ", " + chat;
                }
                return out;
            });

        // proxy handlers
        // note: routes.get_health stays the same
        routes.get_metrics                 = models_routes->proxy_get;
        routes.post_props                  = models_routes->proxy_post;
        routes.get_api_show                = models_routes->proxy_get;
        routes.post_completions            = models_routes->proxy_post;
        routes.post_completions_oai        = models_routes->proxy_post;
        routes.post_chat_completions       = models_routes->proxy_post;
        routes.post_responses_oai          = models_routes->proxy_post;
        // The staged video pipeline's storyboard planner reuses the normal
        // chat completion handler (proxied to the router's model instances in
        // router mode, or the local model otherwise), so planning honors the
        // same model selection, auth, and templating as every other chat call.
        video_routes.set_chat_generator(routes.post_chat_completions);
        routes.post_anthropic_messages     = models_routes->proxy_post;
        routes.post_anthropic_count_tokens = models_routes->proxy_post;
        routes.post_infill                 = models_routes->proxy_post;
        routes.post_embeddings             = models_routes->proxy_post;
        routes.post_embeddings_oai         = models_routes->proxy_post;
        routes.post_rerank                 = models_routes->proxy_post;
        routes.post_tokenize               = models_routes->proxy_post;
        routes.post_detokenize             = models_routes->proxy_post;
        routes.post_apply_template         = models_routes->proxy_post;
        routes.get_lora_adapters           = models_routes->proxy_get;
        routes.post_lora_adapters          = models_routes->proxy_post;
        routes.get_slots                   = models_routes->proxy_get;
        routes.post_slots                  = models_routes->proxy_post;
        routes.post_spec_verify_tree       = models_routes->proxy_post;

        // NOTE: Diffusion and video generation handlers are NOT proxied to child instances.
        // These models are loaded directly in the main process via the webui or CLI flags.
        // The native handlers return 503 gracefully when no model is loaded, and support
        // dynamic model loading/swapping via /v1/diffusion/models/load at runtime.

        // training proxy handlers — proxy fine-tuning requests to child instances
        // POST /v1/fine-tuning/jobs requires "model" in JSON body
        // All per-job routes require "model" query parameter (?model=name)
        training_routes.post_finetuning_jobs       = models_routes->proxy_training_post;          // model from body
        training_routes.get_finetuning_jobs         = models_routes->proxy_training_get;           // model from query
        training_routes.get_finetuning_job           = models_routes->proxy_training_get;          // model from query
        training_routes.get_finetuning_job_events    = models_routes->proxy_training_get;          // model from query
        training_routes.post_finetuning_job_cancel   = models_routes->proxy_training_post_by_query; // model from query
        training_routes.post_finetuning_job_save     = models_routes->proxy_training_post_by_query; // model from query

        // custom routes for router
        routes.get_props  = models_routes->get_router_props;
        routes.get_models = models_routes->get_router_models;
        ctx_http.post("/models/load",         ex_wrapper(models_routes->post_router_models_load));
        ctx_http.post("/models/unload",       ex_wrapper(models_routes->post_router_models_unload));
        ctx_http.post("/models/free-vram",    ex_wrapper(models_routes->post_router_models_free_vram));
        ctx_http.post("/models/restore-vram", ex_wrapper(models_routes->post_router_models_restore_vram));
        // Preset management
        ctx_http.get ("/v1/models/presets",        ex_wrapper(models_routes->get_presets));
        ctx_http.post("/v1/models/presets",        ex_wrapper(models_routes->put_preset));
        ctx_http.del ("/v1/models/presets/:name",  ex_wrapper(models_routes->delete_preset));
    }

    ctx_http.get ("/health",              ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",           ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/version",             ex_wrapper(routes.get_version)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",             ex_wrapper(routes.get_metrics));
    // Device memory and host load, as JSON. /metrics is Prometheus text and
    // carries neither, so the config sidebar had nothing to report.
    ctx_http.get ("/v1/system/stats",     ex_wrapper(routes.get_system_stats));
    ctx_http.get ("/props",               ex_wrapper(routes.get_props));
    ctx_http.post("/props",               ex_wrapper(routes.post_props));
    ctx_http.post("/api/show",            ex_wrapper(routes.get_api_show));
    ctx_http.get ("/models",              ex_wrapper(routes.get_models)); // public endpoint (no API key check)
    ctx_http.get ("/v1/models",           ex_wrapper(routes.get_models)); // public endpoint (no API key check)
    if (is_router_server) {
        ctx_http.get ("/v1/settings",     ex_wrapper(models_routes->get_settings));  // the router's default model
        ctx_http.post("/v1/settings",     ex_wrapper(models_routes->post_settings)); // set it (persisted in the models dir)
    }
    ctx_http.get ("/api/tags",            ex_wrapper(routes.get_models)); // ollama specific endpoint. public endpoint (no API key check)
    ctx_http.post("/completion",          ex_wrapper(routes.post_completions)); // legacy
    ctx_http.post("/completions",         ex_wrapper(routes.post_completions));
    ctx_http.post("/v1/completions",      ex_wrapper(routes.post_completions_oai));
    ctx_http.post("/chat/completions",    ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions", ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/ocr",             ex_wrapper(routes.post_ocr));
    ctx_http.post("/api/chat",            ex_wrapper(routes.post_chat_completions)); // ollama specific endpoint
    ctx_http.post("/v1/responses",        ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/messages",         ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
    ctx_http.post("/v1/messages/count_tokens", ex_wrapper(routes.post_anthropic_count_tokens)); // anthropic token counting
    ctx_http.post("/infill",              ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding",           ex_wrapper(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",          ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",       ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank",              ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking",           ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank",           ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking",        ex_wrapper(routes.post_rerank));
    ctx_http.post("/tokenize",            ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",          ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",      ex_wrapper(routes.post_apply_template));
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",       ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",       ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get ("/slots",               ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",      ex_wrapper(routes.post_slots));
    // Cross-precision speculative escalation remote verifier endpoint
    ctx_http.post("/v1/spec/verify-tree", ex_wrapper(routes.post_spec_verify_tree));

    //
    // Image generation endpoints (OpenAI compatible)
    //
    ctx_http.post("/v1/images/generations", ex_wrapper(diffusion_routes.post_images_generations));
    ctx_http.post("/v1/images/edits",       ex_wrapper(diffusion_routes.post_images_edits));
    ctx_http.get ("/v1/images/status",      ex_wrapper(diffusion_routes.get_images_status)); // Llama extension
    ctx_http.del ("/v1/images/generations/:id", ex_wrapper(diffusion_routes.delete_image_generation));
    ctx_http.del ("/v1/images/history",        ex_wrapper(diffusion_routes.delete_images_history)); // forget every image generation (artifacts + rows)
    ctx_http.get ("/v1/images/generations/:id", ex_wrapper(diffusion_routes.get_image_generation));
    ctx_http.get ("/v1/images/generations/:id/artifacts/:index", ex_wrapper(diffusion_routes.get_image_artifact));
    ctx_http.get ("/v1/images/generations/:id/artifacts/:index/thumbnail", ex_wrapper(diffusion_routes.get_image_thumbnail));
    ctx_http.get ("/v1/images/history",     ex_wrapper(diffusion_routes.get_images_history)); // Llama extension
    ctx_http.post("/v1/images/cancel",      ex_wrapper(diffusion_routes.post_images_cancel)); // Llama extension

    //
    // Diffusion model management endpoints (Llama extension)
    // NOTE: These are registered directly (not subject to proxy replacement) so they
    // work even when no diffusion model is loaded — that's how users load a model.
    //
    ctx_http.get ("/v1/diffusion/models",             ex_wrapper(diffusion_routes.get_diffusion_models));
    // THE IMAGE-SIDE TWIN OF THE VIDEO HOLE -- CHECK-ONLY, NOT CLAIM-THEN-CHECK.
    //
    // /v1/videos/models/load was gated on a running training job because a load
    // IS the allocation -- it pulls multiple GB into the VRAM the training
    // memory gate measured as free. This route does the same thing to the
    // image context, and was left open. Fixing one and not the other is not a
    // fix, so it gets the same refusal: 503, `training_in_progress`, naming the
    // job, answered before the model name is even looked at.
    //
    // This is NOT byte-identical to the video fix, though: the video routes
    // claim an activity latch first and only then check the training side
    // (server-video.cpp's video_activity_guard / video_claim_then_check), so
    // the window between the check and the allocation is closed. There is no
    // image-side activity latch to claim, so this route is check-only -- the
    // race window between the check below and the handler's own allocation in
    // post_diffusion_models_load stays open. That is a known, deliberate gap,
    // not an oversight; closing it means giving the image path an activity
    // latch symmetric to the video one, which has not been done.
    //
    // Wrapped here rather than inside the handler because the handler lives in
    // server-diffusion.cpp, which this change does not own; the wrapper is the
    // whole of the behaviour and sits next to the registration it guards.
    ctx_http.post("/v1/diffusion/models/load",        ex_wrapper(
        [&diffusion_routes](const server_http_req & req) -> server_http_res_ptr {
            if (const std::string tjob = diffusion_train_active_job(); !tjob.empty()) {
                auto res = std::make_unique<server_http_res>();
                res->status = 503;
                res->data = safe_json_to_str(json{{"error", {
                    {"message", "training job " + tjob + " holds the GPU"},
                    {"type",    "server_error"},
                    {"code",    "training_in_progress"},
                }}});
                return res;
            }
            return diffusion_routes.post_diffusion_models_load(req);
        }));
    ctx_http.post("/v1/diffusion/models/unload",      ex_wrapper(diffusion_routes.post_diffusion_models_unload));
    ctx_http.get ("/v1/diffusion/models/status",      ex_wrapper(diffusion_routes.get_diffusion_models_status));
    ctx_http.post("/v1/diffusion/models/scan",        ex_wrapper(diffusion_routes.post_diffusion_models_scan));

    // Auxiliary model management (LoRA, ControlNet, IP-Adapter)
    ctx_http.post("/v1/diffusion/lora/load",          ex_wrapper(diffusion_routes.post_diffusion_lora_load));
    ctx_http.post("/v1/diffusion/lora/unload",        ex_wrapper(diffusion_routes.post_diffusion_lora_unload));
    ctx_http.post("/v1/diffusion/controlnet/load",    ex_wrapper(diffusion_routes.post_diffusion_controlnet_load));
    ctx_http.post("/v1/diffusion/controlnet/unload",  ex_wrapper(diffusion_routes.post_diffusion_controlnet_unload));
    ctx_http.post("/v1/diffusion/ipadapter/load",     ex_wrapper(diffusion_routes.post_diffusion_ipadapter_load));
    ctx_http.post("/v1/diffusion/ipadapter/unload",   ex_wrapper(diffusion_routes.post_diffusion_ipadapter_unload));

    // Diffusion LoRA training batches (Llama extension; Task 4 of the
    // Krea-2 LoRA training plan -- jobs are added by a later task)
    ctx_http.post("/v1/diffusion/training/batches",          ex_wrapper(diffusion_train_routes.post_batches));
    ctx_http.post("/v1/diffusion/training/batches/:id/items", ex_wrapper(diffusion_train_routes.post_batch_items));
    ctx_http.get ("/v1/diffusion/training/batches/:id",       ex_wrapper(diffusion_train_routes.get_batch));
    ctx_http.get ("/v1/diffusion/training/batches",            ex_wrapper(diffusion_train_routes.get_batches));
    ctx_http.del ("/v1/diffusion/training/batches/:id",        ex_wrapper(diffusion_train_routes.delete_batch));
    ctx_http.get ("/v1/diffusion/training/recipes",             ex_wrapper(diffusion_train_routes.get_recipes));
    ctx_http.get ("/v1/diffusion/training/recipes/:model",       ex_wrapper(diffusion_train_routes.get_recipes));
    ctx_http.post("/v1/diffusion/training/jobs",                ex_wrapper(diffusion_train_routes.post_jobs));
    ctx_http.get ("/v1/diffusion/training/jobs/:id/events",      ex_wrapper(diffusion_train_routes.get_job_events));
    ctx_http.post("/v1/diffusion/training/jobs/:id/cancel",      ex_wrapper(diffusion_train_routes.post_job_cancel));
    ctx_http.get ("/v1/diffusion/training/jobs/:id",             ex_wrapper(diffusion_train_routes.get_job));
    ctx_http.del ("/v1/diffusion/training/jobs/:id",             ex_wrapper(diffusion_train_routes.delete_job));
    ctx_http.get ("/v1/diffusion/training/jobs",                 ex_wrapper(diffusion_train_routes.get_jobs));

    //
    // Chronos-2 time-series forecasting endpoints (Llama extension)
    // NOTE: registered directly (not subject to proxy replacement) so they
    // work even when no Chronos model is loaded — users load models via the
    // /v1/chronos/models/load endpoint.
    //
    ctx_http.post("/v1/forecast",                   ex_wrapper(chronos_routes.post_forecast));
    ctx_http.post("/v1/chronos/models/load",        ex_wrapper(chronos_routes.post_chronos_models_load));
    ctx_http.post("/v1/chronos/models/unload",      ex_wrapper(chronos_routes.post_chronos_models_unload));
    ctx_http.get ("/v1/chronos/models/status",      ex_wrapper(chronos_routes.get_chronos_models_status));

    //
    // Chronos-2 collections endpoints (Llama extension, requires --db-connection)
    //
    ctx_http.post("/v1/collections",                      ex_wrapper(collections_routes.post_collections));
    ctx_http.get ("/v1/collections",                      ex_wrapper(collections_routes.get_collections));
    ctx_http.get ("/v1/collections/:id",                  ex_wrapper(collections_routes.get_collection));
    ctx_http.del ("/v1/collections/:id",                  ex_wrapper(collections_routes.delete_collection));
    ctx_http.post("/v1/collections/:id/datasets",         ex_wrapper(collections_routes.post_dataset));
    ctx_http.get ("/v1/collections/:id/datasets",         ex_wrapper(collections_routes.get_datasets));
    // Chronos-2 training: start job + poll/stream/cancel (Phase 3, Task 7)
    ctx_http.post("/v1/collections/:id/train",            ex_wrapper(collections_routes.post_train));
    ctx_http.get ("/v1/collections/:id/jobs/:jid",        ex_wrapper(collections_routes.get_job));
    ctx_http.get ("/v1/collections/:id/jobs/:jid/events", ex_wrapper(collections_routes.get_job_events));
    ctx_http.post("/v1/collections/:id/jobs/:jid/cancel", ex_wrapper(collections_routes.post_job_cancel));

    //
    // Video generation endpoints (Llama extension)
    //
    ctx_http.post("/v1/videos/generations", ex_wrapper(video_routes.post_videos_generations));  // txt2vid
    ctx_http.post("/v1/videos/from-image",  ex_wrapper(video_routes.post_videos_from_image));   // img2vid (SVD)
    ctx_http.get ("/v1/videos/status",      ex_wrapper(video_routes.get_videos_status));        // progress status
    ctx_http.get ("/v1/videos/history",     ex_wrapper(video_routes.get_videos_history));        // generation history
    ctx_http.get ("/v1/videos/generations/:id/artifacts/:index", ex_wrapper(video_routes.get_video_artifact)); // the retained mp4, so a clip outlives the tab that made it
    ctx_http.get ("/v1/video-pipelines/checkpoints/:id", ex_wrapper(video_routes.get_video_checkpoint_artifact));
    ctx_http.get ("/v1/video-pipelines/checkpoints/:id/thumbnail", ex_wrapper(video_routes.get_video_checkpoint_thumbnail));
    ctx_http.get ("/v1/videos/generations/:id/thumbnail", ex_wrapper(video_routes.get_video_thumbnail));
    ctx_http.del ("/v1/videos/history/:id", ex_wrapper(video_routes.delete_video_generation));   // forget one video generation (row only; bytes live in the browser)
    ctx_http.del ("/v1/videos/history",     ex_wrapper(video_routes.delete_videos_history));     // forget every video generation
    ctx_http.post("/v1/videos/models/load", ex_wrapper(video_routes.post_videos_models_load));   // load into the VIDEO context (202 async; {"wait":true} for sync)
    ctx_http.post("/v1/videos/models/unload", ex_wrapper(video_routes.post_videos_models_unload)); // release the video slot without a restart
    ctx_http.get ("/v1/videos/models/status", ex_wrapper(video_routes.get_videos_models_status)); // poll half of the async load contract
    ctx_http.post("/v1/video-pipelines", ex_wrapper(video_routes.post_video_pipelines));
    ctx_http.get ("/v1/video-pipelines", ex_wrapper(video_routes.get_video_pipelines));
    ctx_http.get ("/v1/video-pipelines/:id", ex_wrapper(video_routes.get_video_pipeline));
    ctx_http.del ("/v1/video-pipelines/:id", ex_wrapper(video_routes.delete_video_pipeline));
    ctx_http.post("/v1/video-pipelines/:id/plan", ex_wrapper(video_routes.post_video_pipeline_plan));
    ctx_http.post("/v1/video-pipelines/:id/plan/generate", ex_wrapper(video_routes.post_video_pipeline_plan_generate));
    ctx_http.post("/v1/video-pipelines/:id/plan/revise", ex_wrapper(video_routes.post_video_pipeline_plan_revise));
    ctx_http.post("/v1/video-pipelines/:id/settings", ex_wrapper(video_routes.post_video_pipeline_settings));
    ctx_http.post("/v1/video-pipelines/:id/checkpoints/generate", ex_wrapper(video_routes.post_video_pipeline_checkpoints));
    ctx_http.post("/v1/video-pipelines/:id/checkpoints/:checkpoint_id/approve", ex_wrapper(video_routes.post_video_pipeline_checkpoint_approve));
    ctx_http.post("/v1/video-pipelines/:id/checkpoints/:checkpoint_id/regenerate", ex_wrapper(video_routes.post_video_pipeline_checkpoint_regenerate));
    ctx_http.del ("/v1/video-pipelines/:id/checkpoints/:checkpoint_id", ex_wrapper(video_routes.delete_video_pipeline_checkpoint));
    ctx_http.del ("/v1/video-pipelines/:id/checkpoints", ex_wrapper(video_routes.delete_video_pipeline_checkpoints));
    ctx_http.post("/v1/video-pipelines/:id/render", ex_wrapper(video_routes.post_video_pipeline_render));
    ctx_http.post("/v1/video-pipelines/:id/cancel", ex_wrapper(video_routes.post_video_pipeline_cancel));
    ctx_http.get ("/v1/video-pipelines/:id/events", ex_wrapper(video_routes.get_video_pipeline_events));
    ctx_http.post("/v1/video-pipelines/:id/workflow-events", ex_wrapper(video_routes.post_video_pipeline_workflow_event));
    ctx_http.get ("/v1/videos/training/capabilities", ex_wrapper(ltx2_training_routes.capabilities));
    ctx_http.post("/v1/videos/training/jobs", ex_wrapper(ltx2_training_routes.post_jobs));
    ctx_http.get ("/v1/videos/training/jobs", ex_wrapper(ltx2_training_routes.get_jobs));
    ctx_http.get ("/v1/videos/training/jobs/:id", ex_wrapper(ltx2_training_routes.get_job));
    ctx_http.post("/v1/videos/training/jobs/:id/cancel", ex_wrapper(ltx2_training_routes.cancel_job));
    ctx_http.get ("/v1/videos/training/jobs/:id/checkpoints", ex_wrapper(ltx2_training_routes.checkpoints));
    ctx_http.get ("/v1/videos/training/jobs/:id/events", ex_wrapper(ltx2_training_routes.events));
    ctx_http.post("/v1/videos/training/assets", ex_wrapper(video_routes.post_ltx2_training_asset));
    ctx_http.get ("/v1/videos/training/assets", ex_wrapper(video_routes.get_ltx2_training_assets));
    ctx_http.get ("/v1/videos/training/assets/:id", ex_wrapper(video_routes.get_ltx2_training_asset));
    ctx_http.del ("/v1/videos/training/assets/:id", ex_wrapper(video_routes.delete_ltx2_training_asset));
    ctx_http.post("/v1/videos/training/datasets", ex_wrapper(video_routes.post_ltx2_training_dataset));
    ctx_http.get ("/v1/videos/training/datasets", ex_wrapper(video_routes.get_ltx2_training_datasets));
    ctx_http.get ("/v1/videos/training/datasets/:id", ex_wrapper(video_routes.get_ltx2_training_dataset));
    // Stable instance identity for /v1/videos/models/status: the same machine
    // id the DB crash-reconciliation keys on (never the bind address).
    video_routes.instance_machine = server_db_machine_id();
    video_routes.instance_port    = params.port;
    ctx_http.post("/v1/videos/cancel",      ex_wrapper(video_routes.post_videos_cancel));      // stop the VIDEO render (the image routes cancel only the image context)

    //
    // Fine-tuning endpoints (Llama extension)
    //
    ctx_http.post("/v1/fine-tuning/jobs",                   ex_wrapper(training_routes.post_finetuning_jobs));
    ctx_http.get ("/v1/fine-tuning/jobs",                   ex_wrapper(training_routes.get_finetuning_jobs));
    ctx_http.post("/v1/fine-tuning/jobs/reorder",           ex_wrapper(training_routes.post_finetuning_jobs_reorder));
    ctx_http.get ("/v1/fine-tuning/jobs/:job_id",           ex_wrapper(training_routes.get_finetuning_job));
    ctx_http.get ("/v1/fine-tuning/jobs/:job_id/events",    ex_wrapper(training_routes.get_finetuning_job_events));
    ctx_http.get ("/v1/fine-tuning/jobs/:job_id/metrics",   ex_wrapper(training_routes.get_finetuning_job_metrics));
    ctx_http.get ("/v1/fine-tuning/jobs/:job_id/download",  ex_wrapper(training_routes.get_finetuning_job_download));
    ctx_http.post("/v1/fine-tuning/jobs/:job_id/cancel",    ex_wrapper(training_routes.post_finetuning_job_cancel));
    ctx_http.post("/v1/fine-tuning/jobs/:job_id/save",      ex_wrapper(training_routes.post_finetuning_job_save));
    ctx_http.post("/v1/fine-tuning/jobs/:job_id/apply",     ex_wrapper(training_routes.post_finetuning_job_apply));
    ctx_http.del ("/v1/fine-tuning/jobs/:job_id",           ex_wrapper(training_routes.delete_finetuning_job));
    ctx_http.get ("/v1/fine-tuning/files",                  ex_wrapper(training_routes.get_finetuning_files));
    ctx_http.post("/v1/fine-tuning/sweeps",                  ex_wrapper(training_routes.post_finetuning_sweeps));
    ctx_http.get ("/v1/fine-tuning/sweeps",                  ex_wrapper(training_routes.get_finetuning_sweeps));
    ctx_http.get ("/v1/fine-tuning/sweeps/:sweep_id",        ex_wrapper(training_routes.get_finetuning_sweep));
    ctx_http.post("/v1/fine-tuning/sweeps/:sweep_id/cancel", ex_wrapper(training_routes.post_finetuning_sweep_cancel));

    // MoE expert profiling
    ctx_http.post("/v1/expert-profile",                      ex_wrapper(training_routes.post_expert_profile));

    //
    // Chat persistence endpoints (requires --db-connection)
    //

    ctx_http.post("/v1/conversations", ex_wrapper(
        [db_ptr](const server_http_req & req) -> server_http_res_ptr {
            if (!server_db_available(db_ptr)) {
                auto res = std::make_unique<server_http_res>();
                res->status = 503;
                res->data = safe_json_to_str({{"error", {{"message", "Database not configured"}, {"code", 503}}}});
                return res;
            }
            json body = json::parse(req.body);
            std::string id   = body.value("id", "");
            std::string name = body.value("name", "");
            std::string model = body.value("model", "");
            int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            db_conversation_create(db_ptr, id, name, model, now);
            auto res = std::make_unique<server_http_res>();
            res->status = 201;
            res->data = safe_json_to_str({{"id", id}, {"created_at", now}});
            return res;
        }
    ));

    ctx_http.get("/v1/conversations", ex_wrapper(
        [db_ptr](const server_http_req & req) -> server_http_res_ptr {
            if (!server_db_available(db_ptr)) {
                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({{"data", json::array()}, {"persistence", false}});
                return res;
            }
            int limit  = std::stoi(req.get_param("limit", "50"));
            int offset = std::stoi(req.get_param("offset", "0"));
            auto convs = db_conversations_list(db_ptr, limit, offset);
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str({{"data", convs}, {"persistence", true}});
            return res;
        }
    ));

    ctx_http.get("/v1/conversations/:id", ex_wrapper(
        [db_ptr](const server_http_req & req) -> server_http_res_ptr {
            if (!server_db_available(db_ptr)) {
                auto res = std::make_unique<server_http_res>();
                res->status = 503;
                res->data = safe_json_to_str({{"error", {{"message", "Database not configured"}, {"code", 503}}}});
                return res;
            }
            std::string id = req.get_param("id");
            json conv = db_conversation_get(db_ptr, id);
            auto res = std::make_unique<server_http_res>();
            if (conv.is_null()) {
                res->status = 404;
                res->data = safe_json_to_str({{"error", {{"message", "Conversation not found"}, {"code", 404}}}});
            } else {
                res->status = 200;
                res->data = safe_json_to_str(conv);
            }
            return res;
        }
    ));

    ctx_http.del("/v1/conversations/:id", ex_wrapper(
        [db_ptr](const server_http_req & req) -> server_http_res_ptr {
            if (!server_db_available(db_ptr)) {
                auto res = std::make_unique<server_http_res>();
                res->status = 503;
                res->data = safe_json_to_str({{"error", {{"message", "Database not configured"}, {"code", 503}}}});
                return res;
            }
            std::string id = req.get_param("id");
            db_conversation_delete(db_ptr, id);
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str({{"deleted", true}});
            return res;
        }
    ));

    ctx_http.post("/v1/conversations/:id/messages", ex_wrapper(
        [db_ptr](const server_http_req & req) -> server_http_res_ptr {
            if (!server_db_available(db_ptr)) {
                auto res = std::make_unique<server_http_res>();
                res->status = 503;
                res->data = safe_json_to_str({{"error", {{"message", "Database not configured"}, {"code", 503}}}});
                return res;
            }
            std::string conv_id = req.get_param("id");
            json body = json::parse(req.body);
            std::string msg_id    = body.value("id", "");
            std::string parent_id = body.value("parent_id", "");
            std::string role      = body.value("role", "user");
            std::string content   = body.value("content", "");
            std::string thinking  = body.value("thinking", "");
            json tool_calls = body.contains("tool_calls") ? body["tool_calls"] : json(nullptr);
            int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            std::vector<std::string> children;
            if (body.contains("children")) {
                for (auto & c : body["children"]) {
                    children.push_back(c.get<std::string>());
                }
            }
            db_message_create(db_ptr, msg_id, conv_id, parent_id, role, content, thinking,
                              tool_calls, now, children);

            // Also update conversation's updated_at and curr_node
            std::string curr_node = body.value("curr_node", msg_id);
            std::string conv_name = body.value("conversation_name", "");
            db_conversation_update(db_ptr, conv_id, conv_name, curr_node, now);

            auto res = std::make_unique<server_http_res>();
            res->status = 201;
            res->data = safe_json_to_str({{"id", msg_id}, {"created_at", now}});
            return res;
        }
    ));

    //
    // Fleet mesh endpoints (Phase 1 membership). Describe is the public
    // discovery probe; everything else needs a configured database -- without
    // one the fleet layer is unavailable and single-host behaviour continues.
    //

    ctx_http.get("/v1/fleet/describe", ex_wrapper(
        [db_ptr, port = params.port](const server_http_req &) -> server_http_res_ptr {
            json devices = json::array();
            for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                ggml_backend_dev_t dev = ggml_backend_dev_get(i);
                if (!dev) { continue; }
                size_t dfree = 0, dtotal = 0;
                ggml_backend_dev_memory(dev, &dfree, &dtotal);
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                devices.push_back({
                    {"backend", reg ? ggml_backend_reg_name(reg) : ""},
                    {"gpu",     ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU},
                    {"memory_free_bytes",  (uint64_t) dfree},
                    {"memory_total_bytes", (uint64_t) dtotal},
                });
            }
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str({
                {"object",     "fleet_describe"},
                {"machine_id", server_db_machine_id()},
                {"port",       port},
                {"db",         server_db_available(db_ptr)},
                {"devices",    devices},
            });
            return res;
        }
    ));

    //
    // S3 model management endpoints (Llama extension)
    //

    // Helper: build s3_config from common_params
    auto make_s3_config = [&params]() -> s3_config {
        s3_config cfg;
        cfg.endpoint   = params.s3.endpoint;
        cfg.region     = params.s3.region;
        cfg.bucket     = params.s3.bucket;
        cfg.access_key = params.s3.access_key;
        cfg.secret_key = params.s3.secret_key;
        cfg.key_prefix = params.s3.key_prefix;
        return cfg;
    };

    // Helper: build s3_cache_config from common_params
    auto make_s3_cache_config = [&params]() -> s3_cache_config {
        s3_cache_config cfg;
        cfg.cache_dir       = params.s3.cache_dir;
        cfg.max_cache_bytes = params.s3.cache_max_bytes;
        return cfg;
    };

    // Helper: create a JSON error response
    auto make_s3_error = [](const std::string & message, int status) -> server_http_res_ptr {
        auto res = std::make_unique<server_http_res>();
        res->status = status;
        res->data = safe_json_to_str({
            {"error", {
                {"message", message},
                {"type", status >= 500 ? "server_error" : "invalid_request_error"},
                {"code", status}
            }}
        });
        return res;
    };

    // GET /v1/models/remote - List models in S3 bucket
    ctx_http.get("/v1/models/remote", ex_wrapper(
        [make_s3_config, make_s3_error, &params](const server_http_req & req) -> server_http_res_ptr {
            if (params.s3.endpoint.empty()) {
                return make_s3_error("S3 is not configured. Start server with --s3-endpoint", 503);
            }

            try {
                std::string prefix = req.get_param("prefix");
                s3_client client(make_s3_config());
                auto objects = client.list_objects(prefix);

                json data = json::array();
                for (const auto & obj : objects) {
                    data.push_back({
                        {"key",           obj.key},
                        {"size",          obj.size},
                        {"etag",          obj.etag},
                        {"last_modified", obj.last_modified},
                    });
                }

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({
                    {"object", "list"},
                    {"data",   data},
                });
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to list S3 objects: ") + e.what(), 500);
            }
        }
    ));

    // POST /v1/models/pull - Download model from S3 to local cache
    ctx_http.post("/v1/models/pull", ex_wrapper(
        [make_s3_config, make_s3_cache_config, make_s3_error, &params](const server_http_req & req) -> server_http_res_ptr {
            if (params.s3.endpoint.empty()) {
                return make_s3_error("S3 is not configured. Start server with --s3-endpoint", 503);
            }

            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Invalid JSON: ") + e.what(), 400);
            }

            std::string model_key = json_value(body, "model", std::string());
            if (model_key.empty()) {
                return make_s3_error("'model' is required (S3 key or s3:// URI)", 400);
            }

            try {
                s3_model_cache cache(make_s3_config(), make_s3_cache_config());
                std::string local_path = cache.resolve(model_key);

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({
                    {"status",     "ok"},
                    {"model",      model_key},
                    {"local_path", local_path},
                });
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to pull model: ") + e.what(), 500);
            }
        }
    ));

    // POST /v1/models/push - Upload local model to S3
    ctx_http.post("/v1/models/push", ex_wrapper(
        [make_s3_config, make_s3_error, &params](const server_http_req & req) -> server_http_res_ptr {
            if (params.s3.endpoint.empty()) {
                return make_s3_error("S3 is not configured. Start server with --s3-endpoint", 503);
            }

            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Invalid JSON: ") + e.what(), 400);
            }

            std::string local_path = json_value(body, "path", std::string());
            std::string remote_key = json_value(body, "key", std::string());
            if (local_path.empty()) {
                return make_s3_error("'path' is required (local file path)", 400);
            }
            if (remote_key.empty()) {
                return make_s3_error("'key' is required (remote S3 key)", 400);
            }

            try {
                s3_client client(make_s3_config());
                bool ok = client.put_object(remote_key, local_path);
                if (!ok) {
                    return make_s3_error("S3 upload failed", 500);
                }

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({
                    {"status", "ok"},
                    {"key",    remote_key},
                    {"path",   local_path},
                });
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to push model: ") + e.what(), 500);
            }
        }
    ));

    // GET /v1/models/cache - List cached S3 models
    ctx_http.get("/v1/models/cache", ex_wrapper(
        [make_s3_config, make_s3_cache_config, make_s3_error, &params](const server_http_req &) -> server_http_res_ptr {
            if (params.s3.endpoint.empty()) {
                return make_s3_error("S3 is not configured. Start server with --s3-endpoint", 503);
            }

            try {
                s3_model_cache cache(make_s3_config(), make_s3_cache_config());
                auto entries = cache.list_cached();

                json data = json::array();
                for (const auto & entry : entries) {
                    data.push_back({
                        {"key",         entry.key},
                        {"local_path",  entry.local_path},
                        {"size",        entry.size},
                        {"etag",        entry.etag},
                        {"last_access", entry.last_access_ts},
                    });
                }

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({
                    {"object",     "list"},
                    {"data",       data},
                    {"cache_size", cache.cache_size()},
                });
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to list cache: ") + e.what(), 500);
            }
        }
    ));

    // DELETE /v1/models/cache - Evict model from cache
    ctx_http.del("/v1/models/cache", ex_wrapper(
        [make_s3_config, make_s3_cache_config, make_s3_error, &params](const server_http_req & req) -> server_http_res_ptr {
            if (params.s3.endpoint.empty()) {
                return make_s3_error("S3 is not configured. Start server with --s3-endpoint", 503);
            }

            std::string key = req.get_param("key");
            if (key.empty()) {
                return make_s3_error("'key' query parameter is required", 400);
            }

            try {
                s3_model_cache cache(make_s3_config(), make_s3_cache_config());
                cache.remove_entry(key);

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({
                    {"status", "ok"},
                    {"key",    key},
                });
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to evict cache entry: ") + e.what(), 500);
            }
        }
    ));

    //
    // HuggingFace model management endpoints (Llama extension)
    //

    // POST /v1/models/hf/resolve - Resolve a HF repo:tag to GGUF filename(s) without downloading
    ctx_http.post("/v1/models/hf/resolve", ex_wrapper(
        [make_s3_error, &params](const server_http_req & req) -> server_http_res_ptr {
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Invalid JSON: ") + e.what(), 400);
            }

            std::string model = json_value(body, "model", std::string());
            if (model.empty()) {
                return make_s3_error("'model' is required (HF repo, e.g. 'unsloth/Qwen3-Coder-Next-GGUF:Q4_K_M')", 400);
            }

            try {
                auto hf_res = common_get_hf_file(model, params.hf_token, false);
                if (hf_res.repo.empty() || hf_res.ggufFile.empty()) {
                    return make_s3_error("Failed to resolve GGUF file for '" + model + "'", 404);
                }

                json result = {
                    {"repo",      hf_res.repo},
                    {"gguf_file", hf_res.ggufFile},
                };
                if (!hf_res.mmprojFile.empty()) {
                    result["mmproj_file"] = hf_res.mmprojFile;
                }

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str(result);
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to resolve HF model: ") + e.what(), 500);
            }
        }
    ));

    // POST /v1/models/hf/pull - Start downloading a model from HuggingFace (async)
    ctx_http.post("/v1/models/hf/pull", ex_wrapper(
        [make_s3_error, &params](const server_http_req & req) -> server_http_res_ptr {
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Invalid JSON: ") + e.what(), 400);
            }

            std::string model = json_value(body, "model", std::string());
            std::string file  = json_value(body, "file",  std::string());
            if (model.empty()) {
                return make_s3_error("'model' is required (HF repo, e.g. 'unsloth/Qwen3-8B-GGUF')", 400);
            }

            try {
                std::string repo      = model;
                std::string gguf_file = file;

                if (gguf_file.empty()) {
                    // Legacy mode: resolve repo:tag to actual GGUF filename via HF Manifest API
                    auto hf_res = common_get_hf_file(model, params.hf_token, false);
                    if (hf_res.repo.empty() || hf_res.ggufFile.empty()) {
                        return make_s3_error("Failed to resolve GGUF file for '" + model + "'", 404);
                    }
                    repo      = hf_res.repo;
                    gguf_file = hf_res.ggufFile;
                } else {
                    // Explicit file mode: validate repo format (must be "user/model")
                    auto slash_count = std::count(repo.begin(), repo.end(), '/');
                    if (slash_count != 1) {
                        return make_s3_error("Invalid repo format: '" + repo + "', expected 'user/model'", 400);
                    }
                }

                // Start async download
                std::string download_id = g_download_manager.start_download(repo, gguf_file, params.hf_token);

                json result = {
                    {"download_id", download_id},
                    {"status",      "downloading"},
                    {"repo",        repo},
                    {"file",        gguf_file},
                };

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str(result);
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to start HF download: ") + e.what(), 500);
            }
        }
    ));

    // GET /v1/models/hf/cached - List locally cached HuggingFace models
    ctx_http.get("/v1/models/hf/cached", ex_wrapper(
        [make_s3_error](const server_http_req &) -> server_http_res_ptr {
            try {
                auto cached = common_list_cached_models();

                json data = json::array();
                for (const auto & m : cached) {
                    data.push_back({
                        {"id",            m.to_string()},
                        {"user",          m.user},
                        {"model",         m.model},
                        {"tag",           m.tag},
                        {"size",          m.size},
                        {"manifest_path", m.manifest_path},
                    });
                }

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({
                    {"object", "list"},
                    {"data",   data},
                });
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to list cached HF models: ") + e.what(), 500);
            }
        }
    ));

    // GET /v1/models/hf/downloads - List active/recent downloads with progress
    ctx_http.get("/v1/models/hf/downloads", ex_wrapper(
        [make_s3_error](const server_http_req &) -> server_http_res_ptr {
            try {
                g_download_manager.cleanup();

                json result = {
                    {"downloads", g_download_manager.get_all_downloads()},
                };

                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str(result);
                return res;
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Failed to list downloads: ") + e.what(), 500);
            }
        }
    ));

    // DELETE /v1/models/hf/downloads - Cancel an in-progress download
    ctx_http.del("/v1/models/hf/downloads", ex_wrapper(
        [make_s3_error](const server_http_req & req) -> server_http_res_ptr {
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                return make_s3_error(std::string("Invalid JSON: ") + e.what(), 400);
            }

            std::string id = json_value(body, "id", std::string());
            if (id.empty()) {
                return make_s3_error("'id' is required", 400);
            }

            bool cancelled = g_download_manager.cancel_download(id);

            json result = {
                {"success", cancelled},
            };
            if (!cancelled) {
                result["error"] = "Download not found: " + id;
            }

            auto res = std::make_unique<server_http_res>();
            res->status = cancelled ? 200 : 404;
            res->data = safe_json_to_str(result);
            return res;
        }
    ));

    //
    // Start the server
    //

    std::function<void()> clean_up;

    if (is_router_server) {
        LOG_INF("%s: starting router server, no model will be loaded in this process\n", __func__);

        clean_up = [&models_routes, db_ptr]() {
            SRV_INF("%s: cleaning up before exit...\n", __func__);
            server_db_shutdown(db_ptr);
            if (models_routes.has_value()) {
                models_routes->models.unload_all();
            }
            llama_backend_free();
        };

        if (!ctx_http.start()) {
            clean_up();
            LOG_ERR("%s: exiting due to HTTP server error\n", __func__);
            return 1;
        }
        ctx_http.is_ready.store(true);

        shutdown_handler = [&](int) {
            ctx_http.stop();
        };

    } else {
        // setup clean up function, to be called before exit
        clean_up = [&ctx_http, &ctx_server, db_ptr]() {
            SRV_INF("%s: cleaning up before exit...\n", __func__);
            server_db_shutdown(db_ptr);
            ctx_http.stop();
            ctx_server.terminate();
            llama_backend_free();
        };

        // start the HTTP server before loading the model to be able to serve /health requests
        if (!ctx_http.start()) {
            clean_up();
            LOG_ERR("%s: exiting due to HTTP server error\n", __func__);
            return 1;
        }

        // load the model
        LOG_INF("%s: loading model\n", __func__);

        if (!ctx_server.load_model(params)) {
            clean_up();
            if (ctx_http.thread.joinable()) {
                ctx_http.thread.join();
            }
            LOG_ERR("%s: exiting due to model loading error\n", __func__);
            return 1;
        }

        routes.update_meta(ctx_server);
        ctx_http.is_ready.store(true);

        LOG_INF("%s: model loaded\n", __func__);

        shutdown_handler = [&](int) {
            // this will unblock start_loop()
            ctx_server.terminate();
        };
    }

    // TODO: refactor in common/console
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
    struct sigaction sigint_action;
    sigint_action.sa_handler = signal_handler;
    sigemptyset (&sigint_action.sa_mask);
    sigint_action.sa_flags = 0;
    sigaction(SIGINT, &sigint_action, NULL);
    sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT) ? (signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif

    if (is_router_server) {
        LOG_INF("%s: router server is listening on %s\n", __func__, ctx_http.listening_address.c_str());
        LOG_INF("%s: NOTE: router mode is experimental\n", __func__);
        LOG_INF("%s:       it is not recommended to use this mode in untrusted environments\n", __func__);
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join(); // keep the main thread alive
        }

        // when the HTTP server stops, clean up and exit
        clean_up();
    } else {
        LOG_INF("%s: server is listening on %s\n", __func__, ctx_http.listening_address.c_str());
        LOG_INF("%s: starting the main loop...\n", __func__);

        // optionally, notify router server that this instance is ready
        const char * router_port = std::getenv("LLAMA_SERVER_ROUTER_PORT");
        std::thread monitor_thread;
        if (router_port != nullptr) {
            monitor_thread = server_models::setup_child_server(shutdown_handler);
        }

        // this call blocks the main thread until queue_tasks.terminate() is called
        ctx_server.start_loop();

        clean_up();
        if (ctx_http.thread.joinable()) {
            ctx_http.thread.join();
        }
        if (monitor_thread.joinable()) {
            monitor_thread.join();
        }

        auto * ll_ctx = ctx_server.get_llama_context();
        if (ll_ctx != nullptr) {
            llama_memory_breakdown_print(ll_ctx);
        }
    }

    return 0;
}
