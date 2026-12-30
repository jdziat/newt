#include "server-cluster-router.h"
#include "server-connect.h"
#include "server-context.h"
#include "server-http.h"
#include "server-models.h"
#include "server-service.h"
#include "server-cors-proxy.h"
#include "server-stream.h"
#include "server-tools.h"
#include "server-diffusion.h"
#include "server-diffusion-train.h"
#include "server-video.h"
#include "server-ltx2-training.h"
#include "server-chronos.h"
#include "server-collections.h"
#include "server-training.h"
#include "server-downloads.h"
#include "server-db.h"
#include "download.h"
#include "fast-cache.h"
#include "s3-client.h"
#include "s3-model-cache.h"
#include "llama-cls-v2.h"
#include "llama-npu-coop.h"
#include "base64.hpp"
#include <cctype>
#include <random>

#include "arg.h"
#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <clocale>
#include <exception>
#include <mutex>
#include <signal.h>
#include <thread> // for std::thread::hardware_concurrency
#include <unordered_map>

#if defined(_WIN32)
#include <windows.h>
#endif

static std::function<void(int)> shutdown_handler;
static std::atomic_flag is_terminating = ATOMIC_FLAG_INIT;
static server_download_manager g_download_manager;

#if !defined (_WIN32)
// shutdown_handler locks mutexes, so it cannot run inside a signal handler
// the signal handler wakes up server_signal_handlers, which calls shutdown_handler
// never freed, so a late signal cannot use a destroyed waiter
static server_fd_waiter * signal_waiter = nullptr;
static std::atomic<int> signal_received{0};
#endif

static void signal_handler(int signal) {
    if (is_terminating.test_and_set()) {
        // in case it hangs, we can force terminate the server by hitting Ctrl+C twice
        // this is for better developer experience, we can remove when the server is stable enough
        server_signal_exit("Received second interrupt, terminating immediately.\n");
    }
#if defined (_WIN32)
    // the console handler runs on its own thread, so it can call shutdown_handler directly
    shutdown_handler(signal);
#else
    server_signal_notify(*signal_waiter, signal_received, signal);
#endif
}

// how the server is run; everything is on when it is the llama-server binary
struct server_run_opts {
    bool install_signal_handlers = true; // off when embedded in llama-cli, which handles them itself
    bool resolve_model           = true; // download / resolve -hf and docker models; off when the caller did it already
};

// satisfies -Wmissing-declarations (used by llama command)
int llama_server(int argc, char ** argv);

// to be used via CLI (argc / argv are used by router mode only)
int llama_server(common_params & params, int argc, char ** argv);
void llama_server_terminate();
void llama_server_terminate() {
    if (shutdown_handler) {
        shutdown_handler(0);
    }
}


// wrapper function that handles exceptions and logs errors
// this is to make sure handler_t never throws exceptions; instead, it returns an error response
static server_http_context::handler_t ex_wrapper(server_http_context::handler_t func) {
    return [func = std::move(func)](const server_http_req & req) -> server_http_res_ptr {
        std::string message;
        error_type error;
        try {
            return func(req);
        } catch (const std::invalid_argument & e) {
            // treat invalid_argument as invalid request (400)
            error = ERROR_TYPE_INVALID_REQUEST;
            message = e.what();
        } catch (const common_json_error & e) {
            // JSON parse and type errors are invalid requests (400)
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

//
// shared by every role
//

static server_role_type server_role_detect(const common_params & params, server_role & role) {
    if (role.is_managed_by_router()) {
        return role.get_role();
    }
    // a server given no model is a router
    const bool has_model = !params.model.path.empty()
                        || !params.model.url.empty()
                        || !params.model.hf_repo.empty()
                        || !params.model.docker_repo.empty();
    return has_model ? SERVER_ROLE_INSTANCE : SERVER_ROLE_ROUTER;
}

// adjust the params for the role; returns false on a configuration error
static bool server_prepare_params(common_params & params, server_role_type role_type) {
    if (role_type != SERVER_ROLE_ROUTER && !params.service_sock.empty()) {
        SRV_ERR("%s", "--service-sock needs router mode, remove the model options (-m, -hf, ...) and spawn models through the service\n");
        return false;
    }

    if (role_type != SERVER_ROLE_ROUTER) {
        // validate batch size for embeddings
        // embeddings require all tokens to be processed in a single ubatch
        // see https://github.com/ggml-org/llama.cpp/issues/12836
        if (params.embedding && params.n_batch > params.n_ubatch) {
            SRV_WRN("embeddings enabled with n_batch (%d) > n_ubatch (%d)\n", params.n_batch, params.n_ubatch);
            SRV_WRN("setting n_batch = n_ubatch = %d to avoid assertion failure\n", params.n_ubatch);
            params.n_batch = params.n_ubatch;
        }

        // TODO @ngxson : fix this after the refactoring of the mtmd_encode interface, so the slots can run in parallel
        // TODO: handle the -hf case: model.path is empty until the model is downloaded, so enc-dec models
        //       from the hub are only caught after loading, in server_context_impl::load_model()
        if (!params.model.path.empty() && params.n_parallel != 1 && common_get_gguf_info(params.model.path).is_enc_dec) {
            SRV_WRN("%s", "encoder-decoder model, using n_parallel = 1\n");
            params.n_parallel = 1;
        }

        if (params.n_parallel < 0) {
            SRV_TRC("%s", "n_parallel is set to auto, using n_parallel = 4 and kv_unified = true\n");

            params.n_parallel = 4;
            params.kv_unified = true;
        }

        if (params.tp_enabled()) {
            if (params.tp_rank != 0) {
                SRV_ERR("--tp-rank %d: only rank 0 runs the server; start the other ranks with llama-tp-worker\n", params.tp_rank);
                return false;
            }
            const int n_off = tp_apply_server_guards(params);
            SRV_INF("tensor parallelism over %d ranks: %d setting(s) changed\n", params.tp_n_ranks, n_off);
        }

        auto it_dspark = std::find(params.speculative.types.begin(), params.speculative.types.end(), COMMON_SPECULATIVE_TYPE_DSPARK);
        if (params.n_parallel > 1 && it_dspark != params.speculative.types.end()) {
            const char * multi = getenv("LLAMA_DSV4_DSPARK_MULTI");
            if (multi && strcmp(multi, "1") == 0) {
                SRV_INF("DSpark with --parallel %d (LLAMA_DSV4_DSPARK_MULTI=1)\n", params.n_parallel);
            } else {
                SRV_WRN("DSpark speculative decoding disabled with --parallel %d (set LLAMA_DSV4_DSPARK_MULTI=1 to enable)\n", params.n_parallel);
                params.speculative.types.erase(it_dspark);
            }
        }
    }

    // size the KV pool from --kv-unified-per-slot, unless the user pinned it with -c
    // or with -c 0 for max context
    const bool ctx_pool_auto_sized = params.kv_unified_per_slot > 0 &&
                                     params.n_ctx == 0 &&
                                     (uint32_t) params.fit_params_min_ctx != UINT32_MAX;

    if (ctx_pool_auto_sized) {
        params.n_ctx = params.n_parallel * params.kv_unified_per_slot;
        SRV_INF("--kv-unified-per-slot: sizing KV pool to n_parallel * kv_unified_per_slot = %d * %d = %d\n", params.n_parallel,
                params.kv_unified_per_slot, params.n_ctx);
    }

    // for consistency between server router mode and single-model mode, we set the same model name as alias
    auto model_name = params.model.get_name();
    if (params.model_alias.empty() && !model_name.empty()) {
        params.model_alias.insert(model_name);
    }

    // check early, so a missing llama-connect fails-fast
    if (params.server_connect) {
        const std::string reason = server_connect::unavailable_reason(params);
        if (!reason.empty()) {
            SRV_ERR("--connect is not available: %s\n", reason.c_str());
            return false;
        }
        params.server_connect_code = server_connect::resolve_code(params.server_connect_code);
    } else if (!params.server_connect_code.empty()) {
        // the code is only meaningful while the tunnel runs, and /props keys off it being set
        SRV_WRN("%s", "--connect-code is ignored without --connect\n");
        params.server_connect_code.clear();
    }

    return true;
}

// the API of every server; a router points the handlers in routes at its proxies before calling this

struct server_newt_extensions {
    chronos_model_pool            chronos_pool;
    server_diffusion_routes       diffusion_routes;
    server_diffusion_train_routes diffusion_train_routes;
    server_video_routes           video_routes;
    server_ltx2_training_routes   ltx2_training_routes;
    server_chronos_routes         chronos_routes;
    server_training_routes        training_routes;
    server_collections_routes     collections_routes;
    server_db_ptr                 db;
    server_db_ctx *               db_ptr = nullptr;
    std::unique_ptr<server_cluster_router> cluster_router;

    server_newt_extensions(common_params & params, server_context & ctx_server)
        : chronos_pool(params, nullptr)
        , diffusion_routes(params, &g_download_manager)
        , diffusion_train_routes(params.models_dir)
        , video_routes(params)
        , ltx2_training_routes(params.models_dir, diffusion_routes.get_diffusion_ctx())
        , chronos_routes(chronos_pool)
        , training_routes(params, ctx_server)
        , collections_routes(params, &chronos_pool, nullptr) {
        diffusion_train_routes.set_diffusion_ctx(&diffusion_routes.get_diffusion_ctx());
        diffusion_train_routes.set_diffusion_routes(&diffusion_routes);
        video_routes.set_model_registry(&diffusion_routes.get_registry());
        video_routes.set_image_generator(diffusion_routes.post_images_generations);
        video_routes.set_image_editor(diffusion_routes.post_images_edits);
        video_routes.set_video_generator(video_routes.post_videos_generations);
    video_routes.set_image_model_evictor(
        [this]() -> server_video_routes::image_eviction_result {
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

    // Wire DB into route handlers for persistence
    training_routes.set_db(db_ptr);
    diffusion_routes.set_db(db_ptr);
    video_routes.set_db(db_ptr);
    collections_routes.set_db(db_ptr);
    // Share the single global training slot so chronos + LLM training are mutually
    // exclusive; the chronos train worker claims/releases is_training here (T7).
    collections_routes.set_training_ctx(training_routes.get_training_ctx());
    chronos_routes.set_db(db_ptr);


        db_ptr = db.get();
        training_routes.set_db(db_ptr);
        diffusion_routes.set_db(db_ptr);
        video_routes.set_db(db_ptr);
        collections_routes.set_db(db_ptr);
        collections_routes.set_training_ctx(training_routes.get_training_ctx());
        chronos_routes.set_db(db_ptr);

        g_download_manager.set_on_complete([this](const std::string & path) {
            diffusion_routes.add_model(path);
            diffusion_routes.on_component_downloaded(path);
        });
    }

    void bind_router(std::optional<server_models_routes> & models_routes, server_routes & routes) {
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
            [this, &models_routes]() -> server_diffusion_ctx::peer_eviction_result {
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
        routes.post_cls_prefill_files      = models_routes->proxy_post;
        routes.post_cls_update_diff        = models_routes->proxy_post;
        routes.post_cls_evict              = models_routes->proxy_post;
        routes.get_cls_context             = models_routes->proxy_get;
        routes.get_cls_stats               = models_routes->proxy_get;

        // NOTE: Diffusion and video generation handlers are NOT proxied to child instances.
        // These models are loaded directly in the main process via the webui or CLI flags.
        // The native handlers return 503 gracefully when no model is loaded, and support

        training_routes.post_finetuning_jobs       = models_routes->proxy_training_post;
        training_routes.get_finetuning_jobs        = models_routes->proxy_training_get;
        training_routes.get_finetuning_job         = models_routes->proxy_training_get;
        training_routes.get_finetuning_job_events  = models_routes->proxy_training_get;
        training_routes.post_finetuning_job_cancel = models_routes->proxy_training_post_by_query;
        training_routes.post_finetuning_job_save   = models_routes->proxy_training_post_by_query;
    }

    void register_routes(server_http_context & ctx_http, const common_params & params) {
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
        [this](const server_http_req & req) -> server_http_res_ptr {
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
        [db_ptr = this->db_ptr](const server_http_req & req) -> server_http_res_ptr {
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
        [db_ptr = this->db_ptr](const server_http_req & req) -> server_http_res_ptr {
            if (!server_db_available(db_ptr)) {
                auto res = std::make_unique<server_http_res>();
                res->status = 200;
                res->data = safe_json_to_str({{"data", json::array()}, {"persistence", false}});
                return res;
            }
            int limit  = std::stoi(req.get_param("limit", "50"));
            int offset = std::stoi(req.get_param("offset", "0"));
            auto convs = db_conversations_list(db_ptr, limit, offset);
            json data = json::array();
            for (auto & c : convs) { data.push_back(std::move(c)); }
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str({{"data", data}, {"persistence", true}});
            return res;
        }
    ));

    ctx_http.get("/v1/conversations/:id", ex_wrapper(
        [db_ptr = this->db_ptr](const server_http_req & req) -> server_http_res_ptr {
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
        [db_ptr = this->db_ptr](const server_http_req & req) -> server_http_res_ptr {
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
        [db_ptr = this->db_ptr](const server_http_req & req) -> server_http_res_ptr {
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
        [db_ptr = this->db_ptr, port = params.port](const server_http_req &) -> server_http_res_ptr {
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
            // Probe NPU hardware once per process lifetime so periodic heartbeats never storm /dev/accel
            static std::once_flag npu_probe_once;
            static llama_npu_telemetry cached_npu = {};
            std::call_once(npu_probe_once, []() {
                llama_npu_coop_get_telemetry(nullptr, &cached_npu);
            });
            const double npu_tops = cached_npu.npu_online ? cached_npu.peak_tops : 0.0;
            const std::string npu_workload(cached_npu.active_workload);
            const std::string npu_dev_path(cached_npu.device_path);

            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str({
                {"object",              "fleet_describe"},
                {"machine_id",          server_db_machine_id()},
                {"port",                port},
                {"db",                  server_db_available(db_ptr)},
                {"devices",             devices},
                {"npu_online",          cached_npu.npu_online},
                {"npu_tops",            npu_tops},
                {"npu_active_workload", npu_workload},
                {"npu_utilization_pct", cached_npu.utilization_pct},
                {"npu", {
                    {"present",          cached_npu.npu_present},
                    {"online",           cached_npu.npu_online},
                    {"device_path",      npu_dev_path},
                    {"array_cols",       cached_npu.array_cols},
                    {"array_rows",       cached_npu.array_rows},
                    {"tops",             npu_tops},
                    {"zero_copy_dmabuf", cached_npu.zero_copy_dmabuf},
                    {"active_workload",  npu_workload},
                    {"utilization_pct",  cached_npu.utilization_pct},
                }},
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
        if (cfg.cache_dir.empty()) {
            cfg.cache_dir = llama_fast_cache::global().s3_cache_dir();
        }
        cfg.max_cache_bytes = params.s3.cache_max_bytes;
        return cfg;
    };

    auto fast_cache_status_json = []() -> json {
        const auto cfg = llama_fast_cache::global().get_config();
        const auto st  = llama_fast_cache::global().get_status();
        json entries = json::array();
        for (const auto & e : st.entries) {
            entries.push_back(json {
                {"key",            e.key},
                {"source_path",    e.source_path},
                {"local_path",     e.local_path},
                {"size_bytes",     e.size_bytes},
                {"source_mtime",   e.source_mtime},
                {"last_access_ts", e.last_access_ts},
                {"kind",           e.kind},
            });
        }
        return json {
            {"object",            "fast_cache_status"},
            {"configured",        st.configured},
            {"online",            st.online},
            {"degraded_fallback", st.degraded_fallback},
            {"auto_detected",     st.auto_detected},
            {"o_direct_ok",       st.o_direct_ok},
            {"o_direct_align",    st.o_direct_align},
            {"active_dir",        st.active_dir},
            {"config_path",       st.config_path},
            {"fallback_reason",   st.fallback_reason},
            {"transport",         st.transport},
            {"max_bytes",         st.max_bytes},
            {"used_bytes",        st.used_bytes},
            {"fs_free_bytes",     st.fs_free_bytes},
            {"fs_total_bytes",    st.fs_total_bytes},
            {"hits",              st.hits},
            {"misses",            st.misses},
            {"bytes_staged",      st.bytes_staged},
            {"evictions",         st.evictions},
            {"entries",           entries},
            {"config", {
                {"enabled",          cfg.enabled},
                {"dir",              cfg.dir},
                {"max_bytes",        cfg.max_bytes},
                {"max_gb",           (double) cfg.max_bytes / (1024.0 * 1024.0 * 1024.0)},
                {"auto_detect",      cfg.auto_detect},
                {"stage_nas_models", cfg.stage_nas_models},
                {"prefer_o_direct",  cfg.prefer_o_direct},
            }},
        };
    };

    // Per-node external USB4/NVMe fast cache endpoints
    ctx_http.get("/v1/fast-cache/mounts", ex_wrapper(
        [](const server_http_req & req) -> server_http_res_ptr {
            const bool include_all = req.get_param("all") == "1" || req.get_param("all") == "true";
            const auto mounts = llama_fast_cache::discover_mounts(include_all);
            json data = json::array();
            for (const auto & m : mounts) {
                data.push_back(json {
                    {"device",      m.device},
                    {"mount_point", m.mount_point},
                    {"fs_type",     m.fs_type},
                    {"transport",   m.transport},
                    {"model",       m.model},
                    {"removable",   m.removable},
                    {"external",    m.external},
                    {"writable",    m.writable},
                    {"o_direct_ok", m.o_direct_ok},
                    {"total_bytes", m.total_bytes},
                    {"free_bytes",  m.free_bytes},
                });
            }
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str({{"object", "list"}, {"data", data}});
            return res;
        }
    ));

    ctx_http.get("/v1/fast-cache/status", ex_wrapper(
        [fast_cache_status_json](const server_http_req &) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            res->status = 200;
            res->data = safe_json_to_str(fast_cache_status_json());
            return res;
        }
    ));

    ctx_http.post("/v1/fast-cache/config", ex_wrapper(
        [fast_cache_status_json](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response(std::string("Invalid JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if (!body.is_object()) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("request body must be a JSON object", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            auto cfg = llama_fast_cache::global().get_config();
            if (body.contains("enabled")) {
                if (!body.at("enabled").is_boolean()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'enabled' must be a boolean", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                cfg.enabled = body.at("enabled").get<bool>();
            }
            if (body.contains("dir")) {
                if (!(body.at("dir").is_string() || body.at("dir").is_null())) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'dir' must be a string or null", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                cfg.dir = body.at("dir").is_null() ? std::string() : body.at("dir").get<std::string>();
            }
            if (body.contains("max_bytes")) {
                if (!body.at("max_bytes").is_number_integer()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'max_bytes' must be an integer", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                cfg.max_bytes = std::max<int64_t>(0, body.at("max_bytes").get<int64_t>());
            } else if (body.contains("max_gb")) {
                if (!body.at("max_gb").is_number() || !std::isfinite(body.at("max_gb").get<double>())) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'max_gb' must be a finite number", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                cfg.max_bytes = llama_fast_cache::gb_to_bytes(body.at("max_gb").get<double>());
            }
            if (body.contains("auto_detect")) {
                if (!body.at("auto_detect").is_boolean()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'auto_detect' must be a boolean", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                cfg.auto_detect = body.at("auto_detect").get<bool>();
            }
            if (body.contains("stage_nas_models")) {
                if (!body.at("stage_nas_models").is_boolean()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'stage_nas_models' must be a boolean", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                cfg.stage_nas_models = body.at("stage_nas_models").get<bool>();
            }
            if (body.contains("prefer_o_direct")) {
                if (!body.at("prefer_o_direct").is_boolean()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'prefer_o_direct' must be a boolean", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                cfg.prefer_o_direct = body.at("prefer_o_direct").get<bool>();
            }
            std::string err;
            if (!llama_fast_cache::save_node_config(cfg, err)) {
                res->status = 500;
                res->data = safe_json_to_str(format_error_response(err, ERROR_TYPE_SERVER));
                return res;
            }
            llama_fast_cache::global().configure(cfg);
            res->status = 200;
            res->data = safe_json_to_str(fast_cache_status_json());
            return res;
        }
    ));

    ctx_http.post("/v1/fast-cache/evict", ex_wrapper(
        [fast_cache_status_json](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            json body = json::object();
            if (!req.body.empty()) {
                try {
                    body = json::parse(req.body);
                } catch (const std::exception & e) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response(std::string("Invalid JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                if (!body.is_object()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("request body must be a JSON object", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
            }
            std::string err;
            int64_t freed_bytes = 0;
            if (body.contains("key") && body.at("key").is_string()) {
                const std::string key = body.at("key").get<std::string>();
                if (!llama_fast_cache::global().evict_key(key, err)) {
                    res->status = 404;
                    res->data = safe_json_to_str(format_error_response(err, ERROR_TYPE_NOT_FOUND));
                    return res;
                }
            } else if (body.contains("target_gb") && body.at("target_gb").is_number() && std::isfinite(body.at("target_gb").get<double>())) {
                freed_bytes = llama_fast_cache::global().evict_to_bytes(
                        llama_fast_cache::gb_to_bytes(body.at("target_gb").get<double>()), err);
            } else if (body.contains("all")) {
                if (!body.at("all").is_boolean()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'all' must be a boolean", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                if (!body.at("all").get<bool>()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("specify 'key', 'target_gb', or 'all': true", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                freed_bytes = llama_fast_cache::global().evict_all(err);
            } else {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("specify 'key', 'target_gb', or 'all': true", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if (!err.empty()) {
                res->status = 500;
                res->data = safe_json_to_str(format_error_response(err, ERROR_TYPE_SERVER));
                return res;
            }
            json out = fast_cache_status_json();
            out["freed_bytes"] = freed_bytes;
            res->status = 200;
            res->data = safe_json_to_str(out);
            return res;
        }
    ));

    // CLS-v2 stateless text compaction endpoint (/v1/contexts/compact)
    // Stateful GPU-backed /v1/contexts/{prefill_files,update_diff,stats,:id,:id/evict} are registered via server_routes.
    ctx_http.post("/v1/contexts/compact", ex_wrapper(
        [](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            json body;
            try {
                body = json::parse(req.body);
            } catch (const std::exception & e) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response(std::string("Invalid JSON: ") + e.what(), ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if (!body.is_object()) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("request body must be a JSON object", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if (body.contains("text") && !body.at("text").is_string()) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("'text' must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if (body.contains("prime_deltanet") && !body.at("prime_deltanet").is_boolean()) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("'prime_deltanet' must be a boolean", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            if (body.contains("max_repeat_lines") && (!body.at("max_repeat_lines").is_number_integer() || body.at("max_repeat_lines").get<int64_t>() < 0)) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("'max_repeat_lines' must be a non-negative integer", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            const std::string text = body.value("text", std::string());
            const bool prime       = body.value("prime_deltanet", false);
            const size_t max_rep   = body.contains("max_repeat_lines") ? (size_t) body.at("max_repeat_lines").get<int64_t>() : (size_t) 2;
            auto comp = llama_ambient_noise_compact(text, max_rep);
            std::string out_text = prime
                    ? llama_deltanet_apply_static_prefix(comp.compacted)
                    : comp.compacted;
            res->status = 200;
            res->data = safe_json_to_str({
                {"object",            "ambient_noise_compact"},
                {"text",              out_text},
                {"lines_in",          comp.lines_in},
                {"lines_out",         comp.lines_out},
                {"lines_dropped",     comp.lines_dropped},
                {"bytes_in",          comp.bytes_in},
                {"bytes_out",         comp.bytes_out},
                {"compression_ratio", comp.compression_ratio},
                {"deltanet_primed",   prime},
            });
            return res;
        }
    ));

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
                common_params_model pm;
                pm.hf_repo = model;
                common_download_opts dopts;
                dopts.bearer_token = params.hf_token;
                dopts.download_mmproj = true;
                auto plan = common_download_get_hf_plan(pm, dopts);
                if (plan.primary.repo_id.empty() || plan.primary.path.empty()) {
                    return make_s3_error("Failed to resolve GGUF file for '" + model + "'", 404);
                }

                json result = {
                    {"repo",      plan.primary.repo_id},
                    {"gguf_file", plan.primary.path},
                };
                if (!plan.mmproj.path.empty()) {
                    result["mmproj_file"] = plan.mmproj.path;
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
                    common_params_model pm;
                    pm.hf_repo = model;
                    common_download_opts dopts;
                    dopts.bearer_token = params.hf_token;
                    auto plan = common_download_get_hf_plan(pm, dopts);
                    if (plan.primary.repo_id.empty() || plan.primary.path.empty()) {
                        return make_s3_error("Failed to resolve GGUF file for '" + model + "'", 404);
                    }
                    repo      = plan.primary.repo_id;
                    gguf_file = plan.primary.path;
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
                        {"id",   m.to_string()},
                        {"repo", m.repo},
                        {"tag",  m.tag},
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

    // Symmetric peer-mesh cluster router and cloud burst control plane (/cluster/v1/*)
    // Mounted exclusively under /cluster/v1/* so single-node /v1/* routes remain untouched.
    if (std::getenv(SERVER_ENV_ROUTER_PORT) == nullptr) {
        if (!cluster_router) {
            cluster_router = std::make_unique<server_cluster_router>(params);
        }
        cluster_router->register_routes(ctx_http, ex_wrapper);
    }

    }

    void start_background() {
        if (cluster_router) {
            cluster_router->start();
        }
    }

    void shutdown() {
        if (cluster_router) {
            cluster_router->shutdown();
        }
        server_db_shutdown(db_ptr);
    }
};

static void server_register_routes(server_http_context & ctx_http, server_routes & routes) {
    ctx_http.get ("/health",                   ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/v1/health",                ex_wrapper(routes.get_health)); // public endpoint (no API key check)
    ctx_http.get ("/metrics",                  ex_wrapper(routes.get_metrics));
    ctx_http.get ("/props",                    ex_wrapper(routes.get_props));
    ctx_http.post("/props",                    ex_wrapper(routes.post_props));
    ctx_http.get ("/models",                   ex_wrapper(routes.get_models));
    ctx_http.get ("/v1/models",                ex_wrapper(routes.get_models));
    ctx_http.post("/completion",               ex_wrapper(routes.post_completions)); // legacy
    ctx_http.post("/completions",              ex_wrapper(routes.post_completions));
    ctx_http.post("/v1/completions",           ex_wrapper(routes.post_completions_oai));
    ctx_http.post("/chat/completions",         ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions",      ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/chat/completions/control", ex_wrapper(routes.post_control));
    ctx_http.post("/v1/responses",             ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/responses",                ex_wrapper(routes.post_responses_oai));
    ctx_http.post("/v1/audio/transcriptions",  ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/audio/transcriptions",     ex_wrapper(routes.post_transcriptions_oai));
    ctx_http.post("/tts",                      ex_wrapper(routes.post_tts));
    ctx_http.post("/v1/audio/speech",          ex_wrapper(routes.post_speech_oai));
    ctx_http.post("/audio/speech",             ex_wrapper(routes.post_speech_oai));
    ctx_http.ws  ("/v1/realtime",              routes.ws_realtime);
    ctx_http.post("/v1/messages",              ex_wrapper(routes.post_anthropic_messages)); // anthropic messages API
    ctx_http.post("/infill",                   ex_wrapper(routes.post_infill));
    ctx_http.post("/embedding",                ex_wrapper(routes.post_embeddings)); // legacy
    ctx_http.post("/embeddings",               ex_wrapper(routes.post_embeddings));
    ctx_http.post("/v1/embeddings",            ex_wrapper(routes.post_embeddings_oai));
    ctx_http.post("/rerank",                   ex_wrapper(routes.post_rerank));
    ctx_http.post("/reranking",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/rerank",                ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/reranking",             ex_wrapper(routes.post_rerank));
    ctx_http.post("/v1/systemone",             ex_wrapper(routes.post_systemone));
    ctx_http.post("/tokenize",                 ex_wrapper(routes.post_tokenize));
    ctx_http.post("/detokenize",               ex_wrapper(routes.post_detokenize));
    ctx_http.post("/apply-template",           ex_wrapper(routes.post_apply_template));
    // token counting
    ctx_http.post("/chat/completions/input_tokens",    ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/v1/chat/completions/input_tokens", ex_wrapper(routes.post_chat_completions_tok));
    ctx_http.post("/responses/input_tokens",           ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/responses/input_tokens",        ex_wrapper(routes.post_responses_tok_oai));
    ctx_http.post("/v1/messages/count_tokens",         ex_wrapper(routes.post_anthropic_count_tokens)); // anthropic token counting
    // LoRA adapters hotswap
    ctx_http.get ("/lora-adapters",            ex_wrapper(routes.get_lora_adapters));
    ctx_http.post("/lora-adapters",            ex_wrapper(routes.post_lora_adapters));
    // Save & load slots
    ctx_http.get ("/slots",                    ex_wrapper(routes.get_slots));
    ctx_http.post("/slots/:id_slot",           ex_wrapper(routes.post_slots));

    ctx_http.get ("/version",                  ex_wrapper(routes.get_version));
    ctx_http.get ("/v1/system/stats",          ex_wrapper(routes.get_system_stats));
    ctx_http.get ("/api/tags",                 ex_wrapper(routes.get_models));
    ctx_http.post("/api/chat",                 ex_wrapper(routes.post_chat_completions));
    ctx_http.post("/v1/ocr",                   ex_wrapper(routes.post_ocr));
    ctx_http.post("/v1/spec/verify-tree",      ex_wrapper(routes.post_spec_verify_tree));
    ctx_http.post("/v1/contexts/prefill_files", ex_wrapper(routes.post_cls_prefill_files));
    ctx_http.post("/v1/contexts/update_diff",   ex_wrapper(routes.post_cls_update_diff));

    // Hybrid-CLS-v3 single-node routes registered in server_register_routes() so BOTH
    // standalone servers AND router-mode child workers serve them (preserving /cluster/v1/* isolation).
    auto is_safe_cls_id = [](const std::string & s) -> bool {
        if (s.empty() || s.size() > 128u) return false;
        if (s[0] == '.') return false;
        if (s.find("..") != std::string::npos) return false;
        for (unsigned char c : s) {
            if (!std::isalnum(c) && c != '-' && c != '_' && c != '.') {
                return false;
            }
        }
        return true;
    };
    auto make_cls_v3_json = [](const llama_cls_context_info & info, const llama_cls_context_manager & mgr) -> json {
        json files = json::array();
        for (const auto & f : info.files) {
            files.push_back({
                {"path",         f.path},
                {"content_hash", f.content_hash},
                {"pool_start",   f.pool_start},
                {"pool_count",   f.pool_count},
                {"token_start",  f.token_start},
                {"token_count",  f.token_count},
                {"token_est",    f.token_est},
                {"tombstoned",   f.tombstoned},
            });
        }
        const auto hst = mgr.store_stats();
        json j = {
            {"object",            "cls_context"},
            {"context_id",        info.context_id},
            {"parent_context_id", info.parent_context_id.empty() ? json(nullptr) : json(info.parent_context_id)},
            {"segment_id",        info.segment_id},
            {"mode",              info.mode},
            {"total_pools",       info.total_pools},
            {"live_pools",        info.live_pools},
            {"tombstoned_pools",  info.tombstoned_pools},
            {"total_tokens",      info.total_tokens},
            {"total_tokens_est",  info.total_tokens_est},
            {"kvzip_applied",     info.kvzip_applied},
            {"kvzip_kept_pools",  info.kvzip_kept_pools},
            {"kvzip_pruned_pools",info.kvzip_pruned_pools},
            {"kvzip_ratio",       info.kvzip_ratio},
            {"kvzip_recon_cosine",info.kvzip_recon_cosine},
            {"files",             files},
            {"hkv_l4", {
                {"l4_online",            hst.l4_online},
                {"o_direct_active",      hst.o_direct_active},
                {"io_uring_active",      hst.io_uring_active},
                {"io_uring_batches",     hst.io_uring_batches},
                {"io_uring_ops",         hst.io_uring_ops},
                {"l2_active_vram_bytes", hst.l2_active_vram_bytes},
            }},
        };
        if (info.is_composed) {
            j["chunks_stitched"]              = info.compose_telemetry.chunks_stitched;
            j["recompute_ratio"]              = info.compose_telemetry.recompute_ratio;
            j["recompute_tokens"]             = info.compose_telemetry.recompute_tokens;
            j["deltanet_prefix_reuse_tokens"] = info.compose_telemetry.deltanet_prefix_reuse_tokens;
            j["deltanet_tail_tokens"]         = info.compose_telemetry.deltanet_tail_tokens;
            j["deltanet_only_refresh_tokens"] = info.compose_telemetry.deltanet_only_refresh_tokens;
            j["primer_tokens_stripped"]       = info.compose_telemetry.primer_tokens_stripped;
            j["deltanet_chunkwise_refresh"]   = info.compose_telemetry.deltanet_chunkwise_refresh;
            j["epic_sinks_suppressed"]        = info.compose_telemetry.epic_sinks_suppressed;
            j["estimated_ttft_speedup"]       = info.compose_telemetry.estimated_ttft_speedup;
        }
        return j;
    };

    ctx_http.post("/v1/contexts/compose", ex_wrapper(
        [is_safe_cls_id, make_cls_v3_json](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            if (req.body.size() > (4ULL << 20)) {
                res->status = 413;
                res->data = safe_json_to_str(format_error_response("compose request exceeds 4 MiB limit", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            json body = json::parse_no_throw(req.body);
            if (body.is_discarded() || !body.is_object() ||
                !body.contains("file_context_ids") || !body.at("file_context_ids").is_array()) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("'file_context_ids' array is required", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            const auto & arr = body.at("file_context_ids");
            if (arr.empty() || arr.size() > 256u) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("'file_context_ids' must contain 1..256 entries", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            std::vector<std::string> cids;
            cids.reserve(arr.size());
            for (const auto & item : arr) {
                if (!item.is_string() || !is_safe_cls_id(item.get<std::string>())) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("invalid context id in 'file_context_ids'", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                cids.push_back(item.get<std::string>());
            }
            float blend_ratio = 0.15f;
            if (body.contains("blend_ratio") && !body.at("blend_ratio").is_null()) {
                if (!body.at("blend_ratio").is_number()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'blend_ratio' must be a number", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                blend_ratio = std::clamp(body.at("blend_ratio").get<float>(), 0.01f, 1.0f);
            }
            bool is_hybrid = false;
            if (body.contains("is_hybrid_deltanet") && !body.at("is_hybrid_deltanet").is_null()) {
                if (!body.at("is_hybrid_deltanet").is_boolean()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("'is_hybrid_deltanet' must be a boolean", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                is_hybrid = body.at("is_hybrid_deltanet").get<bool>();
            }

            auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
            llama_cls_context_info info;
            std::string err;
            if (!mgr.compose_contexts_auto(cids, blend_ratio, is_hybrid, info, err)) {
                res->status = err.find("not found") != std::string::npos ? 404 : 400;
                res->data = safe_json_to_str(format_error_response(err, res->status == 404 ? ERROR_TYPE_NOT_FOUND : ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            res->status = 200;
            res->data = safe_json_to_str(make_cls_v3_json(info, mgr));
            return res;
        }
    ));

    ctx_http.post("/v1/contexts/import", ex_wrapper(
        [is_safe_cls_id, make_cls_v3_json](const server_http_req & req) -> server_http_res_ptr {
            auto res = std::make_unique<server_http_res>();
            if (req.body.empty()) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("empty bundle payload", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            const size_t max_bundle_bytes = llama_cls_context_manager::max_bundle_bytes();
            const size_t max_bundle_mb    = max_bundle_bytes >> 20;

            bool is_json_envelope = false;
            for (const auto & [k, v] : req.headers) {
                std::string kl = k;
                std::transform(kl.begin(), kl.end(), kl.begin(), [](unsigned char c) { return (char) std::tolower(c); });
                std::string vl = v;
                std::transform(vl.begin(), vl.end(), vl.begin(), [](unsigned char c) { return (char) std::tolower(c); });
                if (kl == "content-type" && vl.find("application/json") != std::string::npos) {
                    is_json_envelope = true;
                    break;
                }
            }
            const size_t max_body_bytes = is_json_envelope
                    ? (((max_bundle_bytes / 3u) + 1u) * 4u + (1ULL << 20))
                    : max_bundle_bytes;
            if (req.body.size() > max_body_bytes) {
                res->status = 413;
                res->data = safe_json_to_str(format_error_response(
                        "context bundle exceeds " + std::to_string(max_bundle_mb) + " MiB cap",
                        ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            std::string override_cid = req.get_param("context_id");
            if (!override_cid.empty() && !is_safe_cls_id(override_cid)) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("invalid context_id parameter", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }

            std::string raw_bytes;
            if (is_json_envelope) {
                json body = json::parse_no_throw(req.body);
                if (body.is_discarded() || !body.is_object() || !body.contains("bundle_b64") || !body.at("bundle_b64").is_string()) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("JSON import requires 'bundle_b64' string", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                if (override_cid.empty() && body.contains("context_id") && body.at("context_id").is_string()) {
                    override_cid = body.at("context_id").get<std::string>();
                    if (!override_cid.empty() && !is_safe_cls_id(override_cid)) {
                        res->status = 400;
                        res->data = safe_json_to_str(format_error_response("invalid context_id", ERROR_TYPE_INVALID_REQUEST));
                        return res;
                    }
                }
                try {
                    raw_bytes = base64::decode(body.at("bundle_b64").get<std::string>());
                } catch (const std::exception &) {
                    res->status = 400;
                    res->data = safe_json_to_str(format_error_response("invalid base64 in 'bundle_b64'", ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
                if (raw_bytes.size() > max_bundle_bytes) {
                    res->status = 413;
                    res->data = safe_json_to_str(format_error_response(
                            "decoded bundle exceeds " + std::to_string(max_bundle_mb) + " MiB cap",
                            ERROR_TYPE_INVALID_REQUEST));
                    return res;
                }
            } else {
                raw_bytes = req.body;
            }

            auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
            llama_cls_context_info info;
            std::string err;
            if (!mgr.import_context_bundle(
                    reinterpret_cast<const uint8_t *>(raw_bytes.data()),
                    raw_bytes.size(),
                    override_cid,
                    info,
                    err)) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response(err, ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            res->status = 200;
            res->data = safe_json_to_str(make_cls_v3_json(info, mgr));
            return res;
        }
    ));

    ctx_http.get ("/v1/contexts/stats",         ex_wrapper(routes.get_cls_stats));
    ctx_http.get ("/v1/contexts/:id/bundle", ex_wrapper(
        [is_safe_cls_id](const server_http_req & req) -> server_http_res_ptr {
            const std::string id = req.get_param("id");
            auto res = std::make_unique<server_http_res>();
            if (!is_safe_cls_id(id)) {
                res->status = 400;
                res->data = safe_json_to_str(format_error_response("invalid context id", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            auto & mgr = llama_cls_context_manager::global(llama_fast_cache::global().kv_cache_dir());
            std::vector<uint8_t> bundle;
            std::string err;
            if (!mgr.export_context_bundle(id, bundle, err)) {
                res->status = 404;
                res->data = safe_json_to_str(format_error_response(err, ERROR_TYPE_NOT_FOUND));
                return res;
            }
            res->status = 200;
            res->content_type = "application/octet-stream";
            res->data.assign(reinterpret_cast<const char *>(bundle.data()), bundle.size());
            res->headers["X-Llama-Context-Id"] = id;
            return res;
        }
    ));
    ctx_http.get ("/v1/contexts/:id",           ex_wrapper(routes.get_cls_context));
    ctx_http.post("/v1/contexts/:id/evict",     ex_wrapper(routes.post_cls_evict));

    // Google Cloud Platform (Vertex AI) compat
    ctx_http.register_gcp_compat();
}

// resumable streaming, see server-stream.h: an instance binds the local session factories,
// a router binds proxies that resolve the owning child
static void server_register_stream_routes(
        server_http_context & ctx_http,
        const server_http_context::handler_t & stream_get,
        const server_http_context::handler_t & streams_lookup,
        const server_http_context::handler_t & stream_delete) {
    ctx_http.get ("/v1/stream",                ex_wrapper(stream_get));
    ctx_http.post("/v1/streams/lookup",        ex_wrapper(streams_lookup));
    ctx_http.del ("/v1/stream",                ex_wrapper(stream_delete));
}

// the features behind a flag, and the warning about the ones that must not face untrusted clients
// returns false when one of them fails to start
static bool server_setup_features(
        server_http_context & ctx_http,
        const common_params & params,
        server_mcp & mcp_mgr,
        server_tools & tools,
        server_role_type role_type) {
    // return 403 for disabled features
    server_http_context::handler_t res_403 = [](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        res->status = 403;
        res->data = safe_json_to_str({
            {"error", {
                {"message", "this feature is disabled"},
                {"type", "feature_disabled"},
            }}
        });
        return res;
    };

    if (params.cors_origins == "*" && params.api_keys.empty()) {
        SRV_WRN("%s", "security: no API key is set and CORS allows all origins (see https://github.com/ggml-org/llama.cpp/pull/25655)\n");
    }

    if (!params.chat_input_special) {
        // the legacy template engine does not mark user input
        if (!params.use_jinja) {
            SRV_ERR("%s", "--no-chat-input-special is not compatible with --no-jinja\n");
            return false;
        }
        SRV_WRN("%s", "--no-chat-input-special is experimental and not a security feature, do not rely on it to prevent prompt injection\n");
    }

    // tools can run shell commands: do not expose them to the network without auth
    const bool tools_enabled = !params.server_tools.empty() || !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty() || params.ui_mcp_proxy;
    const bool loopback_only = std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & h) {
        return string_ends_with(h, ".sock") || h == "localhost" || h == "::1" || h == "[::1]" || string_starts_with(h, "127.");
    });
    if (tools_enabled && !loopback_only && params.api_keys.empty() && !params.server_tools_allow_unauth) {
        SRV_ERR("%s", "security: server tools, MCP servers or MCP proxy are enabled on a non-loopback address without an API key\n");
        SRV_ERR("%s", "set --api-key, bind to 127.0.0.1, or pass --allow-unauthenticated-tools on a trusted network\n");
        return false;
    }

    std::vector<std::string> warn_names;
    if (role_type == SERVER_ROLE_ROUTER) {
        warn_names.push_back("router mode");
    }

    if (params.server_connect) {
        warn_names.push_back("peer-to-peer tunnel (llama-connect, experimental)");
    }

    // CORS proxy (EXPERIMENTAL, only used by Llama Chat for MCP)
    if (params.ui_mcp_proxy) {
        ctx_http.get ("/cors-proxy",      ex_wrapper(proxy_make_handler("GET",  params.ui_mcp_proxy_allow_private_urls)));
        ctx_http.post("/cors-proxy",      ex_wrapper(proxy_make_handler("POST", params.ui_mcp_proxy_allow_private_urls)));
        warn_names.push_back(params.ui_mcp_proxy_allow_private_urls
            ? "MCP proxy (experimental, local and private addresses allowed)"
            : "MCP proxy (experimental)");
    } else {
        ctx_http.get ("/cors-proxy",      ex_wrapper(res_403));
        ctx_http.post("/cors-proxy",      ex_wrapper(res_403));
    }

    try {
        mcp_mgr.start(params);
    } catch (const std::exception & e) {
        SRV_ERR("MCP starting failed: %s\n", e.what());
        return false;
    }

    if (!params.server_tools.empty() || !mcp_mgr.empty()) {
        try {
            tools.setup(params.server_tools, mcp_mgr, params.server_tools_runtime);
        } catch (const std::exception & e) {
            SRV_ERR("tools setup failed: %s\n", e.what());
            return false;
        }
        ctx_http.get ("/tools",           ex_wrapper(tools.handle_get));
        ctx_http.post("/tools",           ex_wrapper(tools.handle_post));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(tools.handle_tasks_events));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(tools.handle_tasks_output));
        ctx_http.post("/tools/tasks",        ex_wrapper(tools.handle_tasks_create));
        ctx_http.del ("/tools/tasks",        ex_wrapper(tools.handle_tasks_stop));
        if (!params.server_tools.empty()) {
            warn_names.push_back("server tools (experimental)");
        }
        if (!params.server_tools_runtime.empty()) {
            warn_names.push_back("tools runtime (experimental)");
        }
        if (!mcp_mgr.empty()) {
            warn_names.push_back("MCP servers (experimental)");
        }
    } else {
        ctx_http.get ("/tools",           ex_wrapper(res_403));
        ctx_http.post("/tools",           ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/events", ex_wrapper(res_403));
        ctx_http.get ("/tools/tasks/output", ex_wrapper(res_403));
        ctx_http.post("/tools/tasks",        ex_wrapper(res_403));
        ctx_http.del ("/tools/tasks",        ex_wrapper(res_403));
    }

    if (!warn_names.empty()) {
        std::string features;
        for (const auto & name : warn_names) {
            if (!features.empty()) features += ", ";
            features += name;
        }
        SRV_WRN("security: %s enabled - do not expose to untrusted environments\n", features.c_str());
    }

    return true;
}

// must be declared after the variables used by shutdown_handler, so the thread is joined before they are destroyed
struct server_signal_handlers {
    std::thread th;
    std::atomic<bool> stopping{false};

    void install() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        if (signal_waiter == nullptr) {
            signal_waiter = new server_fd_waiter();
        }
        th = std::thread([this]() {
            std::vector<bool> ready;
            while (!stopping.load()) {
                signal_waiter->wait({}, ready, -1);
                const int signal = signal_received.exchange(0);
                if (signal != 0) {
                    shutdown_handler(signal);
                }
            }
        });
        struct sigaction sigint_action;
        sigint_action.sa_handler = signal_handler;
        sigemptyset (&sigint_action.sa_mask);
        sigint_action.sa_flags = 0;
        sigaction(SIGINT, &sigint_action, NULL);
        sigaction(SIGTERM, &sigint_action, NULL);
#elif defined (_WIN32)
        auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
            return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? (signal_handler(SIGINT), true) : false;
        };
        SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#endif
    }

    ~server_signal_handlers() {
#if defined (__unix__) || (defined (__APPLE__) && defined (__MACH__))
        if (th.joinable()) {
            stopping.store(true);
            signal_waiter->wake();
            th.join();
        }
#endif
    }
};

// once the HTTP server listens: log the addresses and spawn llama-connect if asked, so the port is
// bound and the child startup health check reaches us. the destructor of connect_proc stops it
static bool server_on_listening(server_http_context & ctx_http, const common_params & params, server_connect & connect_proc) {
    const auto & addresses = ctx_http.listening_addresses;
    for (auto it = addresses.begin(); it != addresses.end(); ++it) {
        if (std::find(addresses.begin(), it, *it) == it) {
            SRV_INF("listening on %s\n", it->c_str());
        }
    }

    if (params.server_connect && !connect_proc.start(params, ctx_http.port)) {
        SRV_ERR("%s", "exiting due to llama-connect error\n");
        return false;
    }
    return true;
}

// throttled download progress, shared by the download worker and the model instances
struct server_download_progress : public common_download_callback {
    // called under the lock, the files are downloaded in parallel threads
    std::function<void(const common_download_progress &)> on_progress;
    std::function<bool()> should_stop;
    // throttle each file on its own, a shared timer lets a small, fast file (e.g. a draft) starve the updates of the others
    std::mutex mutex;
    std::unordered_map<std::string, int64_t> last_progress_time;

    void notify(const common_download_progress & p) {
        std::lock_guard<std::mutex> lk(mutex);
        on_progress(p);
    }
    void on_start(const common_download_progress & p) override {
        notify(p);
    }
    void on_update(const common_download_progress & p) override {
        int64_t now = ggml_time_ms();
        // the first update of a file always passes, it carries the file's total size
        std::lock_guard<std::mutex> lk(mutex);
        auto it = last_progress_time.find(p.url);
        if (it != last_progress_time.end() && now - it->second < 100) {
            return;
        }
        last_progress_time[p.url] = now;
        on_progress(p);
    }
    void on_done(const common_download_progress & p, bool) override {
        notify(p);
    }
    bool is_cancelled() const override {
        return should_stop ? should_stop() : false;
    }
};

// download messages a child sends to the router, see server_models::handle_child_state()
static void server_notify_download_progress(server_role & role, const common_download_progress & p) {
    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"url", p.url},
        {"downloaded", p.downloaded},
        {"total", p.total},
    });
}

// ends the download phase; the router acts on the role of the child that sent it
static void server_notify_download_result(server_role & role, bool ok) {
    role.notify_to_router(server_state_to_str(SERVER_STATE_DOWNLOADING), {
        {"result", ok ? "download_finished" : "download_failed"},
    });
}

//
// download worker: a child of the router that pulls a model into the cache and reports the progress
//

static int server_run_download(common_params & params, server_role & role) {
    auto cancelled = std::make_shared<std::atomic<bool>>(false);

    // monitor stdin for cancellation command from the router
    std::thread signal_thread = role.setup([cancelled](int) {
        cancelled->store(true, std::memory_order_relaxed);
    });

    server_download_progress dl;
    dl.on_progress = [&role](const common_download_progress & p) {
        server_notify_download_progress(role, p);
    };
    dl.should_stop = [cancelled]() {
        return cancelled->load(std::memory_order_relaxed);
    };

    bool ok = true;
    try {
        common_models_handler handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
        common_models_handler_apply(handler, params, &dl);
    } catch (const std::exception & e) {
        auto model_name = params.model.get_name();
        SRV_ERR("download failed for model name=%s: %s\n", model_name.c_str(), e.what());
        ok = false;
    }

    server_notify_download_result(role, ok);

    // router should send CMD_ROUTER_TO_CHILD_EXIT after receiving the result
    if (signal_thread.joinable()) {
        signal_thread.join();
    }

    SRV_INF("download completed %s\n", ok ? "successfully" : "with errors");
    return 0;
}

//
// measure worker: a child of the router, reports the memory a model needs without loading it
//

static int server_run_measure(common_params & params, server_role & role, common_models_handler & models_handler) {
    // the router sets --offline: only resolve the local path, never download
    try {
        common_models_handler_apply(models_handler, params);
    } catch (const std::exception & e) {
        SRV_ERR("failed to resolve model: %s\n", e.what());
        return 1;
    }

    const std::string model_name = params.model.get_name();

    // TODO: mmproj is not in llama_get_memory_breakdown, a multimodal model is underestimated
    json payload;
    try {
        common_memory_reports m = common_measure_memory(params);
        payload = {
            {"result",      "measured"},
            {"n_ctx_train", m.n_ctx_train},
            {"min",         server_model_memory(m.n_ctx_min, m.info_min).to_json()},
            {"max",         server_model_memory(m.n_ctx_max, m.info_max).to_json()},
        };
        SRV_INF("memory measured for model name=%s at n_ctx=%u (min) and n_ctx=%u (max)\n",
            model_name.c_str(), m.n_ctx_min, m.n_ctx_max);
    } catch (const std::exception & e) {
        SRV_ERR("failed to measure memory for model name=%s: %s\n", model_name.c_str(), e.what());
        payload = {
            {"result", "failed"},
            {"error",  e.what()},
        };
    }

    role.notify_to_router(server_state_to_str(SERVER_STATE_MEASURING), payload);
    return 0;
}

//
// router
//

static int server_run_router(common_params & params, int argc, char ** argv, const server_run_opts & opts) {
    SRV_INF("%s", "starting server in router mode. models will be automatically loaded on-demand\n");

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // the router loads no model, its context stays empty; the routes it does not proxy still need one
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    // setup server instances manager
    std::optional<server_models_routes> models_routes;
    try {
        models_routes.emplace(params, argc, argv);
    } catch (const std::exception & e) {
        SRV_ERR("failed to initialize router models: %s\n", e.what());
        return 1;
    }

    // proxy handlers
    // note: routes.get_health stays the same
    routes.get_metrics                 = models_routes->proxy_get;
    routes.post_props                  = models_routes->proxy_post;
    routes.post_completions            = models_routes->proxy_post;
    routes.post_completions_oai        = models_routes->proxy_post;
    routes.post_chat_completions       = models_routes->proxy_post;
    routes.post_control                = models_routes->proxy_post;
    routes.post_responses_oai          = models_routes->proxy_post;
    routes.post_transcriptions_oai     = models_routes->proxy_post;
    routes.post_tts                    = models_routes->proxy_post;
    routes.post_speech_oai             = models_routes->proxy_post;
    routes.ws_realtime                 = models_routes->proxy_ws;
    routes.post_anthropic_messages     = models_routes->proxy_post;
    routes.post_anthropic_count_tokens = models_routes->proxy_post;
    routes.post_infill                 = models_routes->proxy_post;
    routes.post_embeddings             = models_routes->proxy_post;
    routes.post_embeddings_oai         = models_routes->proxy_post;
    routes.post_rerank                 = models_routes->proxy_post;
    routes.post_systemone              = models_routes->proxy_post;
    routes.post_tokenize               = models_routes->proxy_post;
    routes.post_detokenize             = models_routes->proxy_post;
    routes.post_apply_template         = models_routes->proxy_post;
    routes.post_chat_completions_tok   = models_routes->proxy_post;
    routes.post_responses_tok_oai      = models_routes->proxy_post;
    routes.get_lora_adapters           = models_routes->proxy_get;
    routes.post_lora_adapters          = models_routes->proxy_post;
    routes.get_slots                   = models_routes->proxy_get;
    routes.post_slots                  = models_routes->proxy_post;

    routes.post_ocr                    = models_routes->proxy_post;
    routes.post_spec_verify_tree       = models_routes->proxy_post;

    // custom routes for router
    routes.get_props                   = models_routes->get_router_props;
    routes.get_models                  = models_routes->get_router_models;

    server_newt_extensions newt_ext(params, ctx_server);
    newt_ext.bind_router(models_routes, routes);

    auto register_router_routes = [&](server_http_context & ctx) {
        ctx.post("/models",               ex_wrapper(models_routes->post_router_models));
        ctx.post("/models/load",          ex_wrapper(models_routes->post_router_models_load));
        ctx.post("/models/unload",        ex_wrapper(models_routes->post_router_models_unload));
        ctx.post("/models/free-vram",     ex_wrapper(models_routes->post_router_models_free_vram));
        ctx.post("/models/restore-vram",  ex_wrapper(models_routes->post_router_models_restore_vram));
        ctx.get ("/v1/models/presets",       ex_wrapper(models_routes->get_presets));
        ctx.post("/v1/models/presets",       ex_wrapper(models_routes->put_preset));
        ctx.del ("/v1/models/presets/:name", ex_wrapper(models_routes->delete_preset));
        ctx.get ("/v1/settings",             ex_wrapper(models_routes->get_settings));
        ctx.post("/v1/settings",             ex_wrapper(models_routes->post_settings));
        ctx.get ("/models/sse",           ex_wrapper(models_routes->get_router_models_sse));
        ctx.del ("/models",               ex_wrapper(models_routes->del_router_models));

        server_register_routes(ctx, routes);
        newt_ext.register_routes(ctx, params);
        server_register_stream_routes(ctx,
            models_routes->router_stream_get,
            models_routes->router_streams_lookup,
            models_routes->router_stream_delete);
    };
    register_router_routes(ctx_http);

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_ROUTER)) {
        return 1;
    }

    // the service socket: the router API without an API key, plus the service routes
    std::optional<server_service> service;
    if (!params.service_sock.empty()) {
        service.emplace();
        if (!service->init(params, *models_routes, register_router_routes, ex_wrapper, []() { llama_server_terminate(); })) {
            return 1;
        }
    }

    auto clean_up = [&]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        if (models_routes.has_value()) {
            models_routes->stopping.store(true); // maybe redundant, but just to be safe
            models_routes->models.unload_all();
        }
        if (service.has_value()) {
            service->shutdown();
        }
        newt_ext.shutdown();
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }
    newt_ext.start_background();
    // the socket answers before /health does, so a client that saw the port up can use it
    if (service.has_value() && !service->start()) {
        clean_up();
        return 1;
    }
    ctx_http.is_ready.store(true);

    shutdown_handler = [&](int) {
        if (models_routes.has_value()) {
            // important to disconnect any SSE clients
            models_routes->stopping.store(true);
        }
        mcp_mgr.shutdown();
        if (service.has_value()) {
            service->stop();
        }
        ctx_http.stop();
    };

    try {
        models_routes->models.load_startup_models();
    } catch (const std::exception & e) {
        SRV_ERR("failed to load models on startup: %s\n", e.what());
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    if (!params.models_preset_hf.empty()) {
        SRV_WRN(      "NOTE: using preset.ini from HF repo '%s'\n", params.models_preset_hf.c_str());
        SRV_WRN("%s", "      please only use presets that you can trust! Unknown presets may be unsafe\n");
    }

    if (service.has_value()) {
        try {
            service->write_lock(ctx_http, argc, argv);
        } catch (const std::exception & e) {
            SRV_ERR("failed to write the service lock file: %s\n", e.what());
            ctx_http.stop();
            ctx_http.join();
            clean_up();
            return 1;
        }
    }

    ctx_http.join(); // keep the main thread alive

    // when the HTTP server stops, clean up and exit
    clean_up();

    return 0;
}

//
// instance
//

static int server_run_instance(common_params & params, server_role & role, common_models_handler & models_handler, const server_run_opts & opts) {
    // a router child reports its state to the router, a single-model server to its own /models/sse clients
    const bool managed = role.is_managed_by_router();
    const std::string model_name = server_get_model_name(params);
    server_models_sse sse(/* replay_last */ true);
    std::atomic<bool> sse_stopping = false;

    auto notify = [&](const std::string & event, const json & data = nullptr) {
        if (!managed) {
            sse.notify(event, model_name, data);
        }
    };
    auto notify_status = [&](server_model_status status, json data = json::object()) {
        data["status"] = server_model_status_to_string(status);
        notify("status_change", data);
    };

    // note: this is guaranteed to out-live ctx_http and tools
    server_mcp mcp_mgr;

    // struct that contains llama context and inference
    server_context ctx_server;
    server_routes  routes(params, ctx_server);
    server_tools   tools;

    server_http_context ctx_http;
    if (!ctx_http.init(params)) {
        SRV_ERR("%s", "failed to initialize HTTP server\n");
        return 1;
    }

    server_newt_extensions newt_ext(params, ctx_server);
    server_register_routes(ctx_http, routes);
    newt_ext.register_routes(ctx_http, params);
    server_register_stream_routes(ctx_http,
        server_stream_make_get_handler(),
        server_stream_make_lookup_handler(),
        server_stream_make_delete_handler());
    if (!managed) {
        ctx_http.get("/models/sse", ex_wrapper(sse.make_handler([&sse_stopping]() {
            return sse_stopping.load(std::memory_order_relaxed);
        })));
    }

    if (!server_setup_features(ctx_http, params, mcp_mgr, tools, SERVER_ROLE_INSTANCE)) {
        return 1;
    }

    // setup clean up function, to be called before exit
    auto clean_up = [&ctx_http, &ctx_server, &mcp_mgr, &sse_stopping, &newt_ext]() {
        SRV_INF("%s: cleaning up before exit...\n", __func__);
        // stop the session GC first, it finalizes live sessions and wakes pending readers
        server_stream_session_manager_stop();
        sse_stopping.store(true); // disconnect the SSE clients
        ctx_http.stop();
        ctx_server.terminate();
        newt_ext.shutdown();
        mcp_mgr.shutdown();
        llama_backend_free();
    };

    // set before the model loads: a stop request during loading makes start_loop() return at once
    shutdown_handler = [&](int) {
        sse_stopping.store(true);
        mcp_mgr.shutdown();
        // this will unblock start_loop()
        ctx_server.terminate();
    };

    // start the HTTP server before downloading and loading the model to be able to serve /health and /models/sse requests
    if (!ctx_http.start()) {
        clean_up();
        SRV_ERR("%s", "exiting due to HTTP server error\n");
        return 1;
    }
    newt_ext.start_background();

    // -hf / docker: download if needed and resolve the local path; a router child relays the transfer to the router, a single-model server to its own SSE clients
    if (opts.resolve_model) {
        json progress = json::object(); // url -> {done, total}, empty when nothing was downloaded
        server_download_progress dl;
        dl.on_progress = [&](const common_download_progress & p) {
            if (p.total == 0) {
                return; // not started yet, or found in the cache
            }
            progress[p.url] = {
                {"done",  p.downloaded},
                {"total", p.total},
            };
            if (managed) {
                server_notify_download_progress(role, p);
            } else {
                notify("download_progress", {{"progress", progress}});
            }
        };
        try {
            common_models_handler_apply(models_handler, params, &dl);
            if (!progress.empty()) {
                if (managed) {
                    // the router ends the download feed, the instance keeps loading the model
                    server_notify_download_result(role, true);
                } else {
                    notify("download_finished");
                }
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to download model: %s\n", e.what());
            if (managed) {
                // unconditional: the router client must see the result even when no file was downloaded yet
                server_notify_download_result(role, false);
            }
            notify("download_failed");
            notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
            clean_up();
            ctx_http.join();
            return 1;
        }
    }

    // setup communication child --> router, or to the SSE clients
    ctx_server.set_state_callback([&](server_state state, json payload) {
        if (managed) {
            role.notify_to_router(server_state_to_str(state), payload);
            return;
        }
        switch (state) {
            case SERVER_STATE_LOADING:  notify_status(SERVER_MODEL_STATUS_LOADING, {{"progress", payload}}); break;
            case SERVER_STATE_READY:    notify_status(SERVER_MODEL_STATUS_LOADED);                           break; // wakeup from sleeping
            case SERVER_STATE_SLEEPING: notify_status(SERVER_MODEL_STATUS_SLEEPING);                         break;
            default:                                                                                         break;
        }
    });

    notify_status(SERVER_MODEL_STATUS_LOADING);

    // Stage NAS/network-mounted GGUFs (and sidecars) onto this node's local external USB4/NVMe fast cache
    // when enabled and online; transparently falls back to original path if unplugged or full.
    if (!params.model.path.empty()) {
        params.model.path = llama_fast_cache::global().stage_file(params.model.path, "model");
    }
    if (!params.mmproj.path.empty()) {
        params.mmproj.path = llama_fast_cache::global().stage_file(params.mmproj.path, "mmproj");
    }
    if (!params.speculative.draft.mparams.path.empty()) {
        params.speculative.draft.mparams.path =
                llama_fast_cache::global().stage_file(params.speculative.draft.mparams.path, "draft");
    }

    if (!ctx_server.load_model(params)) {
        notify_status(SERVER_MODEL_STATUS_UNLOADED, {{"exit_code", 1}});
        clean_up();
        ctx_http.join();
        SRV_ERR("%s", "exiting due to model loading error\n");
        return 1;
    }

    routes.update_meta(ctx_server);
    ctx_http.is_ready.store(true);

    SRV_INF("%s", "model loaded\n");

    json info = routes.get_model_info();
    json memory;
    if (const auto * ll_ctx = ctx_server.get_llama_context()) {
        memory = server_model_memory(llama_n_ctx(ll_ctx), common_memory_breakdown_rows(ll_ctx)).to_json();
    }

    {
        json data = {{"info", info}};
        if (!memory.is_null()) {
            data["memory"] = memory;
        }
        notify_status(SERVER_MODEL_STATUS_LOADED, data);
    }

    server_signal_handlers sig_handlers;
    if (opts.install_signal_handlers) {
        sig_handlers.install();
    }

    server_connect connect_proc;
    if (!server_on_listening(ctx_http, params, connect_proc)) {
        ctx_http.stop();
        ctx_http.join();
        clean_up();
        return 1;
    }

    // optionally, notify router server that this instance is ready
    std::thread monitor_thread;
    if (managed) {
        monitor_thread = role.setup(shutdown_handler);
        // the router tracks device memory from these reports
        if (!memory.is_null()) {
            info["memory"] = memory;
        }
        role.notify_to_router(server_state_to_str(SERVER_STATE_READY), info);
    }

    // this call blocks the main thread until queue_tasks.terminate() is called
    ctx_server.start_loop();

    clean_up();
    ctx_http.join();
    if (monitor_thread.joinable()) {
        monitor_thread.join();
    }

    auto * ll_ctx = ctx_server.get_llama_context();
    if (ll_ctx != nullptr) {
        common_memory_breakdown_print(ll_ctx);
    }

    return 0;
}

//
// entry points
//

static int server_run(common_params & params, int argc, char ** argv, server_role & role, const server_run_opts & opts) {
    common_models_handler models_handler;

    // -hf may name a preset repo, which makes this a router: settle that before deciding the role
    if (opts.resolve_model && !params.model.hf_repo.empty()) {
        try {
            models_handler = common_models_handler_init(params, LLAMA_EXAMPLE_SERVER);
            if (common_models_handler_is_preset_repo(models_handler)) {
                // apply the preset and start the server in router mode
                common_models_handler_apply(models_handler, params);
            }
        } catch (const std::exception & e) {
            SRV_ERR("failed to fetch model metadata: %s\n", e.what());
            return 1;
        }
    }

    const server_role_type role_type = server_role_detect(params, role);

    // only an instance loads a model; the others must not touch the GPU, so skip the
    // device enumeration for them and the CUDA primary context stays uncreated
    common_params_print_info(params, role_type == SERVER_ROLE_INSTANCE);

    if (!server_prepare_params(params, role_type)) {
        return 1;
    }

    // Configure per-node external USB4/NVMe fast cache (node-local JSON < env < CLI)
    {
        const auto fc_cfg = llama_fast_cache::resolve_initial_config(
                params.fast_cache.dir,
                params.fast_cache.max_bytes,
                params.fast_cache.auto_detect,
                params.fast_cache.dir_set,
                params.fast_cache.max_set,
                params.fast_cache.auto_set);
        llama_fast_cache::global().configure(fc_cfg);
    }

    switch (role_type) {
        case SERVER_ROLE_DOWNLOAD: return server_run_download(params, role);
        case SERVER_ROLE_MEASURE:  return server_run_measure(params, role, models_handler);
        case SERVER_ROLE_ROUTER:   return server_run_router(params, argc, argv, opts);
        case SERVER_ROLE_INSTANCE: return server_run_instance(params, role, models_handler, opts);
    }

    GGML_ABORT("invalid server role");
}

int llama_server(int argc, char ** argv) {
    server_role role;

    std::setlocale(LC_NUMERIC, "C");

#ifndef _WIN32
    // Ignore SIGPIPE so the server does not crash if a child (MCP server, tools runtime) exits while we are writing to its stdin
    signal(SIGPIPE, SIG_IGN);
#endif

    // own arguments required by this example
    common_params params;

    common_init();

    // start the stream session manager GC right after common init, before any HTTP route can
    // touch it. lifecycle is symmetric, stop_gc() runs in clean_up() before backend free
    server_stream_session_manager_start();

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        return 1;
    }

    SRV_INF("%s", "initializing ...\n");

    llama_backend_init();
    llama_numa_init(params.numa);

    const int result = server_run(params, argc, argv, role, server_run_opts{});
    common_log_flush(common_log_main());
    return result;
}

int llama_server(common_params & params, int argc, char ** argv) {
    // embedded in llama-cli: it handles the signals, and the model is resolved already
    server_run_opts opts;
    opts.install_signal_handlers = false;
    opts.resolve_model           = false;

    server_role role;
    return server_run(params, argc, argv, role, opts);
}
