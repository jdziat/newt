#pragma once

// PostgreSQL persistence layer for Llama server.
// All functions are no-ops when db is nullptr (graceful fallback to in-memory).
// Compile-gated behind LLAMA_USE_POSTGRES — without libpq, this is a stub header.

#include <string>
#include <vector>
#include <memory>
#include <functional>

#include <nlohmann/json.hpp>

#ifdef LLAMA_USE_POSTGRES
#include <libpq-fe.h>
#endif

using json = nlohmann::ordered_json;

struct server_db_ctx;

// Custom deleter for use with unique_ptr (avoids incomplete type issue)
struct server_db_deleter {
    void operator()(server_db_ctx * p) const;
};
using server_db_ptr = std::unique_ptr<server_db_ctx, server_db_deleter>;

// Lifecycle
// `owner` identifies THIS server inside a database it may share with others.
// It is stamped on every generation row this process writes and is the predicate
// the startup sweep scopes by, so it must be stable across restarts of the same
// server and distinct between servers. See server_db_owner_id.
server_db_ptr server_db_init(const std::string & connection_uri, const std::string & owner);

// THE MACHINE this process is running on, from gethostname(2).
//
// Falls back to /etc/machine-id, and returns EMPTY if neither can be read. Empty
// is a refusal, not a default: a constant fallback string would make every
// machine that hit it share one identity, which is precisely the bug below.
std::string server_db_machine_id();

// A stable, human-readable identity for one server process: "<machine>:<port>".
//
// STABLE ACROSS RESTARTS, because a restarting server must recognise the rows it
// wrote before it died -- that recognition is the whole of P1-14. DISTINCT
// BETWEEN SERVERS, because four fleet hosts share one database and each must
// reconcile only its own work (review F11). A PID would satisfy the second and
// break the first; a bare machine name would break the second for two servers on
// one box, so the port is part of it.
//
// IT TAKES NO HOSTNAME, AND THAT IS DELIBERATE (review F16). The first version
// was handed `params.hostname` -- which is the `--host` BIND ADDRESS, and deployment configs
// sets `llama_host: "0.0.0.0"` fleet-wide. Every server therefore computed
// the identical owner "0.0.0.0:8080", `owner = $2` matched everybody's rows, and
// F11's cross-host clobber reproduced exactly under the real deployed config
// while the tests passed on seeded external IPs that production never holds. The
// bind address is a property of the socket, not of the machine, and it cannot be
// passed in here at all any more.
//
// Returns EMPTY when the machine cannot be identified; the caller must then
// disable the sweep rather than sweep under an ambiguous identity.
std::string server_db_owner_id(int port);

// The same composition, with the machine name injected. FOR TESTS, so they can
// model two machines without pretending to be two machines -- and so the
// production path above has no parameter through which a bind address could
// arrive. Returns empty for an empty machine name.
std::string server_db_owner_id_from(const std::string & machine, int port);

// The owner value the F16-broken build stamped on rows: a bind address, not a
// machine. Rows carrying it are unattributable after the fix and are cleared by
// the age-gated unowned sweep. See db_generations_reconcile_stale.
#define LLAMA_LEGACY_BIND_OWNER_PREFIX "0.0.0.0:"

// How long an OWNERLESS generation row must have been in flight before the
// startup sweep will fail it. See db_generations_reconcile_stale.
static constexpr int64_t UNOWNED_GENERATION_STALE_SECONDS = 24 * 60 * 60;

// Fleet mesh (Phase 1 membership). All are no-ops on a nullptr db so callers
// on a database-less build keep single-host behaviour.
bool   db_fleet_ensure_cluster(server_db_ctx * db, const std::string & cluster_id, int64_t now);
bool   db_fleet_token_create(server_db_ctx * db, const std::string & token_hash,
                             const std::string & cluster_id, int64_t now, int64_t expires_at);
// Marks the token spent and inserts the member atomically. Returns the member
// id on success; empty when the token is unknown, expired, or already spent.
std::string db_fleet_join(server_db_ctx * db, const std::string & token_plain,
                          const std::string & cluster_id, const std::string & machine_id,
                          const std::string & boot_id, const std::string & endpoint,
                          int port, int64_t now, const json & capabilities);
bool   db_fleet_heartbeat(server_db_ctx * db, const std::string & member_id,
                          const std::string & machine_id, int64_t now, const json & capabilities);
bool   db_fleet_leave(server_db_ctx * db, const std::string & member_id, int64_t now);
// Mark members whose last heartbeat is older than stale_seconds as offline;
// returns how many rows changed.
int    db_fleet_sweep_offline(server_db_ctx * db, int64_t now, int64_t stale_seconds);
std::vector<json> db_fleet_members_list(server_db_ctx * db, const std::string & cluster_id);
json   db_fleet_member_get(server_db_ctx * db, const std::string & member_id);
void server_db_shutdown(server_db_ctx * db);
bool server_db_available(const server_db_ctx * db);

// Training jobs
void db_training_job_upsert(server_db_ctx * db, const json & job_json, const std::string & model);
void db_training_job_update_progress(server_db_ctx * db, const std::string & id,
                                     int current_epoch, int total_epochs,
                                     int current_batch, int total_batches,
                                     double train_loss, double eval_loss);
void db_training_job_update_status(server_db_ctx * db, const std::string & id,
                                   const std::string & status, int64_t finished_at,
                                   const std::string & error,
                                   const std::string & saved_path,
                                   const std::string & s3_uri,
                                   const std::string & preset_name,
                                   bool used_lora);
std::vector<json> db_training_jobs_list(server_db_ctx * db, const std::string & model = "");
json               db_training_job_get(server_db_ctx * db, const std::string & id);

// Startup recovery: mark any job of the given kind still in a non-terminal state
// ('queued'/'running') as 'failed' (a prior process died mid-training and no
// worker owns them anymore). Returns the number of rows updated.
int db_training_jobs_sweep_stale(server_db_ctx * db, const std::string & job_kind);

// Training events
void db_training_event_insert(server_db_ctx * db, const std::string & job_id,
                              const std::string & type, int64_t created_at,
                              const std::string & message,
                              int epoch, int batch, int total_batches,
                              const json & metrics);
std::vector<json> db_training_events_list(server_db_ctx * db, const std::string & job_id);

// Durable image gallery records and PNG payloads (synchronous acknowledgement).
bool db_image_record_save(server_db_ctx * db, const json & record);
json db_image_record_get(server_db_ctx * db, const std::string & id);
std::vector<json> db_image_records_list(server_db_ctx * db, int limit);
bool db_image_png_save(server_db_ctx * db, const std::string & id, int index, const std::string & bytes);
bool db_image_png_get(server_db_ctx * db, const std::string & id, int index, std::string & bytes);

// Staged video pipeline documents. The JSON document contains the pipeline
// revision, storyboard, checkpoints, segments, and workflow metadata.
bool db_video_pipeline_save(server_db_ctx * db, const std::string & id, const json & document);
json db_video_pipeline_get(server_db_ctx * db, const std::string & id);
std::vector<json> db_video_pipelines_list(server_db_ctx * db, int limit);
bool db_video_pipeline_delete(server_db_ctx * db, const std::string & id);

// Generations (images + video)
void db_generation_create(server_db_ctx * db, const std::string & id,
                          const std::string & type, const std::string & model,
                          int64_t created_at,
                          const std::string & prompt, const std::string & negative_prompt,
                          const json & params);
void db_generation_complete(server_db_ctx * db, const std::string & id,
                            int64_t completed_at,
                            const std::string & s3_key, const std::string & s3_uri,
                            int64_t file_size, const std::string & format,
                            int frame_count, int fps);
void db_generation_fail(server_db_ctx * db, const std::string & id, const std::string & error);
std::vector<json> db_generations_list(server_db_ctx * db, const std::string & type,
                                      int limit = 50, int offset = 0);

// Remove one generation row of `type` (video rows carry no artifact bytes on
// the server: the mp4 lives in the browser that rendered it, so the row is the
// whole record). Returns false when no such row existed.
bool db_generation_delete(server_db_ctx * db, const std::string & id, const std::string & type);
// Remove every row of `type`; returns how many.
int  db_generations_delete_all(server_db_ctx * db, const std::string & type);

// Fail every generation this process finds still in flight, and return how many.
//
// P1-14. A generation row is INSERTed with the schema default status 'pending'
// and only ever leaves that state through db_generation_complete or
// db_generation_fail -- both of which run in the request handler, after the
// render. A process that dies during a render (the GGML_ASSERT -> abort() that
// Phase 1 closed, an OOM kill, a power cut, an operator's kill -9) therefore
// leaves the row 'pending' with nothing left alive to finish it, and it stays
// that way forever. /v1/{images,videos}/history reads those rows, so every
// crash permanently poisons the Library with a generation that claims to still
// be running.
//
// SCOPED TO THE ROWS THIS SERVER WROTE. Review F11: this used to sweep the whole
// table, and all four fleet hosts share one database -- so a rolling deploy,
// restarting them in sequence, would have marked every render live on the other
// three as failed, with a fabricated cause, in the one store meant to be
// authoritative. The predicate is `owner = <this server>`, stamped at INSERT.
//
// CALL THIS AT STARTUP AND ONLY AT STARTUP. Its correctness rests on the single
// fact that no generation can be in flight in a process that has not finished
// booting -- which is true of THIS process and of no other, hence the scope.
// Called at any other moment it would fail live work.
//
// Rows with NO owner -- written before the column existed -- are swept only once
// they are older than UNOWNED_GENERATION_STALE_SECONDS, because on a fleet
// mid-upgrade an un-upgraded host is still writing owner-less rows for renders
// that are running right now. Returns the count of OWNED rows failed, and writes
// the count of unowned ones to `unowned_swept` when it is non-null, so the two
// can be reported apart -- they carry different confidence.
//
// `now_unix` is passed in rather than read here so a test can place the age gate
// on either side of a row without waiting a day.
//
// SYNCHRONOUS, unlike the other writers here, which enqueue onto the background
// writer. The sweep must be complete before the first request can be served, or
// a /history issued in that window still returns the poisoned rows.
int db_generations_reconcile_stale(server_db_ctx * db, const std::string & reason,
                                   int64_t now_unix, int * unowned_swept = nullptr);

// Chat conversations
std::string       db_conversation_create(server_db_ctx * db, const std::string & id,
                                         const std::string & name, const std::string & model,
                                         int64_t created_at);
void              db_conversation_update(server_db_ctx * db, const std::string & id,
                                         const std::string & name, const std::string & curr_node,
                                         int64_t updated_at);
void              db_conversation_delete(server_db_ctx * db, const std::string & id);
std::vector<json> db_conversations_list(server_db_ctx * db, int limit = 50, int offset = 0);
json              db_conversation_get(server_db_ctx * db, const std::string & id);

// Chat messages
void db_message_create(server_db_ctx * db,
                       const std::string & id, const std::string & conversation_id,
                       const std::string & parent_id, const std::string & role,
                       const std::string & content, const std::string & thinking,
                       const json & tool_calls, int64_t created_at,
                       const std::vector<std::string> & children);

// Collections (Chronos-2)
std::string       db_collection_create(server_db_ctx * db, const std::string & id,
                                        const std::string & name, const std::string & base_model,
                                        int64_t created_at);
json              db_collection_get   (server_db_ctx * db, const std::string & id);       // {} if absent
std::vector<json> db_collections_list (server_db_ctx * db);
void              db_collection_delete(server_db_ctx * db, const std::string & id);       // cascades

void              db_dataset_create(server_db_ctx * db, const std::string & id,
                                    const std::string & collection_id,
                                    const std::string & s3_uri, int n_series, int64_t n_points,
                                    const json & stats, int64_t created_at);
std::vector<json> db_datasets_list(server_db_ctx * db, const std::string & collection_id);
json              db_dataset_get   (server_db_ctx * db, const std::string & id); // {} if absent

// Synchronous INSERT — returns true on success so callers can register-then-serve
// without a race (the row is visible to db_chronos_model_latest on the next call).
bool db_chronos_model_create(server_db_ctx * db, const std::string & id,
                              const std::string & collection_id,
                              const std::string & training_job_id, const std::string & s3_uri,
                              const std::string & base_model, const std::string & status,
                              int64_t created_at);
json db_chronos_model_latest(server_db_ctx * db, const std::string & collection_id); // {} if none

// Chronos training-job upsert — sets collection_id and job_kind='chronos'.
// Existing LLM callers continue to use db_training_job_upsert unchanged.
void db_training_job_create_chronos(server_db_ctx * db, const std::string & id,
                                    const std::string & collection_id,
                                    const std::string & model,
                                    const std::string & status,
                                    int64_t created_at,
                                    const json & config);
