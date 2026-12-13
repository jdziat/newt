#include "server-db.h"

#ifndef _WIN32
#include <unistd.h>
#endif
#include "log.h"

#include <mutex>
#include <condition_variable>
#include <chrono>
#include <queue>
#include <thread>
#include <functional>
#include <cstring>
#include <ctime>

#ifdef LLAMA_USE_POSTGRES

// ============================================================================
// Connection pool
// ============================================================================

struct pg_pool {
    std::vector<PGconn *> conns;
    std::mutex mtx;
    std::condition_variable cv;
    std::vector<bool> in_use;

    bool init(const std::string & uri, int pool_size = 4) {
        conns.resize(pool_size, nullptr);
        in_use.resize(pool_size, false);
        for (int i = 0; i < pool_size; i++) {
            conns[i] = PQconnectdb(uri.c_str());
            if (PQstatus(conns[i]) != CONNECTION_OK) {
                LOG_ERR("db: connection %d failed: %s\n", i, PQerrorMessage(conns[i]));
                return false;
            }
        }
        return true;
    }

    PGconn * acquire() {
        std::unique_lock<std::mutex> lock(mtx);
        // Never wait indefinitely: a pool whose connections have died (or a
        // pool that was never initialized) must fail fast so background
        // workers cannot wedge themselves — and everything sharing a mutex
        // with them — inside a DB call.
        const bool ready = cv.wait_for(lock, std::chrono::seconds(5), [this]() {
            for (size_t i = 0; i < in_use.size(); i++) {
                if (!in_use[i]) return true;
            }
            return false;
        });
        if (!ready) return nullptr;
        for (size_t i = 0; i < in_use.size(); i++) {
            if (!in_use[i]) {
                in_use[i] = true;
                // A dead connection is handed back as null instead of running
                // a blocking PQreset(): reconnecting synchronously can hang
                // for the full TCP timeout while the caller holds locks.
                if (PQstatus(conns[i]) != CONNECTION_OK) {
                    LOG_ERR("db: pooled connection %zu is down; failing fast\n", i);
                    return nullptr;
                }
                return conns[i];
            }
        }
        return nullptr; // unreachable
    }

    void release(PGconn * conn) {
        std::lock_guard<std::mutex> lock(mtx);
        for (size_t i = 0; i < conns.size(); i++) {
            if (conns[i] == conn) {
                in_use[i] = false;
                cv.notify_one();
                return;
            }
        }
    }

    void shutdown() {
        std::lock_guard<std::mutex> lock(mtx);
        for (auto * c : conns) {
            if (c) PQfinish(c);
        }
        conns.clear();
        in_use.clear();
    }
};

// RAII connection handle
struct pg_conn_guard {
    pg_pool & pool;
    PGconn  * conn;
    pg_conn_guard(pg_pool & p) : pool(p), conn(p.acquire()) {}
    ~pg_conn_guard() { if (conn) pool.release(conn); }
    explicit operator bool() const { return conn != nullptr; }
    operator PGconn *() const { return conn; }
};

// ============================================================================
// Async write queue
// ============================================================================

struct async_writer {
    std::thread              thread;
    std::queue<std::function<void()>> queue;
    std::mutex               mtx;
    std::condition_variable  cv;
    bool                     done = false;

    void start() {
        thread = std::thread([this]() {
            while (true) {
                std::function<void()> task;
                {
                    std::unique_lock<std::mutex> lock(mtx);
                    cv.wait(lock, [this]() { return !queue.empty() || done; });
                    if (done && queue.empty()) return;
                    task = std::move(queue.front());
                    queue.pop();
                }
                task();
            }
        });
    }

    void enqueue(std::function<void()> && fn) {
        {
            std::lock_guard<std::mutex> lock(mtx);
            queue.push(std::move(fn));
        }
        cv.notify_one();
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mtx);
            done = true;
        }
        cv.notify_all();
        if (thread.joinable()) thread.join();
    }
};

// ============================================================================
// DB context
// ============================================================================

struct server_db_ctx {
    pg_pool      pool;
    async_writer writer;
    // THIS SERVER'S IDENTITY IN A SHARED DATABASE. Stamped on every generation
    // row this process writes, and the predicate the startup sweep scopes by.
    // See db_generations_reconcile_stale for why an unscoped sweep is unsafe.
    std::string  owner;
};

// ============================================================================
// Helpers
// ============================================================================

static void exec_simple(PGconn * conn, const char * sql) {
    if (!conn) {
        LOG_ERR("db: no connection available; skipping statement\n");
        return;
    }
    PGresult * res = PQexec(conn, sql);
    if (PQresultStatus(res) != PGRES_COMMAND_OK) {
        LOG_ERR("db: SQL error: %s\n%s\n", PQerrorMessage(conn), sql);
    }
    PQclear(res);
}

// Execute parameterized query, return result (caller must PQclear)
static PGresult * exec_params(PGconn * conn, const char * sql,
                              const std::vector<std::string> & params) {
    if (!conn) {
        LOG_ERR("db: no connection available; skipping query\n");
        return nullptr;
    }
    std::vector<const char *> values;
    values.reserve(params.size());
    for (auto & p : params) {
        values.push_back(p.c_str());
    }
    return PQexecParams(conn, sql, (int)params.size(), nullptr,
                        values.data(), nullptr, nullptr, 0);
}

static void exec_params_noret(PGconn * conn, const char * sql,
                               const std::vector<std::string> & params) {
    PGresult * res = exec_params(conn, sql, params);
    ExecStatusType st = PQresultStatus(res);
    if (st != PGRES_COMMAND_OK && st != PGRES_TUPLES_OK) {
        LOG_ERR("db: query failed: %s\n%s\n", PQerrorMessage(conn), sql);
    }
    PQclear(res);
}

// Safe field getter — returns empty string for NULL
static std::string pg_get(PGresult * res, int row, int col) {
    if (PQgetisnull(res, row, col)) return "";
    return PQgetvalue(res, row, col);
}

// ============================================================================
// Migration
// ============================================================================

static void db_migrate(PGconn * conn) {
    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS training_jobs (
            id              TEXT PRIMARY KEY,
            model           TEXT NOT NULL,
            status          TEXT NOT NULL DEFAULT 'pending',
            created_at      BIGINT NOT NULL,
            started_at      BIGINT,
            finished_at     BIGINT,
            config          JSONB NOT NULL DEFAULT '{}',
            current_epoch   INT DEFAULT 0,
            total_epochs    INT DEFAULT 0,
            current_batch   INT DEFAULT 0,
            total_batches   INT DEFAULT 0,
            train_loss      DOUBLE PRECISION,
            eval_loss       DOUBLE PRECISION,
            error           TEXT,
            saved_path      TEXT,
            s3_uri          TEXT,
            preset_name     TEXT,
            used_lora       BOOLEAN DEFAULT false
        )
    )SQL");

    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS training_events (
            id              SERIAL PRIMARY KEY,
            job_id          TEXT NOT NULL REFERENCES training_jobs(id) ON DELETE CASCADE,
            type            TEXT NOT NULL,
            created_at      BIGINT NOT NULL,
            message         TEXT,
            epoch           INT,
            batch           INT,
            total_batches   INT,
            metrics         JSONB
        )
    )SQL");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_training_events_job ON training_events(job_id)");

    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS generations (
            id              TEXT PRIMARY KEY,
            type            TEXT NOT NULL,
            model           TEXT NOT NULL,
            status          TEXT NOT NULL DEFAULT 'pending',
            created_at      BIGINT NOT NULL,
            completed_at    BIGINT,
            prompt          TEXT,
            negative_prompt TEXT,
            params          JSONB NOT NULL DEFAULT '{}',
            s3_key          TEXT,
            s3_uri          TEXT,
            file_size       BIGINT,
            format          TEXT,
            frame_count     INT,
            fps             INT,
            error           TEXT,
            -- WHICH SERVER WROTE THIS ROW. See db_generations_reconcile_stale.
            --
            -- Review F11: the whole fleet shares ONE database, so a startup
            -- sweep with no owner predicate marks every other host's live
            -- render as interrupted. Without this column there is nothing to
            -- scope by. Nullable, because rows written before it existed have
            -- no owner and must be handled deliberately rather than claimed.
            owner           TEXT
        )
    )SQL");
    // The same column for a database created before it existed. `IF NOT EXISTS`
    // makes this idempotent, so it is safe on every boot.
    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS image_gallery_records (
            id TEXT PRIMARY KEY,
            record JSONB NOT NULL
        )
    )SQL");
    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS video_pipelines (
            id TEXT PRIMARY KEY,
            document JSONB NOT NULL,
            updated_at BIGINT NOT NULL
        )
    )SQL");
    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS image_gallery_pngs (
            generation_id TEXT NOT NULL REFERENCES image_gallery_records(id) ON DELETE CASCADE,
            image_index INTEGER NOT NULL CHECK (image_index >= 0 AND image_index < 10),
            png BYTEA NOT NULL,
            PRIMARY KEY (generation_id, image_index)
        )
    )SQL");
    exec_simple(conn, "ALTER TABLE generations ADD COLUMN IF NOT EXISTS owner TEXT");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_generations_type ON generations(type)");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_generations_created ON generations(created_at DESC)");
    // The sweep's predicate, and the Library's own owner filters.
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_generations_owner_status ON generations(owner, status)");

    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS chat_conversations (
            id              TEXT PRIMARY KEY,
            name            TEXT,
            model           TEXT,
            created_at      BIGINT NOT NULL,
            updated_at      BIGINT NOT NULL,
            curr_node       TEXT
        )
    )SQL");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_conversations_updated ON chat_conversations(updated_at DESC)");

    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS chat_messages (
            id              TEXT PRIMARY KEY,
            conversation_id TEXT NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,
            parent_id       TEXT,
            role            TEXT NOT NULL,
            content         TEXT,
            thinking        TEXT,
            tool_calls      JSONB,
            created_at      BIGINT NOT NULL,
            children        TEXT[]
        )
    )SQL");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_messages_conv ON chat_messages(conversation_id)");

    // Chronos-2: collections, datasets, chronos_models
    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS collections (
            id          TEXT PRIMARY KEY,
            name        TEXT NOT NULL,
            base_model  TEXT,
            owner       TEXT,
            created_at  BIGINT NOT NULL,
            updated_at  BIGINT NOT NULL
        )
    )SQL");

    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS datasets (
            id            TEXT PRIMARY KEY,
            collection_id TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
            s3_uri        TEXT NOT NULL,
            format        TEXT NOT NULL DEFAULT 'jsonl',
            n_series      INT  NOT NULL,
            n_points      BIGINT NOT NULL,
            stats         JSONB,
            created_at    BIGINT NOT NULL
        )
    )SQL");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_datasets_collection ON datasets(collection_id)");

    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS chronos_models (
            id              TEXT PRIMARY KEY,
            collection_id   TEXT NOT NULL REFERENCES collections(id) ON DELETE CASCADE,
            training_job_id TEXT,
            s3_uri          TEXT NOT NULL,
            base_model      TEXT,
            status          TEXT NOT NULL,
            created_at      BIGINT NOT NULL
        )
    )SQL");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_chronos_models_collection ON chronos_models(collection_id)");

    // Fleet mesh, Phase 1: membership. Additive versioned schema -- every
    // statement is IF NOT EXISTS / ADD COLUMN IF NOT EXISTS, so an older
    // server sharing this database simply ignores the tables it does not know.
    // fleet_members carries one row per machine+boot pair that holds a grant;
    // the unique index on (machine_id, boot_id) enforces the plan's invariant
    // that one identity cannot hold two active memberships.
    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS fleet_clusters (
            id          TEXT PRIMARY KEY,
            created_at  BIGINT NOT NULL
        )
    )SQL");
    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS fleet_members (
            id           TEXT PRIMARY KEY,
            cluster_id   TEXT NOT NULL REFERENCES fleet_clusters(id) ON DELETE CASCADE,
            machine_id   TEXT NOT NULL,
            boot_id      TEXT NOT NULL DEFAULT '',
            endpoint     TEXT NOT NULL,
            port         INT  NOT NULL DEFAULT 0,
            state        TEXT NOT NULL DEFAULT 'active',
            capabilities JSONB,
            joined_at    BIGINT NOT NULL,
            last_seen_at BIGINT NOT NULL DEFAULT 0
        )
    )SQL");
    exec_simple(conn, "CREATE UNIQUE INDEX IF NOT EXISTS idx_fleet_members_machine_boot ON fleet_members(machine_id, boot_id)");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_fleet_members_cluster ON fleet_members(cluster_id)");
    exec_simple(conn, R"SQL(
        CREATE TABLE IF NOT EXISTS fleet_adoption_tokens (
            token_hash  TEXT PRIMARY KEY,
            cluster_id  TEXT NOT NULL REFERENCES fleet_clusters(id) ON DELETE CASCADE,
            created_at  BIGINT NOT NULL,
            expires_at  BIGINT NOT NULL,
            used_at     BIGINT,
            used_by     TEXT
        )
    )SQL");
    exec_simple(conn, "CREATE INDEX IF NOT EXISTS idx_fleet_tokens_cluster ON fleet_adoption_tokens(cluster_id)");

    // Forward-compat columns on training_jobs (Phase 3)
    exec_simple(conn, "ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS collection_id TEXT");
    // Add job_kind if absent; two-step to be safe on existing DBs that had it without NOT NULL.
    exec_simple(conn, "ALTER TABLE training_jobs ADD COLUMN IF NOT EXISTS job_kind TEXT NOT NULL DEFAULT 'llm'");
    exec_simple(conn, "ALTER TABLE training_jobs ALTER COLUMN job_kind SET DEFAULT 'llm'");
    exec_simple(conn, "UPDATE training_jobs SET job_kind = 'llm' WHERE job_kind IS NULL");
    exec_simple(conn, "ALTER TABLE training_jobs ALTER COLUMN job_kind SET NOT NULL");

    LOG_INF("db: migration complete\n");
}

// ============================================================================
// Lifecycle
// ============================================================================

void server_db_deleter::operator()(server_db_ctx * p) const {
    delete p;
}

std::string server_db_machine_id() {
    // gethostname(2) first: it is what an operator sees in `hostname`, what the
    // fleet's inventory keys on (gpu-node-a, worker-001/002/003), and it is
    // stable across restarts and reboots.
#ifdef _WIN32
    if (const char * cn = std::getenv("COMPUTERNAME")) {
        std::string h(cn);
        if (!h.empty() && h != "localhost") {
            return h;
        }
    }
#else
    char host[256];
    if (gethostname(host, sizeof(host)) == 0) {
        host[sizeof(host) - 1] = '\0';
        std::string h(host);
        if (!h.empty() && h != "localhost") {
            return h;
        }
    }
#endif

    // A container or a stripped image may have no useful hostname. /etc/machine-id
    // is stable across reboots and unique per installation, which is exactly the
    // property needed here even though it is not human-readable.
    if (FILE * f = fopen("/etc/machine-id", "rb")) {
        char buf[64] = {0};
        const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        std::string id(buf, n);
        while (!id.empty() && (id.back() == '\n' || id.back() == '\r' || id.back() == ' ')) {
            id.pop_back();
        }
        if (!id.empty()) {
            return "machine-" + id;
        }
    }

    // EMPTY, NOT A CONSTANT. Returning something like "unknown-host" would give
    // every unidentifiable machine the same identity -- which is the F16 defect
    // rebuilt by hand. The caller disables the sweep instead.
    return std::string();
}

std::string server_db_owner_id_from(const std::string & machine, int port) {
    if (machine.empty()) {
        return std::string();
    }
    return machine + ":" + std::to_string(port);
}

std::string server_db_owner_id(int port) {
    return server_db_owner_id_from(server_db_machine_id(), port);
}

server_db_ptr server_db_init(const std::string & connection_uri, const std::string & owner) {
    auto db = server_db_ptr(new server_db_ctx());
    db->owner = owner;
    if (!db->pool.init(connection_uri)) {
        LOG_ERR("db: failed to initialize connection pool\n");
        return nullptr;
    }

    // Run migration on first connection
    {
        pg_conn_guard conn(db->pool);
        db_migrate(conn);
    }

    db->writer.start();
    LOG_INF("db: connected to PostgreSQL (pool_size=4), owner='%s'\n", db->owner.c_str());
    return db;
}

void server_db_shutdown(server_db_ctx * db) {
    if (!db) return;
    db->writer.stop();
    db->pool.shutdown();
    LOG_INF("db: shutdown complete\n");
}

bool server_db_available(const server_db_ctx * db) {
    return db != nullptr;
}

// fleet impl placeholder
// ============================================================================
// Fleet mesh (Phase 1 membership)
// ============================================================================

static std::string db_fleet_token_hash(const std::string & token) {
    // FNV-1a. Not cryptographic, but the token itself is a 128-bit random
    // value -- the hash is a lookup key, not the secret. This avoids pulling
    // OpenSSL into the DB layer for one hashing call.
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : token) { h ^= c; h *= 0x100000001b3ull; }
    char hex[17];
    snprintf(hex, sizeof(hex), "%016llx", (unsigned long long) h);
    return std::string(hex, 16);
}

bool db_fleet_ensure_cluster(server_db_ctx * db, const std::string & cluster_id, int64_t now) {
    if (!db || cluster_id.empty()) return false;
    std::string cid = cluster_id, ca = std::to_string(now);
    db->writer.enqueue([db, cid, ca]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn,
            "INSERT INTO fleet_clusters (id, created_at) VALUES ($1, $2::bigint) ON CONFLICT (id) DO NOTHING",
            {cid, ca});
    });
    return true;
}

bool db_fleet_token_create(server_db_ctx * db, const std::string & token_hash,
                           const std::string & cluster_id, int64_t now, int64_t expires_at) {
    if (!db || token_hash.empty()) return false;
    std::string th = token_hash, cid = cluster_id;
    std::string c = std::to_string(now), e = std::to_string(expires_at);
    db->writer.enqueue([db, th, cid, c, e]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            INSERT INTO fleet_adoption_tokens (token_hash, cluster_id, created_at, expires_at)
            VALUES ($1, $2, $3::bigint, $4::bigint)
        )SQL", {th, cid, c, e});
    });
    return true;
}

std::string db_fleet_join(server_db_ctx * db, const std::string & token_plain,
                          const std::string & cluster_id, const std::string & machine_id,
                          const std::string & boot_id, const std::string & endpoint,
                          int port, int64_t now, const json & capabilities) {
    if (!db || token_plain.empty() || cluster_id.empty() || machine_id.empty()) return {};
    const std::string th = db_fleet_token_hash(token_plain);
    const std::string mid = machine_id + ":" + boot_id;
    std::string cid = cluster_id, midc = mid, mach = machine_id, boot = boot_id, ep = endpoint;
    std::string nows = std::to_string(now), port_s = std::to_string(port);
    std::string caps = capabilities.is_null() ? "{}" : capabilities.dump();

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn, "BEGIN", {});
    PQclear(res);
    res = exec_params(conn, R"SQL(
        UPDATE fleet_adoption_tokens
        SET used_at = $2::bigint, used_by = $3
        WHERE token_hash = $1 AND used_at IS NULL AND expires_at > $2::bigint AND cluster_id = $4
        RETURNING token_hash
    )SQL", {th, nows, midc, cid});
    if (PQresultStatus(res) != PGRES_TUPLES_OK || PQntuples(res) != 1) {
        PQclear(res);
        res = exec_params(conn, "ROLLBACK", {});
        PQclear(res);
        return {};
    }
    PQclear(res);
    res = exec_params(conn, R"SQL(
        INSERT INTO fleet_members
            (id, cluster_id, machine_id, boot_id, endpoint, port, state, capabilities, joined_at, last_seen_at)
        VALUES ($1, $2, $3, $4, $5, $6::int, 'active', $7::jsonb, $8::bigint, $8::bigint)
        ON CONFLICT (id) DO UPDATE SET
            endpoint = EXCLUDED.endpoint,
            port = EXCLUDED.port,
            state = 'active',
            capabilities = EXCLUDED.capabilities,
            last_seen_at = EXCLUDED.last_seen_at
    )SQL", {midc, cid, mach, boot, ep, port_s, caps, nows});
    const bool ok = PQresultStatus(res) == PGRES_COMMAND_OK;
    PQclear(res);
    res = exec_params(conn, ok ? "COMMIT" : "ROLLBACK", {});
    PQclear(res);
    return ok ? mid : std::string();
}

bool db_fleet_heartbeat(server_db_ctx * db, const std::string & member_id,
                        const std::string & machine_id, int64_t now, const json & capabilities) {
    if (!db || member_id.empty()) return false;
    std::string mid = member_id, mach = machine_id;
    std::string nows = std::to_string(now);
    std::string caps = capabilities.is_null() ? "{}" : capabilities.dump();
    db->writer.enqueue([db, mid, mach, nows, caps]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            UPDATE fleet_members SET
                last_seen_at = $2::bigint,
                state = CASE WHEN state = 'draining' THEN state ELSE 'active' END,
                capabilities = $3::jsonb
            WHERE id = $1 AND machine_id = $4
        )SQL", {mid, nows, caps, mach});
    });
    return true;
}

bool db_fleet_leave(server_db_ctx * db, const std::string & member_id, int64_t now) {
    if (!db || member_id.empty()) return false;
    std::string mid = member_id, nows = std::to_string(now);
    db->writer.enqueue([db, mid, nows]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn,
            "UPDATE fleet_members SET state = 'left', last_seen_at = $2::bigint WHERE id = $1",
            {mid, nows});
    });
    return true;
}

int db_fleet_sweep_offline(server_db_ctx * db, int64_t now, int64_t stale_seconds) {
    if (!db) return 0;
    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn, R"SQL(
        UPDATE fleet_members SET state = 'offline'
        WHERE state = 'active' AND last_seen_at + $2::bigint < $1::bigint
        RETURNING id
    )SQL", {std::to_string(now), std::to_string(stale_seconds)});
    int n = 0;
    if (PQresultStatus(res) == PGRES_TUPLES_OK) n = PQntuples(res);
    PQclear(res);
    return n;
}
// ============================================================================
// Training jobs
// ============================================================================

void db_training_job_upsert(server_db_ctx * db, const json & job_json, const std::string & model) {
    if (!db) return;
    // Capture values for async
    std::string id         = job_json.value("id", "");
    std::string status     = job_json.value("status", "pending");
    std::string created_s  = std::to_string(job_json.value("created_at", (int64_t)0));
    std::string config_str = job_json.contains("hyperparameters") ? job_json["hyperparameters"].dump() : "{}";
    std::string model_copy = model;

    db->writer.enqueue([db, id, model_copy, status, created_s, config_str]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            INSERT INTO training_jobs (id, model, status, created_at, config)
            VALUES ($1, $2, $3, $4::bigint, $5::jsonb)
            ON CONFLICT (id) DO UPDATE SET
                status = EXCLUDED.status,
                config = EXCLUDED.config
        )SQL", {id, model_copy, status, created_s, config_str});
    });
}

void db_training_job_create_chronos(server_db_ctx * db, const std::string & id,
                                    const std::string & collection_id,
                                    const std::string & model,
                                    const std::string & status,
                                    int64_t created_at,
                                    const json & config) {
    if (!db) return;
    std::string id_c   = id;
    std::string coll   = collection_id;
    std::string mod    = model;
    std::string st     = status;
    std::string ca     = std::to_string(created_at);
    std::string cfg    = config.is_null() ? "{}" : config.dump();

    // Async is fine for the training-job row; the important sync constraint
    // is db_chronos_model_create (the GGUF registration), not the job metadata.
    db->writer.enqueue([db, id_c, coll, mod, st, ca, cfg]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            INSERT INTO training_jobs (id, model, status, created_at, config, collection_id, job_kind)
            VALUES ($1, $2, $3, $4::bigint, $5::jsonb, $6, 'chronos')
            ON CONFLICT (id) DO UPDATE SET
                status        = EXCLUDED.status,
                config        = EXCLUDED.config,
                collection_id = EXCLUDED.collection_id,
                job_kind      = 'chronos'
        )SQL", {id_c, mod, st, ca, cfg, coll});
    });
}

void db_training_job_update_progress(server_db_ctx * db, const std::string & id,
                                     int current_epoch, int total_epochs,
                                     int current_batch, int total_batches,
                                     double train_loss, double eval_loss) {
    if (!db) return;
    std::string id_copy = id;
    std::string ce = std::to_string(current_epoch);
    std::string te = std::to_string(total_epochs);
    std::string cb = std::to_string(current_batch);
    std::string tb = std::to_string(total_batches);
    std::string tl = std::to_string(train_loss);
    std::string el = std::to_string(eval_loss);

    db->writer.enqueue([db, id_copy, ce, te, cb, tb, tl, el]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            UPDATE training_jobs SET
                current_epoch = $2::int, total_epochs = $3::int,
                current_batch = $4::int, total_batches = $5::int,
                train_loss = $6::double precision, eval_loss = $7::double precision,
                status = 'running'
            WHERE id = $1
        )SQL", {id_copy, ce, te, cb, tb, tl, el});
    });
}

void db_training_job_update_status(server_db_ctx * db, const std::string & id,
                                   const std::string & status, int64_t finished_at,
                                   const std::string & error,
                                   const std::string & saved_path,
                                   const std::string & s3_uri,
                                   const std::string & preset_name,
                                   bool used_lora) {
    if (!db) return;
    std::string id_copy     = id;
    std::string status_copy = status;
    std::string fa          = std::to_string(finished_at);
    std::string err_copy    = error;
    std::string sp          = saved_path;
    std::string s3          = s3_uri;
    std::string pn          = preset_name;
    std::string ul          = used_lora ? "true" : "false";

    db->writer.enqueue([db, id_copy, status_copy, fa, err_copy, sp, s3, pn, ul]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            UPDATE training_jobs SET
                status = $2, finished_at = $3::bigint,
                error = $4, saved_path = $5, s3_uri = $6,
                preset_name = $7, used_lora = $8::boolean
            WHERE id = $1
        )SQL", {id_copy, status_copy, fa, err_copy, sp, s3, pn, ul});
    });
}

std::vector<json> db_training_jobs_list(server_db_ctx * db, const std::string & model) {
    std::vector<json> result;
    if (!db) return result;

    pg_conn_guard conn(db->pool);
    PGresult * res;
    if (model.empty()) {
        res = exec_params(conn, "SELECT * FROM training_jobs ORDER BY created_at DESC", {});
    } else {
        res = exec_params(conn, "SELECT * FROM training_jobs WHERE model = $1 ORDER BY created_at DESC", {model});
    }

    if (PQresultStatus(res) != PGRES_TUPLES_OK) {
        LOG_ERR("db: training_jobs_list failed: %s\n", PQerrorMessage(conn));
        PQclear(res);
        return result;
    }

    int nrows = PQntuples(res);
    int ncols = PQnfields(res);

    for (int r = 0; r < nrows; r++) {
        json j;
        for (int c = 0; c < ncols; c++) {
            std::string col = PQfname(res, c);
            if (PQgetisnull(res, r, c)) {
                j[col] = nullptr;
                continue;
            }
            std::string val = PQgetvalue(res, r, c);
            // Parse typed columns
            if (col == "config" || col == "metrics") {
                try { j[col] = json::parse(val); } catch (...) { j[col] = val; }
            } else if (col == "created_at" || col == "started_at" || col == "finished_at" ||
                       col == "file_size") {
                try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
            } else if (col == "current_epoch" || col == "total_epochs" ||
                       col == "current_batch" || col == "total_batches") {
                try { j[col] = std::stoi(val); } catch (...) { j[col] = val; }
            } else if (col == "train_loss" || col == "eval_loss") {
                try { j[col] = std::stod(val); } catch (...) { j[col] = val; }
            } else if (col == "used_lora") {
                j[col] = (val == "t" || val == "true");
            } else {
                j[col] = val;
            }
        }
        j["object"] = "fine_tuning.job";
        result.push_back(std::move(j));
    }

    PQclear(res);
    return result;
}

json db_training_job_get(server_db_ctx * db, const std::string & id) {
    if (!db) return nullptr;

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn, "SELECT * FROM training_jobs WHERE id = $1", {id});

    if (PQresultStatus(res) != PGRES_TUPLES_OK || PQntuples(res) == 0) {
        PQclear(res);
        return nullptr;
    }

    json j;
    int ncols = PQnfields(res);
    for (int c = 0; c < ncols; c++) {
        std::string col = PQfname(res, c);
        if (PQgetisnull(res, 0, c)) {
            j[col] = nullptr;
            continue;
        }
        std::string val = PQgetvalue(res, 0, c);
        if (col == "config") {
            try { j[col] = json::parse(val); } catch (...) { j[col] = val; }
        } else if (col == "created_at" || col == "started_at" || col == "finished_at") {
            try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
        } else if (col == "current_epoch" || col == "total_epochs" ||
                   col == "current_batch" || col == "total_batches") {
            try { j[col] = std::stoi(val); } catch (...) { j[col] = val; }
        } else if (col == "train_loss" || col == "eval_loss") {
            try { j[col] = std::stod(val); } catch (...) { j[col] = val; }
        } else if (col == "used_lora") {
            j[col] = (val == "t" || val == "true");
        } else {
            j[col] = val;
        }
    }
    j["object"] = "fine_tuning.job";

    PQclear(res);
    return j;
}

int db_training_jobs_sweep_stale(server_db_ctx * db, const std::string & job_kind) {
    if (!db) return 0;

    // Synchronous (startup path, before any worker runs): mark jobs of this kind
    // still 'queued'/'running' as 'failed'. No worker owns them after a restart.
    pg_conn_guard conn(db->pool);
    const std::string finished_at = std::to_string((int64_t) std::time(nullptr));
    PGresult * res = exec_params(conn, R"SQL(
        UPDATE training_jobs SET
            status      = 'failed',
            error       = 'server restarted during training',
            finished_at = $2::bigint
        WHERE job_kind = $1 AND status IN ('queued', 'running')
    )SQL", {job_kind, finished_at});

    int n = 0;
    if (PQresultStatus(res) == PGRES_COMMAND_OK) {
        const char * tuples = PQcmdTuples(res);
        if (tuples && *tuples) { try { n = std::stoi(tuples); } catch (...) { n = 0; } }
    } else {
        LOG_ERR("db: training_jobs_sweep_stale failed: %s\n", PQerrorMessage(conn));
    }
    PQclear(res);
    return n;
}

// ============================================================================
// Training events
// ============================================================================

void db_training_event_insert(server_db_ctx * db, const std::string & job_id,
                              const std::string & type, int64_t created_at,
                              const std::string & message,
                              int epoch, int batch, int total_batches,
                              const json & metrics) {
    if (!db) return;
    std::string jid   = job_id;
    std::string tp    = type;
    std::string ca    = std::to_string(created_at);
    std::string msg   = message;
    std::string ep    = std::to_string(epoch);
    std::string ba    = std::to_string(batch);
    std::string tb    = std::to_string(total_batches);
    std::string met   = metrics.dump();

    db->writer.enqueue([db, jid, tp, ca, msg, ep, ba, tb, met]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            INSERT INTO training_events (job_id, type, created_at, message, epoch, batch, total_batches, metrics)
            VALUES ($1, $2, $3::bigint, $4, $5::int, $6::int, $7::int, $8::jsonb)
        )SQL", {jid, tp, ca, msg, ep, ba, tb, met});
    });
}

std::vector<json> db_training_events_list(server_db_ctx * db, const std::string & job_id) {
    std::vector<json> result;
    if (!db) return result;

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn,
        "SELECT * FROM training_events WHERE job_id = $1 ORDER BY id ASC", {job_id});

    if (PQresultStatus(res) != PGRES_TUPLES_OK) {
        PQclear(res);
        return result;
    }

    int nrows = PQntuples(res);
    int ncols = PQnfields(res);
    for (int r = 0; r < nrows; r++) {
        json j;
        for (int c = 0; c < ncols; c++) {
            std::string col = PQfname(res, c);
            if (PQgetisnull(res, r, c)) { j[col] = nullptr; continue; }
            std::string val = PQgetvalue(res, r, c);
            if (col == "metrics") {
                try { j[col] = json::parse(val); } catch (...) { j[col] = val; }
            } else if (col == "created_at") {
                try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
            } else if (col == "id" || col == "epoch" || col == "batch" || col == "total_batches") {
                try { j[col] = std::stoi(val); } catch (...) { j[col] = val; }
            } else {
                j[col] = val;
            }
        }
        result.push_back(std::move(j));
    }

    PQclear(res);
    return result;
}

// ============================================================================
// Generations
// ============================================================================

void db_generation_create(server_db_ctx * db, const std::string & id,
                          const std::string & type, const std::string & model,
                          int64_t created_at,
                          const std::string & prompt, const std::string & negative_prompt,
                          const json & params) {
    if (!db) return;
    std::string id_c = id, type_c = type, model_c = model;
    std::string ca = std::to_string(created_at);
    std::string prompt_c = prompt, neg_c = negative_prompt;
    std::string params_s = params.dump();
    // Stamped at INSERT, which is the only moment the row's author is known for
    // certain. A row written without an owner can never be swept safely (F11).
    std::string owner_c = db->owner;

    db->writer.enqueue([db, id_c, type_c, model_c, ca, prompt_c, neg_c, params_s, owner_c]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            INSERT INTO generations (id, type, model, created_at, prompt, negative_prompt, params, owner)
            VALUES ($1, $2, $3, $4::bigint, $5, $6, $7::jsonb, $8)
        )SQL", {id_c, type_c, model_c, ca, prompt_c, neg_c, params_s, owner_c});
    });
}

void db_generation_complete(server_db_ctx * db, const std::string & id,
                            int64_t completed_at,
                            const std::string & s3_key, const std::string & s3_uri,
                            int64_t file_size, const std::string & format,
                            int frame_count, int fps) {
    if (!db) return;
    std::string id_c = id;
    std::string ca = std::to_string(completed_at);
    std::string sk = s3_key, su = s3_uri;
    std::string fs = std::to_string(file_size), fmt = format;
    std::string fc = std::to_string(frame_count), fp = std::to_string(fps);

    db->writer.enqueue([db, id_c, ca, sk, su, fs, fmt, fc, fp]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            UPDATE generations SET
                status = 'completed', completed_at = $2::bigint,
                s3_key = $3, s3_uri = $4, file_size = $5::bigint,
                format = $6, frame_count = $7::int, fps = $8::int
            WHERE id = $1
        )SQL", {id_c, ca, sk, su, fs, fmt, fc, fp});
    });
}

void db_generation_fail(server_db_ctx * db, const std::string & id, const std::string & error) {
    if (!db) return;
    std::string id_c = id, err_c = error;
    db->writer.enqueue([db, id_c, err_c]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, "UPDATE generations SET status = 'failed', error = $2 WHERE id = $1",
                          {id_c, err_c});
    });
}

int db_generations_reconcile_stale(server_db_ctx * db, const std::string & reason,
                                   int64_t now_unix, int * unowned_swept) {
    if (unowned_swept) { *unowned_swept = 0; }
    if (!db) return 0;

    // AN UNIDENTIFIABLE SERVER SWEEPS NOTHING. `owner` is empty only when the
    // machine could not be identified at all; matching `owner = ''` would group
    // every such server together, which is the F16 collision rebuilt. Leaving a
    // few rows stale is the strictly safer failure.
    if (db->owner.empty()) {
        LOG_WRN("%s: this server has no machine identity; skipping the stale-generation sweep "
                "rather than risk failing another host's live renders\n", __func__);
        return 0;
    }

    // Synchronous on purpose -- see the note in server-db.h. This runs once,
    // before the HTTP listener is up, so it cannot contend with anything.
    pg_conn_guard conn(db->pool);

    // ---- 1. THIS SERVER'S OWN ROWS ------------------------------------------
    //
    // SCOPED BY `owner`, AND THE SCOPE IS THE WHOLE POINT (review F11).
    //
    // This swept `WHERE status IN ('pending','running')` with no host predicate.
    // The header's correctness argument -- "no generation can be in flight in a
    // process that has not finished booting" -- is true of THIS process and
    // false of every other one, and all four fleet servers share the single
    // shared SQLite database. A rolling deploy restarts them in sequence, so each
    // restart would have marked the other three hosts' LIVE renders `failed`
    // with a fabricated cause: a false terminal state written into the one
    // store that is meant to be authoritative, which is the exact class of
    // dishonesty this phase exists to remove.
    //
    // `owner` is stamped at INSERT (see db_generation_create) and is stable
    // across restarts of the same server, so a host reconciles precisely the
    // rows it wrote and nothing else.
    //
    // 'pending' is the schema default and the only non-terminal state a
    // generation row has; 'running' is accepted too so that a future writer
    // that adopts it does not silently escape the sweep. Rows that already
    // reached 'completed' or 'failed' are never touched.
    //
    // `error` is set only where it is still null, so a row that recorded a real
    // cause before dying keeps it rather than having it overwritten.
    int n = 0;
    {
        PGresult * res = exec_params(conn, R"SQL(
            UPDATE generations
               SET status = 'failed',
                   error  = COALESCE(error, $1)
             WHERE status IN ('pending', 'running')
               AND owner = $2
            RETURNING id
        )SQL", {reason, db->owner});

        if (PQresultStatus(res) == PGRES_TUPLES_OK) {
            n = PQntuples(res);
        } else {
            LOG_WRN("%s: owned stale-generation sweep failed: %s\n",
                    __func__, PQerrorMessage(conn));
        }
        PQclear(res);
    }

    // ---- 2. ROWS WITH NO OWNER AT ALL ---------------------------------------
    //
    // AGE-GATED, NOT CLAIMED, AND THAT CHOICE IS DELIBERATE.
    //
    // `owner` is nullable because rows written before the column existed cannot
    // have one. Those are exactly the forever-pending crash rows P1-14 exists to
    // clear -- the review found 13 of them in prod, all over 11 hours old. But a
    // NULL owner does NOT mean "mine": on a fleet mid-upgrade, an un-upgraded
    // host is still writing owner-less rows for renders that are running RIGHT
    // NOW, and claim-by-null would fail them from under it. That is the same
    // clobber F11 is about, wearing a migration hat.
    //
    // So an unowned row is only swept once it is older than any render could
    // plausibly still be. The longest documented run here is a 2881-frame
    // LTX-2.5 clip at roughly 16 minutes per 121-frame segment -- about 6.5
    // hours. The gate below is 24 h, near four times that, and it is a floor on
    // safety rather than an estimate: being slow to clear a dead row costs a
    // stale Library entry, and being fast costs a live render's truth.
    //
    // ROWS STAMPED BY THE F16-BROKEN BUILD ARE SWEPT HERE TOO. That build wrote
    // the bind address as the owner, so every server on the fleet stamped
    // "0.0.0.0:<port>" -- a value that identifies nobody and that no fixed server
    // will ever match. Such a row would otherwise sit 'pending' forever, which is
    // the very condition P1-14 exists to clear. It is unattributable, so it gets
    // the unowned treatment: cleared on age alone, never claimed, and the
    // recorded cause names the bind-address form so an operator reading the
    // Library can tell what happened.
    //
    // No such row exists in OUR fleet -- nothing carrying the defect ever
    // deployed -- but the broken commit is public, so anyone who built from it
    // is covered.
    //
    // This is self-limiting. Every row written from now on carries a real owner,
    // so the unowned set only shrinks; once a fleet is fully upgraded this clause
    // matches nothing, permanently.
    {
        const int64_t cutoff = now_unix - UNOWNED_GENERATION_STALE_SECONDS;
        PGresult * res = exec_params(conn, R"SQL(
            UPDATE generations
               SET status = 'failed',
                   error  = COALESCE(error, $1)
             WHERE status IN ('pending', 'running')
               AND (owner IS NULL OR owner LIKE $3)
               AND created_at < $2::bigint
            RETURNING id
        )SQL", {reason + " (this row carries no usable owner -- it predates per-server ownership, "
                         "or was stamped '" LLAMA_LEGACY_BIND_OWNER_PREFIX "<port>' by a build "
                         "that mistook the bind address for the machine -- and had been in flight "
                         "for over " + std::to_string(UNOWNED_GENERATION_STALE_SECONDS / 3600) +
                         " hours, so no live render can own it.)",
                std::to_string(cutoff),
                std::string(LLAMA_LEGACY_BIND_OWNER_PREFIX) + "%"});

        if (PQresultStatus(res) == PGRES_TUPLES_OK) {
            if (unowned_swept) { *unowned_swept = PQntuples(res); }
        } else {
            LOG_WRN("%s: unowned stale-generation sweep failed: %s\n",
                    __func__, PQerrorMessage(conn));
        }
        PQclear(res);
    }

    return n;
}

bool db_image_record_save(server_db_ctx * db, const json & record) {
    if (!db) return false;
    pg_conn_guard conn(db->pool);
    auto * res = exec_params(conn,
        "INSERT INTO image_gallery_records(id,record) VALUES($1,$2::jsonb) "
        "ON CONFLICT(id) DO UPDATE SET record=EXCLUDED.record",
        {record.at("id").get<std::string>(), record.dump()});
    bool ok = PQresultStatus(res) == PGRES_COMMAND_OK;
    PQclear(res);
    if (ok && record.value("deleted", false)) {
        res = exec_params(conn, "DELETE FROM image_gallery_pngs WHERE generation_id=$1", {record.at("id").get<std::string>()});
        ok = PQresultStatus(res) == PGRES_COMMAND_OK;
        PQclear(res);
    }
    return ok;
}
json db_image_record_get(server_db_ctx * db, const std::string & id) {
    if (!db) return nullptr;
    pg_conn_guard conn(db->pool);
    auto * res = exec_params(conn, "SELECT record FROM image_gallery_records WHERE id=$1", {id});
    json record = nullptr;
    if (PQresultStatus(res) == PGRES_TUPLES_OK && PQntuples(res) == 1)
        record = json::parse(PQgetvalue(res, 0, 0), nullptr, false);
    PQclear(res);
    return record.is_discarded() ? json(nullptr) : record;
}
std::vector<json> db_image_records_list(server_db_ctx * db, int limit) {
    std::vector<json> records;
    if (!db) return records;
    pg_conn_guard conn(db->pool);
    auto * res = exec_params(conn,
        "SELECT record FROM image_gallery_records ORDER BY (record->>'created_at')::bigint DESC, id DESC LIMIT $1::int",
        {std::to_string(limit)});
    if (PQresultStatus(res) == PGRES_TUPLES_OK) {
        for (int i = 0; i < PQntuples(res); ++i) {
            auto row = json::parse(PQgetvalue(res, i, 0), nullptr, false);
            if (!row.is_discarded()) records.push_back(std::move(row));
        }
    }
    PQclear(res);
    return records;
}
bool db_image_png_save(server_db_ctx * db, const std::string & id, int index, const std::string & bytes) {
    if (!db || bytes.size() > 128 * 1024 * 1024) return false;
    pg_conn_guard conn(db->pool);
    const auto idx = std::to_string(index);
    const char * values[] = {id.c_str(), idx.c_str(), bytes.data()};
    const int lengths[] = {0, 0, (int) bytes.size()};
    const int formats[] = {0, 0, 1};
    auto * res = PQexecParams(conn,
        "INSERT INTO image_gallery_pngs(generation_id,image_index,png) VALUES($1,$2::int,$3::bytea) "
        "ON CONFLICT(generation_id,image_index) DO UPDATE SET png=EXCLUDED.png",
        3, nullptr, values, lengths, formats, 0);
    bool ok = PQresultStatus(res) == PGRES_COMMAND_OK;
    PQclear(res);
    return ok;
}
bool db_image_png_get(server_db_ctx * db, const std::string & id, int index, std::string & bytes) {
    if (!db) return false;
    pg_conn_guard conn(db->pool);
    const auto idx = std::to_string(index);
    const char * values[] = {id.c_str(), idx.c_str()};
    auto * res = PQexecParams(conn,
        "SELECT png FROM image_gallery_pngs WHERE generation_id=$1 AND image_index=$2::int",
        2, nullptr, values, nullptr, nullptr, 1);
    bool ok = PQresultStatus(res) == PGRES_TUPLES_OK && PQntuples(res) == 1;
    if (ok) bytes.assign(PQgetvalue(res, 0, 0), PQgetlength(res, 0, 0));
    PQclear(res);
    return ok;
}

bool db_video_pipeline_save(server_db_ctx * db, const std::string & id, const json & document) {
    if (!db || id.empty() || !document.is_object()) return false;
    pg_conn_guard conn(db->pool);
    if (!conn) return false;
    auto * res = exec_params(conn,
        "INSERT INTO video_pipelines(id,document,updated_at) VALUES($1,$2::jsonb,EXTRACT(EPOCH FROM NOW())::bigint) "
        "ON CONFLICT(id) DO UPDATE SET document=EXCLUDED.document,updated_at=EXCLUDED.updated_at",
        {id, document.dump()});
    bool ok = PQresultStatus(res) == PGRES_COMMAND_OK; PQclear(res); return ok;
}

json db_video_pipeline_get(server_db_ctx * db, const std::string & id) {
    if (!db || id.empty()) return nullptr;
    pg_conn_guard conn(db->pool);
    if (!conn) return nullptr;
    auto * res = exec_params(conn, "SELECT document FROM video_pipelines WHERE id=$1", {id});
    json out = nullptr;
    if (PQresultStatus(res) == PGRES_TUPLES_OK && PQntuples(res) == 1) out = json::parse(PQgetvalue(res, 0, 0), nullptr, false);
    PQclear(res); return out.is_discarded() ? json(nullptr) : out;
}

std::vector<json> db_video_pipelines_list(server_db_ctx * db, int limit) {
    std::vector<json> out;
    if (!db) return out;
    limit = std::max(1, std::min(limit, 100));
    pg_conn_guard conn(db->pool);
    if (!conn) return out;
    auto * res = exec_params(conn,
        "SELECT document FROM video_pipelines ORDER BY updated_at DESC LIMIT $1::int",
        {std::to_string(limit)});
    if (PQresultStatus(res) == PGRES_TUPLES_OK) {
        for (int row = 0; row < PQntuples(res); ++row) {
            json document = json::parse(PQgetvalue(res, row, 0), nullptr, false);
            if (!document.is_discarded() && document.is_object()) out.push_back(std::move(document));
        }
    }
    PQclear(res);
    return out;
}


bool db_video_pipeline_delete(server_db_ctx * db, const std::string & id) {
    if (!db || id.empty()) return false;
    pg_conn_guard conn(db->pool);
    if (!conn) return false;
    auto * res = exec_params(conn, "DELETE FROM video_pipelines WHERE id=$1", {id});
    const bool ok = PQresultStatus(res) == PGRES_COMMAND_OK && std::atoi(PQcmdTuples(res)) > 0;
    PQclear(res);
    return ok;
}

std::vector<json> db_generations_list(server_db_ctx * db, const std::string & type,
                                      int limit, int offset) {
    std::vector<json> result;
    if (!db) return result;

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn,
        "SELECT * FROM generations WHERE type = $1 ORDER BY created_at DESC LIMIT $2::int OFFSET $3::int",
        {type, std::to_string(limit), std::to_string(offset)});

    if (PQresultStatus(res) != PGRES_TUPLES_OK) {
        PQclear(res);
        return result;
    }

    int nrows = PQntuples(res);
    int ncols = PQnfields(res);
    for (int r = 0; r < nrows; r++) {
        json j;
        for (int c = 0; c < ncols; c++) {
            std::string col = PQfname(res, c);
            if (PQgetisnull(res, r, c)) { j[col] = nullptr; continue; }
            std::string val = PQgetvalue(res, r, c);
            if (col == "params") {
                try { j[col] = json::parse(val); } catch (...) { j[col] = val; }
            } else if (col == "created_at" || col == "completed_at" || col == "file_size") {
                try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
            } else if (col == "frame_count" || col == "fps") {
                try { j[col] = std::stoi(val); } catch (...) { j[col] = val; }
            } else {
                j[col] = val;
            }
        }
        result.push_back(std::move(j));
    }

    PQclear(res);
    return result;
}

// ============================================================================
// Chat conversations
// ============================================================================

bool db_generation_delete(server_db_ctx * db, const std::string & id, const std::string & type) {
    if (!db) return false;
    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn,
        "DELETE FROM generations WHERE id = $1 AND type = $2", {id, type});
    bool ok = PQresultStatus(res) == PGRES_COMMAND_OK;
    int n = 0;
    if (ok) { try { n = std::stoi(PQcmdTuples(res)); } catch (...) { n = 0; } }
    PQclear(res);
    return ok && n > 0;
}

int db_generations_delete_all(server_db_ctx * db, const std::string & type) {
    if (!db) return 0;
    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn, "DELETE FROM generations WHERE type = $1", {type});
    int n = 0;
    if (PQresultStatus(res) == PGRES_COMMAND_OK) { try { n = std::stoi(PQcmdTuples(res)); } catch (...) { n = 0; } }
    PQclear(res);
    return n;
}

std::string db_conversation_create(server_db_ctx * db, const std::string & id,
                                   const std::string & name, const std::string & model,
                                   int64_t created_at) {
    if (!db) return id;
    std::string id_c = id, name_c = name, model_c = model;
    std::string ca = std::to_string(created_at);

    db->writer.enqueue([db, id_c, name_c, model_c, ca]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            INSERT INTO chat_conversations (id, name, model, created_at, updated_at)
            VALUES ($1, $2, $3, $4::bigint, $4::bigint)
        )SQL", {id_c, name_c, model_c, ca});
    });
    return id;
}

void db_conversation_update(server_db_ctx * db, const std::string & id,
                            const std::string & name, const std::string & curr_node,
                            int64_t updated_at) {
    if (!db) return;
    std::string id_c = id, name_c = name, cn = curr_node;
    std::string ua = std::to_string(updated_at);

    db->writer.enqueue([db, id_c, name_c, cn, ua]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            UPDATE chat_conversations SET name = $2, curr_node = $3, updated_at = $4::bigint
            WHERE id = $1
        )SQL", {id_c, name_c, cn, ua});
    });
}

void db_conversation_delete(server_db_ctx * db, const std::string & id) {
    if (!db) return;
    std::string id_c = id;
    db->writer.enqueue([db, id_c]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, "DELETE FROM chat_conversations WHERE id = $1", {id_c});
    });
}

std::vector<json> db_conversations_list(server_db_ctx * db, int limit, int offset) {
    std::vector<json> result;
    if (!db) return result;

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn,
        "SELECT * FROM chat_conversations ORDER BY updated_at DESC LIMIT $1::int OFFSET $2::int",
        {std::to_string(limit), std::to_string(offset)});

    if (PQresultStatus(res) != PGRES_TUPLES_OK) {
        PQclear(res);
        return result;
    }

    int nrows = PQntuples(res);
    int ncols = PQnfields(res);
    for (int r = 0; r < nrows; r++) {
        json j;
        for (int c = 0; c < ncols; c++) {
            std::string col = PQfname(res, c);
            if (PQgetisnull(res, r, c)) { j[col] = nullptr; continue; }
            std::string val = PQgetvalue(res, r, c);
            if (col == "created_at" || col == "updated_at") {
                try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
            } else {
                j[col] = val;
            }
        }
        result.push_back(std::move(j));
    }

    PQclear(res);
    return result;
}

json db_conversation_get(server_db_ctx * db, const std::string & id) {
    if (!db) return nullptr;

    pg_conn_guard conn(db->pool);

    // Get conversation
    PGresult * res = exec_params(conn, "SELECT * FROM chat_conversations WHERE id = $1", {id});
    if (PQresultStatus(res) != PGRES_TUPLES_OK || PQntuples(res) == 0) {
        PQclear(res);
        return nullptr;
    }

    json j;
    int ncols = PQnfields(res);
    for (int c = 0; c < ncols; c++) {
        std::string col = PQfname(res, c);
        if (PQgetisnull(res, 0, c)) { j[col] = nullptr; continue; }
        std::string val = PQgetvalue(res, 0, c);
        if (col == "created_at" || col == "updated_at") {
            try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
        } else {
            j[col] = val;
        }
    }
    PQclear(res);

    // Get messages
    PGresult * msg_res = exec_params(conn,
        "SELECT * FROM chat_messages WHERE conversation_id = $1 ORDER BY created_at ASC", {id});
    if (PQresultStatus(msg_res) == PGRES_TUPLES_OK) {
        json msgs = json::array();
        int mnrows = PQntuples(msg_res);
        int mncols = PQnfields(msg_res);
        for (int r = 0; r < mnrows; r++) {
            json m;
            for (int c = 0; c < mncols; c++) {
                std::string col = PQfname(msg_res, c);
                if (PQgetisnull(msg_res, r, c)) { m[col] = nullptr; continue; }
                std::string val = PQgetvalue(msg_res, r, c);
                if (col == "tool_calls") {
                    try { m[col] = json::parse(val); } catch (...) { m[col] = val; }
                } else if (col == "created_at") {
                    try { m[col] = std::stoll(val); } catch (...) { m[col] = val; }
                } else if (col == "children") {
                    // Parse PostgreSQL array format: {val1,val2,...}
                    json arr = json::array();
                    if (val.size() > 2) {
                        std::string inner = val.substr(1, val.size() - 2);
                        size_t pos = 0;
                        while (pos < inner.size()) {
                            size_t next = inner.find(',', pos);
                            if (next == std::string::npos) next = inner.size();
                            arr.push_back(inner.substr(pos, next - pos));
                            pos = next + 1;
                        }
                    }
                    m[col] = arr;
                } else {
                    m[col] = val;
                }
            }
            msgs.push_back(std::move(m));
        }
        j["messages"] = msgs;
    }
    PQclear(msg_res);

    return j;
}

// ============================================================================
// Chat messages
// ============================================================================

void db_message_create(server_db_ctx * db,
                       const std::string & id, const std::string & conversation_id,
                       const std::string & parent_id, const std::string & role,
                       const std::string & content, const std::string & thinking,
                       const json & tool_calls, int64_t created_at,
                       const std::vector<std::string> & children) {
    if (!db) return;

    std::string id_c = id, conv_c = conversation_id, pid = parent_id;
    std::string role_c = role, content_c = content, think_c = thinking;
    std::string tc_s = tool_calls.is_null() ? "{}" : tool_calls.dump();
    std::string ca = std::to_string(created_at);

    // Build PostgreSQL array literal: {val1,val2,...}
    std::string children_arr = "{";
    for (size_t i = 0; i < children.size(); i++) {
        if (i > 0) children_arr += ",";
        children_arr += children[i];
    }
    children_arr += "}";

    db->writer.enqueue([db, id_c, conv_c, pid, role_c, content_c, think_c, tc_s, ca, children_arr]() {
        pg_conn_guard conn(db->pool);
        exec_params_noret(conn, R"SQL(
            INSERT INTO chat_messages (id, conversation_id, parent_id, role, content, thinking, tool_calls, created_at, children)
            VALUES ($1, $2, $3, $4, $5, $6, $7::jsonb, $8::bigint, $9::text[])
            ON CONFLICT (id) DO UPDATE SET
                content = EXCLUDED.content, thinking = EXCLUDED.thinking,
                tool_calls = EXCLUDED.tool_calls, children = EXCLUDED.children
        )SQL", {id_c, conv_c, pid, role_c, content_c, think_c, tc_s, ca, children_arr});
    });
}

// ============================================================================
// Collections (Chronos-2)
// ============================================================================

std::string db_collection_create(server_db_ctx * db, const std::string & id,
                                  const std::string & name, const std::string & base_model,
                                  int64_t created_at) {
    if (!db) return id;
    std::string ca = std::to_string(created_at);

    // Synchronous INSERT so callers can immediately read the created row.
    // (async_writer is only needed for fire-and-forget updates where ordering
    //  relative to reads doesn't matter; collection creation must be committed
    //  before the POST /v1/collections response is sent.)
    pg_conn_guard conn(db->pool);
    exec_params_noret(conn, R"SQL(
        INSERT INTO collections (id, name, base_model, created_at, updated_at)
        VALUES ($1, $2, $3, $4::bigint, $4::bigint)
        ON CONFLICT (id) DO NOTHING
    )SQL", {id, name, base_model, ca});
    return id;
}

json db_collection_get(server_db_ctx * db, const std::string & id) {
    if (!db) return json::object();

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn, "SELECT * FROM collections WHERE id = $1", {id});

    if (PQresultStatus(res) != PGRES_TUPLES_OK || PQntuples(res) == 0) {
        PQclear(res);
        return json::object();
    }

    json j;
    int ncols = PQnfields(res);
    for (int c = 0; c < ncols; c++) {
        std::string col = PQfname(res, c);
        if (PQgetisnull(res, 0, c)) { j[col] = nullptr; continue; }
        std::string val = PQgetvalue(res, 0, c);
        if (col == "created_at" || col == "updated_at") {
            try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
        } else {
            j[col] = val;
        }
    }
    PQclear(res);
    return j;
}

std::vector<json> db_collections_list(server_db_ctx * db) {
    std::vector<json> result;
    if (!db) return result;

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn, "SELECT * FROM collections ORDER BY created_at DESC", {});

    if (PQresultStatus(res) != PGRES_TUPLES_OK) {
        PQclear(res);
        return result;
    }

    int nrows = PQntuples(res);
    int ncols = PQnfields(res);
    for (int r = 0; r < nrows; r++) {
        json j;
        for (int c = 0; c < ncols; c++) {
            std::string col = PQfname(res, c);
            if (PQgetisnull(res, r, c)) { j[col] = nullptr; continue; }
            std::string val = PQgetvalue(res, r, c);
            if (col == "created_at" || col == "updated_at") {
                try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
            } else {
                j[col] = val;
            }
        }
        result.push_back(std::move(j));
    }

    PQclear(res);
    return result;
}

void db_collection_delete(server_db_ctx * db, const std::string & id) {
    if (!db) return;
    // Synchronous DELETE so that callers see the row gone on the next GET.
    pg_conn_guard conn(db->pool);
    exec_params_noret(conn, "DELETE FROM collections WHERE id = $1", {id});
}

void db_dataset_create(server_db_ctx * db, const std::string & id,
                       const std::string & collection_id,
                       const std::string & s3_uri, int n_series, int64_t n_points,
                       const json & stats, int64_t created_at) {
    if (!db) return;
    std::string ns = std::to_string(n_series);
    std::string np = std::to_string(n_points);
    std::string stats_s = stats.is_null() ? "null" : stats.dump();
    std::string ca = std::to_string(created_at);

    // Synchronous INSERT so the row is visible on the next GET /datasets.
    // (T4 immediately reads the dataset list after POST; async would race.)
    pg_conn_guard conn(db->pool);
    exec_params_noret(conn, R"SQL(
        INSERT INTO datasets (id, collection_id, s3_uri, n_series, n_points, stats, created_at)
        VALUES ($1, $2, $3, $4::int, $5::bigint, $6::jsonb, $7::bigint)
        ON CONFLICT (id) DO NOTHING
    )SQL", {id, collection_id, s3_uri, ns, np, stats_s, ca});
}

json db_dataset_get(server_db_ctx * db, const std::string & id) {
    if (!db) return json::object();

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn,
        "SELECT * FROM datasets WHERE id = $1", {id});

    if (PQresultStatus(res) != PGRES_TUPLES_OK || PQntuples(res) == 0) {
        PQclear(res);
        return json::object();
    }

    json j;
    int ncols = PQnfields(res);
    for (int c = 0; c < ncols; c++) {
        std::string col = PQfname(res, c);
        if (PQgetisnull(res, 0, c)) { j[col] = nullptr; continue; }
        std::string val = PQgetvalue(res, 0, c);
        if (col == "stats") {
            try { j[col] = json::parse(val); } catch (...) { j[col] = val; }
        } else if (col == "created_at" || col == "n_points") {
            try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
        } else if (col == "n_series") {
            try { j[col] = std::stoi(val); } catch (...) { j[col] = val; }
        } else {
            j[col] = val;
        }
    }
    PQclear(res);
    return j;
}

std::vector<json> db_datasets_list(server_db_ctx * db, const std::string & collection_id) {
    std::vector<json> result;
    if (!db) return result;

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn,
        "SELECT * FROM datasets WHERE collection_id = $1 ORDER BY created_at DESC",
        {collection_id});

    if (PQresultStatus(res) != PGRES_TUPLES_OK) {
        PQclear(res);
        return result;
    }

    int nrows = PQntuples(res);
    int ncols = PQnfields(res);
    for (int r = 0; r < nrows; r++) {
        json j;
        for (int c = 0; c < ncols; c++) {
            std::string col = PQfname(res, c);
            if (PQgetisnull(res, r, c)) { j[col] = nullptr; continue; }
            std::string val = PQgetvalue(res, r, c);
            if (col == "stats") {
                try { j[col] = json::parse(val); } catch (...) { j[col] = val; }
            } else if (col == "created_at" || col == "n_points") {
                try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
            } else if (col == "n_series") {
                try { j[col] = std::stoi(val); } catch (...) { j[col] = val; }
            } else {
                j[col] = val;
            }
        }
        result.push_back(std::move(j));
    }

    PQclear(res);
    return result;
}

bool db_chronos_model_create(server_db_ctx * db, const std::string & id,
                              const std::string & collection_id,
                              const std::string & training_job_id, const std::string & s3_uri,
                              const std::string & base_model, const std::string & status,
                              int64_t created_at) {
    if (!db) return false;
    std::string ca = std::to_string(created_at);

    // Synchronous INSERT (direct exec, not async) so that db_chronos_model_latest
    // sees this row on the very next call (no register-then-serve race).
    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn, R"SQL(
        INSERT INTO chronos_models (id, collection_id, training_job_id, s3_uri, base_model, status, created_at)
        VALUES ($1, $2, $3, $4, $5, $6, $7::bigint)
        ON CONFLICT (id) DO NOTHING
    )SQL", {id, collection_id, training_job_id, s3_uri, base_model, status, ca});

    ExecStatusType st = PQresultStatus(res);
    bool ok = (st == PGRES_COMMAND_OK || st == PGRES_TUPLES_OK);
    if (!ok) {
        LOG_ERR("db: chronos_model_create failed: %s\n", PQerrorMessage(conn));
    }
    PQclear(res);
    return ok;
}

json db_chronos_model_latest(server_db_ctx * db, const std::string & collection_id) {
    if (!db) return json::object();

    pg_conn_guard conn(db->pool);
    PGresult * res = exec_params(conn,
        "SELECT * FROM chronos_models WHERE collection_id = $1 AND status = 'ready' ORDER BY created_at DESC LIMIT 1",
        {collection_id});

    if (PQresultStatus(res) != PGRES_TUPLES_OK || PQntuples(res) == 0) {
        PQclear(res);
        return json::object();
    }

    json j;
    int ncols = PQnfields(res);
    for (int c = 0; c < ncols; c++) {
        std::string col = PQfname(res, c);
        if (PQgetisnull(res, 0, c)) { j[col] = nullptr; continue; }
        std::string val = PQgetvalue(res, 0, c);
        if (col == "created_at") {
            try { j[col] = std::stoll(val); } catch (...) { j[col] = val; }
        } else {
            j[col] = val;
        }
    }
    PQclear(res);
    return j;
}

#else // !LLAMA_USE_POSTGRES

// ============================================================================
// Stub implementations when PostgreSQL is not available
// ============================================================================

struct server_db_ctx {};

void server_db_deleter::operator()(server_db_ctx * p) const {
    delete p;
}

server_db_ptr server_db_init(const std::string &, const std::string &) {
    LOG_WRN("db: PostgreSQL support not compiled in (libpq not found)\n");
    return nullptr;
}
std::string server_db_machine_id() {
    // gethostname(2) first: it is what an operator sees in `hostname`, what the
    // fleet's inventory keys on (gpu-node-a, worker-001/002/003), and it is
    // stable across restarts and reboots.
#ifdef _WIN32
    if (const char * cn = std::getenv("COMPUTERNAME")) {
        std::string h(cn);
        if (!h.empty() && h != "localhost") {
            return h;
        }
    }
#else
    char host[256];
    if (gethostname(host, sizeof(host)) == 0) {
        host[sizeof(host) - 1] = '\0';
        std::string h(host);
        if (!h.empty() && h != "localhost") {
            return h;
        }
    }
#endif

    // A container or a stripped image may have no useful hostname. /etc/machine-id
    // is stable across reboots and unique per installation, which is exactly the
    // property needed here even though it is not human-readable.
    if (FILE * f = fopen("/etc/machine-id", "rb")) {
        char buf[64] = {0};
        const size_t n = fread(buf, 1, sizeof(buf) - 1, f);
        fclose(f);
        std::string id(buf, n);
        while (!id.empty() && (id.back() == '\n' || id.back() == '\r' || id.back() == ' ')) {
            id.pop_back();
        }
        if (!id.empty()) {
            return "machine-" + id;
        }
    }

    // EMPTY, NOT A CONSTANT. Returning something like "unknown-host" would give
    // every unidentifiable machine the same identity -- which is the F16 defect
    // rebuilt by hand. The caller disables the sweep instead.
    return std::string();
}

std::string server_db_owner_id_from(const std::string & machine, int port) {
    if (machine.empty()) {
        return std::string();
    }
    return machine + ":" + std::to_string(port);
}

std::string server_db_owner_id(int port) {
    return server_db_owner_id_from(server_db_machine_id(), port);
}

void server_db_shutdown(server_db_ctx *) {}
bool server_db_available(const server_db_ctx *) { return false; }

void db_training_job_upsert(server_db_ctx *, const json &, const std::string &) {}
void db_training_job_update_progress(server_db_ctx *, const std::string &,
                                     int, int, int, int, double, double) {}
void db_training_job_update_status(server_db_ctx *, const std::string &,
                                   const std::string &, int64_t,
                                   const std::string &, const std::string &,
                                   const std::string &, const std::string &, bool) {}
std::vector<json> db_training_jobs_list(server_db_ctx *, const std::string &) { return {}; }
json db_training_job_get(server_db_ctx *, const std::string &) { return nullptr; }
int db_training_jobs_sweep_stale(server_db_ctx *, const std::string &) { return 0; }

void db_training_event_insert(server_db_ctx *, const std::string &,
                              const std::string &, int64_t, const std::string &,
                              int, int, int, const json &) {}
std::vector<json> db_training_events_list(server_db_ctx *, const std::string &) { return {}; }

void db_generation_create(server_db_ctx *, const std::string &,
                          const std::string &, const std::string &, int64_t,
                          const std::string &, const std::string &, const json &) {}
void db_generation_complete(server_db_ctx *, const std::string &, int64_t,
                            const std::string &, const std::string &,
                            int64_t, const std::string &, int, int) {}
void db_generation_fail(server_db_ctx *, const std::string &, const std::string &) {}
bool db_image_record_save(server_db_ctx *, const json &) { return false; }
json db_image_record_get(server_db_ctx *, const std::string &) { return nullptr; }
std::vector<json> db_image_records_list(server_db_ctx *, int) { return {}; }
bool db_image_png_save(server_db_ctx *, const std::string &, int, const std::string &) { return false; }
bool db_image_png_get(server_db_ctx *, const std::string &, int, std::string &) { return false; }
bool db_video_pipeline_save(server_db_ctx *, const std::string &, const json &) { return false; }
json db_video_pipeline_get(server_db_ctx *, const std::string &) { return nullptr; }
std::vector<json> db_video_pipelines_list(server_db_ctx *, int) { return {}; }
bool db_video_pipeline_delete(server_db_ctx *, const std::string &) { return false; }
std::vector<json> db_generations_list(server_db_ctx *, const std::string &, int, int) { return {}; }
bool db_generation_delete(server_db_ctx *, const std::string &, const std::string &) { return false; }
int  db_generations_delete_all(server_db_ctx *, const std::string &) { return 0; }
int db_generations_reconcile_stale(server_db_ctx *, const std::string &, int64_t, int * u) {
    if (u) { *u = 0; }
    return 0;
}

std::string db_conversation_create(server_db_ctx *, const std::string & id,
                                   const std::string &, const std::string &, int64_t) { return id; }
void db_conversation_update(server_db_ctx *, const std::string &,
                            const std::string &, const std::string &, int64_t) {}
void db_conversation_delete(server_db_ctx *, const std::string &) {}
std::vector<json> db_conversations_list(server_db_ctx *, int, int) { return {}; }
json db_conversation_get(server_db_ctx *, const std::string &) { return nullptr; }

void db_message_create(server_db_ctx *, const std::string &, const std::string &,
                       const std::string &, const std::string &,
                       const std::string &, const std::string &,
                       const json &, int64_t, const std::vector<std::string> &) {}

std::string db_collection_create(server_db_ctx *, const std::string & id,
                                  const std::string &, const std::string &, int64_t) { return id; }
json              db_collection_get   (server_db_ctx *, const std::string &) { return json::object(); }
std::vector<json> db_collections_list (server_db_ctx *) { return {}; }
void              db_collection_delete(server_db_ctx *, const std::string &) {}

void db_dataset_create(server_db_ctx *, const std::string &, const std::string &,
                       const std::string &, int, int64_t, const json &, int64_t) {}
std::vector<json> db_datasets_list(server_db_ctx *, const std::string &) { return {}; }
json              db_dataset_get   (server_db_ctx *, const std::string &) { return json::object(); }

bool db_chronos_model_create(server_db_ctx *, const std::string &, const std::string &,
                              const std::string &, const std::string &,
                              const std::string &, const std::string &, int64_t) { return false; }
json db_chronos_model_latest(server_db_ctx *, const std::string &) { return json::object(); }

void db_training_job_create_chronos(server_db_ctx *, const std::string &,
                                    const std::string &, const std::string &,
                                    const std::string &, int64_t, const json &) {}

#endif // LLAMA_USE_POSTGRES
