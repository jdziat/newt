#pragma once

#include "server-db.h"
#include "llama-chronos.h"
#include "s3-model-cache.h"

#include <memory>
#include <string>
#include <map>
#include <set>
#include <mutex>
#include <atomic>
#include <cstdint>

struct common_params;

//
// chronos_model_pool — per-collection Chronos-2 model management
//
// Owns a map of collection_id -> model entry. The base model (loaded from
// --chronos-model) lives under the key "". All other entries are loaded
// on-demand for their collection's latest trained model (Phase 3, Task 6):
// acquire() downloads the collection's registered 'ready' GGUF from S3,
// VALIDATES it against the base model, loads it into a pooled entry, and
// leases it.  On any failure (no row / resolve / validate / load) it logs a
// structured warning and leases the base model instead — it never 500s.
//
// Thread-safety: the pool map is protected by pool_mtx_. Each entry has its
// own per-entry mutex (mtx) that serializes forecast calls on that entry.
//
// ── LEASE-SAFE EVICTION INVARIANT (the UAF fix) ────────────────────────────
// A lease hands the forecast path raw pointers *into* an entry that lives in
// entries_ (a std::map node): &entry.ctx, &entry.mtx, &entry.is_forecasting.
// Those pointers stay valid only while the map node exists.  acquire() does
// NOT hold pool_mtx_ for the lease's lifetime, so without protection an LRU
// evict() on another thread could erase the node mid-forecast → dangling
// ctx_ptr / mtx (use-after-free).
//
// Fix: every entry carries an atomic lease ref-count `leases`.
//   * INCREMENT happens only while pool_mtx_ is held (make_lease_locked), so
//     it can never race with the evictor (which also holds pool_mtx_).
//   * DECREMENT happens in lease::~lease / move-assign, lock-free.  The entry
//     is guaranteed alive at that point because this lease still counts in
//     `leases` (>= 1) and the evictor never erases an entry with leases > 0.
//   * The LRU evictor runs under pool_mtx_ and NEVER erases an entry whose
//     leases > 0.  It only erases collection entries with leases == 0.
//   * The base entry ("") is never erased on any path.
// Result: a leased entry is never destroyed under a live forecast.
//

struct chronos_model_pool {
private:
    struct entry;  // fwd-decl; full definition (same access) in the private section below
public:

    // ── Lease ────────────────────────────────────────────────────────────────
    // Returned by acquire()/base().  Move-only RAII handle: while it is alive it
    // holds one ref on its entry (entry->leases), pinning the map node so an LRU
    // evict cannot erase it.  The ref is released in the destructor / move-assign.
    // Caller must hold / lock entry->mtx before dereferencing ctx_ptr.
    //
    // ctx_ptr is a POINTER to the in-map entry->ctx field, NOT a copy.
    // std::map guarantees that element addresses remain stable across
    // insert/erase-of-other-elements, and the lease ref keeps *this* node alive,
    // so &entry.ctx stays valid for the lease's entire lifetime.
    //
    // SAFETY: Always read *ctx_ptr while holding *mtx.
    // Copying ctx out of the lease and using the copy after releasing *mtx
    // is a use-after-free: a concurrent unload frees and nulls entry.ctx
    // between the copy and the use (ctx_ptr always shows the live value).
    struct lease {
        chronos_ctx **       ctx_ptr = nullptr; // pointer to in-map entry->ctx field (stable)
        std::mutex *         mtx     = nullptr;  // per-entry mutex
        std::atomic<bool> *  busy    = nullptr;  // per-entry is_forecasting flag
        // Which model this lease serves; Task 8 surfaces this as `served_model`.
        //   "base"                 → the base --chronos-model
        //   "collection:<model_id> → a per-collection fine-tune
        std::string          served_model;

        lease() noexcept = default;
        ~lease();
        lease(lease && o) noexcept;
        lease & operator=(lease && o) noexcept;
        lease(const lease &)             = delete;  // move-only (holds a ref-count)
        lease & operator=(const lease &) = delete;

    private:
        friend struct chronos_model_pool;
        entry * owner_ = nullptr;  // ref-counted entry (nullptr ⇒ no ref held)
        void release_() noexcept;  // decrement owner_->leases (lock-free)
        void steal_(lease & o) noexcept;
    };

    // ── Construction / destruction ───────────────────────────────────────────
    // db may be nullptr at construction time; call set_db() after db init.
    chronos_model_pool(const common_params & params, server_db_ctx * db, size_t max_resident = 2);
    ~chronos_model_pool();

    // Not copyable or movable (entries hold mutexes / raw pointers).
    chronos_model_pool(const chronos_model_pool &)             = delete;
    chronos_model_pool & operator=(const chronos_model_pool &) = delete;

    // Wire DB after construction (called from server.cpp after db init, same as
    // collections_routes.set_db).
    void set_db(server_db_ctx * db) { db_ = db; }

    // ── Primary API ──────────────────────────────────────────────────────────

    // Resolve collection_id to a loaded model lease.
    //   "" → base entry lease (always).
    //   non-empty → first verify collection exists in DB (404 if not), then look up
    //               db_chronos_model_latest; if a model row exists load its GGUF into
    //               a pooled entry with LRU eviction.
    //               In Phase 1 no trained models exist, so we fall back to base.
    //               If db_ is null and collection is non-empty → http_status=503.
    // Returns true on success (lease populated).
    // On failure: err is set to a human-readable message, http_status to 404 or 503.
    bool acquire(const std::string & collection_id, lease & out, std::string & err, int & http_status);

    // Evict the entry for collection_id (no-op if not resident).
    // Respects busy flag: returns false (and does not evict) if in use.
    bool evict(const std::string & collection_id);

    // ── Accessors used by HTTP handlers (base-model management) ─────────────

    // Convenience: acquire("") → base lease without error-string overhead.
    lease base();

    // Load a new model into the base entry (used by POST /v1/chronos/models/load).
    // Caller must hold the base entry's mtx (or use load_base() which acquires it).
    bool load_base_locked(const std::string & path);
    bool load_base(const std::string & path);

    // Unload the base entry.
    void unload_base_locked();
    void unload_base();

    // Query helpers for HTTP status / load responses.
    bool        base_is_ready()    const;
    std::string base_model_path()  const;
    std::string base_backend()     const;

private:
    // ── Pool entry ───────────────────────────────────────────────────────────
    struct entry {
        // ── e.mtx-guarded state (authoritative for the forecast path) ──
        chronos_ctx *      ctx    = nullptr;  // read via lease.ctx_ptr under mtx
        std::string        model_path;        // local GGUF path loaded into ctx
        std::string        backend_name;
        mutable std::mutex mtx;
        std::atomic<bool>  is_forecasting{false};

        // ── pool_mtx_-guarded state (used by acquire() for its load decision) ──
        int64_t            last_used = 0;   // epoch-ms; updated by make_lease_locked
        bool               loaded   = false; // mirror of "ctx loaded" (pool_mtx_ side)
        std::string        model_id;         // db chronos_models.id currently served

        // Outstanding lease ref-count. Incremented under pool_mtx_ (make_lease_locked),
        // decremented lock-free in lease::~lease. The LRU evictor must never erase an
        // entry with leases > 0 (see LEASE-SAFE EVICTION INVARIANT above).
        std::atomic<int>   leases{0};

        entry() = default;
        ~entry();

        // Non-copyable / non-movable (mutex + atomic).
        entry(const entry &)             = delete;
        entry & operator=(const entry &) = delete;

        bool load_locked(const std::string & path);
        void unload_locked();
        bool is_ready() const { return ctx != nullptr; }
    };

    // ── Members ──────────────────────────────────────────────────────────────
    std::map<std::string, entry>  entries_;   // key="" is base
    mutable std::mutex            pool_mtx_;  // protects entries_ map structure
    server_db_ctx *               db_;
    size_t                        max_resident_;
    std::string                   base_backend_;  // from params.chronos_backend

    // S3 model cache — populated when params.s3.endpoint is non-empty.
    // Used by acquire() (Task 6) to download per-collection GGUFs from S3.
    std::unique_ptr<s3_model_cache> s3_cache_;

    // Local GGUF paths that have already passed llama_chronos_validate_file
    // against the base model — lets an evict→reload skip the (heavy, CPU-double-load)
    // validation gate. Guarded by pool_mtx_.
    //
    // SAFETY INVARIANT: the skip is keyed by LOCAL PATH, and the local path is derived
    // from the S3 KEY (cache_dir/key), NOT the content/etag. This is only safe because
    // chronos_models rows use IMMUTABLE per-job-id keys (chronos/collections/<cid>/
    // models/<jid>/model.gguf) — a given key never changes content. If a mutable-key
    // scheme (e.g. retrain-in-place under a fixed key) is ever introduced, this cache
    // would skip re-validation of changed content (a validate-before-serve bypass);
    // switch the skip key to the object etag before doing so.
    std::set<std::string> validated_paths_;

    // Internal: get-or-create an entry (pool_mtx_ must be held by caller).
    entry & get_or_create_locked(const std::string & key);

    // Internal: hand out a lease for `e`, tagged `served`, incrementing e.leases
    // and refreshing e.last_used. pool_mtx_ MUST be held by the caller.
    lease make_lease_locked(entry & e, std::string served);

    // Internal: enforce max_resident_ by LRU-evicting the least-recently-used
    // collection entries with leases == 0. pool_mtx_ MUST be held by the caller.
    // Never touches the base ("") entry and never erases a leased entry.
    void enforce_lru_locked();
};
