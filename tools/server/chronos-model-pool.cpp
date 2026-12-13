#include "chronos-model-pool.h"

#include "common.h"
#include "log.h"
#include "server-db.h"
#include "s3-model-cache.h"

#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <sys/stat.h>

// ─────────────────────────────────────────────────────────────────────────────
// Internal helpers
// ─────────────────────────────────────────────────────────────────────────────

static int64_t now_ms() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

// ─────────────────────────────────────────────────────────────────────────────
// chronos_model_pool::lease — move-only RAII ref-count handle
//
// While a lease is alive it holds one ref on its entry (entry->leases), which
// pins the map node so the LRU evictor cannot erase it (see the LEASE-SAFE
// EVICTION INVARIANT in the header). The ref is released lock-free here — the
// entry is guaranteed alive because this lease still counts in `leases`.
// ─────────────────────────────────────────────────────────────────────────────

void chronos_model_pool::lease::release_() noexcept {
    if (owner_ != nullptr) {
        owner_->leases.fetch_sub(1, std::memory_order_acq_rel);
        owner_ = nullptr;
    }
    ctx_ptr = nullptr;
    mtx     = nullptr;
    busy    = nullptr;
}

void chronos_model_pool::lease::steal_(lease & o) noexcept {
    ctx_ptr      = o.ctx_ptr;
    mtx          = o.mtx;
    busy         = o.busy;
    served_model = std::move(o.served_model);
    owner_       = o.owner_;
    o.ctx_ptr = nullptr;
    o.mtx     = nullptr;
    o.busy    = nullptr;
    o.owner_  = nullptr;
    o.served_model.clear();
}

chronos_model_pool::lease::~lease() { release_(); }

chronos_model_pool::lease::lease(lease && o) noexcept { steal_(o); }

chronos_model_pool::lease & chronos_model_pool::lease::operator=(lease && o) noexcept {
    if (this != &o) {
        release_();   // lock-free; NEVER takes pool_mtx_, so this is safe to call
                      // even while the caller holds pool_mtx_ (e.g. inside acquire).
        steal_(o);
    }
    return *this;
}

// ─────────────────────────────────────────────────────────────────────────────
// chronos_model_pool::entry
// ─────────────────────────────────────────────────────────────────────────────

chronos_model_pool::entry::~entry() {
    if (ctx != nullptr) {
        llama_chronos_free(ctx);
        ctx = nullptr;
    }
}

bool chronos_model_pool::entry::load_locked(const std::string & path) {
    if (ctx != nullptr) {
        llama_chronos_free(ctx);
        ctx = nullptr;
        model_path.clear();
    }
    ctx = llama_chronos_load_dev(path.c_str(), backend_name.c_str());
    if (ctx == nullptr) {
        LOG_ERR("%s: failed to load Chronos-2 model from '%s'\n", __func__, path.c_str());
        return false;
    }
    model_path = path;
    LOG_INF("%s: loaded Chronos-2 model from '%s'\n", __func__, path.c_str());
    return true;
}

void chronos_model_pool::entry::unload_locked() {
    if (ctx != nullptr) {
        llama_chronos_free(ctx);
        ctx = nullptr;
    }
    model_path.clear();
}

// ─────────────────────────────────────────────────────────────────────────────
// chronos_model_pool
// ─────────────────────────────────────────────────────────────────────────────

chronos_model_pool::chronos_model_pool(const common_params & params,
                                       server_db_ctx *        db,
                                       size_t                 max_resident)
    : db_(db), max_resident_(max_resident), base_backend_(params.chronos_backend)
{
    // Allow the resident-model cap to be overridden via env (used by the pool
    // eviction stress test to force a low cap without a new CLI flag). A value
    // of 0 is clamped to 1 so at least one collection can be resident.
    if (const char * env = std::getenv("LLAMA_CHRONOS_MAX_RESIDENT")) {
        char * end = nullptr;
        long v = std::strtol(env, &end, 10);
        if (end != env && v >= 0) {
            max_resident_ = (v == 0) ? 1 : (size_t) v;
            LOG_INF("%s: max_resident overridden to %zu via LLAMA_CHRONOS_MAX_RESIDENT\n",
                    __func__, max_resident_);
        }
    }

    // Build S3 model cache if an endpoint is configured (needed by acquire() in Task 6).
    if (!params.s3.endpoint.empty()) {
        s3_config s3_cfg;
        s3_cfg.endpoint   = params.s3.endpoint;
        s3_cfg.region     = params.s3.region;
        s3_cfg.bucket     = params.s3.bucket;
        s3_cfg.access_key = params.s3.access_key;
        s3_cfg.secret_key = params.s3.secret_key;
        s3_cfg.key_prefix = params.s3.key_prefix;

        s3_cache_config cache_cfg;
        cache_cfg.cache_dir      = params.s3.cache_dir;
        cache_cfg.max_cache_bytes = params.s3.cache_max_bytes;

        s3_cache_ = std::make_unique<s3_model_cache>(s3_cfg, cache_cfg);
        LOG_INF("%s: S3 model cache enabled (endpoint=%s)\n", __func__, params.s3.endpoint.c_str());
    }

    // Eagerly create the base entry ("") with the backend configured.
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        entry & base = get_or_create_locked("");
        base.backend_name = params.chronos_backend;
        base.last_used    = now_ms();
    }

    // Load the base model if --chronos-model was supplied.
    if (!params.chronos_model.empty()) {
        if (!load_base(params.chronos_model)) {
            LOG_WRN("%s: failed to load Chronos-2 model, /v1/forecast will return 503\n", __func__);
        }
    }
}

chronos_model_pool::~chronos_model_pool() {
    // entries_ destructor calls entry::~entry() → llama_chronos_free for each.
}

// ─────────────────────────────────────────────────────────────────────────────
// Internal: get-or-create (pool_mtx_ must be held)
// ─────────────────────────────────────────────────────────────────────────────

chronos_model_pool::entry & chronos_model_pool::get_or_create_locked(const std::string & key) {
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        return it->second;
    }
    // Default-construct (ctx=nullptr, last_used=0).
    auto [ins, _] = entries_.emplace(std::piecewise_construct,
                                     std::forward_as_tuple(key),
                                     std::forward_as_tuple());
    ins->second.backend_name = base_backend_;
    return ins->second;
}

// ─────────────────────────────────────────────────────────────────────────────
// Internal: make_lease_locked (pool_mtx_ must be held)
//
// Increments e.leases BEFORE the lease escapes the lock, so the pin is in place
// before any evictor can run — this is the write half of the lease-safe eviction
// invariant. &e.ctx / &e.mtx / &e.is_forecasting are stable (std::map node) and
// the ref keeps this node alive for the lease's lifetime.
// ─────────────────────────────────────────────────────────────────────────────

chronos_model_pool::lease chronos_model_pool::make_lease_locked(entry & e, std::string served) {
    e.leases.fetch_add(1, std::memory_order_acq_rel);
    e.last_used = now_ms();
    lease l;
    l.ctx_ptr      = &e.ctx;
    l.mtx          = &e.mtx;
    l.busy         = &e.is_forecasting;
    l.served_model = std::move(served);
    l.owner_       = &e;
    return l;  // NRVO / move-out: the local is left empty, its dtor no-ops
}

// ─────────────────────────────────────────────────────────────────────────────
// Internal: enforce_lru_locked (pool_mtx_ must be held)
//
// Keeps the number of resident COLLECTION entries (key != "") at or below
// max_resident_ by erasing the least-recently-used entry that has NO outstanding
// lease (leases == 0). Leased entries are skipped (never erased mid-forecast);
// if that leaves us temporarily over the cap, we stop — correctness beats the
// cap. The base entry is never counted or erased.
// ─────────────────────────────────────────────────────────────────────────────

void chronos_model_pool::enforce_lru_locked() {
    for (;;) {
        size_t resident = 0;
        auto   victim   = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->first.empty()) continue;                 // never touch base
            ++resident;
            if (it->second.leases.load(std::memory_order_acquire) > 0) {
                continue;                                    // pinned — cannot evict
            }
            if (victim == entries_.end() ||
                it->second.last_used < victim->second.last_used) {
                victim = it;
            }
        }
        if (resident <= max_resident_ || victim == entries_.end()) {
            break;  // within cap, or nothing evictable (all remaining are leased)
        }
        LOG_INF("%s: LRU-evicting collection entry '%s' (resident=%zu > cap=%zu)\n",
                __func__, victim->first.c_str(), resident, max_resident_);
        // Safe to erase: leases == 0 ⇒ no live lease ⇒ no forecast is using this
        // node's ctx/mtx. The entry dtor frees the ctx.
        entries_.erase(victim);
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// acquire
// ─────────────────────────────────────────────────────────────────────────────

bool chronos_model_pool::acquire(const std::string & collection_id,
                                 lease &              out,
                                 std::string &        err,
                                 int &                http_status)
{
    if (collection_id.empty()) {
        // Fast path: base entry.
        std::lock_guard<std::mutex> lk(pool_mtx_);
        entry & e = get_or_create_locked("");
        out = make_lease_locked(e, "base");
        return true;
    }

    // Non-empty collection_id: verify collection exists in DB, then resolve model.
    if (db_ == nullptr) {
        err         = "collections require a database";
        http_status = 503;
        return false;
    }

    // First verify the collection itself exists before touching the model table.
    json col_row = db_collection_get(db_, collection_id);
    if (col_row.empty()) {
        err         = "unknown collection '" + collection_id + "'";
        http_status = 404;
        return false;
    }

    // Look up the collection's latest 'ready' trained model (T4: WHERE status='ready').
    json model_row = db_chronos_model_latest(db_, collection_id);

    // ── Base-fallback helper ─────────────────────────────────────────────────
    // Any per-collection failure (no row / no S3 cache / resolve / validate /
    // load) must serve the BASE model with a structured warning — never a 500.
    auto lease_base = [&]() {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        entry & e = get_or_create_locked("");
        out = make_lease_locked(e, "base");
    };

    if (model_row.empty()) {
        // No trained model for this collection → base fallback (normal, quiet path).
        LOG_DBG("%s: collection='%s' has no ready trained model; serving base\n",
                __func__, collection_id.c_str());
        lease_base();
        return true;
    }

    const std::string model_id = model_row.value("id",     std::string());
    const std::string s3_uri   = model_row.value("s3_uri", std::string());

    // ── 0. Warm-cache fast path ──────────────────────────────────────────────
    // If this collection's entry is already resident with THIS exact model, lease
    // it immediately: no S3 round-trip, no re-validation, no reload. This is the
    // common steady-state path and keeps the pool fast under load. All fields read
    // here (loaded, model_id) are pool_mtx_-guarded.
    {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        auto it = entries_.find(collection_id);
        if (it != entries_.end() && it->second.loaded && it->second.model_id == model_id) {
            out = make_lease_locked(it->second, "collection:" + collection_id);
            enforce_lru_locked();
            return true;
        }
    }

    if (s3_uri.empty()) {
        LOG_WRN("%s: chronos-serve fallback=base collection='%s' model='%s' reason=empty_s3_uri\n",
                __func__, collection_id.c_str(), model_id.c_str());
        lease_base();
        return true;
    }
    if (!s3_cache_) {
        LOG_WRN("%s: chronos-serve fallback=base collection='%s' model='%s' reason=no_s3_cache "
                "(LLAMA_S3_ENDPOINT unset)\n",
                __func__, collection_id.c_str(), model_id.c_str());
        lease_base();
        return true;
    }

    // Base model path is required to validate a fine-tune against it.
    const std::string base_path = base_model_path();  // locks pool_mtx_ internally
    if (base_path.empty()) {
        LOG_WRN("%s: chronos-serve fallback=base collection='%s' model='%s' reason=no_base_model_loaded\n",
                __func__, collection_id.c_str(), model_id.c_str());
        lease_base();
        return true;
    }

    // ── 1. Resolve (download) the GGUF from S3 — OUTSIDE pool_mtx_ ────────────
    std::string local;
    try {
        local = s3_cache_->resolve(s3_uri);
    } catch (const std::exception & ex) {
        LOG_WRN("%s: chronos-serve fallback=base collection='%s' model='%s' reason=resolve_exception msg=\"%s\"\n",
                __func__, collection_id.c_str(), model_id.c_str(), ex.what());
        lease_base();
        return true;
    }
    {
        struct stat st{};
        if (local.empty() || stat(local.c_str(), &st) != 0 || st.st_size == 0) {
            LOG_WRN("%s: chronos-serve fallback=base collection='%s' model='%s' s3_uri='%s' reason=resolve_failed\n",
                    __func__, collection_id.c_str(), model_id.c_str(), s3_uri.c_str());
            lease_base();
            return true;
        }
    }

    // ── 2. VALIDATE the fine-tune against base — the hard pre-serve gate (T2) ─
    //      Runs on "cpu", freeing both contexts before returning; OUTSIDE pool_mtx_.
    //      Skipped for a path that already validated once (content-addressed cache),
    //      so an evict→reload doesn't pay the double-load validation cost again.
    {
        bool already_validated;
        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            already_validated = validated_paths_.count(local) != 0;
        }
        if (!already_validated) {
            char verr[512] = {0};
            if (!llama_chronos_validate_file(local.c_str(), base_path.c_str(), verr, sizeof(verr))) {
                LOG_WRN("%s: chronos-serve fallback=base collection='%s' model='%s' reason=validation_failed msg=\"%s\"\n",
                        __func__, collection_id.c_str(), model_id.c_str(), verr);
                lease_base();
                return true;
            }
            std::lock_guard<std::mutex> lk(pool_mtx_);
            validated_paths_.insert(local);
        }
    }

    // ── 3. Load into entries_[collection_id] and lease it ────────────────────
    // Pin the entry with a lease BEFORE the heavy load so a concurrent evictor
    // cannot erase it while we load (lease-safe eviction invariant). The load
    // itself runs under the per-entry mtx (serialized vs forecasts / other
    // loaders) but WITHOUT pool_mtx_, so base + other collections stay live.
    {
        std::unique_lock<std::mutex> lk(pool_mtx_);
        entry & e = get_or_create_locked(collection_id);
        out = make_lease_locked(e, "collection:" + collection_id);  // leases++ (pin)
        enforce_lru_locked();                                  // evict OTHER unleased entries
        // Fast re-check under pool_mtx_ (another loader may have finished meanwhile).
        if (e.loaded && e.model_id == model_id) {
            return true;
        }
        lk.unlock();

        // Load (or reload) outside pool_mtx_, serialized on the per-entry mtx.
        // model_path/ctx are e.mtx-guarded; the authoritative "do we need to load"
        // check uses them here.
        bool load_ok = true;
        {
            std::lock_guard<std::mutex> elk(e.mtx);
            if (!(e.is_ready() && e.model_path == local)) {  // re-check under e.mtx
                load_ok = e.load_locked(local);
            }
        }  // release e.mtx BEFORE touching pool_mtx_ (no nested lock)

        // Publish the pool_mtx_-guarded mirror (loaded/model_id) used by the warm
        // fast path. `e` is still valid: our lease pins the node (leases > 0).
        {
            std::lock_guard<std::mutex> lk2(pool_mtx_);
            if (load_ok) {
                e.loaded   = true;
                e.model_id = model_id;
            } else {
                e.loaded = false;
            }
        }

        if (!load_ok) {
            LOG_WRN("%s: chronos-serve fallback=base collection='%s' model='%s' local='%s' reason=load_failed\n",
                    __func__, collection_id.c_str(), model_id.c_str(), local.c_str());
            // Drop our collection lease and serve base instead. Move-assigning
            // `out` releases the collection ref (lock-free) then takes the base
            // ref — the now-unleased, not-ready entry is reclaimed by a later
            // enforce_lru_locked / evict.
            lease_base();
        }
    }
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// evict
// ─────────────────────────────────────────────────────────────────────────────

bool chronos_model_pool::evict(const std::string & collection_id) {
    if (collection_id.empty()) {
        return false;  // base entry is not evictable via this path
    }
    std::lock_guard<std::mutex> lk(pool_mtx_);
    auto it = entries_.find(collection_id);
    if (it == entries_.end()) {
        return true;  // not resident — no-op
    }
    // Lease-safe: never erase a node with an outstanding lease (would dangle a
    // live forecast's ctx_ptr/mtx). leases > 0 ⇒ refuse. is_forecasting is a
    // subset of that, but kept as a belt-and-suspenders check.
    if (it->second.leases.load(std::memory_order_acquire) > 0 ||
        it->second.is_forecasting.load()) {
        return false;  // in use — refuse eviction
    }
    entries_.erase(it);  // leases == 0 ⇒ no lease references this node's mtx/ctx
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────
// base() convenience accessor
// ─────────────────────────────────────────────────────────────────────────────

chronos_model_pool::lease chronos_model_pool::base() {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    entry & e = get_or_create_locked("");
    // &e.ctx is stable: std::map never moves elements on insert/erase of others,
    // and make_lease_locked pins the base node (which is never erased anyway).
    return make_lease_locked(e, "base");
}

// ─────────────────────────────────────────────────────────────────────────────
// base load / unload
// ─────────────────────────────────────────────────────────────────────────────

bool chronos_model_pool::load_base_locked(const std::string & path) {
    // Caller holds the base entry's mtx.
    //
    // LOCK-ORDER NOTE: this function acquires pool_mtx_ while the caller
    // already holds entry[""].mtx, giving order entry.mtx → pool_mtx_.
    // Most other code (base(), acquire(), evict()) takes pool_mtx_ first
    // and never holds both at the same time.  The two orderings are safe
    // here because no function holds pool_mtx_ and then tries to acquire
    // entry[""].mtx (evict() skips the base entry).  If Phase 3 adds a
    // path that holds pool_mtx_ while acquiring the base entry's mtx,
    // re-evaluate this comment and make the lock order consistent.
    std::lock_guard<std::mutex> lk(pool_mtx_);
    entry & e = get_or_create_locked("");
    return e.load_locked(path);
}

bool chronos_model_pool::load_base(const std::string & path) {
    std::unique_lock<std::mutex> pool_lk(pool_mtx_);
    entry & e = get_or_create_locked("");
    pool_lk.unlock();

    std::lock_guard<std::mutex> elk(e.mtx);
    return e.load_locked(path);
}

void chronos_model_pool::unload_base_locked() {
    // Caller holds the base entry's mtx.
    // LOCK-ORDER NOTE: same inversion as load_base_locked — see that function
    // for the full analysis.  Safe for the same reason.
    std::lock_guard<std::mutex> lk(pool_mtx_);
    entry & e = get_or_create_locked("");
    e.unload_locked();
}

void chronos_model_pool::unload_base() {
    std::unique_lock<std::mutex> pool_lk(pool_mtx_);
    entry & e = get_or_create_locked("");
    pool_lk.unlock();

    std::lock_guard<std::mutex> elk(e.mtx);
    e.unload_locked();
}

// ─────────────────────────────────────────────────────────────────────────────
// Query helpers
// ─────────────────────────────────────────────────────────────────────────────

bool chronos_model_pool::base_is_ready() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    auto it = entries_.find("");
    return it != entries_.end() && it->second.is_ready();
}

std::string chronos_model_pool::base_model_path() const {
    std::lock_guard<std::mutex> lk(pool_mtx_);
    auto it = entries_.find("");
    if (it == entries_.end()) return {};
    return it->second.model_path;
}

std::string chronos_model_pool::base_backend() const {
    return base_backend_;
}
