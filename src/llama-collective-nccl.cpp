#include "llama-collective-nccl.h"
#include "llama-collective-internal.h"

#include "llama-tp.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>

// =====================================================================================================================================
// backend selection
// =====================================================================================================================================

static std::mutex g_be_mu;
static std::shared_ptr<coll_nccl_backend> g_be;
static bool g_be_set = false;   // true once a test (or anything) chose; false = use the built-in default

void coll_nccl_set_backend(std::shared_ptr<coll_nccl_backend> b) {
    std::lock_guard<std::mutex> l(g_be_mu);
    g_be = std::move(b);
    g_be_set = true;
}

std::shared_ptr<coll_nccl_backend> coll_nccl_get_backend() {
    std::lock_guard<std::mutex> l(g_be_mu);
    if (!g_be_set) {
#ifdef LLAMA_HAVE_NCCL
        g_be = coll_nccl_make_real_backend();
#endif
        g_be_set = true;
    }
    return g_be;
}

static int64_t mono_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// =====================================================================================================================================
// the group
// =====================================================================================================================================

namespace {

class coll_nccl_group final : public coll_engine {
public:
    coll_nccl_group(const coll_config & cfg, const coll_caps & caps, std::shared_ptr<coll_nccl_backend> be, coll_nccl_backend::comm * c)
        : coll_engine(cfg, caps), be_(std::move(be)), comm_(c) {
        start();
    }
    ~coll_nccl_group() override {
        shutdown();   // joins the progress thread (a busy one is woken through break_links -> abort_req_)
        if (comm_) {
            if (abort_req_.load()) be_->abort(comm_); else be_->destroy(comm_);
            comm_ = nullptr;
        }
    }

protected:
    // May run on any thread: only raises the flag. The progress thread is the only one that calls into the communicator, so there is no abort-vs-poll race.
    void break_links(const char *) override { abort_req_ = true; }

    bool execute(coll_request & r, std::string * why) override {
        if (!comm_) { *why = "NCCL communicator is gone"; return false; }
        std::string e;
        auto bad = [&](const char * what) { *why = std::string("NCCL ") + what + " failed: " + e; return false; };
        if (abort_req_.load()) { *why = "aborted"; abort_comm(); return false; }
        const int world = cfg_.world, rank = cfg_.rank;
        switch (r.op) {
            case coll_op::all_reduce: {
                if (r.n == 0) return true;
                if (!device(r.buf, why, "all-reduce buffer")) return false;
                if (!be_->all_reduce(comm_, r.buf, r.n, &e)) return bad("all-reduce");
                count_bytes(r.n * 4, r.n * 4);
                break;
            }
            case coll_op::reduce_scatter: {
                if (r.n == 0) return true;
                const int64_t mine = r.bounds[(size_t) rank + 1] - r.bounds[(size_t) rank];
                if (!device(r.in, why, "reduce-scatter input")) return false;
                if (mine > 0 && !device(r.out, why, "reduce-scatter output")) return false;
                if (equal_slices(r.bounds, world)) {
                    if (!be_->reduce_scatter_equal(comm_, r.in, r.out, (size_t) mine, &e)) return bad("reduce-scatter");
                } else {
                    // uneven or empty slices: one reduce per non-empty slice onto the rank that owns it, in one group (a zero-length slice issues no call on any rank)
                    if (!be_->group_begin(comm_, &e)) return bad("group start");
                    for (int k = 0; k < world; ++k) {
                        const int64_t a = r.bounds[(size_t) k], b = r.bounds[(size_t) k + 1];
                        if (b <= a) continue;
                        if (!be_->reduce(comm_, r.in + a, r.out, (size_t) (b - a), k, &e)) { be_->group_end(comm_, &e); return bad("reduce"); }
                    }
                    if (!be_->group_end(comm_, &e)) return bad("group end");
                }
                count_bytes(r.n * 4, (size_t) mine * 4);
                break;
            }
            case coll_op::all_gather: {
                if (r.n == 0) return true;
                if (!device(r.buf, why, "all-gather buffer")) return false;
                if (equal_slices(r.bounds, world)) {
                    const int64_t per = r.bounds[1] - r.bounds[0];
                    if (!be_->all_gather_equal(comm_, r.buf + r.bounds[(size_t) rank], r.buf, (size_t) per, &e)) return bad("all-gather");
                } else {
                    // in-place broadcast of every non-empty slice from its owner
                    if (!be_->group_begin(comm_, &e)) return bad("group start");
                    for (int k = 0; k < world; ++k) {
                        const int64_t a = r.bounds[(size_t) k], b = r.bounds[(size_t) k + 1];
                        if (b <= a) continue;
                        if (!be_->broadcast(comm_, r.buf + a, (size_t) (b - a) * sizeof(float), k, &e)) { be_->group_end(comm_, &e); return bad("broadcast"); }
                    }
                    if (!be_->group_end(comm_, &e)) return bad("group end");
                }
                count_bytes((size_t) (r.bounds[(size_t) rank + 1] - r.bounds[(size_t) rank]) * 4, r.n * 4);
                break;
            }
            case coll_op::broadcast: {
                if (r.n == 0) return true;
                if (!device(r.buf, why, "broadcast buffer")) return false;
                if (!be_->broadcast(comm_, r.buf, r.n, r.root, &e)) return bad("broadcast");
                count_bytes(rank == r.root ? r.n : 0, rank == r.root ? 0 : r.n);
                break;
            }
            case coll_op::all_to_all_v: {
                // one group of ncclSend / ncclRecv, a pair per peer that exchanges bytes (a zero-byte pair issues no call on either side: the counts agree by contract), the own block a
                // device copy. Offsets are the prefix sums of the counts (packed by destination / by source).
                std::vector<size_t> so((size_t) world + 1, 0), ro((size_t) world + 1, 0);
                for (int k = 0; k < world; ++k) { so[(size_t) k + 1] = so[(size_t) k] + (size_t) r.send_b[(size_t) k]; ro[(size_t) k + 1] = ro[(size_t) k] + (size_t) r.recv_b[(size_t) k]; }
                if (r.send_b[(size_t) rank] != r.recv_b[(size_t) rank]) { *why = "all_to_all_v: this rank's own send and receive blocks differ in size"; return false; }
                if (so[(size_t) world] > 0 && !device(r.send_p, why, "all-to-all send buffer")) return false;
                if (ro[(size_t) world] > 0 && !device(r.recv_p, why, "all-to-all receive buffer")) return false;
                const char * sp = (const char *) r.send_p;
                char *       rp = (char *) r.recv_p;
                if (!be_->group_begin(comm_, &e)) return bad("group start");
                for (int k = 0; k < world; ++k) {
                    if (k == rank) {
                        if (r.send_b[(size_t) k] > 0 && !be_->copy_device(comm_, rp + ro[(size_t) k], sp + so[(size_t) k], (size_t) r.send_b[(size_t) k], &e)) { be_->group_end(comm_, &e); return bad("device copy"); }
                        continue;
                    }
                    if (r.send_b[(size_t) k] > 0 && !be_->send(comm_, sp + so[(size_t) k], (size_t) r.send_b[(size_t) k], k, &e)) { be_->group_end(comm_, &e); return bad("send"); }
                    if (r.recv_b[(size_t) k] > 0 && !be_->recv(comm_, rp + ro[(size_t) k], (size_t) r.recv_b[(size_t) k], k, &e)) { be_->group_end(comm_, &e); return bad("recv"); }
                }
                if (!be_->group_end(comm_, &e)) return bad("group end");
                count_bytes(so[(size_t) world] - (size_t) r.send_b[(size_t) rank], ro[(size_t) world] - (size_t) r.recv_b[(size_t) rank]);
                break;
            }
        }
        return wait_done(why);
    }

private:
    static bool equal_slices(const std::vector<int64_t> & b, int world) {
        const int64_t per = b[1] - b[0];
        if (per <= 0) return false;
        for (int k = 0; k < world; ++k) if (b[(size_t) k + 1] - b[(size_t) k] != per) return false;
        return true;
    }

    bool device(const void * p, std::string * why, const char * what) {
        if (p && be_->is_device_ptr(p)) return true;
        *why = std::string("NCCL ") + what + " is not device memory: this provider never stages through the host";
        return false;
    }

    void abort_comm() {
        if (comm_) { be_->abort(comm_); comm_ = nullptr; }
    }

    // Waits for the stream; aborts the communicator on error, timeout or an abort request. Never waits longer than op_timeout_ms.
    bool wait_done(std::string * why) {
        const int64_t deadline = mono_ms() + cfg_.op_timeout_ms;
        for (int spin = 0;; ++spin) {
            if (abort_req_.load()) { *why = "aborted"; abort_comm(); return false; }
            std::string e;
            const int s = be_->poll(comm_, &e);
            if (s == 1) return true;
            if (s < 0) { *why = "NCCL operation failed: " + e; abort_comm(); return false; }
            if (mono_ms() > deadline) {
                *why = "NCCL operation did not finish in " + std::to_string(cfg_.op_timeout_ms) + " ms (a rank died or froze?): communicator aborted";
                abort_comm();
                return false;
            }
            if (spin < 2000) std::this_thread::yield(); else std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }

    std::shared_ptr<coll_nccl_backend> be_;
    coll_nccl_backend::comm * comm_;
    std::atomic<bool> abort_req_{false};
};

} // namespace

// =====================================================================================================================================
// creation: unique id over the star, join, vote
// =====================================================================================================================================

std::unique_ptr<collective_group> coll_nccl_create_group(tp_comm * star, const coll_config & cfg, std::string * why) {
    auto err = [&](const std::string & m) -> std::unique_ptr<collective_group> { if (why) *why = m; return nullptr; };
    auto be = coll_nccl_get_backend();
    if (!be) return err("no NCCL backend");
    const int world = cfg.world, rank = cfg.rank;
    const int vote_ms = cfg.connect_timeout_ms + 15000;
    const size_t idb = be->unique_id_bytes();

    // rank 0 makes the id and sends it (with an ok byte) to every rank
    std::vector<unsigned char> msg(1 + idb, 0);
    if (rank == 0) {
        std::string e;
        if (be->make_unique_id(msg.data() + 1, &e)) msg[0] = 1;
        else snprintf((char *) msg.data() + 1, idb, "%s", e.c_str());   // the reason travels in the id slot
    }
    if (world > 1) {
        star->set_timeout_ms(vote_ms);
        if (!star->broadcast(msg.data(), msg.size())) return err("NCCL unique-id exchange failed: " + star->last_error());
    }
    if (!msg[0]) return err("rank 0 could not create the NCCL unique id: " + std::string((const char *) msg.data() + 1, strnlen((const char *) msg.data() + 1, idb)));

    std::string e;
    coll_nccl_backend::comm * c = be->init_rank(world, rank, cfg.cuda_device, msg.data() + 1, cfg.connect_timeout_ms, &e);
    std::string mine = c ? "" : ("rank " + std::to_string(rank) + ": " + e);
    std::string verdict = mine, serr;
    if (!coll_vote(star, rank, world, mine, vote_ms, &verdict, &serr)) {
        if (c) be->abort(c);
        return err("NCCL init vote failed: " + serr);
    }
    if (!verdict.empty()) {
        if (c) be->abort(c);
        return err("NCCL requested but could not initialise: " + verdict);
    }

    coll_caps caps;
    caps.star = caps.mesh = caps.ring = caps.tree = false;
    caps.nccl = true;
    caps.device_buffers = true;
    return std::make_unique<coll_nccl_group>(cfg, caps, std::move(be), c);
}

static bool nccl_default_available(std::string * why) {
    auto be = coll_nccl_get_backend();
    if (!be) {
        if (why) *why = "this binary was built without NCCL (configure with -DLLAMA_NCCL=ON)";
        return false;
    }
    return be->available(why);
}

static std::unique_ptr<collective_group> nccl_default_create(tp_comm * star, const coll_config & cfg, std::string * why) {
    return coll_nccl_create_group(star, cfg, why);
}

const coll_nccl_factory * coll_nccl_default_factory() {
    static const coll_nccl_factory f = { "nccl", nccl_default_available, nccl_default_create };
    return &f;
}
