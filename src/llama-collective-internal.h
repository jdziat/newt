#pragma once

// Internal: the request engine shared by the providers of llama-collective.h (one progress thread, FIFO queue, request states).

#include "llama-collective.h"

#include <atomic>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

struct coll_request {
    uint64_t        seq = 0;
    coll_op         op = coll_op::all_reduce;
    coll_topology   topo = coll_topology::star;
    float *         buf = nullptr;            // all_reduce / all_gather / broadcast (bytes)
    const float *   in = nullptr;             // reduce_scatter
    float *         out = nullptr;
    size_t          n = 0;                    // floats (broadcast: bytes)
    int             root = 0;
    std::vector<int64_t> bounds;
    const void *    send_p = nullptr;         // all_to_all_v
    void *          recv_p = nullptr;
    std::vector<int64_t> send_b, recv_b;
    // state (guarded by the engine's mutex)
    coll_status     st = coll_status::pending;
    std::string     err;
};

// Base class: owns the queue and the progress thread; subclasses implement execute().
class coll_engine : public collective_group {
public:
    coll_engine(const coll_config & cfg, const coll_caps & caps);
    ~coll_engine() override;

    int                rank() const override { return cfg_.rank; }
    int                world() const override { return cfg_.world; }
    const coll_caps &  caps() const override { return caps_; }
    uint32_t           generation() const override { return cfg_.generation; }
    uint64_t           sequence() const override { return next_seq_.load(); }
    const std::string & last_error() const override;
    bool               ok() const override { return !broken_.load(); }

    coll_request_ptr enqueue_all_reduce(float * buf, size_t n, coll_topology topo) override;
    coll_request_ptr enqueue_reduce_scatter(const float * in, size_t n, const int64_t * bounds, float * out, coll_topology topo) override;
    coll_request_ptr enqueue_all_gather(float * buf, size_t n, const int64_t * bounds, coll_topology topo) override;
    coll_request_ptr enqueue_broadcast(void * buf, size_t bytes, int root, coll_topology topo) override;
    coll_request_ptr enqueue_all_to_all_v(const void * send, const int64_t * send_bytes, void * recv, const int64_t * recv_bytes, coll_topology topo) override;
    coll_status      wait(const coll_request_ptr & req, int timeout_ms) override;
    coll_status      status(const coll_request_ptr & req) const override;
    std::string      error(const coll_request_ptr & req) const override;
    coll_topology    used_topology(const coll_request_ptr & req) const override;
    void             abort(const char * reason) override;
    counters         stats() const override;

protected:
    // Starts the progress thread; call at the end of the subclass constructor.
    void start();
    // Subclass destructors call this first (while their links exist): breaks the links, joins the progress thread.
    void shutdown();
    // Executes one request on the progress thread; false = failed (set why). Must return within cfg_.op_timeout_ms.
    virtual bool execute(coll_request & r, std::string * why) = 0;
    // Called once, on the first failure or abort, from whichever thread noticed it: shut every link down so peers see it now.
    virtual void break_links(const char * reason) = 0;
    // Chooses the provider for an operation (automatic -> policy; forced -> checked against caps). Returns false + why when unsupported.
    bool resolve_topology(coll_op op, size_t bytes, coll_topology asked, coll_topology * out, std::string * why) const;

    void fail_group(const std::string & why);        // marks broken, records the error, breaks links, fails the queue
    coll_request_ptr submit(coll_request_ptr r, coll_topology asked, size_t bytes);

    coll_config  cfg_;
    coll_caps    caps_;
    std::atomic<uint64_t> next_seq_{0};
    std::atomic<bool>     broken_{false};
    mutable std::mutex    mu_;
    std::condition_variable cv_;
    std::string           err_;
    counters              ctr_;
    mutable std::mutex    ctr_mu_;
    void count_bytes(uint64_t sent, uint64_t recv) { std::lock_guard<std::mutex> l(ctr_mu_); ctr_.bytes_sent += sent; ctr_.bytes_received += recv; }

private:
    void loop();
    std::deque<coll_request_ptr> q_;
    std::thread           th_;
    bool                  stop_ = false;
    bool                  started_ = false;
    bool                  shut_ = false;
    std::atomic<bool>     busy_{false};
};

// providers (llama-collective.cpp / llama-collective-tcp.cpp)
std::unique_ptr<collective_group> coll_star_create(tp_comm * star, const coll_config & cfg, const coll_caps & caps);
std::unique_ptr<collective_group> coll_tcp_create(tp_comm * star, const coll_config & cfg, const coll_caps & agreed, std::string * why);

// All-ranks vote over the star (used while a group is created): every rank passes its own problem ("" = fine); every rank gets the first non-empty problem in rank
// order, or "" when all are fine. Returns false (and *star_err) when the star itself failed. timeout_ms bounds each receive. world == 1 needs no star.
bool coll_vote(tp_comm * star, int rank, int world, const std::string & mine, int timeout_ms, std::string * verdict, std::string * star_err);
// The NCCL provider's group factory body (llama-collective-nccl.cpp).
std::unique_ptr<collective_group> coll_nccl_create_group(tp_comm * star, const coll_config & cfg, std::string * why);
