#include "llama-tp-ops.h"

#include "llama-tp-shard.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>

static inline uint32_t tp_atomic_load_acq(const volatile uint32_t * p) {
#if defined(_MSC_VER)
    return reinterpret_cast<const std::atomic<uint32_t> *>(const_cast<const uint32_t *>(p))->load(std::memory_order_acquire);
#else
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#endif
}

static inline void tp_atomic_store_rel(volatile uint32_t * p, uint32_t v) {
#if defined(_MSC_VER)
    reinterpret_cast<std::atomic<uint32_t> *>(const_cast<uint32_t *>(p))->store(v, std::memory_order_release);
#else
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
#endif
}

static inline void tp_cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#elif defined(__aarch64__) && !defined(_MSC_VER)
    asm volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

static inline void tp_wc_sfence() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_sfence();
#else
    std::atomic_thread_fence(std::memory_order_release);
#endif
}

static int64_t tp_now_us() {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

tp_graph_state::tp_graph_state(tp_comm * comm_, int rank_, int n_ranks_, std::vector<double> shares_, int n_head_) :
    comm(comm_), rank(rank_), n_ranks(n_ranks_), shares(std::move(shares_)), n_head(n_head_) {
    if (shares.empty()) {
        shares.assign((size_t) std::max(1, n_ranks), 1.0);
    }
    sites.resize((size_t) TP_SITE_KINDS * TP_MAX_LAYERS);
    for (int k = 0; k < TP_SITE_KINDS; ++k) {
        for (int l = 0; l < TP_MAX_LAYERS; ++l) {
            tp_site & s = sites[(size_t) k * TP_MAX_LAYERS + l];
            s.st    = this;
            s.kind  = k;
            s.layer = l;
            s.gpu.slot = (k == TP_SITE_ATTN_H2 || k == TP_SITE_FFN_H2) ? 1u : 0u;
        }
    }
    if (const char * v = getenv("LLAMA_TP_CHECK")) {
        check_every = std::max(0, atoi(v));
    }
    // LLAMA_TP_TEST_NAN_AT=<call>[,<rank>] (TEST ONLY, Task 24): rank <rank> (default 0) turns element 0 of its <call>-th all-reduce partial into NaN, once, so the
    // non-finite failure path (one request fails, the group lives on) can be exercised on a running service. Unset = nothing.
    if (const char * v = getenv("LLAMA_TP_TEST_NAN_AT")) {
        char * e = nullptr;
        const long call = strtol(v, &e, 10);
        const long rk   = (e && *e == ',') ? strtol(e + 1, nullptr, 10) : 0;
        if (call >= 0) {
            test_overflow_call.store(call);
            test_overflow_rank.store((int) rk);
            test_overflow_value.store(std::nanf(""));
        }
    }
    if (const char * v = getenv("LLAMA_TP_CHECK_LAYERS")) {
        check_all_layers = strcmp(v, "all") == 0;
    }
    if (const char * v = getenv("LLAMA_TP_PROF")) {
        prof_every = std::max(0, atoi(v));
    }
}

static uint64_t tp_comm_wait_us(tp_graph_state * st) {
    return st->comm ? st->comm->stats().wait_us_total : 0;
}

int64_t tp_prof_decode_begin(tp_graph_state * st) {
    return (st && st->prof_every > 0) ? tp_now_us() : 0;
}

void tp_prof_ubatch(tp_graph_state * st, int n_splits, bool reused, int64_t build_us, int64_t inputs_us, int64_t compute_us) {
    if (!st || st->prof_every <= 0) {
        return;
    }
    auto & w = st->win;
    w.ubatches++;
    w.splits += n_splits;
    w.reused += reused ? 1 : 0;
    w.build_us += build_us;
    w.inputs_us += inputs_us;
    w.compute_us += compute_us;
}

void tp_prof_decode_end(tp_graph_state * st, int64_t t0, int n_tokens) {
    if (!st || st->prof_every <= 0 || t0 == 0) {
        return;
    }
    auto & w = st->win;
    w.decodes++;
    w.tokens += n_tokens;
    w.wall_us += tp_now_us() - t0;
    if (w.decodes < st->prof_every) {
        return;
    }
    const double  d      = (double) w.decodes;
    const int64_t cb_us  = w.ar_us + w.ag_us + w.em_us + w.ck_us;
    // per-decode averages in ms. gpu_ms = compute minus everything spent inside TP callbacks (kernels + split syncs + copies);
    // other_ms = decode wall not in build/inputs/compute (batch setup, memory, logits readback).
    fprintf(stderr,
            "TP_PROF rank=%d decodes=%lld tokens=%lld wall_ms=%.3f ar_calls=%.1f ar_ms=%.3f ar_wait_ms=%.3f ar_sum_ms=%.3f "
            "ag_ms=%.3f ag_wait_ms=%.3f embed_ms=%.3f embed_wait_ms=%.3f check_ms=%.3f splits=%.1f ubatches=%.2f reused=%.2f "
            "build_ms=%.3f inputs_ms=%.3f compute_ms=%.3f gpu_ms=%.3f other_ms=%.3f br_calls=%.1f br_read_ms=%.3f br_comm_ms=%.3f br_write_ms=%.3f\n",
            st->rank, (long long) w.decodes, (long long) w.tokens, w.wall_us / 1000.0 / d, w.ar_calls / d, w.ar_us / 1000.0 / d,
            w.ar_wait_us / 1000.0 / d, (w.ar_us - w.ar_wait_us) / 1000.0 / d, w.ag_us / 1000.0 / d, w.ag_wait_us / 1000.0 / d,
            w.em_us / 1000.0 / d, w.em_wait_us / 1000.0 / d, w.ck_us / 1000.0 / d, w.splits / d, w.ubatches / d, w.reused / d,
            w.build_us / 1000.0 / d, w.inputs_us / 1000.0 / d, w.compute_us / 1000.0 / d, (w.compute_us - cb_us) / 1000.0 / d,
            (w.wall_us - w.build_us - w.inputs_us - w.compute_us) / 1000.0 / d, w.br_calls / d, w.br_read_us / 1000.0 / d,
            w.br_comm_us / 1000.0 / d, w.br_write_us / 1000.0 / d);
    st->prof_decodes_total += w.decodes;
    w = tp_graph_state::prof_window{};
}

tp_site * tp_graph_state::site(int kind, int layer) {
    GGML_ASSERT(kind >= 0 && kind < TP_SITE_KINDS && layer >= 0 && layer < TP_MAX_LAYERS);
    return &sites[(size_t) kind * TP_MAX_LAYERS + layer];
}

void tp_graph_state::fail(const std::string & why) {
    bool first = false;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (err.empty()) {
            err   = why;
            first = true;
        }
    }
    failed.store(true);
    if (first) {
        fprintf(stderr, "[tp rank %d] FAILED: %s\n", rank, why.c_str());
    }
    // a failed rank breaks the group: close the sockets now so peers fail in milliseconds, not at the comm timeout
    if (comm) {
        comm->abort(why.c_str());
    }
}

void tp_graph_state::note_nonfinite(const std::string & why) {
    {
        std::lock_guard<std::mutex> lk(mu);
        if (nonfinite_msg.empty()) {
            nonfinite_msg = why;
        }
    }
    nonfinite.store(true);
}

bool tp_graph_state::take_nonfinite(std::string * why) {
    if (!nonfinite.exchange(false)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (why) {
        *why = nonfinite_msg;
    }
    nonfinite_msg.clear();
    return true;
}

std::string tp_graph_state::error() const {
    std::lock_guard<std::mutex> lk(mu);
    return err;
}

// ---------------------------------------------------------------------------------------------------------------------
// callbacks (compute thread 0 only)
// ---------------------------------------------------------------------------------------------------------------------

static void tp_fail_comm(tp_site * s, const char * what) {
    std::string why = std::string(what) + " (layer " + std::to_string(s->layer) + "): ";
    why += s->st->comm ? s->st->comm->last_error() : std::string("no comm");
    s->st->fail(why);
}

void tp_allreduce_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && ggml_are_same_shape(src, dst));
    float * out = (float *) dst->data;
    memcpy(out, src->data, ggml_nbytes(src));
    if (st->poll_gpu_error() || st->failed.load()) {
        return; // the comm is broken; the context aborts the graph after this node
    }
    // n_tokens comes from dst->ne at call time: the same node serves decode and prefill ubatches
    const size_t n = (size_t) ggml_nelements(dst);
    if (st->test_overflow_call.load() >= 0) { // TEST HOOK (off: no atomic RMW on the hot path)
        const int64_t call = st->test_n_allreduce_seen.fetch_add(1);
        if (call == st->test_overflow_call.load() && st->rank == st->test_overflow_rank.load()) {
            out[0] = st->test_overflow_value.load(); // 1e9: far beyond half range
        }
    }
    const int64_t t0 = tp_now_us();
    const uint64_t w0 = st->prof_every > 0 ? tp_comm_wait_us(st) : 0;
    // wire choice = token count: dst is [n_embd, tokens], so ne[1] > TP_DECODE_MAX_TOKENS is the GPU helper's n > TP_DECODE_MAX_TOKENS * n_embd
    // (it also rejects an n that is not whole rows); every rank sees the same shape, so all ranks pick the same wire
    const bool ok = dst->ne[1] > TP_DECODE_MAX_TOKENS ? st->comm->allreduce_sum_bulk(out, n) : st->comm->allreduce_sum_f16(out, n);
    if (!ok) {
        if (st->comm->overflow_failed()) {
            // the group survives: this reduction's result is zeros, the graph runs on, the decode fails (see tp_graph_state::note_nonfinite)
            st->note_nonfinite(st->comm->last_error() + " (layer " + std::to_string(s->layer) + ")");
            st->comm->clear_overflow();
            memset(out, 0, ggml_nbytes(dst));
            return;
        }
        tp_fail_comm(s, "all-reduce failed");
        return;
    }
    const int64_t dt = tp_now_us() - t0;
    if (st->prof_every > 0) {
        st->win.ar_calls++;
        st->win.ar_us += dt;
        st->win.ar_wait_us += (int64_t) (tp_comm_wait_us(st) - w0);
    }
    s->us += dt;
    s->calls++;
    st->n_allreduce.fetch_add(1);
    st->us_allreduce.fetch_add(dt);
}

// ---------------------------------------------------------------------------------------------------------------------
// split-ubatch reductions on the host path: PUBLISH hands the partial to a helper thread that runs the (blocking) collective,
// WAIT blocks until it is done. One reduction per slot in flight; the helper serves them in publish order, which every rank shares.
// ---------------------------------------------------------------------------------------------------------------------
class tp_async_reducer {
public:
    explicit tp_async_reducer(tp_graph_state * st_) : st(st_), thr([this] { loop(); }) {}
    ~tp_async_reducer() {
        {
            std::lock_guard<std::mutex> lk(m);
            stop = true;
        }
        work_cv.notify_all();
        thr.join();
    }
    // false: the slot still holds an unconsumed reduction (a graph bug) or the group already failed
    bool submit(int slot, const float * src, size_t n, bool bulk, int64_t site) {
        std::lock_guard<std::mutex> lk(m);
        job & j = jobs[slot];
        // a job is written here only while IDLE and read by the helper only while PENDING (after the unlock in loop()), so the
        // helper's unlocked reads of j.buf / j.bulk / j.site never overlap a write: submit refuses a slot that is not IDLE
        if (j.state != IDLE) {
            return false;
        }
        j.buf.assign(src, src + n);
        j.bulk  = bulk;
        j.site  = site;
        j.state = PENDING;
        fifo.push_back(slot);
        work_cv.notify_one();
        return true;
    }
    // blocks until the slot's reduction is done; true = the sum is in out
    bool wait(int slot, float * out, size_t n) {
        std::unique_lock<std::mutex> lk(m);
        job & j = jobs[slot]; // the predicate reads THIS slot only: PENDING (submitted, helper not done) blocks here; IDLE means nothing was submitted
        done_cv.wait(lk, [&] { return j.state == DONE_OK || j.state == DONE_FAIL || j.state == IDLE; });
        const bool ok = j.state == DONE_OK && j.buf.size() == n;
        if (ok) {
            memcpy(out, j.buf.data(), n * sizeof(float));
        }
        j.state = IDLE;
        return ok;
    }

private:
    enum { IDLE, PENDING, DONE_OK, DONE_FAIL };
    struct job { std::vector<float> buf; bool bulk = false; int64_t site = 0; int state = IDLE; };
    void loop() {
        std::unique_lock<std::mutex> lk(m);
        for (;;) {
            work_cv.wait(lk, [&] { return stop || !fifo.empty(); });
            if (stop) {
                return;
            }
            const int slot = fifo.front();
            fifo.pop_front();
            job & j = jobs[slot];
            lk.unlock();
            bool ok = !st->failed.load();
            if (ok) {
                const int64_t t0 = tp_now_us();
                ok = j.bulk ? st->comm->allreduce_sum_bulk(j.buf.data(), j.buf.size()) : st->comm->allreduce_sum_f16(j.buf.data(), j.buf.size());
                if (!ok && st->comm->overflow_failed()) {
                    st->note_nonfinite(st->comm->last_error() + " (split-ubatch site " + std::to_string(j.site) + ")");
                    st->comm->clear_overflow();
                    std::fill(j.buf.begin(), j.buf.end(), 0.0f);
                    ok = true;
                } else if (!ok) {
                    st->fail("all-reduce failed (split-ubatch site " + std::to_string(j.site) + "): " + st->comm->last_error());
                } else {
                    st->n_allreduce.fetch_add(1);
                    st->us_allreduce.fetch_add(tp_now_us() - t0);
                }
            }
            lk.lock();
            j.state = ok ? DONE_OK : DONE_FAIL;
            done_cv.notify_all();
        }
    }
    tp_graph_state *        st;
    std::mutex              m;
    std::condition_variable work_cv, done_cv;
    std::deque<int>         fifo;
    job                     jobs[2];
    bool                    stop = false;
    std::thread             thr; // last: starts running loop() once the members above exist
};

void tp_publish_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src));
    ((float *) dst->data)[0] = 1.0f; // the ticket
    if (st->failed.load()) {
        return;
    }
    if (!st->async) {
        st->async = std::make_unique<tp_async_reducer>(st);
    }
    const size_t n = (size_t) ggml_nelements(src);
    // wire choice = token count, as in tp_allreduce_cb: the partial is [n_embd, tokens], so src->ne[1] > TP_DECODE_MAX_TOKENS is the GPU helper's
    // n > TP_DECODE_MAX_TOKENS * n_embd (it rejects an n that is not whole rows); every rank builds the same graph, so all ranks agree
    if (!st->async->submit((int) s->gpu.slot, (const float *) src->data, n, src->ne[1] > TP_DECODE_MAX_TOKENS, (int64_t) s->kind * TP_MAX_LAYERS + s->layer)) {
        st->fail("split-ubatch publish: staging slot " + std::to_string(s->gpu.slot) + " still in use (layer " + std::to_string(s->layer) + ")");
    }
    s->calls++;
}

void tp_wait_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && ggml_are_same_shape(src, dst));
    const int64_t t0 = tp_now_us();
    bool ok = st->async != nullptr && !st->failed.load();
    if (ok) {
        ok = st->async->wait((int) s->gpu.slot, (float *) dst->data, (size_t) ggml_nelements(dst));
    } else if (st->async) {
        st->async->wait((int) s->gpu.slot, (float *) dst->data, (size_t) ggml_nelements(dst)); // drain: never leave a slot busy
        ok = false;
    }
    if (!ok) {
        memcpy(dst->data, src->data, ggml_nbytes(src)); // the group failed: the context aborts the graph after this node
        if (!st->failed.load()) {
            st->fail("split-ubatch wait: no reduction published for slot " + std::to_string(s->gpu.slot) + " (layer " + std::to_string(s->layer) + ")");
        }
    }
    s->us += tp_now_us() - t0;
}

void tp_embed_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    const size_t bytes = ggml_nbytes(dst);
    if (st->rank == 0) {
        const ggml_tensor * src = dst->src[0];
        GGML_ASSERT(src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && ggml_nbytes(src) == bytes);
        memcpy(dst->data, src->data, bytes);
    } else {
        memset(dst->data, 0, bytes);
    }
    if (st->failed.load()) {
        return;
    }
    const int64_t t0 = tp_now_us();
    const uint64_t w0 = st->prof_every > 0 ? tp_comm_wait_us(st) : 0;
    if (!st->comm->broadcast(dst->data, bytes)) {
        memset(dst->data, 0, bytes);
        tp_fail_comm(s, "embedding broadcast failed");
        return;
    }
    s->us += tp_now_us() - t0;
    if (st->prof_every > 0) {
        st->win.em_calls++;
        st->win.em_us += tp_now_us() - t0;
        st->win.em_wait_us += (int64_t) (tp_comm_wait_us(st) - w0);
    }
    s->calls++;
    if (st->rank == st->test_local_fail_rank.load()) {
        st->test_local_abort.store(true); // TEST HOOK: a failure outside any collective, right after the embed broadcast
    }
}

void tp_allgather_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && src->ne[1] == dst->ne[1]);
    const int64_t V     = dst->ne[0];
    const int64_t n_out = dst->ne[1];
    const int64_t Vl    = src->ne[0];
    float * out = (float *) dst->data;
    // The zero fill of the full-vocab result (~0.6 MB per decode) is only needed on a failure path or for workers (whose
    // result is never read): it is NOT done up front, so it stays off the critical path (workers zero AFTER their send).
    if (st->poll_gpu_error() || st->failed.load()) {
        memset(out, 0, ggml_nbytes(dst));
        return;
    }
    const int64_t t0 = tp_now_us();
    const uint64_t w0 = st->prof_every > 0 ? tp_comm_wait_us(st) : 0;
    const size_t  n_local = (size_t) (Vl * n_out);
    if (st->rank != 0) {
        if (!st->comm->allgather_f16((const float *) src->data, n_local, nullptr, 0, nullptr)) {
            tp_fail_comm(s, "logits all-gather failed");
        }
        memset(out, 0, ggml_nbytes(dst));
        s->us += tp_now_us() - t0;
        s->calls++;
        if (st->prof_every > 0) {
            st->win.ag_calls++;
            st->win.ag_us += tp_now_us() - t0;
            st->win.ag_wait_us += (int64_t) (tp_comm_wait_us(st) - w0);
        }
        return;
    }
    // rank 0: the blocks arrive as [rank0 slice | rank1 slice | ...], each [count_r, n_out]; interleave them per token.
    // One output row (every decode step): the concatenation IS the vocab-ordered row, so gather straight into the result.
    const bool direct = n_out == 1;
    float * gather_to = out;
    if (!direct) {
        st->scratch.resize((size_t) (V * n_out));
        gather_to = st->scratch.data();
    }
    size_t total = 0;
    if (!st->comm->allgather_f16((const float *) src->data, n_local, gather_to, (size_t) (V * n_out), &total)) {
        memset(out, 0, ggml_nbytes(dst));
        tp_fail_comm(s, "logits all-gather failed");
        return;
    }
    if (total != (size_t) (V * n_out)) {
        memset(out, 0, ggml_nbytes(dst));
        st->fail("logits all-gather: got " + std::to_string(total) + " floats, expected " + std::to_string(V * n_out));
        return;
    }
    const tp_tensor_shape full = { { 1, V, 1, 1 }, GGML_TYPE_F32 };
    int64_t block = 0, begin = 0;
    for (int r = 0; r < st->n_ranks; ++r) {
        const tp_shard sh = tp_plan_shard("output.weight", full, r, st->shares, GGML_TYPE_F32, st->n_head, 0, st->n_group, st->has_q4x ? &st->q4x : nullptr);
        GGML_ASSERT(sh.kind == tp_split::VOCAB && sh.begin == begin);
        const int64_t cnt = sh.count;
        if (r == 0 && cnt != Vl) {
            st->fail("logits all-gather: local slice is " + std::to_string(Vl) + " rows, plan says " + std::to_string(cnt));
            return;
        }
        for (int64_t t = 0; t < n_out && !direct; ++t) {
            memcpy(out + t * V + begin, st->scratch.data() + block + t * cnt, (size_t) cnt * sizeof(float));
        }
        block += cnt * n_out;
        begin += cnt;
    }
    s->us += tp_now_us() - t0;
    s->calls++;
    if (st->prof_every > 0) {
        st->win.ag_calls++;
        st->win.ag_us += tp_now_us() - t0;
        st->win.ag_wait_us += (int64_t) (tp_comm_wait_us(st) - w0);
    }
}

static void tp_allgather_topk_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    float *          out = (float *) dst->data;
    if (!st->active() || st->poll_gpu_error() || st->failed.load()) {
        if (st->rank == 0) {
            memset(out, 0, ggml_nbytes(dst));
        }
        return;
    }
    const ggml_tensor * ids_t  = dst->src[0]; // [K, n_out] I32
    const ggml_tensor * vals_t = dst->src[1]; // [K, n_out] F32
    const int64_t       K      = ids_t->ne[0];
    const int64_t       n_out  = ids_t->ne[1];
    const int64_t       V      = dst->ne[0];
    const int64_t       t0     = tp_now_us();
    const uint64_t      w0     = tp_comm_wait_us(st);

    const tp_tensor_shape full = { { 1, V, 1, 1 }, GGML_TYPE_F32 };
    const tp_shard my_sh = tp_plan_shard("output.weight", full, st->rank, st->shares, GGML_TYPE_F32, st->n_head, 0, st->n_group, st->has_q4x ? &st->q4x : nullptr);
    const int32_t  my_beg = (int32_t) my_sh.begin;

    struct kv_pair { int32_t id; float val; };
    static_assert(sizeof(kv_pair) == 8, "kv_pair size");
    const size_t n_pairs = (size_t) (K * n_out);
    std::vector<kv_pair> local_kv(n_pairs);
    for (int64_t t = 0; t < n_out; ++t) {
        const int32_t * id_row  = (const int32_t *)((const char *) ids_t->data  + t * ids_t->nb[1]);
        const float   * val_row = (const float   *)((const char *) vals_t->data + t * vals_t->nb[1]);
        for (int64_t k = 0; k < K; ++k) {
            local_kv[(size_t)(t * K + k)] = { my_beg + id_row[k], val_row[k] };
        }
    }

    if (st->rank != 0) {
        if (!st->comm->send_to(0, local_kv.data(), n_pairs * sizeof(kv_pair))) {
            tp_fail_comm(s, "topk logits send failed");
            return;
        }
        s->us += tp_now_us() - t0;
        s->calls++;
        if (st->prof_every > 0) {
            st->win.ag_calls++;
            st->win.ag_us += tp_now_us() - t0;
            st->win.ag_wait_us += (int64_t) (tp_comm_wait_us(st) - w0);
        }
        return;
    }

    // Fill rank 0 logits with 0xfefefefe (-1.6947395e38f, finite negative so softmax -> 0.0f cleanly)
    memset(out, 0xfe, ggml_nbytes(dst));
    for (int64_t t = 0; t < n_out; ++t) {
        float * dst_row = out + t * V;
        for (int64_t k = 0; k < K; ++k) {
            const kv_pair & p = local_kv[(size_t)(t * K + k)];
            if (p.id >= 0 && p.id < V) {
                dst_row[p.id] = p.val;
            }
        }
    }
    std::vector<kv_pair> rx_kv(n_pairs);
    for (int r = 1; r < st->n_ranks; ++r) {
        if (!st->comm->recv_from(r, rx_kv.data(), n_pairs * sizeof(kv_pair))) {
            tp_fail_comm(s, "topk logits recv failed");
            return;
        }
        for (int64_t t = 0; t < n_out; ++t) {
            float * dst_row = out + t * V;
            for (int64_t k = 0; k < K; ++k) {
                const kv_pair & p = rx_kv[(size_t)(t * K + k)];
                if (p.id >= 0 && p.id < V) {
                    dst_row[p.id] = p.val;
                }
            }
        }
    }
    s->us += tp_now_us() - t0;
    s->calls++;
    if (st->prof_every > 0) {
        st->win.ag_calls++;
        st->win.ag_us += tp_now_us() - t0;
        st->win.ag_wait_us += (int64_t) (tp_comm_wait_us(st) - w0);
    }
}

static uint64_t tp_hash_tensor(const ggml_tensor * t) {
    uint64_t h = 1469598103934665603ull;
    const size_t es = ggml_type_size(t->type);
    GGML_ASSERT(ggml_blck_size(t->type) == 1);
    for (int64_t i3 = 0; i3 < t->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < t->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < t->ne[1]; ++i1) {
                const uint8_t * p = (const uint8_t *) t->data + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
                for (int64_t i0 = 0; i0 < t->ne[0]; ++i0) {
                    const uint8_t * e = p + i0 * t->nb[0];
                    for (size_t b = 0; b < es; ++b) {
                        h = (h ^ e[b]) * 1099511628211ull;
                    }
                }
            }
        }
    }
    return h;
}

void tp_hash_check_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    ((float *) dst->data)[0] = 0.0f;
    const uint64_t call = s->calls++;
    if (st->check_every <= 0 || call % (uint64_t) st->check_every != 0 || st->failed.load()) {
        return;
    }
    const int64_t tck0 = st->prof_every > 0 ? tp_now_us() : 0;
    struct ck_timer { tp_graph_state * st; int64_t t0; ~ck_timer() { if (t0) { st->win.ck_calls++; st->win.ck_us += tp_now_us() - t0; } } } ck_t{ st, tck0 };
    uint64_t h = tp_hash_tensor(dst->src[0]);
    if (st->rank == st->test_corrupt_hash_rank.load()) {
        h ^= 1;
    }
    static const char * names[] = { "embed", "attn", "ffn", "logits", "hidden", "router top-k", "indexer top-k" };
    uint8_t verdict = 0;
    std::string why;
    if (st->rank == 0) {
        for (int r = 1; r < st->n_ranks; ++r) {
            uint64_t hr = 0;
            if (!st->comm->recv_from(r, &hr, sizeof(hr))) {
                tp_fail_comm(s, "consistency check receive failed");
                return;
            }
            if (hr != h && verdict == 0) {
                verdict = 1;
                why = std::string("TP consistency check FAILED: ") + names[s->kind] + " of layer " + std::to_string(s->layer) +
                      " differs on rank " + std::to_string(r) + " (hash " + std::to_string(hr) + ") from rank 0 (hash " + std::to_string(h) + ")";
            }
        }
        if (!st->comm->broadcast(&verdict, 1)) {
            tp_fail_comm(s, "consistency check verdict failed");
            return;
        }
    } else {
        if (!st->comm->send_to(0, &h, sizeof(h)) || !st->comm->broadcast(&verdict, 1)) {
            tp_fail_comm(s, "consistency check exchange failed");
            return;
        }
        if (verdict) {
            why = std::string("TP consistency check FAILED: ") + names[s->kind] + " of layer " + std::to_string(s->layer) +
                  ": rank " + std::to_string(st->rank) + " disagrees with rank 0 (rank 0 reported the mismatch)";
        }
    }
    if (verdict) {
        st->fail(why);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// graph builders
// ---------------------------------------------------------------------------------------------------------------------

static void tp_register_training_backwards();

ggml_tensor * tp_allreduce(ggml_context * ctx, ggml_tensor * partial, tp_graph_state * st, int layer, int kind) {
    GGML_ASSERT(st && st->active() && (kind == TP_SITE_ATTN || kind == TP_SITE_FFN || kind == TP_SITE_ENGRAM));
    GGML_ASSERT(partial->type == GGML_TYPE_F32);
    tp_register_training_backwards();   // the backward (identity) is only read when a backward graph is built over this node
    ggml_tensor * args[1] = { partial };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, partial->ne[0], partial->ne[1], partial->ne[2], partial->ne[3], args, 1,
                                     tp_allreduce_cb, 1, st->site(kind, layer));
    ggml_format_name(r, kind == TP_SITE_ATTN ? "tp_allreduce_attn-%d"
                      : kind == TP_SITE_ENGRAM ? "tp_allreduce_engram-%d"
                      : "tp_allreduce_ffn-%d", layer);
    return r;
}

ggml_tensor * tp_publish(ggml_context * ctx, ggml_tensor * partial, ggml_tensor * prev_ticket, tp_graph_state * st, int layer, int site_kind) {
    GGML_ASSERT(st && st->active() && partial->type == GGML_TYPE_F32);
    GGML_ASSERT(site_kind == TP_SITE_ATTN || site_kind == TP_SITE_FFN || site_kind == TP_SITE_ATTN_H2 || site_kind == TP_SITE_FFN_H2);
    ggml_tensor * args[2] = { partial, prev_ticket };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, 4, 1, 1, 1, args, prev_ticket ? 2 : 1, tp_publish_cb, 1, st->site(site_kind, layer));
    ggml_format_name(r, "tp_publish-%d", layer);
    return r;
}

ggml_tensor * tp_wait(ggml_context * ctx, ggml_tensor * partial, ggml_tensor * ticket, ggml_tensor * anchor, tp_graph_state * st, int layer, int site_kind) {
    GGML_ASSERT(st && st->active() && partial->type == GGML_TYPE_F32 && ticket);
    ggml_tensor * args[3] = { partial, ticket, anchor };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, partial->ne[0], partial->ne[1], partial->ne[2], partial->ne[3], args, anchor ? 3 : 2,
                                     tp_wait_cb, 1, st->site(site_kind, layer));
    ggml_format_name(r, "tp_wait-%d", layer);
    return r;
}

ggml_tensor * tp_embed_broadcast(ggml_context * ctx, ggml_tensor * embd, int64_t n_embd, int64_t n_tokens, tp_graph_state * st, int site, ggml_tensor * after) {
    GGML_ASSERT(st && st->active());
    GGML_ASSERT((st->rank == 0) == (embd != nullptr));
    // rank 0 reads src[0] (the rows to send); the ordering dependency is never read, it only keeps the node behind the previous collectives
    ggml_tensor * args[2] = { embd, after };
    int n_args = 0;
    if (embd) { args[n_args++] = embd; }
    if (after) { args[n_args++] = after; }
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, n_embd, n_tokens, 1, 1, args, n_args, tp_embed_cb, 1,
                                     st->site(TP_SITE_EMBED, site));
    ggml_set_name(r, "tp_embed");
    return r;
}

ggml_tensor * tp_allgather_logits(ggml_context * ctx, ggml_tensor * partial, int64_t n_vocab, tp_graph_state * st) {
    GGML_ASSERT(st && st->active());
    GGML_ASSERT(partial->type == GGML_TYPE_F32 && partial->ne[2] == 1 && partial->ne[3] == 1);
    ggml_tensor * args[1] = { partial };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, n_vocab, partial->ne[1], 1, 1, args, 1, tp_allgather_cb, 1,
                                     st->site(TP_SITE_LOGITS, 0));
    ggml_set_name(r, "tp_allgather_logits");
    return r;
}

ggml_tensor * tp_allgather_topk_logits(ggml_context * ctx, ggml_tensor * top_ids, ggml_tensor * top_vals, int64_t n_vocab, tp_graph_state * st) {
    GGML_ASSERT(st && st->active());
    GGML_ASSERT(top_ids->type == GGML_TYPE_I32 && top_vals->type == GGML_TYPE_F32);
    ggml_tensor * args[2] = { top_ids, top_vals };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, n_vocab, top_ids->ne[1], 1, 1, args, 2, tp_allgather_topk_cb, 1,
                                     st->site(TP_SITE_LOGITS, 0));
    ggml_set_name(r, "tp_allgather_topk_logits");
    return r;
}

ggml_tensor * tp_hash_check(ggml_context * ctx, ggml_tensor * t, tp_graph_state * st, int kind, int layer) {
    GGML_ASSERT(st && st->active() && kind >= TP_SITE_CHECK_HIDDEN && kind <= TP_SITE_CHECK_INDEXER);
    ggml_tensor * args[1] = { t };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, 1, 1, 1, 1, args, 1, tp_hash_check_cb, 1, st->site(kind, layer));
    ggml_format_name(r, "tp_check-%d", layer);
    return r;
}

// ---------------------------------------------------------------------------------------------------------------------
// training: the backward of the collectives (semantics in llama-tp-ops.h)
// ---------------------------------------------------------------------------------------------------------------------

// y = sum over ranks of x: F32 on the wire for any size (the training groups run wire f32, see tp_training_refusal). Used by tp_enter's backward, tp_grad_sum
// and the scalar norm sync.
void tp_reduce_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && ggml_are_same_shape(src, dst));
    memcpy(dst->data, src->data, ggml_nbytes(src));
    if (st->failed.load()) {
        return;
    }
    const int64_t t0 = tp_now_us();
    if (!st->comm->allreduce_sum_bulk((float *) dst->data, (size_t) ggml_nelements(dst))) {
        memset(dst->data, 0, ggml_nbytes(dst));
        tp_fail_comm(s, "training all-reduce failed");
        return;
    }
    s->us += tp_now_us() - t0;
    s->calls++;
}

// identity forward (a copy: the graph allocator must not alias the replicated activation with a node that has its own gradient)
void tp_enter_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    (void) userdata;
    if (ith != 0) {
        return;
    }
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && ggml_are_same_shape(src, dst));
    memcpy(dst->data, src->data, ggml_nbytes(src));
}

// every rank pads its vocab slice into a zero [n_vocab, n_out] block and the blocks are summed: the adds are exact (x + 0), so the result is the vocab-ordered
// logits on EVERY rank and bit-identical across them
void tp_logits_all_cb(ggml_tensor * dst, int ith, int /*nth*/, void * userdata) {
    if (ith != 0) {
        return;
    }
    tp_site *        s  = (tp_site *) userdata;
    tp_graph_state * st = s->st;
    const ggml_tensor * src = dst->src[0];
    GGML_ASSERT(src && src->type == GGML_TYPE_F32 && ggml_is_contiguous(src) && src->ne[1] == dst->ne[1] && src->ne[0] == s->aux1);
    const int64_t V = dst->ne[0], n_out = dst->ne[1], Vl = src->ne[0];
    float * out = (float *) dst->data;
    memset(out, 0, ggml_nbytes(dst));
    for (int64_t t = 0; t < n_out; ++t) {
        memcpy(out + t * V + s->aux0, (const float *) src->data + t * Vl, (size_t) Vl * sizeof(float));
    }
    if (st->failed.load()) {
        return;
    }
    const int64_t t0 = tp_now_us();
    if (!st->comm->allreduce_sum_bulk(out, (size_t) ggml_nelements(dst))) {
        memset(out, 0, ggml_nbytes(dst));
        tp_fail_comm(s, "training logits gather failed");
        return;
    }
    s->us += tp_now_us() - t0;
    s->calls++;
}

static ggml_tensor * tp_f32_contiguous(ggml_context * ctx, ggml_tensor * g) {
    if (g->type != GGML_TYPE_F32) {
        g = ggml_cast(ctx, g, GGML_TYPE_F32);
    }
    return ggml_is_contiguous(g) ? g : ggml_cont(ctx, g);
}

static ggml_tensor * tp_reduce_node(ggml_context * ctx, ggml_tensor * x, tp_graph_state * st, int kind, int index) {
    x = tp_f32_contiguous(ctx, x);
    ggml_tensor * args[1] = { x };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 1, tp_reduce_cb, 1, st->site(kind, index));
    ggml_format_name(r, "tp_reduce-%d", index);
    return r;
}

// backward of tp_allreduce: the gradient of the sum is the gradient of every partial (replicated downstream => identical on all ranks), no communication
static ggml_tensor * tp_allreduce_backward(ggml_context *, ggml_tensor *, ggml_tensor * grad, int src_idx, void *) {
    return src_idx == 0 ? grad : nullptr;
}

// backward of tp_enter: the true gradient of the replicated input is the sum of what flows through each rank's slice
static ggml_tensor * tp_enter_backward(ggml_context * ctx, ggml_tensor * node, ggml_tensor * grad, int src_idx, void * userdata) {
    (void) node;
    if (src_idx != 0) {
        return nullptr;
    }
    tp_site * s = (tp_site *) userdata;
    return tp_reduce_node(ctx, grad, s->st, TP_SITE_TRAIN_ENTER, s->layer);
}

// backward of tp_logits_all: this rank's rows of the (replicated) logits gradient
static ggml_tensor * tp_logits_all_backward(ggml_context * ctx, ggml_tensor * node, ggml_tensor * grad, int src_idx, void * userdata) {
    if (src_idx != 0) {
        return nullptr;
    }
    tp_site * s = (tp_site *) userdata;
    grad = tp_f32_contiguous(ctx, grad);
    GGML_ASSERT(grad->ne[0] == node->ne[0]);
    ggml_tensor * rows = ggml_view_2d(ctx, grad, s->aux1, grad->ne[1], grad->nb[1], (size_t) s->aux0 * sizeof(float));
    return ggml_cont(ctx, rows);
}

static void tp_register_training_backwards() {
    static std::once_flag once;
    std::call_once(once, [] {
        ggml_custom_op_register_backward(tp_allreduce_cb, tp_allreduce_backward);
        ggml_custom_op_register_backward(tp_enter_cb, tp_enter_backward);
        ggml_custom_op_register_backward(tp_logits_all_cb, tp_logits_all_backward);
    });
}

ggml_tensor * tp_enter(ggml_context * ctx, ggml_tensor * x, tp_graph_state * st, int site_index) {
    GGML_ASSERT(st && st->active() && x->type == GGML_TYPE_F32);
    tp_register_training_backwards();
    x = ggml_is_contiguous(x) ? x : ggml_cont(ctx, x);
    ggml_tensor * args[1] = { x };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[1], x->ne[2], x->ne[3], args, 1, tp_enter_cb, 1, st->site(TP_SITE_TRAIN_ENTER, site_index));
    ggml_format_name(r, "tp_enter-%d", site_index);
    return r;
}

ggml_tensor * tp_logits_all(ggml_context * ctx, ggml_tensor * partial, int64_t n_vocab, tp_graph_state * st) {
    GGML_ASSERT(st && st->active() && partial->type == GGML_TYPE_F32 && partial->ne[2] == 1 && partial->ne[3] == 1);
    tp_register_training_backwards();
    partial = ggml_is_contiguous(partial) ? partial : ggml_cont(ctx, partial);
    // this rank's rows in the vocab order: the plan the loader cut output.weight with
    const tp_tensor_shape full = { { 1, n_vocab, 1, 1 }, GGML_TYPE_F32 };
    const tp_shard sh = tp_plan_shard("output.weight", full, st->rank, st->shares, GGML_TYPE_F32, st->n_head, 0, st->n_group, st->has_q4x ? &st->q4x : nullptr);
    GGML_ASSERT(sh.kind == tp_split::VOCAB && sh.count == partial->ne[0] && "tp_logits_all: the local logits are not this rank's vocab slice");
    tp_site * s = st->site(TP_SITE_TRAIN_LOGITS, 0);
    s->aux0 = sh.begin;
    s->aux1 = sh.count;
    ggml_tensor * args[1] = { partial };
    ggml_tensor * r = ggml_custom_4d(ctx, GGML_TYPE_F32, n_vocab, partial->ne[1], 1, 1, args, 1, tp_logits_all_cb, 1, s);
    ggml_set_name(r, "tp_logits_all");
    return r;
}

ggml_tensor * tp_grad_sum(ggml_context * ctx, ggml_tensor * x, tp_graph_state * st, int index) {
    GGML_ASSERT(st && st->active() && x->type == GGML_TYPE_F32);
    return tp_reduce_node(ctx, x, st, TP_SITE_TRAIN_GRAD, index);
}

std::string tp_training_refusal(const tp_graph_state * st) {
    if (!st || !st->active()) {
        return "";
    }
    if (!st->comm->wire_f32() || st->comm->wire_q8()) {
        return "training under tensor parallelism needs the F32 wire on every rank (the gradients and logits would be rounded to F16 / 8 bits by the other wires): start the group with --tp-wire f32";
    }
    if (st->comm->mesh()) {
        return "training under tensor parallelism is only validated on the hub all-reduce: switch LLAMA_TP_MESH off on every rank";
    }
    return "";
}

// mirror of ggml_custom_op_params (ggml-impl.h is not a public header): {fun, n_tasks, userdata} as written by ggml_custom_4d
struct tp_custom_op_params {
    ggml_custom_op_t fun;
    int              n_tasks;
    void *           userdata;
};

int tp_node_kind(const ggml_tensor * node) {
    if (!node || node->op != GGML_OP_CUSTOM) {
        return -1;
    }
    static_assert(sizeof(tp_custom_op_params) <= GGML_MAX_OP_PARAMS, "custom op params must fit op_params");
    tp_custom_op_params p;
    memcpy(&p, node->op_params, sizeof(p));
    if (p.fun == tp_allreduce_cb || p.fun == tp_publish_cb || p.fun == tp_wait_cb || p.fun == tp_embed_cb || p.fun == tp_allgather_cb || p.fun == tp_allgather_topk_cb || p.fun == tp_hash_check_cb ||
        p.fun == tp_enter_cb || p.fun == tp_reduce_cb || p.fun == tp_logits_all_cb) {
        return ((const tp_site *) p.userdata)->kind;
    }
    return -1;
}


// ---------------------------------------------------------------------------------------------------------------------
// GPU all-reduce bridge: one helper thread per rank
// ---------------------------------------------------------------------------------------------------------------------

typedef ggml_vk_tp_bridge_t (*vk_bridge_create_fn)(int, size_t);
typedef void                (*vk_bridge_free_fn)(ggml_vk_tp_bridge_t);
typedef void                (*vk_bridge_host_fn)(ggml_vk_tp_bridge_t, struct ggml_vk_tp_bridge_host *);
typedef void                (*vk_bridge_cap_fn)(ggml_vk_tp_bridge_t, uint32_t);
typedef void                (*vk_register_fn)(ggml_custom_op_t);
typedef void                (*vk_register_split_fn)(ggml_custom_op_t, ggml_custom_op_t);

class tp_gpu_bridge {
public:
    tp_graph_state *        st = nullptr;
    ggml_vk_tp_bridge_t     handle = nullptr;
    vk_bridge_free_fn       free_fn = nullptr;
    ggml_vk_tp_bridge_host  host{};

    std::thread             thr;
    std::atomic<bool>       stop{false};
    std::atomic<uint64_t>   n_done{0};
    int64_t                 n_embd = 0; // row length of every reduction: tokens = n / n_embd

    ~tp_gpu_bridge() {
        stop.store(true);
        if (thr.joinable()) {
            thr.join();
        }
        if (handle && free_fn) {
            free_fn(handle);
        }
    }

    // Copies `n` floats out of write-combined memory with streaming loads on x86 (plain loads are ~20x slower there).
#if (defined(__x86_64__) || defined(__i386__)) && !defined(_MSC_VER)
    __attribute__((target("sse4.1"))) static void read_wc(float * dst, const float * src, size_t n) {
        size_t i = 0;
        for (; i + 4 <= n; i += 4) {
            _mm_storeu_si128((__m128i *) (dst + i), _mm_stream_load_si128((__m128i *) (src + i)));
        }
        for (; i < n; ++i) {
            dst[i] = src[i];
        }
    }
    __attribute__((target("sse4.1"))) static void read_wc_u16(uint16_t * dst, const void * src, size_t n) {
        const uint16_t * s = (const uint16_t *) src;
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            _mm_storeu_si128((__m128i *) (dst + i), _mm_stream_load_si128((__m128i *) (s + i)));
        }
        for (; i < n; ++i) {
            dst[i] = s[i];
        }
    }
#else
    static void read_wc(float * dst, const float * src, size_t n) {
        memcpy(dst, src, n * sizeof(float));
    }
    static void read_wc_u16(uint16_t * dst, const void * src, size_t n) {
        memcpy(dst, src, n * sizeof(uint16_t));
    }
#endif

    void run() {
        std::vector<float> buf;
        buf.resize(host.capacity_bytes / sizeof(float));
        std::vector<uint16_t> buf16;
        buf16.resize(host.capacity_bytes / sizeof(uint16_t));
        // the bridge allocates 4 * capacity bytes laid out [stage0|result0|stage1|result1] (ggml_backend_vk_tp_bridge_create), so slot 1's
        // stage starts at 2 * capacity and its result at 3 * capacity: both regions end inside the buffer
        const size_t slot_stride = 2 * host.capacity_bytes / sizeof(float); // floats between slot s's stage and slot s + 1's
        uint32_t seq = 0;
        uint32_t done[2] = { 0, 0 }; // completed split-mode reductions per slot (the GPU's WAIT target)
        int64_t  last_active = tp_now_us();
        while (!stop.load(std::memory_order_relaxed)) {
            // pub_seq counts publishes; split mode can have two outstanding before this thread looks, so serve every entry in order
            // (the ring holds 4, and the GPU never has more than 2 unanswered: a slot is reused only after its WAIT)
            const uint32_t v = tp_atomic_load_acq(host.pub_seq);
            if (v == seq) {
                // hot for 25 ms after the last reduction (covers DFlash2/DDTree drafting between verify steps), then 100 us naps while idle
                if ((++idle_polls & 0x3ff) == 0 && tp_now_us() - last_active > 25000) {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                } else {
                    tp_cpu_pause();
                }
                continue;
            }
            idle_polls = 0;
            const int64_t t0 = tp_now_us();
            // the request is the ring entry of this sequence number (written by the GPU before it bumped pub_seq)
            const volatile uint32_t * ent = host.ring + 3 * ((seq + 1) & 3);
            const size_t   n     = ent[0];
            const uint32_t site  = ent[1];
            const uint32_t slotw = ent[2]; // 0x80000000 = fused F32, 0xC0000000 = fused F16, 0/1 = split F32
            const bool     fused  = (slotw & 0x80000000u) != 0;
            const bool     is_f16 = (slotw & 0x40000000u) != 0;
            const uint32_t slot   = fused ? 0 : (slotw & 1u);
            if (n == 0 || n * sizeof(float) > host.capacity_bytes ||
                (fused ? (slotw != 0x80000000u && slotw != 0xC0000000u) : slotw > 1)) {
                fail_group("GPU all-reduce: bad request (" + std::to_string(n) + " elements, slot word " + std::to_string(slotw) + ")");
                return;
            }
            if (n_embd > 0 && n % (size_t) n_embd != 0 && (n & 3u) != 0) {
                fail_group("GPU all-reduce: " + std::to_string(n) + " elements is not a multiple of 4 or row length " + std::to_string(n_embd));
                return;
            }
            const int64_t t_rd0 = st->prof_every > 0 ? tp_now_us() : 0;
            uint16_t * f16_in = nullptr;
            if (is_f16) {
                f16_in = st->comm->rdma_tx_buf(n);
                if (!f16_in) {
                    f16_in = buf16.data();
                }
                read_wc_u16(f16_in, host.stage + slot * slot_stride, n);
            } else {
                read_wc(buf.data(), host.stage + slot * slot_stride, n);
            }
            const int64_t t_rd1 = st->prof_every > 0 ? tp_now_us() : 0;
            if (st->failed.load()) {
                fail_group(st->error().empty() ? std::string("group failed") : st->error());
                return;
            }
            if (st->test_overflow_call.load() >= 0) {
                const int64_t call = st->test_n_allreduce_seen.fetch_add(1);
                if (call == st->test_overflow_call.load() && st->rank == st->test_overflow_rank.load()) {
                    if (is_f16) {
                        f16_in[0] = 0x7c00u; // +Inf in IEEE F16
                    } else {
                        buf[0] = st->test_overflow_value.load();
                    }
                }
            }
            const uint64_t w0 = st->prof_every > 0 ? tp_comm_wait_us(st) : 0;
            const bool bulk = n > (size_t) TP_DECODE_MAX_TOKENS * (size_t) n_embd;
            bool ok = false;
            if (is_f16) {
                uint16_t * res16 = (uint16_t *) (host.result + slot * slot_stride);
                ok = st->comm->allreduce_sum_f16_raw(f16_in, res16, n);
                if (!ok && st->comm->overflow_failed()) {
                    st->note_nonfinite(st->comm->last_error() + " (GPU all-reduce site " + std::to_string(site) + ")");
                    st->comm->clear_overflow();
                    memset(res16, 0, n * sizeof(uint16_t));
                    ok = true;
                }
            } else {
                ok = bulk ? st->comm->allreduce_sum_bulk(buf.data(), n) : st->comm->allreduce_sum_f16(buf.data(), n);
                if (!ok && st->comm->overflow_failed()) {
                    // Task 24: every rank failed THIS collective (the hub's verdict) and the links are intact. The GPU is spinning on the result, so it gets zeros
                    // and the graph runs on; the decode fails once it is done and the group stays up
                    st->note_nonfinite(st->comm->last_error() + " (GPU all-reduce site " + std::to_string(site) + ")");
                    st->comm->clear_overflow();
                    std::fill(buf.begin(), buf.begin() + (std::ptrdiff_t) n, 0.0f);
                    ok = true;
                }
            }
            if (!ok) {
                fail_group("GPU all-reduce failed (site " + std::to_string(site) + "): " + st->comm->last_error());
                return;
            }
            const int64_t t_cm1 = st->prof_every > 0 ? tp_now_us() : 0;
            if (!is_f16) {
                memcpy(host.result + slot * slot_stride, buf.data(), n * sizeof(float));
            }
            tp_wc_sfence(); // the result sits in write-combined memory: drain it before the flag store (x86 WC stores are not ordered by release)
            if (fused) {
                tp_atomic_store_rel(host.res_seq, seq + 1);
            } else {
                // the split-mode WAIT compares res_done[slot] with that slot's own publish count (pub_cnt0 / pub_cnt1), same unit as done[slot]
                tp_atomic_store_rel(host.res_done + slot, ++done[slot]);
            }
            seq++;
            const int64_t dt = tp_now_us() - t0;
            if (site < (uint32_t) st->sites.size()) {
                st->sites[site].us += dt;
                st->sites[site].calls++;
            }
            if (st->prof_every > 0) {
                st->win.ar_calls++;
                st->win.ar_us += dt;
                st->win.ar_wait_us += (int64_t) (tp_comm_wait_us(st) - w0);
                st->win.br_calls++;
                st->win.br_read_us += t_rd1 - t_rd0;
                st->win.br_comm_us += t_cm1 - t_rd1;
                st->win.br_write_us += tp_now_us() - t_cm1;
            }
            st->n_allreduce.fetch_add(1);
            st->us_allreduce.fetch_add(dt);
            n_done.fetch_add(1);
            last_active = tp_now_us();
        }
    }

    // a failed collective: tell the GPU (so its bounded spin returns now, not at the cap) and break the group
    void fail_group(const std::string & why) {
        tp_wc_sfence();
        tp_atomic_store_rel(host.res_seq, 0xFFFFFFFFu);
        st->fail(why);
    }

private:
    uint32_t idle_polls = 0;
};

bool tp_graph_state::poll_gpu_error() {
    if (!gpu) {
        return false;
    }
    const uint32_t e = tp_atomic_load_acq(gpu->host.err);
    if (e != 0 && !failed.load()) {
        fail(e == 1 ? "GPU all-reduce timed out waiting for the peers (spin cap reached)" : "GPU all-reduce: the helper thread reported a failure");
    }
    return e != 0;
}

bool tp_gpu_enable_index(tp_graph_state * st, int vk_device, int64_t n_embd, int max_tokens) {
    if (!st || !st->active() || st->gpu) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_reg_by_name(GGML_VK_NAME);
    if (!reg) {
        return false;
    }
    auto create = (vk_bridge_create_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_bridge_create");
    auto free_f = (vk_bridge_free_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_bridge_free");
    auto get_h  = (vk_bridge_host_fn)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_bridge_get_host");
    auto cap_f  = (vk_bridge_cap_fn)    ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_bridge_set_spin_cap");
    auto regop  = (vk_register_fn)      ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_register_op");
    if (!create || !free_f || !get_h || !cap_f || !regop) {
        return false;
    }
    ggml_vk_tp_bridge_t h = create(vk_device, (size_t) n_embd * (size_t) std::max(1, max_tokens) * sizeof(float));
    if (!h) {
        fprintf(stderr, "[tp rank %d] GPU all-reduce unavailable (no host-visible device-coherent memory): CPU callbacks\n", st->rank);
        return false;
    }
    if (const char * c = getenv("LLAMA_TP_GPU_AR_SPIN_CAP")) {
        if (atoll(c) > 0) {
            cap_f(h, (uint32_t) atoll(c));
        }
    }
    if (auto set_f16 = (vk_bridge_cap_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_bridge_set_f16")) {
        const char * ff16 = getenv("LLAMA_TP_FAST_F16");
        if (st->comm && !st->comm->wire_f32() && (!ff16 || ff16[0] != '0')) {
            const uint32_t max_f16 = (uint32_t) std::min<int64_t>(32768, TP_DECODE_MAX_TOKENS * std::max<int64_t>(1, n_embd));
            set_f16(h, max_f16);
        }
    }
    auto b = std::make_unique<tp_gpu_bridge>();
    b->st      = st;
    b->n_embd  = n_embd;
    b->handle  = h;
    b->free_fn = free_f;
    get_h(h, &b->host);
    regop(tp_allreduce_cb);
    // split-ubatch nodes (an older backend without the entry point simply leaves them on the CPU path)
    auto regsplit = (vk_register_split_fn) ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_tp_register_split_ops");
    if (regsplit) {
        regsplit(tp_publish_cb, tp_wait_cb);
    }
    for (int k : { (int) TP_SITE_ATTN, (int) TP_SITE_FFN, (int) TP_SITE_ATTN_H2, (int) TP_SITE_FFN_H2 }) {
        for (int l = 0; l < TP_MAX_LAYERS; ++l) {
            tp_site * s = st->site(k, l);
            s->gpu.bridge = h;
            s->gpu.site   = (uint32_t) (k * TP_MAX_LAYERS + l);
        }
    }
    tp_gpu_bridge * raw = b.get();
    st->gpu = std::move(b);
    raw->thr = std::thread([raw] { raw->run(); });
    fprintf(stderr, "[tp rank %d] GPU-resident all-reduce enabled (Vulkan device %d, up to %d tokens)\n", st->rank, vk_device, max_tokens);
    return true;
}

bool tp_gpu_enable(tp_graph_state * st, ggml_backend_dev_t dev, int64_t n_embd, int max_tokens) {
    const char * env = getenv("LLAMA_TP_GPU_AR");
    if (env && env[0] == '0') {
        return false;
    }
    if (!st || !dev) {
        return false;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    if (!reg || strcmp(ggml_backend_reg_name(reg), GGML_VK_NAME) != 0) {
        return false;
    }
    const char * name = ggml_backend_dev_name(dev); // "Vulkan<N>"
    const size_t pl = strlen(GGML_VK_NAME);
    if (strncmp(name, GGML_VK_NAME, pl) != 0 || name[pl] < '0' || name[pl] > '9') {
        return false;
    }
    return tp_gpu_enable_index(st, atoi(name + pl), n_embd, max_tokens);
}

tp_graph_state::~tp_graph_state() = default;
