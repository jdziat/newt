// Rank progress reports, generation fencing and group abort (P3c-lib): src/llama-train-progress.*, CPU, no model.
//   report     a rank's report appears, carries the step and the collective it is inside, and keeps ageing-resetting while another thread of the process is blocked
//   silence    a rank killed with SIGKILL goes silent: its report stops advancing (age grows, mono_ns static) while a live rank's keeps moving
//   fencing    a rank of an older generation is refused before it joins; a published generation never goes backwards; a rank that is fenced after it started is told
//              within one interval and stops writing (it cannot overwrite the report of the new generation)
//   abort      a group-abort marker makes every rank of that generation abort its communicator: a rank blocked in a collective returns within a bounded time
//   handshake  a rank of another generation cannot join a group (the data-parallel handshake carries the generation)
#include "llama-dp.h"
#include "llama-tp.h"
#include "llama-train-progress.h"

#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <signal.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <thread>

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static void ms(int n) { std::this_thread::sleep_for(std::chrono::milliseconds(n)); }
static std::string tmpdir() { char t[] = "/tmp/train-progress-XXXXXX"; if (!mkdtemp(t)) abort(); return t; }
static bool wait_for(const std::function<bool()> & f, int timeout_ms) { for (int t = 0; t < timeout_ms; t += 20) { if (f()) return true; ms(20); } return f(); }

static void test_report() {
    const std::string d = tmpdir();
    std::mutex locked;   // stands in for the command layer: a thread of the process is stuck holding it for the whole test
    locked.lock();
    std::thread stuck([&] { std::lock_guard<std::mutex> g(locked); });
    train_progress p(d, 3, 1, 4, 100, nullptr);
    train_progress_report r;
    CHECK(train_progress_read(d, 3, 1, &r));
    CHECK(r.generation == 3 && r.rank == 1 && r.world == 4 && r.pid == (int64_t) getpid() && r.last_step == -1 && r.collective.empty());
    p.set_step(7);
    p.set_collective("reduce_scatter");
    CHECK(wait_for([&] { return train_progress_read(d, 3, 1, &r) && r.last_step == 7 && r.collective == "reduce_scatter"; }, 2000));
    const int64_t m1 = r.mono_ns;
    p.set_collective(nullptr);
    CHECK(wait_for([&] { return train_progress_read(d, 3, 1, &r) && r.collective.empty() && r.mono_ns > m1; }, 2000));
    const double age = train_progress_age_s(d, 3, 1);
    CHECK(age >= 0 && age < 1.0);
    CHECK(train_progress_age_s(d, 3, 2) < 0);   // a rank that never reported
    CHECK(!train_progress_read(d, 4, 1, &r));   // another generation's file does not exist
    locked.unlock(); stuck.join();
    printf("  report: step, collective and a moving clock while a thread of the process is blocked (age %.2fs)\n", age);
}

static void test_silence() {
    const std::string d = tmpdir();
    const pid_t child = fork();
    if (child == 0) {
        train_progress p(d, 1, 1, 2, 100, nullptr);
        p.set_step(3);
        for (;;) pause();
    }
    train_progress alive(d, 1, 0, 2, 100, nullptr);
    train_progress_report a, b;
    CHECK(wait_for([&] { return train_progress_read(d, 1, 1, &a); }, 3000));
    kill(child, SIGKILL);
    int st = 0; waitpid(child, &st, 0);
    ms(100);
    CHECK(train_progress_read(d, 1, 1, &a) && train_progress_read(d, 1, 0, &b));
    const int64_t dead_mono = a.mono_ns, live_mono = b.mono_ns;
    ms(500);
    CHECK(train_progress_read(d, 1, 1, &a) && train_progress_read(d, 1, 0, &b));
    CHECK(a.mono_ns == dead_mono);        // the killed rank's report is frozen
    CHECK(b.mono_ns > live_mono);         // the live rank's keeps moving
    CHECK(train_progress_age_s(d, 1, 1) > 0.4 && train_progress_age_s(d, 1, 0) < 0.4);
    printf("  silence: the SIGKILLed rank's report is frozen (age %.2fs), the live rank's moves (age %.2fs)\n", train_progress_age_s(d, 1, 1), train_progress_age_s(d, 1, 0));
}

static void test_fencing() {
    const std::string d = tmpdir();
    std::string e;
    CHECK(train_generation_publish(d, 5, &e));
    CHECK(train_generation_current(d) == 5);
    CHECK(!train_generation_publish(d, 4, &e));   // never backwards
    CHECK(train_generation_current(d) == 5);
    CHECK(train_generation_publish(d, 5, &e));    // the same generation again is fine (a supervisor restarting)
    CHECK(!train_generation_admit(d, 4, &e) && e.find("stale") != std::string::npos);
    CHECK(train_generation_admit(d, 5, &e));
    CHECK(train_generation_admit(d, 6, &e));

    // fenced while running: told once, stops writing, the new generation's report is untouched
    std::atomic<int> told{0};
    std::string why;
    std::mutex mu;
    train_progress old_rank(d, 5, 0, 1, 100, [&](const std::string & w) { std::lock_guard<std::mutex> g(mu); why = w; ++told; });
    CHECK(wait_for([&] { train_progress_report r; return train_progress_read(d, 5, 0, &r); }, 2000));
    CHECK(train_generation_publish(d, 6, &e));
    train_progress fresh(d, 6, 0, 1, 100, nullptr);
    fresh.set_step(11);
    CHECK(wait_for([&] { return told.load() == 1; }, 2000));
    { std::lock_guard<std::mutex> g(mu); CHECK(why.find("generation 6") != std::string::npos); }
    CHECK(old_rank.fenced());
    train_progress_report r5a, r5b;
    CHECK(train_progress_read(d, 5, 0, &r5a));
    ms(400);
    CHECK(train_progress_read(d, 5, 0, &r5b));
    CHECK(r5a.mono_ns == r5b.mono_ns);   // the fenced rank stopped writing
    CHECK(told.load() == 1);             // told once
    train_progress_report r6;
    CHECK(train_progress_read(d, 6, 0, &r6) && r6.last_step == 11);
    printf("  fencing: stale rank refused, generation monotonic, fenced rank told once and silent, the new generation untouched\n");
}

// a rank blocked in a collective is released by a group abort
static int abort_rank(int rank, int lfd, uint16_t port, const std::string & dir) {
    llama_dp_config c;
    c.rank = rank; c.world = 2; c.timeout_ms = 30000; c.connect_timeout_ms = 10000; c.param_sync = LLAMA_DP_SYNC_NONE; c.generation = 9;
    if (rank == 0) c.listen_fd = lfd; else { close(lfd); c.hub = "127.0.0.1:" + std::to_string(port); }
    llama_dp * dp = llama_dp_create(c);
    if (!dp) return 4;
    train_progress p(dir, 9, rank, 2, 100, [dp](const std::string & w) { llama_dp_abort(dp, w.c_str()); });
    dp->progress = &p;
    int rc = 0;
    if (rank == 1) {
        // blocked in a collective that rank 0 never joins: only the abort can release it before the 30 s timeout
        float v[4] = { 1, 2, 3, 4 };
        const auto t0 = std::chrono::steady_clock::now();
        llama_dp_scope scope(dp, "gradient_allreduce");
        const bool ok = dp->comm->allreduce_sum_f16(v, 4);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "rank 1: the collective returned %d after %.2fs: %s\n", ok, s, dp->comm->last_error().c_str());
        rc = (!ok && s < 10.0) ? 0 : 1;
    } else {
        ms(4000);   // rank 0 never enters the collective
    }
    p.set_collective(nullptr);
    dp->progress = nullptr;
    return rc;
}
static void test_abort() {
    const std::string d = tmpdir();
    uint16_t port = 0; const int lfd = tp_listen(0, &port);
    pid_t pids[2];
    for (int r = 0; r < 2; ++r) { pids[r] = fork(); if (pids[r] == 0) _exit(abort_rank(r, lfd, port, d)); }
    close(lfd);
    train_progress_report rr;
    // rank 1 reports the collective it is blocked in
    CHECK(wait_for([&] { return train_progress_read(d, 9, 1, &rr) && rr.collective == "gradient_allreduce"; }, 5000));
    printf("  abort: rank 1 is blocked in '%s'\n", rr.collective.c_str());
    std::string e;
    CHECK(train_group_abort(d, 9, "supervisor: rank 0 went silent", &e));
    int st[2];
    for (int r = 0; r < 2; ++r) { int s = 0; waitpid(pids[r], &s, 0); st[r] = WIFEXITED(s) ? WEXITSTATUS(s) : 128 + WTERMSIG(s); }
    CHECK(st[1] == 0);
    printf("  abort: the blocked rank was released by the group abort (exit %d)\n", st[1]);
}

// a rank of another generation cannot join the group
static void test_handshake() {
    uint16_t port = 0; const int lfd = tp_listen(0, &port);
    pid_t pids[2];
    for (int r = 0; r < 2; ++r) {
        pids[r] = fork();
        if (pids[r] == 0) {
            llama_dp_config c;
            c.rank = r; c.world = 2; c.timeout_ms = 3000; c.connect_timeout_ms = 3000; c.param_sync = LLAMA_DP_SYNC_NONE; c.generation = r == 0 ? 2 : 1;
            if (r == 0) c.listen_fd = lfd; else { close(lfd); c.hub = "127.0.0.1:" + std::to_string(port); }
            llama_dp * dp = llama_dp_create(c);
            _exit(dp ? 0 : 4);
        }
    }
    close(lfd);
    int st[2];
    for (int r = 0; r < 2; ++r) { int s = 0; waitpid(pids[r], &s, 0); st[r] = WIFEXITED(s) ? WEXITSTATUS(s) : 128 + WTERMSIG(s); }
    CHECK(st[0] == 4 && st[1] == 4);
    printf("  handshake: a rank of generation 1 cannot join generation 2 (exit %d %d)\n", st[0], st[1]);
}

int main() {
    test_abort();       // forks first
    test_handshake();
    test_silence();
    test_report();
    test_fencing();
    if (g_fail) { fprintf(stderr, "test-train-progress: %d check(s) failed\n", g_fail); return 1; }
    printf("test-train-progress: ok\n");
    return 0;
}
