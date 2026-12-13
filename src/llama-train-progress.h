#pragma once

// Rank progress reports, generation fencing and group abort of a distributed training run (P3c-lib of the robust-platform plan). LIBRARY ONLY: nothing here decides
// to restart anything (that is the supervisor, P5).
//
// A supervisor (or an operator) needs to know whether a rank is alive and where it is, WITHOUT asking the rank over the training communicator (which is busy, or locked
// by the command layer, while a step runs). So every rank has a small reporter thread that writes <dir>/g<generation>-rank<R>.progress atomically every interval:
//
//     { "generation": G, "rank": R, "world": W, "pid": P, "last_step": S, "collective": "reduce_scatter", "mono_ns": ..., "wall_ns": ... }
//
// last_step is the last COMPLETED optimizer step, collective the one the rank is inside now ("" between collectives). The reader judges liveness from the file's age
// (wall clock) and from mono_ns advancing between two reads.
//
// Fencing: <dir>/generation holds the newest generation the supervisor has published (train_generation_publish, monotonic). A rank of an OLDER generation
//   * is refused by train_generation_admit before it opens anything,
//   * learns it is fenced from its reporter thread within one interval (the callback fires once; the reporter stops writing),
//   * cannot overwrite the reports of the new generation, because the file name carries the generation.
// The training group's handshake also carries the generation (llama_dp_config::generation), so a stale rank cannot join a new group's connections.
//
// Group abort: train_group_abort writes <dir>/abort-g<generation>; every reporter of that generation notices it and calls the abort callback (finetune wires it to
// tp_comm::abort, which unblocks every collective on that rank). The supervisor aborts a group whose rank went silent and then starts the next generation.

#include <atomic>
#include <cstdint>
#include <functional>
#include <string>
#include <thread>

struct train_progress_report {
    uint64_t    generation = 0;
    int         rank = -1;
    int         world = 0;
    int64_t     pid = 0;
    int64_t     last_step = -1;
    std::string collective;
    int64_t     mono_ns = 0;
    int64_t     wall_ns = 0;
};

// ---- supervisor side ----
bool     train_generation_publish(const std::string & dir, uint64_t generation, std::string * err);   // refuses a generation lower than the published one
uint64_t train_generation_current(const std::string & dir);                                            // 0 when none is published
bool     train_progress_read(const std::string & dir, uint64_t generation, int rank, train_progress_report * out);
// seconds since the file of that rank was last written (wall clock), or < 0 when there is none
double   train_progress_age_s(const std::string & dir, uint64_t generation, int rank);
bool     train_group_abort(const std::string & dir, uint64_t generation, const std::string & reason, std::string * err);

// ---- rank side ----
// false (with the reason) when `generation` is older than the published one: the caller must exit before it joins anything
bool train_generation_admit(const std::string & dir, uint64_t generation, std::string * err);

class train_progress {
public:
    // starts the reporter thread. `on_abort` is called (once, from the reporter thread) with the reason when the group of this generation is aborted or this rank is
    // fenced by a newer generation; it must be quick and thread-safe (tp_comm::abort is).
    train_progress(const std::string & dir, uint64_t generation, int rank, int world, int interval_ms, std::function<void(const std::string &)> on_abort);
    ~train_progress();
    train_progress(const train_progress &) = delete;
    train_progress & operator=(const train_progress &) = delete;

    void set_step(int64_t completed_steps) { step_.store(completed_steps); }
    void set_collective(const char * name);   // nullptr / "" = none
    bool fenced() const { return fenced_.load(); }
    void write_now();                          // a report right now (tests, shutdown)

private:
    void loop();
    std::string dir_;
    uint64_t gen_; int rank_, world_, interval_ms_;
    std::function<void(const std::string &)> on_abort_;
    std::atomic<int64_t> step_{-1};
    std::atomic<bool> stop_{false}, fenced_{false}, aborted_{false};
    std::string coll_;                         // guarded by the coll_lock_ spin flag
    std::atomic<int> coll_lock_{0};
    std::thread th_;
};
