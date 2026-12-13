#include "llama-train-progress.h"

#include "llama-ckpt.h"

#include <fcntl.h>
#include <sys/stat.h>
#ifdef _WIN32
#include <direct.h>
#include <process.h>
#ifndef getpid
#define getpid _getpid
#endif
static inline int tp_mkdir(const char * p) { return _mkdir(p); }
#else
#include <unistd.h>
static inline int tp_mkdir(const char * p) { return mkdir(p, 0755); }
#endif

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>

namespace {

int64_t mono_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
int64_t wall_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
}

std::string progress_path(const std::string & dir, uint64_t gen, int rank) { return dir + "/g" + std::to_string(gen) + "-rank" + std::to_string(rank) + ".progress"; }

bool slurp(const std::string & path, std::string * out) {
    FILE * f = fopen(path.c_str(), "rb");
    if (!f) return false;
    char buf[4096]; size_t n;
    out->clear();
    while ((n = fread(buf, 1, sizeof buf, f)) > 0 && out->size() < (1u << 20)) out->append(buf, n);
    fclose(f);
    return true;
}

// the value of "key": in the flat JSON the reporter writes (numbers and a string)
bool json_num(const std::string & s, const char * key, int64_t * v) {
    const std::string k = std::string("\"") + key + "\":";
    const size_t p = s.find(k);
    if (p == std::string::npos) return false;
    char * end = nullptr;
    const long long x = strtoll(s.c_str() + p + k.size(), &end, 10);
    if (end == s.c_str() + p + k.size()) return false;
    *v = x;
    return true;
}
std::string json_str(const std::string & s, const char * key) {
    const std::string k = std::string("\"") + key + "\":\"";
    const size_t p = s.find(k);
    if (p == std::string::npos) return {};
    const size_t e = s.find('"', p + k.size());
    return e == std::string::npos ? std::string() : s.substr(p + k.size(), e - p - k.size());
}

} // namespace

bool train_generation_publish(const std::string & dir, uint64_t generation, std::string * err) {
    tp_mkdir(dir.c_str());
    const uint64_t cur = train_generation_current(dir);
    if (generation < cur) { if (err) *err = "generation " + std::to_string(generation) + " is older than the published generation " + std::to_string(cur); return false; }
    return sckp_atomic_write_file(dir + "/generation", std::to_string(generation) + "\n", err);
}

uint64_t train_generation_current(const std::string & dir) {
    std::string s;
    if (!slurp(dir + "/generation", &s)) return 0;
    return strtoull(s.c_str(), nullptr, 10);
}

bool train_generation_admit(const std::string & dir, uint64_t generation, std::string * err) {
    const uint64_t cur = train_generation_current(dir);
    if (generation < cur) {
        if (err) *err = "this rank belongs to generation " + std::to_string(generation) + " but generation " + std::to_string(cur) + " is current: refusing to join (stale rank)";
        return false;
    }
    return true;
}

bool train_progress_read(const std::string & dir, uint64_t generation, int rank, train_progress_report * out) {
    std::string s;
    if (!slurp(progress_path(dir, generation, rank), &s)) return false;
    int64_t g = 0, r = 0, w = 0, p = 0, ls = 0, mn = 0, wl = 0;
    if (!json_num(s, "generation", &g) || !json_num(s, "rank", &r) || !json_num(s, "world", &w) || !json_num(s, "pid", &p) || !json_num(s, "last_step", &ls) || !json_num(s, "mono_ns", &mn) || !json_num(s, "wall_ns", &wl)) return false;
    if ((uint64_t) g != generation || (int) r != rank) return false;
    out->generation = (uint64_t) g; out->rank = (int) r; out->world = (int) w; out->pid = p; out->last_step = ls; out->mono_ns = mn; out->wall_ns = wl;
    out->collective = json_str(s, "collective");
    return true;
}

double train_progress_age_s(const std::string & dir, uint64_t generation, int rank) {
    struct stat st;
    if (stat(progress_path(dir, generation, rank).c_str(), &st) != 0) return -1.0;
    const double now = (double) wall_ns() / 1e9;
#if defined(__APPLE__)
    const double then = (double) st.st_mtimespec.tv_sec + (double) st.st_mtimespec.tv_nsec / 1e9;
#elif defined(_WIN32)
    const double then = (double) st.st_mtime;
#else
    const double then = (double) st.st_mtim.tv_sec + (double) st.st_mtim.tv_nsec / 1e9;
#endif
    return now > then ? now - then : 0.0;
}

bool train_group_abort(const std::string & dir, uint64_t generation, const std::string & reason, std::string * err) {
    tp_mkdir(dir.c_str());
    std::string r = reason;
    for (char & c : r) if (c == '\n' || c == '\r') c = ' ';
    return sckp_atomic_write_file(dir + "/abort-g" + std::to_string(generation), r + "\n", err);
}

train_progress::train_progress(const std::string & dir, uint64_t generation, int rank, int world, int interval_ms, std::function<void(const std::string &)> on_abort)
    : dir_(dir), gen_(generation), rank_(rank), world_(world), interval_ms_(interval_ms > 0 ? interval_ms : 500), on_abort_(std::move(on_abort)) {
    tp_mkdir(dir_.c_str());
    write_now();
    th_ = std::thread([this] { loop(); });
}

train_progress::~train_progress() {
    stop_.store(true);
    if (th_.joinable()) th_.join();
}

void train_progress::set_collective(const char * name) {
    while (coll_lock_.exchange(1, std::memory_order_acquire)) std::this_thread::yield();
    coll_ = name ? name : "";
    coll_lock_.store(0, std::memory_order_release);
}

void train_progress::write_now() {
    if (fenced_.load()) return;   // a fenced rank never overwrites anything
    std::string coll;
    while (coll_lock_.exchange(1, std::memory_order_acquire)) std::this_thread::yield();
    coll = coll_;
    coll_lock_.store(0, std::memory_order_release);
    for (char & c : coll) if (c == '"' || c == '\\' || (unsigned char) c < 0x20) c = '_';
    char buf[512];
    snprintf(buf, sizeof buf, "{\"generation\":%llu,\"rank\":%d,\"world\":%d,\"pid\":%lld,\"last_step\":%lld,\"collective\":\"%s\",\"mono_ns\":%lld,\"wall_ns\":%lld}\n",
             (unsigned long long) gen_, rank_, world_, (long long) getpid(), (long long) step_.load(), coll.c_str(), (long long) mono_ns(), (long long) wall_ns());
    std::string e;
    sckp_atomic_write_file(progress_path(dir_, gen_, rank_), buf, &e);
}

void train_progress::loop() {
    while (!stop_.load()) {
        // fenced by a newer generation, or the group of this generation was aborted
        if (!fenced_.load() && train_generation_current(dir_) > gen_) {
            fenced_.store(true);
            if (on_abort_ && !aborted_.exchange(true)) on_abort_("fenced: generation " + std::to_string(train_generation_current(dir_)) + " superseded generation " + std::to_string(gen_));
        }
        std::string reason;
        if (!aborted_.load() && slurp(dir_ + "/abort-g" + std::to_string(gen_), &reason)) {
            aborted_.store(true);
            if (on_abort_) on_abort_("group abort: " + reason);
        }
        write_now();
        for (int slept = 0; slept < interval_ms_ && !stop_.load(); slept += 20) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
}
