#include "llama-gpu-reset.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>

#if defined(__linux__)
#    include <fcntl.h>
#    include <sys/stat.h>
#    include <unistd.h>
#endif

// See llama-gpu-reset.h for why the kernel log is the only honest source.

namespace {

struct probe {
    std::mutex  mtx;
    bool        initialised = false;
    bool        armed       = false;
    int         fd          = -1;
    uint64_t    resets      = 0;
    uint64_t    overruns    = 0;
    std::string last_line;

    ~probe() {
#if defined(__linux__)
        if (fd >= 0) {
            close(fd);
        }
#endif
    }
};

probe & the_probe() {
    static probe p;
    return p;
}

// One kernel-log record is `prio,seq,timestamp,flags;text`. We only want the
// text, and only whether it is one of the ring-timeout lines.
bool is_reset_line(const char * rec, size_t n) {
    const char * body = (const char *) memchr(rec, ';', n);
    if (!body) {
        return false;
    }
    body++;
    const size_t blen = n - (size_t) (body - rec);
    // Bounded, NUL-free-safe search over the record body.
    const std::string s(body, blen);
    // "amdgpu: ring comp_1.3.0 timeout, signaled seq=..." -- one line per event,
    // which is what makes this a count rather than an estimate. The companion
    // "Starting ... ring reset" / "device wedged" lines are deliberately NOT
    // matched, so a single wedge is counted once.
    return s.find("amdgpu") != std::string::npos && s.find("ring ") != std::string::npos &&
           s.find("timeout") != std::string::npos;
}

#if defined(__linux__)
bool amdgpu_present() {
    struct stat st;
    return stat("/sys/module/amdgpu", &st) == 0;
}
#endif

// Must hold p.mtx.
void init_locked(probe & p) {
    if (p.initialised) {
        return;
    }
    p.initialised = true;

    if (const char * e = getenv("LLAMA_GPU_RESET_CHECK")) {
        if (e[0] == '0' && e[1] == '\0') {
            fprintf(stderr,
                    "llama_gpu_reset: DISABLED by LLAMA_GPU_RESET_CHECK=0. A GPU ring "
                    "reset during a render will not be detected, and a corrupted render will be "
                    "returned as a success.\n");
            return;
        }
    }

#if !defined(__linux__)
    return;
#else
    if (!amdgpu_present()) {
        // The defect is amdgpu's ring timeout. No amdgpu, nothing to watch, and
        // nothing opened -- this is how CUDA hosts stay untouched.
        return;
    }

    p.fd = open("/dev/kmsg", O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (p.fd < 0) {
        fprintf(stderr,
                "llama_gpu_reset: amdgpu is loaded but /dev/kmsg cannot be opened (%s). GPU "
                "ring resets silently corrupt renders and force-signal their fences, so WITHOUT "
                "this the server cannot tell a good render from a corrupt one and will return "
                "corrupt output as HTTP 200. Fix: grant the service CAP_SYSLOG "
                "(systemd 'AmbientCapabilities=CAP_SYSLOG'), or set kernel.dmesg_restrict=0.\n",
                strerror(errno));
        return;
    }

    // Start from the newest record: the buffer's history belongs to earlier
    // renders and must not be charged to this process.
    if (lseek(p.fd, 0, SEEK_END) == (off_t) -1) {
        fprintf(stderr, "llama_gpu_reset: /dev/kmsg seek failed (%s); check disabled\n",
                strerror(errno));
        close(p.fd);
        p.fd = -1;
        return;
    }

    p.armed = true;
    fprintf(stderr,
            "llama_gpu_reset: watching the kernel log for amdgpu ring resets; a render "
            "spanning one will be refused rather than returned.\n");
#endif
}

// Must hold p.mtx.
void drain_locked(probe & p) {
#if defined(__linux__)
    if (!p.armed || p.fd < 0) {
        return;
    }
    // One read() returns exactly one record, and the kernel fails the read with
    // EINVAL rather than truncating if the buffer is too small -- and an EINVAL
    // does NOT advance the read position, so a buffer that is ever too small
    // would stall the probe on that record forever. CONSOLE_EXT_LOG_MAX is
    // 8192; 16 KiB cannot be too small.
    char buf[16384];
    for (;;) {
        const ssize_t n = read(p.fd, buf, sizeof(buf) - 1);
        if (n > 0) {
            if (is_reset_line(buf, (size_t) n)) {
                p.resets++;
                p.last_line.assign(buf, (size_t) n);
                while (!p.last_line.empty() &&
                       (p.last_line.back() == '\n' || p.last_line.back() == '\r')) {
                    p.last_line.pop_back();
                }
            }
            continue;
        }
        if (n < 0 && errno == EPIPE) {
            // The reader fell behind and records were dropped. A reset may have
            // been among them, so a later count of 0 is no longer proof of
            // health -- record the overrun and keep reading. The kernel has
            // already repositioned this reader to the next available record on
            // EPIPE; seeking would rewind to the oldest RETAINED record
            // (SEEK_DATA = "after last clear", and clear_seq is 0 on a normal
            // host), which re-counts the buffer's entire reset HISTORY into the
            // current window -- a spurious 500 on precisely the hosts that have
            // had resets before (review F-1).
            p.overruns++;
            continue;
        }
        if (n < 0 && errno == EINVAL) {
            // Cannot happen with a 16 KiB buffer, but if it ever did the read
            // position would not advance and the probe would stall silently on
            // that record. Disarm loudly instead.
            p.armed = false;
            fprintf(stderr,
                    "llama_gpu_reset: a kernel-log record did not fit; the reset check is "
                    "now OFF for this process\n");
            return;
        }
        // EAGAIN: nothing new right now.
        break;
    }
#else
    (void) p;
#endif
}

}  // namespace

bool llama_gpu_reset_available(void) {
    probe & p = the_probe();
    std::lock_guard<std::mutex> lk(p.mtx);
    init_locked(p);
    return p.armed;
}

uint64_t llama_gpu_reset_count(void) {
    probe & p = the_probe();
    std::lock_guard<std::mutex> lk(p.mtx);
    init_locked(p);
    drain_locked(p);
    return p.resets;
}

uint64_t llama_gpu_reset_overruns(void) {
    probe & p = the_probe();
    std::lock_guard<std::mutex> lk(p.mtx);
    init_locked(p);
    drain_locked(p);
    return p.overruns;
}

const char * llama_gpu_reset_last_line(void) {
    // Returned storage must outlive the lock: a concurrent drain_locked()
    // reassigning p.last_line would invalidate its c_str() under the caller's
    // feet (review F-3). Copy into a thread-local instead.
    static thread_local std::string snapshot;
    probe & p = the_probe();
    {
        std::lock_guard<std::mutex> lk(p.mtx);
        snapshot = p.last_line;
    }
    return snapshot.c_str();
}

void llama_gpu_reset_window_open(struct llama_gpu_reset_window * w) {
    if (!w) {
        return;
    }
    w->armed           = llama_gpu_reset_available();
    w->at_open         = w->armed ? llama_gpu_reset_count() : 0;
    w->overruns_at_open = w->armed ? llama_gpu_reset_overruns() : 0;
}

bool llama_gpu_reset_window_tripped(
    const struct llama_gpu_reset_window * w,
    uint64_t * n_resets,
    char     * msg,
    size_t     msg_cap) {
    if (n_resets) {
        *n_resets = 0;
    }
    if (!w || !w->armed) {
        return false;
    }
    const uint64_t now      = llama_gpu_reset_count();
    const uint64_t overruns = llama_gpu_reset_overruns();
    const uint64_t seen     = now - w->at_open;

    if (overruns > w->overruns_at_open && seen == 0) {
        // Cannot prove health, but must not invent a failure either.
        fprintf(stderr,
                "llama_gpu_reset: %llu kernel-log record(s) were dropped during this work, "
                "so 'no resets' is unproven for it.\n",
                (unsigned long long) (overruns - w->overruns_at_open));
    }
    if (seen == 0) {
        return false;
    }
    if (n_resets) {
        *n_resets = seen;
    }
    if (msg && msg_cap) {
        snprintf(msg, msg_cap,
                 "GPU ring reset during generation: %llu amdgpu compute-ring timeout(s) occurred "
                 "while this request was running. The kernel force-signals the fence of a killed "
                 "dispatch, so the pipeline completes normally and the output is silently WRONG. "
                 "The result is refused rather than returned. Last kernel line: %s",
                 (unsigned long long) seen,
                 llama_gpu_reset_last_line());
    }
    return true;
}
