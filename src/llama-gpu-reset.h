#pragma once

// GPU RING-RESET DETECTION -- turning a silent corruption into a loud failure.
//
// On amdgpu, a compute dispatch that outruns the ring timeout (~2.0 s on
// gfx1151, measured) is killed and the kernel FORCE-SIGNALS its fence:
//
//     amdgpu: ring comp_1.3.0 timeout, signaled seq=226888, emitted seq=226890
//     amdgpu: Starting comp_1.3.0 ring reset
//     [drm] device wedged, but recovered through reset
//
// `signaled seq` advances past the killed submission, so ggml sees a successful
// submit, the pipeline returns, the stage table is complete and the server
// answers HTTP 200 -- with the dispatch's output buffer holding whatever was in
// it when the queue died. Nothing in the Vulkan stack is ever told the work did
// not happen: RADV reports no device loss, no fence timeout, no error code.
// See Vulkan device-lost recovery notes
// and 44.
//
// The kernel log is therefore the ONLY channel that carries the truth, which is
// why section 44 asks operators to grep it by hand around every render. This is
// that check, automated: snapshot before the work, snapshot after, and refuse
// to return a result across any window in which the ring reset.
//
// SCOPE. The probe only ever opens anything on a host whose kernel has the
// amdgpu module loaded. A CUDA host has no `/sys/module/amdgpu`, so
// `llama_gpu_reset_available()` returns false there, every count is 0, and
// the callers below are exact no-ops. CUDA is untouched by construction, not by
// a runtime branch that could be got wrong.
//
// The window counts EVERY amdgpu reset inside it, including one provoked by a
// different process, ring, or GPU. That is deliberate (review F-2): a ring
// reset corrupts all in-flight GPU work regardless of who triggered it, so a
// render whose window saw someone else's reset is just as suspect as one that
// caused it. The cost is a rare unnecessary 500 on a multi-tenant GPU; the
// alternative -- attributing resets to owners -- cannot be done from kmsg and
// would reintroduce silent corruption when it guessed wrong.
//
// PERMISSION. Reading `/dev/kmsg` needs CAP_SYSLOG when
// `kernel.dmesg_restrict=1` (the Ubuntu default). The service unit grants
// `AmbientCapabilities=CAP_SYSLOG` for exactly this. Without it the probe
// reports unavailable and says so ONCE, loudly, naming the fix -- it must never
// degrade into a check that silently passes.

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// True when this host can be watched: amdgpu is loaded AND the kernel log is
// readable AND the check is not disabled by LLAMA_GPU_RESET_CHECK=0. The
// first call does the work and logs the outcome once; later calls are cheap.
bool llama_gpu_reset_available(void);

// Ring-reset events observed since the probe opened. Monotonic, and cheap: it
// drains whatever the kernel has queued since the previous call and counts the
// timeout lines. Returns 0 when the probe is unavailable -- pair it with
// llama_gpu_reset_available() rather than reading 0 as "healthy".
uint64_t llama_gpu_reset_count(void);

// Kernel-log records dropped before this process could read them. Non-zero
// means resets MAY have been missed, so a zero count is no longer proof of
// health; callers surface it rather than swallowing it.
uint64_t llama_gpu_reset_overruns(void);

// The most recent reset line seen, for the error message. Empty if none.
const char * llama_gpu_reset_last_line(void);

// A window over the work you want to hold to account.
//
//     llama_gpu_reset_window w;
//     llama_gpu_reset_window_open(&w);
//     ... render ...
//     if (llama_gpu_reset_window_tripped(&w, &n, msg, sizeof(msg))) { fail(msg); }
struct llama_gpu_reset_window {
    uint64_t at_open;
    uint64_t overruns_at_open;
    bool     armed;
};

void llama_gpu_reset_window_open(struct llama_gpu_reset_window * w);

// True when the window saw at least one reset. `n_resets` (optional) receives
// the count. `msg`/`msg_cap` (optional) receive an operator-readable
// explanation. Always false on an unarmed window, so an unwatched host cannot
// fail a render.
bool llama_gpu_reset_window_tripped(
    const struct llama_gpu_reset_window * w,
    uint64_t * n_resets,
    char     * msg,
    size_t     msg_cap);

#ifdef __cplusplus
}
#endif
