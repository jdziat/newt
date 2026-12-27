#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-version.h"
#include "ggml-backend.h"
#include "ggml-impl.h"
#include "ggml-opt-step.h"
#include "ggml-threading.h"
#include "ggml-cpu.h"
#include "ggml.h"

// FIXME: required here for quantization functions
#include "ggml-quants.h"

#ifdef GGML_USE_CPU_HBM
#include <hbwmalloc.h>
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
#include <malloc.h> // using malloc.h with MSC/MINGW
#elif !defined(__FreeBSD__) && !defined(__NetBSD__) && !defined(__OpenBSD__)
#include <alloca.h>
#endif

#include <assert.h>
#include <errno.h>
#include <time.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <float.h>
#include <limits.h>
#include <stdarg.h>
#include <signal.h>
#if defined(__gnu_linux__)
#include <syscall.h>
#endif

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>
#endif

#define UNUSED GGML_UNUSED

static_assert(GGML_VERSION_MAJOR == 1, "major version update requires attending to all [TAG_GGML_VERSION_MAJOR_UPDATE] tags");

uint64_t ggml_graph_next_uid(void) {
#ifdef _MSC_VER
#if defined(_WIN32)
    static volatile LONG counter = 1;
    return (uint64_t) InterlockedIncrement(&counter) - 1;
#else
    static volatile long long counter = 1;
    return (uint64_t) _InterlockedIncrement64(&counter) - 1;
#endif
#else
    static uint64_t counter = 1;
    return __atomic_fetch_add(&counter, 1, __ATOMIC_RELAXED);
#endif
}

// Needed for ggml_fp32_to_bf16_row()
#if defined(__AVX512BF16__)
#if defined(_MSC_VER) && !defined(__clang__)
#define m512i(p) p
#else
#include <immintrin.h>
#define m512i(p) (__m512i)(p)
#endif // defined(_MSC_VER) && !defined(__clang__)
#endif // defined(__AVX512BF16__)

#if defined(__linux__) || \
    defined(__FreeBSD__) || defined(__NetBSD__) || defined(__OpenBSD__) || \
    (defined(__APPLE__) && !TARGET_OS_TV && !TARGET_OS_WATCH)

#include <unistd.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <sys/wait.h>
#if defined(__linux__)
#include <sys/prctl.h>
#endif

#if defined(__ANDROID__)
#include <unwind.h>
#include <dlfcn.h>
#include <stdio.h>

struct backtrace_state {
    void ** current;
    void ** end;
};

static _Unwind_Reason_Code unwind_callback(struct _Unwind_Context* context, void* arg) {
    struct backtrace_state * state = (struct backtrace_state *)arg;
    uintptr_t pc = _Unwind_GetIP(context);
    if (pc) {
        if (state->current == state->end) {
            return _URC_END_OF_STACK;
        } else {
            *state->current++ = (void*)pc;
        }
    }
    return _URC_NO_REASON;
}

static void ggml_print_backtrace_symbols(void) {
    const int max = 100;
    void* buffer[max];

    struct backtrace_state state = {buffer, buffer + max};
    _Unwind_Backtrace(unwind_callback, &state);

    int count = state.current - buffer;

    for (int idx = 0; idx < count; ++idx) {
        const void * addr = buffer[idx];
        const char * symbol = "";

        Dl_info info;
        if (dladdr(addr, &info) && info.dli_sname) {
            symbol = info.dli_sname;
        }

        fprintf(stderr, "%d: %p %s\n", idx, addr, symbol);
    }
}
#elif defined(__linux__) && defined(__GLIBC__)
#include <execinfo.h>
static void ggml_print_backtrace_symbols(void) {
    void * trace[100];
    int nptrs = backtrace(trace, sizeof(trace)/sizeof(trace[0]));
    backtrace_symbols_fd(trace, nptrs, STDERR_FILENO);
}
#elif defined(__APPLE__)
#include <execinfo.h>
static void ggml_print_backtrace_symbols(void) {
    void * trace[100];
    int nptrs = backtrace(trace, sizeof(trace)/sizeof(trace[0]));
    backtrace_symbols_fd(trace, nptrs, STDERR_FILENO);
}
#else
static void ggml_print_backtrace_symbols(void) {
    // platform not supported
}
#endif

void ggml_print_backtrace(void) {
    const char * GGML_NO_BACKTRACE = getenv("GGML_NO_BACKTRACE");
    if (GGML_NO_BACKTRACE) {
        return;
    }
#if defined(__APPLE__)
    // On macOS, fork+debugger attachment is problematic due to:
    // 1. libdispatch "poisons" forked child processes
    // 2. lldb has issues attaching to parent from forked child
    // Use simple backtrace() instead to avoid Terminal.app crashes
    const char * GGML_BACKTRACE_LLDB = getenv("GGML_BACKTRACE_LLDB");
    if (!GGML_BACKTRACE_LLDB) {
        fprintf(stderr, "WARNING: Using native backtrace. Set GGML_BACKTRACE_LLDB for more info.\n");
        fprintf(stderr, "WARNING: GGML_BACKTRACE_LLDB may cause native MacOS Terminal.app to crash.\n");
        fprintf(stderr, "See: https://github.com/ggml-org/llama.cpp/pull/17869\n");
        ggml_print_backtrace_symbols();
        return;
    }
#endif
#if defined(__linux__)
    FILE * f = fopen("/proc/self/status", "r");
    size_t size = 0;
    char * line = NULL;
    ssize_t length = 0;
    while ((length = getline(&line, &size, f)) > 0) {
        if (!strncmp(line, "TracerPid:", sizeof("TracerPid:") - 1) &&
            (length != sizeof("TracerPid:\t0\n") - 1 || line[length - 2] != '0')) {
            // Already being debugged, and the breakpoint is the later abort()
            free(line);
            fclose(f);
            return;
        }
    }
    free(line);
    fclose(f);
    int lock[2] = { -1, -1 };
    (void) !pipe(lock); // Don't start gdb until after PR_SET_PTRACER
#endif
    const int parent_pid = getpid();
    const int child_pid = fork();
    if (child_pid < 0) { // error
#if defined(__linux__)
        close(lock[1]);
        close(lock[0]);
#endif
        return;
    } else if (child_pid == 0) { // child
        char attach[32];
        snprintf(attach, sizeof(attach), "attach %d", parent_pid);
#if defined(__linux__)
        close(lock[1]);
        (void) !read(lock[0], lock, 1);
        close(lock[0]);
#endif
        // try gdb
        execlp("gdb", "gdb", "--batch",
            "-ex", "set style enabled on",
            "-ex", attach,
            "-ex", "bt -frame-info source-and-location",
            "-ex", "detach",
            "-ex", "quit",
            (char *) NULL);
        // try lldb
        execlp("lldb", "lldb", "--batch",
            "-o", "bt",
            "-o", "quit",
            "-p", &attach[sizeof("attach ") - 1],
            (char *) NULL);
        // gdb failed, fallback to backtrace_symbols
        ggml_print_backtrace_symbols();
        _Exit(0);
    } else { // parent
#if defined(__linux__)
        prctl(PR_SET_PTRACER, child_pid);
        close(lock[1]);
        close(lock[0]);
#endif
        waitpid(child_pid, NULL, 0);
    }
}
#else
void ggml_print_backtrace(void) {
    // platform not supported
}
#endif

static ggml_abort_callback_t g_abort_callback = NULL;

// Set the abort callback (passing null will restore original abort functionality: printing a message to stdout)
GGML_API ggml_abort_callback_t ggml_set_abort_callback(ggml_abort_callback_t callback) {
    ggml_abort_callback_t ret_val = g_abort_callback;
    g_abort_callback = callback;
    return ret_val;
}

void ggml_abort(const char * file, int line, const char * fmt, ...) {
    fflush(stdout);

    char message[2048];
    int offset = snprintf(message, sizeof(message), "%s:%d: ", file, line);

    va_list args;
    va_start(args, fmt);
    vsnprintf(message + offset, sizeof(message) - offset, fmt, args);
    va_end(args);

    if (g_abort_callback) {
        g_abort_callback(message);
    } else {
        // default: print error and backtrace to stderr
        fprintf(stderr, "%s\n", message);
        ggml_print_backtrace();
    }

    fflush(stderr);
    abort();
}

// ggml_print_backtrace is registered with std::set_terminate by ggml.cpp

//
// logging
//

struct ggml_logger_state {
    ggml_log_callback log_callback;
    void * log_callback_user_data;
};
static struct ggml_logger_state g_logger_state = {ggml_log_callback_default, NULL};

static void ggml_log_internal_v(enum ggml_log_level level, const char * format, va_list args) {
    if (format == NULL) {
        return;
    }
    va_list args_copy;
    va_copy(args_copy, args);
    char buffer[128];
    int len = vsnprintf(buffer, 128, format, args);
    if (len < 128) {
        g_logger_state.log_callback(level, buffer, g_logger_state.log_callback_user_data);
    } else {
        char * buffer2 = (char *) calloc(len + 1, sizeof(char));
        vsnprintf(buffer2, len + 1, format, args_copy);
        buffer2[len] = 0;
        g_logger_state.log_callback(level, buffer2, g_logger_state.log_callback_user_data);
        free(buffer2);
    }
    va_end(args_copy);
}

void ggml_log_internal(enum ggml_log_level level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    ggml_log_internal_v(level, format, args);
    va_end(args);
}

void ggml_log_callback_default(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}

//
// end of logging block
//

#ifdef GGML_USE_ACCELERATE
// uncomment to use vDSP for soft max computation
// note: not sure if it is actually faster
//#define GGML_SOFT_MAX_ACCELERATE
#endif


// the thread sanitizer does not intercept vm_allocate and vm_deallocate, so it produces false positives
#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif

void * ggml_aligned_malloc(size_t size) {
#if defined(__s390x__)
    const int alignment = 256;
#else
    const int alignment = 64;
#endif

#if defined(_MSC_VER) || defined(__MINGW32__)
    return _aligned_malloc(size, alignment);
#else
    if (size == 0) {
        GGML_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for ggml_aligned_malloc!\n");
        return NULL;
    }
    void * aligned_memory = NULL;
  #ifdef GGML_USE_CPU_HBM
    int result = hbw_posix_memalign(&aligned_memory, alignment, size);
  #elif defined(__APPLE__) && !defined(GGML_TSAN_ENABLED)
    // libmalloc can keep freed pages in the process footprint, vm_deallocate returns them at once
    GGML_UNUSED(alignment);
    kern_return_t alloc_status = vm_allocate((vm_map_t) mach_task_self(), (vm_address_t *) &aligned_memory, size, VM_FLAGS_ANYWHERE);
    int result = EFAULT;
    switch (alloc_status) {
        case KERN_SUCCESS:
            result = 0;
            break;
        case KERN_INVALID_ADDRESS:
            result = EINVAL;
            break;
        case KERN_NO_SPACE:
            result = ENOMEM;
            break;
        default:
            result = EFAULT;
            break;
    }
  #else
    int result = posix_memalign(&aligned_memory, alignment, size);
  #endif
    if (result != 0) {
        // Handle allocation failure
        const char *error_desc = "unknown allocation error";
        switch (result) {
            case EINVAL:
                error_desc = "invalid alignment value";
                break;
            case ENOMEM:
                error_desc = "insufficient memory";
                break;
        }
        GGML_LOG_ERROR("%s: %s (attempted to allocate %6.2f MB)\n", __func__, error_desc, size/(1024.0*1024.0));
        return NULL;
    }
    return aligned_memory;
#endif
}

void ggml_aligned_free(void * ptr, size_t size) {
    GGML_UNUSED(size);
#if defined(_MSC_VER) || defined(__MINGW32__)
    _aligned_free(ptr);
#elif GGML_USE_CPU_HBM
    if (ptr != NULL) {
        hbw_free(ptr);
    }
#elif defined(__APPLE__) && !defined(GGML_TSAN_ENABLED)
    if (ptr != NULL) {
        vm_deallocate((vm_map_t)mach_task_self(), (vm_address_t)ptr, size);
    }
#else
    free(ptr);
#endif
}


inline static void * ggml_malloc(size_t size) {
    if (size == 0) {
        GGML_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for ggml_malloc!\n");
        return NULL;
    }
    void * result = malloc(size);
    if (result == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %6.2f MB\n", __func__, size/(1024.0*1024.0));
        GGML_ABORT("fatal error");
    }
    return result;
}

// calloc
inline static void * ggml_calloc(size_t num, size_t size) {
    if (num == 0 || size == 0) {
        GGML_LOG_WARN("Behavior may be unexpected when allocating 0 bytes for ggml_calloc!\n");
        return NULL;
    }
    void * result = calloc(num, size);
    if (result == NULL) {
        GGML_LOG_ERROR("%s: failed to allocate %6.2f MB\n", __func__, size/(1024.0*1024.0));
        GGML_ABORT("fatal error");
    }
    return result;
}

#define GGML_MALLOC(size)      ggml_malloc(size)
#define GGML_CALLOC(num, size) ggml_calloc(num, size)

#define GGML_FREE(ptr) free(ptr)

const char * ggml_status_to_string(enum ggml_status status) {
    switch (status) {
        case GGML_STATUS_ALLOC_FAILED: return "GGML status: error (failed to allocate memory)";
        case GGML_STATUS_FAILED:       return "GGML status: error (operation failed)";
        case GGML_STATUS_SUCCESS:      return "GGML status: success";
        case GGML_STATUS_ABORTED:      return "GGML status: warning (operation aborted)";
    }

    return "GGML status: unknown";
}

float ggml_fp16_to_fp32(ggml_fp16_t x) {
#define ggml_fp16_to_fp32 do_not_use__ggml_fp16_to_fp32__in_ggml
    return GGML_FP16_TO_FP32(x);
}

ggml_fp16_t ggml_fp32_to_fp16(float x) {
#define ggml_fp32_to_fp16 do_not_use__ggml_fp32_to_fp16__in_ggml
    return GGML_FP32_TO_FP16(x);
}

float ggml_bf16_to_fp32(ggml_bf16_t x) {
#define ggml_bf16_to_fp32 do_not_use__ggml_bf16_to_fp32__in_ggml
    return GGML_BF16_TO_FP32(x);  // it just left shifts
}

ggml_bf16_t ggml_fp32_to_bf16(float x) {
#define ggml_fp32_to_bf16 do_not_use__ggml_fp32_to_bf16__in_ggml
    return GGML_FP32_TO_BF16(x);
}

void ggml_fp16_to_fp32_row(const ggml_fp16_t * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = GGML_FP16_TO_FP32(x[i]);
    }
}

void ggml_fp32_to_fp16_row(const float * x, ggml_fp16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = GGML_FP32_TO_FP16(x[i]);
    }
}

void ggml_bf16_to_fp32_row(const ggml_bf16_t * x, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

void ggml_fp32_to_bf16_row_ref(const float * x, ggml_bf16_t * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = ggml_compute_fp32_to_bf16(x[i]);
    }
}

void ggml_fp32_to_bf16_row(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX512BF16__)
  // subnormals are flushed to zero on this platform
  for (; i + 32 <= n; i += 32) {
        _mm512_storeu_si512(
            (__m512i *)(y + i),
            m512i(_mm512_cvtne2ps_pbh(_mm512_loadu_ps(x + i + 16),
                                _mm512_loadu_ps(x + i))));
  }
#endif
    for (; i < n; i++) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

bool ggml_guid_matches(ggml_guid_t guid_a, ggml_guid_t guid_b) {
    return memcmp(guid_a, guid_b, sizeof(ggml_guid)) == 0;
}

const char * ggml_version(void) {
    return GGML_VERSION;
}

const char * ggml_commit(void) {
    return GGML_COMMIT;
}

//
// timing
//

#if defined(_MSC_VER) || defined(__MINGW32__)
static int64_t timer_freq, timer_start;
static BOOL CALLBACK ggml_time_init_once(PINIT_ONCE once, PVOID param, PVOID *ctx) {
    UNUSED(once);
    UNUSED(param);
    UNUSED(ctx);

    LARGE_INTEGER t;
    QueryPerformanceFrequency(&t);
    timer_freq = t.QuadPart;

    QueryPerformanceCounter(&t);
    timer_start = t.QuadPart;

    return TRUE;
}
void ggml_time_init(void) {
    static INIT_ONCE once = INIT_ONCE_STATIC_INIT;
    InitOnceExecuteOnce(&once, ggml_time_init_once, NULL, NULL);
}
int64_t ggml_time_ms(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (int64_t) (((double) (t.QuadPart - timer_start) / timer_freq) * 1000);
}
int64_t ggml_time_us(void) {
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return (int64_t) (((double) (t.QuadPart - timer_start) / timer_freq) * 1000000);
}
#else
void ggml_time_init(void) {}
int64_t ggml_time_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec*1000 + (int64_t)ts.tv_nsec/1000000;
}

int64_t ggml_time_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec*1000000 + (int64_t)ts.tv_nsec/1000;
}
#endif

int64_t ggml_cycles(void) {
    return clock();
}

int64_t ggml_cycles_per_ms(void) {
    return CLOCKS_PER_SEC/1000;
}

//
// cross-platform UTF-8 file paths
//

#ifdef _WIN32
static wchar_t * ggml_mbstowcs(const char * mbs) {
    int wlen = MultiByteToWideChar(CP_UTF8, 0, mbs, -1, NULL, 0);
    if (!wlen) {
        errno = EINVAL;
        return NULL;
    }

    wchar_t * wbuf = GGML_MALLOC(wlen * sizeof(wchar_t));
    wlen = MultiByteToWideChar(CP_UTF8, 0, mbs, -1, wbuf, wlen);
    if (!wlen) {
        GGML_FREE(wbuf);
        errno = EINVAL;
        return NULL;
    }

    return wbuf;
}
#endif

FILE * ggml_fopen(const char * fname, const char * mode) {
#ifdef _WIN32
    FILE * file = NULL;

    // convert fname (UTF-8)
    wchar_t * wfname = ggml_mbstowcs(fname);
    if (wfname) {
        // convert mode (UTF-8)
        wchar_t * wmode = ggml_mbstowcs(mode);
        if (wmode) {
            // open file
            file = _wfopen(wfname, wmode);
            GGML_FREE(wmode);
        }

        GGML_FREE(wfname);
    }

    return file;
#else
    return fopen(fname, mode);
#endif

}

static const struct ggml_type_traits type_traits[GGML_TYPE_COUNT] = {
    [GGML_TYPE_I8] = {
        .type_name                = "i8",
        .blck_size                = 1,
        .type_size                = sizeof(int8_t),
        .is_quantized             = false,
    },
    [GGML_TYPE_I16] = {
        .type_name                = "i16",
        .blck_size                = 1,
        .type_size                = sizeof(int16_t),
        .is_quantized             = false,
    },
    [GGML_TYPE_I32] = {
        .type_name                = "i32",
        .blck_size                = 1,
        .type_size                = sizeof(int32_t),
        .is_quantized             = false,
    },
    [GGML_TYPE_I64] = {
        .type_name                = "i64",
        .blck_size                = 1,
        .type_size                = sizeof(int64_t),
        .is_quantized             = false,
    },
    [GGML_TYPE_F64] = {
        .type_name                = "f64",
        .blck_size                = 1,
        .type_size                = sizeof(double),
        .is_quantized             = false,
    },
    [GGML_TYPE_F32] = {
        .type_name                = "f32",
        .blck_size                = 1,
        .type_size                = sizeof(float),
        .is_quantized             = false,
    },
    [GGML_TYPE_F16] = {
        .type_name                = "f16",
        .blck_size                = 1,
        .type_size                = sizeof(ggml_fp16_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) ggml_fp16_to_fp32_row,
        .from_float_ref           = (ggml_from_float_t) ggml_fp32_to_fp16_row,
    },
    [GGML_TYPE_Q1_0] = {
        .type_name                = "q1_0",
        .blck_size                = QK1_0,
        .type_size                = sizeof(block_q1_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q1_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q1_0_ref,
    },
    [GGML_TYPE_Q2_0] = {
        .type_name                = "q2_0",
        .blck_size                = QK2_0,
        .type_size                = sizeof(block_q2_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q2_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q2_0_ref,
    },
    [GGML_TYPE_Q4_0] = {
        .type_name                = "q4_0",
        .blck_size                = QK4_0,
        .type_size                = sizeof(block_q4_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q4_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q4_0_ref,
    },
    [GGML_TYPE_Q4_1] = {
        .type_name                = "q4_1",
        .blck_size                = QK4_1,
        .type_size                = sizeof(block_q4_1),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q4_1,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q4_1_ref,
    },
    [4] = { // GGML_TYPE_Q4_2
        .type_name                = "REMOVED",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [5] = { // GGML_TYPE_Q4_3
        .type_name                = "REMOVED",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [GGML_TYPE_Q5_0] = {
        .type_name                = "q5_0",
        .blck_size                = QK5_0,
        .type_size                = sizeof(block_q5_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q5_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q5_0_ref,
    },
    [GGML_TYPE_Q5_1] = {
        .type_name                = "q5_1",
        .blck_size                = QK5_1,
        .type_size                = sizeof(block_q5_1),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q5_1,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q5_1_ref,
    },
    [GGML_TYPE_Q8_0] = {
        .type_name                = "q8_0",
        .blck_size                = QK8_0,
        .type_size                = sizeof(block_q8_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q8_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q8_0_ref,
    },
    [GGML_TYPE_Q8_1] = {
        .type_name                = "q8_1",
        .blck_size                = QK8_1,
        .type_size                = sizeof(block_q8_1),
        .is_quantized             = true,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q8_1_ref,
    },
    [GGML_TYPE_MXFP4] = {
        .type_name                = "mxfp4",
        .blck_size                = QK_MXFP4,
        .type_size                = sizeof(block_mxfp4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_mxfp4,
        .from_float_ref           = (ggml_from_float_t)quantize_row_mxfp4_ref,
    },
    [GGML_TYPE_NVFP4] = {
        .type_name                = "nvfp4",
        .blck_size                = QK_NVFP4,
        .type_size                = sizeof(block_nvfp4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_nvfp4,
        .from_float_ref           = (ggml_from_float_t) quantize_row_nvfp4_ref,
    },
    [GGML_TYPE_F8_E4M3] = {
        .type_name                = "f8_e4m3",
        .blck_size                = 1,
        .type_size                = sizeof(ggml_fp8_e4m3_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) dequantize_row_f8_e4m3,
        .from_float_ref           = (ggml_from_float_t) quantize_row_f8_e4m3_ref,
    },
    [GGML_TYPE_NF4] = {
        .type_name                = "nf4",
        .blck_size                = QK_NF4,
        .type_size                = sizeof(block_nf4),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_nf4,
        .from_float_ref           = (ggml_from_float_t) quantize_row_nf4_ref,
    },
    [GGML_TYPE_TQ3_0] = {
        .type_name                = "tq3_0",
        .blck_size                = QK_TQ3_0,
        .type_size                = sizeof(block_tq3_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq3_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq3_0_ref,
    },
    [GGML_TYPE_TQ4_0] = {
        .type_name                = "tq4_0",
        .blck_size                = QK_TQ4_0,
        .type_size                = sizeof(block_tq4_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq4_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq4_0_ref,
    },
    [GGML_TYPE_PQ5_0] = {
        .type_name                = "pq5_0",
        .blck_size                = QK_PQ5_0,
        .type_size                = sizeof(block_pq5_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_pq5_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_pq5_0_ref,
    },
    [GGML_TYPE_PQ3_0] = {
        .type_name                = "pq3_0",
        .blck_size                = QK_PQ3_0,
        .type_size                = sizeof(block_pq3_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_pq3_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_pq3_0_ref,
    },
    [GGML_TYPE_PQ4_0] = {
        .type_name                = "pq4_0",
        .blck_size                = QK_PQ4_0,
        .type_size                = sizeof(block_pq4_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_pq4_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_pq4_0_ref,
    },
    [GGML_TYPE_PQ4_1] = {
        .type_name                = "pq4_1",
        .blck_size                = QK_PQ4_1,
        .type_size                = sizeof(block_pq4_1),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_pq4_1,
        .from_float_ref           = (ggml_from_float_t) quantize_row_pq4_1_ref,
    },
    [GGML_TYPE_PQ4_2] = {
        .type_name                = "pq4_2",
        .blck_size                = QK_PQ4_2,
        .type_size                = sizeof(block_pq4_2),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_pq4_2,
        .from_float_ref           = (ggml_from_float_t) quantize_row_pq4_2_ref,
    },
    [GGML_TYPE_OSCAR2] = {
        .type_name                = "oscar2",
        .blck_size                = QK_OSCAR2,
        .type_size                = sizeof(block_oscar2),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_oscar2,
        .from_float_ref           = (ggml_from_float_t) quantize_row_oscar2_ref,
    },
    [GGML_TYPE_TQ2_QJL] = {
        .type_name                = "tq2_qjl",
        .blck_size                = QK_TQ2_QJL,
        .type_size                = sizeof(block_tq2_qjl),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq2_qjl,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq2_qjl_ref,
    },
    [GGML_TYPE_TQ3_QJL] = {
        .type_name                = "tq3_qjl",
        .blck_size                = QK_TQ3_QJL,
        .type_size                = sizeof(block_tq3_qjl),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq3_qjl,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq3_qjl_ref,
    },
    [GGML_TYPE_Q2_K] = {
        .type_name                = "q2_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q2_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q2_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q2_K_ref,
    },
    [GGML_TYPE_Q3_K] = {
        .type_name                = "q3_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q3_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q3_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q3_K_ref,
    },
    [GGML_TYPE_Q4_K] = {
        .type_name                = "q4_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q4_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q4_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q4_K_ref,
    },
    [GGML_TYPE_Q5_K] = {
        .type_name                = "q5_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q5_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q5_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q5_K_ref,
    },
    [GGML_TYPE_Q6_K] = {
        .type_name                = "q6_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q6_K),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_q6_K,
        .from_float_ref           = (ggml_from_float_t) quantize_row_q6_K_ref,
    },
    [GGML_TYPE_IQ2_XXS] = {
        .type_name                = "iq2_xxs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_xxs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq2_xxs,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_IQ2_XS] = {
        .type_name                = "iq2_xs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_xs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq2_xs,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_IQ3_XXS] = {
        .type_name                = "iq3_xxs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq3_xxs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq3_xxs,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_xxs_ref,
    },
    [GGML_TYPE_IQ3_S] = {
        .type_name                = "iq3_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq3_s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq3_s,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq3_s_ref,
    },
    [GGML_TYPE_IQ2_S] = {
        .type_name                = "iq2_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq2_s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq2_s,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq2_s_ref,
    },
    [GGML_TYPE_IQ1_S] = {
        .type_name                = "iq1_s",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq1_s),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq1_s,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_IQ1_M] = {
        .type_name                = "iq1_m",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq1_m),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq1_m,
        .from_float_ref           = NULL,
    },
    [GGML_TYPE_IQ4_NL] = {
        .type_name                = "iq4_nl",
        .blck_size                = QK4_NL,
        .type_size                = sizeof(block_iq4_nl),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq4_nl,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq4_nl_ref,
    },
    [GGML_TYPE_IQ4_XS] = {
        .type_name                = "iq4_xs",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_iq4_xs),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_iq4_xs,
        .from_float_ref           = (ggml_from_float_t)quantize_row_iq4_xs_ref,
    },
    [GGML_TYPE_Q8_K] = {
        .type_name                = "q8_K",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_q8_K),
        .is_quantized             = true,
    },
    [GGML_TYPE_BF16] = {
        .type_name                = "bf16",
        .blck_size                = 1,
        .type_size                = sizeof(ggml_bf16_t),
        .is_quantized             = false,
        .to_float                 = (ggml_to_float_t) ggml_bf16_to_fp32_row,
        .from_float_ref           = (ggml_from_float_t) ggml_fp32_to_bf16_row_ref,
    },
    [31] = { // GGML_TYPE_Q4_0_4_4
        .type_name                = "TYPE_Q4_0_4_4 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [32] = { // GGML_TYPE_Q4_0_4_8
        .type_name                = "TYPE_Q4_0_4_8 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [33] = { // GGML_TYPE_Q4_0_8_8
        .type_name                = "TYPE_Q4_0_8_8 REMOVED, use Q4_0 with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [GGML_TYPE_TQ1_0] = {
        .type_name                = "tq1_0",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_tq1_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq1_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq1_0_ref,
    },
    [GGML_TYPE_TQ2_0] = {
        .type_name                = "tq2_0",
        .blck_size                = QK_K,
        .type_size                = sizeof(block_tq2_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_tq2_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_tq2_0_ref,
    },
    [GGML_TYPE_PTQ1_0] = {
        .type_name                = "ptq1_0",
        .blck_size                = QK_PTQ1_0,
        .type_size                = sizeof(block_ptq1_0),
        .is_quantized             = true,
        .to_float                 = (ggml_to_float_t) dequantize_row_ptq1_0,
        .from_float_ref           = (ggml_from_float_t) quantize_row_ptq1_0_ref,
    },
    [36] = { // GGML_TYPE_IQ4_NL_4_4
        .type_name                = "TYPE_IQ4_NL_4_4 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [37] = { // GGML_TYPE_IQ4_NL_4_8
        .type_name                = "TYPE_IQ4_NL_4_8 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
    [38] = { // GGML_TYPE_IQ4_NL_8_8
        .type_name                = "TYPE_IQ4_NL_8_8 REMOVED, use IQ4_NL with runtime repacking",
        .blck_size                = 0,
        .type_size                = 0,
        .is_quantized             = false,
    },
};

const struct ggml_type_traits * ggml_get_type_traits(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return &type_traits[type];
}

//
// ggml object
//

struct ggml_object {
    size_t offs;
    size_t size;

    struct ggml_object * next;

    enum ggml_object_type type;

    char padding[4];
};

static const size_t GGML_OBJECT_SIZE = sizeof(struct ggml_object);

//
// ggml context
//

struct ggml_context {
    size_t mem_size;
    void * mem_buffer;
    bool   mem_buffer_owned;
    bool   no_alloc;

    int    n_objects;

    struct ggml_object * objects_begin;
    struct ggml_object * objects_end;

    enum ggml_type compute_type;
};

//
// data types
//

static const char * GGML_OP_NAME[GGML_OP_COUNT] = {
    "NONE",

    "DUP",
    "ADD",
    "ADD_ID",
    "ACC",
    "SUB",
    "MUL",
    "DIV",
    "SQR",
    "SQRT",
    "LOG",
    "SIN",
    "COS",
    "SUM",
    "SUM_ROWS",
    "CUMSUM",
    "MEAN",
    "ARGMAX",
    "COUNT_EQUAL",
    "REPEAT",
    "REPEAT_BACK",
    "CONCAT",
    "SILU_BACK",
    "GELU_BACK",
    "NORM",
    "NORM_BACK",
    "RMS_NORM",
    "RMS_NORM_BACK",
    "GROUP_NORM",
    "L2_NORM",
    "L2_NORM_BACK",

    "MUL_MAT",
    "MUL_MAT_ID",
    "OUT_PROD",
    "MUL_MAT_ID_BACK_W",
    "MUL_MAT_ID_BACK_X",

    "SCALE",
    "SET",
    "CPY",
    "CONT",
    "RESHAPE",
    "VIEW",
    "PERMUTE",
    "TRANSPOSE",
    "GET_ROWS",
    "GET_ROWS_BACK",
    "SET_ROWS",
    "DIAG",
    "SOFT_MAX",
    "SOFT_MAX_BACK",
    "ROPE",
    "ROPE_BACK",
    "CLAMP",
    "FWHT",
    "CONV_TRANSPOSE_1D",
    "IM2COL",
    "IM2COL_BACK",
    "IM2COL_3D",
    "COL2IM_1D",
    "CONV_2D",
    "CONV_3D",
    "CONV_2D_DW",
    "CONV_TRANSPOSE_2D",
    "POOL_1D",
    "POOL_2D",
    "POOL_2D_BACK",
    "UPSCALE",
    "PAD",
    "PAD_REFLECT_1D",
    "ROLL",
    "ARANGE",
    "TIMESTEP_EMBEDDING",
    "ARGSORT",
    "TOP_K",
    "TOP_K_MASK_INPLACE",
    "LEAKY_RELU",
    "TRI",
    "FILL",

    "FLASH_ATTN_EXT",
    "SPARSE_ATTN",
    "SKETCH_TOPK",
    "FLASH_ATTN_BACK",
    "SSM_CONV",
    "SSM_CONV_BACK",
    "SSM_SCAN",
    "KDA_STEP",
    "KDA_CONV",
    "WIN_PART",
    "WIN_UNPART",
    "GET_REL_POS",
    "ADD_REL_POS",
    "RWKV_WKV6",
    "GATED_LINEAR_ATTN",
    "RWKV_WKV7",
    "SOLVE_TRI",
    "GATED_DELTA_NET",
    "LIGHTNING_INDEXER",
    "DSV4_HC_COMB",
    "DSV4_HC_PRE",
    "DSV4_HC_POST",
    "TOP_K_MASK",

    "UNARY",

    "MAP_CUSTOM1",
    "MAP_CUSTOM2",
    "MAP_CUSTOM3",

    "CUSTOM",

    "CROSS_ENTROPY_LOSS",
    "CROSS_ENTROPY_LOSS_BACK",
    "CROSS_ENTROPY_LOSS_CHUNKED",
    "CROSS_ENTROPY_LOSS_CHUNKED_BACK",
    "OPT_STEP_ADAMW",
    "OPT_STEP_SGD",

    "GLU",
    "GLU_BACK",

    "MUL_MAT_LORA",

    "ADD_SCALED",

    "MHC_PRE",
    "MHC_POST",
    "DSA_ATTN",
    "DSA_IDX_REDUCE",
    "DSV4_ACTQ",
    "DSV4_MOE_WSUM",
    "DSV4_IDX_SCORE",
    "DSV4_TOPK",
    "LITTLEBIT_MUL_MAT",
    "LITTLEBIT_MUL_MAT_ID",
    "LITTLEBIT_UNPACK",
    "TOPK_TAIL_KL",
    "TOPK_TAIL_KL_BACK",
    "OPT_STEP_EX",
    "TEQUILA_MUL_MAT",
    "TEQUILA_MUL_MAT_ID",
    "SPARSE_CSR_MUL_MAT",
    "SPARSE_CSR_MUL_MAT_ID",
    "SUPER_EXPERT_ROUTE",
    "NESTQUANT_E8_MUL_MAT",
    "NESTQUANT_E8_MUL_MAT_ID",
    "FLUTE_LUT_MUL_MAT",
    "FLUTE_LUT_MUL_MAT_ID",
    "QTIP_MUL_MAT",
    "QTIP_MUL_MAT_ID",
    "DYNAEXQ_OVERRIDE_ID",
    "BITCOS_MUL_MAT",
    "BITCOS_MUL_MAT_ID",
    "TUCKER_CONTRACT",

    "SLEEP",

    "SIGMOID_BACK",
    "MOE_SPEC_MASK",
    "KV_2KB_ENCODE",
    "KV_2KB_ATTN",
};

static_assert(GGML_OP_COUNT == 150, "GGML_OP_COUNT != 150");

static const char * GGML_OP_SYMBOL[GGML_OP_COUNT] = {
    "none",

    "x",
    "x+y",
    "x[i]+y",
    "view(x,nb,offset)+=y->x",
    "x-y",
    "x*y",
    "x/y",
    "x^2",
    "√x",
    "log(x)",
    "sin(x)",
    "cos(x)",
    "Σx",
    "Σx_k",
    "cumsum(x)",
    "Σx/n",
    "argmax(x)",
    "count_equal(x)",
    "repeat(x)",
    "repeat_back(x)",
    "concat(x, y)",
    "silu_back(x)",
    "gelu_back(x)",
    "norm(x)",
    "norm_back(x)",
    "rms_norm(x)",
    "rms_norm_back(x)",
    "group_norm(x)",
    "l2_norm(x)",
    "l2_norm_back(x)",

    "X*Y",
    "X[i]*Y",
    "X*Y",
    "mul_mat_id_back_w(x)",
    "mul_mat_id_back_x(x)",

    "x*v",
    "y-\\>view(x)",
    "x-\\>y",
    "cont(x)",
    "reshape(x)",
    "view(x)",
    "permute(x)",
    "transpose(x)",
    "get_rows(x)",
    "get_rows_back(x)",
    "set_rows(x)",
    "diag(x)",
    "soft_max(x)",
    "soft_max_back(x)",
    "rope(x)",
    "rope_back(x)",
    "clamp(x)",
    "fwht(x)",
    "conv_transpose_1d(x)",
    "im2col(x)",
    "im2col_back(x)",
    "im2col_3d(x)",
    "col2im_1d(x)",
    "conv_2d(x)",
    "conv_3d(x)",
    "conv_2d_dw(x)",
    "conv_transpose_2d(x)",
    "pool_1d(x)",
    "pool_2d(x)",
    "pool_2d_back(x)",
    "upscale(x)",
    "pad(x)",
    "pad_reflect_1d(x)",
    "roll(x)",
    "arange(start, stop, step)",
    "timestep_embedding(timesteps, dim, max_period)",
    "argsort(x)",
    "top_k(x)",
    "top_k_mask_inplace(x)",
    "leaky_relu(x)",
    "tri(x)",
    "fill(x, c)",

    "flash_attn_ext(x)",
    "sparse_attn(q,k,v,idx)",
    "sketch_topk(sk,sq,mask)",
    "flash_attn_back(x)",
    "ssm_conv(x)",
    "ssm_conv_back(x)",
    "ssm_scan(x)",
    "kda_step(x)",
    "kda_conv(x)",
    "win_part(x)",
    "win_unpart(x)",
    "get_rel_pos(x)",
    "add_rel_pos(x)",
    "rwkv_wkv6(k, v, r, tf, td, s)",
    "gated_linear_attn(k, v, q, gate, s)",
    "rwkv_wkv7(r, w, k, v, a, b, s)",
    "A X = B, A triangular, solve X",
    "gated_delta_net(q, k, v, g, beta, s)",
    "lightning_indexer(q, k, weights, mask)",
    "dsv4_hc_comb(mixes, scale, base)",
    "dsv4_hc_pre(x, weights)",
    "dsv4_hc_post(x, residual, post, comb)",
    "top_k_mask(mask, top_k, score, blocks, extra)",

    "unary(x)",

    "map_custom(x)",
    "map_custom(x,y)",
    "map_custom(x,y,z)",

    "custom(x)",

    "cross_entropy_loss(x,y)",
    "cross_entropy_loss_back(x,y)",
    "cross_entropy_loss_chunked(h,w,l)",
    "cross_entropy_loss_chunked_back(g,h,w,l)",
    "adamw(x)",
    "sgd(x)",

    "glu(x)",
    "glu_back(g,a,b)",

    "mul_mat_lora(w,x,a,b)",

    "add_scaled(x,y,s)",

    "mhc_pre(x,z,b,s)",
    "mhc_post(x,a,w)",
    "dsa_attn(qa,ckv,idx)",
    "dsa_idx_reduce(s,w)",
    "dsv4_actq(x)",
    "dsv4_moe_wsum(x,w)",
    "dsv4_idx_score(k,q,w,m)",
    "dsv4_topk(a)",
    "littlebit_mul_mat(u,x,v,h,g,l)",
    "littlebit_mul_mat_id(u,x,v,h,g,l,ids)",
    "littlebit_unpack(bits,r)",
    "topk_tail_kl(logits,idx,logp_t)",
    "topk_tail_kl_back(g,logits,idx,logp_t)",
    "opt_step_ex(x,g,p,m,s)",
    "tequila_mul_mat(p,s,x,b)",
    "tequila_mul_mat_id(p,s,x,ids,b)",
    "sparse_csr_mul_mat(rp,ci,v,x)",
    "sparse_csr_mul_mat_id(rp,ci,v,x,ids)",
    "super_expert_route(ids,se_ids)",
    "nestquant_e8_mul_mat(c,s,x,l1,l2)",
    "nestquant_e8_mul_mat_id(c,s,x,ids,l1,l2)",
    "flute_lut_mul_mat(p,s,lut,x,l1,l2)",
    "flute_lut_mul_mat_id(p,s,lut,x,ids,l1,l2)",
    "qtip_mul_mat(p,s,is,cb,x)",
    "qtip_mul_mat_id(p,s,is,cb,x,ids)",
    "dynaexq_override_id(y,x,ids)",
    "bitcos_mul_mat(bm,sg,off,s,x,b)",
    "bitcos_mul_mat_id(bm,sg,off,s,x,ids,b)",
    "tucker_contract(c,z,ids,ue,sc)",

    "sleep(x)",

    "sigmoid_back(x)",
    "moe_spec_mask(p,B,P,K)",
    "kv_2kb_encode(z,idx,dst)",
    "kv_2kb_attn(q,codes,wk,wv)",
};

static_assert(GGML_OP_COUNT == 150, "GGML_OP_COUNT != 150");

static_assert(GGML_OP_POOL_COUNT == 2, "GGML_OP_POOL_COUNT != 2");

static const char * GGML_UNARY_OP_NAME[GGML_UNARY_OP_COUNT] = {
    "ABS",
    "SGN",
    "NEG",
    "STEP",
    "TANH",
    "ELU",
    "RELU",
    "SIGMOID",
    "GELU",
    "GELU_QUICK",
    "SILU",
    "HARDSWISH",
    "HARDSIGMOID",
    "EXP",
    "EXPM1",
    "SOFTPLUS",
    "GELU_ERF",
    "XIELU",
    "FLOOR",
    "CEIL",
    "ROUND",
    "TRUNC",
    "SIGN_STE",
    "MXFP4_EDEN_STE",
};

static_assert(GGML_UNARY_OP_COUNT == 24, "GGML_UNARY_OP_COUNT != 24");

static const char * GGML_GLU_OP_NAME[GGML_GLU_OP_COUNT] = {
    "REGLU",
    "GEGLU",
    "SWIGLU",
    "SWIGLU_OAI",
    "GEGLU_ERF",
    "GEGLU_QUICK",
    "SWIGLU_LIMIT",
    "SWIGLU_CLAMP",
};

static_assert(GGML_GLU_OP_COUNT == 8, "GGML_GLU_OP_COUNT != 8");

static_assert(sizeof(struct ggml_object)%GGML_MEM_ALIGN == 0, "ggml_object size must be a multiple of GGML_MEM_ALIGN");
static_assert(sizeof(struct ggml_tensor)%GGML_MEM_ALIGN == 0, "ggml_tensor size must be a multiple of GGML_MEM_ALIGN");


////////////////////////////////////////////////////////////////////////////////

void ggml_print_object(const struct ggml_object * obj) {
    GGML_LOG_INFO(" - ggml_object: type = %d, offset = %zu, size = %zu, next = %p\n",
            obj->type, obj->offs, obj->size, (const void *) obj->next);
}

void ggml_print_objects(const struct ggml_context * ctx) {
    struct ggml_object * obj = ctx->objects_begin;

    GGML_LOG_INFO("%s: objects in context %p:\n", __func__, (const void *) ctx);

    while (obj != NULL) {
        ggml_print_object(obj);
        obj = obj->next;
    }

    GGML_LOG_INFO("%s: --- end ---\n", __func__);
}

int64_t ggml_nelements(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[0]*tensor->ne[1]*tensor->ne[2]*tensor->ne[3];
}

int64_t ggml_nrows(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[1]*tensor->ne[2]*tensor->ne[3];
}

size_t ggml_nbytes(const struct ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] <= 0) {
            return 0;
        }
    }

    size_t nbytes;
    const size_t blck_size = ggml_blck_size(tensor->type);
    if (blck_size == 1) {
        nbytes = ggml_type_size(tensor->type);
        for (int i = 0; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }
    else {
        nbytes = tensor->ne[0]*tensor->nb[0]/blck_size;
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            nbytes += (tensor->ne[i] - 1)*tensor->nb[i];
        }
    }

    return nbytes;
}

size_t ggml_nbytes_pad(const struct ggml_tensor * tensor) {
    return GGML_PAD(ggml_nbytes(tensor), GGML_MEM_ALIGN);
}

int64_t ggml_blck_size(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return type_traits[type].blck_size;
}

size_t ggml_type_size(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return type_traits[type].type_size;
}

size_t ggml_row_size(enum ggml_type type, int64_t ne) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    assert(ne % ggml_blck_size(type) == 0);
    return ggml_type_size(type)*ne/ggml_blck_size(type);
}

const char * ggml_type_name(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return type_traits[type].type_name;
}

bool ggml_is_quantized(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    return type_traits[type].is_quantized;
}

bool ggml_needs_scale(enum ggml_type type) {
    assert(type >= 0);
    assert(type < GGML_TYPE_COUNT);
    switch (type) {
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

const char * ggml_op_name(enum ggml_op op) {
    return GGML_OP_NAME[op];
}

const char * ggml_op_symbol(enum ggml_op op) {
    return GGML_OP_SYMBOL[op];
}

const char * ggml_unary_op_name(enum ggml_unary_op op) {
    return GGML_UNARY_OP_NAME[op];
}

const char * ggml_glu_op_name(enum ggml_glu_op op) {
    return GGML_GLU_OP_NAME[op];
}

const char * ggml_op_desc(const struct ggml_tensor * t) {
    if (t->op == GGML_OP_UNARY) {
        enum ggml_unary_op uop = ggml_get_unary_op(t);
        return ggml_unary_op_name(uop);
    }
    if (t->op == GGML_OP_GLU) {
        enum ggml_glu_op gop = ggml_get_glu_op(t);
        return ggml_glu_op_name(gop);
    }
    const char * id = ggml_internal_op_id(t);
    if (id != NULL) {
        return id;
    }
    return ggml_op_name(t->op);
}

size_t ggml_element_size(const struct ggml_tensor * tensor) {
    return ggml_type_size(tensor->type);
}

bool ggml_is_scalar(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[0] == 1 && tensor->ne[1] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool ggml_is_vector(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[1] == 1 && tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool ggml_is_matrix(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->ne[2] == 1 && tensor->ne[3] == 1;
}

bool ggml_is_3d(const struct ggml_tensor * tensor) {
    return tensor->ne[3] == 1;
}

int ggml_n_dims(const struct ggml_tensor * tensor) {
    for (int i = GGML_MAX_DIMS - 1; i >= 1; --i) {
        if (tensor->ne[i] > 1) {
            return i + 1;
        }
    }
    return 1;
}

enum ggml_type ggml_ftype_to_ggml_type(enum ggml_ftype ftype) {
    enum ggml_type wtype = GGML_TYPE_COUNT;

    switch (ftype) {
        case GGML_FTYPE_ALL_F32:              wtype = GGML_TYPE_F32;   break;
        case GGML_FTYPE_MOSTLY_F16:           wtype = GGML_TYPE_F16;   break;
        case GGML_FTYPE_MOSTLY_BF16:          wtype = GGML_TYPE_BF16;  break;
        case GGML_FTYPE_MOSTLY_Q4_0:          wtype = GGML_TYPE_Q4_0;  break;
        case GGML_FTYPE_MOSTLY_Q4_1:          wtype = GGML_TYPE_Q4_1;  break;
        case GGML_FTYPE_MOSTLY_Q1_0:          wtype = GGML_TYPE_Q1_0;  break;
        case GGML_FTYPE_MOSTLY_Q2_0:          wtype = GGML_TYPE_Q2_0;  break;
        case GGML_FTYPE_MOSTLY_PTQ1_0:        wtype = GGML_TYPE_PTQ1_0; break;
        case GGML_FTYPE_MOSTLY_Q5_0:          wtype = GGML_TYPE_Q5_0;  break;
        case GGML_FTYPE_MOSTLY_Q5_1:          wtype = GGML_TYPE_Q5_1;  break;
        case GGML_FTYPE_MOSTLY_Q8_0:          wtype = GGML_TYPE_Q8_0;  break;
        case GGML_FTYPE_MOSTLY_MXFP4:         wtype = GGML_TYPE_MXFP4; break;
        case GGML_FTYPE_MOSTLY_NVFP4:         wtype = GGML_TYPE_NVFP4; break;
        case GGML_FTYPE_MOSTLY_F8_E4M3:       wtype = GGML_TYPE_F8_E4M3; break;
        case GGML_FTYPE_MOSTLY_NF4:           wtype = GGML_TYPE_NF4;   break;
        case GGML_FTYPE_MOSTLY_TQ3_0:         wtype = GGML_TYPE_TQ3_0; break;
        case GGML_FTYPE_MOSTLY_TQ4_0:         wtype = GGML_TYPE_TQ4_0; break;
        case GGML_FTYPE_MOSTLY_PQ5_0:         wtype = GGML_TYPE_PQ5_0; break;
        case GGML_FTYPE_MOSTLY_PQ3_0:         wtype = GGML_TYPE_PQ3_0; break;
        case GGML_FTYPE_MOSTLY_PQ4_0:         wtype = GGML_TYPE_PQ4_0; break;
        case GGML_FTYPE_MOSTLY_PQ4_1:         wtype = GGML_TYPE_PQ4_1; break;
        case GGML_FTYPE_MOSTLY_PQ4_2:         wtype = GGML_TYPE_PQ4_2; break;
        case GGML_FTYPE_MOSTLY_Q2_K:          wtype = GGML_TYPE_Q2_K;  break;
        case GGML_FTYPE_MOSTLY_Q3_K:          wtype = GGML_TYPE_Q3_K;  break;
        case GGML_FTYPE_MOSTLY_Q4_K:          wtype = GGML_TYPE_Q4_K;  break;
        case GGML_FTYPE_MOSTLY_Q5_K:          wtype = GGML_TYPE_Q5_K;  break;
        case GGML_FTYPE_MOSTLY_Q6_K:          wtype = GGML_TYPE_Q6_K;  break;
        case GGML_FTYPE_MOSTLY_IQ2_XXS:       wtype = GGML_TYPE_IQ2_XXS;  break;
        case GGML_FTYPE_MOSTLY_IQ2_XS:        wtype = GGML_TYPE_IQ2_XS;   break;
        case GGML_FTYPE_MOSTLY_IQ3_XXS:       wtype = GGML_TYPE_IQ3_XXS;  break;
        case GGML_FTYPE_MOSTLY_IQ1_S:         wtype = GGML_TYPE_IQ1_S;    break;
        case GGML_FTYPE_MOSTLY_IQ1_M:         wtype = GGML_TYPE_IQ1_M;    break;
        case GGML_FTYPE_MOSTLY_IQ4_NL:        wtype = GGML_TYPE_IQ4_NL;   break;
        case GGML_FTYPE_MOSTLY_IQ4_XS:        wtype = GGML_TYPE_IQ4_XS;   break;
        case GGML_FTYPE_MOSTLY_IQ3_S:         wtype = GGML_TYPE_IQ3_S;    break;
        case GGML_FTYPE_MOSTLY_IQ2_S:         wtype = GGML_TYPE_IQ2_S;    break;
        case GGML_FTYPE_UNKNOWN:              wtype = GGML_TYPE_COUNT; break;
        case GGML_FTYPE_MOSTLY_Q4_1_SOME_F16: wtype = GGML_TYPE_COUNT; break;
    }

    GGML_ASSERT(wtype != GGML_TYPE_COUNT);

    return wtype;
}

size_t ggml_tensor_overhead(void) {
    return GGML_OBJECT_SIZE + GGML_TENSOR_SIZE;
}

bool ggml_is_transposed(const struct ggml_tensor * tensor) {
    return tensor->nb[0] > tensor->nb[1];
}

static bool ggml_is_contiguous_m_n(const struct ggml_tensor * tensor, int m, int n) {
    size_t next_nb = ggml_type_size(tensor->type);
    if (tensor->ne[0] != ggml_blck_size(tensor->type) && tensor->nb[0] != next_nb) {
        return false;
    }
    next_nb *= tensor->ne[0]/ggml_blck_size(tensor->type);
    for (int i = 1; i < n; i++) {
        if (i > m) {
            if (tensor->ne[i] != 1 && tensor->nb[i] != next_nb) {
                return false;
            }
            next_nb *= tensor->ne[i];
        } else {
            // this dimension does not need to be contiguous
            next_nb = tensor->ne[i]*tensor->nb[i];
        }
    }
    return true;
}

bool ggml_is_contiguous(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_0(tensor);
}

bool ggml_is_contiguous_0(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 0, GGML_MAX_DIMS);
}

bool ggml_is_contiguous_1(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 1, GGML_MAX_DIMS);
}

bool ggml_is_contiguous_2(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 2, GGML_MAX_DIMS);
}

bool ggml_is_contiguous_to_1(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 0, 1);
}

bool ggml_is_contiguous_to_2(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 0, 2);
}

bool ggml_is_contiguous_to_3(const struct ggml_tensor * tensor) {
    return ggml_is_contiguous_m_n(tensor, 0, 3);
}

bool ggml_is_contiguously_allocated(const struct ggml_tensor * tensor) {
    return ggml_nbytes(tensor) == ggml_nelements(tensor) * ggml_type_size(tensor->type)/ggml_blck_size(tensor->type);
}

bool ggml_is_permuted(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return tensor->nb[0] > tensor->nb[1] || tensor->nb[1] > tensor->nb[2] || tensor->nb[2] > tensor->nb[3];
}

bool ggml_is_contiguous_channels(const struct ggml_tensor * tensor) {
    return
        tensor->nb[0] > tensor->nb[2] &&
        tensor->nb[1] > tensor->nb[0] &&
        tensor->nb[2] == ggml_type_size(tensor->type);
}

bool ggml_is_contiguous_rows(const struct ggml_tensor * tensor) {
    return
        tensor->ne[0] == ggml_blck_size(tensor->type) ||
        tensor->nb[0] == ggml_type_size(tensor->type);
}

static inline bool ggml_is_padded_1d(const struct ggml_tensor * tensor) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return
        tensor->nb[0] == ggml_type_size(tensor->type) &&
        tensor->nb[2] == tensor->nb[1]*tensor->ne[1] &&
        tensor->nb[3] == tensor->nb[2]*tensor->ne[2];
}

bool ggml_is_empty(const struct ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (tensor->ne[i] == 0) {
            // empty if any dimension has no elements
            return true;
        }
    }
    return false;
}

bool ggml_are_same_shape(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return
        (t0->ne[0] == t1->ne[0]) &&
        (t0->ne[1] == t1->ne[1]) &&
        (t0->ne[2] == t1->ne[2]) &&
        (t0->ne[3] == t1->ne[3]);
}

bool ggml_are_same_stride(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return
        (t0->nb[0] == t1->nb[0]) &&
        (t0->nb[1] == t1->nb[1]) &&
        (t0->nb[2] == t1->nb[2]) &&
        (t0->nb[3] == t1->nb[3]);
}

bool ggml_is_view(const struct ggml_tensor * t) {
    return ggml_impl_is_view(t);
}

// check if t1 can be represented as a repetition of t0
bool ggml_can_repeat(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return ggml_is_empty(t0) ? ggml_is_empty(t1) :
        (t1->ne[0]%t0->ne[0] == 0) &&
        (t1->ne[1]%t0->ne[1] == 0) &&
        (t1->ne[2]%t0->ne[2] == 0) &&
        (t1->ne[3]%t0->ne[3] == 0);
}

static inline bool ggml_can_repeat_rows(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return (t0->ne[0] == t1->ne[0]) && ggml_can_repeat(t0, t1);
}

// assert that pointer is aligned to GGML_MEM_ALIGN
#define GGML_ASSERT_ALIGNED(ptr) \
    GGML_ASSERT(((uintptr_t) (ptr))%GGML_MEM_ALIGN == 0)

////////////////////////////////////////////////////////////////////////////////

struct ggml_context * ggml_init(struct ggml_init_params params) {
    static bool is_first_call = true;

    ggml_critical_section_start();

    if (is_first_call) {
        // initialize time system (required on Windows)
        ggml_time_init();

        is_first_call = false;
    }

    ggml_critical_section_end();

    struct ggml_context * ctx = GGML_MALLOC(sizeof(struct ggml_context));

    // allow to call ggml_init with 0 size
    if (params.mem_size == 0) {
        params.mem_size = GGML_MEM_ALIGN;
    }

    const size_t mem_size = params.mem_buffer ? params.mem_size : GGML_PAD(params.mem_size, GGML_MEM_ALIGN);

    *ctx = (struct ggml_context) {
        /*.mem_size           =*/ mem_size,
        /*.mem_buffer         =*/ params.mem_buffer ? params.mem_buffer : ggml_aligned_malloc(mem_size),
        /*.mem_buffer_owned   =*/ params.mem_buffer ? false : true,
        /*.no_alloc           =*/ params.no_alloc,
        /*.n_objects          =*/ 0,
        /*.objects_begin      =*/ NULL,
        /*.objects_end        =*/ NULL,
        /*.compute_type       =*/ GGML_TYPE_F32,
    };

    GGML_ASSERT(ctx->mem_buffer != NULL);

    GGML_ASSERT_ALIGNED(ctx->mem_buffer);

    GGML_PRINT_DEBUG("%s: context initialized\n", __func__);

    return ctx;
}

void ggml_reset(struct ggml_context * ctx) {
    if (ctx == NULL) {
        return;
    }

    ctx->n_objects     = 0;
    ctx->objects_begin = NULL;
    ctx->objects_end   = NULL;
}

void ggml_free(struct ggml_context * ctx) {
    if (ctx == NULL) {
        return;
    }

    if (ctx->mem_buffer_owned) {
        ggml_aligned_free(ctx->mem_buffer, ctx->mem_size);
    }

    GGML_FREE(ctx);
}

size_t ggml_used_mem(const struct ggml_context * ctx) {
    return ctx->objects_end == NULL ? 0 : ctx->objects_end->offs + ctx->objects_end->size;
}

bool ggml_get_no_alloc(struct ggml_context * ctx) {
    return ctx->no_alloc;
}

void ggml_set_no_alloc(struct ggml_context * ctx, bool no_alloc) {
    ctx->no_alloc = no_alloc;
}

void * ggml_get_mem_buffer(const struct ggml_context * ctx) {
    return ctx->mem_buffer;
}

size_t ggml_get_mem_size(const struct ggml_context * ctx) {
    return ctx->mem_size;
}

size_t ggml_get_max_tensor_size(const struct ggml_context * ctx) {
    size_t max_size = 0;

    for (struct ggml_tensor * tensor = ggml_get_first_tensor(ctx); tensor != NULL; tensor = ggml_get_next_tensor(ctx, tensor)) {
        size_t bytes = ggml_nbytes(tensor);
        max_size = MAX(max_size, bytes);
    }

    return max_size;
}

void ggml_set_compute_type(struct ggml_context * ctx, enum ggml_type type) {
    GGML_ASSERT(type == GGML_TYPE_F32 || type == GGML_TYPE_BF16);
    ctx->compute_type = type;
}

enum ggml_type ggml_get_compute_type(const struct ggml_context * ctx) {
    return ctx->compute_type;
}

void ggml_set_type(struct ggml_tensor * tensor, enum ggml_type type) {
    GGML_ASSERT(tensor->op == GGML_OP_MUL_MAT || tensor->op == GGML_OP_MUL_MAT_ID);
    GGML_ASSERT(type == GGML_TYPE_F32 || type == GGML_TYPE_BF16);
    GGML_ASSERT(tensor->data == NULL && tensor->buffer == NULL && tensor->view_src == NULL);

    // the result is contiguous, so its strides follow from the new type
    tensor->type  = type;
    tensor->nb[0] = ggml_type_size(type);
    tensor->nb[1] = tensor->nb[0]*(tensor->ne[0]/ggml_blck_size(type));
    for (int i = 2; i < GGML_MAX_DIMS; i++) {
        tensor->nb[i] = tensor->nb[i - 1]*tensor->ne[i - 1];
    }
}

////////////////////////////////////////////////////////////////////////////////

static struct ggml_object * ggml_new_object(struct ggml_context * ctx, enum ggml_object_type type, size_t size) {
    // always insert objects at the end of the context's memory pool
    struct ggml_object * obj_cur = ctx->objects_end;

    const size_t cur_offs = obj_cur == NULL ? 0 : obj_cur->offs;
    const size_t cur_size = obj_cur == NULL ? 0 : obj_cur->size;
    const size_t cur_end  = cur_offs + cur_size;

    // align to GGML_MEM_ALIGN
    GGML_ASSERT(size <= SIZE_MAX - (GGML_MEM_ALIGN - 1));
    size_t size_needed = GGML_PAD(size, GGML_MEM_ALIGN);

    char * const mem_buffer = ctx->mem_buffer;
    struct ggml_object * const obj_new = (struct ggml_object *)(mem_buffer + cur_end);

    // integer overflow checks
    if (cur_end > SIZE_MAX - size_needed) {
        GGML_LOG_WARN("%s: overflow detected in cur_end (%zu) + size_needed (%zu)\n", __func__, cur_end, size_needed);
        return NULL;
    }
    if (cur_end + size_needed > SIZE_MAX - GGML_OBJECT_SIZE) {
        GGML_LOG_WARN("%s: overflow detected in cur_end (%zu) + size_needed (%zu) + GGML_OBJECT_SIZE (%zu)\n", __func__,
                cur_end, size_needed, (size_t) GGML_OBJECT_SIZE);
        return NULL;
    }

    if (cur_end + size_needed + GGML_OBJECT_SIZE > ctx->mem_size) {
        GGML_LOG_WARN("%s: not enough space in the context's memory pool (needed %zu, available %zu)\n",
                __func__, cur_end + size_needed + GGML_OBJECT_SIZE, ctx->mem_size);
#ifndef NDEBUG
        GGML_ABORT("not enough space in the context's memory pool");
#endif
        return NULL;
    }

    *obj_new = (struct ggml_object) {
        .offs = cur_end + GGML_OBJECT_SIZE,
        .size = size_needed,
        .next = NULL,
        .type = type,
    };

    GGML_ASSERT_ALIGNED(mem_buffer + obj_new->offs);

    if (obj_cur != NULL) {
        obj_cur->next = obj_new;
    } else {
        // this is the first object in this context
        ctx->objects_begin = obj_new;
    }

    ctx->objects_end = obj_new;

    //printf("%s: inserted new object at %zu, size = %zu\n", __func__, cur_end, obj_new->size);

    return obj_new;
}

static struct ggml_tensor * ggml_new_tensor_impl(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int                   n_dims,
        const int64_t       * ne,
        const size_t        * nb,
        struct ggml_tensor  * view_src,
        size_t                view_offs) {

    GGML_ASSERT(type >= 0 && type < GGML_TYPE_COUNT);
    GGML_ASSERT(n_dims >= 1 && n_dims <= GGML_MAX_DIMS);

    // find the base tensor and absolute offset
    if (view_src != NULL && view_src->view_src != NULL) {
        view_offs += view_src->view_offs;
        view_src   = view_src->view_src;
    }

    // validate number of elements to fit in int64_t
    int64_t current_nelements = ne[0];
    for (int i = 1; i < n_dims; i++) {
        if (ne[i] > 1) {
            GGML_ASSERT(INT64_MAX / ne[i] > current_nelements);
            current_nelements *= ne[i];
        }
    }

    size_t data_size = ggml_row_size(type, ne[0]);
    for (int i = 1; i < n_dims; i++) {
        data_size *= ne[i];
    }

    void * data = view_src != NULL ? view_src->data : NULL;
    if (data != NULL) {
        data = (char *) data + view_offs;
    }

    size_t obj_alloc_size = 0;

    if (view_src == NULL && !ctx->no_alloc) {
        // allocate tensor data in the context's memory pool
        obj_alloc_size = data_size;
    }

    GGML_ASSERT(GGML_TENSOR_SIZE <= SIZE_MAX - obj_alloc_size);

    struct ggml_object * const obj_new = ggml_new_object(ctx, GGML_OBJECT_TYPE_TENSOR, GGML_TENSOR_SIZE + obj_alloc_size);
    GGML_ASSERT(obj_new);

    struct ggml_tensor * const result = (struct ggml_tensor *)((char *)ctx->mem_buffer + obj_new->offs);

    *result = (struct ggml_tensor) {
        /*.type         =*/ type,
        /*.buffer       =*/ NULL,
        /*.ne           =*/ { 1, 1, 1, 1 },
        /*.nb           =*/ { 0, 0, 0, 0 },
        /*.op           =*/ GGML_OP_NONE,
        /*.op_params    =*/ { 0 },
        /*.flags        =*/ 0,
        /*.src          =*/ { NULL },
        /*.view_src     =*/ view_src,
        /*.view_offs    =*/ view_offs,
        /*.data         =*/ obj_alloc_size > 0 ? (void *)(result + 1) : data,
        /*.name         =*/ { 0 },
        /*.extra        =*/ NULL,
        /*.padding      =*/ { 0 },
    };

    // TODO: this should not be needed as long as we don't rely on aligned SIMD loads
    //GGML_ASSERT_ALIGNED(result->data);

    for (int i = 0; i < n_dims; i++) {
        result->ne[i] = ne[i];
    }

    // a view built with strides takes them from the caller, any other tensor is contiguous
    if (nb != NULL) {
        for (int i = 0; i < GGML_MAX_DIMS; i++) {
            result->nb[i] = nb[i];
        }
    } else {
        result->nb[0] = ggml_type_size(type);
        result->nb[1] = result->nb[0]*(result->ne[0]/ggml_blck_size(type));
        for (int i = 2; i < GGML_MAX_DIMS; i++) {
            result->nb[i] = result->nb[i - 1]*result->ne[i - 1];
        }
    }

    // a view stays inside its source, over the bytes its strides actually reach
    const size_t view_size = ggml_nbytes(result);
    GGML_ASSERT(view_src == NULL || view_size == 0 || view_size + view_offs <= ggml_nbytes(view_src));

    ctx->n_objects++;

    return result;
}

struct ggml_tensor * ggml_new_tensor(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int                   n_dims,
        const int64_t       * ne) {
    return ggml_new_tensor_impl(ctx, type, n_dims, ne, NULL, NULL, 0);
}

struct ggml_tensor * ggml_new_tensor_1d(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int64_t ne0) {
    return ggml_new_tensor(ctx, type, 1, &ne0);
}

struct ggml_tensor * ggml_new_tensor_2d(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int64_t ne0,
        int64_t ne1) {
    const int64_t ne[2] = { ne0, ne1 };
    return ggml_new_tensor(ctx, type, 2, ne);
}

struct ggml_tensor * ggml_new_tensor_3d(
        struct ggml_context * ctx,
        enum   ggml_type      type,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2) {
    const int64_t ne[3] = { ne0, ne1, ne2 };
    return ggml_new_tensor(ctx, type, 3, ne);
}

struct ggml_tensor * ggml_new_tensor_4d(
        struct ggml_context * ctx,
        enum   ggml_type type,
        int64_t ne0,
        int64_t ne1,
        int64_t ne2,
        int64_t ne3) {
    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    return ggml_new_tensor(ctx, type, 4, ne);
}

void * ggml_new_buffer(struct ggml_context * ctx, size_t nbytes) {
    struct ggml_object * obj = ggml_new_object(ctx, GGML_OBJECT_TYPE_WORK_BUFFER, nbytes);

    return (uint8_t *)ctx->mem_buffer + obj->offs;
}

struct ggml_tensor * ggml_dup_tensor(struct ggml_context * ctx, const struct ggml_tensor * src) {
    return ggml_new_tensor(ctx, src->type, GGML_MAX_DIMS, src->ne);
}

void ggml_unravel_index(const struct ggml_tensor * tensor, int64_t i, int64_t * i0, int64_t * i1, int64_t * i2, int64_t * i3) {
    const int64_t ne2 = tensor->ne[2];
    const int64_t ne1 = tensor->ne[1];
    const int64_t ne0 = tensor->ne[0];

    const int64_t i3_ = (i/(ne2*ne1*ne0));
    const int64_t i2_ = (i - i3_*ne2*ne1*ne0)/(ne1*ne0);
    const int64_t i1_ = (i - i3_*ne2*ne1*ne0 - i2_*ne1*ne0)/ne0;
    const int64_t i0_ = (i - i3_*ne2*ne1*ne0 - i2_*ne1*ne0 - i1_*ne0);

    if (i0) {
        * i0 = i0_;
    }
    if (i1) {
        * i1 = i1_;
    }
    if (i2) {
        * i2 = i2_;
    }
    if (i3) {
        * i3 = i3_;
    }
}

void * ggml_get_data(const struct ggml_tensor * tensor) {
    return tensor->data;
}

float * ggml_get_data_f32(const struct ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);
    return (float *)(tensor->data);
}

enum ggml_unary_op ggml_get_unary_op(const struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_UNARY);
    return (enum ggml_unary_op) ggml_get_op_params_i32(tensor, 0);
}

enum ggml_glu_op ggml_get_glu_op(const struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_GLU);
    return (enum ggml_glu_op) ggml_get_op_params_i32(tensor, 0);
}

const char * ggml_get_name(const struct ggml_tensor * tensor) {
    return tensor->name;
}

struct ggml_tensor * ggml_set_name(struct ggml_tensor * tensor, const char * name) {
    size_t i;
    for (i = 0; i < sizeof(tensor->name) - 1 && name[i] != '\0'; i++) {
        tensor->name[i] = name[i];
    }
    tensor->name[i] = '\0';
    return tensor;
}

struct ggml_tensor * ggml_format_name(struct ggml_tensor * tensor, const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(tensor->name, sizeof(tensor->name), fmt, args);
    va_end(args);
    return tensor;
}

struct ggml_tensor * ggml_view_tensor(
        struct ggml_context * ctx,
        struct ggml_tensor  * src) {
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, src->type, GGML_MAX_DIMS, src->ne, src->nb, src, 0);
    ggml_format_name(result, "%s (view)", src->name);

    return result;
}

struct ggml_tensor * ggml_get_first_tensor(const struct ggml_context * ctx) {
    struct ggml_object * obj = ctx->objects_begin;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == GGML_OBJECT_TYPE_TENSOR) {
            return (struct ggml_tensor *)(mem_buffer + obj->offs);
        }

        obj = obj->next;
    }

    return NULL;
}

struct ggml_tensor * ggml_get_next_tensor(const struct ggml_context * ctx, struct ggml_tensor * tensor) {
    struct ggml_object * obj = (struct ggml_object *) ((char *)tensor - GGML_OBJECT_SIZE);
    obj = obj->next;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == GGML_OBJECT_TYPE_TENSOR) {
            return (struct ggml_tensor *)(mem_buffer + obj->offs);
        }

        obj = obj->next;
    }

    return NULL;
}

struct ggml_tensor * ggml_get_tensor(struct ggml_context * ctx, const char * name) {
    struct ggml_object * obj = ctx->objects_begin;

    char * const mem_buffer = ctx->mem_buffer;

    while (obj != NULL) {
        if (obj->type == GGML_OBJECT_TYPE_TENSOR) {
            struct ggml_tensor * cur = (struct ggml_tensor *)(mem_buffer + obj->offs);
            if (strcmp(cur->name, name) == 0) {
                return cur;
            }
        }

        obj = obj->next;
    }

    return NULL;
}

////////////////////////////////////////////////////////////////////////////////

// ggml_dup

static struct ggml_tensor * ggml_dup_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_DUP;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_dup(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_dup_impl(ctx, a, false);
}

struct ggml_tensor * ggml_dup_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_dup_impl(ctx, a, true);
}

// ggml_add

static struct ggml_tensor * ggml_add_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  inplace) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_ADD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_add(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_add_impl(ctx, a, b, false);
}

struct ggml_tensor * ggml_add_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_add_impl(ctx, a, b, true);
}

// ggml_add_scaled

struct ggml_tensor * ggml_add_scaled(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 scale) {
    GGML_ASSERT(ggml_are_same_shape(a, b));

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_ADD_SCALED;
    result->src[0] = a;
    result->src[1] = b;
    ggml_set_op_params_f32(result, 0, scale);

    return result;
}

// ggml_dsa_idx_reduce

struct ggml_tensor * ggml_dsa_idx_reduce(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * w,
        float                 scale) {
    GGML_ASSERT(s->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(s) && ggml_is_contiguous(w) && s->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1);
    GGML_ASSERT(w->ne[0] == s->ne[1] && w->ne[1] == s->ne[2]);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s->ne[0], s->ne[2]);

    ggml_set_op_params_f32(result, 0, scale);

    result->op     = GGML_OP_DSA_IDX_REDUCE;
    result->src[0] = s;
    result->src[1] = w;

    return result;
}

// ggml_dsv4_actq

struct ggml_tensor * ggml_dsv4_actq(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   mode,
        int                   block,
        bool                  round_scale) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(mode == GGML_DSV4_ACTQ_FP8_E4M3 || mode == GGML_DSV4_ACTQ_FP4_E2M1);
    GGML_ASSERT(block > 0 && a->ne[0] % block == 0);
    GGML_ASSERT(a->nb[0] == sizeof(float));
    GGML_ASSERT(mode == GGML_DSV4_ACTQ_FP8_E4M3 || round_scale); // the fp4 kernel always rounds its scale

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, a->ne);

    ggml_set_op_params_i32(result, 0, mode);
    ggml_set_op_params_i32(result, 1, block);
    ggml_set_op_params_i32(result, 2, round_scale ? 1 : 0);

    result->op     = GGML_OP_DSV4_ACTQ;
    result->src[0] = a;

    return result;
}

// ggml_dsv4_moe_wsum

struct ggml_tensor * ggml_dsv4_moe_wsum(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * w) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
    GGML_ASSERT(x->ne[3] == 1 && w->ne[0] == 1 && w->ne[1] == x->ne[1] && w->ne[2] == x->ne[2] && w->ne[3] == 1);
    GGML_ASSERT(ggml_is_contiguous(x) && ggml_is_contiguous(w));

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, x->ne[0], x->ne[2]);

    result->op     = GGML_OP_DSV4_MOE_WSUM;
    result->src[0] = x;
    result->src[1] = w;

    return result;
}

// ggml_dsv4_idx_score

struct ggml_tensor * ggml_dsv4_idx_score(
        struct ggml_context * ctx,
        struct ggml_tensor  * k,
        struct ggml_tensor  * q,
        struct ggml_tensor  * w,
        struct ggml_tensor  * mask) {
    GGML_ASSERT(k->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && mask->type == GGML_TYPE_F32);
    GGML_ASSERT(q->ne[3] == 1 && k->ne[2] == 1 && k->ne[3] == 1 && w->ne[2] == 1 && w->ne[3] == 1 && mask->ne[2] == 1 && mask->ne[3] == 1);
    GGML_ASSERT(k->ne[0] == q->ne[0] && w->ne[0] == q->ne[1] && w->ne[1] == q->ne[2] && mask->ne[0] == k->ne[1] && mask->ne[1] == q->ne[2]);
    GGML_ASSERT(k->nb[0] == sizeof(float) && ggml_is_contiguous(q) && ggml_is_contiguous(w) && ggml_is_contiguous(mask));

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k->ne[1], q->ne[2]);

    result->op     = GGML_OP_DSV4_IDX_SCORE;
    result->src[0] = k;
    result->src[1] = q;
    result->src[2] = w;
    result->src[3] = mask;

    return result;
}

struct ggml_tensor * ggml_dsv4_idx_score_batched(
        struct ggml_context * ctx,
        struct ggml_tensor  * k,
        struct ggml_tensor  * q,
        struct ggml_tensor  * w,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * slots) {
    GGML_ASSERT(k->type == GGML_TYPE_F32 && q->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && mask->type == GGML_TYPE_F32 && slots->type == GGML_TYPE_I32);
    const int64_t B = q->ne[3], Tq = q->ne[2];
    GGML_ASSERT(k->ne[3] == 1 && w->ne[3] == 1 && mask->ne[3] == 1 && ggml_nelements(slots) == B && ggml_is_contiguous(slots));
    GGML_ASSERT(k->ne[0] == q->ne[0] && w->ne[0] == q->ne[1] && w->ne[1] == Tq && w->ne[2] == B && mask->ne[0] == k->ne[1] && mask->ne[1] == Tq && mask->ne[2] == B);
    GGML_ASSERT(k->nb[0] == sizeof(float) && ggml_is_contiguous(q) && ggml_is_contiguous(w) && ggml_is_contiguous(mask));

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, k->ne[1], Tq, B);

    result->op     = GGML_OP_DSV4_IDX_SCORE;
    result->src[0] = k;
    result->src[1] = q;
    result->src[2] = w;
    result->src[3] = mask;
    result->src[4] = slots;

    return result;
}

// ggml_dsv4_topk

struct ggml_tensor * ggml_dsv4_topk(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   k) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 && a->ne[2] == 1 && a->ne[3] == 1);
    GGML_ASSERT(k > 0 && k <= a->ne[0] && a->nb[0] == sizeof(float));

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, a->ne[1]);

    result->op     = GGML_OP_DSV4_TOPK;
    result->src[0] = a;

    return result;
}

// ggml_littlebit_mul_mat

struct ggml_tensor * ggml_littlebit_unpack(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed_signs,
        int64_t               rank) {
    GGML_ASSERT(packed_signs->type == GGML_TYPE_I8);
    GGML_ASSERT(rank > 0);
    GGML_ASSERT(packed_signs->ne[0] == (rank + 7) / 8);
    GGML_ASSERT(packed_signs->ne[2] == 1 && packed_signs->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, packed_signs->ne[1]);
    result->op     = GGML_OP_LITTLEBIT_UNPACK;
    result->src[0] = packed_signs;
    return result;
}

struct ggml_tensor * ggml_littlebit_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * u,
        struct ggml_tensor  * x,
        struct ggml_tensor  * v,
        struct ggml_tensor  * h,
        struct ggml_tensor  * g,
        struct ggml_tensor  * l) {
    const int64_t d_out = u->ne[1];
    const int64_t d_in  = v->ne[1];
    const int64_t r     = l->ne[0];
    GGML_ASSERT(u->type == GGML_TYPE_I8 && v->type == GGML_TYPE_I8);
    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(h->type == GGML_TYPE_F16 && g->type == GGML_TYPE_F16 && l->type == GGML_TYPE_F16);
    GGML_ASSERT(u->ne[0] == (r + 7) / 8 && v->ne[0] == (r + 7) / 8);
    GGML_ASSERT(x->ne[0] == d_in && x->ne[2] == 1 && x->ne[3] == 1);
    GGML_ASSERT(h->ne[0] == d_out && g->ne[0] == d_in);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, x->ne[1]);

    result->op     = GGML_OP_LITTLEBIT_MUL_MAT;
    result->src[0] = u;
    result->src[1] = x;
    result->src[2] = v;
    result->src[3] = h;
    result->src[4] = g;
    result->src[5] = l;

    return result;
}

struct ggml_tensor * ggml_littlebit_mul_mat_res(
        struct ggml_context * ctx,
        struct ggml_tensor  * u,
        struct ggml_tensor  * x,
        struct ggml_tensor  * v,
        struct ggml_tensor  * h,
        struct ggml_tensor  * g,
        struct ggml_tensor  * l,
        struct ggml_tensor  * ur,
        struct ggml_tensor  * vr,
        struct ggml_tensor  * hr,
        struct ggml_tensor  * gr,
        struct ggml_tensor  * lr) {
    struct ggml_tensor * result = ggml_littlebit_mul_mat(ctx, u, x, v, h, g, l);
    const int64_t rr = lr->ne[0];
    GGML_ASSERT(ur->type == GGML_TYPE_I8 && vr->type == GGML_TYPE_I8);
    GGML_ASSERT(hr->type == GGML_TYPE_F16 && gr->type == GGML_TYPE_F16 && lr->type == GGML_TYPE_F16);
    GGML_ASSERT(ur->ne[0] == (rr + 7) / 8 && vr->ne[0] == (rr + 7) / 8);
    GGML_ASSERT(ur->ne[1] == u->ne[1] && vr->ne[1] == v->ne[1]);
    GGML_ASSERT(hr->ne[0] == h->ne[0] && gr->ne[0] == g->ne[0]);

    result->src[6]  = ur;
    result->src[7]  = vr;
    result->src[8]  = hr;
    result->src[9]  = gr;
    result->src[10] = lr;
    return result;
}

void ggml_littlebit_set_act_bits(struct ggml_tensor * t, int bits) {
    GGML_ASSERT(t->op == GGML_OP_LITTLEBIT_MUL_MAT);
    GGML_ASSERT(bits == 16 || bits == 8 || bits == 6 || bits == 4);
    const int32_t b = bits == 16 ? 0 : bits;
    memcpy(t->op_params, &b, sizeof(b));
}

int ggml_littlebit_get_act_bits(const struct ggml_tensor * t) {
    int32_t b = 0;
    memcpy(&b, t->op_params, sizeof(b));
    return b == 0 ? 16 : b;
}

size_t ggml_littlebit_wsize(int64_t rb, int64_t d_in, int64_t n, int act_bits) {
    const size_t stride = (size_t) rb * 8;
    // a[n][stride] F32 + s_t[n] + s_a[n]
    size_t cur = sizeof(float) * (stride + 2) * (size_t) n;
    if (act_bits < 16) {
        cur += (size_t) n * (stride + (size_t) d_in);   // int8 codes: qa[n][stride] + qt[n][d_in]
    }
    return cur;
}

bool ggml_littlebit_act_overflow_ok(int64_t rb, int64_t d_in, int act_bits) {
    if (act_bits >= 16) {
        return true;
    }
    const int64_t qmax = ((int64_t) 1 << (act_bits - 1)) - 1;
    const int64_t terms = d_in > rb * 8 ? d_in : rb * 8;
    return terms * qmax < ((int64_t) 1 << 31);
}

// ggml_littlebit_mul_mat_id

struct ggml_tensor * ggml_littlebit_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * u,
        struct ggml_tensor  * x,
        struct ggml_tensor  * v,
        struct ggml_tensor  * h,
        struct ggml_tensor  * g,
        struct ggml_tensor  * l,
        struct ggml_tensor  * ids) {
    const int64_t d_out    = u->ne[1];
    const int64_t d_in     = v->ne[1];
    const int64_t r        = l->ne[0];
    const int64_t n_expert = u->ne[2];
    GGML_ASSERT(u->type == GGML_TYPE_I8 && v->type == GGML_TYPE_I8);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ids->type == GGML_TYPE_I32);
    GGML_ASSERT(h->type == GGML_TYPE_F16 && g->type == GGML_TYPE_F16 && l->type == GGML_TYPE_F16);
    GGML_ASSERT(u->ne[0] == (r + 7) / 8 && v->ne[0] == (r + 7) / 8);
    GGML_ASSERT(u->ne[3] == 1 && v->ne[3] == 1 && x->ne[3] == 1);
    GGML_ASSERT(v->ne[2] == n_expert && h->ne[1] == n_expert && g->ne[1] == n_expert && l->ne[1] == n_expert);
    GGML_ASSERT(x->ne[0] == d_in && h->ne[0] == d_out && g->ne[0] == d_in);
    // same shape contract as ggml_mul_mat_id: x is [d_in, n_x, n_tokens] (n_x = 1 or n_used, NOT the token count), ids is [n_used, n_tokens]
    GGML_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[1] == x->ne[2]);
    GGML_ASSERT(ids->ne[0] % x->ne[1] == 0);

    const int64_t ne[4] = { d_out, ids->ne[0], x->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_LITTLEBIT_MUL_MAT_ID;
    result->src[0] = u;
    result->src[1] = x;
    result->src[2] = v;
    result->src[3] = h;
    result->src[4] = g;
    result->src[5] = l;
    result->src[6] = ids;

    return result;
}

struct ggml_tensor * ggml_littlebit_mul_mat_id_res(
        struct ggml_context * ctx,
        struct ggml_tensor  * u,
        struct ggml_tensor  * x,
        struct ggml_tensor  * v,
        struct ggml_tensor  * h,
        struct ggml_tensor  * g,
        struct ggml_tensor  * l,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * ur,
        struct ggml_tensor  * vr,
        struct ggml_tensor  * hr,
        struct ggml_tensor  * gr,
        struct ggml_tensor  * lr) {
    struct ggml_tensor * result = ggml_littlebit_mul_mat_id(ctx, u, x, v, h, g, l, ids);
    const int64_t rr = lr->ne[0];
    const int64_t n_expert = u->ne[2];
    GGML_ASSERT(ur->type == GGML_TYPE_I8 && vr->type == GGML_TYPE_I8);
    GGML_ASSERT(hr->type == GGML_TYPE_F16 && gr->type == GGML_TYPE_F16 && lr->type == GGML_TYPE_F16);
    GGML_ASSERT(ur->ne[0] == (rr + 7) / 8 && vr->ne[0] == (rr + 7) / 8);
    GGML_ASSERT(ur->ne[1] == u->ne[1] && vr->ne[1] == v->ne[1] && ur->ne[3] == 1 && vr->ne[3] == 1);
    GGML_ASSERT(ur->ne[2] == n_expert && vr->ne[2] == n_expert && hr->ne[1] == n_expert && gr->ne[1] == n_expert && lr->ne[1] == n_expert);
    GGML_ASSERT(hr->ne[0] == h->ne[0] && gr->ne[0] == g->ne[0]);

    result->src[7]  = ur;
    result->src[8]  = vr;
    result->src[9]  = hr;
    result->src[10] = gr;
    result->src[11] = lr;
    return result;
}

// ggml_tequila_mul_mat

struct ggml_tensor * ggml_tequila_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * bias,
        struct ggml_tensor  * x,
        int64_t               d_in) {
    const int64_t d_out = packed->ne[1];
    GGML_ASSERT(d_in > 0 && d_in <= INT32_MAX);
    GGML_ASSERT(packed->type == GGML_TYPE_I8);
    GGML_ASSERT(packed->ne[0] == (d_in + 4) / 5 && packed->ne[2] == 1 && packed->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32);
    GGML_ASSERT((scales->ne[0] == d_out || scales->ne[0] == 1) && scales->ne[1] == 1 && scales->ne[2] == 1 && scales->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[2] == 1 && x->ne[3] == 1);
    if (bias != NULL) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_F16);
        GGML_ASSERT(bias->ne[0] == d_out && bias->ne[1] == 1 && bias->ne[2] == 1 && bias->ne[3] == 1);
    }

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, x->ne[1]);
    result->op     = GGML_OP_TEQUILA_MUL_MAT;
    result->src[0] = packed;
    result->src[1] = scales;
    result->src[2] = x;
    result->src[3] = bias;
    const int32_t d_in_i32 = (int32_t) d_in;
    memcpy(result->op_params, &d_in_i32, sizeof(d_in_i32));
    return result;
}

// ggml_tequila_mul_mat_id

struct ggml_tensor * ggml_tequila_mul_mat_id_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * bias,
        struct ggml_tensor  * lb_bias,
        struct ggml_tensor  * se_ids,
        struct ggml_tensor  * se_weights,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        int64_t               d_in) {
    const int64_t d_out    = packed->ne[1];
    const int64_t n_expert = packed->ne[2];
    GGML_ASSERT(d_in > 0 && d_in <= INT32_MAX);
    GGML_ASSERT(packed->type == GGML_TYPE_I8);
    GGML_ASSERT(packed->ne[0] == (d_in + 4) / 5 && packed->ne[3] == 1 && n_expert > 0);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32);
    GGML_ASSERT((scales->ne[0] == d_out || scales->ne[0] == 1) && scales->ne[1] == n_expert && scales->ne[2] == 1 && scales->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == x->ne[2] && ids->ne[0] % x->ne[1] == 0);
    if (bias != NULL) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_F16);
        GGML_ASSERT(bias->ne[0] == d_out && bias->ne[1] == n_expert && bias->ne[2] == 1 && bias->ne[3] == 1);
    }
    if (lb_bias != NULL) {
        GGML_ASSERT(lb_bias->type == GGML_TYPE_F32 || lb_bias->type == GGML_TYPE_F16);
        GGML_ASSERT(lb_bias->ne[0] == d_out && lb_bias->ne[1] == n_expert && lb_bias->ne[2] == 1 && lb_bias->ne[3] == 1);
    }
    GGML_ASSERT((se_ids == NULL) == (se_weights == NULL));
    if (se_ids != NULL) {
        GGML_ASSERT(se_ids->type == GGML_TYPE_I32 && se_ids->ne[0] > 0);
        GGML_ASSERT(se_weights->ne[0] == d_in && se_weights->ne[1] == d_out && se_weights->ne[2] == se_ids->ne[0] && se_weights->ne[3] == 1);
    }

    const int64_t ne[4] = { d_out, ids->ne[0], x->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    result->op     = GGML_OP_TEQUILA_MUL_MAT_ID;
    result->src[0] = packed;
    result->src[1] = scales;
    result->src[2] = x;
    result->src[3] = ids;
    result->src[4] = bias;
    result->src[5] = lb_bias;
    result->src[6] = se_ids;
    result->src[7] = se_weights;
    const int32_t d_in_i32 = (int32_t) d_in;
    memcpy(result->op_params, &d_in_i32, sizeof(d_in_i32));
    return result;
}

struct ggml_tensor * ggml_tequila_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * bias,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        int64_t               d_in) {
    return ggml_tequila_mul_mat_id_ext(ctx, packed, scales, bias, NULL, NULL, NULL, x, ids, d_in);
}

// ggml_bitcos_mul_mat

struct ggml_tensor * ggml_bitcos_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * bitmap,
        struct ggml_tensor  * signs,
        struct ggml_tensor  * row_nz_off,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * bias,
        struct ggml_tensor  * x,
        int64_t               d_in) {
    const int64_t d_out        = bitmap->ne[1];
    const int64_t bm_row_bytes = (d_in + 7) / 8;
    GGML_ASSERT(d_in > 0 && d_in <= INT32_MAX && d_out > 0);
    GGML_ASSERT(bitmap->type == GGML_TYPE_I8);
    GGML_ASSERT(bitmap->ne[0] == bm_row_bytes && bitmap->ne[2] == 1 && bitmap->ne[3] == 1);
    GGML_ASSERT(signs->type == GGML_TYPE_I8 && signs->ne[0] >= 1 && signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1);
    GGML_ASSERT(row_nz_off->type == GGML_TYPE_I32 && row_nz_off->ne[0] == d_out + 1 && row_nz_off->ne[1] == 1 && row_nz_off->ne[2] == 1 && row_nz_off->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32);
    GGML_ASSERT((scales->ne[0] == d_out || scales->ne[0] == 1) && scales->ne[1] == 1 && scales->ne[2] == 1 && scales->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[2] == 1 && x->ne[3] == 1);
    if (bias != NULL) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_F16);
        GGML_ASSERT(bias->ne[0] == d_out && bias->ne[1] == 1 && bias->ne[2] == 1 && bias->ne[3] == 1);
    }

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, x->ne[1]);
    result->op     = GGML_OP_BITCOS_MUL_MAT;
    result->src[0] = bitmap;
    result->src[1] = signs;
    result->src[2] = row_nz_off;
    result->src[3] = scales;
    result->src[4] = x;
    result->src[5] = bias;
    const int32_t params[2] = { (int32_t) d_in, bias != NULL ? 1 : 0 };
    memcpy(result->op_params, params, sizeof(params));
    return result;
}

// ggml_bitcos_mul_mat_id

struct ggml_tensor * ggml_bitcos_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * bitmap,
        struct ggml_tensor  * signs,
        struct ggml_tensor  * row_nz_off,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * bias,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        int64_t               d_in) {
    const int64_t d_out        = bitmap->ne[1];
    const int64_t n_expert     = bitmap->ne[2];
    const int64_t bm_row_bytes = (d_in + 7) / 8;
    GGML_ASSERT(d_in > 0 && d_in <= INT32_MAX && d_out > 0 && n_expert > 0);
    GGML_ASSERT(bitmap->type == GGML_TYPE_I8);
    GGML_ASSERT(bitmap->ne[0] == bm_row_bytes && bitmap->ne[3] == 1);
    GGML_ASSERT(signs->type == GGML_TYPE_I8 && signs->ne[0] >= 1 && signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1);
    GGML_ASSERT(row_nz_off->type == GGML_TYPE_I32 && row_nz_off->ne[0] == d_out * n_expert + 1 && row_nz_off->ne[1] == 1 && row_nz_off->ne[2] == 1 && row_nz_off->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 || scales->type == GGML_TYPE_F32);
    GGML_ASSERT((scales->ne[0] == d_out || scales->ne[0] == 1) && scales->ne[1] == n_expert && scales->ne[2] == 1 && scales->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] > 0 && x->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == x->ne[2] && ids->ne[0] % x->ne[1] == 0);
    if (bias != NULL) {
        GGML_ASSERT(bias->type == GGML_TYPE_F32 || bias->type == GGML_TYPE_F16);
        GGML_ASSERT(bias->ne[0] == d_out && bias->ne[1] == n_expert && bias->ne[2] == 1 && bias->ne[3] == 1);
    }

    const int64_t ne[4] = { d_out, ids->ne[0], x->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    result->op     = GGML_OP_BITCOS_MUL_MAT_ID;
    result->src[0] = bitmap;
    result->src[1] = signs;
    result->src[2] = row_nz_off;
    result->src[3] = scales;
    result->src[4] = x;
    result->src[5] = ids;
    result->src[6] = bias;
    const int32_t params[2] = { (int32_t) d_in, bias != NULL ? 1 : 0 };
    memcpy(result->op_params, params, sizeof(params));
    return result;
}

// ggml_sparse_csr_mul_mat

struct ggml_tensor * ggml_sparse_csr_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * row_ptr,
        struct ggml_tensor  * col_idx,
        struct ggml_tensor  * val,
        struct ggml_tensor  * x,
        int64_t               d_out) {
    GGML_ASSERT(d_out > 0);
    GGML_ASSERT(row_ptr->type == GGML_TYPE_I32 && row_ptr->ne[0] == d_out + 1 && row_ptr->ne[1] == 1 && row_ptr->ne[2] == 1 && row_ptr->ne[3] == 1);
    GGML_ASSERT(col_idx->type == GGML_TYPE_I32 && col_idx->ne[1] == 1 && col_idx->ne[2] == 1 && col_idx->ne[3] == 1);
    GGML_ASSERT((val->type == GGML_TYPE_F16 || val->type == GGML_TYPE_F32) && val->ne[0] == col_idx->ne[0] && val->ne[1] == 1 && val->ne[2] == 1 && val->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, x->ne[1]);
    result->op     = GGML_OP_SPARSE_CSR_MUL_MAT;
    result->src[0] = row_ptr;
    result->src[1] = col_idx;
    result->src[2] = val;
    result->src[3] = x;
    return result;
}

// ggml_sparse_csr_mul_mat_id

struct ggml_tensor * ggml_sparse_csr_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * row_ptr,
        struct ggml_tensor  * col_idx,
        struct ggml_tensor  * val,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        int64_t               d_out) {
    GGML_ASSERT(d_out > 0);
    GGML_ASSERT(row_ptr->type == GGML_TYPE_I32 && row_ptr->ne[0] >= d_out + 1 && (row_ptr->ne[0] - 1) % d_out == 0);
    GGML_ASSERT(row_ptr->ne[1] == 1 && row_ptr->ne[2] == 1 && row_ptr->ne[3] == 1);
    GGML_ASSERT(col_idx->type == GGML_TYPE_I32 && col_idx->ne[1] == 1 && col_idx->ne[2] == 1 && col_idx->ne[3] == 1);
    GGML_ASSERT((val->type == GGML_TYPE_F16 || val->type == GGML_TYPE_F32) && val->ne[0] == col_idx->ne[0] && val->ne[1] == 1 && val->ne[2] == 1 && val->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == x->ne[2] && ids->ne[0] % x->ne[1] == 0);

    const int64_t ne[4] = { d_out, ids->ne[0], x->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    result->op     = GGML_OP_SPARSE_CSR_MUL_MAT_ID;
    result->src[0] = row_ptr;
    result->src[1] = col_idx;
    result->src[2] = val;
    result->src[3] = x;
    result->src[4] = ids;
    return result;
}

// ggml_super_expert_route_{ids,mask}

struct ggml_tensor * ggml_super_expert_route_ids(
        struct ggml_context * ctx,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * se_ids) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(se_ids->type == GGML_TYPE_I32 && se_ids->ne[0] >= 1 && se_ids->ne[1] == 1 && se_ids->ne[2] == 1 && se_ids->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, ids->ne[0], ids->ne[1]);
    result->op     = GGML_OP_SUPER_EXPERT_ROUTE;
    result->src[0] = ids;
    result->src[1] = se_ids;
    const int32_t mode = 0;
    memcpy(result->op_params, &mode, sizeof(mode));
    return result;
}

struct ggml_tensor * ggml_super_expert_route_mask(
        struct ggml_context * ctx,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * se_ids) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(se_ids->type == GGML_TYPE_I32 && se_ids->ne[0] >= 1 && se_ids->ne[1] == 1 && se_ids->ne[2] == 1 && se_ids->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, ids->ne[0], ids->ne[1]);
    result->op     = GGML_OP_SUPER_EXPERT_ROUTE;
    result->src[0] = ids;
    result->src[1] = se_ids;
    const int32_t mode = 1;
    memcpy(result->op_params, &mode, sizeof(mode));
    return result;
}

// ggml_nestquant_e8_mul_mat

struct ggml_tensor * ggml_nestquant_e8_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * codes,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * x,
        struct ggml_tensor  * l1,
        struct ggml_tensor  * l2,
        int32_t               q,
        int32_t               group_size,
        int32_t               hadamard_dim) {
    const int64_t d_in  = x->ne[0];
    const int64_t d_out = codes->ne[1];
    GGML_ASSERT(q == 2 || q == 3 || q == 4);
    GGML_ASSERT(group_size > 0 && (group_size % 8) == 0);
    GGML_ASSERT(hadamard_dim == 0 || hadamard_dim == 8 || hadamard_dim == 16);
    GGML_ASSERT(d_in > 0 && d_out > 0 && (d_in % group_size) == 0);
    GGML_ASSERT(codes->type == (q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16));
    GGML_ASSERT(codes->ne[0] == d_in / 8 && codes->ne[2] == 1 && codes->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == d_in / group_size && scales->ne[1] == d_out && scales->ne[2] == 1 && scales->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1);
    GGML_ASSERT((l1 == NULL) == (l2 == NULL));
    int32_t rank = 0;
    if (l1 != NULL) {
        GGML_ASSERT(l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16);
        GGML_ASSERT(l1->ne[0] > 0 && l1->ne[0] <= INT32_MAX);
        rank = (int32_t) l1->ne[0];
        GGML_ASSERT(l1->ne[1] == d_out && l1->ne[2] == 1 && l1->ne[3] == 1);
        GGML_ASSERT(l2->ne[0] == d_in && l2->ne[1] == rank && l2->ne[2] == 1 && l2->ne[3] == 1);
    }

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, x->ne[1]);
    result->op     = GGML_OP_NESTQUANT_E8_MUL_MAT;
    result->src[0] = codes;
    result->src[1] = scales;
    result->src[2] = x;
    result->src[3] = l1;
    result->src[4] = l2;
    const int32_t params[4] = { q, group_size, rank, hadamard_dim };
    memcpy(result->op_params, params, sizeof(params));
    return result;
}

// ggml_nestquant_e8_mul_mat_id

struct ggml_tensor * ggml_nestquant_e8_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * codes,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * l1,
        struct ggml_tensor  * l2,
        int32_t               q,
        int32_t               group_size,
        int32_t               hadamard_dim) {
    const int64_t d_in     = x->ne[0];
    const int64_t d_out    = codes->ne[1];
    const int64_t n_expert = codes->ne[2];
    GGML_ASSERT(q == 2 || q == 3 || q == 4);
    GGML_ASSERT(group_size > 0 && (group_size % 8) == 0);
    GGML_ASSERT(hadamard_dim == 0 || hadamard_dim == 8 || hadamard_dim == 16);
    GGML_ASSERT(d_in > 0 && d_out > 0 && n_expert > 0 && (d_in % group_size) == 0);
    GGML_ASSERT(codes->type == (q == 2 ? GGML_TYPE_I8 : GGML_TYPE_I16));
    GGML_ASSERT(codes->ne[0] == d_in / 8 && codes->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == d_in / group_size && scales->ne[1] == d_out && scales->ne[2] == n_expert && scales->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[1] > 0 && x->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == x->ne[2] && ids->ne[0] % x->ne[1] == 0);
    GGML_ASSERT((l1 == NULL) == (l2 == NULL));
    int32_t rank = 0;
    if (l1 != NULL) {
        GGML_ASSERT(l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16);
        GGML_ASSERT(l1->ne[0] > 0 && l1->ne[0] <= INT32_MAX);
        rank = (int32_t) l1->ne[0];
        GGML_ASSERT(l1->ne[1] == d_out && l1->ne[2] == n_expert && l1->ne[3] == 1);
        GGML_ASSERT(l2->ne[0] == d_in && l2->ne[1] == rank && l2->ne[2] == n_expert && l2->ne[3] == 1);
    }

    const int64_t ne[4] = { d_out, ids->ne[0], x->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    result->op     = GGML_OP_NESTQUANT_E8_MUL_MAT_ID;
    result->src[0] = codes;
    result->src[1] = scales;
    result->src[2] = x;
    result->src[3] = ids;
    result->src[4] = l1;
    result->src[5] = l2;
    const int32_t params[4] = { q, group_size, rank, hadamard_dim };
    memcpy(result->op_params, params, sizeof(params));
    return result;
}

// ggml_flute_lut_mul_mat

struct ggml_tensor * ggml_flute_lut_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * vec_lut,
        struct ggml_tensor  * x,
        struct ggml_tensor  * l1,
        struct ggml_tensor  * l2,
        int32_t               bits,
        int32_t               group_size) {
    GGML_ASSERT(bits == 2 || bits == 4 || bits == 6 || bits == 8);
    const int64_t d_in      = x->ne[0];
    const int64_t d_out     = packed->ne[1];
    const int64_t k_bytes   = (d_in * bits) / 8;
    const int64_t lut_elems = (bits == 2) ? (256 * 4) : (bits == 4) ? (256 * 2) : (bits == 6) ? 64 : 256;
    GGML_ASSERT(group_size > 0 && (group_size % 4) == 0);
    GGML_ASSERT(d_in > 0 && d_out > 0 && (d_in % group_size) == 0);
    GGML_ASSERT(packed->type == GGML_TYPE_I8 && packed->ne[0] == k_bytes && packed->ne[2] == 1 && packed->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == d_in / group_size && scales->ne[1] == d_out && scales->ne[2] == 1 && scales->ne[3] == 1);
    GGML_ASSERT(vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == lut_elems && vec_lut->ne[1] == 1 && vec_lut->ne[2] == 1 && vec_lut->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[2] == 1 && x->ne[3] == 1);
    GGML_ASSERT((l1 == NULL) == (l2 == NULL));
    int32_t rank = 0;
    if (l1 != NULL) {
        GGML_ASSERT(l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16);
        GGML_ASSERT(l1->ne[0] > 0 && l1->ne[0] <= INT32_MAX);
        rank = (int32_t) l1->ne[0];
        GGML_ASSERT(l1->ne[1] == d_out && l1->ne[2] == 1 && l1->ne[3] == 1);
        GGML_ASSERT(l2->ne[0] == d_in && l2->ne[1] == rank && l2->ne[2] == 1 && l2->ne[3] == 1);
    }

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, x->ne[1]);
    result->op     = GGML_OP_FLUTE_LUT_MUL_MAT;
    result->src[0] = packed;
    result->src[1] = scales;
    result->src[2] = vec_lut;
    result->src[3] = x;
    result->src[4] = l1;
    result->src[5] = l2;
    const int32_t params[3] = { bits, group_size, rank };
    memcpy(result->op_params, params, sizeof(params));
    return result;
}

// ggml_flute_lut_mul_mat_id

struct ggml_tensor * ggml_flute_lut_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * vec_lut,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * l1,
        struct ggml_tensor  * l2,
        int32_t               bits,
        int32_t               group_size) {
    GGML_ASSERT(bits == 2 || bits == 4 || bits == 6 || bits == 8);
    const int64_t d_in      = x->ne[0];
    const int64_t d_out     = packed->ne[1];
    const int64_t n_expert  = packed->ne[2];
    const int64_t k_bytes   = (d_in * bits) / 8;
    const int64_t lut_elems = (bits == 2) ? (256 * 4) : (bits == 4) ? (256 * 2) : (bits == 6) ? 64 : 256;
    GGML_ASSERT(group_size > 0 && (group_size % 4) == 0);
    GGML_ASSERT(d_in > 0 && d_out > 0 && n_expert > 0 && (d_in % group_size) == 0);
    GGML_ASSERT(packed->type == GGML_TYPE_I8 && packed->ne[0] == k_bytes && packed->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == d_in / group_size && scales->ne[1] == d_out && scales->ne[2] == n_expert && scales->ne[3] == 1);
    GGML_ASSERT(vec_lut->type == GGML_TYPE_F32 && vec_lut->ne[0] == lut_elems && vec_lut->ne[1] == 1 && vec_lut->ne[2] == 1 && vec_lut->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[1] > 0 && x->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == x->ne[2] && ids->ne[0] % x->ne[1] == 0);
    GGML_ASSERT((l1 == NULL) == (l2 == NULL));
    int32_t rank = 0;
    if (l1 != NULL) {
        GGML_ASSERT(l1->type == GGML_TYPE_F16 && l2->type == GGML_TYPE_F16);
        GGML_ASSERT(l1->ne[0] > 0 && l1->ne[0] <= INT32_MAX);
        rank = (int32_t) l1->ne[0];
        GGML_ASSERT(l1->ne[1] == d_out && l1->ne[2] == n_expert && l1->ne[3] == 1);
        GGML_ASSERT(l2->ne[0] == d_in && l2->ne[1] == rank && l2->ne[2] == n_expert && l2->ne[3] == 1);
    }

    const int64_t ne[4] = { d_out, ids->ne[0], x->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    result->op     = GGML_OP_FLUTE_LUT_MUL_MAT_ID;
    result->src[0] = packed;
    result->src[1] = scales;
    result->src[2] = vec_lut;
    result->src[3] = x;
    result->src[4] = ids;
    result->src[5] = l1;
    result->src[6] = l2;
    const int32_t params[3] = { bits, group_size, rank };
    memcpy(result->op_params, params, sizeof(params));
    return result;
}

// ggml_qtip_mul_mat

struct ggml_tensor * ggml_qtip_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed_bits,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * init_states,
        struct ggml_tensor  * codebook,
        struct ggml_tensor  * x,
        int32_t               d_in,
        int32_t               L,
        int32_t               R,
        int32_t               group_size) {
    const int64_t d_out = packed_bits->ne[1];
    GGML_ASSERT(d_in > 0 && d_out > 0 && R >= 1 && R <= 8 && L >= R && L <= 12);
    GGML_ASSERT(group_size > 0 && (d_in % group_size) == 0);
    const int64_t row_bytes = ((int64_t) d_in * R + 7) / 8;
    const int64_t n_groups  = (int64_t) d_in / group_size;
    const int64_t cb_size   = (int64_t) 1 << L;
    GGML_ASSERT(packed_bits->type == GGML_TYPE_I8 && packed_bits->ne[0] == row_bytes && packed_bits->ne[2] == 1 && packed_bits->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == n_groups && scales->ne[1] == d_out && scales->ne[2] == 1 && scales->ne[3] == 1);
    GGML_ASSERT(init_states->type == GGML_TYPE_I16 && init_states->ne[0] == n_groups && init_states->ne[1] == d_out && init_states->ne[2] == 1 && init_states->ne[3] == 1);
    GGML_ASSERT(codebook->type == GGML_TYPE_F32 && codebook->ne[0] == cb_size && codebook->ne[1] == 1 && codebook->ne[2] == 1 && codebook->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[2] == 1 && x->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out, x->ne[1]);
    result->op     = GGML_OP_QTIP_MUL_MAT;
    result->src[0] = packed_bits;
    result->src[1] = scales;
    result->src[2] = init_states;
    result->src[3] = codebook;
    result->src[4] = x;
    const int32_t params[4] = { d_in, L, R, group_size };
    memcpy(result->op_params, params, sizeof(params));
    return result;
}

// ggml_tucker_core_contract

struct ggml_tensor * ggml_tucker_core_contract(
        struct ggml_context * ctx,
        struct ggml_tensor  * core,
        struct ggml_tensor  * z_in,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * u_e,
        struct ggml_tensor  * scale) {
    GGML_ASSERT(core != NULL && z_in != NULL && ids != NULL);
    GGML_ASSERT(core->type == GGML_TYPE_F16 || core->type == GGML_TYPE_F32 || core->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(z_in->type == GGML_TYPE_F32);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    const int64_t r_in   = core->ne[0];
    const int64_t r_out  = core->ne[1];
    const int64_t r_e    = core->ne[2];
    const int64_t n_used = ids->ne[0];
    const int64_t n_tok  = ids->ne[1];
    GGML_ASSERT(r_in > 0 && r_out > 0 && r_out <= INT32_MAX && r_e > 0 && core->ne[3] == 1);
    GGML_ASSERT(core->type != GGML_TYPE_Q8_0 || (r_in % QK8_0) == 0);
    GGML_ASSERT(z_in->ne[0] == r_in && (z_in->ne[1] == 1 || z_in->ne[1] == n_used) && z_in->ne[2] == n_tok && z_in->ne[3] == 1);
    GGML_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1);
    const int64_t n_expert = u_e ? u_e->ne[1] : r_e;
    if (u_e) {
        GGML_ASSERT(u_e->type == GGML_TYPE_F32 || u_e->type == GGML_TYPE_F16);
        GGML_ASSERT(u_e->ne[0] == r_e && u_e->ne[1] > 0 && u_e->ne[2] == 1 && u_e->ne[3] == 1);
    }
    if (scale) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32 || scale->type == GGML_TYPE_F16);
        GGML_ASSERT(scale->ne[0] == n_expert && scale->ne[1] == 1 && scale->ne[2] == 1 && scale->ne[3] == 1);
    }
    const int64_t ne[4] = { r_out, n_used, n_tok, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    result->op     = GGML_OP_TUCKER_CONTRACT;
    result->src[0] = core;
    result->src[1] = z_in;
    result->src[2] = ids;
    result->src[3] = u_e;
    result->src[4] = scale;
    const int32_t op_p[2] = { 0, (int32_t) r_out };
    memcpy(result->op_params, op_p, sizeof(op_p));
    return result;
}

// ggml_tucker_mode3_reduce

struct ggml_tensor * ggml_tucker_mode3_reduce(
        struct ggml_context * ctx,
        struct ggml_tensor  * all_c,
        struct ggml_tensor  * u_e,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * scale,
        int64_t               r_out) {
    GGML_ASSERT(all_c != NULL && u_e != NULL && ids != NULL);
    GGML_ASSERT(all_c->type == GGML_TYPE_F32);
    GGML_ASSERT(u_e->type == GGML_TYPE_F32 || u_e->type == GGML_TYPE_F16);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    const int64_t r_e      = u_e->ne[0];
    const int64_t n_expert = u_e->ne[1];
    const int64_t n_used   = ids->ne[0];
    const int64_t n_tok    = ids->ne[1];
    GGML_ASSERT(r_out > 0 && r_out <= INT32_MAX && r_e > 0 && n_expert > 0);
    GGML_ASSERT(all_c->ne[0] == r_out * r_e && (all_c->ne[1] == 1 || all_c->ne[1] == n_used) && all_c->ne[2] == n_tok && all_c->ne[3] == 1);
    GGML_ASSERT(u_e->ne[2] == 1 && u_e->ne[3] == 1);
    GGML_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1);
    if (scale) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32 || scale->type == GGML_TYPE_F16);
        GGML_ASSERT(scale->ne[0] == n_expert && scale->ne[1] == 1 && scale->ne[2] == 1 && scale->ne[3] == 1);
    }
    const int64_t ne[4] = { r_out, n_used, n_tok, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    result->op     = GGML_OP_TUCKER_CONTRACT;
    result->src[0] = all_c;
    result->src[1] = u_e;
    result->src[2] = ids;
    result->src[3] = scale;
    const int32_t op_p[2] = { 1, (int32_t) r_out };
    memcpy(result->op_params, op_p, sizeof(op_p));
    return result;
}

// ggml_qtip_mul_mat_id

struct ggml_tensor * ggml_qtip_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * packed_bits,
        struct ggml_tensor  * scales,
        struct ggml_tensor  * init_states,
        struct ggml_tensor  * codebook,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        int32_t               d_in,
        int32_t               L,
        int32_t               R,
        int32_t               group_size) {
    const int64_t d_out    = packed_bits->ne[1];
    const int64_t n_expert = packed_bits->ne[2];
    GGML_ASSERT(d_in > 0 && d_out > 0 && n_expert > 0 && R >= 1 && R <= 8 && L >= R && L <= 12);
    GGML_ASSERT(group_size > 0 && (d_in % group_size) == 0);
    const int64_t row_bytes = ((int64_t) d_in * R + 7) / 8;
    const int64_t n_groups  = (int64_t) d_in / group_size;
    const int64_t cb_size   = (int64_t) 1 << L;
    GGML_ASSERT(packed_bits->type == GGML_TYPE_I8 && packed_bits->ne[0] == row_bytes && packed_bits->ne[3] == 1);
    GGML_ASSERT(scales->type == GGML_TYPE_F16 && scales->ne[0] == n_groups && scales->ne[1] == d_out && scales->ne[2] == n_expert && scales->ne[3] == 1);
    GGML_ASSERT(init_states->type == GGML_TYPE_I16 && init_states->ne[0] == n_groups && init_states->ne[1] == d_out && init_states->ne[2] == n_expert && init_states->ne[3] == 1);
    GGML_ASSERT(codebook->type == GGML_TYPE_F32 && codebook->ne[0] == cb_size && codebook->ne[1] == 1 && codebook->ne[2] == 1 && codebook->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] == d_in && x->ne[1] > 0 && x->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == x->ne[2] && ids->ne[0] % x->ne[1] == 0);

    const int64_t ne[4] = { d_out, ids->ne[0], x->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    result->op     = GGML_OP_QTIP_MUL_MAT_ID;
    result->src[0] = packed_bits;
    result->src[1] = scales;
    result->src[2] = init_states;
    result->src[3] = codebook;
    result->src[4] = x;
    result->src[5] = ids;
    const int32_t params[4] = { d_in, L, R, group_size };
    memcpy(result->op_params, params, sizeof(params));
    return result;
}

// ggml_dynaexq_override_id

struct ggml_tensor * ggml_dynaexq_override_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * y_floor,
        struct ggml_tensor  * x,
        struct ggml_tensor  * ids,
        const void          * op_params,
        size_t                op_params_bytes,
        bool                  inplace) {
    GGML_ASSERT(y_floor != NULL && x != NULL && ids != NULL && op_params != NULL);
    GGML_ASSERT(op_params_bytes > 0 && op_params_bytes <= GGML_MAX_OP_PARAMS);
    GGML_ASSERT(y_floor->type == GGML_TYPE_F32 && y_floor->ne[0] > 0 && y_floor->ne[3] == 1);
    GGML_ASSERT(x->type == GGML_TYPE_F32 && x->ne[0] > 0 && x->ne[1] > 0 && x->ne[2] == y_floor->ne[2] && x->ne[3] == 1);
    GGML_ASSERT(ids->type == GGML_TYPE_I32 && ids->ne[0] == y_floor->ne[1] && ids->ne[1] == y_floor->ne[2] &&
                ids->ne[2] == 1 && ids->ne[3] == 1 && ids->ne[0] % x->ne[1] == 0);

    struct ggml_tensor * result = inplace
        ? ggml_view_tensor(ctx, y_floor)
        : ggml_dup_tensor(ctx, y_floor);
    result->op     = GGML_OP_DYNAEXQ_OVERRIDE_ID;
    result->src[0] = y_floor;
    result->src[1] = x;
    result->src[2] = ids;
    memset(result->op_params, 0, sizeof(result->op_params));
    memcpy(result->op_params, op_params, op_params_bytes);
    return result;
}

// ggml_dsa_attn

struct ggml_tensor * ggml_dsa_attn(
        struct ggml_context * ctx,
        struct ggml_tensor  * qa,
        struct ggml_tensor  * ckv,
        struct ggml_tensor  * idx,
        float                 scale) {
    GGML_ASSERT(qa->type == GGML_TYPE_F32 && idx->type == GGML_TYPE_I32);
    GGML_ASSERT(ckv->type == GGML_TYPE_F32 || ckv->type == GGML_TYPE_F16);
    GGML_ASSERT(qa->ne[3] == 1 && ckv->ne[2] == 1 && ckv->ne[3] == 1 && idx->ne[2] == 1 && idx->ne[3] == 1);
    GGML_ASSERT(qa->ne[0] == ckv->ne[0] && qa->ne[2] == idx->ne[1]);
    GGML_ASSERT(qa->nb[0] == sizeof(float) && ckv->nb[0] == ggml_type_size(ckv->type) && idx->nb[0] == sizeof(int32_t));

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, qa->ne[0], qa->ne[1], qa->ne[2]);

    ggml_set_op_params_f32(result, 0, scale);

    result->op     = GGML_OP_DSA_ATTN;
    result->src[0] = qa;
    result->src[1] = ckv;
    result->src[2] = idx;

    return result;
}

// ggml_mhc_pre / ggml_mhc_post

struct ggml_tensor * ggml_mhc_pre(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * z,
        struct ggml_tensor  * base,
        struct ggml_tensor  * scale,
        float                 rms_eps,
        float                 hc_eps,
        int                   sinkhorn_iters) {
    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    const int64_t m        = (2 + hc) * hc;
    GGML_ASSERT(x->type == GGML_TYPE_F32 && z->type == GGML_TYPE_F32 && base->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && x->ne[3] == 1);
    GGML_ASSERT(z->ne[0] == m && z->ne[1] == n_tokens && z->ne[3] == 1 && z->nb[0] == sizeof(float)); // ne[2] > 1: partial sums (split-K), summed here
    GGML_ASSERT(ggml_is_contiguous(base) && ggml_nelements(base) == m);
    GGML_ASSERT(ggml_is_contiguous(scale) && ggml_nelements(scale) == 3);
    GGML_ASSERT(sinkhorn_iters >= 1);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (n_embd + m) * n_tokens);

    ggml_set_op_params_f32(result, 0, rms_eps);
    ggml_set_op_params_f32(result, 1, hc_eps);
    ggml_set_op_params_i32(result, 2, sinkhorn_iters);
    ggml_set_op_params_i32(result, 3, (int32_t) hc);

    result->op     = GGML_OP_MHC_PRE;
    result->src[0] = x;
    result->src[1] = z;
    result->src[2] = base;
    result->src[3] = scale;

    return result;
}

struct ggml_tensor * ggml_mhc_post(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * a,
        struct ggml_tensor  * w) {
    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];
    GGML_ASSERT(x->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(x) && x->ne[3] == 1);
    GGML_ASSERT(a->ne[0] == n_embd && a->ne[1] == n_tokens && a->ne[2] == 1 && a->ne[3] == 1 && a->nb[0] == sizeof(float));
    GGML_ASSERT(ggml_is_contiguous(w) && ggml_nelements(w) == (n_embd + (2 + hc) * hc) * n_tokens);

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_embd, hc, n_tokens);

    result->op     = GGML_OP_MHC_POST;
    result->src[0] = x;
    result->src[1] = a;
    result->src[2] = w;

    return result;
}

// ggml_add_cast

static struct ggml_tensor * ggml_add_cast_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        enum   ggml_type      type) {
    // TODO: support less-strict constraint
    //       GGML_ASSERT(ggml_can_repeat(b, a));
    GGML_ASSERT(ggml_can_repeat_rows(b, a));

    // currently only supported for quantized input and f16
    GGML_ASSERT(ggml_is_quantized(a->type) ||
                a->type == GGML_TYPE_F16 ||
                a->type == GGML_TYPE_BF16);

    struct ggml_tensor * result = ggml_new_tensor(ctx, type, GGML_MAX_DIMS, a->ne);

    result->op     = GGML_OP_ADD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_add_cast(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        enum   ggml_type      type) {
    return ggml_add_cast_impl(ctx, a, b, type);
}

struct ggml_tensor * ggml_add_id(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            struct ggml_tensor  * b,
            struct ggml_tensor  * ids) {

    GGML_ASSERT(a->ne[0] == b->ne[0]);
    GGML_ASSERT(a->ne[1] == ids->ne[0]);
    GGML_ASSERT(a->ne[2] == ids->ne[1]);
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_ADD_ID;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = ids;

    return result;
}

// ggml_acc

static struct ggml_tensor * ggml_acc_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset,
        bool                  inplace) {
    GGML_ASSERT(ggml_nelements(b) <= ggml_nelements(a));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(b->type == GGML_TYPE_F32);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    GGML_ASSERT(offset < (size_t)(1 << 30));
    int32_t params[] = { nb1, nb2, nb3, offset, inplace ? 1 : 0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_ACC;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_acc(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return ggml_acc_impl(ctx, a, b, nb1, nb2, nb3, offset, false);
}

struct ggml_tensor * ggml_acc_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return ggml_acc_impl(ctx, a, b, nb1, nb2, nb3, offset, true);
}

// ggml_sub

static struct ggml_tensor * ggml_sub_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  inplace) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SUB;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_sub(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_sub_impl(ctx, a, b, false);
}

struct ggml_tensor * ggml_sub_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_sub_impl(ctx, a, b, true);
}

// ggml_mul

static struct ggml_tensor * ggml_mul_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  inplace) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_MUL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_mul(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_mul_impl(ctx, a, b, false);
}

struct ggml_tensor * ggml_mul_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_mul_impl(ctx, a, b, true);
}

// ggml_div

static struct ggml_tensor * ggml_div_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  inplace) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_DIV;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_div(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_div_impl(ctx, a, b, false);
}

struct ggml_tensor * ggml_div_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_div_impl(ctx, a, b, true);
}

// ggml_sqr

static struct ggml_tensor * ggml_sqr_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SQR;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_sqr(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sqr_impl(ctx, a, false);
}

struct ggml_tensor * ggml_sqr_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sqr_impl(ctx, a, true);
}

// ggml_sqrt

static struct ggml_tensor * ggml_sqrt_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SQRT;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_sqrt(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sqrt_impl(ctx, a, false);
}

struct ggml_tensor * ggml_sqrt_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sqrt_impl(ctx, a, true);
}

// ggml_log

static struct ggml_tensor * ggml_log_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_LOG;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_log(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_log_impl(ctx, a, false);
}

struct ggml_tensor * ggml_log_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_log_impl(ctx, a, true);
}

struct ggml_tensor * ggml_expm1(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_EXPM1);
}

struct ggml_tensor * ggml_expm1_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_EXPM1);
}

struct ggml_tensor * ggml_softplus(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_SOFTPLUS);
}

struct ggml_tensor * ggml_softplus_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_SOFTPLUS);
}

// ggml_sin

static struct ggml_tensor * ggml_sin_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SIN;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_sin(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sin_impl(ctx, a, false);
}

struct ggml_tensor * ggml_sin_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_sin_impl(ctx, a, true);
}

// ggml_cos

static struct ggml_tensor * ggml_cos_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_COS;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_cos(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_cos_impl(ctx, a, false);
}

struct ggml_tensor * ggml_cos_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_cos_impl(ctx, a, true);
}

// ggml_sum

struct ggml_tensor * ggml_sum(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, a->type, 1);

    result->op     = GGML_OP_SUM;
    result->src[0] = a;

    return result;
}

// ggml_sum_rows

struct ggml_tensor * ggml_sum_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    int64_t ne[GGML_MAX_DIMS] = { 1 };
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        ne[i] = a->ne[i];
    }

    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, GGML_MAX_DIMS, ne);

    result->op     = GGML_OP_SUM_ROWS;
    result->src[0] = a;

    return result;
}

// ggml_cumsum

struct ggml_tensor * ggml_cumsum(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_CUMSUM;
    result->src[0] = a;

    return result;
}

// ggml_mean

struct ggml_tensor * ggml_mean(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    int64_t ne[4] = { 1, a->ne[1], a->ne[2], a->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_MEAN;
    result->src[0] = a;

    return result;
}

// ggml_argmax

struct ggml_tensor * ggml_argmax(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    GGML_ASSERT(ggml_is_matrix(a));
    GGML_ASSERT(a->ne[0] <= INT32_MAX);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, a->ne[1]);

    result->op     = GGML_OP_ARGMAX;
    result->src[0] = a;

    return result;
}

// ggml_count_equal

struct ggml_tensor * ggml_count_equal(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_are_same_shape(a, b));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 1);

    result->op     = GGML_OP_COUNT_EQUAL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_repeat

struct ggml_tensor * ggml_repeat(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_can_repeat(a, b));

    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, GGML_MAX_DIMS, b->ne);

    result->op     = GGML_OP_REPEAT;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_repeat_4d(
        struct ggml_context * ctx,
        struct ggml_tensor * a,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3) {
    const bool can_repeat = ggml_is_empty(a) || (
        (ne0 % a->ne[0] == 0) &&
        (ne1 % a->ne[1] == 0) &&
        (ne2 % a->ne[2] == 0) &&
        (ne3 % a->ne[3] == 0)
    );
    GGML_ASSERT(can_repeat);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);

    result->op     = GGML_OP_REPEAT;
    result->src[0] = a;

    return result;
}

// ggml_repeat_back

struct ggml_tensor * ggml_repeat_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_can_repeat(b, a));

    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, GGML_MAX_DIMS, b->ne);

    result->op     = GGML_OP_REPEAT_BACK;
    result->src[0] = a;

    return result;
}

// ggml_concat

struct ggml_tensor * ggml_concat(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    struct ggml_tensor  * b,
    int                   dim) {
    GGML_ASSERT(dim >= 0 && dim < GGML_MAX_DIMS);
    GGML_ASSERT(a->type == b->type);

    int64_t ne[GGML_MAX_DIMS];
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (d == dim) {
            ne[d] = a->ne[d] + b->ne[d];
            continue;
        }
        GGML_ASSERT(a->ne[d] == b->ne[d]);
        ne[d] = a->ne[d];
    }

    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, GGML_MAX_DIMS, ne);

    ggml_set_op_params_i32(result, 0, dim);

    result->op     = GGML_OP_CONCAT;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_abs

struct ggml_tensor * ggml_abs(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_ABS);
}

struct ggml_tensor * ggml_abs_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_ABS);
}

// ggml_sgn

struct ggml_tensor * ggml_sgn(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_SGN);
}

struct ggml_tensor * ggml_sgn_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_SGN);
}

// ggml_neg

struct ggml_tensor * ggml_neg(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_NEG);
}

struct ggml_tensor * ggml_neg_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_NEG);
}

// ggml_step

struct ggml_tensor * ggml_step(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_STEP);
}

struct ggml_tensor * ggml_step_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_STEP);
}

// ggml_tanh

struct ggml_tensor * ggml_tanh(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_TANH);
}

struct ggml_tensor * ggml_tanh_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_TANH);
}

// ggml_elu

struct ggml_tensor * ggml_elu(
    struct ggml_context * ctx,
    struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_ELU);
}

struct ggml_tensor * ggml_elu_inplace(
    struct ggml_context * ctx,
    struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_ELU);
}

// ggml_relu

struct ggml_tensor * ggml_relu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_RELU);
}

struct ggml_tensor * ggml_relu_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_RELU);
}

// ggml_leaky_relu

struct ggml_tensor * ggml_leaky_relu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 negative_slope,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &negative_slope, sizeof(negative_slope));

    result->op     = GGML_OP_LEAKY_RELU;
    result->src[0] = a;

    return result;
}

// ggml_sigmoid

struct ggml_tensor * ggml_sigmoid(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_SIGMOID);
}

struct ggml_tensor * ggml_sigmoid_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_SIGMOID);
}

// ggml_gelu

struct ggml_tensor * ggml_gelu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_GELU);
}

struct ggml_tensor * ggml_gelu_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_GELU);
}

// ggml_gelu_erf

struct ggml_tensor * ggml_gelu_erf(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_GELU_ERF);
}

struct ggml_tensor * ggml_gelu_erf_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_GELU_ERF);
}

// ggml_gelu_quick

struct ggml_tensor * ggml_gelu_quick(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_GELU_QUICK);
}

struct ggml_tensor * ggml_gelu_quick_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_GELU_QUICK);
}

// ggml_silu

struct ggml_tensor * ggml_silu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_SILU);
}

struct ggml_tensor * ggml_silu_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_SILU);
}

// ggml_xielu

struct ggml_tensor * ggml_xielu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float alpha_n,
        float alpha_p,
        float beta,
        float eps) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, (int32_t) GGML_UNARY_OP_XIELU);
    ggml_set_op_params_f32(result, 1, beta + ggml_compute_softplus_f32(alpha_n));
    ggml_set_op_params_f32(result, 2, ggml_compute_softplus_f32(alpha_p));
    ggml_set_op_params_f32(result, 3, beta);
    ggml_set_op_params_f32(result, 4, eps);

    result->op     = GGML_OP_UNARY;
    result->src[0] = a;

    return result;
}

// ggml_silu_back

struct ggml_tensor * ggml_silu_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SILU_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_gelu_back

struct ggml_tensor * ggml_gelu_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_GELU_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_sigmoid_back

struct ggml_tensor * ggml_sigmoid_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SIGMOID_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}
// ggml hardswish

struct ggml_tensor * ggml_hardswish(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_HARDSWISH);
}

// ggml hardsigmoid

struct ggml_tensor * ggml_hardsigmoid(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_HARDSIGMOID);
}

// ggml exp

struct ggml_tensor * ggml_exp(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_EXP);
}

struct ggml_tensor * ggml_exp_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_EXP);
}

// ggml_glu

static struct ggml_tensor * ggml_glu_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        enum ggml_glu_op      op,
        bool                  swapped) {
    GGML_ASSERT(ggml_is_contiguous_1(a));

    if (b) {
        GGML_ASSERT(ggml_is_contiguous_1(b));
        GGML_ASSERT(ggml_are_same_shape(a, b));
        GGML_ASSERT(a->type == b->type);
    }

    int64_t ne[GGML_MAX_DIMS] = { a->ne[0] / 2 }; for (int i = 1; i < GGML_MAX_DIMS; i++) ne[i] = a->ne[i];
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, GGML_MAX_DIMS, b ? a->ne : ne, NULL, NULL, 0);

    ggml_set_op_params_i32(result, 0, (int32_t) op);
    ggml_set_op_params_i32(result, 1, (int32_t) swapped);

    result->op     = GGML_OP_GLU;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_floor

struct ggml_tensor * ggml_floor(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_FLOOR);
}

struct ggml_tensor * ggml_floor_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_FLOOR);
}

// ggml_ceil

struct ggml_tensor * ggml_ceil(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_CEIL);
}

struct ggml_tensor * ggml_ceil_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_CEIL);
}

//ggml_round

struct ggml_tensor * ggml_round(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_ROUND);
}

struct ggml_tensor * ggml_round_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_ROUND);
}

// ggml_sign_ste / ggml_sign_ste_ex

struct ggml_tensor * ggml_sign_ste_ex(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 k,
        float                 noise_scale,
        uint32_t              seed,
        float                 trust_radius) {
    GGML_ASSERT(k > 0.0f);
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);
    ggml_set_op_params_i32(result, 0, (int32_t) GGML_UNARY_OP_SIGN_STE);
    ggml_set_op_params_f32(result, 1, k);
    ggml_set_op_params_f32(result, 2, noise_scale > 0.0f ? noise_scale : 0.0f);
    ggml_set_op_params_i32(result, 3, (int32_t) seed);
    ggml_set_op_params_f32(result, 4, trust_radius > 0.0f ? trust_radius : 0.0f);
    result->op     = GGML_OP_UNARY;
    result->src[0] = a;
    return result;
}

struct ggml_tensor * ggml_sign_ste(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 k) {
    return ggml_sign_ste_ex(ctx, a, k, 0.0f, 0u, 0.0f);
}

struct ggml_tensor * ggml_mxfp4_eden_ste(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int32_t               block_size,
        uint32_t              seed,
        bool                  use_hadamard) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);
    ggml_set_op_params_i32(result, 0, (int32_t) GGML_UNARY_OP_MXFP4_EDEN_STE);
    ggml_set_op_params_i32(result, 1, block_size <= 16 ? 16 : 32);
    ggml_set_op_params_i32(result, 2, (int32_t) seed);
    ggml_set_op_params_i32(result, 3, use_hadamard ? 1 : 0);
    result->op     = GGML_OP_UNARY;
    result->src[0] = a;
    return result;
}

//ggml_trunc

struct ggml_tensor * ggml_trunc(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary(ctx, a, GGML_UNARY_OP_TRUNC);
}

struct ggml_tensor * ggml_trunc_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_unary_inplace(ctx, a, GGML_UNARY_OP_TRUNC);
}

struct ggml_tensor * ggml_glu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_glu_op      op,
        bool                  swapped) {
    return ggml_glu_impl(ctx, a, NULL, op, swapped);
}

struct ggml_tensor * ggml_glu_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        enum ggml_glu_op      op) {
    return ggml_glu_impl(ctx, a, b, op, false);
}

// ggml_reglu

struct ggml_tensor * ggml_reglu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_REGLU, false);
}

struct ggml_tensor * ggml_reglu_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_REGLU, true);
}

struct ggml_tensor * ggml_reglu_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_REGLU, false);
}

// ggml_geglu

struct ggml_tensor * ggml_geglu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU, false);
}

struct ggml_tensor * ggml_geglu_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU, true);
}

struct ggml_tensor * ggml_geglu_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_GEGLU, false);
}

// ggml_swiglu

struct ggml_tensor * ggml_swiglu(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_SWIGLU, false);
}

struct ggml_tensor * ggml_swiglu_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_SWIGLU, true);
}

struct ggml_tensor * ggml_swiglu_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_SWIGLU, false);
}

// ggml_geglu_erf

struct ggml_tensor * ggml_geglu_erf(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU_ERF, false);
}

struct ggml_tensor * ggml_geglu_erf_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU_ERF, true);
}

struct ggml_tensor * ggml_geglu_erf_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_GEGLU_ERF, false);
}

// ggml_geglu_quick

struct ggml_tensor * ggml_geglu_quick(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU_QUICK, false);
}

struct ggml_tensor * ggml_geglu_quick_swapped(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_glu_impl(ctx, a, NULL, GGML_GLU_OP_GEGLU_QUICK, true);
}

struct ggml_tensor * ggml_geglu_quick_split(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_glu_impl(ctx, a, b, GGML_GLU_OP_GEGLU_QUICK, false);
}

struct ggml_tensor * ggml_swiglu_oai(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 alpha,
        float                 limit) {
    struct ggml_tensor * result = ggml_glu_impl(ctx, a, b, GGML_GLU_OP_SWIGLU_OAI, false);
    ggml_set_op_params_f32(result, 2, alpha);
    ggml_set_op_params_f32(result, 3, limit);

    return result;
}

struct ggml_tensor * ggml_swiglu_limit(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 limit) {
    struct ggml_tensor * result = ggml_glu_impl(ctx, a, b, GGML_GLU_OP_SWIGLU_LIMIT, false);
    ggml_set_op_params_f32(result, 3, limit); // same slot as swiglu_oai's limit

    return result;
}

struct ggml_tensor * ggml_swiglu_clamp(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 limit) {
    struct ggml_tensor * result = ggml_glu_impl(ctx, a, b, GGML_GLU_OP_SWIGLU_CLAMP, false);
    ggml_set_op_params_f32(result, 3, limit);

    return result;
}

// ggml_glu_back

struct ggml_tensor * ggml_glu_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * gate,
        struct ggml_tensor  * up,
        enum ggml_glu_op      glu_op,
        int32_t               grad_target) {
    GGML_ASSERT(ggml_are_same_shape(grad, gate));
    GGML_ASSERT(ggml_are_same_shape(grad, up));
    GGML_ASSERT(grad_target == 0 || grad_target == 1);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, gate);

    result->op     = GGML_OP_GLU_BACK;
    result->src[0] = grad;
    result->src[1] = gate;
    result->src[2] = up;

    int32_t params[2] = { (int32_t) glu_op, grad_target };
    memcpy(result->op_params, params, sizeof(params));

    return result;
}

// ggml_mul_mat_lora

struct ggml_tensor * ggml_mul_mat_lora(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * x,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 scale) {
    // W: [hidden_in, hidden_out], X: [hidden_in, seq_len]
    // A: [hidden_in, rank], B: [rank, hidden_out]
    GGML_ASSERT(w->ne[0] == x->ne[0]);   // hidden_in
    GGML_ASSERT(w->ne[0] == a->ne[0]);   // hidden_in
    GGML_ASSERT(a->ne[1] == b->ne[0]);   // rank
    GGML_ASSERT(w->ne[1] == b->ne[1]);   // hidden_out

    // Output shape matches ggml_mul_mat(W, X): [hidden_out, seq_len]
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, w->ne[1], x->ne[1]);

    result->op     = GGML_OP_MUL_MAT_LORA;
    result->src[0] = w;
    result->src[1] = x;
    result->src[2] = a;
    result->src[3] = b;

    ggml_set_op_params_f32(result, 0, scale);

    return result;
}

// ggml_norm

static struct ggml_tensor * ggml_norm_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &eps, sizeof(eps));

    result->op     = GGML_OP_NORM;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_norm_impl(ctx, a, eps, false);
}

struct ggml_tensor * ggml_norm_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_norm_impl(ctx, a, eps, true);
}

// ggml_norm_back

struct ggml_tensor * ggml_norm_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 eps) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &eps, sizeof(eps));

    result->op     = GGML_OP_NORM_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_rms_norm

static struct ggml_tensor * ggml_rms_norm_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &eps, sizeof(eps));

    result->op     = GGML_OP_RMS_NORM;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_rms_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_rms_norm_impl(ctx, a, eps, false);
}

struct ggml_tensor * ggml_rms_norm_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_rms_norm_impl(ctx, a, eps, true);
}

// ggml_rms_norm_back

struct ggml_tensor * ggml_rms_norm_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 eps) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &eps, sizeof(eps));

    result->op     = GGML_OP_RMS_NORM_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_group_norm

static struct ggml_tensor * ggml_group_norm_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   n_groups,
        float                 eps,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, n_groups);
    ggml_set_op_params_f32(result, 1, eps);

    result->op     = GGML_OP_GROUP_NORM;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_group_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   n_groups,
        float                 eps) {
    return ggml_group_norm_impl(ctx, a, n_groups, eps, false);
}

struct ggml_tensor * ggml_group_norm_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   n_groups,
        float                 eps) {
    return ggml_group_norm_impl(ctx, a, n_groups, eps, true);
}

// ggml_l2_norm

static struct ggml_tensor * ggml_l2_norm_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params_f32(result, 0, eps);

    result->op     = GGML_OP_L2_NORM;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_l2_norm(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_l2_norm_impl(ctx, a, eps, false);
}

struct ggml_tensor * ggml_l2_norm_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 eps) {
    return ggml_l2_norm_impl(ctx, a, eps, true);
}

// ggml_l2_norm_back

struct ggml_tensor * ggml_l2_norm_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 eps) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params(result, &eps, sizeof(eps));

    result->op     = GGML_OP_L2_NORM_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_prec

bool ggml_prec_set_acc(
        struct ggml_tensor * a,
        enum ggml_prec       prec) {
    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MUL_MAT_LORA:
            {
                const int32_t prec_i32 = (int32_t) prec;
                ggml_set_op_params_i32(a, 0, prec_i32);
            }
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                const int32_t prec_i32 = (int32_t) prec;
                ggml_set_op_params_i32(a, 3, prec_i32);
            }
            break;
        default:
            return false;
    };

    return true;
}

bool ggml_prec_set_src(
        struct ggml_tensor * a,
        enum ggml_prec       prec,
        int                  idx) {
    GGML_ASSERT(idx >= 0 && idx < GGML_MAX_SRC);

    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MUL_MAT_LORA:
            {
                if (idx != 1) {
                    return false;
                }

                const int32_t prec_i32 = (int32_t) prec;
                ggml_set_op_params_i32(a, 2 + idx, prec_i32);
            }
            break;
        default:
            return false;
    };

    return true;
}

enum ggml_prec ggml_prec_get_acc(
        const struct ggml_tensor * a) {
    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MUL_MAT_LORA:
            return (enum ggml_prec) ggml_get_op_params_i32(a, 0);
        case GGML_OP_FLASH_ATTN_EXT:
            return (enum ggml_prec) ggml_get_op_params_i32(a, 3);
        default:
            return GGML_PREC_UNDEFINED;
    };
}

enum ggml_prec ggml_prec_get_src(
        const struct ggml_tensor * a,
        int                        idx) {
    GGML_ASSERT(idx >= 0 && idx < GGML_MAX_SRC);

    switch (a->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            if (idx != 1) {
                return GGML_PREC_UNDEFINED;
            }
            return (enum ggml_prec) ggml_get_op_params_i32(a, 2 + idx);
        default:
            return GGML_PREC_UNDEFINED;
    };
}

// ggml_mul_mat

static inline bool ggml_can_mul_mat(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return (t0->ne[0]           == t1->ne[0])  &&
           (t1->ne[2]%t0->ne[2] == 0)          && // verify t0 is broadcastable
           (t1->ne[3]%t0->ne[3] == 0);
}

struct ggml_tensor * ggml_mul_mat(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    if (ggml_needs_scale(a->type)) {
        GGML_LOG_ERROR("%s: tensor type %s requires a scale for a; use ggml_mul_mat_ext instead\n",
                __func__, ggml_type_name(a->type));
        GGML_ABORT("fatal error");
    }

    return ggml_mul_mat_ext(ctx, a, b, NULL, NULL);
}

struct ggml_tensor * ggml_mul_mat_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * scale_a,
        struct ggml_tensor  * scale_b) {
    GGML_ASSERT(ggml_can_mul_mat(a, b));
    GGML_ASSERT(!ggml_needs_scale(a->type) || scale_a != NULL);
    if (ggml_needs_scale(b->type)) {
        GGML_LOG_ERROR("%s: tensor type %s is currently not supported as operand b\n",
                __func__, ggml_type_name(b->type));
        GGML_ABORT("fatal error");
    }
    GGML_ASSERT(scale_a == NULL || scale_a->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_b == NULL || scale_b->type == GGML_TYPE_F32);

    const int64_t ne[4] = { a->ne[1], b->ne[1], b->ne[2], b->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, ctx->compute_type, 4, ne);

    result->op     = GGML_OP_MUL_MAT;
    result->src[0] = a;
    result->src[1] = b;

    if (scale_a) {
        GGML_ASSERT(ggml_is_scalar(scale_a) || (ggml_is_vector(scale_a) && scale_a->ne[0] == a->ne[1]));
        result->src[2] = scale_a;
    }

    if (scale_b) {
        GGML_ASSERT(ggml_is_scalar(scale_b));
        result->src[3] = scale_b;
    }

    return result;
}

void ggml_mul_mat_set_hint(
        struct ggml_tensor * a,
        enum ggml_op_hint    hint) {
    GGML_ASSERT(a->op == GGML_OP_MUL_MAT);

    const int32_t hint_i32 = (int32_t) hint;

    ggml_set_op_params_i32(a, 1, hint_i32);
}

void ggml_mul_mat_set_exact(
        struct ggml_tensor * a,
        bool                 exact) {
    GGML_ASSERT(a->op == GGML_OP_MUL_MAT || a->op == GGML_OP_MUL_MAT_ID || a->op == GGML_OP_MUL_MAT_LORA);

    // slot 0..3 hold acc/hint/src0_prec/src1_prec (and scale for MUL_MAT_LORA), so use slot 4
    ggml_set_op_params_i32(a, 4, exact ? 1 : 0);
}

bool ggml_mul_mat_get_exact(const struct ggml_tensor * a) {
    return (a->op == GGML_OP_MUL_MAT || a->op == GGML_OP_MUL_MAT_ID || a->op == GGML_OP_MUL_MAT_LORA) && ggml_get_op_params_i32(a, 4) != 0;
}

// ggml_mul_mat_id

/*
    c = ggml_mul_mat_id(ctx, as, b, ids);

    as  -> [cols, rows, n_expert]
    b   -> [cols, n_expert_used, n_tokens]
    ids -> [n_expert_used, n_tokens] (i32)
    c   -> [rows, n_expert_used, n_tokens]

    in b, n_expert_used can be broadcasted to match the n_expert_used of ids

    c ~= as[:,:,i] @ b[:,i%r,t], i = ids[e,t] for all e,t in ids

    an id of -1 skips the slot: no matrix is selected, c[:,e,t] is set to zero
*/
struct ggml_tensor * ggml_mul_mat_id(
        struct ggml_context * ctx,
        struct ggml_tensor  * as,
        struct ggml_tensor  * b,
        struct ggml_tensor  * ids) {
    if (ggml_needs_scale(as->type)) {
        GGML_LOG_ERROR("%s: tensor type %s requires a scale for as; use ggml_mul_mat_id_ext instead\n",
                __func__, ggml_type_name(as->type));
        GGML_ABORT("fatal error");
    }

    return ggml_mul_mat_id_ext(ctx, as, b, ids, NULL, NULL);
}

struct ggml_tensor * ggml_mul_mat_id_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * as,
        struct ggml_tensor  * b,
        struct ggml_tensor  * ids,
        struct ggml_tensor  * scale_as,
        struct ggml_tensor  * scale_b) {
    GGML_ASSERT(!ggml_is_transposed(as));
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    if (ggml_needs_scale(b->type)) {
        GGML_LOG_ERROR("%s: tensor type %s is currently not supported as operand b\n",
                __func__, ggml_type_name(b->type));
        GGML_ABORT("fatal error");
    }
    GGML_ASSERT(!ggml_needs_scale(as->type) || scale_as != NULL);
    GGML_ASSERT(scale_as == NULL || scale_as->type == GGML_TYPE_F32);
    GGML_ASSERT(scale_b == NULL || scale_b->type == GGML_TYPE_F32);

    GGML_ASSERT(as->ne[3] == 1); // as is 3d (one matrix per expert)
    GGML_ASSERT(b->ne[3] == 1); // b is 3d
    GGML_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1); // ids is 2d
    GGML_ASSERT(ids->ne[1] == b->ne[2]); // must have an expert list per b row
    GGML_ASSERT(as->ne[0] == b->ne[0]); // can_mul_mat
    GGML_ASSERT(ids->ne[0] % b->ne[1] == 0); // can broadcast

    const int64_t ne[4] = { as->ne[1], ids->ne[0], b->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, ctx->compute_type, 4, ne);

    result->op     = GGML_OP_MUL_MAT_ID;
    result->src[0] = as;
    result->src[1] = b;
    result->src[2] = ids;

    if (scale_as) {
        struct ggml_tensor * s = scale_as;
        const bool per_tensor = ggml_is_scalar(s);
        const bool per_expert = ggml_is_vector(s) && s->ne[0] == as->ne[2];
        const bool per_ch_exp = s->ne[0] == as->ne[1] && s->ne[1] == as->ne[2] && s->ne[2] == 1 && s->ne[3] == 1;
        GGML_ASSERT(per_tensor || per_expert || per_ch_exp);
        result->src[3] = s;
    }

    if (scale_b) {
        struct ggml_tensor * s = scale_b;
        const bool per_tensor = ggml_is_scalar(s);
        const bool per_expert = ggml_is_vector(s) && s->ne[0] == as->ne[2];
        GGML_ASSERT(per_tensor || per_expert);
        result->src[4] = s;
    }

    return result;
}

// ggml_out_prod

static inline bool ggml_can_out_prod(const struct ggml_tensor * t0, const struct ggml_tensor * t1) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return (t0->ne[1] == t1->ne[1])   &&
           (t1->ne[2]%t0->ne[2] == 0) && // verify t0 is broadcastable
           (t1->ne[3]%t0->ne[3] == 0);
}

struct ggml_tensor * ggml_out_prod(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_can_out_prod(a, b));
    GGML_ASSERT(!ggml_is_transposed(a));

    // a is broadcastable to b for ne[2] and ne[3] -> use b->ne[2] and b->ne[3]
    const int64_t ne[4] = { a->ne[0], b->ne[0], b->ne[2], b->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_OUT_PROD;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_mul_mat_id_back_w

struct ggml_tensor * ggml_mul_mat_id_back_w(
        struct ggml_context * ctx,
        struct ggml_tensor  * b,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * ids,
        int64_t               n_experts) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(b->ne[3] == 1 && grad->ne[3] == 1);
    GGML_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(ids->ne[1] == b->ne[2]);          // one expert list per token
    GGML_ASSERT(grad->ne[1] == ids->ne[0]);       // one grad column per used expert
    GGML_ASSERT(grad->ne[2] == ids->ne[1]);
    GGML_ASSERT(ids->ne[0] % b->ne[1] == 0);      // src1 broadcast over the used experts
    GGML_ASSERT(n_experts > 0);
    GGML_ASSERT(b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_BF16);
    GGML_ASSERT(grad->type == GGML_TYPE_F32 || grad->type == GGML_TYPE_F16 || grad->type == GGML_TYPE_BF16);

    const int64_t ne[4] = { b->ne[0], grad->ne[0], n_experts, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_MUL_MAT_ID_BACK_W;
    result->src[0] = b;
    result->src[1] = grad;
    result->src[2] = ids;

    return result;
}

// ggml_mul_mat_id_back_x

// Types the new op is implemented for on every backend that advertises it (CPU, CUDA, Vulkan). Other types keep the
// materialising path in ggml_compute_backward.
bool ggml_mul_mat_id_back_x_supported_type(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

struct ggml_tensor * ggml_mul_mat_id_back_x(
        struct ggml_context * ctx,
        struct ggml_tensor  * w,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * ids,
        int64_t               n_b_used) {
    GGML_ASSERT(ids->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_mul_mat_id_back_x_supported_type(w->type));
    GGML_ASSERT(w->ne[3] == 1 && grad->ne[3] == 1);
    GGML_ASSERT(!ggml_is_transposed(w));
    GGML_ASSERT(ids->ne[2] == 1 && ids->ne[3] == 1);
    GGML_ASSERT(w->ne[1] == grad->ne[0]);         // rows of one expert = forward output rows
    GGML_ASSERT(grad->ne[1] == ids->ne[0]);       // one grad column per used expert
    GGML_ASSERT(grad->ne[2] == ids->ne[1]);       // one expert list per token
    GGML_ASSERT(n_b_used > 0 && ids->ne[0] % n_b_used == 0);
    GGML_ASSERT(grad->type == GGML_TYPE_F32 || grad->type == GGML_TYPE_F16 || grad->type == GGML_TYPE_BF16);

    const int64_t ne[4] = { w->ne[0], n_b_used, grad->ne[2], 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_MUL_MAT_ID_BACK_X;
    result->src[0] = w;
    result->src[1] = grad;
    result->src[2] = ids;

    return result;
}

// ggml_scale

static struct ggml_tensor * ggml_scale_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b,
        bool                  inplace) {
    GGML_ASSERT(ggml_is_contiguous_rows(a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    float params[2] = { s, b };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op     = GGML_OP_SCALE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_scale(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s) {
    return ggml_scale_impl(ctx, a, s, 0.0, false);
}

struct ggml_tensor * ggml_scale_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s) {
    return ggml_scale_impl(ctx, a, s, 0.0, true);
}

struct ggml_tensor * ggml_scale_bias(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b) {
    return ggml_scale_impl(ctx, a, s, b, false);
}

struct ggml_tensor * ggml_scale_bias_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 s,
        float                 b) {
    return ggml_scale_impl(ctx, a, s, b, true);
}

// ggml_set

static struct ggml_tensor * ggml_set_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset,
        bool                  inplace) {
    GGML_ASSERT(ggml_nelements(a) >= ggml_nelements(b));

    // make a view of the destination
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    GGML_ASSERT(offset < (size_t)(1 << 30));
    int32_t params[] = { nb1, nb2, nb3, offset, inplace ? 1 : 0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_SET;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_set(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, nb1, nb2, nb3, offset, false);
}

struct ggml_tensor * ggml_set_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, nb1, nb2, nb3, offset, true);
}

struct ggml_tensor * ggml_set_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], offset, false);
}

struct ggml_tensor * ggml_set_1d_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, a->nb[1], a->nb[2], a->nb[3], offset, true);
}

struct ggml_tensor * ggml_set_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, nb1, a->nb[2], a->nb[3], offset, false);
}

struct ggml_tensor * ggml_set_2d_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        size_t                nb1,
        size_t                offset) {
    return ggml_set_impl(ctx, a, b, nb1, a->nb[2], a->nb[3], offset, true);
}

// ggml_cpy

static struct ggml_tensor * ggml_cpy_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_nelements(a) == ggml_nelements(b));

    // make a view of the destination
    struct ggml_tensor * result = ggml_view_tensor(ctx, b);
    if (strlen(b->name) > 0) {
        ggml_format_name(result, "%s (copy of %s)", b->name, a->name);
    } else {
        ggml_format_name(result, "%s (copy)", a->name);
    }

    result->op     = GGML_OP_CPY;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_cpy(
        struct ggml_context * ctx,
        struct ggml_tensor * a,
        struct ggml_tensor * b) {
    return ggml_cpy_impl(ctx, a, b);
}

struct ggml_tensor * ggml_cast(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum   ggml_type      type) {
    struct ggml_tensor * result = ggml_new_tensor(ctx, type, GGML_MAX_DIMS, a->ne);
    ggml_format_name(result, "%s (copy)", a->name);

    result->op     = GGML_OP_CPY;
    result->src[0] = a;
    result->src[1] = result; // note: this self-reference might seem redundant, but it's actually needed by some
                             //       backends for consistency with ggml_cpy_impl() above

    return result;
}

// ggml_cont

static struct ggml_tensor * ggml_cont_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);
    ggml_format_name(result, "%s (cont)", a->name);

    result->op     = GGML_OP_CONT;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_cont(
        struct ggml_context * ctx,
        struct ggml_tensor * a) {
    return ggml_cont_impl(ctx, a);
}

// make contiguous, with new shape
GGML_API struct ggml_tensor * ggml_cont_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0) {
    return ggml_cont_4d(ctx, a, ne0, 1, 1, 1);
}

GGML_API struct ggml_tensor * ggml_cont_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1) {
    return ggml_cont_4d(ctx, a, ne0, ne1, 1, 1);
}

GGML_API struct ggml_tensor * ggml_cont_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2) {
    return ggml_cont_4d(ctx, a, ne0, ne1, ne2, 1);
}

struct ggml_tensor * ggml_cont_4d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3) {
    GGML_ASSERT(ggml_nelements(a) == (ne0*ne1*ne2*ne3));

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);
    ggml_format_name(result, "%s (cont)", a->name);

    result->op     = GGML_OP_CONT;
    result->src[0] = a;

    return result;
}

// ggml_reshape

struct ggml_tensor * ggml_reshape(
        struct ggml_context * ctx,
        struct ggml_tensor * a,
        struct ggml_tensor * b) {
    GGML_ASSERT(ggml_is_contiguous(a));
    // as only the shape of b is relevant, and not its memory layout, b is allowed to be non contiguous.
    GGML_ASSERT(ggml_nelements(a) == ggml_nelements(b));

    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, GGML_MAX_DIMS, b->ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_reshape_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ne0);

    const int64_t ne[1] = { ne0 };
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, 1, ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_reshape_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ne0*ne1);

    const int64_t ne[2] = { ne0, ne1 };
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, 2, ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_reshape_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ne0*ne1*ne2);

    const int64_t ne[3] = { ne0, ne1, ne2 };
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, 3, ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_reshape_4d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3) {
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(a) == ne0*ne1*ne2*ne3);

    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, 4, ne, NULL, a, 0);
    ggml_format_name(result, "%s (reshaped)", a->name);

    result->op     = GGML_OP_RESHAPE;
    result->src[0] = a;

    return result;
}

static struct ggml_tensor * ggml_view_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   n_dims,
        const int64_t       * ne,
        const size_t        * nb,
        size_t                offset) {
    // a strided view counts its strides from elements that are contiguous along dim 0 of its source
    GGML_ASSERT(nb == NULL || a->nb[0] == ggml_type_size(a->type));

    struct ggml_tensor * result = ggml_new_tensor_impl(ctx, a->type, n_dims, ne, nb, a, offset);
    ggml_format_name(result, "%s (view)", a->name);

    ggml_set_op_params(result, &offset, sizeof(offset));

    result->op     = GGML_OP_VIEW;
    result->src[0] = a;

    return result;
}

// ggml_view_1d

struct ggml_tensor * ggml_view_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        size_t                offset) {
    struct ggml_tensor * result = ggml_view_impl(ctx, a, 1, &ne0, NULL, offset);

    return result;
}

// ggml_view_2d

struct ggml_tensor * ggml_view_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        size_t                nb1,
        size_t                offset) {
    const int64_t ne[2] = { ne0, ne1 };
    const size_t  nb[4] = { ggml_type_size(a->type), nb1, nb1*ne1, nb1*ne1 };

    struct ggml_tensor * result = ggml_view_impl(ctx, a, 2, ne, nb, offset);

    return result;
}

// ggml_view_3d

struct ggml_tensor * ggml_view_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        size_t                nb1,
        size_t                nb2,
        size_t                offset) {
    const int64_t ne[3] = { ne0, ne1, ne2 };
    const size_t  nb[4] = { ggml_type_size(a->type), nb1, nb2, nb2*ne2 };

    struct ggml_tensor * result = ggml_view_impl(ctx, a, 3, ne, nb, offset);

    return result;
}

// ggml_view_4d

struct ggml_tensor * ggml_view_4d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        size_t                nb1,
        size_t                nb2,
        size_t                nb3,
        size_t                offset) {
    const int64_t ne[4] = { ne0, ne1, ne2, ne3 };
    const size_t  nb[4] = { ggml_type_size(a->type), nb1, nb2, nb3 };

    struct ggml_tensor * result = ggml_view_impl(ctx, a, 4, ne, nb, offset);

    return result;
}

// ggml_permute

struct ggml_tensor * ggml_permute(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   axis0,
        int                   axis1,
        int                   axis2,
        int                   axis3) {
    GGML_ASSERT(axis0 >= 0 && axis0 < GGML_MAX_DIMS);
    GGML_ASSERT(axis1 >= 0 && axis1 < GGML_MAX_DIMS);
    GGML_ASSERT(axis2 >= 0 && axis2 < GGML_MAX_DIMS);
    GGML_ASSERT(axis3 >= 0 && axis3 < GGML_MAX_DIMS);

    GGML_ASSERT(axis0 != axis1);
    GGML_ASSERT(axis0 != axis2);
    GGML_ASSERT(axis0 != axis3);
    GGML_ASSERT(axis1 != axis2);
    GGML_ASSERT(axis1 != axis3);
    GGML_ASSERT(axis2 != axis3);

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);
    ggml_format_name(result, "%s (permuted)", a->name);

    int64_t ne[GGML_MAX_DIMS];
    size_t nb[GGML_MAX_DIMS];

    ne[axis0] = a->ne[0];
    ne[axis1] = a->ne[1];
    ne[axis2] = a->ne[2];
    ne[axis3] = a->ne[3];

    nb[axis0] = a->nb[0];
    nb[axis1] = a->nb[1];
    nb[axis2] = a->nb[2];
    nb[axis3] = a->nb[3];

    result->ne[0] = ne[0];
    result->ne[1] = ne[1];
    result->ne[2] = ne[2];
    result->ne[3] = ne[3];

    result->nb[0] = nb[0];
    result->nb[1] = nb[1];
    result->nb[2] = nb[2];
    result->nb[3] = nb[3];

    result->op     = GGML_OP_PERMUTE;
    result->src[0] = a;

    int32_t params[] = { axis0, axis1, axis2, axis3 };
    ggml_set_op_params(result, params, sizeof(params));

    return result;
}

// ggml_transpose

struct ggml_tensor * ggml_transpose(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    struct ggml_tensor * result = ggml_view_tensor(ctx, a);
    ggml_format_name(result, "%s (transposed)", a->name);

    result->ne[0] = a->ne[1];
    result->ne[1] = a->ne[0];

    result->nb[0] = a->nb[1];
    result->nb[1] = a->nb[0];

    result->op     = GGML_OP_TRANSPOSE;
    result->src[0] = a;

    return result;
}

// ggml_get_rows

struct ggml_tensor * ggml_get_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(a->ne[2] == b->ne[1]);
    GGML_ASSERT(a->ne[3] == b->ne[2]);
    GGML_ASSERT(b->ne[3] == 1);
    GGML_ASSERT(b->type == GGML_TYPE_I32);

    // TODO: implement non F32 return
    enum ggml_type type = GGML_TYPE_F32;
    if (a->type == GGML_TYPE_I32) {
        type = a->type;
    }
    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, type, a->ne[0], b->ne[0], b->ne[1], b->ne[2]);

    result->op     = GGML_OP_GET_ROWS;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_get_rows_back

struct ggml_tensor * ggml_get_rows_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c) {
    GGML_ASSERT(ggml_is_matrix(a) && ggml_is_vector(b) && b->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_matrix(c) && (a->ne[0] == c->ne[0]));

    // TODO: implement non F32 return
    //struct ggml_tensor * result = ggml_new_tensor_2d(ctx, a->type, a->ne[0], b->ne[0]);
    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c->ne[0], c->ne[1]);

    result->op     = GGML_OP_GET_ROWS_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_set_rows

struct ggml_tensor * ggml_set_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c) {
    GGML_ASSERT(a->ne[0] == b->ne[0]);
    GGML_ASSERT(a->ne[2] == b->ne[2]);
    GGML_ASSERT(a->ne[3] == b->ne[3]);
    GGML_ASSERT(b->ne[1] == c->ne[0]);
    GGML_ASSERT(b->ne[2] % c->ne[1] == 0);
    GGML_ASSERT(b->ne[3] % c->ne[2] == 0);
    GGML_ASSERT(c->ne[3] == 1);
    GGML_ASSERT(b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16 || b->type == GGML_TYPE_BF16);
    GGML_ASSERT(c->type == GGML_TYPE_I64 || c->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous_rows(a));
    GGML_ASSERT(ggml_is_contiguous_rows(b));

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    result->op     = GGML_OP_SET_ROWS;
    result->src[0] = b;
    result->src[1] = c;
    result->src[2] = a; // note: order is weird due to legacy reasons (https://github.com/ggml-org/llama.cpp/pull/16063#discussion_r2385795931)

    return result;
}

// ggml_diag

struct ggml_tensor * ggml_diag(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    GGML_ASSERT(a->ne[1] == 1);

    const int64_t ne[4] = { a->ne[0], a->ne[0], a->ne[2], a->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, 4, ne);

    result->op     = GGML_OP_DIAG;
    result->src[0] = a;

    return result;
}

// ggml_clamp

static struct ggml_tensor * ggml_clamp_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        float                 min,
        float                 max,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    float params[] = { min, max };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_CLAMP;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_clamp(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 min,
    float                 max) {
    return ggml_clamp_impl(ctx, a, min, max, false);
}

struct ggml_tensor * ggml_clamp_inplace(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 min,
    float                 max) {
    return ggml_clamp_impl(ctx, a, min, max, true);
}

// ggml_soft_max

static struct ggml_tensor * ggml_soft_max_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias,
        bool                  inplace) {
    GGML_ASSERT(ggml_is_contiguous(a));

    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
        GGML_ASSERT(ggml_is_contiguous(mask));
        GGML_ASSERT(mask->ne[0] == a->ne[0]);
        GGML_ASSERT(mask->ne[1] >= a->ne[1]);
        GGML_ASSERT(a->ne[2]%mask->ne[2] == 0);
        GGML_ASSERT(a->ne[3]%mask->ne[3] == 0);
    }

    if (max_bias > 0.0f) {
        GGML_ASSERT(mask);
    }

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    float params[] = { scale, max_bias };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_SOFT_MAX;
    result->src[0] = a;
    result->src[1] = mask;

    return result;
}

struct ggml_tensor * ggml_soft_max(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_soft_max_impl(ctx, a, NULL, 1.0f, 0.0f, false);
}

struct ggml_tensor * ggml_soft_max_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_soft_max_impl(ctx, a, NULL, 1.0f, 0.0f, true);
}

struct ggml_tensor * ggml_soft_max_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias) {
    return ggml_soft_max_impl(ctx, a, mask, scale, max_bias, false);
}

struct ggml_tensor * ggml_soft_max_ext_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias) {
    return ggml_soft_max_impl(ctx, a, mask, scale, max_bias, true);
}

void ggml_soft_max_add_sinks(
        struct ggml_tensor * a,
        struct ggml_tensor * sinks) {
    if (!sinks) {
        a->src[2] = NULL;
        return;
    }

    GGML_ASSERT(a->op == GGML_OP_SOFT_MAX);
    GGML_ASSERT(a->src[2] == NULL);
    GGML_ASSERT(a->src[0]->ne[2] == sinks->ne[0]);
    GGML_ASSERT(sinks->type == GGML_TYPE_F32);

    a->src[2] = sinks;
}

// ggml_soft_max_ext_back

static struct ggml_tensor * ggml_soft_max_ext_back_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 scale,
        float                 max_bias,
        bool                  inplace) {
    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    result->op     = GGML_OP_SOFT_MAX_BACK;
    result->src[0] = a;
    result->src[1] = b;

    memcpy((float *) result->op_params + 0, &scale,    sizeof(float));
    memcpy((float *) result->op_params + 1, &max_bias, sizeof(float));

    return result;
}

struct ggml_tensor * ggml_soft_max_ext_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 scale,
        float                 max_bias) {
    return ggml_soft_max_ext_back_impl(ctx, a, b, scale, max_bias, false);
}

struct ggml_tensor * ggml_soft_max_ext_back_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        float                 scale,
        float                 max_bias) {
    return ggml_soft_max_ext_back_impl(ctx, a, b, scale, max_bias, true);
}

// ggml_rope

static struct ggml_tensor * ggml_rope_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   sections[GGML_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow,
        bool                  inplace) {
    GGML_ASSERT((mode & 1) == 0 && "mode & 1 == 1 is no longer supported");

    GGML_ASSERT(ggml_is_vector(b));
    GGML_ASSERT(b->type == GGML_TYPE_I32);

    bool mrope_used = mode & GGML_ROPE_TYPE_MROPE;
    if (mrope_used) {
        GGML_ASSERT(a->ne[2] * 4 == b->ne[0]); // mrope expecting 4 position ids per token
    } else {
        GGML_ASSERT(a->ne[2] == b->ne[0]);
    }

    if (c) {
        GGML_ASSERT(c->type == GGML_TYPE_F32);
        GGML_ASSERT(c->ne[0] >= n_dims / 2);
    }

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    int32_t params[16] = { /*n_past*/ 0, n_dims, mode, /*no_trunc*/ 0, n_ctx_orig };
    memcpy(params +  5, &freq_base,    sizeof(float));
    memcpy(params +  6, &freq_scale,   sizeof(float));
    memcpy(params +  7, &ext_factor,   sizeof(float));
    memcpy(params +  8, &attn_factor,  sizeof(float));
    memcpy(params +  9, &beta_fast,    sizeof(float));
    memcpy(params + 10, &beta_slow,    sizeof(float));
    if (mrope_used && sections) {
        memcpy(params + 11, sections,  sizeof(int32_t) * GGML_MROPE_SECTIONS);
    } else {
        memset(params + 11, 0,         sizeof(int32_t) * GGML_MROPE_SECTIONS);
    }
    params[15] = 0; // n_offs, set via ggml_rope_set_offset()

    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_ROPE;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

struct ggml_tensor * ggml_rope(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   n_dims,
        int                   mode) {
    return ggml_rope_impl(
        ctx, a, b, NULL, n_dims, NULL, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, false
    );
}

struct ggml_tensor * ggml_rope_multi(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   sections[GGML_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return ggml_rope_impl(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, false
    );
}

struct ggml_tensor * ggml_rope_multi_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   sections[GGML_MROPE_SECTIONS],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return ggml_rope_impl(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, true
    );
}

struct ggml_tensor * ggml_rope_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   n_dims,
        int                   mode) {
    return ggml_rope_impl(
        ctx, a, b, NULL, n_dims, NULL, mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f, true
    );
}

struct ggml_tensor * ggml_rope_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return ggml_rope_impl(
        ctx, a, b, c, n_dims, NULL, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, false
    );
}

struct ggml_tensor * ggml_rope_ext_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    return ggml_rope_impl(
        ctx, a, b, c, n_dims, NULL, mode, n_ctx_orig, freq_base, freq_scale,
        ext_factor, attn_factor, beta_fast, beta_slow, true
    );
}

// Apparently solving `n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims)` for x, we get
// `corr_dim(n_rot) = n_dims * log(max_pos_emb / (n_rot * 2pi)) / (2 * log(base))`
static float ggml_rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * logf(n_ctx_orig / (n_rot * 2 * (float)M_PI)) / (2 * logf(base));
}

void ggml_rope_yarn_corr_dims(
    int n_dims, int n_ctx_orig, float freq_base, float beta_fast, float beta_slow, bool truncate, float dims[2]
) {
    // start and end correction dims
    float start = ggml_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, freq_base);
    float end   = ggml_rope_yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, freq_base);
    if (truncate) {
        start = floorf(start);
        end   = ceilf(end);
    }
    dims[0] = MAX(0, start);
    dims[1] = MIN(n_dims - 1, end);
}

// ggml_rope_back

struct ggml_tensor * ggml_rope_ext_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    struct ggml_tensor * result = ggml_rope_ext(
        ctx, a, b, c, n_dims, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    result->op = GGML_OP_ROPE_BACK;
    return result;
}

struct ggml_tensor * ggml_rope_multi_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c,
        int                   n_dims,
        int                   sections[4],
        int                   mode,
        int                   n_ctx_orig,
        float                 freq_base,
        float                 freq_scale,
        float                 ext_factor,
        float                 attn_factor,
        float                 beta_fast,
        float                 beta_slow) {
    struct ggml_tensor * result = ggml_rope_multi(
        ctx, a, b, c, n_dims, sections, mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    result->op = GGML_OP_ROPE_BACK;
    return result;
}
// ggml_fwht

struct ggml_tensor * ggml_fwht(
        struct ggml_context * ctx,
        struct ggml_tensor  * a) {
    return ggml_fwht_block(ctx, a, 0); // 0 = auto (largest power-of-2 factor)
}

struct ggml_tensor * ggml_fwht_block(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   block_size) {
    GGML_ASSERT(a->ne[0] % 32 == 0);
    if (block_size > 0) {
        GGML_ASSERT(a->ne[0] % block_size == 0);
        GGML_ASSERT((block_size & (block_size - 1)) == 0); // power of 2
    }

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    int32_t params[] = { block_size };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_FWHT;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_rope_set_offset(
        struct ggml_tensor  * a,
        int                   n_offs) {
    GGML_ASSERT(a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK);
    GGML_ASSERT(n_offs >= 0);

    const int32_t mode = ggml_get_op_params_i32(a, 2);
    GGML_ASSERT(mode != GGML_ROPE_TYPE_VISION);

    ggml_set_op_params_i32(a, 15, n_offs);
    return a;
}

struct ggml_tensor * ggml_rope_set_truncate(
        struct ggml_tensor * a,
        bool                 truncate) {
    GGML_ASSERT(a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK);
    ggml_set_op_params_i32(a, 3, !truncate);
    return a;
}

bool ggml_rope_get_truncate(const struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_ROPE || a->op == GGML_OP_ROPE_BACK);
    return ggml_get_op_params_i32(a, 3) == 0;
}

static int64_t ggml_calc_conv_output_size(int64_t ins, int64_t ks, int s, int p, int d) {
    return (ins + 2 * p - d * (ks - 1) - 1) / s + 1;
}

// im2col: [N, IC, IH, IW] => [N, OH, OW, IC*KH*KW]
// a: [OC，IC, KH, KW]
// b: [N, IC, IH, IW]
// result: [N, OH, OW, IC*KH*KW]
struct ggml_tensor * ggml_im2col(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1,
        bool                  is_2D,
        enum ggml_type        dst_type) {
    if (is_2D) {
        GGML_ASSERT(a->ne[2] == b->ne[2]);
    } else {
        //GGML_ASSERT(b->ne[1] % a->ne[1] == 0);
        GGML_ASSERT(b->ne[1] == a->ne[1]);
        GGML_ASSERT(b->ne[3] == 1);
    }

    const int64_t OH = is_2D ? ggml_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1) : 0;
    const int64_t OW =         ggml_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);

    GGML_ASSERT((!is_2D || OH > 0) && "b too small compared to a");
    GGML_ASSERT((OW > 0)           && "b too small compared to a");

    const int64_t ne[4] = {
        is_2D ? (a->ne[2] * a->ne[1] * a->ne[0]) : a->ne[1] * a->ne[0],
        OW,
        is_2D ? OH : b->ne[2],
        is_2D ?      b->ne[3] : 1,
    };

    struct ggml_tensor * result = ggml_new_tensor(ctx, dst_type, 4, ne);
    int32_t params[] = { s0, s1, p0, p1, d0, d1, (is_2D ? 1 : 0) };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_IM2COL;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_im2col_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int64_t             * ne,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1,
        bool                  is_2D) {
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);
    int32_t params[] = { s0, s1, p0, p1, d0, d1, (is_2D ? 1 : 0) };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_IM2COL_BACK;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_conv_1d

struct ggml_tensor * ggml_conv_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    struct ggml_tensor * im2col = ggml_im2col(ctx, a, b, s0, 0, p0, 0, d0, 0, false, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16); // [N, OL, IC * K]

    struct ggml_tensor * result =
        ggml_mul_mat(ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0], (im2col->ne[2] * im2col->ne[1])), // [N, OL, IC * K] => [N*OL, IC * K]
                ggml_reshape_2d(ctx, a, (a->ne[0] * a->ne[1]), a->ne[2]));                    // [OC，IC, K] => [OC, IC * K]

    result = ggml_reshape_3d(ctx, result, im2col->ne[1], im2col->ne[2], a->ne[2]); // [OC, N, OL]
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 2, 1, 3));                // [N, OC, OL]

    return result;
}

// ggml_conv_1d_ph

struct ggml_tensor* ggml_conv_1d_ph(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s,
        int                   d) {
    return ggml_conv_1d(ctx, a, b, s, a->ne[0] / 2, d);
}

// ggml_conv_1d_dw

struct ggml_tensor * ggml_conv_1d_dw(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    struct ggml_tensor * new_b = ggml_reshape_4d(ctx, b, b->ne[0], 1, b->ne[1], b->ne[2]);

    struct ggml_tensor * im2col = ggml_im2col(ctx, a, new_b, s0, 0, p0, 0, d0, 0, false, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16);

    struct ggml_tensor * result = ggml_mul_mat(ctx, im2col, a);

    result = ggml_reshape_3d(ctx, result, result->ne[0], result->ne[2], 1);

    return result;
}

// ggml_conv_1d_dw_ph

struct ggml_tensor * ggml_conv_1d_dw_ph(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   d0) {
    return ggml_conv_1d_dw(ctx, a, b, s0, a->ne[0] / 2, d0);
}

// ggml_col2im_1d

struct ggml_tensor * ggml_col2im_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   s0,
        int                   oc,
        int                   p0) {
    GGML_ASSERT(ggml_is_matrix(a));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16);
    GGML_ASSERT(s0 > 0);
    GGML_ASSERT(oc > 0);
    GGML_ASSERT(p0 >= 0);

    const int64_t K_OC = a->ne[0];
    const int64_t T_in = a->ne[1];
    const int64_t K = K_OC / oc;
    const int64_t T_out = (T_in - 1) * s0 + K - 2 * p0;

    GGML_ASSERT(K_OC == K * oc);  // a->ne[0] must be a whole number of oc blocks
    GGML_ASSERT(K > 0 && T_out > 0);

    const int64_t ne[4] = { T_out, oc, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, a->type, 2, ne);

    int32_t params[] = { s0, (int32_t)oc, (int32_t)p0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_COL2IM_1D;
    result->src[0] = a;

    return result;
}

// ggml_conv_transpose_1d

static int64_t ggml_calc_conv_transpose_1d_output_size(int64_t ins, int64_t ks, int s, int p, int d) {
    return (ins - 1) * s - 2 * p + d * (ks - 1) + 1;
}

GGML_API struct ggml_tensor * ggml_conv_transpose_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   p0,
        int                   d0) {
    GGML_ASSERT(ggml_is_matrix(b));
    GGML_ASSERT(a->ne[2] == b->ne[1]);
    GGML_ASSERT(a->ne[3] == 1);

    GGML_ASSERT(p0 == 0);
    GGML_ASSERT(d0 == 1);

    const int64_t ne[4] = {
        ggml_calc_conv_transpose_1d_output_size(b->ne[0], a->ne[0], s0, 0 /*p0*/, 1 /*d0*/),
        a->ne[1], b->ne[2], 1,
    };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t params[] = { s0, p0, d0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_CONV_TRANSPOSE_1D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_conv_2d

// a: [OC，IC, KH, KW]
// b: [N, IC, IH, IW]
// result: [N, OC, OH, OW]
struct ggml_tensor * ggml_conv_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1) {
    struct ggml_tensor * im2col = ggml_im2col(ctx, a, b, s0, s1, p0, p1, d0, d1, true, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16); // [N, OH, OW, IC * KH * KW]

    struct ggml_tensor * result =
        ggml_mul_mat(ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0],  im2col->ne[3] * im2col->ne[2] * im2col->ne[1]), // [N, OH, OW, IC * KH * KW] => [N*OH*OW, IC * KH * KW]
                ggml_reshape_2d(ctx, a, (a->ne[0] * a->ne[1] * a->ne[2]),  a->ne[3]));                       // [OC，IC, KH, KW] => [OC, IC * KH * KW]

    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], im2col->ne[3], a->ne[3]); // [OC, N, OH, OW]
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2)); // [N, OC, OH, OW]


    return result;
}

// a: [OC*IC, KD, KH, KW]
// b: [N*IC, ID, IH, IW]
// result: [N*OD, OH, OW, IC * KD * KH * KW]
struct ggml_tensor * ggml_im2col_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int64_t               IC,
        int                   s0, // stride width
        int                   s1, // stride height
        int                   s2, // stride depth
        int                   p0, // padding width
        int                   p1, // padding height
        int                   p2, // padding depth
        int                   d0, // dilation width
        int                   d1, // dilation height
        int                   d2, // dilation depth
        enum ggml_type        dst_type) {
    const int64_t N = b->ne[3] / IC;
    const int64_t ID = b->ne[2];
    const int64_t IH = b->ne[1];
    const int64_t IW = b->ne[0];

    const int64_t OC = a->ne[3] / IC;
    UNUSED(OC);
    const int64_t KD = a->ne[2];
    const int64_t KH = a->ne[1];
    const int64_t KW = a->ne[0];
    const int64_t OD = ggml_calc_conv_output_size(ID, KD, s2, p2, d2);
    const int64_t OH = ggml_calc_conv_output_size(IH, KH, s1, p1, d1);
    const int64_t OW = ggml_calc_conv_output_size(IW, KW, s0, p0, d0);

    GGML_ASSERT((OD > 0)  && "b too small compared to a");
    GGML_ASSERT((OH > 0)  && "b too small compared to a");
    GGML_ASSERT((OW > 0)  && "b too small compared to a");


    const int64_t ne[4] = {KW*KH*KD*IC, OW, OH, OD*N};

    struct ggml_tensor * result = ggml_new_tensor(ctx, dst_type, 4, ne);
    int32_t params[] = { s0, s1, s2, p0, p1, p2, d0, d1, d2, (int32_t)IC};
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_IM2COL_3D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// a: [OC*IC, KD, KH, KW]
// b: [N*IC, ID, IH, IW]
// result: [N*OC, OD, OH, OW]
struct ggml_tensor * ggml_conv_3d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int64_t               IC,
        int                   s0, // stride width
        int                   s1, // stride height
        int                   s2, // stride depth
        int                   p0, // padding width
        int                   p1, // padding height
        int                   p2, // padding depth
        int                   d0, // dilation width
        int                   d1, // dilation height
        int                   d2  // dilation depth
        ) {
    struct ggml_tensor * im2col = ggml_im2col_3d(ctx, a, b, IC, s0, s1, s2, p0, p1, p2, d0, d1, d2, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16); // [N*OD, OH, OW, IC * KD * KH * KW]

    int64_t OC = a->ne[3] / IC;
    int64_t N = b->ne[3] / IC;
    struct ggml_tensor * result =
        ggml_mul_mat(ctx,
                ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[3] * im2col->ne[2] * im2col->ne[1]), // [N*OD, OH, OW, IC * KD * KH * KW] => [N*OD*OH*OW, IC * KD * KH * KW]
                ggml_reshape_2d(ctx, a, (a->ne[0] * a->ne[1] * a->ne[2] * IC), OC));                          // [OC*IC, KD, KH, KW] => [OC, IC * KD * KH * KW]

    int64_t OD = im2col->ne[3] / N;
    result = ggml_reshape_4d(ctx, result, im2col->ne[1]*im2col->ne[2], OD, N, OC); // [OC, N*OD*OH*OW] => [OC, N, OD, OH*OW]
    result = ggml_cont(ctx, ggml_permute(ctx, result, 0, 1, 3, 2)); // [N, OC, OD, OH*OW]
    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], OD, OC * N); // [N*OC, OD, OH, OW]

    return result;
}

// ggml_conv_2d_sk_p0

struct ggml_tensor * ggml_conv_2d_sk_p0(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_conv_2d(ctx, a, b, a->ne[0], a->ne[1], 0, 0, 1, 1);
}

// ggml_conv_2d_s1_ph

struct ggml_tensor * ggml_conv_2d_s1_ph(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    return ggml_conv_2d(ctx, a, b, 1, 1, a->ne[0] / 2, a->ne[1] / 2, 1, 1);
}

// ggml_conv_2d_dw

struct ggml_tensor * ggml_conv_2d_dw(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   s1,
        int                   p0,
        int                   p1,
        int                   d0,
        int                   d1) {
    struct ggml_tensor * new_a = ggml_reshape_4d(ctx, a, a->ne[0], a->ne[1], 1, a->ne[2] * a->ne[3]);
    struct ggml_tensor * im2col = ggml_im2col(ctx, new_a,
                                        ggml_reshape_4d(ctx, b, b->ne[0], b->ne[1], 1, b->ne[2] * b->ne[3]),
                                        s0, s1, p0, p1, d0, d1, true, a->type == GGML_TYPE_BF16 ? GGML_TYPE_F32 : GGML_TYPE_F16); // [N * IC, OH, OW, KH * KW]
    struct ggml_tensor * new_b = ggml_reshape_4d(ctx, im2col, im2col->ne[0], im2col->ne[2] * im2col->ne[1], b->ne[2], b->ne[3]); // [N * IC, OH, OW, KH * KW] => [N, IC, OH * OW, KH * KW]

    new_a = ggml_reshape_4d(ctx, new_a, (new_a->ne[0] * new_a->ne[1]), new_a->ne[2],  new_a->ne[3], 1);                       // [OC，1, KH, KW] => [1, OC, 1, KH * KW]
    struct ggml_tensor * result = ggml_mul_mat(ctx, new_a, new_b);
    result = ggml_reshape_4d(ctx, result, im2col->ne[1], im2col->ne[2], b->ne[2], b->ne[3]); // [N, OC, OH, OW]

    return result;
}

// ggml_conv_2d_dw_direct

struct ggml_tensor * ggml_conv_2d_dw_direct(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   stride0,
        int                   stride1,
        int                   pad0,
        int                   pad1,
        int                   dilation0,
        int                   dilation1) {
    GGML_ASSERT(a->ne[2] == 1);
    GGML_ASSERT(a->ne[3] == b->ne[2]);
    int64_t ne[4];
    ne[0] = ggml_calc_conv_output_size(b->ne[0], a->ne[0], stride0, pad0, dilation0);
    ne[1] = ggml_calc_conv_output_size(b->ne[1], a->ne[1], stride1, pad1, dilation1);
    ne[2] = b->ne[2];
    ne[3] = b->ne[3];

    struct ggml_tensor * result = ggml_new_tensor(ctx, b->type, 4, ne);

    if (ggml_is_contiguous_channels(b)) {
        // Result will be permuted the same way as input (CWHN order)
        const int64_t type_size = ggml_type_size(result->type);
        GGML_ASSERT(ggml_blck_size(result->type) == 1);
        result->nb[0] = result->ne[2] * type_size;
        result->nb[1] = result->ne[0] * result->nb[0];
        result->nb[2] = type_size;
    }

    int32_t params[] = { stride0, stride1, pad0, pad1, dilation0, dilation1 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_CONV_2D_DW;
    result->src[0] = a;
    result->src[1] = b;
    return result;
}

// ggml_conv_2d_direct

struct ggml_tensor * ggml_conv_2d_direct(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,   // convolution kernel [KW, KH, IC, OC]
        struct ggml_tensor  * b,   // input data [W, H, C, N]
        int                   s0,  // stride dimension 0
        int                   s1,  // stride dimension 1
        int                   p0,  // padding dimension 0
        int                   p1,  // padding dimension 1
        int                   d0,  // dilation dimension 0
        int                   d1) {// dilation dimension 1

    GGML_ASSERT(a->ne[2] == b->ne[2]);
    //GGML_ASSERT(a->type == b->type);

    int64_t ne[4];
    ne[0] = ggml_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);
    ne[1] = ggml_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1);
    ne[2] = a->ne[3];
    ne[3] = b->ne[3];

    struct ggml_tensor * result = ggml_new_tensor(ctx, b->type, 4, ne);

    ggml_set_op_params_i32(result, 0, s0);
    ggml_set_op_params_i32(result, 1, s1);
    ggml_set_op_params_i32(result, 2, p0);
    ggml_set_op_params_i32(result, 3, p1);
    ggml_set_op_params_i32(result, 4, d0);
    ggml_set_op_params_i32(result, 5, d1);

    result->op = GGML_OP_CONV_2D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_conv_3d_direct

struct ggml_tensor * ggml_conv_3d_direct(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   s0,
        int                   s1,
        int                   s2,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   d0,
        int                   d1,
        int                   d2,
        int                   c,
        int                   n,
        int                   oc) {

    GGML_ASSERT(a->ne[3] == (int64_t) c * oc);
    GGML_ASSERT(b->ne[3] == (int64_t) c * n);

    int64_t ne[4];
    ne[0] = ggml_calc_conv_output_size(b->ne[0], a->ne[0], s0, p0, d0);
    ne[1] = ggml_calc_conv_output_size(b->ne[1], a->ne[1], s1, p1, d1);
    ne[2] = ggml_calc_conv_output_size(b->ne[2], a->ne[2], s2, p2, d2);
    ne[3] = (int64_t) oc * n;

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0,  s0);
    ggml_set_op_params_i32(result, 1,  s1);
    ggml_set_op_params_i32(result, 2,  s2);
    ggml_set_op_params_i32(result, 3,  p0);
    ggml_set_op_params_i32(result, 4,  p1);
    ggml_set_op_params_i32(result, 5,  p2);
    ggml_set_op_params_i32(result, 6,  d0);
    ggml_set_op_params_i32(result, 7,  d1);
    ggml_set_op_params_i32(result, 8,  d2);
    ggml_set_op_params_i32(result, 9,  c);
    ggml_set_op_params_i32(result, 10, n);
    ggml_set_op_params_i32(result, 11, oc);

    result->op = GGML_OP_CONV_3D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_conv_transpose_2d_p0

static int64_t ggml_calc_conv_transpose_output_size(int64_t ins, int64_t ks, int s, int p) {
    return (ins - 1) * s - 2 * p + ks;
}

struct ggml_tensor * ggml_conv_transpose_2d_p0(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        int                   stride) {
    GGML_ASSERT(a->ne[3] == b->ne[2]);

    const int64_t ne[4] = {
        ggml_calc_conv_transpose_output_size(b->ne[0], a->ne[0], stride, 0 /*p0*/),
        ggml_calc_conv_transpose_output_size(b->ne[1], a->ne[1], stride, 0 /*p1*/),
        a->ne[2], b->ne[3],
    };

    struct ggml_tensor* result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, stride);

    result->op     = GGML_OP_CONV_TRANSPOSE_2D;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_pool_*

static int64_t ggml_calc_pool_output_size(int64_t ins, int ks, int s, float p) {
    return (ins + 2 * p - ks) / s + 1;
}

// ggml_pool_1d

struct ggml_tensor * ggml_pool_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_op_pool     op,
        int                   k0,
        int                   s0,
        int                   p0) {
    const int64_t ne[4] = {
        ggml_calc_pool_output_size(a->ne[0], k0, s0, p0),
        a->ne[1],
        a->ne[2],
        a->ne[3],
    };
    GGML_ASSERT(ne[0] > 0);

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t params[] = { op, k0, s0, p0 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_POOL_1D;
    result->src[0] = a;

    return result;
}

// ggml_pool_2d

struct ggml_tensor * ggml_pool_2d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_op_pool     op,
        int                   k0,
        int                   k1,
        int                   s0,
        int                   s1,
        float                 p0,
        float                 p1) {
    struct ggml_tensor * result;
    const int64_t ne[4] = {
        ggml_calc_pool_output_size(a->ne[0], k0, s0, p0),
        ggml_calc_pool_output_size(a->ne[1], k1, s1, p1),
        a->ne[2],
        a->ne[3],
    };
    GGML_ASSERT(ne[0] > 0);
    GGML_ASSERT(ne[1] > 0);

    result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t params[] = { op, k0, k1, s0, s1, p0, p1 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_POOL_2D;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_pool_2d_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * af,
        enum ggml_op_pool     op,
        int                   k0,
        int                   k1,
        int                   s0,
        int                   s1,
        float                 p0,
        float                 p1) {
    struct ggml_tensor * result;
    result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, af->ne);

    int32_t params[] = { op, k0, k1, s0, s1, p0, p1 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_POOL_2D_BACK;
    result->src[0] = a;
    result->src[1] = af;

    return result;
}

// ggml_upscale / ggml_interpolate

static struct ggml_tensor * ggml_interpolate_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        uint32_t              mode) {
    GGML_ASSERT((mode & 0xFF) < GGML_SCALE_MODE_COUNT);
    // TODO: implement antialias for modes other than bilinear
    GGML_ASSERT(!(mode & GGML_SCALE_FLAG_ANTIALIAS) || (mode & 0xFF) == GGML_SCALE_MODE_BILINEAR);
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type, ne0, ne1, ne2, ne3);

    ggml_set_op_params_i32(result, 0, (int32_t)mode);

    result->op     = GGML_OP_UPSCALE;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_upscale(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   scale_factor,
        enum ggml_scale_mode  mode) {
    GGML_ASSERT(scale_factor > 1);
    return ggml_interpolate_impl(ctx, a, a->ne[0] * scale_factor, a->ne[1] * scale_factor, a->ne[2], a->ne[3], mode);
}

struct ggml_tensor * ggml_interpolate(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        uint32_t              mode) {
    return ggml_interpolate_impl(ctx, a, ne0, ne1, ne2, ne3, mode);
}

// ggml_pad

struct ggml_tensor * ggml_pad(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   p3) {
    return ggml_pad_ext(ctx, a, 0, p0, 0, p1, 0, p2, 0, p3);
}

// ggml_pad_circular

struct ggml_tensor * ggml_pad_circular(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   p0,
        int                   p1,
        int                   p2,
        int                   p3) {
    return ggml_pad_ext_circular(ctx, a, 0, p0, 0, p1, 0, p2, 0, p3);
}

struct ggml_tensor * ggml_pad_ext(
            struct ggml_context * ctx,
            struct ggml_tensor  * a,
            int                  lp0,
            int                  rp0,
            int                  lp1,
            int                  rp1,
            int                  lp2,
            int                  rp2,
            int                  lp3,
            int                  rp3
            ) {
    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type,
            a->ne[0] + lp0 + rp0,
            a->ne[1] + lp1 + rp1,
            a->ne[2] + lp2 + rp2,
            a->ne[3] + lp3 + rp3);

    ggml_set_op_params_i32(result, 0, lp0);
    ggml_set_op_params_i32(result, 1, rp0);
    ggml_set_op_params_i32(result, 2, lp1);
    ggml_set_op_params_i32(result, 3, rp1);
    ggml_set_op_params_i32(result, 4, lp2);
    ggml_set_op_params_i32(result, 5, rp2);
    ggml_set_op_params_i32(result, 6, lp3);
    ggml_set_op_params_i32(result, 7, rp3);
    ggml_set_op_params_i32(result, 8, 0); // not circular by default


    result->op     = GGML_OP_PAD;
    result->src[0] = a;

    return result;
}

// ggml_pad_ext_circular

struct ggml_tensor * ggml_pad_ext_circular(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                  lp0,
        int                  rp0,
        int                  lp1,
        int                  rp1,
        int                  lp2,
        int                  rp2,
        int                  lp3,
        int                  rp3
        ) {
    struct ggml_tensor * result = ggml_pad_ext(ctx, a, lp0, rp0, lp1, rp1, lp2, rp2, lp3, rp3);
    ggml_set_op_params_i32(result, 8, 1); // circular
    return result;
}

// ggml_pad_reflect_1d

struct ggml_tensor * ggml_pad_reflect_1d(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   p0,
        int                   p1) {
    GGML_ASSERT(p0 >= 0);
    GGML_ASSERT(p1 >= 0);

    GGML_ASSERT(p0 < a->ne[0]); // padding length on each size must be less than the
    GGML_ASSERT(p1 < a->ne[0]); // existing length of the dimension being padded

    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, a->type,
            a->ne[0] + p0 + p1,
            a->ne[1],
            a->ne[2],
            a->ne[3]);

    int32_t params[] = { p0, p1 };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_PAD_REFLECT_1D;
    result->src[0] = a;

    return result;
}

// ggml_roll

struct ggml_tensor * ggml_roll(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   shift0,
        int                   shift1,
        int                   shift2,
        int                   shift3) {
    GGML_ASSERT(a->nb[0] == ggml_type_size(a->type));
    GGML_ASSERT(shift0 > -a->ne[0] && shift0 < a->ne[0]);
    GGML_ASSERT(shift1 > -a->ne[1] && shift1 < a->ne[1]);
    GGML_ASSERT(shift2 > -a->ne[2] && shift2 < a->ne[2]);
    GGML_ASSERT(shift3 > -a->ne[3] && shift3 < a->ne[3]);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, shift0);
    ggml_set_op_params_i32(result, 1, shift1);
    ggml_set_op_params_i32(result, 2, shift2);
    ggml_set_op_params_i32(result, 3, shift3);

    result->op     = GGML_OP_ROLL;
    result->src[0] = a;

    return result;
}

// ggml_timestep_embedding

struct ggml_tensor * ggml_timestep_embedding(
        struct ggml_context * ctx,
        struct ggml_tensor  * timesteps,
        int                   dim,
        int                   max_period) {

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, timesteps->ne[0]);

    ggml_set_op_params_i32(result, 0, dim);
    ggml_set_op_params_i32(result, 1, max_period);

    result->op     = GGML_OP_TIMESTEP_EMBEDDING;
    result->src[0] = timesteps;

    return result;
}

// ggml_tri

struct ggml_tensor * ggml_tri(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    enum ggml_tri_type    type) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16);

    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(a->ne[0] == a->ne[1]);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, type);

    result->op = GGML_OP_TRI;
    result->src[0] = a;

    return result;
}

// ggml_fill

static struct ggml_tensor * ggml_fill_impl(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 c,
    bool                  inplace) {
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_F16 || a->type == GGML_TYPE_BF16);
    GGML_ASSERT(ggml_is_contiguous(a));

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params_f32(result, 0, c);

    result->op = GGML_OP_FILL;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_fill(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 c) {
    return ggml_fill_impl(ctx, a, c, false);
}

struct ggml_tensor * ggml_fill_inplace(
    struct ggml_context * ctx,
    struct ggml_tensor  * a,
    float                 c) {
    return ggml_fill_impl(ctx, a, c, true);
}

// ggml_argsort

struct ggml_tensor * ggml_argsort(
        struct ggml_context  * ctx,
        struct ggml_tensor   * a,
        enum ggml_sort_order   order) {
    GGML_ASSERT(a->ne[0] <= INT32_MAX);

    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_I32, GGML_MAX_DIMS, a->ne);

    ggml_set_op_params_i32(result, 0, (int32_t) order);

    result->op     = GGML_OP_ARGSORT;
    result->src[0] = a;

    return result;
}

// ggml_argsort_top_k

struct ggml_tensor * ggml_argsort_top_k(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   k) {
    GGML_ASSERT(a->ne[0] >= k);

    struct ggml_tensor * result = ggml_argsort(ctx, a, GGML_SORT_ORDER_DESC);

    result = ggml_view_4d(ctx, result,
                k, result->ne[1], result->ne[2], result->ne[3],
                   result->nb[1], result->nb[2], result->nb[3],
                0);

    return result;
}

// ggml_top_k

struct ggml_tensor * ggml_top_k(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   k) {
    GGML_ASSERT(k > 0);
    // Note: a->ne[0] may be < k during warmup / graph reservation when the
    // KV cache is small. The compute functions handle this by returning
    // min(k, ne[0]) valid indices and padding the rest with -1 (sentinel).

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_I32, k, a->ne[1], a->ne[2], a->ne[3]);

    result->op     = GGML_OP_TOP_K;
    result->src[0] = a;

    return result;
}

// ggml_top_k_mask_inplace

struct ggml_tensor * ggml_top_k_mask_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   k) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(k > 0);
    // Note: a->ne[0] may be < k during warmup / graph reservation when the KV
    // cache is small. The compute functions handle k >= ne[0] as a no-op.

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, k);

    result->op     = GGML_OP_TOP_K_MASK_INPLACE;
    result->src[0] = a;

    return result;
}

// ggml_moe_spec_mask

struct ggml_tensor * ggml_moe_spec_mask(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int32_t               budget,
        int32_t               n_protected,
        int32_t               k_used) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(a->ne[2] == 1 && a->ne[3] == 1);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, budget);
    ggml_set_op_params_i32(result, 1, n_protected);
    ggml_set_op_params_i32(result, 2, k_used);

    result->op     = GGML_OP_MOE_SPEC_MASK;
    result->src[0] = a;

    return result;
}

// ggml_arange

struct ggml_tensor * ggml_arange(
        struct ggml_context * ctx,
        float                 start,
        float                 stop,
        float                 step) {
    GGML_ASSERT(stop > start);

    const int64_t steps = (int64_t) ceilf((stop - start) / step);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, steps);

    ggml_set_op_params_f32(result, 0, start);
    ggml_set_op_params_f32(result, 1, stop);
    ggml_set_op_params_f32(result, 2, step);

    result->op = GGML_OP_ARANGE;

    return result;
}

// ggml_flash_attn_ext

static struct ggml_tensor * ggml_flash_attn_ext_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * kv_rows,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    GGML_ASSERT(ggml_can_mul_mat(k, q));
    GGML_ASSERT(ggml_is_contiguous_rows(q));
    GGML_ASSERT(q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && q->nb[3] % 16 == 0);
    // TODO: check if vT can be multiplied by (k*qT)

    if (kv_rows) {
        // k and v are shared by all q slices, kv_rows picks the rows of each slice
        GGML_ASSERT(mask && mask->ne[0] == kv_rows->ne[0]);
        GGML_ASSERT(kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows));
        GGML_ASSERT(kv_rows->ne[1] == q->ne[3] && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1);
        GGML_ASSERT(k->ne[3] == 1);
        GGML_ASSERT(v->ne[3] == 1);
    } else {
        GGML_ASSERT(q->ne[3] == k->ne[3]);
        GGML_ASSERT(q->ne[3] == v->ne[3]);
    }

    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F16);
        GGML_ASSERT(ggml_is_contiguous(mask));
        //GGML_ASSERT(ggml_can_repeat_rows(mask, qk));

        GGML_ASSERT(q->ne[2] % mask->ne[2] == 0);
        GGML_ASSERT(q->ne[3] % mask->ne[3] == 0);
    }

    if (max_bias > 0.0f) {
        GGML_ASSERT(mask);
    }

    // permute(0, 2, 1, 3)
    int64_t ne[4] = { v->ne[0], q->ne[2], q->ne[1], q->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    float params[] = { scale, max_bias, logit_softcap };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_FLASH_ATTN_EXT;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = mask;
    result->src[5] = kv_rows;

    return result;
}

struct ggml_tensor * ggml_flash_attn_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    return ggml_flash_attn_ext_impl(ctx, q, k, v, mask, NULL, scale, max_bias, logit_softcap);
}

struct ggml_tensor * ggml_flash_attn_ext_rows(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * kv_rows,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    return ggml_flash_attn_ext_impl(ctx, q, k, v, mask, kv_rows, scale, max_bias, logit_softcap);
}


enum ggml_prec ggml_flash_attn_ext_get_prec(
        const struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);

    const int32_t prec_i32 = ggml_get_op_params_i32(a, 3);

    return (enum ggml_prec) prec_i32;
}

void ggml_flash_attn_ext_set_n_kv_max(
        struct ggml_tensor * a,
        int32_t              n_kv_max) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(n_kv_max >= 0);

    ggml_set_op_params_i32(a, 4, n_kv_max);
}

void ggml_flash_attn_ext_set_sinks(
        struct ggml_tensor * a,
        struct ggml_tensor * sinks) {
    if (!sinks) {
        a->src[4] = NULL;
        return;
    }

    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT(a->src[0]->ne[2] == sinks->ne[0]);
    GGML_ASSERT(sinks->type == GGML_TYPE_F32);

    a->src[4] = sinks;
}

// ggml_sparse_attn

struct ggml_tensor * ggml_sparse_attn(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * indices,
        struct ggml_tensor  * mask,
        float                 scale) {
    // q:       [D_k, n_tokens, n_head,    n_stream]  F32
    // k:       [D_k, n_kv,     n_head_kv, n_stream]  F32, F16, or Q4_0
    // v:       [D_v, n_kv,     n_head_kv, n_stream]  same type as k
    // indices: [K,   n_tokens, n_head,    n_stream]  I32
    // mask:    [n_kv, n_tokens, 1,        n_stream]  F32 or F16 (optional)
    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(indices->type == GGML_TYPE_I32);
    GGML_ASSERT(k->type == v->type);
    GGML_ASSERT(k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16 || k->type == GGML_TYPE_Q4_0);

    GGML_ASSERT(q->ne[0] == k->ne[0]);       // D_k match
    GGML_ASSERT(q->ne[3] == k->ne[3]);       // n_stream match
    GGML_ASSERT(k->ne[1] == v->ne[1]);       // n_kv match
    GGML_ASSERT(k->ne[2] == v->ne[2]);       // n_head_kv match
    GGML_ASSERT(k->ne[3] == v->ne[3]);       // n_stream match

    GGML_ASSERT(indices->ne[1] == q->ne[1]); // n_tokens match
    GGML_ASSERT(indices->ne[2] == q->ne[2]); // n_head match
    GGML_ASSERT(indices->ne[3] == q->ne[3]); // n_stream match

    // GQA: n_head must be divisible by n_head_kv
    GGML_ASSERT(q->ne[2] % k->ne[2] == 0);

    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F32 || mask->type == GGML_TYPE_F16);
        GGML_ASSERT(mask->ne[0] == k->ne[1]);       // n_kv match
        GGML_ASSERT(mask->ne[1] == q->ne[1]);       // n_tokens match
        // mask->ne[2] may be 1 (broadcast across heads)
        GGML_ASSERT(mask->ne[2] == 1);
        GGML_ASSERT(mask->ne[3] == q->ne[3]);       // n_stream match
    }

    // output: [D_v, n_tokens, n_head, n_stream]
    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_F32,
        v->ne[0], q->ne[1], q->ne[2], q->ne[3]);

    ggml_set_op_params(result, &scale, sizeof(scale));

    result->op     = GGML_OP_SPARSE_ATTN;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = indices;
    result->src[4] = mask;  // optional

    return result;
}

// ggml_sketch_topk

struct ggml_tensor * ggml_sketch_topk(
        struct ggml_context * ctx,
        struct ggml_tensor  * sk,
        struct ggml_tensor  * sq,
        struct ggml_tensor  * mask,
        int                   k) {
    // sk:   [d_sketch, n_kv,     n_head_kv, n_stream]  F32
    // sq:   [d_sketch, n_tokens, n_head,    n_stream]  F32
    // mask: [n_kv,     n_tokens, 1,         n_stream]  F32 or F16 (optional)
    GGML_ASSERT(sk->type == GGML_TYPE_F32);
    GGML_ASSERT(sq->type == GGML_TYPE_F32);

    GGML_ASSERT(sk->ne[0] == sq->ne[0]);  // d_sketch must match
    GGML_ASSERT(sk->ne[3] == sq->ne[3]);  // n_stream must match
    GGML_ASSERT(sq->ne[2] % sk->ne[2] == 0);  // GQA: n_head divisible by n_head_kv

    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F32 || mask->type == GGML_TYPE_F16);
        GGML_ASSERT(mask->ne[0] == sk->ne[1]);   // n_kv match
        GGML_ASSERT(mask->ne[1] == sq->ne[1]);   // n_tokens match
        GGML_ASSERT(mask->ne[2] == 1);
        GGML_ASSERT(mask->ne[3] == sq->ne[3]);   // n_stream match
    }

    GGML_ASSERT(k > 0);

    // Output: [k, n_tokens, n_head, n_stream] I32
    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_I32,
        k, sq->ne[1], sq->ne[2], sq->ne[3]);

    ggml_set_op_params_i32(result, 0, k);

    result->op     = GGML_OP_SKETCH_TOPK;
    result->src[0] = sk;
    result->src[1] = sq;
    result->src[2] = mask;  // optional

    return result;
}

// deprecated
void ggml_flash_attn_ext_add_sinks(
        struct ggml_tensor * a,
        struct ggml_tensor * sinks) {
    ggml_flash_attn_ext_set_sinks(a, sinks);
}

// deprecated
bool ggml_flash_attn_ext_has_indexed_bias(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_bias_is_indexed(a);
}

static bool ggml_flash_attn_ext_set_bias_validate(const struct ggml_tensor * a) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);

    if (!ggml_flash_attn_ext_has_bias(a)) {
        return a->src[7] == NULL;
    }

    const struct ggml_tensor * q         = a->src[0];
    const struct ggml_tensor * k         = a->src[1];
    const struct ggml_tensor * mask      = a->src[3];
    const struct ggml_tensor * rows      = (a->src[5] && a->src[5]->type == GGML_TYPE_I32) ? a->src[5] : NULL;
    const struct ggml_tensor * bias      = a->src[6];
    const struct ggml_tensor * bias_idxs = a->src[7];

    if (!q || !k || !a->src[2] || !mask) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || !ggml_is_contiguous(mask)) {
        return false;
    }
    if (mask->ne[0] != (rows ? rows->ne[0] : k->ne[1]) || mask->ne[1] != q->ne[1]) {
        return false;
    }
    if (mask->ne[2] != 1 || mask->ne[3] != q->ne[3]) {
        return false;
    }
    if (rows && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) ||
                !ggml_is_matrix(rows) || rows->ne[1] != q->ne[3])) {
        return false;
    }
    if (bias->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias)) {
        return false;
    }

    if (!bias_idxs) {
        // TODO: support dense bias in the backends
        GGML_ASSERT(false);
        return false;
    }

    if (bias->ne[0] == 0 || bias->ne[1] != q->ne[2] || bias->ne[3] != 1) {
        return false;
    }
    if (q->ne[1] != 0 && q->ne[3] > INT64_MAX/q->ne[1]) {
        return false;
    }
    if (bias->ne[2] != q->ne[1]*q->ne[3]) {
        return false;
    }
    if (bias_idxs->type != GGML_TYPE_I32 || !ggml_is_contiguous(bias_idxs) || !ggml_is_matrix(bias_idxs)) {
        return false;
    }
    if (bias_idxs->ne[0] != mask->ne[0] || bias_idxs->ne[1] != bias->ne[2]) {
        return false;
    }
    return true;
}

void ggml_flash_attn_ext_set_bias(
        struct ggml_tensor * a,
        struct ggml_tensor * bias,
        struct ggml_tensor * bias_idxs) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    a->src[6] = bias;
    a->src[7] = bias_idxs;
    GGML_ASSERT(ggml_flash_attn_ext_set_bias_validate(a));
}

void ggml_flash_attn_ext_set_kv_exact(
        struct ggml_tensor * a,
        struct ggml_tensor * k_exact,
        struct ggml_tensor * v_exact,
        struct ggml_tensor * exact_map) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    if (!k_exact && !v_exact && !exact_map) {
        a->src[8]  = NULL;
        a->src[9]  = NULL;
        a->src[10] = NULL;
        return;
    }
    GGML_ASSERT(k_exact && v_exact && exact_map);
    GGML_ASSERT(k_exact->type == GGML_TYPE_F16);
    GGML_ASSERT(v_exact->type == GGML_TYPE_F16);
    GGML_ASSERT(exact_map->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(exact_map));
    GGML_ASSERT(k_exact->ne[0] == a->src[1]->ne[0]);
    GGML_ASSERT(v_exact->ne[0] == a->src[2]->ne[0]);
    GGML_ASSERT(k_exact->ne[2] == a->src[1]->ne[2]);
    GGML_ASSERT(v_exact->ne[2] == a->src[2]->ne[2]);
    a->src[8]  = k_exact;
    a->src[9]  = v_exact;
    a->src[10] = exact_map;
}

struct ggml_tensor * ggml_kv_2kb_encode(
        struct ggml_context * ctx,
        struct ggml_tensor  * codes_dst,
        struct ggml_tensor  * z_lat,
        struct ggml_tensor  * row_idxs) {
    GGML_ASSERT(codes_dst->type == GGML_TYPE_I8);
    GGML_ASSERT(z_lat->type == GGML_TYPE_F32);
    GGML_ASSERT(row_idxs->type == GGML_TYPE_I64 || row_idxs->type == GGML_TYPE_I32);
    GGML_ASSERT(z_lat->ne[0] > 0 && (z_lat->ne[0] % 32) == 0);
    GGML_ASSERT(codes_dst->ne[0] == (z_lat->ne[0] / 32) * 18);
    GGML_ASSERT(z_lat->ne[1] == row_idxs->ne[0]);
    GGML_ASSERT(codes_dst->ne[2] == z_lat->ne[2]);
    GGML_ASSERT(z_lat->ne[2] % row_idxs->ne[1] == 0);
    GGML_ASSERT(ggml_is_contiguous_rows(codes_dst));
    GGML_ASSERT(ggml_is_contiguous_rows(z_lat));

    struct ggml_tensor * result = ggml_view_tensor(ctx, codes_dst);
    result->op     = GGML_OP_KV_2KB_ENCODE;
    result->src[0] = z_lat;
    result->src[1] = row_idxs;
    result->src[2] = codes_dst;
    return result;
}

struct ggml_tensor * ggml_kv_2kb_attn(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * codes,
        struct ggml_tensor  * wk,
        struct ggml_tensor  * wv,
        struct ggml_tensor  * k_exact,
        struct ggml_tensor  * v_exact,
        struct ggml_tensor  * exact_map,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * sinks,
        float                 scale,
        int32_t               slice_block_off,
        int32_t               slice_blocks) {
    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(codes->type == GGML_TYPE_I8);
    GGML_ASSERT(wk->type == GGML_TYPE_F32 && wv->type == GGML_TYPE_F32);
    GGML_ASSERT(wk->ne[0] == slice_blocks * 32 && wv->ne[0] == slice_blocks * 32);
    GGML_ASSERT(wk->ne[1] == q->ne[0] && wv->ne[1] == q->ne[0]);
    GGML_ASSERT(wk->ne[2] == wv->ne[2] && wk->ne[2] > 0 && (q->ne[2] % wk->ne[2]) == 0);
    GGML_ASSERT(codes->ne[0] > 0 && (codes->ne[0] % 18) == 0);
    GGML_ASSERT(slice_blocks > 0 && slice_blocks <= (codes->ne[0] / 18));
    if (k_exact || v_exact || exact_map) {
        GGML_ASSERT(k_exact && v_exact && exact_map);
        GGML_ASSERT(k_exact->type == GGML_TYPE_F16 && v_exact->type == GGML_TYPE_F16);
        GGML_ASSERT(exact_map->type == GGML_TYPE_I32 && ggml_is_contiguous(exact_map));
    }
    if (mask) {
        GGML_ASSERT(mask->type == GGML_TYPE_F16);
    }
    if (sinks) {
        GGML_ASSERT(sinks->type == GGML_TYPE_F32 && sinks->ne[0] == q->ne[2]);
    }

    int64_t ne[4] = { q->ne[0], q->ne[2], q->ne[1], q->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_f32(result, 0, scale);
    ggml_set_op_params_i32(result, 1, slice_block_off);
    ggml_set_op_params_i32(result, 2, slice_blocks);

    result->op     = GGML_OP_KV_2KB_ATTN;
    result->src[0] = q;
    result->src[1] = codes;
    result->src[2] = wk;
    result->src[3] = wv;
    result->src[4] = k_exact;
    result->src[5] = v_exact;
    result->src[6] = exact_map;
    result->src[7] = mask;
    result->src[8] = sinks;
    return result;
}

// deprecated
void ggml_flash_attn_ext_add_indexed_bias(
        struct ggml_tensor * a,
        struct ggml_tensor * bias,
        struct ggml_tensor * bias_idxs) {
    GGML_ASSERT(a->op == GGML_OP_FLASH_ATTN_EXT);
    GGML_ASSERT((bias == NULL) == (bias_idxs == NULL));
    ggml_flash_attn_ext_set_bias(a, bias, bias_idxs);
}

// ggml_flash_attn_back

struct ggml_tensor * ggml_flash_attn_ext_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * d,
        struct ggml_tensor  * mask,
        float                 scale,
        float                 max_bias,
        float                 logit_softcap) {
    // q shape [D, N, ne2, ne3]       (D=head_dim, N=seq_q, ne2=n_heads, ne3=batch)
    // k shape [D, M, kvne2, ne3]     (M=seq_kv, kvne2=n_heads_kv)
    // v shape [D, M, kvne2, ne3]     (same layout as K, NOT transposed)
    // d shape [D, ne2, N, ne3]       (permuted output gradient: [D, n_heads, seq_q, batch])

    const int64_t     D = q->ne[0];
    const int64_t     N = q->ne[1];
    const int64_t     M = k->ne[1];
    const int64_t   ne2 = q->ne[2];
    const int64_t   ne3 = q->ne[3];
    const int64_t kvne2 = k->ne[2];

    GGML_ASSERT(k->ne[0] == D);
    GGML_ASSERT(v->ne[0] == D);   // V has same layout as K (not transposed)
    GGML_ASSERT(v->ne[1] == M);
    GGML_ASSERT(d->ne[0] == D);
    GGML_ASSERT(d->ne[1] == ne2); // permuted: n_heads
    GGML_ASSERT(d->ne[2] == N);   // permuted: seq_q
    GGML_ASSERT(k->ne[2] == kvne2);
    GGML_ASSERT(k->ne[3] == ne3);
    GGML_ASSERT(v->ne[2] == kvne2);
    GGML_ASSERT(v->ne[3] == ne3);
    GGML_ASSERT(d->ne[3] == ne3);

    GGML_ASSERT(ne2 % kvne2 == 0); // GQA: n_heads divisible by n_heads_kv

    if (mask) {
        GGML_ASSERT(ggml_is_contiguous(mask));
        GGML_ASSERT(mask->ne[0] >= M);   // mask covers full KV seq
        GGML_ASSERT(mask->ne[1] >= N);   // mask covers full Q seq
    }

    if (max_bias > 0.0f) {
        GGML_ASSERT(mask);
    }

    // store gradients of q, k and v as continuous tensors concatenated in result
    const int64_t elem_q = ggml_nelements(q);
    const int64_t elem_k = ggml_nelements(k);
    const int64_t elem_v = ggml_nelements(v);

    const size_t tsize = ggml_type_size(GGML_TYPE_F32);

    const size_t offs_q = 0;
    const size_t offs_k = offs_q + GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
    const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);
    const size_t end    = offs_v + GGML_PAD(elem_v * tsize, GGML_MEM_ALIGN);

    const size_t nelements = (end + tsize - 1) / tsize;

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, nelements);

    float params[] = { scale, max_bias, logit_softcap };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_FLASH_ATTN_BACK;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = d;
    result->src[4] = mask;

    return result;
}

// ggml_ssm_conv

struct ggml_tensor * ggml_ssm_conv(
        struct ggml_context * ctx,
        struct ggml_tensor  * sx,
        struct ggml_tensor  * c) {
    GGML_ASSERT(ggml_is_3d(sx));
    GGML_ASSERT(ggml_is_matrix(c));
    GGML_ASSERT(sx->type == GGML_TYPE_F32 || sx->type == GGML_TYPE_F16 || sx->type == GGML_TYPE_BF16);

    const int64_t d_conv  = c->ne[0];
    const int64_t d_inner = c->ne[1];
    const int64_t n_t     = sx->ne[0] - d_conv + 1; // tokens per sequence
    const int64_t n_s     = sx->ne[2];

    // TODO: maybe support other strides than 1?
    GGML_ASSERT(sx->ne[0] == d_conv - 1 + n_t);
    GGML_ASSERT(sx->ne[1] == d_inner);
    GGML_ASSERT(n_t >= 0);

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, sx->type, d_inner, n_t, n_s);

    result->op     = GGML_OP_SSM_CONV;
    result->src[0] = sx;
    result->src[1] = c;

    return result;
}

// ggml_ssm_conv_back

struct ggml_tensor * ggml_ssm_conv_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * sx,
        struct ggml_tensor  * c) {
    GGML_ASSERT(ggml_is_3d(grad));  // [d_inner, n_t, n_s]
    GGML_ASSERT(ggml_is_3d(sx));    // [ncs, d_inner, n_s]
    GGML_ASSERT(ggml_is_matrix(c)); // [d_conv, d_inner]

    const int64_t d_conv  = c->ne[0];
    const int64_t d_inner = c->ne[1];
    const int64_t ncs     = sx->ne[0]; // d_conv - 1 + n_t
    const int64_t n_s     = sx->ne[2];

    GGML_ASSERT(grad->ne[0] == d_inner);
    GGML_ASSERT(sx->ne[1]   == d_inner);
    GGML_ASSERT(ncs == d_conv - 1 + grad->ne[1]);

    // Output: packed [d_sx, d_c]
    // d_sx has same shape as sx: [ncs, d_inner, n_s]
    // d_c has same shape as c:   [d_conv, d_inner]
    // total elements = ncs*d_inner*n_s + d_conv*d_inner
    const int64_t sx_elems = ncs * d_inner * n_s;
    const int64_t c_elems  = d_conv * d_inner;
    const int64_t sx_bytes = sx_elems * sizeof(float);
    const int64_t c_bytes  = c_elems  * sizeof(float);
    const int64_t total_bytes = GGML_PAD(sx_bytes, GGML_MEM_ALIGN) + c_bytes;
    const int64_t total_elems = total_bytes / sizeof(float);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, total_elems);

    result->op     = GGML_OP_SSM_CONV_BACK;
    result->src[0] = grad;
    result->src[1] = sx;
    result->src[2] = c;

    return result;
}

// ggml_ssm_scan

struct ggml_tensor * ggml_ssm_scan(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * x,
        struct ggml_tensor  * dt,
        struct ggml_tensor  * A,
        struct ggml_tensor  * B,
        struct ggml_tensor  * C,
        struct ggml_tensor  * ids,
        int64_t               K) {
    GGML_ASSERT(K >= 1);
    GGML_ASSERT(K <= INT32_MAX);
    GGML_ASSERT(ggml_is_contiguous(s));
    GGML_ASSERT(ggml_is_contiguous(dt));
    GGML_ASSERT(ggml_is_contiguous(A));
    GGML_ASSERT(x->nb[0] == ggml_type_size(x->type));
    GGML_ASSERT(B->nb[0] == ggml_type_size(B->type));
    GGML_ASSERT(C->nb[0] == ggml_type_size(C->type));
    GGML_ASSERT(x->nb[1] == x->ne[0]*x->nb[0]);
    GGML_ASSERT(B->nb[1] == B->ne[0]*B->nb[0]);
    GGML_ASSERT(C->nb[1] == C->ne[0]*C->nb[0]);
    GGML_ASSERT(ggml_are_same_shape(B, C));
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    {
        const int64_t d_state      = s->ne[0];
        const int64_t head_dim     = x->ne[0];
        const int64_t n_head       = x->ne[1];
        const int64_t n_seq_tokens = x->ne[2];
        const int64_t n_seqs       = x->ne[3];

        GGML_ASSERT(dt->ne[0] == n_head);
        GGML_ASSERT(dt->ne[1] == n_seq_tokens);
        GGML_ASSERT(dt->ne[2] == n_seqs);
        GGML_ASSERT(ggml_is_3d(dt));
        GGML_ASSERT(s->ne[1] == head_dim);
        GGML_ASSERT(s->ne[2] == n_head);
        GGML_ASSERT(B->ne[0] == d_state);
        GGML_ASSERT(B->ne[2] == n_seq_tokens);
        GGML_ASSERT(B->ne[3] == n_seqs);
        GGML_ASSERT(ids->ne[0] == n_seqs);
        GGML_ASSERT(ggml_is_vector(ids));
        GGML_ASSERT(A->ne[1] == n_head);
        GGML_ASSERT(ggml_is_matrix(A));

        if (A->ne[0] != 1) {
            // Mamba-1 has more granular decay factors
            GGML_ASSERT(A->ne[0] == d_state);
            GGML_ASSERT(K == 1);
        }
    }

    // concatenated y + ssm_states
    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ggml_nelements(x) + K*s->ne[0]*s->ne[1]*s->ne[2]*ids->ne[0]);

    result->op   = GGML_OP_SSM_SCAN;
    result->src[0] = s;
    result->src[1] = x;
    result->src[2] = dt;
    result->src[3] = A;
    result->src[4] = B;
    result->src[5] = C;
    result->src[6] = ids;

    ggml_set_op_params_i32(result, 0, (int32_t) K);

    return result;
}

// ggml_kda_step

struct ggml_tensor * ggml_kda_step(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * gk,
        struct ggml_tensor  * beta,
        float                 eps,
        float                 scale) {
    GGML_ASSERT((s->type == GGML_TYPE_F32 || s->type == GGML_TYPE_F16 || s->type == GGML_TYPE_BF16) &&
                q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 &&
                v->type == GGML_TYPE_F32 && gk->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(s) && ggml_is_contiguous(gk) && ggml_is_contiguous(beta));
    GGML_ASSERT(q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float));

    const int64_t S_v = s->ne[0];
    const int64_t S_k = s->ne[1];
    const int64_t H   = s->ne[2];
    const int64_t B   = s->ne[3];
    const int64_t T   = q->ne[2];

    GGML_ASSERT(T >= 1);
    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] > 0 && H % q->ne[1] == 0 && q->ne[2] == T && q->ne[3] == B);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == q->ne[1] && k->ne[2] == T && k->ne[3] == B);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H && v->ne[2] == T && v->ne[3] == B);
    GGML_ASSERT((gk->ne[0] == S_k || gk->ne[0] == 1) && gk->ne[1] == H && gk->ne[2] == T && gk->ne[3] == B);
    GGML_ASSERT(beta->ne[0] == H && beta->ne[1] == 1 && beta->ne[2] == T && beta->ne[3] == B);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S_v*H*T*B + S_v*S_k*H*T*B);

    float params[4] = { eps, scale, 0.0f, 0.0f }; // [2] = gate lower bound, [3] = 1 when the gate is folded in (src[6] = dt, src[7] = a)
    ggml_set_op_params(result, params, sizeof(params));
    ggml_set_op_params_i32(result, 4, 0); // flags: bit 0 = l2_clamp (max(sqrt(sum), eps) instead of sqrt(sum + eps))

    result->op     = GGML_OP_KDA_STEP;
    result->src[0] = s;
    result->src[1] = q;
    result->src[2] = k;
    result->src[3] = v;
    result->src[4] = gk;
    result->src[5] = beta;

    return result;
}

struct ggml_tensor * ggml_kda_step_last_state(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * gk,
        struct ggml_tensor  * beta,
        float                 eps,
        float                 scale) {
    GGML_ASSERT((s->type == GGML_TYPE_F32 || s->type == GGML_TYPE_F16 || s->type == GGML_TYPE_BF16) &&
                q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F32 &&
                v->type == GGML_TYPE_F32 && gk->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(s) && ggml_is_contiguous(gk) && ggml_is_contiguous(beta));
    GGML_ASSERT(q->nb[0] == sizeof(float) && k->nb[0] == sizeof(float) && v->nb[0] == sizeof(float));

    const int64_t S_v = s->ne[0];
    const int64_t S_k = s->ne[1];
    const int64_t H   = s->ne[2];
    const int64_t B   = s->ne[3];
    const int64_t T   = q->ne[2];

    GGML_ASSERT(T >= 1);
    GGML_ASSERT(q->ne[0] == S_k && q->ne[1] > 0 && H % q->ne[1] == 0 && q->ne[2] == T && q->ne[3] == B);
    GGML_ASSERT(k->ne[0] == S_k && k->ne[1] == q->ne[1] && k->ne[2] == T && k->ne[3] == B);
    GGML_ASSERT(v->ne[0] == S_v && v->ne[1] == H && v->ne[2] == T && v->ne[3] == B);
    GGML_ASSERT((gk->ne[0] == S_k || gk->ne[0] == 1) && gk->ne[1] == H && gk->ne[2] == T && gk->ne[3] == B);
    GGML_ASSERT(beta->ne[0] == H && beta->ne[1] == 1 && beta->ne[2] == T && beta->ne[3] == B);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, S_v*H*T*B + S_v*S_k*H*B);

    float params[4] = { eps, scale, 0.0f, 0.0f };
    ggml_set_op_params(result, params, sizeof(params));
    ggml_set_op_params_i32(result, 4, 2); // bit 1 = last_state_only

    result->op     = GGML_OP_KDA_STEP;
    result->src[0] = s;
    result->src[1] = q;
    result->src[2] = k;
    result->src[3] = v;
    result->src[4] = gk;
    result->src[5] = beta;

    return result;
}

struct ggml_tensor * ggml_kda_step_gated(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * gk_raw,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * dt,
        struct ggml_tensor  * a,
        float                 eps,
        float                 scale,
        float                 lower_bound) {
    GGML_ASSERT(dt->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && ggml_is_contiguous(dt) && ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(dt) == gk_raw->ne[0]*gk_raw->ne[1] && ggml_nelements(a) == gk_raw->ne[1]);

    struct ggml_tensor * result = ggml_kda_step(ctx, s, q, k, v, gk_raw, beta, eps, scale);
    ggml_set_op_params_f32(result, 2, lower_bound);
    ggml_set_op_params_f32(result, 3, 1.0f);
    result->src[6] = dt;
    result->src[7] = a;

    return result;
}

struct ggml_tensor * ggml_kda_step_gated_last_state(
        struct ggml_context * ctx,
        struct ggml_tensor  * s,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * gk_raw,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * dt,
        struct ggml_tensor  * a,
        float                 eps,
        float                 scale,
        float                 lower_bound) {
    GGML_ASSERT(dt->type == GGML_TYPE_F32 && a->type == GGML_TYPE_F32 && ggml_is_contiguous(dt) && ggml_is_contiguous(a));
    GGML_ASSERT(ggml_nelements(dt) == gk_raw->ne[0]*gk_raw->ne[1] && ggml_nelements(a) == gk_raw->ne[1]);

    struct ggml_tensor * result = ggml_kda_step_last_state(ctx, s, q, k, v, gk_raw, beta, eps, scale);
    ggml_set_op_params_f32(result, 2, lower_bound);
    ggml_set_op_params_f32(result, 3, 1.0f);
    result->src[6] = dt;
    result->src[7] = a;

    return result;
}

// ggml_kda_conv

struct ggml_tensor * ggml_kda_conv(
        struct ggml_context * ctx,
        struct ggml_tensor  * state,
        struct ggml_tensor  * xq,
        struct ggml_tensor  * xk,
        struct ggml_tensor  * xv,
        struct ggml_tensor  * wq,
        struct ggml_tensor  * wk,
        struct ggml_tensor  * wv,
        int                   n_snap) {
    struct ggml_tensor * xs[3] = { xq, xk, xv };
    struct ggml_tensor * ws[3] = { wq, wk, wv };
    GGML_ASSERT(state->type == GGML_TYPE_F32 && ggml_is_contiguous(state));

    const int64_t d_conv  = wq->ne[0];
    const int64_t d_inner = wq->ne[1];
    const int64_t n_seqs  = state->ne[1];
    const int64_t n_tok   = xq->ne[1];
    GGML_ASSERT(d_conv >= 2);
    GGML_ASSERT(state->ne[0] == 3*(d_conv - 1)*d_inner);
    GGML_ASSERT(n_tok % n_seqs == 0);
    GGML_ASSERT(n_snap >= 0 && (n_snap == 0 || (n_seqs == 1 && n_snap < n_tok)));
    for (int i = 0; i < 3; ++i) {
        GGML_ASSERT(xs[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(xs[i]) && xs[i]->ne[0] == d_inner && xs[i]->ne[1] == n_tok);
        GGML_ASSERT(ws[i]->type == GGML_TYPE_F32 && ggml_is_contiguous(ws[i]) && ws[i]->ne[0] == d_conv && ws[i]->ne[1] == d_inner);
    }

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3*d_inner*n_tok + state->ne[0]*n_seqs + (int64_t) n_snap*state->ne[0]);

    ggml_set_op_params_i32(result, 0, n_snap);
    ggml_set_op_params_i32(result, 1, 0);

    result->op     = GGML_OP_KDA_CONV;
    result->src[0] = state;
    result->src[1] = xq;
    result->src[2] = xk;
    result->src[3] = xv;
    result->src[4] = wq;
    result->src[5] = wk;
    result->src[6] = wv;

    return result;
}

struct ggml_tensor * ggml_kda_conv_1(
        struct ggml_context * ctx,
        struct ggml_tensor  * state,
        struct ggml_tensor  * x,
        struct ggml_tensor  * w,
        int                   n_snap) {
    GGML_ASSERT(state->type == GGML_TYPE_F32 && state->nb[0] == sizeof(float) && state->nb[1] % sizeof(float) == 0);
    GGML_ASSERT(state->ne[2] == 1 && state->ne[3] == 1);

    const int64_t d_conv  = w->ne[0];
    const int64_t d_inner = w->ne[1];
    const int64_t n_seqs  = state->ne[1];
    const int64_t n_tok   = x->ne[1];
    GGML_ASSERT(d_conv >= 2);
    GGML_ASSERT(state->ne[0] == (d_conv - 1)*d_inner);
    GGML_ASSERT(n_tok % n_seqs == 0);
    GGML_ASSERT(n_snap >= 0 && (n_snap == 0 || (n_seqs == 1 && n_snap < n_tok)));
    GGML_ASSERT(x->type == GGML_TYPE_F32 && ggml_is_contiguous(x) && x->ne[0] == d_inner && x->ne[1] == n_tok);
    GGML_ASSERT(w->type == GGML_TYPE_F32 && ggml_is_contiguous(w) && w->ne[0] == d_conv && w->ne[1] == d_inner);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d_inner*n_tok + state->ne[0]*n_seqs + (int64_t) n_snap*state->ne[0]);

    ggml_set_op_params_i32(result, 0, n_snap);
    ggml_set_op_params_i32(result, 1, 1);

    result->op     = GGML_OP_KDA_CONV;
    result->src[0] = state;
    result->src[1] = x;
    result->src[2] = x;
    result->src[3] = x;
    result->src[4] = w;
    result->src[5] = w;
    result->src[6] = w;

    return result;
}

// ggml_win_part

struct ggml_tensor * ggml_win_part(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   w) {
    GGML_ASSERT(a->ne[3] == 1);
    GGML_ASSERT(a->type  == GGML_TYPE_F32);

    // padding
    const int px = (w - a->ne[1]%w)%w;
    const int py = (w - a->ne[2]%w)%w;

    const int npx = (px + a->ne[1])/w;
    const int npy = (py + a->ne[2])/w;
    const int np  = npx*npy;

    const int64_t ne[4] = { a->ne[0], w, w, np, };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    int32_t params[] = { npx, npy, w };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_WIN_PART;
    result->src[0] = a;

    return result;
}

// ggml_win_unpart

struct ggml_tensor * ggml_win_unpart(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   w0,
        int                   h0,
        int                   w) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);

    const int64_t ne[4] = { a->ne[0], w0, h0, 1, };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 3, ne);

    int32_t params[] = { w };
    ggml_set_op_params(result, params, sizeof(params));

    result->op     = GGML_OP_WIN_UNPART;
    result->src[0] = a;

    return result;
}

// ggml_get_rel_pos

struct ggml_tensor * ggml_get_rel_pos(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int                   qh,
        int                   kh) {
    GGML_ASSERT(qh == kh);
    GGML_ASSERT(2*MAX(qh, kh) - 1 == a->ne[1]);

    const int64_t ne[4] = { a->ne[0], kh, qh, 1, };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F16, 3, ne);

    result->op     = GGML_OP_GET_REL_POS;
    result->src[0] = a;

    return result;
}

// ggml_add_rel_pos

static struct ggml_tensor * ggml_add_rel_pos_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * pw,
        struct ggml_tensor  * ph,
        bool                  inplace) {
    GGML_ASSERT(ggml_are_same_shape(pw, ph));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(pw));
    GGML_ASSERT(ggml_is_contiguous(ph));
    GGML_ASSERT(ph->type == GGML_TYPE_F32);
    GGML_ASSERT(pw->type == GGML_TYPE_F32);
    GGML_ASSERT(pw->ne[3] == a->ne[2]);
    GGML_ASSERT(pw->ne[0]*pw->ne[0] == a->ne[0]);
    GGML_ASSERT(pw->ne[1]*pw->ne[2] == a->ne[1]);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);
    ggml_set_op_params_i32(result, 0, inplace ? 1 : 0);

    result->op     = GGML_OP_ADD_REL_POS;
    result->src[0] = a;
    result->src[1] = pw;
    result->src[2] = ph;

    return result;
}

struct ggml_tensor * ggml_add_rel_pos(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * pw,
        struct ggml_tensor  * ph) {
    return ggml_add_rel_pos_impl(ctx, a, pw, ph, false);
}

struct ggml_tensor * ggml_add_rel_pos_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * pw,
        struct ggml_tensor  * ph) {
    return ggml_add_rel_pos_impl(ctx, a, pw, ph, true);
}

// ggml_rwkv_wkv6

struct ggml_tensor * ggml_rwkv_wkv6(
        struct ggml_context * ctx,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * r,
        struct ggml_tensor  * tf,
        struct ggml_tensor  * td,
        struct ggml_tensor  * state) {
    GGML_ASSERT(ggml_is_contiguous(k));
    GGML_ASSERT(ggml_is_contiguous(v));
    GGML_ASSERT(ggml_is_contiguous(r));
    GGML_ASSERT(ggml_is_contiguous(tf));
    GGML_ASSERT(ggml_is_contiguous(td));
    GGML_ASSERT(ggml_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        GGML_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        GGML_ASSERT(r->ne[0] == S && r->ne[1] == H && r->ne[2] == n_tokens);
        GGML_ASSERT(td->ne[0] == S && td->ne[1] == H && td->ne[2] == n_tokens);
        GGML_ASSERT(ggml_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_RWKV_WKV6;
    result->src[0] = k;
    result->src[1] = v;
    result->src[2] = r;
    result->src[3] = tf;
    result->src[4] = td;
    result->src[5] = state;

    return result;
}

// ggml_gated_linear_attn

struct ggml_tensor * ggml_gated_linear_attn(
        struct ggml_context * ctx,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * q,
        struct ggml_tensor  * g,
        struct ggml_tensor  * state,
        float scale) {
    GGML_ASSERT(ggml_is_contiguous(k));
    GGML_ASSERT(ggml_is_contiguous(v));
    GGML_ASSERT(ggml_is_contiguous(q));
    GGML_ASSERT(ggml_is_contiguous(g));
    GGML_ASSERT(ggml_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        GGML_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        GGML_ASSERT(q->ne[0] == S && q->ne[1] == H && q->ne[2] == n_tokens);
        GGML_ASSERT(g->ne[0] == S && g->ne[1] == H && g->ne[2] == n_tokens);
        GGML_ASSERT(ggml_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_f32(result, 0, scale);

    result->op     = GGML_OP_GATED_LINEAR_ATTN;
    result->src[0] = k;
    result->src[1] = v;
    result->src[2] = q;
    result->src[3] = g;
    result->src[4] = state;

    return result;
}

// ggml_rwkv_wkv7

struct ggml_tensor * ggml_rwkv_wkv7(
        struct ggml_context * ctx,
        struct ggml_tensor  * r,
        struct ggml_tensor  * w,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * state) {
    GGML_ASSERT(ggml_is_contiguous(r));
    GGML_ASSERT(ggml_is_contiguous(w));
    GGML_ASSERT(ggml_is_contiguous(k));
    GGML_ASSERT(ggml_is_contiguous(v));
    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(b));
    GGML_ASSERT(ggml_is_contiguous(state));

    const int64_t S = k->ne[0];
    const int64_t H = k->ne[1];
    const int64_t n_tokens = k->ne[2];
    const int64_t n_seqs = state->ne[1];
    {
        GGML_ASSERT(w->ne[0] == S && w->ne[1] == H && w->ne[2] == n_tokens);
        GGML_ASSERT(k->ne[0] == S && k->ne[1] == H && k->ne[2] == n_tokens);
        GGML_ASSERT(v->ne[0] == S && v->ne[1] == H && v->ne[2] == n_tokens);
        GGML_ASSERT(a->ne[0] == S && a->ne[1] == H && a->ne[2] == n_tokens);
        GGML_ASSERT(b->ne[0] == S && b->ne[1] == H && b->ne[2] == n_tokens);
        GGML_ASSERT(ggml_nelements(state) == S * S * H * n_seqs);
    }

    // concat output and new_state
    const int64_t ne[4] = { S * H, n_tokens + S * n_seqs, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op     = GGML_OP_RWKV_WKV7;
    result->src[0] = r;
    result->src[1] = w;
    result->src[2] = k;
    result->src[3] = v;
    result->src[4] = a;
    result->src[5] = b;
    result->src[6] = state;

    return result;
}

// ggml_unary

static struct ggml_tensor * ggml_unary_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_unary_op    op,
        bool                  inplace) {
    // Unary compute kernels require contiguous rows (ggml_vec_*_f32).
    // Auto-insert ggml_cont when needed (e.g. backward pass intermediate tensors).
    if (!ggml_is_contiguous_rows(a)) {
        GGML_ASSERT(!inplace && "cannot apply unary op inplace on non-row-contiguous tensor");
        a = ggml_cont(ctx, a);
    }

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    ggml_set_op_params_i32(result, 0, (int32_t) op);

    result->op     = GGML_OP_UNARY;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_unary(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_unary_op    op) {
    return ggml_unary_impl(ctx, a, op, false);
}

struct ggml_tensor * ggml_unary_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        enum ggml_unary_op    op) {
    return ggml_unary_impl(ctx, a, op, true);
}

// ggml_map_custom1

static struct ggml_tensor * ggml_map_custom1_impl(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        const  ggml_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    GGML_ASSERT(n_tasks == GGML_N_TASKS_MAX || n_tasks > 0);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    struct ggml_map_custom1_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op     = GGML_OP_MAP_CUSTOM1;
    result->src[0] = a;

    return result;
}

struct ggml_tensor * ggml_map_custom1(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        const  ggml_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom1_impl(ctx, a, fun, n_tasks, userdata, false);
}

struct ggml_tensor * ggml_map_custom1_inplace(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        const  ggml_custom1_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom1_impl(ctx, a, fun, n_tasks, userdata, true);
}

// ggml_map_custom2

static struct ggml_tensor * ggml_map_custom2_impl(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        const  ggml_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    GGML_ASSERT(n_tasks == GGML_N_TASKS_MAX || n_tasks > 0);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    struct ggml_map_custom2_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op     = GGML_OP_MAP_CUSTOM2;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

struct ggml_tensor * ggml_map_custom2(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        const  ggml_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom2_impl(ctx, a, b, fun, n_tasks, userdata, false);
}

struct ggml_tensor * ggml_map_custom2_inplace(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        const  ggml_custom2_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom2_impl(ctx, a, b, fun, n_tasks, userdata, true);
}

// ggml_map_custom3

static struct ggml_tensor * ggml_map_custom3_impl(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        struct ggml_tensor       * c,
        const  ggml_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata,
        bool                       inplace) {
    GGML_ASSERT(n_tasks == GGML_N_TASKS_MAX || n_tasks > 0);

    struct ggml_tensor * result = inplace ? ggml_view_tensor(ctx, a) : ggml_dup_tensor(ctx, a);

    struct ggml_map_custom3_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op     = GGML_OP_MAP_CUSTOM3;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

struct ggml_tensor * ggml_map_custom3(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        struct ggml_tensor       * c,
        const  ggml_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom3_impl(ctx, a, b, c, fun, n_tasks, userdata, false);
}

struct ggml_tensor * ggml_map_custom3_inplace(
        struct ggml_context      * ctx,
        struct ggml_tensor       * a,
        struct ggml_tensor       * b,
        struct ggml_tensor       * c,
        const  ggml_custom3_op_t   fun,
        int                        n_tasks,
        void                     * userdata) {
    return ggml_map_custom3_impl(ctx, a, b, c, fun, n_tasks, userdata, true);
}

// the params of an internal op follow the custom op params
static_assert(sizeof(struct ggml_custom_op_params) <= GGML_INTERNAL_OP_PARAMS*sizeof(int32_t), "GGML_INTERNAL_OP_PARAMS is too small");

struct ggml_tensor * ggml_custom_4d(
        struct ggml_context * ctx,
        enum ggml_type        type,
        int64_t               ne0,
        int64_t               ne1,
        int64_t               ne2,
        int64_t               ne3,
        struct ggml_tensor ** args,
        int                   n_args,
        ggml_custom_op_t      fun,
        int                   n_tasks,
        void                * userdata) {

    GGML_ASSERT(n_args < GGML_MAX_SRC);
    GGML_ASSERT(fun != NULL || userdata != NULL); // an internal op needs its id

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, type, ne0, ne1, ne2, ne3);

    struct ggml_custom_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op = GGML_OP_CUSTOM;
    for (int i = 0; i < n_args; i++) {
        result->src[i] = args[i];
    }

    return result;
}

// ---- backward registry of custom ops ----------------------------------------------------------------------------------------------------
// fixed table, written under the critical section (registration happens at start-up of a component, lookups happen while a backward graph is built)
#define GGML_CUSTOM_BACKWARD_MAX 32
static struct { ggml_custom_op_t fun; ggml_custom_backward_t bwd; } g_custom_backward[GGML_CUSTOM_BACKWARD_MAX];

void ggml_custom_op_register_backward(ggml_custom_op_t fun, ggml_custom_backward_t bwd) {
    GGML_ASSERT(fun && bwd);
    ggml_critical_section_start();
    int i = 0;
    for (; i < GGML_CUSTOM_BACKWARD_MAX && g_custom_backward[i].fun; ++i) {
        if (g_custom_backward[i].fun == fun) {
            GGML_ASSERT(g_custom_backward[i].bwd == bwd && "a different backward is already registered for this custom op");
            ggml_critical_section_end();
            return;
        }
    }
    GGML_ASSERT(i < GGML_CUSTOM_BACKWARD_MAX && "too many custom op backward registrations");
    g_custom_backward[i].fun = fun;
    g_custom_backward[i].bwd = bwd;
    ggml_critical_section_end();
}

static ggml_custom_backward_t ggml_custom_op_backward_of(const struct ggml_tensor * node) {
    struct ggml_custom_op_params params;
    memcpy(&params, node->op_params, sizeof(params));
    ggml_custom_backward_t res = NULL;
    ggml_critical_section_start();
    for (int i = 0; i < GGML_CUSTOM_BACKWARD_MAX && g_custom_backward[i].fun; ++i) {
        if (g_custom_backward[i].fun == params.fun) {
            res = g_custom_backward[i].bwd;
            break;
        }
    }
    ggml_critical_section_end();
    return res;
}

struct ggml_tensor * ggml_custom_inplace(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor ** args,
        int                   n_args,
        ggml_custom_op_t      fun,
        int                   n_tasks,
        void                * userdata) {

    GGML_ASSERT(n_args < GGML_MAX_SRC - 1);
    GGML_ASSERT(fun != NULL || userdata != NULL); // an internal op needs its id

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    struct ggml_custom_op_params params = {
        /*.fun      =*/ fun,
        /*.n_tasks  =*/ n_tasks,
        /*.userdata =*/ userdata
    };
    ggml_set_op_params(result, &params, sizeof(params));

    result->op = GGML_OP_CUSTOM;
    result->src[0] = a;
    for (int i = 0; i < n_args; i++) {
        result->src[i + 1] = args[i];
    }

    return result;
}

// ggml_sleep

// the result aliases a, the op only delays and never touches the data
struct ggml_tensor * ggml_sleep(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        int32_t               us) {
    GGML_ASSERT(us >= 0);

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);
    ggml_format_name(result, "%s (sleep)", a->name);

    ggml_set_op_params_i32(result, 0, us);

    result->op     = GGML_OP_SLEEP;
    result->src[0] = a;

    return result;
}

// ggml_cross_entropy_loss

struct ggml_tensor * ggml_cross_entropy_loss(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b) {
    GGML_ASSERT(ggml_are_same_shape(a, b));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, a->type, 1);

    result->op     = GGML_OP_CROSS_ENTROPY_LOSS;
    result->src[0] = a;
    result->src[1] = b;

    return result;
}

// ggml_cross_entropy_loss_back

struct ggml_tensor * ggml_cross_entropy_loss_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        struct ggml_tensor  * c) {
    GGML_ASSERT(ggml_is_scalar(a));
    GGML_ASSERT(ggml_are_same_shape(b, c));

    struct ggml_tensor * result = ggml_dup_tensor(ctx, b);

    result->op     = GGML_OP_CROSS_ENTROPY_LOSS_BACK;
    result->src[0] = a;
    result->src[1] = b;
    result->src[2] = c;

    return result;
}

struct ggml_tensor * ggml_topk_tail_kl(
        struct ggml_context * ctx,
        struct ggml_tensor  * logits,
        struct ggml_tensor  * topk_idx,
        struct ggml_tensor  * topk_logp_t) {
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(topk_idx->type == GGML_TYPE_I32);
    GGML_ASSERT(topk_logp_t->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(topk_idx, topk_logp_t));
    GGML_ASSERT(logits->ne[1] == topk_idx->ne[1] && logits->ne[2] == 1 && logits->ne[3] == 1);
    GGML_ASSERT(topk_idx->ne[2] == 1 && topk_idx->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    result->op     = GGML_OP_TOPK_TAIL_KL;
    result->src[0] = logits;
    result->src[1] = topk_idx;
    result->src[2] = topk_logp_t;
    return result;
}

struct ggml_tensor * ggml_topk_tail_kl_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * logits,
        struct ggml_tensor  * topk_idx,
        struct ggml_tensor  * topk_logp_t) {
    GGML_ASSERT(ggml_is_scalar(grad) && grad->type == GGML_TYPE_F32);
    GGML_ASSERT(logits->type == GGML_TYPE_F32);
    GGML_ASSERT(topk_idx->type == GGML_TYPE_I32);
    GGML_ASSERT(topk_logp_t->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_are_same_shape(topk_idx, topk_logp_t));
    GGML_ASSERT(logits->ne[1] == topk_idx->ne[1]);

    struct ggml_tensor * result = ggml_dup_tensor(ctx, logits);
    result->op     = GGML_OP_TOPK_TAIL_KL_BACK;
    result->src[0] = grad;
    result->src[1] = logits;
    result->src[2] = topk_idx;
    result->src[3] = topk_logp_t;
    return result;
}

// ggml_cross_entropy_loss_chunked

struct ggml_tensor * ggml_cross_entropy_loss_chunked(
        struct ggml_context * ctx,
        struct ggml_tensor  * hidden_states,
        struct ggml_tensor  * lm_head_weight,
        struct ggml_tensor  * labels,
        int32_t               chunk_size) {
    // hidden_states: [hidden_dim, seq_len]
    // lm_head_weight: [hidden_dim, vocab_size]
    // labels: [seq_len] int32 sparse labels
    GGML_ASSERT(hidden_states->ne[0] == lm_head_weight->ne[0]); // hidden_dim must match
    GGML_ASSERT(labels->type == GGML_TYPE_I32);
    GGML_ASSERT(labels->ne[0] == hidden_states->ne[1]); // seq_len must match
    GGML_ASSERT(chunk_size > 0);

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    result->op     = GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED;
    result->src[0] = hidden_states;
    result->src[1] = lm_head_weight;
    result->src[2] = labels;

    int32_t params[2] = { chunk_size, 0 };
    memcpy(result->op_params, params, sizeof(params));

    return result;
}

// ggml_cross_entropy_loss_chunked_back

struct ggml_tensor * ggml_cross_entropy_loss_chunked_back(
        struct ggml_context * ctx,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * hidden_states,
        struct ggml_tensor  * lm_head_weight,
        struct ggml_tensor  * labels,
        int32_t               chunk_size,
        int32_t               grad_target) {
    GGML_ASSERT(ggml_is_scalar(grad));
    GGML_ASSERT(hidden_states->ne[0] == lm_head_weight->ne[0]);
    GGML_ASSERT(labels->type == GGML_TYPE_I32);
    GGML_ASSERT(chunk_size > 0);
    GGML_ASSERT(grad_target == 0 || grad_target == 1);

    struct ggml_tensor * result;
    if (grad_target == 0) {
        // d_hidden_states: same shape as hidden_states [hidden_dim, seq_len]
        result = ggml_dup_tensor(ctx, hidden_states);
    } else {
        // d_lm_head_weight: same shape as lm_head_weight [hidden_dim, vocab_size]
        result = ggml_dup_tensor(ctx, lm_head_weight);
    }

    result->op     = GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK;
    result->src[0] = grad;
    result->src[1] = hidden_states;
    result->src[2] = lm_head_weight;
    result->src[3] = labels;

    int32_t params[2] = { chunk_size, grad_target };
    memcpy(result->op_params, params, sizeof(params));

    return result;
}

// opt_step_adamw

struct ggml_tensor * ggml_opt_step_adamw(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * m,
        struct ggml_tensor  * v,
        struct ggml_tensor  * adamw_params) {
    GGML_ASSERT(a->flags & GGML_TENSOR_FLAG_PARAM);
    GGML_ASSERT(ggml_are_same_shape(a, grad));
    GGML_ASSERT(ggml_are_same_shape(a, m));
    GGML_ASSERT(ggml_are_same_shape(a, v));
    GGML_ASSERT(adamw_params->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(adamw_params) == 7);

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    result->op     = GGML_OP_OPT_STEP_ADAMW;
    result->src[0] = a;
    result->src[1] = grad;
    result->src[2] = m;
    result->src[3] = v;
    result->src[4] = adamw_params;

    return result;
}

// opt_step_ex

int ggml_opt_step_ex_state_layout(int rule, const int64_t ne[4], int block, enum ggml_type types[4], int64_t n[4]) {
    const int64_t numel = ne[0]*ne[1]*ne[2]*ne[3];
    const int64_t R = ne[1], C = ne[0], L = ne[2]*ne[3];
    for (int i = 0; i < 4; ++i) { types[i] = GGML_TYPE_F32; n[i] = 0; }
    switch (rule) {
        case GGML_OPT_STEP_RULE_ADAMW:     n[0] = numel; n[1] = numel; return 2;
        case GGML_OPT_STEP_RULE_SGDM:
        case GGML_OPT_STEP_RULE_LION:      n[0] = numel; return 1;
        case GGML_OPT_STEP_RULE_ADAFACTOR: n[0] = L*R; n[1] = L*C; n[2] = L*(R + 2); return 3;
        case GGML_OPT_STEP_RULE_MEQMUON:   n[0] = numel; return 1;
        case GGML_OPT_STEP_RULE_NORMUON:   n[0] = numel; n[1] = L*R; return 2;
        case GGML_OPT_STEP_RULE_RESQADAM: {
            const int64_t r = ggml_opt_resqadam_eff_rank(R, C, block);
            types[0] = GGML_TYPE_BF16; n[0] = numel;      // dense momentum M_t in BF16 (2 B/param)
            n[1] = L*R*r;                                 // left singular basis U_t [L, R, r]
            n[2] = L*C*r;                                 // right singular basis V_t [L, C, r]
            n[3] = 2*L*r*r;                               // projected Adam moments [m_sub, v_sub]
            return 4;
        }
        case GGML_OPT_STEP_RULE_ADAMW8BIT: {
            const int64_t nb = (numel + block - 1)/block;
            types[0] = GGML_TYPE_I8; n[0] = nb*block;
            n[1] = nb;
            types[2] = GGML_TYPE_I8; n[2] = nb*block;   // holds uint8 codes
            n[3] = nb;
            return 4;
        }
        case GGML_OPT_STEP_RULE_ADAMW4BIT: {
            const int64_t nb = (numel + block - 1)/block;
            types[0] = GGML_TYPE_I8; n[0] = (nb*block)/2; // packed 4-bit NF4 codes (2 per byte)
            n[1] = nb;
            types[2] = GGML_TYPE_I8; n[2] = (nb*block)/2; // packed 4-bit ZIP-SR v codes (2 per byte)
            n[3] = nb;
            return 4;
        }
        case GGML_OPT_STEP_RULE_LION8BIT: {
            const int64_t nb = (numel + block - 1)/block;
            types[0] = GGML_TYPE_I8; n[0] = nb*block;
            n[1] = nb;
            return 2;
        }
        case GGML_OPT_STEP_RULE_LION4BIT: {
            const int64_t nb = (numel + block - 1)/block;
            types[0] = GGML_TYPE_I8; n[0] = (nb*block)/2; // packed 4-bit NF4 codes (2 per byte)
            n[1] = nb;
            return 2;
        }
        case GGML_OPT_STEP_RULE_ADOPT:
            n[0] = numel; n[1] = numel; return 2;
        case GGML_OPT_STEP_RULE_APOLLO: {
            const int64_t r = ggml_opt_apollo_eff_rank(R, C, block);
            n[0] = L*r*C; n[1] = L*r*C;
            return 2;
        }
        case GGML_OPT_STEP_RULE_DION:
        case GGML_OPT_STEP_RULE_DION3: {
            const int64_t r = ggml_opt_dion_eff_rank(R, C, block);
            n[0] = numel; n[1] = L*C*r;
            return 2;
        }
        case GGML_OPT_STEP_RULE_MARS_M:
            n[0] = numel; n[1] = numel; n[2] = numel;
            return 3;
        case GGML_OPT_STEP_RULE_SCHEDULE_FREE:
            n[0] = numel; n[1] = numel;
            return 2;
    }
    return 0;
}

struct ggml_tensor * ggml_opt_step_ex(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * pars,
        struct ggml_tensor  * master,
        struct ggml_tensor  * state0,
        struct ggml_tensor  * state1,
        struct ggml_tensor  * state2,
        struct ggml_tensor  * state3,
        int                   rule,
        int                   round,
        uint32_t              seed,
        uint32_t              salt,
        int64_t               elem_offset,
        int                   block) {
    GGML_ASSERT(a->flags & GGML_TENSOR_FLAG_PARAM);
    GGML_ASSERT(a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_BF16 || a->type == GGML_TYPE_F16);
    GGML_ASSERT(grad->type == GGML_TYPE_F32 && ggml_are_same_shape(a, grad));
    GGML_ASSERT(pars->type == GGML_TYPE_F32 && ggml_nelements(pars) == GGML_OPT_STEP_N_PARS);
    GGML_ASSERT(!master || (master->type == GGML_TYPE_F32 && ggml_are_same_shape(a, master)));
    GGML_ASSERT(block > 0 && block <= 1024);

    enum ggml_type types[4]; int64_t n[4];
    const int ns = ggml_opt_step_ex_state_layout(rule, a->ne, block, types, n);
    GGML_ASSERT(ns > 0);
    struct ggml_tensor * st[4] = { state0, state1, state2, state3 };
    for (int i = 0; i < ns; ++i) {
        GGML_ASSERT(st[i] && st[i]->type == types[i] && ggml_nelements(st[i]) == n[i] && "ggml_opt_step_ex: state tensor does not fit the rule");
    }

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);
    result->op = GGML_OP_OPT_STEP_EX;
    int32_t op[8] = { rule, round, (int32_t) seed, (int32_t) salt, (int32_t) (uint32_t) (uint64_t) elem_offset, (int32_t) (uint32_t) ((uint64_t) elem_offset >> 32), block, master ? 1 : 0 };
    memcpy(result->op_params, op, sizeof(op));
    result->src[0] = a;
    result->src[1] = grad;
    result->src[2] = pars;
    result->src[3] = master;
    for (int i = 0; i < 4; ++i) {
        result->src[4 + i] = i < ns ? st[i] : NULL;
    }
    return result;
}

// opt_step_sgd

struct ggml_tensor * ggml_opt_step_sgd(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * grad,
        struct ggml_tensor  * params) {
    GGML_ASSERT(a->flags & GGML_TENSOR_FLAG_PARAM);
    GGML_ASSERT(ggml_are_same_shape(a, grad));
    GGML_ASSERT(params->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(params) == 2);

    struct ggml_tensor * result = ggml_view_tensor(ctx, a);

    result->op     = GGML_OP_OPT_STEP_SGD;
    result->src[0] = a;
    result->src[1] = grad;
    result->src[2] = params;

    return result;
}

// solve_tri

struct ggml_tensor * ggml_solve_tri(
        struct ggml_context * ctx,
        struct ggml_tensor  * a,
        struct ggml_tensor  * b,
        bool                  left,
        bool                  lower,
        bool                  uni) {
    GGML_ASSERT(a->type == GGML_TYPE_F32);
    GGML_ASSERT(b->type == GGML_TYPE_F32);

    // A must be square and lower diagonal
    GGML_ASSERT(a->ne[0] == a->ne[1]);
    // B must have same outer dimension as A
    GGML_ASSERT(a->ne[1] == b->ne[1]);

    // batch dimensions must be equal
    GGML_ASSERT(a->ne[2] == b->ne[2]);
    GGML_ASSERT(a->ne[3] == b->ne[3]);

    GGML_ASSERT(ggml_is_contiguous(a));
    GGML_ASSERT(ggml_is_contiguous(b));

    GGML_ASSERT(left && !uni); // TODO: support right-side and unit-diagonal variants

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, b->ne[0], b->ne[1], b->ne[2], b->ne[3]);

    result->op     = GGML_OP_SOLVE_TRI;
    result->src[0] = a;
    result->src[1] = b;

    // store flags in op_params
    int32_t params_i32[1] = { (int32_t)lower };
    memcpy(result->op_params, params_i32, sizeof(params_i32));

    return result;
}

// ggml_gated_delta_net

static struct ggml_tensor * ggml_gated_delta_net_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * g,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * state,
        struct ggml_tensor  * pend_k,
        struct ggml_tensor  * pend_v,
        struct ggml_tensor  * pend_gb,
        struct ggml_tensor  * n_rep,
        int64_t               K,
        bool                  keep) {
    GGML_ASSERT(ggml_is_contiguous_rows(q));
    GGML_ASSERT(ggml_is_contiguous_rows(k));
    GGML_ASSERT(ggml_is_contiguous_rows(v));
    GGML_ASSERT(ggml_is_contiguous(g));
    GGML_ASSERT(ggml_is_contiguous(beta));
    GGML_ASSERT(ggml_is_contiguous(state));

    GGML_ASSERT(q->type == GGML_TYPE_F32 || q->type == GGML_TYPE_BF16);
    GGML_ASSERT(k->type == q->type);
    GGML_ASSERT(v->type == q->type);
    GGML_ASSERT(g->type == GGML_TYPE_F32);
    GGML_ASSERT(beta->type == GGML_TYPE_F32);
    GGML_ASSERT(state->type == GGML_TYPE_F32);

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];

    // gate: scalar [1, H, T, B] or vector [S_v, H, T, B] (KDA)
    GGML_ASSERT(g->ne[0] == 1 || g->ne[0] == S_v);
    GGML_ASSERT(beta->ne[0] == 1);

    // state holds the initial state s0 only: [S_v, S_v, H, n_seqs]. K (snapshot slot count) is an op param.
    GGML_ASSERT(state->ne[0] == S_v);
    GGML_ASSERT(state->ne[1] == S_v);
    GGML_ASSERT(state->ne[2] == H);
    GGML_ASSERT(state->ne[3] == n_seqs);
    GGML_ASSERT(K >= 1);
    const int64_t state_rows = K * S_v * n_seqs;
    const int64_t ne[4] = { S_v * H, n_tokens * n_seqs + state_rows, 1, 1 };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    ggml_set_op_params_i32(result, 0, (int32_t) K);

    result->op     = GGML_OP_GATED_DELTA_NET;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = v;
    result->src[3] = g;
    result->src[4] = beta;
    result->src[5] = state;

    const bool replay = pend_k != NULL;
    GGML_ASSERT((pend_v != NULL) == replay && (pend_gb != NULL) == replay && (n_rep != NULL) == replay);
    GGML_ASSERT(replay || !keep);
    if (replay) {
        const int64_t n_pend = pend_k->ne[2];

        GGML_ASSERT(K == 1);
        GGML_ASSERT(pend_k->type == GGML_TYPE_F32 && pend_v->type == GGML_TYPE_F32 && pend_gb->type == GGML_TYPE_F32);
        GGML_ASSERT(n_rep->type == GGML_TYPE_I32);
        GGML_ASSERT(pend_k->nb[0] == sizeof(float) && pend_v->nb[0] == sizeof(float) && pend_gb->nb[0] == sizeof(float));
        GGML_ASSERT(pend_k->ne[0]  == k->ne[0] && pend_k->ne[1]  == k->ne[1] && pend_k->ne[3]  == n_seqs);
        GGML_ASSERT(pend_v->ne[0]  == S_v      && pend_v->ne[1]  == H        && pend_v->ne[2]  == n_pend   && pend_v->ne[3]  == n_seqs);
        GGML_ASSERT(pend_gb->ne[0] == g->ne[0] && pend_gb->ne[1] == H        && pend_gb->ne[2] == 2*n_pend && pend_gb->ne[3] == n_seqs);
        GGML_ASSERT(ggml_is_contiguous(n_rep) && ggml_nelements(n_rep) == n_seqs);

        ggml_set_op_params_i32(result, 1, (int32_t) n_pend);
        ggml_set_op_params_i32(result, 2, keep ? 1 : 0);

        result->src[6] = pend_k;
        result->src[7] = pend_v;
        result->src[8] = pend_gb;
        result->src[9] = n_rep;
    }

    return result;
}

struct ggml_tensor * ggml_gated_delta_net_ext(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * g,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * state,
        struct ggml_tensor  * pend_k,
        struct ggml_tensor  * pend_v,
        struct ggml_tensor  * pend_gb,
        struct ggml_tensor  * n_rep,
        bool                  keep) {
    return ggml_gated_delta_net_impl(ctx, q, k, v, g, beta, state, pend_k, pend_v, pend_gb, n_rep, 1, keep);
}

void ggml_set_tree_parents_dilated(
        struct ggml_tensor * tensor,
        const int32_t      * parents,
        int32_t              n_nodes,
        int32_t              dilation) {
    GGML_ASSERT(tensor != NULL && tensor->op == GGML_OP_SSM_CONV);
    GGML_ASSERT(n_nodes >= 0 && n_nodes <= GGML_TREE_MAX_NODES);
    GGML_ASSERT(dilation >= 1 && dilation <= 16);
    const int32_t meta = (n_nodes & 0xff) | ((dilation & 0xff) << 8);
    ggml_set_op_params_i32(tensor, 0, meta);
    int8_t * dst = ((int8_t *) tensor->op_params) + 4;
    for (int32_t i = 0; i < n_nodes; ++i) {
        GGML_ASSERT(parents != NULL && parents[i] >= -1 && parents[i] < i);
        dst[i] = (int8_t) parents[i];
    }
    for (int32_t i = n_nodes; i < GGML_TREE_MAX_NODES; ++i) {
        dst[i] = 0;
    }
    if (n_nodes > 0 && tensor->ne[1] != n_nodes) {
        GGML_ASSERT(tensor->ne[1] >= n_nodes);
        tensor->ne[1] = n_nodes;
        tensor->nb[2] = tensor->nb[1] * (size_t) tensor->ne[1];
        tensor->nb[3] = tensor->nb[2] * (size_t) tensor->ne[2];
    }
}

void ggml_set_tree_parents(
        struct ggml_tensor * tensor,
        const int32_t      * parents,
        int32_t              n_nodes) {
    GGML_ASSERT(tensor != NULL);
    GGML_ASSERT(n_nodes >= 0 && n_nodes <= GGML_TREE_MAX_NODES);
    if (tensor->op == GGML_OP_SSM_CONV) {
        ggml_set_tree_parents_dilated(tensor, parents, n_nodes, 1);
    } else if (tensor->op == GGML_OP_GATED_DELTA_NET) {
        int32_t meta = ggml_get_op_params_i32(tensor, 3);
        meta = (meta & ~0xff) | (n_nodes & 0xff);
        ggml_set_op_params_i32(tensor, 3, meta);
        int8_t * dst = ((int8_t *) tensor->op_params) + 16;
        for (int32_t i = 0; i < n_nodes; ++i) {
            GGML_ASSERT(parents != NULL && parents[i] >= -1 && parents[i] < i);
            dst[i] = (int8_t) parents[i];
        }
        for (int32_t i = n_nodes; i < GGML_TREE_MAX_NODES; ++i) {
            dst[i] = 0;
        }
    } else {
        GGML_ABORT("ggml_set_tree_parents: unsupported op %d", tensor->op);
    }
}

void ggml_set_gdn_rep_indices_strided(
        struct ggml_tensor * tensor,
        const int32_t      * indices,
        int32_t              n_indices,
        int32_t              stride) {
    GGML_ASSERT(tensor != NULL && tensor->op == GGML_OP_GATED_DELTA_NET);
    GGML_ASSERT(n_indices >= 0 && n_indices <= 16);
    GGML_ASSERT(stride >= 1 && stride <= 15);
    int32_t meta = ggml_get_op_params_i32(tensor, 3);
    meta = (meta & ~0x000fff00) | ((n_indices & 0xff) << 8) | ((stride & 0xf) << 16);
    ggml_set_op_params_i32(tensor, 3, meta);
    uint8_t * dst = ((uint8_t *) tensor->op_params) + GGML_GDN_REP_PARAMS_OFFSET;
    for (int32_t i = 0; i < n_indices; ++i) {
        GGML_ASSERT(indices != NULL && indices[i] >= 0 && indices[i] * stride + (stride - 1) < 256);
        dst[i] = (uint8_t) indices[i];
    }
    for (int32_t i = n_indices; i < 16; ++i) {
        dst[i] = 0;
    }
}

void ggml_set_gdn_rep_indices(
        struct ggml_tensor * tensor,
        const int32_t      * indices,
        int32_t              n_indices) {
    ggml_set_gdn_rep_indices_strided(tensor, indices, n_indices, 1);
}

void ggml_set_gdn_half_v(
        struct ggml_tensor * tensor,
        bool                 half_v) {
    GGML_ASSERT(tensor != NULL && tensor->op == GGML_OP_GATED_DELTA_NET);
    int32_t meta = ggml_get_op_params_i32(tensor, 3);
    if (half_v) {
        meta |= (1 << 20);
    } else {
        meta &= ~(1 << 20);
    }
    ggml_set_op_params_i32(tensor, 3, meta);
}

struct ggml_tensor * ggml_gated_delta_net(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * v,
        struct ggml_tensor  * g,
        struct ggml_tensor  * beta,
        struct ggml_tensor  * state,
        int64_t               K) {
    return ggml_gated_delta_net_impl(ctx, q, k, v, g, beta, state, NULL, NULL, NULL, NULL, K, false);
}

// ggml_lightning_indexer

struct ggml_tensor * ggml_lightning_indexer(
        struct ggml_context * ctx,
        struct ggml_tensor  * q,
        struct ggml_tensor  * k,
        struct ggml_tensor  * weights,
        struct ggml_tensor  * mask) {

    GGML_ASSERT(       q->type == GGML_TYPE_F32);
    GGML_ASSERT( weights->type == GGML_TYPE_F32);
    GGML_ASSERT(    mask->type == GGML_TYPE_F16);
    GGML_ASSERT(      q->ne[0] == k->ne[0]);
    GGML_ASSERT(   mask->ne[0] == k->ne[2]);
    GGML_ASSERT(      q->ne[1] == weights->ne[0]);
    GGML_ASSERT(      k->ne[1] == 1);
    GGML_ASSERT(   mask->ne[1] == q->ne[2]);
    GGML_ASSERT(      q->ne[2] == weights->ne[1]);
    GGML_ASSERT(weights->ne[2] == 1);
    GGML_ASSERT(   mask->ne[2] == 1);
    GGML_ASSERT(      q->ne[3] == k->ne[3]);
    GGML_ASSERT(      k->ne[3] == weights->ne[3]);
    GGML_ASSERT(weights->ne[3] % mask->ne[3] == 0);

    int64_t ne[4] = { k->ne[2], q->ne[2], 1, q->ne[3] };
    struct ggml_tensor * result = ggml_new_tensor(ctx, GGML_TYPE_F32, 4, ne);

    result->op   = GGML_OP_LIGHTNING_INDEXER;
    result->src[0] = q;
    result->src[1] = k;
    result->src[2] = weights;
    result->src[3] = mask;

    return result;
}

// ggml_dsv4_hc_comb

struct ggml_tensor * ggml_dsv4_hc_comb(
        struct ggml_context * ctx,
        struct ggml_tensor  * mixes,
        struct ggml_tensor  * scale,
        struct ggml_tensor  * base,
        float                 eps,
        int32_t               n_iter) {
    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(n_iter > 0);

    const int64_t hc_mix_dim = mixes->ne[0];
    const int64_t n_tokens   = mixes->ne[1];

    int64_t hc = 0;
    for (int64_t i = 1; i*i + 2*i <= hc_mix_dim; ++i) {
        if ((2 + i)*i == hc_mix_dim) {
            hc = i;
            break;
        }
    }

    GGML_ASSERT(hc > 0);
    GGML_ASSERT(hc == 4);
    GGML_ASSERT(mixes->ne[2] == 1);
    GGML_ASSERT(mixes->ne[3] == 1);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(scale->ne[1] == 1);
    GGML_ASSERT(scale->ne[2] == 1);
    GGML_ASSERT(scale->ne[3] == 1);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);
    GGML_ASSERT(base->ne[1] == 1);
    GGML_ASSERT(base->ne[2] == 1);
    GGML_ASSERT(base->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hc, hc, n_tokens);

    ggml_set_op_params_f32(result, 0, eps);
    ggml_set_op_params_i32(result, 1, n_iter);

    result->op     = GGML_OP_DSV4_HC_COMB;
    result->src[0] = mixes;
    result->src[1] = scale;
    result->src[2] = base;

    return result;
}

// ggml_dsv4_hc_pre

static struct ggml_tensor * ggml_dsv4_hc_pre_impl(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * weights,
        float                 scale,
        bool                  gated) {
    GGML_ASSERT(x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16);
    GGML_ASSERT(weights->type == x->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    GGML_ASSERT(hc > 0);
    GGML_ASSERT(x->ne[3] == 1);
    if (gated) {
        GGML_ASSERT(weights->ne[0] == n_embd);
        GGML_ASSERT(weights->ne[1] == hc);
        GGML_ASSERT(weights->ne[2] == n_tokens);
    } else {
        GGML_ASSERT(weights->ne[0] == hc);
        GGML_ASSERT(weights->ne[1] == n_tokens);
        GGML_ASSERT(weights->ne[2] == 1);
    }
    GGML_ASSERT(weights->ne[3] == 1);

    struct ggml_tensor * result = ggml_new_tensor_2d(ctx, x->type, n_embd, n_tokens);

    ggml_set_op_params_f32(result, 0, scale);
    ggml_set_op_params_i32(result, 1, gated ? 1 : 0);

    result->op     = GGML_OP_DSV4_HC_PRE;
    result->src[0] = x;
    result->src[1] = weights;

    return result;
}

struct ggml_tensor * ggml_dsv4_hc_pre(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * weights) {
    return ggml_dsv4_hc_pre_impl(ctx, x, weights, 1.0f, false);
}

struct ggml_tensor * ggml_dsv4_hc_pre_gated(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * gate,
        float                 scale) {
    return ggml_dsv4_hc_pre_impl(ctx, x, gate, scale, true);
}

// ggml_dsv4_hc_post

struct ggml_tensor * ggml_dsv4_hc_post(
        struct ggml_context * ctx,
        struct ggml_tensor  * x,
        struct ggml_tensor  * residual,
        struct ggml_tensor  * post,
        struct ggml_tensor  * comb) {
    GGML_ASSERT(residual->type == GGML_TYPE_F32 || residual->type == GGML_TYPE_BF16);
    GGML_ASSERT(x->type == residual->type);
    GGML_ASSERT(post->type == residual->type);

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    GGML_ASSERT(hc > 0);
    GGML_ASSERT(x->ne[2] == 1);
    GGML_ASSERT(x->ne[3] == 1);

    GGML_ASSERT(residual->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[2] == n_tokens);
    GGML_ASSERT(residual->ne[3] == 1);

    GGML_ASSERT(post->ne[0] == hc);
    GGML_ASSERT(post->ne[1] == n_tokens);
    GGML_ASSERT(post->ne[2] == 1);
    GGML_ASSERT(post->ne[3] == 1);

    if (comb) {
        GGML_ASSERT(comb->type == residual->type);
        GGML_ASSERT(comb->ne[0] == hc);
        GGML_ASSERT(comb->ne[1] == hc);
        GGML_ASSERT(comb->ne[2] == n_tokens);
        GGML_ASSERT(comb->ne[3] == 1);
    }

    struct ggml_tensor * result = ggml_new_tensor_3d(ctx, residual->type, n_embd, hc, n_tokens);

    result->op     = GGML_OP_DSV4_HC_POST;
    result->src[0] = x;
    result->src[1] = residual;
    result->src[2] = post;
    result->src[3] = comb;

    return result;
}

// ggml_top_k_mask

struct ggml_tensor * ggml_top_k_mask(
        struct ggml_context * ctx,
        struct ggml_tensor  * mask,
        struct ggml_tensor  * top_k,
        struct ggml_tensor  * score,
        struct ggml_tensor  * blocks,
        struct ggml_tensor  * extra) {
    GGML_ASSERT(mask->type == GGML_TYPE_F16 || mask->type == GGML_TYPE_F32);
    GGML_ASSERT(mask->nb[0] == ggml_type_size(mask->type));
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(top_k->ne[1] % mask->ne[1] == 0 && top_k->ne[2] % mask->ne[2] == 0 && top_k->ne[3] % mask->ne[3] == 0);

    if (score) {
        GGML_ASSERT(score->type == GGML_TYPE_F32);
        GGML_ASSERT(score->ne[1] == top_k->ne[1] && score->ne[2] == top_k->ne[2] && score->ne[3] == top_k->ne[3]);
    }

    if (blocks) {
        GGML_ASSERT(blocks->type == GGML_TYPE_I32);
        GGML_ASSERT(blocks->ne[2] == 1 && blocks->ne[3] == 1);
        GGML_ASSERT(!score || blocks->ne[1] == score->ne[0]);
    }

    if (extra) {
        GGML_ASSERT(extra->type == GGML_TYPE_I32);
        GGML_ASSERT(extra->ne[1] == top_k->ne[1] && extra->ne[2] == top_k->ne[2] && extra->ne[3] == top_k->ne[3]);
    }

    struct ggml_tensor * result = ggml_new_tensor_4d(ctx, mask->type, mask->ne[0], top_k->ne[1], top_k->ne[2], top_k->ne[3]);

    result->op     = GGML_OP_TOP_K_MASK;
    result->src[0] = mask;
    result->src[1] = top_k;
    result->src[2] = score;
    result->src[3] = blocks;
    result->src[4] = extra;

    return result;
}

////////////////////////////////////////////////////////////////////////////////

struct ggml_hash_set ggml_hash_set_new(size_t size) {
    size = ggml_hash_size(size);
    struct ggml_hash_set result;
    result.size = size;
    result.keys = GGML_MALLOC(sizeof(struct ggml_tensor *) * size);
    result.used = GGML_CALLOC(ggml_bitset_size(size), sizeof(ggml_bitset_t));
    return result;
}

void ggml_hash_set_reset(struct ggml_hash_set * hash_set) {
    memset(hash_set->used, 0, sizeof(ggml_bitset_t) * ggml_bitset_size(hash_set->size));
}

void ggml_hash_set_free(struct ggml_hash_set * hash_set) {
    GGML_FREE(hash_set->used);
    GGML_FREE(hash_set->keys);
}

size_t ggml_hash_size(size_t min_sz) {
    // next primes after powers of two
    static const size_t primes[] = {
        2, 3, 5, 11, 17, 37, 67, 131, 257, 521, 1031,
        2053, 4099, 8209, 16411, 32771, 65537, 131101,
        262147, 524309, 1048583, 2097169, 4194319, 8388617,
        16777259, 33554467, 67108879, 134217757, 268435459,
        536870923, 1073741827, 2147483659
    };
    static const size_t n_primes = sizeof(primes)/sizeof(primes[0]);

    // find the smallest prime that is larger or equal than min_sz
    size_t l = 0;
    size_t r = n_primes;
    while (l < r) {
        size_t m = (l + r)/2;
        if (primes[m] < min_sz) {
            l = m + 1;
        } else {
            r = m;
        }
    }
    size_t sz = l < n_primes ? primes[l] : min_sz | 1;
    return sz;
}

struct hash_map {
    struct ggml_hash_set set;
    struct ggml_tensor ** vals;
};

static struct hash_map * ggml_new_hash_map(size_t size) {
    struct hash_map * result = GGML_MALLOC(sizeof(struct hash_map));
    result->set = ggml_hash_set_new(size);
    result->vals = GGML_CALLOC(result->set.size, sizeof(struct ggml_tensor *));
    return result;
}

static void ggml_hash_map_free(struct hash_map * map) {
    ggml_hash_set_free(&map->set);
    GGML_FREE(map->vals);
    GGML_FREE(map);
}

// utility functions to change gradients
// isrc is the index of tensor in cgraph->visited_has_set.keys
// the corresponding gradient (accumulators) are also at position isrc
// if tensor has a gradient accumulator, modify that accumulator in-place
// else if there is no gradient for tensor, set the corresponding value
// else, just add/subtract/etc. the gradients

// The CPU / GPU binary kernels (ADD, MUL, DIV...) require src0 to be contiguous along dim 0. A gradient is not always: the backward of PERMUTE / TRANSPOSE hands out a
// permuted VIEW of the upstream gradient, and an elementwise backward op that takes that as its src0 (the accumulation below, DIV, MUL, SQRT, LOG) asserts
// (nb00 == sizeof(src0_t)) at run time. Forward graphs cont() their permuted operands themselves; the backward graph is built here, so it must too.
static struct ggml_tensor * ggml_grad_rows_contiguous(struct ggml_context * ctx, struct ggml_tensor * grad) {
    return ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
}

static void ggml_add_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_add_impl(ctx, cgraph->grad_accs[isrc] ? cgraph->grads[isrc] : ggml_grad_rows_contiguous(ctx, cgraph->grads[isrc]), tensor, /*inplace =*/ cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = tensor;
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_acc_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor,
        const  size_t         nb1,
        const  size_t         nb2,
        const  size_t         nb3,
        const  size_t         offset) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_acc_impl(ctx, cgraph->grads[isrc], tensor, nb1, nb2, nb3, offset, cgraph->grad_accs[isrc]);
    } else {
        // ensure padded_1d for ggml_scale (src may be permuted/transposed)
        struct ggml_tensor * src_c = ggml_is_contiguous(src) ? src : ggml_cont(ctx, src);
        struct ggml_tensor * a_zero = ggml_scale(ctx, src_c, 0.0f); // FIXME this is going to produce NaN if a contains inf/NaN
        cgraph->grads[isrc] = ggml_acc_impl(ctx, a_zero, tensor, nb1, nb2, nb3, offset, false);
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", cgraph->visited_hash_set.keys[isrc]->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

static void ggml_sub_or_set(
        struct ggml_context * ctx,
        struct ggml_cgraph  * cgraph,
        size_t                isrc,
        struct ggml_tensor  * tensor) {
    struct ggml_tensor * src = cgraph->visited_hash_set.keys[isrc];
    GGML_ASSERT(src);
    if (cgraph->grads[isrc]) {
        cgraph->grads[isrc] = ggml_sub_impl(ctx, cgraph->grad_accs[isrc] ? cgraph->grads[isrc] : ggml_grad_rows_contiguous(ctx, cgraph->grads[isrc]), tensor, cgraph->grad_accs[isrc]);
    } else {
        cgraph->grads[isrc] = ggml_neg(ctx, tensor);
    }
    ggml_format_name(cgraph->grads[isrc], "grad for %s", src->name);
    ggml_build_forward_expand(cgraph, cgraph->grads[isrc]);
}

// Gradient checkpointing: look up a tensor in the recomputation map.
// Returns the recomputed version if available, otherwise returns the original tensor.
static struct ggml_tensor * ggml_recomp_remap(
        struct ggml_tensor  * t,
        struct ggml_tensor ** recomp_map,
        struct ggml_hash_set * hash_set) {
    if (!t || !recomp_map) {
        return t;
    }
    const size_t idx = ggml_hash_find(hash_set, t);
    if (idx != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, idx) && recomp_map[idx]) {
        return recomp_map[idx];
    }
    return t;
}

// Gradient checkpointing: clone a forward graph node with remapped sources.
// For view ops (RESHAPE, PERMUTE, TRANSPOSE, VIEW), calls the proper ggml functions
// to create views of the recomputed source. For compute ops, creates a new tensor
// with the same op/params but remapped sources.
static struct ggml_tensor * ggml_recomp_node(
        struct ggml_context  * ctx,
        struct ggml_tensor   * node,
        struct ggml_tensor  ** recomp_map,
        struct ggml_hash_set * hash_set) {
    // Remap all sources through recomp_map
    struct ggml_tensor * new_srcs[GGML_MAX_SRC] = {NULL};
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        new_srcs[j] = ggml_recomp_remap(node->src[j], recomp_map, hash_set);
    }

    struct ggml_tensor * clone = NULL;

    switch (node->op) {
        case GGML_OP_RESHAPE: {
            clone = ggml_reshape_4d(ctx, new_srcs[0],
                node->ne[0], node->ne[1], node->ne[2], node->ne[3]);
        } break;
        case GGML_OP_PERMUTE: {
            int32_t axes[4];
            memcpy(axes, node->op_params, sizeof(axes));
            clone = ggml_permute(ctx, new_srcs[0], axes[0], axes[1], axes[2], axes[3]);
        } break;
        case GGML_OP_TRANSPOSE: {
            clone = ggml_transpose(ctx, new_srcs[0]);
        } break;
        case GGML_OP_VIEW: {
            size_t offset;
            memcpy(&offset, node->op_params, sizeof(offset));
            if (node->ne[3] > 1) {
                clone = ggml_view_4d(ctx, new_srcs[0],
                    node->ne[0], node->ne[1], node->ne[2], node->ne[3],
                    node->nb[1], node->nb[2], node->nb[3], offset);
            } else if (node->ne[2] > 1) {
                clone = ggml_view_3d(ctx, new_srcs[0],
                    node->ne[0], node->ne[1], node->ne[2],
                    node->nb[1], node->nb[2], offset);
            } else if (node->ne[1] > 1) {
                clone = ggml_view_2d(ctx, new_srcs[0],
                    node->ne[0], node->ne[1],
                    node->nb[1], offset);
            } else {
                clone = ggml_view_1d(ctx, new_srcs[0], node->ne[0], offset);
            }
        } break;
        default: {
            // Generic clone for compute ops: new tensor with same shape, op, params, remapped sources
            clone = ggml_new_tensor(ctx, node->type, GGML_MAX_DIMS, node->ne);
            clone->op = node->op;
            memcpy(clone->op_params, node->op_params, sizeof(node->op_params));
            for (int j = 0; j < GGML_MAX_SRC; j++) {
                // Handle self-references (e.g., ggml_cast/CPY where src[1] = node)
                clone->src[j] = (node->src[j] == node) ? clone : new_srcs[j];
            }
        } break;
    }

    ggml_format_name(clone, "%s (recomp)", node->name);
    return clone;
}

// Gradient checkpointing: lazily ensure a recomputed version of a forward tensor exists.
// If the tensor is a terminal (leaf, checkpoint, param, input), returns it unchanged.
// Otherwise, recursively ensures all sources are recomputed first, then clones this node.
// Clones are added to the graph and cached in recomp_map.
static struct ggml_tensor * ggml_recomp_ensure(
        struct ggml_context  * ctx,
        struct ggml_cgraph   * cgraph,
        struct ggml_tensor   * t,
        struct ggml_tensor  ** recomp_map) {
    if (!t || !recomp_map) {
        return t;
    }

    // Terminals: don't recompute, return as-is
    if (t->op == GGML_OP_NONE) {
        return t;
    }
    // An op that WRITES INTO another tensor (ggml_set_rows, ggml_cpy, the *_inplace ops: a compute op whose result is a view of an existing buffer) cannot be cloned into a fresh
    // tensor, which would not hold the rest of that buffer, and re-running it in place would write the forward's buffer a second time after other readers moved on. Keep the original.
    if (t->view_src &&
        t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE && t->op != GGML_OP_VIEW) {
        return t;
    }
    if (t->flags & (GGML_TENSOR_FLAG_CHECKPOINT |
                    GGML_TENSOR_FLAG_INPUT |
                    GGML_TENSOR_FLAG_PARAM |
                    GGML_TENSOR_FLAG_OUTPUT |
                    GGML_TENSOR_FLAG_LOSS)) {
        return t;
    }

    // Check cache
    struct ggml_hash_set * hs = &cgraph->visited_hash_set;
    const size_t h = ggml_hash_find(hs, t);
    if (h == GGML_HASHSET_FULL || !ggml_bitset_get(hs->used, h)) {
        return t;
    }
    if (recomp_map[h]) {
        return recomp_map[h];
    }

    // Recursively ensure all sources have recomputed versions in the map
    // Skip self-references (e.g., ggml_cast/CPY sets src[1] = result)
    for (int j = 0; j < GGML_MAX_SRC; j++) {
        if (t->src[j] && t->src[j] != t) {
            ggml_recomp_ensure(ctx, cgraph, t->src[j], recomp_map);
        }
    }
    // Also handle view_src if present
    if (t->view_src && t->view_src != t) {
        ggml_recomp_ensure(ctx, cgraph, t->view_src, recomp_map);
    }

    // Now all sources have entries in recomp_map (if they need recomputation),
    // so ggml_recomp_node can find them via ggml_recomp_remap.
    struct ggml_tensor * clone = ggml_recomp_node(ctx, t, recomp_map, hs);

    // Add clone to the graph so it gets scheduled for computation
    ggml_build_forward_expand(cgraph, clone);

    // Cache the mapping
    recomp_map[h] = clone;

    return clone;
}

static void ggml_compute_backward(
        struct ggml_context * ctx, struct ggml_cgraph * cgraph, int i,
        const bool * grads_needed, struct ggml_tensor ** recomp_map,
        enum ggml_type grad_type, struct ggml_tensor ** bf16_cache) {
    struct ggml_tensor * tensor = cgraph->nodes[i];
    struct ggml_tensor * grad   = ggml_graph_get_grad(cgraph, tensor);

    if (!grad) {
        return;
    }

    struct ggml_tensor * src0 = tensor->src[0];
    struct ggml_tensor * src1 = tensor->src[1];
    struct ggml_tensor * src2 = tensor->src[2];
    struct ggml_hash_set * hash_set = &cgraph->visited_hash_set;

    // Compute hash indices and grad-need flags from ORIGINAL tensors (before remapping)
    const size_t isrc0 = src0 ? ggml_hash_find(hash_set, src0) : (size_t) -1;
    const size_t isrc1 = src1 ? ggml_hash_find(hash_set, src1) : (size_t) -1;
    const size_t isrc2 = src2 ? ggml_hash_find(hash_set, src2) : (size_t) -1;
    const bool src0_needs_grads = src0 && isrc0 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc0) && grads_needed[isrc0];
    const bool src1_needs_grads = src1 && isrc1 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc1) && grads_needed[isrc1];
    const bool src2_needs_grads = src2 && isrc2 != GGML_HASHSET_FULL && ggml_bitset_get(hash_set->used, isrc2) && grads_needed[isrc2];

    // Gradient checkpointing: lazily build recomputed clones for non-checkpoint intermediates.
    // Hash indices (isrc*) and grad-need flags use originals; backward ops use recomputed tensors.
    // This creates clones interleaved with backward ops for proper memory reuse.
    if (recomp_map) {
        tensor = ggml_recomp_ensure(ctx, cgraph, tensor, recomp_map);
        if (src0) src0 = ggml_recomp_ensure(ctx, cgraph, src0, recomp_map);
        if (src1) src1 = ggml_recomp_ensure(ctx, cgraph, src1, recomp_map);
        if (src2) src2 = ggml_recomp_ensure(ctx, cgraph, src2, recomp_map);
    }

    // The gradient of a tensor whose consumer transposes or permutes without a copy (the GDN chunk loop's cont(transpose(v_new)), the PLE and gated-residual
    // permutes) is a strided view. The CPU / CUDA kernels of the backward rules (REPEAT_BACK, binary ops, SUM_ROWS, ...) read dense elements, so make it dense once.
    // A gradient that is already dense (every training graph before this) is untouched.
    if (grad->nb[0] != ggml_type_size(grad->type) && ggml_n_dims(grad) > 0 && tensor->op != GGML_OP_NONE) {
        grad = ggml_cont(ctx, grad);
    }

    switch (tensor->op) {
        case GGML_OP_DUP: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
        } break;
        case GGML_OP_ADD: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                struct ggml_tensor * tmp = grad;
                if (!ggml_are_same_shape(src0, src1)) {
                    tmp = ggml_repeat_back(ctx, tmp, src1);
                }
                ggml_add_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case GGML_OP_ACC: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                const size_t nb1    = ((int32_t *) tensor->op_params)[0];
                const size_t nb2    = ((int32_t *) tensor->op_params)[1];
                const size_t nb3    = ((int32_t *) tensor->op_params)[2];
                const size_t offset = ((int32_t *) tensor->op_params)[3];

                struct ggml_tensor * tensor_grad_view = ggml_view_4d(ctx,
                    grad, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    nb1, nb2, nb3, offset);

                ggml_add_or_set(ctx, cgraph, isrc1, ggml_reshape(ctx, ggml_cont(ctx, tensor_grad_view), src1));
            }
        } break;
        case GGML_OP_SUB: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                struct ggml_tensor * tmp = grad;
                if (!ggml_are_same_shape(src0, src1)) {
                    tmp = ggml_repeat_back(ctx, tmp, src1);
                }
                ggml_sub_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case GGML_OP_MUL: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, ggml_grad_rows_contiguous(ctx, grad), src1));
            }
            if (src1_needs_grads) {
                struct ggml_tensor * tmp = ggml_mul(ctx, src0, grad);
                if (!ggml_are_same_shape(src0, src1)) {
                    tmp = ggml_repeat_back(ctx, tmp, src1);
                }
                ggml_add_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case GGML_OP_DIV: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_div(ctx, ggml_grad_rows_contiguous(ctx, grad), src1));
            }
            if (src1_needs_grads) {
                struct ggml_tensor * tmp = ggml_mul(ctx, ggml_grad_rows_contiguous(ctx, grad), ggml_div(ctx, tensor, src1));
                if (!ggml_are_same_shape(src0, src1)) {
                    tmp = ggml_repeat_back(ctx, tmp, src1);
                }
                ggml_sub_or_set(ctx, cgraph, isrc1, tmp);
            }
        } break;
        case GGML_OP_SQR: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale(ctx, ggml_mul(ctx, src0, ggml_grad_rows_contiguous(ctx, grad)), 2.0f));
            }
        } break;
        case GGML_OP_SQRT: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale(ctx, ggml_div(ctx, ggml_grad_rows_contiguous(ctx, grad), tensor), 0.5f));
            }
        } break;
        case GGML_OP_LOG: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_div(ctx, ggml_grad_rows_contiguous(ctx, grad), src0));
            }
        } break;
        case GGML_OP_SIN: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_cos(ctx, src0)));
            }
        } break;
        case GGML_OP_COS: {
            if (src0_needs_grads) {
                ggml_sub_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_sin(ctx, src0)));
            }
        } break;
        case GGML_OP_SUM: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, grad, src0));
            }
        } break;
        case GGML_OP_SUM_ROWS: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, grad, src0));
            }
        } break;
        case GGML_OP_MEAN: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, ggml_scale_impl(ctx, grad, 1.0f/src0->ne[0], 0.0, false), src0));
            }
        } break;
        case GGML_OP_REPEAT: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat_back(ctx, grad, src0));
            }
        } break;
        case GGML_OP_REPEAT_BACK: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_repeat(ctx, grad, src0));
            }
        } break;
        case GGML_OP_NORM: {
            if (src0_needs_grads) {
                float eps;
                memcpy(&eps, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_norm_back(ctx, grad, src0, eps));
            }
        } break;
        case GGML_OP_RMS_NORM: {
            if (src0_needs_grads) {
                float eps;
                memcpy(&eps, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_rms_norm_back(ctx, grad, src0, eps));
            }
        } break;
        case GGML_OP_L2_NORM: {
            if (src0_needs_grads) {
                float eps;
                memcpy(&eps, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_l2_norm_back(ctx, grad, src0, eps));
            }
        } break;
        case GGML_OP_MUL_MAT: {
            // https://cs231n.github.io/optimization-2/#staged
            // # forward pass
            // s0 = np.random.randn(5, 10)
            // s1 = np.random.randn(10, 3)
            // t = s0.dot(s1)

            // # now suppose we had the gradient on t from above in the circuit
            // dt = np.random.randn(*t.shape) # same shape as t
            // ds0 = dt.dot(s1.T) #.T gives the transpose of the matrix
            // ds1 = t.T.dot(dt)

            // tensor.shape [m,p,qq,rr]
            // src0.shape   [n,m,q1,r1]
            // src1.shape   [n,p,qq,rr]

            // Propagate the forward node's precision request (GGML_PREC_F32) to the
            // backward-generated matmuls: backends that run F32 GEMMs in reduced
            // precision by default (CUDA TF32) must honor it for gradients too, or
            // training on precision-sensitive models silently degrades.
            // The per-node "exact" flag (ggml_mul_mat_set_exact: chunk-size-invariant matmuls, qwen4exp) means F32 precision on every backend; the gradient nodes are
            // created here, outside the graph pass that flags the forward nodes, so a forward node that asked for exactness gets F32 gradient matmuls (op_params[0]).
            const int32_t mm_prec = ggml_mul_mat_get_exact(tensor) ? (int32_t) GGML_PREC_F32 : ggml_get_op_params_i32(tensor, 0);
            if (src0_needs_grads) {
                GGML_ASSERT(grad->ne[2] == src1->ne[2]);
                GGML_ASSERT(grad->ne[3] == src1->ne[3]);
                struct ggml_tensor * tmp =
                    ggml_out_prod(ctx, // [n,m,qq,rr]
                        src1,          // [n,p,qq,rr]
                        grad);         // [m,p,qq,rr]
                ggml_set_op_params_i32(tmp, 0, mm_prec);
                if (!ggml_are_same_shape(tmp, src0)) {
                    GGML_ASSERT(tmp->ne[0] == src0->ne[0]);
                    GGML_ASSERT(tmp->ne[1] == src0->ne[1]);
                    GGML_ASSERT(tmp->ne[3] == 1);

                    const int64_t nr2 = tmp->ne[2] / src0->ne[2];
                    const size_t nb2 = tmp->nb[2] * nr2;
                    const size_t nb3 = tmp->nb[2];

                    tmp = ggml_view_4d(ctx, tmp, src0->ne[0], src0->ne[1], src0->ne[2], nr2, tmp->nb[1], nb2, nb3, 0);
                    tmp = ggml_repeat_back(ctx, tmp, src0);
                }
                ggml_add_or_set(ctx, cgraph, isrc0, tmp);
            }
            if (src1_needs_grads) {
                if (grad_type == GGML_TYPE_BF16 && src0->type != GGML_TYPE_F32) {
                    // BF16 fast path: cast to BF16 and use MUL_MAT (4-5x faster than F32 OUT_PROD on GPU).
                    // MUL_MAT(A,B) computes A^T @ B, so MUL_MAT(transpose(W), grad) = W @ grad = grad_src1.
                    // The transposed view is passed directly — CUDA cuBLAS handles it via CUBLAS_OP_N,
                    // avoiding the physical transpose copy that ggml_cont would require.
                    struct ggml_tensor * src0_bf16 = NULL;
                    // Check BF16 cache first (pre-cast frozen weights avoid per-step dequant)
                    if (bf16_cache) {
                        const size_t h = ggml_hash_find(hash_set, src0);
                        if (h != GGML_HASHSET_FULL && bf16_cache[h]) {
                            src0_bf16 = bf16_cache[h];
                        }
                    }
                    if (!src0_bf16) {
                        src0_bf16 = src0->type == GGML_TYPE_BF16
                            ? src0
                            : ggml_cast(ctx, src0, GGML_TYPE_BF16);
                    }
                    struct ggml_tensor * gsrc1 = ggml_mul_mat(ctx,
                            ggml_transpose(ctx, src0_bf16),
                            grad);
                    ggml_set_op_params_i32(gsrc1, 0, mm_prec);
                    ggml_add_or_set(ctx, cgraph, isrc1, gsrc1);
                } else {
                    // F32 path: OUT_PROD requires F32 sources; cast quantized weights to F32 first
                    struct ggml_tensor * src0_f32 = src0->type == GGML_TYPE_F32
                        ? src0
                        : ggml_cast(ctx, src0, GGML_TYPE_F32);
                    struct ggml_tensor * gsrc1 =
                        ggml_out_prod(ctx,      // [n,p,qq,rr]
                            src0_f32,           // [n,m,q1,r1]
                            ggml_transpose(ctx, // [p,m,qq,rr]
                                grad));         // [m,p,qq,rr]
                    ggml_set_op_params_i32(gsrc1, 0, mm_prec);
                    ggml_add_or_set(ctx, cgraph, isrc1, gsrc1);
                }
            }
        } break;
        case GGML_OP_MUL_MAT_ID: {
            // MUL_MAT_ID: result = src0[ids]^T @ src1 (per-expert matmul)
            // src0 = stacked expert weights [n, m, n_experts]
            // src1 = input
            // src2 = ids (expert indices)
            // The incoming gradient is often a permuted / strided view (the backward of a permute, sum_rows or view of the expert output): both consumers below
            // (MUL_MAT_ID_BACK_W and the src1 mul_mat_id) read rows along ne[0] and assert / abort on a strided row. Make it contiguous once.
            if (!ggml_is_contiguous(grad)) {
                grad = ggml_cont(ctx, grad);
            }
            if (src0_needs_grads) {
                // d_src0[:,:,e] = sum over (t, s) with ids[s,t] == e of out_prod(src1[:, s % ne1, t], grad[:, s, t]);
                // src1 broadcast (ne[1] < n_used) is handled inside the op.
                struct ggml_tensor * gsrc0 = ggml_mul_mat_id_back_w(ctx, ggml_is_contiguous_rows(src1) ? src1 : ggml_cont(ctx, src1), grad, src2, src0->ne[2]);
                ggml_add_or_set(ctx, cgraph, isrc0, gsrc0);
            }
            // GGML_NO_MMID_BACK_X=1 restores the materialising path (rollback switch, and the baseline of tests/test-mul-mat-id-back-x)
            if (src1_needs_grads && !src0_needs_grads && !getenv("GGML_NO_MMID_BACK_X") && ggml_mul_mat_id_back_x_supported_type(src0->type) && src0->ne[3] == 1 &&
                    !ggml_is_transposed(src0) && ggml_is_contiguous_rows(src0)) {
                // frozen quantized experts: dequantise on the fly inside the op instead of materialising the whole stack as F32.
                // The broadcast of src1 over the used experts (ne[1] < n_used) is summed inside the op.
                struct ggml_tensor * d_src1 = ggml_mul_mat_id_back_x(ctx, src0, grad, src2, src1->ne[1]);
                GGML_ASSERT(ggml_are_same_shape(d_src1, src1));
                ggml_add_or_set(ctx, cgraph, isrc1, d_src1);
            } else if (src1_needs_grads) {
                // d_src1 = src0[ids] @ grad = mul_mat_id(transpose(src0), grad, ids)
                // ggml_mul_mat_id requires non-transposed src0, so materialize the transpose.
                // Cast to BF16 (GPU) or F32 (CPU) to avoid quantized block-size issues.
                const enum ggml_type cast_type = (grad_type == GGML_TYPE_BF16) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
                struct ggml_tensor * src0_cast = src0->type == GGML_TYPE_F32
                    ? src0
                    : ggml_cast(ctx, src0, cast_type);
                struct ggml_tensor * d_src1 = ggml_mul_mat_id(ctx,
                        ggml_cont(ctx, ggml_transpose(ctx, src0_cast)),  // [m, n, n_experts] contiguous
                        grad,
                        src2);
                // Handle broadcasting: src1 may have ne[1]=1 broadcast across n_expert_used selections.
                // In that case d_src1 has ne[1]=n_expert_used but src1 has ne[1]=1, so we need to
                // sum the gradients back to src1's shape via repeat_back.
                if (!ggml_are_same_shape(d_src1, src1)) {
                    d_src1 = ggml_repeat_back(ctx, d_src1, src1);
                }
                ggml_add_or_set(ctx, cgraph, isrc1, d_src1);
            }
        } break;
        case GGML_OP_SCALE: {
            if (src0_needs_grads) {
                float s;
                memcpy(&s, tensor->op_params, sizeof(float));
                struct ggml_tensor * grad_p = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_scale_impl(ctx, grad_p, s, 0.0, false));
            }
        } break;
        case GGML_OP_SET: {
            const size_t nb1    = ((const int32_t *) tensor->op_params)[0];
            const size_t nb2    = ((const int32_t *) tensor->op_params)[1];
            const size_t nb3    = ((const int32_t *) tensor->op_params)[2];
            const size_t offset = ((const int32_t *) tensor->op_params)[3];

            struct ggml_tensor * tensor_grad_view = NULL;

            if (src0_needs_grads || src1_needs_grads) {
                GGML_ASSERT(src0->type == tensor->type);
                GGML_ASSERT(!cgraph->grads[isrc0] ||                      cgraph->grads[isrc0]->type == grad->type);
                GGML_ASSERT(!cgraph->grads[isrc1] || !src1_needs_grads || cgraph->grads[isrc1]->type == grad->type);

                tensor_grad_view = ggml_view_4d(ctx,
                    grad, src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    nb1, nb2, nb3, offset);
            }

            if (src0_needs_grads) {
                struct ggml_tensor * tmp = ggml_neg(ctx, tensor_grad_view);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_acc_impl(ctx, grad, tmp, nb1, nb2, nb3, offset, false));
            }

            if (src1_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc1, ggml_reshape(ctx, ggml_cont(ctx, tensor_grad_view), src1));
            }
        } break;
        case GGML_OP_CPY: {
            // cpy overwrites value of src1 by src0 and returns view(src1)
            // the overwriting is mathematically equivalent to:
            // tensor = src0 * 1 + src1 * 0
            if (src0_needs_grads) {
                // dsrc0 = dtensor * 1
                // ensure contiguous before reshape to avoid propagating non-contiguous views
                struct ggml_tensor * grad_cont = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_reshape(ctx, grad_cont, src0));
            }
            if (src1_needs_grads) {
                // dsrc1 = dtensor * 0 -> noop
            }
        } break;
        case GGML_OP_CONT: {
            // same as cpy
            if (src0_needs_grads) {
                GGML_ASSERT(!cgraph->grads[isrc0] || ggml_is_contiguous(cgraph->grads[isrc0]));
                // handle non-contiguous gradients (same pattern as RESHAPE backward)
                struct ggml_tensor * grad_cont = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
                GGML_ASSERT(ggml_nelements(tensor) == ggml_nelements(src0));
                ggml_add_or_set(ctx, cgraph, isrc0,
                    ggml_are_same_shape(tensor, src0) ? grad_cont : ggml_reshape(ctx, grad_cont, src0));
            }
        } break;
        case GGML_OP_RESHAPE: {
            if (src0_needs_grads) {
                struct ggml_tensor * grad_cont = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_reshape(ctx, grad_cont, src0));
            }
        } break;
        case GGML_OP_VIEW: {
            if (src0_needs_grads) {
                size_t offset;

                memcpy(&offset, tensor->op_params, sizeof(offset));

                size_t nb1 = tensor->nb[1];
                size_t nb2 = tensor->nb[2];
                size_t nb3 = tensor->nb[3];

                if (cgraph->grads[isrc0] && src0->type != cgraph->grads[isrc0]->type) {
                    // gradient is typically F32, but src0 could be other type
                    size_t ng = ggml_element_size(cgraph->grads[isrc0]);
                    size_t n0 = ggml_element_size(src0);
                    GGML_ASSERT(offset % n0 == 0);
                    GGML_ASSERT(nb1 % n0 == 0);
                    GGML_ASSERT(nb2 % n0 == 0);
                    GGML_ASSERT(nb3 % n0 == 0);
                    offset = (offset / n0) * ng;
                    nb1 = (nb1 / n0) * ng;
                    nb2 = (nb2 / n0) * ng;
                    nb3 = (nb3 / n0) * ng;
                }

                // ggml_acc requires contiguous src1 (the gradient being accumulated)
                struct ggml_tensor * grad_cont = ggml_is_contiguous(grad) ? grad : ggml_cont(ctx, grad);
                ggml_acc_or_set(ctx, cgraph, isrc0, grad_cont, nb1, nb2, nb3, offset);
            }
        } break;
        case GGML_OP_PERMUTE: {
            if (src0_needs_grads) {
                const int32_t * axes = (const int32_t *) tensor->op_params;
                const int axis0 = axes[0] & 0x3;
                const int axis1 = axes[1] & 0x3;
                const int axis2 = axes[2] & 0x3;
                const int axis3 = axes[3] & 0x3;
                int axb[4] = {0,0,0,0}; // axes backward
                axb[axis0] = 0;
                axb[axis1] = 1;
                axb[axis2] = 2;
                axb[axis3] = 3;
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_permute(ctx, grad, axb[0], axb[1], axb[2], axb[3]));
            }
        } break;
        case GGML_OP_TRANSPOSE: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_transpose(ctx, grad));
            }
        } break;
        case GGML_OP_GET_ROWS: {
            if (src0_needs_grads) {
                // get_rows_back requires a 2D matrix grad and 1D vector indices (the embedding lookup).
                if (ggml_is_matrix(grad) && ggml_is_vector(src1)) {
                    ggml_add_or_set(ctx, cgraph, isrc0, ggml_get_rows_back(ctx, grad, src1, src0));
                } else {
                    // 3D+ (the MoE router pick: probs [1, n_expert, T], ids [n_used, T]; src0 [ne0, n_rows, ne2, ne3], ids [n_idx, ne2, ne3]). This used to set a ZERO
                    // gradient, so the router and every layer below it silently missed the path through the expert weights. The scatter-add
                    //   d_src0[:, r, k, l] = sum over {i : ids[i, k, l] == r} of grad[:, i, k, l]
                    // is a contraction over the index axis with a one-hot matrix: onehot[r, i, k, l] = relu(1 - |r - ids[i, k, l]|) is exactly 1 at the picked row and exactly 0
                    // elsewhere (integer distances), so repeated indices sum and the result is exact. Built from ops every backend runs and that have a backward of their own.
                    const int64_t n_rows = src0->ne[1], n_idx = src1->ne[0];
                    struct ggml_tensor * shape  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, n_rows, n_idx, src0->ne[2], src0->ne[3]);
                    struct ggml_tensor * rows_f = ggml_reshape_4d(ctx, ggml_arange(ctx, 0.0f, (float) n_rows, 1.0f), n_rows, 1, 1, 1);
                    struct ggml_tensor * idx_f  = ggml_reshape_4d(ctx, ggml_cast(ctx, ggml_cont(ctx, src1), GGML_TYPE_F32), 1, n_idx, src0->ne[2], src0->ne[3]);
                    struct ggml_tensor * dist   = ggml_abs(ctx, ggml_sub(ctx, ggml_repeat(ctx, rows_f, shape), ggml_repeat(ctx, idx_f, shape)));
                    struct ggml_tensor * onehot = ggml_relu(ctx, ggml_scale_bias(ctx, dist, -1.0f, 1.0f));                     // [n_rows, n_idx, ne2, ne3]
                    struct ggml_tensor * onehot_t = ggml_cont(ctx, ggml_permute(ctx, onehot, 1, 0, 2, 3));                    // [n_idx, n_rows, ne2, ne3]
                    struct ggml_tensor * grad_t   = ggml_cont(ctx, ggml_permute(ctx, grad,   1, 0, 2, 3));                    // [n_idx, ne0,    ne2, ne3]
                    struct ggml_tensor * d_src0   = ggml_mul_mat(ctx, grad_t, onehot_t);                                       // [ne0, n_rows, ne2, ne3]
                    ggml_add_or_set(ctx, cgraph, isrc0, d_src0);
                }
            }
            if (src1_needs_grads) {
                // noop
            }
        } break;
        case GGML_OP_SET_ROWS: {
            // SET_ROWS: output[indices[i]] = src0[i] (scatter write into view of src2)
            // backward w.r.t. src0 (values): d_src0 = get_rows(d_output, indices)
            if (src0_needs_grads) {
                struct ggml_tensor * indices = tensor->src[1];
                // get_rows requires I32 indices; set_rows may use I64
                if (indices->type == GGML_TYPE_I64) {
                    indices = ggml_cast(ctx, indices, GGML_TYPE_I32);
                }
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_get_rows(ctx, grad, indices));
            }
            if (src2_needs_grads) {
                // d_src2 = d_output with zeros at written positions (scatter mask)
                // KV cache base tensor typically doesn't need gradients; skip for now
            }
        } break;
        case GGML_OP_TRI: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_tri(ctx, grad, (enum ggml_tri_type) ggml_get_op_params_i32(tensor, 0)));
            }
        } break;
        case GGML_OP_SOFT_MAX: {
            if (src0_needs_grads) {
                float scale    = 1.0f;
                float max_bias = 0.0f;

                memcpy(&scale,    (const float *) tensor->op_params + 0, sizeof(float));
                memcpy(&max_bias, (const float *) tensor->op_params + 1, sizeof(float));

                ggml_add_or_set(ctx, cgraph, isrc0, ggml_soft_max_ext_back(ctx, grad, tensor, scale, max_bias));
            }
            GGML_ASSERT((!src1 || !src1_needs_grads) && "backward pass for softmax mask not implemented");
        } break;
        case GGML_OP_ROPE: {
            if (src0_needs_grads) {
                //const int n_past = ((int32_t *) tensor->op_params)[0];
                const int n_dims     = ((const int32_t *) tensor->op_params)[1];
                const int mode       = ((const int32_t *) tensor->op_params)[2];
                const int n_ctx_orig = ((const int32_t *) tensor->op_params)[4];
                float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
                int sections[4] = {0, 0, 0, 0};

                memcpy(&freq_base,   (const float *) tensor->op_params +  5, sizeof(float));
                memcpy(&freq_scale,  (const float *) tensor->op_params +  6, sizeof(float));
                memcpy(&ext_factor,  (const float *) tensor->op_params +  7, sizeof(float));
                memcpy(&attn_factor, (const float *) tensor->op_params +  8, sizeof(float));
                memcpy(&beta_fast,   (const float *) tensor->op_params +  9, sizeof(float));
                memcpy(&beta_slow,   (const float *) tensor->op_params + 10, sizeof(float));
                memcpy(&sections,                    tensor->op_params + 11, sizeof(sections));

                struct ggml_tensor * rope_back = grad->ne[2] == src1->ne[0] ?
                    ggml_rope_ext_back(ctx, grad, src1, src2, n_dims,
                        mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow) :
                    ggml_rope_multi_back(ctx, grad, src1, src2, n_dims, sections,
                        mode, n_ctx_orig, freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
                ggml_rope_set_truncate(rope_back, ggml_rope_get_truncate(tensor));
                ggml_add_or_set(ctx, cgraph, isrc0, rope_back);
            }
            GGML_ASSERT((!src2 || !src2_needs_grads) && "gradients for freq factors not implemented");
        } break;
        case GGML_OP_IM2COL: {
            if (src1_needs_grads) {
                const int32_t s0    = ggml_get_op_params_i32(tensor, 0);
                const int32_t s1    = ggml_get_op_params_i32(tensor, 1);
                const int32_t p0    = ggml_get_op_params_i32(tensor, 2);
                const int32_t p1    = ggml_get_op_params_i32(tensor, 3);
                const int32_t d0    = ggml_get_op_params_i32(tensor, 4);
                const int32_t d1    = ggml_get_op_params_i32(tensor, 5);
                const bool    is_2D = ggml_get_op_params_i32(tensor, 6) == 1;

                ggml_add_or_set(ctx, cgraph, isrc1, ggml_im2col_back(ctx, grad, src0, src1->ne, s0, s1, p0, p1, d0, d1, is_2D));
            }
        } break;
        case GGML_OP_POOL_2D: {
            if (src0_needs_grads) {
                const enum ggml_op_pool op = ggml_get_op_params_i32(tensor, 0);
                const      int32_t      k0 = ggml_get_op_params_i32(tensor, 1);
                const      int32_t      k1 = ggml_get_op_params_i32(tensor, 2);
                const      int32_t      s0 = ggml_get_op_params_i32(tensor, 3);
                const      int32_t      s1 = ggml_get_op_params_i32(tensor, 4);
                const      int32_t      p0 = ggml_get_op_params_i32(tensor, 5);
                const      int32_t      p1 = ggml_get_op_params_i32(tensor, 6);

                ggml_add_or_set(ctx, cgraph, isrc0, ggml_pool_2d_back(ctx, grad, src0, op, k0, k1, s0, s1, p0, p1));
            }
        } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_UNARY: {
            switch (ggml_get_unary_op(tensor)) {
                case GGML_UNARY_OP_ABS: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, ggml_sgn(ctx, src0), grad));
                    }
                } break;
                case GGML_UNARY_OP_SGN: {
                    // noop
                } break;
                case GGML_UNARY_OP_NEG: {
                    if (src0_needs_grads) {
                        ggml_sub_or_set(ctx, cgraph, isrc0, grad);
                    }
                } break;
                case GGML_UNARY_OP_STEP: {
                    // noop
                } break;
                case GGML_UNARY_OP_SIGN_STE: {
                    if (src0_needs_grads) {
                        // forward sign(x [+ noise]); gradient of tanh(k x): k (1 - tanh(k x)^2),
                        // optionally gated by QuEST trust-region mask |x / mean(|x|) - sign(x)| <= trust_radius.
                        const float k            = ggml_get_op_params_f32(tensor, 1);
                        const float trust_radius = ggml_get_op_params_f32(tensor, 4);
                        struct ggml_tensor * t = ggml_tanh(ctx, ggml_scale(ctx, src0, k));
                        struct ggml_tensor * d = ggml_scale(ctx, ggml_scale_impl(ctx, ggml_sqr(ctx, t), -1.0f, 1.0f, false), k);
                        if (trust_radius > 0.0f) {
                            struct ggml_tensor * abs_x = ggml_abs(ctx, src0);
                            struct ggml_tensor * scale = ggml_clamp(ctx, ggml_mean(ctx, ggml_reshape_1d(ctx, abs_x, ggml_nelements(src0))), 1e-6f, 1e30f);
                            struct ggml_tensor * znorm = ggml_div(ctx, src0, scale);
                            struct ggml_tensor * err   = ggml_abs(ctx, ggml_sub(ctx, znorm, tensor));
                            struct ggml_tensor * mask  = ggml_step(ctx, ggml_scale_impl(ctx, err, -1.0f, trust_radius + 1e-6f, false));
                            d = ggml_mul(ctx, d, mask);
                        }
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, d, grad));   // d first: it is contiguous, grad may be a transposed view (src0 of a mul must be)
                    }
                } break;
                case GGML_UNARY_OP_MXFP4_EDEN_STE: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, grad);
                    }
                } break;
                case GGML_UNARY_OP_RELU: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, ggml_step(ctx, src0), grad));
                    }
                } break;
                case GGML_UNARY_OP_SILU: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_silu_back(ctx, grad, src0));
                    }
                } break;
                case GGML_UNARY_OP_SIGMOID: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_sigmoid_back(ctx, grad, src0));
                    }
                } break;
                case GGML_UNARY_OP_EXP: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, tensor, grad));
                    }
                } break;
                case GGML_UNARY_OP_EXPM1: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_exp(ctx, src0)));
                    }
                } break;
                case GGML_UNARY_OP_SOFTPLUS: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, ggml_sigmoid(ctx, src0)));
                    }
                } break;
                case GGML_UNARY_OP_TANH: {
                    if (src0_needs_grads) {
                        struct ggml_tensor * tanh_sq  = ggml_sqr(ctx, tensor);
                        struct ggml_tensor * one_m_sq = ggml_scale_bias(ctx, tanh_sq, -1.0f, 1.0f);
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, grad, one_m_sq));
                    }
                } break;
                case GGML_UNARY_OP_GELU: {
                    if (src0_needs_grads) {
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_gelu_back(ctx, grad, src0));
                    }
                } break;
                case GGML_UNARY_OP_GELU_QUICK: {
                    // GELU_QUICK uses x*sigmoid(-1.702*x), which has a different derivative
                    // than the tanh-approximation GELU. Not yet implemented.
                    fprintf(stderr, "%s: GELU_QUICK backward not implemented\n", __func__);
                    GGML_ABORT("fatal error");
                } break;
                default: {
                    fprintf(stderr, "%s: unsupported unary op for backward pass: %s\n",
                        __func__, ggml_unary_op_name(ggml_get_unary_op(tensor)));
                    GGML_ABORT("fatal error");
                } //break;
            }
        } break;
        case GGML_OP_CROSS_ENTROPY_LOSS: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_cross_entropy_loss_back(ctx, grad, src0, src1));
            }
            GGML_ASSERT(!src1_needs_grads && "backward pass for labels not implemented");
        } break;
        case GGML_OP_TOPK_TAIL_KL: {
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_topk_tail_kl_back(ctx, grad, src0, src1, src2));
            }
            GGML_ASSERT(!src1_needs_grads && !src2_needs_grads && "backward pass for topk_idx/topk_logp_t not needed");
        } break;
        case GGML_OP_LITTLEBIT_UNPACK: {
            GGML_ASSERT(!src0_needs_grads && "packed 1-bit signs are frozen and not differentiable");
        } break;
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED: {
            // src0 = hidden_states, src1 = lm_head_weight, src2 = labels (sparse int32)
            int32_t chunk_size;
            memcpy(&chunk_size, tensor->op_params, sizeof(int32_t));
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0,
                    ggml_cross_entropy_loss_chunked_back(ctx, grad, src0, src1, src2, chunk_size, /*grad_target=*/0));
            }
            if (src1_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc1,
                    ggml_cross_entropy_loss_chunked_back(ctx, grad, src0, src1, src2, chunk_size, /*grad_target=*/1));
            }
            GGML_ASSERT(!src2_needs_grads && "backward pass for labels not needed");
        } break;
        case GGML_OP_GLU: {
            const enum ggml_glu_op glu_op = ggml_get_glu_op(tensor);
            switch (glu_op) {
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK: {
                    GGML_ASSERT(src1 && "backward pass only implemented for split glu");
                    if (src0_needs_grads) {
                        // d_gate = grad * up * act'(gate)
                        ggml_add_or_set(ctx, cgraph, isrc0, ggml_glu_back(ctx, grad, src0, src1, glu_op, /*grad_target=*/0));
                    }
                    if (src1_needs_grads) {
                        // d_up = grad * act(gate)
                        ggml_add_or_set(ctx, cgraph, isrc1, ggml_glu_back(ctx, grad, src0, src1, glu_op, /*grad_target=*/1));
                    }
                } break;
                default: {
                    GGML_ABORT("unsupported glu op for backward pass: %s", ggml_glu_op_name(glu_op));
                } //break;
            }
        } break;
        case GGML_OP_MUL_MAT_LORA: {
            // src0=W [hidden_in, hidden_out], src1=X [hidden_in, seq_len]
            // src2=A [hidden_in, rank],       src3=B [rank, hidden_out]
            // Forward: dst = W^T @ X + scale * B^T @ (A^T @ X)
            struct ggml_tensor * lora_b = tensor->src[3]; // B
            const size_t isrc3 = lora_b ? ggml_hash_find(hash_set, lora_b) : (size_t) -1;
            const bool src3_needs_grads = lora_b && isrc3 != GGML_HASHSET_FULL
                && ggml_bitset_get(hash_set->used, isrc3) && grads_needed[isrc3];

            float scale;
            memcpy(&scale, tensor->op_params, sizeof(float));

            const bool lora_exact = ggml_mul_mat_get_exact(tensor);   // the forward node asked for chunk-size-invariant / full-F32 matmuls: so do its gradient nodes
            struct ggml_tensor * scaled_grad = ggml_scale(ctx, ggml_grad_rows_contiguous(ctx, grad), scale);

            // Shared intermediate: d_AX = B @ scaled_grad → [rank, seq_len]
            // Using mul_mat(transpose(B), scaled_grad) = B^T^T @ scaled_grad = B @ scaled_grad
            struct ggml_tensor * d_AX = NULL;
            if (src1_needs_grads || src2_needs_grads) {
                d_AX = ggml_mul_mat(ctx, ggml_transpose(ctx, lora_b), scaled_grad);
                if (lora_exact) ggml_prec_set_acc(d_AX, GGML_PREC_F32);
            }

            if (src0_needs_grads) {
                // d_W = out_prod(X, grad) → [hidden_in, hidden_out]
                struct ggml_tensor * d_W = ggml_out_prod(ctx, src1, grad);
                if (lora_exact) ggml_set_op_params_i32(d_W, 0, (int32_t) GGML_PREC_F32);
                ggml_add_or_set(ctx, cgraph, isrc0, d_W);
            }
            if (src1_needs_grads) {
                // d_X = W @ grad + A @ d_AX → [hidden_in, seq_len]
                // Use mul_mat(transpose(W_cast), grad) — avoids materializing full F32 weight.
                // BF16 cast (matching standard MUL_MAT backward) uses tensor cores, 2x smaller than F32.
                const enum ggml_type cast_type = (grad_type == GGML_TYPE_BF16) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
                struct ggml_tensor * w_cast = src0->type == cast_type
                    ? src0 : ggml_cast(ctx, src0, cast_type);
                struct ggml_tensor * d_X_base = ggml_mul_mat(ctx, ggml_transpose(ctx, w_cast), grad);
                struct ggml_tensor * d_X_lora = ggml_mul_mat(ctx, ggml_transpose(ctx, src2), d_AX);
                if (lora_exact) { ggml_prec_set_acc(d_X_base, GGML_PREC_F32); ggml_prec_set_acc(d_X_lora, GGML_PREC_F32); }

                ggml_add_or_set(ctx, cgraph, isrc1, ggml_add(ctx, d_X_base, d_X_lora));
            }
            if (src2_needs_grads) {
                // d_A = out_prod(X, d_AX) → [hidden_in, rank]
                struct ggml_tensor * d_A = ggml_out_prod(ctx, src1, d_AX);
                if (lora_exact) ggml_set_op_params_i32(d_A, 0, (int32_t) GGML_PREC_F32);
                ggml_add_or_set(ctx, cgraph, isrc2, d_A);
            }
            if (src3_needs_grads) {
                // d_B = out_prod(AX, scaled_grad) → [rank, hidden_out]
                // Recompute AX = mul_mat(A, X) → [rank, seq_len]
                struct ggml_tensor * AX = ggml_mul_mat(ctx, src2, src1);
                struct ggml_tensor * d_B = ggml_out_prod(ctx, AX, scaled_grad);
                if (lora_exact) { ggml_prec_set_acc(AX, GGML_PREC_F32); ggml_set_op_params_i32(d_B, 0, (int32_t) GGML_PREC_F32); }
                ggml_add_or_set(ctx, cgraph, isrc3, d_B);
            }
        } break;
        case GGML_OP_ADD_SCALED: {
            // dst = src0 + scale * src1
            // d_src0 = grad, d_src1 = scale * grad
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
            if (src1_needs_grads) {
                float s;
                memcpy(&s, tensor->op_params, sizeof(float));
                ggml_add_or_set(ctx, cgraph, isrc1, ggml_scale(ctx, ggml_grad_rows_contiguous(ctx, grad), s));
            }
        } break;
        case GGML_OP_CLAMP: {
            if (src0_needs_grads) {
                // Straight-through estimator: pass gradient through.
                // Correct for values within bounds (common case for LoRA fine-tuning).
                // The exact gradient is 0 where clamped, but STE works well in practice.
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
        } break;
        case GGML_OP_CONCAT: {
            const int32_t dim = ggml_get_op_params_i32(tensor, 0);
            if (src0_needs_grads) {
                size_t offset = 0;
                struct ggml_tensor * grad_a = ggml_view_4d(ctx, grad,
                    src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                    grad->nb[1], grad->nb[2], grad->nb[3], offset);
                ggml_add_or_set(ctx, cgraph, isrc0, ggml_cont(ctx, grad_a));
            }
            if (src1_needs_grads) {
                size_t offset = src0->ne[dim] * grad->nb[dim];
                struct ggml_tensor * grad_b = ggml_view_4d(ctx, grad,
                    src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                    grad->nb[1], grad->nb[2], grad->nb[3], offset);
                ggml_add_or_set(ctx, cgraph, isrc1, ggml_cont(ctx, grad_b));
            }
        } break;
        case GGML_OP_PAD: {
            if (src0_needs_grads) {
                // Gradient of pad: extract the unpadded region (view of grad with original size)
                ggml_add_or_set(ctx, cgraph, isrc0,
                    ggml_view_4d(ctx, grad,
                        src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                        grad->nb[1], grad->nb[2], grad->nb[3], 0));
            }
        } break;
        case GGML_OP_FILL: {
            // Output is a constant (doesn't depend on input values), no gradient
        } break;
        case GGML_OP_TOP_K:
        case GGML_OP_ARGSORT: {
            // Output is integer indices — non-differentiable, no gradient
        } break;
        case GGML_OP_DSV4_ACTQ: {
            // The fp8 / fp4 activation simulation of DeepSeek V4 is a quantiser (a staircase): its derivative is 0 almost everywhere, which would
            // train nothing. Straight-through estimator, the QAT convention: the gradient passes through unchanged. The result has the shape of src0.
            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0, grad);
            }
        } break;
        case GGML_OP_SPARSE_ATTN: {
            // Forward-only inference op — no gradient implemented
        } break;
        case GGML_OP_SKETCH_TOPK: {
            // Output is integer indices — non-differentiable, no gradient
        } break;
        case GGML_OP_FLASH_ATTN_EXT: {
            struct ggml_tensor * q    = src0;
            struct ggml_tensor * k    = src1;
            struct ggml_tensor * v    = src2;
            struct ggml_tensor * mask = tensor->src[3]; // may be NULL

            float fa_scale, fa_max_bias, fa_logit_softcap;
            memcpy(&fa_scale,          (const float *) tensor->op_params + 0, sizeof(float));
            memcpy(&fa_max_bias,       (const float *) tensor->op_params + 1, sizeof(float));
            memcpy(&fa_logit_softcap,  (const float *) tensor->op_params + 2, sizeof(float));

            // CUDA backward kernel supports F16 K/V natively (halves bandwidth).
            // Only cast quantized types to F32; keep F16 as-is. Q and dO must be F32.
            // Mask must be F32 (backward kernels don't support F16 mask).
            struct ggml_tensor * q_back    = (q->type != GGML_TYPE_F32) ? ggml_cast(ctx, q, GGML_TYPE_F32) : q;
            struct ggml_tensor * k_back    = (k->type == GGML_TYPE_F32 || k->type == GGML_TYPE_F16) ? k : ggml_cast(ctx, k, GGML_TYPE_F32);
            struct ggml_tensor * v_back    = (v->type == GGML_TYPE_F32 || v->type == GGML_TYPE_F16) ? v : ggml_cast(ctx, v, GGML_TYPE_F32);
            struct ggml_tensor * mask_f32  = (mask && mask->type != GGML_TYPE_F32) ? ggml_cast(ctx, mask, GGML_TYPE_F32) : mask;

            struct ggml_tensor * flash_grad = ggml_flash_attn_ext_back(
                ctx, q_back, k_back, v_back, grad, mask_f32, fa_scale, fa_max_bias, fa_logit_softcap);

            // Create LSE tensor for forward → backward communication.
            // The forward FA kernel writes LSE as a side-effect; backward reads it
            // to compute P = exp(S - LSE) directly, eliminating Phase A KV iteration.
            struct ggml_tensor * lse = ggml_new_tensor_1d(ctx, GGML_TYPE_F32,
                q->ne[1] * q->ne[2] * q->ne[3]);  // N * n_heads * batch
            ggml_set_output(lse);  // prevent allocator from reusing this buffer

            // Set LSE on forward FA op so forward kernel writes to it as side-effect.
            // The allocator sees lse as a dependency and ensures it's allocated before forward runs.
            tensor->src[5] = lse;

            // Pass forward output O so backward can precompute Di = rowsum(dO * O)
            // without iterating KV tiles. The allocator sees this dependency and keeps O alive.
            flash_grad->src[5] = tensor;
            flash_grad->src[6] = lse;  // LSE from forward for P = exp(S - LSE)

            // extract dQ, dK, dV from concatenated 1D result via views
            const int64_t elem_q = ggml_nelements(q);
            const int64_t elem_k = ggml_nelements(k);
            const size_t tsize = sizeof(float);
            const size_t offs_q = 0;
            const size_t offs_k = GGML_PAD(elem_q * tsize, GGML_MEM_ALIGN);
            const size_t offs_v = offs_k + GGML_PAD(elem_k * tsize, GGML_MEM_ALIGN);

            if (src0_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc0,
                    ggml_view_4d(ctx, flash_grad,
                        q->ne[0], q->ne[1], q->ne[2], q->ne[3],
                        q->ne[0]*tsize,
                        q->ne[0]*q->ne[1]*tsize,
                        q->ne[0]*q->ne[1]*q->ne[2]*tsize, offs_q));
            }
            if (src1_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc1,
                    ggml_view_4d(ctx, flash_grad,
                        k->ne[0], k->ne[1], k->ne[2], k->ne[3],
                        k->ne[0]*tsize,
                        k->ne[0]*k->ne[1]*tsize,
                        k->ne[0]*k->ne[1]*k->ne[2]*tsize, offs_k));
            }
            if (src2_needs_grads) {
                ggml_add_or_set(ctx, cgraph, isrc2,
                    ggml_view_4d(ctx, flash_grad,
                        v->ne[0], v->ne[1], v->ne[2], v->ne[3],
                        v->ne[0]*tsize,
                        v->ne[0]*v->ne[1]*tsize,
                        v->ne[0]*v->ne[1]*v->ne[2]*tsize, offs_v));
            }
        } break;
        case GGML_OP_CUMSUM: {
            // cumsum backward: d_x[j] = sum(grad[j..N-1]) (suffix sum along dim 0)
            // suffix_sum = total_sum - cumsum(grad) + grad
            if (src0_needs_grads) {
                struct ggml_tensor * cs = ggml_cumsum(ctx, grad);
                struct ggml_tensor * total = ggml_sum_rows(ctx, grad);       // [1, ne1, ne2, ne3]
                struct ggml_tensor * total_rep = ggml_repeat(ctx, total, grad); // broadcast to grad shape
                // suffix_sum[j] = total - cs[j] + grad[j]
                struct ggml_tensor * suffix = ggml_add(ctx, ggml_sub(ctx, total_rep, cs), grad);
                ggml_add_or_set(ctx, cgraph, isrc0, suffix);
            }
        } break;
        case GGML_OP_SSM_CONV: {
            // SSM_CONV backward: depthwise 1D convolution
            // Forward: dst[d,t,s] = sum_{k=0}^{dc-1} sx[t+k,d,s] * c[k,d]
            // Backward for sx (src0): d_sx[j,d,s] = sum_{t: 0<=j-t<dc} grad[d,t,s] * c[j-t,d]
            //   This is a "full" correlation of grad with c (zero-padded)
            // Backward for c (src1):  d_c[k,d] = sum_{t,s} grad[d,t,s] * sx[t+k,d,s]
            if (src0_needs_grads || src1_needs_grads) {
                // Use dedicated SSM_CONV_BACK op
                struct ggml_tensor * back = ggml_ssm_conv_back(ctx, grad, src0, src1);
                if (src0_needs_grads) {
                    // d_sx is the first part of the output (contiguous within the packed buffer)
                    // Use correct row strides for [ncs, d_inner, n_s], NOT the 1D backing tensor's strides
                    struct ggml_tensor * d_sx = ggml_view_3d(ctx, back,
                        src0->ne[0], src0->ne[1], src0->ne[2],
                        src0->ne[0] * sizeof(float),
                        src0->ne[0] * src0->ne[1] * sizeof(float), 0);
                    ggml_add_or_set(ctx, cgraph, isrc0, d_sx);
                }
                if (src1_needs_grads) {
                    // d_c is stored after d_sx
                    size_t offset = ggml_nbytes(src0);
                    // align to GGML_MEM_ALIGN
                    offset = GGML_PAD(offset, GGML_MEM_ALIGN);
                    struct ggml_tensor * d_c = ggml_view_2d(ctx, back,
                        src1->ne[0], src1->ne[1],
                        src1->ne[0] * sizeof(float), offset);
                    ggml_add_or_set(ctx, cgraph, isrc1, d_c);
                }
            }
        } break;
        case GGML_OP_SOLVE_TRI: {
            // SOLVE_TRI backward: AX = B, X = solve_tri(A, B)
            // d_B = solve_tri(A^T, grad)  [A^T is upper triangular]
            // d_A = -out_prod(d_B, X)  (only lower triangular part matters)
            if (src0_needs_grads || src1_needs_grads) {
                // d_B = solve(A^T, grad) = solve_tri_upper(A^T, grad)
                struct ggml_tensor * At = ggml_cont(ctx, ggml_transpose(ctx, src0));
                struct ggml_tensor * d_B = ggml_solve_tri(ctx, At, grad, /*left=*/true, /*lower=*/false, /*uni=*/false);
                if (src1_needs_grads) {
                    ggml_add_or_set(ctx, cgraph, isrc1, d_B);
                }
                if (src0_needs_grads) {
                    // d_A = -d_B X^T, summed over the right-hand-side column index, which is ggml dim 0: dA[j, i] = -sum_c X[c, j] dB[c, i] = -mul_mat(X, dB).
                    // (ggml_out_prod contracts dim 1, the ROW index, which is a different matrix: it was only right for a single right-hand-side column.)
                    // The kernel reads one triangle of A (the diagonal included), so only that triangle receives gradient; the other one must be zero for a consumer that
                    // does not mask it (the GDN chunk solve multiplies by a mask, other callers might not).
                    struct ggml_tensor * d_A = ggml_scale(ctx, ggml_mul_mat(ctx, tensor, d_B), -1.0f);
                    const bool lower = ggml_get_op_params_i32(tensor, 0) != 0;
                    struct ggml_tensor * tri = ggml_tri(ctx, ggml_fill(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, src0->ne[0], src0->ne[1]), 1.0f),
                                                        lower ? GGML_TRI_TYPE_LOWER_DIAG : GGML_TRI_TYPE_UPPER_DIAG);
                    ggml_add_or_set(ctx, cgraph, isrc0, ggml_mul(ctx, d_A, tri));
                }
            }
        } break;
        case GGML_OP_CUSTOM: {
            // a custom op has a backward only when its forward callback registered one (ggml_custom_op_register_backward); otherwise this is the
            // old abort. The callback is asked once per source that needs a gradient and builds the gradient of that source.
            ggml_custom_backward_t bwd = ggml_custom_op_backward_of(tensor);
            GGML_ASSERT(bwd && "backward pass for a GGML_OP_CUSTOM node whose callback has no registered backward (ggml_custom_op_register_backward)");
            struct ggml_custom_op_params cparams_;
            memcpy(&cparams_, tensor->op_params, sizeof(cparams_));
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (!cgraph->nodes[i]->src[j]) {
                    continue;
                }
                // the hash index of the ORIGINAL source (the checkpoint remapping above only changes what the backward ops read)
                const size_t ioj = ggml_hash_find(hash_set, cgraph->nodes[i]->src[j]);
                if (ioj == GGML_HASHSET_FULL || !ggml_bitset_get(hash_set->used, ioj) || !grads_needed[ioj]) {
                    continue;
                }
                struct ggml_tensor * gj = bwd(ctx, tensor, grad, j, cparams_.userdata);
                if (gj) {
                    ggml_add_or_set(ctx, cgraph, ioj, gj);
                }
            }
        } break;
        case GGML_OP_KV_2KB_ENCODE:
        case GGML_OP_KV_2KB_ATTN:
        case GGML_OP_NONE: {
            // noop
        } break;
        case GGML_OP_COUNT:
        default: {
            GGML_ABORT("%s: unsupported ggml op for backward pass: %s\n", __func__, ggml_op_name(tensor->op));
        } //break;
    }

    if (src0_needs_grads && !ggml_are_same_shape(src0, cgraph->grads[isrc0])) {
        fprintf(stderr, "%s: grad shape mismatch for src0 of op %s: "
                "src0=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] "
                "grad=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]\n",
                __func__, ggml_op_name(tensor->op),
                src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3],
                cgraph->grads[isrc0]->ne[0], cgraph->grads[isrc0]->ne[1],
                cgraph->grads[isrc0]->ne[2], cgraph->grads[isrc0]->ne[3]);
    }
    GGML_ASSERT(!src0_needs_grads || ggml_are_same_shape(src0, cgraph->grads[isrc0]));
    if (src1_needs_grads && !ggml_are_same_shape(src1, cgraph->grads[isrc1])) {
        fprintf(stderr, "%s: grad shape mismatch for src1 of op %s: "
                "src1=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] "
                "grad=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "]\n",
                __func__, ggml_op_name(tensor->op),
                src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3],
                cgraph->grads[isrc1]->ne[0], cgraph->grads[isrc1]->ne[1],
                cgraph->grads[isrc1]->ne[2], cgraph->grads[isrc1]->ne[3]);
    }
    GGML_ASSERT(!src1_needs_grads || ggml_are_same_shape(src1, cgraph->grads[isrc1]));
    GGML_ASSERT(!src2_needs_grads || ggml_are_same_shape(src2, cgraph->grads[isrc2]));
}

static size_t ggml_visit_parents_graph(struct ggml_cgraph * cgraph, struct ggml_tensor * node, bool compute) {
    if (node->op != GGML_OP_NONE && compute) {
        node->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }

    const size_t node_hash_pos = ggml_hash_find(&cgraph->visited_hash_set, node);
    GGML_ASSERT(node_hash_pos != GGML_HASHSET_FULL);

    if (ggml_bitset_get(cgraph->visited_hash_set.used, node_hash_pos)) {
        // already visited

        if (compute) {
            // update the compute flag regardless
            for (int i = 0; i < GGML_MAX_SRC; ++i) {
                struct ggml_tensor * src = node->src[i];
                if (src && ((src->flags & GGML_TENSOR_FLAG_COMPUTE) == 0)) {
                    ggml_visit_parents_graph(cgraph, src, true);
                }
            }
        }

        return node_hash_pos;
    }

    // This is the first time we see this node in the current graph.
    cgraph->visited_hash_set.keys[node_hash_pos] = node;
    ggml_bitset_set(cgraph->visited_hash_set.used, node_hash_pos);
    cgraph->use_counts[node_hash_pos] = 0;

    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        const int k =
            (cgraph->order == GGML_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT) ? i :
            (cgraph->order == GGML_CGRAPH_EVAL_ORDER_RIGHT_TO_LEFT) ? (GGML_MAX_SRC-1-i) :
            /* unknown order, just fall back to using i */ i;

        struct ggml_tensor * src = node->src[k];
        if (src) {
            const size_t src_hash_pos = ggml_visit_parents_graph(cgraph, src, compute);

            // Update the use count for this operand.
            cgraph->use_counts[src_hash_pos]++;
        }
    }

    if (node->op == GGML_OP_NONE && !(node->flags & GGML_TENSOR_FLAG_PARAM)) {
        // reached a leaf node, not part of the gradient graph (e.g. a constant)
        GGML_ASSERT(cgraph->n_leafs < cgraph->size);

        if (strlen(node->name) == 0) {
            ggml_format_name(node, "leaf_%d", cgraph->n_leafs);
        }

        cgraph->leafs[cgraph->n_leafs] = node;
        cgraph->n_leafs++;
    } else {
        GGML_ASSERT(cgraph->n_nodes < cgraph->size);

        if (strlen(node->name) == 0) {
            ggml_format_name(node, "node_%d", cgraph->n_nodes);
        }

        cgraph->nodes[cgraph->n_nodes] = node;
        cgraph->n_nodes++;
    }

    return node_hash_pos;
}

static void ggml_build_forward_impl(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor, bool expand, bool compute) {
    if (!expand) {
        // TODO: this branch isn't accessible anymore, maybe move this to ggml_build_forward_expand
        ggml_graph_clear(cgraph);
    }

    const int n_old = cgraph->n_nodes;

    ggml_visit_parents_graph(cgraph, tensor, compute);

    const int n_new = cgraph->n_nodes - n_old;
    GGML_PRINT_DEBUG("%s: visited %d new nodes\n", __func__, n_new);

    if (n_new > 0) {
        // the last added node should always be starting point
        GGML_ASSERT(cgraph->nodes[cgraph->n_nodes - 1] == tensor);
    }
}

struct ggml_tensor * ggml_build_forward_select(
        struct ggml_cgraph  * cgraph,
        struct ggml_tensor ** tensors,
        int                   n_tensors,
        int                   idx) {
    GGML_ASSERT(idx >= 0 && idx < n_tensors);

    for (int i = 0; i < n_tensors; i++) {
        ggml_build_forward_impl(cgraph, tensors[i], true, i == idx ? true : false);
    }

    return tensors[idx];
}

void ggml_build_forward_expand(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    ggml_build_forward_impl(cgraph, tensor, true, true);
}

void ggml_build_forward_order(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    ggml_build_forward_impl(cgraph, tensor, true, false);
}

void ggml_build_backward_expand(
        struct ggml_context *  ctx,
        struct ggml_cgraph  *  cgraph,
        struct ggml_tensor  ** grad_accs,
        enum   ggml_type       grad_type,
        struct ggml_tensor  ** bf16_cache) {
    GGML_ASSERT(cgraph->n_nodes > 0);
    GGML_ASSERT(cgraph->grads);
    GGML_ASSERT(cgraph->grad_accs);

    const int n_nodes_f = cgraph->n_nodes;

    memset(cgraph->grads,     0, cgraph->visited_hash_set.size*sizeof(struct ggml_tensor *));
    memset(cgraph->grad_accs, 0, cgraph->visited_hash_set.size*sizeof(struct ggml_tensor *));
    bool * grads_needed = (bool *) calloc(cgraph->visited_hash_set.size, sizeof(bool));

    {
        bool any_params = false;
        bool any_loss   = false;
        for (int i = 0; i < n_nodes_f; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];
            any_params = any_params || (node->flags & GGML_TENSOR_FLAG_PARAM);
            any_loss   = any_loss   || (node->flags & GGML_TENSOR_FLAG_LOSS);
        }
        GGML_ASSERT(any_params && "no trainable parameters found, did you forget to call ggml_set_param?");
        GGML_ASSERT(any_loss && "no training loss found, did you forget to call ggml_set_loss?");
    }

    // Auto-create BF16 cache for frozen quantized weights used in MUL_MAT backward.
    // Creates BF16 leaf tensors (no CAST op) that share the weight's data layout.
    // Disabled by default: the leaf is created in ctx_compute (reset per step) but
    // the llama-context fill code expects it to persist, so the scheduler
    // can't assign it a buffer and graph allocation aborts.  The fallback path
    // (per-step ggml_cast) is functionally correct and ~7% slower; opt-in via
    // LLAMA_BF16_SHADOW=1 once the lifetime issue is fixed.
    bool bf16_cache_owned = false;
    const char * env_bf16_shadow = getenv("LLAMA_BF16_SHADOW");
    const bool bf16_shadow_enabled = env_bf16_shadow && env_bf16_shadow[0] == '1';
    if (bf16_shadow_enabled && !bf16_cache && grad_type == GGML_TYPE_BF16) {
        bf16_cache = (struct ggml_tensor **) calloc(cgraph->visited_hash_set.size, sizeof(struct ggml_tensor *));
        bf16_cache_owned = true;

        for (int i = 0; i < n_nodes_f; ++i) {
            struct ggml_tensor * node = cgraph->nodes[i];
            if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_LORA) {
                continue;
            }
            struct ggml_tensor * w = node->src[0];
            if (!w || w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_BF16) {
                continue;
            }
            if (w->flags & GGML_TENSOR_FLAG_PARAM) {
                continue;  // trainable weight — must cast fresh each step
            }
            const size_t h = ggml_hash_find(&cgraph->visited_hash_set, w);
            if (h == GGML_HASHSET_FULL || bf16_cache[h]) {
                continue;  // not in hash set or already cached
            }
            struct ggml_tensor * w_bf16 = ggml_new_tensor(ctx, GGML_TYPE_BF16, GGML_MAX_DIMS, w->ne);
            ggml_set_output(w_bf16);
            ggml_set_name(w_bf16, "bf16_shadow");
            bf16_cache[h] = w_bf16;
        }
    }

    for (int i = 0; i < n_nodes_f; ++i) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if (node->type == GGML_TYPE_I32) {
            continue;
        }

        bool node_needs_grad = (node->flags & GGML_TENSOR_FLAG_PARAM) || (node->flags & GGML_TENSOR_FLAG_LOSS);
        bool ignore_src[GGML_MAX_SRC] = {false};
        switch (node->op) {
            // gradients in node->src[0] for one reason or another have no effect on output gradients
            case GGML_OP_IM2COL:      // only used for its shape
            case GGML_OP_IM2COL_BACK: // same as IM2COL
            case GGML_OP_FILL:        // output is constant, doesn't depend on input values
                ignore_src[0] = true;
                break;
            case GGML_OP_UNARY: {
                const enum ggml_unary_op uop = ggml_get_unary_op(node);
                // SGN and STEP unary ops are piecewise constant
                if (uop == GGML_UNARY_OP_SGN || uop == GGML_UNARY_OP_STEP) {
                    ignore_src[0] = true;
                }
            } break;

            // gradients in node->src[1] for one reason or another have no effect on output gradients
            case GGML_OP_CPY:           // gradients in CPY target are irrelevant
            case GGML_OP_GET_ROWS:      // row indices not differentiable
            case GGML_OP_GET_ROWS_BACK: // same as for GET_ROWS
            case GGML_OP_SET_ROWS:      // row indices not differentiable
            case GGML_OP_ROPE:          // positions not differentiable
                ignore_src[1] = true;
                break;

            // gradients in node->src[2] for one reason or another have no effect on output gradients
            case GGML_OP_MUL_MAT_ID:   // expert indices not differentiable
                ignore_src[2] = true;
                break;

            // sparse attention: indices (src[3]) are not differentiable
            case GGML_OP_SPARSE_ATTN:
                ignore_src[3] = true;
                break;

            // sketch top-K: integer-output op, no inputs are differentiable
            case GGML_OP_SKETCH_TOPK:
                ignore_src[0] = true;
                ignore_src[1] = true;
                ignore_src[2] = true;
                break;

            case GGML_OP_LITTLEBIT_UNPACK:
                ignore_src[0] = true;
                break;

            case GGML_OP_TOPK_TAIL_KL:
                ignore_src[1] = true;
                ignore_src[2] = true;
                break;

            // flash attention: mask (src[3]), sinks (src[4]), LSE (src[5]) are not differentiable
            case GGML_OP_FLASH_ATTN_EXT:
                ignore_src[3] = true;
                ignore_src[4] = true;
                ignore_src[5] = true;
                break;

            default:
                break;
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (!node->src[j] || ignore_src[j] || !grads_needed[ggml_hash_find(&cgraph->visited_hash_set, node->src[j])]) {
                continue;
            }
            GGML_ASSERT(node->src[j]->type == GGML_TYPE_F32 || node->src[j]->type == GGML_TYPE_F16 || node->src[j]->type == GGML_TYPE_BF16);
            node_needs_grad = true;
            break;
        }
        if (!node_needs_grad) {
            continue;
        }

        // inplace operations are currently not supported
        GGML_ASSERT(!node->view_src || node->op == GGML_OP_CPY || node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_VIEW ||
            node->op == GGML_OP_RESHAPE || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE);

        const size_t ihash = ggml_hash_find(&cgraph->visited_hash_set, node);
        GGML_ASSERT(ihash != GGML_HASHSET_FULL);
        GGML_ASSERT(ggml_bitset_get(cgraph->visited_hash_set.used, ihash));
        if (grad_accs && grad_accs[i]) {
            cgraph->grad_accs[ihash] = grad_accs[i];
            cgraph->grads[ihash]     = cgraph->grad_accs[ihash];
        } else if (node->flags & GGML_TENSOR_FLAG_LOSS) {
            // loss tensors always need a gradient accumulator
            cgraph->grad_accs[ihash] = ggml_new_tensor(ctx, GGML_TYPE_F32, GGML_MAX_DIMS, node->ne);
            cgraph->grads[ihash]     = cgraph->grad_accs[ihash];
        }
        grads_needed[ihash] = true;
    }

    // Gradient checkpointing: allocate recomputation map if any checkpoint flags are set.
    // ggml_compute_backward lazily builds recomputed tensor clones via ggml_recomp_ensure,
    // which caches them in recomp_map. This allows the allocator to free original forward
    // activations early (since backward ops reference clones, not originals).
    struct ggml_tensor ** recomp_map = NULL;
    {
        bool has_checkpoints = false;
        for (int i = 0; i < n_nodes_f; ++i) {
            if (cgraph->nodes[i]->flags & GGML_TENSOR_FLAG_CHECKPOINT) {
                has_checkpoints = true;
                break;
            }
        }
        if (has_checkpoints) {
            recomp_map = (struct ggml_tensor **) calloc(cgraph->visited_hash_set.size, sizeof(struct ggml_tensor *));
        }
    }

    for (int i = n_nodes_f - 1; i >= 0; --i) {
        // inplace operations to add gradients are not created by ggml_compute_backward except for gradient accumulation
        // use allocator to automatically make inplace operations
        ggml_compute_backward(ctx, cgraph, i, grads_needed, recomp_map, grad_type, bf16_cache);
    }

    free(recomp_map);
    free(grads_needed);
    if (bf16_cache_owned) {
        free(bf16_cache);
    }
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {
    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

static size_t ggml_graph_nbytes(size_t size, bool grads) {
    size_t hash_size = ggml_hash_size(size * 2);
    void * p = (char *) 1024; // workaround for ubsan error "applying non-zero offset X to null pointer"
    incr_ptr_aligned(&p, sizeof(struct ggml_cgraph), 1);
    incr_ptr_aligned(&p, size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // nodes
    incr_ptr_aligned(&p, size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // leafs
    incr_ptr_aligned(&p, hash_size * sizeof(int32_t), sizeof(int32_t)); // use_counts
    incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // hash keys
    if (grads) {
        incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // grads
        incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)); // grad_accs
    }
    incr_ptr_aligned(&p, ggml_bitset_size(hash_size) * sizeof(ggml_bitset_t), sizeof(ggml_bitset_t));

    size_t nbytes = (size_t) p;
    return nbytes - 1024;
}

size_t ggml_graph_overhead_custom(size_t size, bool grads) {
    return GGML_OBJECT_SIZE + GGML_PAD(ggml_graph_nbytes(size, grads), GGML_MEM_ALIGN);
}

size_t ggml_graph_overhead(void) {
    return ggml_graph_overhead_custom(GGML_DEFAULT_GRAPH_SIZE, false);
}

struct ggml_cgraph * ggml_new_graph_custom(struct ggml_context * ctx, size_t size, bool grads) {
    const size_t obj_size = ggml_graph_nbytes(size, grads);
    struct ggml_object * obj = ggml_new_object(ctx, GGML_OBJECT_TYPE_GRAPH, obj_size);
    struct ggml_cgraph * cgraph = (struct ggml_cgraph *) ((char *) ctx->mem_buffer + obj->offs);

    // the size of the hash table is doubled since it needs to hold both nodes and leafs
    size_t hash_size = ggml_hash_size(size * 2);

    void * p = cgraph + 1;

    struct ggml_tensor ** nodes_ptr      =         incr_ptr_aligned(&p, size      * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    struct ggml_tensor ** leafs_ptr      =         incr_ptr_aligned(&p, size      * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    int32_t             * use_counts_ptr =         incr_ptr_aligned(&p, hash_size * sizeof(int32_t), sizeof(int32_t));
    struct ggml_tensor ** hash_keys_ptr  =         incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *));
    struct ggml_tensor ** grads_ptr      = grads ? incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)) : NULL;
    struct ggml_tensor ** grad_accs_ptr  = grads ? incr_ptr_aligned(&p, hash_size * sizeof(struct ggml_tensor *), sizeof(struct ggml_tensor *)) : NULL;

    ggml_bitset_t * hash_used = incr_ptr_aligned(&p, ggml_bitset_size(hash_size) * sizeof(ggml_bitset_t), sizeof(ggml_bitset_t));

    // check that we allocated the correct amount of memory
    assert(obj_size == (size_t)((char *)p - (char *)cgraph));

    *cgraph = (struct ggml_cgraph) {
        /*.size         =*/ size,
        /*.n_nodes      =*/ 0,
        /*.n_leafs      =*/ 0,
        /*.nodes        =*/ nodes_ptr,
        /*.grads        =*/ grads_ptr,
        /*.grad_accs    =*/ grad_accs_ptr,
        /*.leafs        =*/ leafs_ptr,
        /*.use_counts   =*/ use_counts_ptr,
        /*.hash_table   =*/ { hash_size, hash_used, hash_keys_ptr },
        /*.order        =*/ GGML_CGRAPH_EVAL_ORDER_LEFT_TO_RIGHT,
        /*.uid          =*/ 0,
    };

    ggml_hash_set_reset(&cgraph->visited_hash_set);
    if (grads) {
        memset(cgraph->grads,     0, hash_size*sizeof(struct ggml_tensor *));
        memset(cgraph->grad_accs, 0, hash_size*sizeof(struct ggml_tensor *));
    }

    return cgraph;
}

struct ggml_cgraph * ggml_new_graph(struct ggml_context * ctx) {
    return ggml_new_graph_custom(ctx, GGML_DEFAULT_GRAPH_SIZE, false);
}

struct ggml_cgraph ggml_graph_view(struct ggml_cgraph * cgraph0, int i0, int i1) {
    struct ggml_cgraph cgraph = {
        /*.size             =*/ 0,
        /*.n_nodes          =*/ i1 - i0,
        /*.n_leafs          =*/ 0,
        /*.nodes            =*/ cgraph0->nodes + i0,
        /*.grads            =*/ NULL, // gradients would need visited_hash_set
        /*.grad_accs        =*/ NULL,
        /*.leafs            =*/ NULL,
        /*.use_counts       =*/ cgraph0->use_counts,
        /*.visited_hash_set =*/ cgraph0->visited_hash_set,
        /*.order            =*/ cgraph0->order,
        /*.uid              =*/ 0
    };

    return cgraph;
}

void ggml_graph_cpy(struct ggml_cgraph * src, struct ggml_cgraph * dst) {
    GGML_ASSERT(dst->size >= src->n_leafs);
    GGML_ASSERT(dst->size >= src->n_nodes);
    GGML_ASSERT(dst->visited_hash_set.size >= src->visited_hash_set.size);

    dst->n_leafs = src->n_leafs;
    dst->n_nodes = src->n_nodes;
    dst->order   = src->order;

    for (int i = 0; i < src->n_leafs; ++i) {
        dst->leafs[i] = src->leafs[i];
    }

    for (int i = 0; i < src->n_nodes; ++i) {
        dst->nodes[i] = src->nodes[i];
    }

    for (size_t i = 0; i < src->visited_hash_set.size; ++i) {
        // copy all hashset keys (tensors) that are in use
        if (ggml_bitset_get(src->visited_hash_set.used, i)) {
            size_t new_hash_pos = ggml_hash_insert(&dst->visited_hash_set, src->visited_hash_set.keys[i]);
            dst->use_counts[new_hash_pos] = src->use_counts[i];
        }
    }

    if (dst->grads) {
        memset(dst->grads,     0, dst->visited_hash_set.size*sizeof(struct ggml_tensor *));
        memset(dst->grad_accs, 0, dst->visited_hash_set.size*sizeof(struct ggml_tensor *));
    }
    if (src->grads) {
        GGML_ASSERT(dst->grads     != NULL);
        GGML_ASSERT(dst->grad_accs != NULL);
        for (int i = 0; i < src->n_nodes; ++i) {
            const size_t igrad_src = ggml_hash_find(&src->visited_hash_set, src->nodes[i]);
            const size_t igrad_dst = ggml_hash_find(&dst->visited_hash_set, dst->nodes[i]);

            GGML_ASSERT(igrad_src != GGML_HASHSET_FULL);
            GGML_ASSERT(ggml_bitset_get(src->visited_hash_set.used, igrad_src));
            GGML_ASSERT(igrad_dst != GGML_HASHSET_FULL);
            GGML_ASSERT(ggml_bitset_get(dst->visited_hash_set.used, igrad_dst));

            dst->grads[igrad_dst]     = src->grads[igrad_src];
            dst->grad_accs[igrad_dst] = src->grad_accs[igrad_src];
        }
    }
}

struct ggml_cgraph * ggml_graph_dup(struct ggml_context * ctx, struct ggml_cgraph * cgraph, bool force_grads) {
    struct ggml_cgraph * result = ggml_new_graph_custom(ctx, cgraph->size, cgraph->grads || force_grads);
    ggml_graph_cpy(cgraph, result);
    return result;
}

struct ggml_tensor * ggml_set_zero(struct ggml_tensor * tensor) {
    if (ggml_is_empty(tensor)) {
        return tensor;
    }
    if (tensor->buffer) {
        ggml_backend_tensor_memset(tensor, 0, 0, ggml_nbytes(tensor));
    } else {
        GGML_ASSERT(tensor->data);
        memset(tensor->data, 0, ggml_nbytes(tensor));
    }
    return tensor;
}

void ggml_graph_reset(struct ggml_cgraph * cgraph) {
    if (!cgraph) {
        return;
    }
    GGML_ASSERT(cgraph->grads != NULL);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node     = cgraph->nodes[i];
        struct ggml_tensor * grad_acc = ggml_graph_get_grad_acc(cgraph, node);

        if (node->op == GGML_OP_OPT_STEP_EX) {
            // clear the state (and re-seed a master copy from the parameter on the next step: the optimizer's job, see ggml_opt_reset)
            for (int k = 4; k < 8; ++k) {
                if (node->src[k]) {
                    ggml_set_zero(node->src[k]);
                }
            }
        }
        if (node->op == GGML_OP_OPT_STEP_ADAMW) {
            // clear momenta
            ggml_set_zero(node->src[2]);
            ggml_set_zero(node->src[3]);
        }

        // initial gradients of loss should be 1, 0 otherwise
        if (grad_acc) {
            if (node->flags & GGML_TENSOR_FLAG_LOSS) {
                GGML_ASSERT(grad_acc->type == GGML_TYPE_F32);
                GGML_ASSERT(ggml_is_scalar(grad_acc));

                const float onef = 1.0f;
                if (grad_acc->buffer) {
                    ggml_backend_tensor_set(grad_acc, &onef, 0, sizeof(float));
                } else {
                    GGML_ASSERT(grad_acc->data);
                    *((float *) grad_acc->data) = onef;
                }
            } else {
                ggml_set_zero(grad_acc);
            }
        }
    }
}

void ggml_graph_clear(struct ggml_cgraph * cgraph) {
    cgraph->n_leafs = 0;
    cgraph->n_nodes = 0;
    ggml_hash_set_reset(&cgraph->visited_hash_set);
}

int ggml_graph_size(struct ggml_cgraph * cgraph) {
    return cgraph->size;
}

struct ggml_tensor * ggml_graph_node(struct ggml_cgraph * cgraph, int i) {
    if (i < 0) {
        GGML_ASSERT(cgraph->n_nodes + i >= 0);
        return cgraph->nodes[cgraph->n_nodes + i];
    }

    GGML_ASSERT(i < cgraph->n_nodes);
    return cgraph->nodes[i];
}

struct ggml_tensor ** ggml_graph_nodes(struct ggml_cgraph * cgraph) {
    return cgraph->nodes;
}

int ggml_graph_n_nodes(struct ggml_cgraph * cgraph) {
    return cgraph->n_nodes;
}

void ggml_graph_add_node(struct ggml_cgraph * cgraph, struct ggml_tensor * tensor) {
    GGML_ASSERT(cgraph->size > cgraph->n_nodes);
    cgraph->nodes[cgraph->n_nodes] = tensor;
    cgraph->n_nodes++;
}

struct ggml_tensor * ggml_graph_get_tensor(const struct ggml_cgraph * cgraph, const char * name) {
    for (int i = 0; i < cgraph->n_leafs; i++) {
        struct ggml_tensor * leaf = cgraph->leafs[i];

        if (strcmp(leaf->name, name) == 0) {
            return leaf;
        }
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        if (strcmp(node->name, name) == 0) {
            return node;
        }
    }

    return NULL;
}

struct ggml_tensor * ggml_graph_get_grad(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    const size_t igrad = ggml_hash_find(&cgraph->visited_hash_set, node);
    return igrad != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, igrad) && cgraph->grads ? cgraph->grads[igrad] : NULL;
}

struct ggml_tensor * ggml_graph_get_grad_acc(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    const size_t igrad = ggml_hash_find(&cgraph->visited_hash_set, node);
    return igrad != GGML_HASHSET_FULL && ggml_bitset_get(cgraph->visited_hash_set.used, igrad) && cgraph->grad_accs ? cgraph->grad_accs[igrad] : NULL;
}

void ggml_graph_print(const struct ggml_cgraph * cgraph) {
    GGML_LOG_INFO("=== GRAPH ===\n");

    GGML_LOG_INFO("n_nodes = %d\n", cgraph->n_nodes);
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        GGML_LOG_INFO(" - %3d: [ %5" PRId64 ", %5" PRId64 ", %5" PRId64 "] %16s %s\n",
                i,
                node->ne[0], node->ne[1], node->ne[2],
                ggml_op_name(node->op), (node->flags & GGML_TENSOR_FLAG_PARAM) ? "x" :
                      ggml_graph_get_grad(cgraph, node) ? "g" : " ");
    }

    GGML_LOG_INFO("n_leafs = %d\n", cgraph->n_leafs);
    for (int i = 0; i < cgraph->n_leafs; i++) {
        struct ggml_tensor * node = cgraph->leafs[i];

        GGML_LOG_INFO(" - %3d: [ %5" PRId64 ", %5" PRId64 "] %8s %16s\n",
                i,
                node->ne[0], node->ne[1],
                ggml_op_name(node->op),
                ggml_get_name(node));
    }

    GGML_LOG_INFO("========================================\n");
}

static int ggml_node_list_find_tensor(const struct ggml_cgraph * cgraph,
                                      const int *                idxs,
                                      int                        count,
                                      const struct ggml_tensor * tensor) {
    GGML_ASSERT(cgraph && idxs);
    for (int i = 0; i < count; ++i) {
        const int node_idx = idxs[i];

        if (node_idx >= cgraph->n_nodes) {
            return -1;
        }
        if (cgraph->nodes[node_idx] == tensor) {
            return i;
        }
    }
    return -1;
}

static bool ggml_is_constant(const struct ggml_tensor * tensor) {
    return tensor->buffer != NULL && ggml_backend_buffer_get_usage(tensor->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && (tensor->flags & GGML_TENSOR_FLAG_PARAM) == 0;
}

bool ggml_can_fuse_subgraph_ext(const struct ggml_cgraph * cgraph,
                                const int *                node_idxs,
                                int                        count,
                                const enum ggml_op *       ops,
                                const int *                outputs,
                                int                        num_outputs) {
    GGML_ASSERT(outputs && num_outputs > 0);

    for (int i = 0; i < count; ++i) {
        if (node_idxs[i] >= cgraph->n_nodes) {
            return false;
        }

        const struct ggml_tensor * node = cgraph->nodes[node_idxs[i]];

        if (node->op != ops[i]) {
            return false;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }

        if (ggml_node_list_find_tensor(cgraph, outputs, num_outputs, node) != -1) {
            continue;
        }

        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }

        int subgraph_uses = 0;
        for (int j = i; j < count; ++j) {
            const struct ggml_tensor * other_node = cgraph->nodes[node_idxs[j]];
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; src_idx++) {
                if (other_node->src[src_idx] == node) {
                    subgraph_uses++;
                }
            }
        }

        if (subgraph_uses != ggml_node_get_use_count(cgraph, node_idxs[i])) {
            return false;
        }

        // if node is a view, check if the view_src and all its parent view_srcs are within the subgraph.
        // external view sources are allowed only for weight tensors, which are constant for this graph execution.
        struct ggml_tensor * view_src = node->view_src;
        while (view_src) {
            if (ggml_node_list_find_tensor(cgraph, node_idxs, count, view_src) == -1 && !ggml_is_constant(view_src)) {
                return false;
            }
            view_src = view_src->view_src;
        }
    }

    return true;
}

// check if node is part of the graph
static bool ggml_graph_find(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    if (cgraph == NULL) {
        return true;
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        if (cgraph->nodes[i] == node) {
            return true;
        }
    }

    return false;
}

static struct ggml_tensor * ggml_graph_get_parent(const struct ggml_cgraph * cgraph, const struct ggml_tensor * node) {
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * parent = cgraph->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(cgraph, parent);

        if (grad == node) {
            return parent;
        }
    }

    return NULL;
}

static void ggml_graph_dump_dot_node_edge(FILE * fp, const struct ggml_cgraph * gb, struct ggml_tensor * node, struct ggml_tensor * parent, const char * label)  {
    struct ggml_tensor * gparent = ggml_graph_get_parent(gb, node);
    struct ggml_tensor * gparent0 = ggml_graph_get_parent(gb, parent);
    fprintf(fp, "  \"%p\" -> \"%p\" [ arrowhead = %s; style = %s; label = \"%s\"; ]\n",
            gparent0 ? (void *) gparent0 : (void *) parent,
            gparent ? (void *) gparent : (void *) node,
            gparent ? "empty" : "vee",
            gparent ? "dashed" : "solid",
            label);
}

static void ggml_graph_dump_dot_leaf_edge(FILE * fp, struct ggml_tensor * node, struct ggml_tensor * parent, const char * label)  {
    fprintf(fp, "  \"%p\" -> \"%p\" [ label = \"%s\"; ]\n",
            (void *) parent,
            (void *) node,
            label);
}

void ggml_graph_dump_dot(const struct ggml_cgraph * gb, const struct ggml_cgraph * cgraph, const char * filename) {
    char color[16];

    FILE * fp = ggml_fopen(filename, "w");
    GGML_ASSERT(fp);

    fprintf(fp, "digraph G {\n");
    fprintf(fp, "  newrank = true;\n");
    fprintf(fp, "  rankdir = TB;\n");

    for (int i = 0; i < gb->n_nodes; i++) {
        struct ggml_tensor * node = gb->nodes[i];
        struct ggml_tensor * grad = ggml_graph_get_grad(gb, node);

        if (ggml_graph_get_parent(gb, node) != NULL) {
            continue;
        }

        if (node->flags & GGML_TENSOR_FLAG_PARAM) {
            snprintf(color, sizeof(color), "yellow");
        } else if (grad) {
            if (ggml_graph_find(cgraph, node)) {
                snprintf(color, sizeof(color), "green");
            } else {
                snprintf(color, sizeof(color), "lightblue");
            }
        } else {
            snprintf(color, sizeof(color), "white");
        }

        fprintf(fp, "  \"%p\" [ "
                    "style = filled; fillcolor = %s; shape = record; "
                    "label=\"",
                (void *) node, color);

        if (strlen(node->name) > 0) {
            fprintf(fp, "%s (%s)|", node->name, ggml_type_name(node->type));
        } else {
            fprintf(fp, "(%s)|", ggml_type_name(node->type));
        }

        if (ggml_is_matrix(node)) {
            fprintf(fp, "%d [%" PRId64 ", %" PRId64 "] | <x>%s", i, node->ne[0], node->ne[1], ggml_op_symbol(node->op));
        } else {
            fprintf(fp, "%d [%" PRId64 ", %" PRId64 ", %" PRId64 "] | <x>%s", i, node->ne[0], node->ne[1], node->ne[2], ggml_op_symbol(node->op));
        }

        if (grad) {
            fprintf(fp, " | <g>%s\"; ]\n", ggml_op_symbol(grad->op));
        } else {
            fprintf(fp, "\"; ]\n");
        }
    }

    for (int i = 0; i < gb->n_leafs; i++) {
        struct ggml_tensor * node = gb->leafs[i];

        snprintf(color, sizeof(color), "pink");

        fprintf(fp, "  \"%p\" [ "
                    "style = filled; fillcolor = %s; shape = record; "
                    "label=\"<x>",
                (void *) node, color);

        if (strlen(node->name) > 0) {
            fprintf(fp, "%s (%s)|", node->name, ggml_type_name(node->type));
        } else {
            fprintf(fp, "(%s)|", ggml_type_name(node->type));
        }

        fprintf(fp, "CONST %d [%" PRId64 ", %" PRId64 "]", i, node->ne[0], node->ne[1]);
        if (ggml_nelements(node) < 5 && node->data != NULL) {
            fprintf(fp, " | (");
            for (int j = 0; j < ggml_nelements(node); j++) {
                // FIXME: use ggml-backend to obtain the tensor data
                //if (node->type == GGML_TYPE_I8 || node->type == GGML_TYPE_I16 || node->type == GGML_TYPE_I32) {
                //    fprintf(fp, "%d", ggml_get_i32_1d(node, j));
                //}
                //else if (node->type == GGML_TYPE_F32 ||
                //         node->type == GGML_TYPE_F16 ||
                //         node->type == GGML_TYPE_BF16) {
                //    fprintf(fp, "%.1e", (double)ggml_get_f32_1d(node, j));
                //}
                //else
                {
                    fprintf(fp, "#");
                }
                if (j < ggml_nelements(node) - 1) {
                    fprintf(fp, ", ");
                }
            }
            fprintf(fp, ")");
        }
        fprintf(fp, "\"; ]\n");
    }

    for (int i = 0; i < gb->n_nodes; i++) {
        struct ggml_tensor * node = gb->nodes[i];

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j]) {
                char label[16];
                snprintf(label, sizeof(label), "src %d", j);
                ggml_graph_dump_dot_node_edge(fp, gb, node, node->src[j], label);
            }
        }
    }

    for (int i = 0; i < gb->n_leafs; i++) {
        struct ggml_tensor * node = gb->leafs[i];

        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j]) {
                char label[16];
                snprintf(label, sizeof(label), "src %d", j);
                ggml_graph_dump_dot_leaf_edge(fp, node, node->src[j], label);
            }
        }
    }

    fprintf(fp, "}\n");

    fclose(fp);

    GGML_LOG_INFO("%s: dot -Tpng %s -o %s.png && open %s.png\n", __func__, filename, filename, filename);
}

////////////////////////////////////////////////////////////////////////////////

void ggml_set_input(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_NONE);
    tensor->flags |= GGML_TENSOR_FLAG_INPUT;
}

void ggml_set_output(struct ggml_tensor * tensor) {
    for (struct ggml_tensor * cur = tensor; cur != NULL; cur = cur->view_src) {
        cur->flags |= GGML_TENSOR_FLAG_OUTPUT;
    }
}

void ggml_set_param(struct ggml_tensor * tensor) {
    GGML_ASSERT(tensor->op == GGML_OP_NONE);
    tensor->flags |= GGML_TENSOR_FLAG_PARAM;
}

void ggml_set_loss(struct ggml_tensor * tensor) {
    GGML_ASSERT(ggml_is_scalar(tensor));
    GGML_ASSERT(tensor->type == GGML_TYPE_F32);
    tensor->flags |= GGML_TENSOR_FLAG_LOSS;
}

void ggml_set_checkpoint(struct ggml_tensor * tensor) {
    tensor->flags |= GGML_TENSOR_FLAG_CHECKPOINT;
}

////////////////////////////////////////////////////////////////////////////////

void ggml_quantize_init(enum ggml_type type) {
    ggml_critical_section_start();

    switch (type) {
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:   iq2xs_init_impl(type); break;
        case GGML_TYPE_IQ3_XXS: iq3xs_init_impl(256); break;
        case GGML_TYPE_IQ3_S:   iq3xs_init_impl(512); break;
        default: // nothing
            break;
    }

    ggml_critical_section_end();
}

void ggml_quantize_free(void) {
    ggml_critical_section_start();

    iq2xs_free_impl(GGML_TYPE_IQ2_XXS);
    iq2xs_free_impl(GGML_TYPE_IQ2_XS);
    iq2xs_free_impl(GGML_TYPE_IQ2_S);
    iq2xs_free_impl(GGML_TYPE_IQ1_S);
    iq2xs_free_impl(GGML_TYPE_IQ1_M);
    iq3xs_free_impl(256);
    iq3xs_free_impl(512);

    ggml_critical_section_end();
}

bool ggml_quantize_requires_imatrix(enum ggml_type type) {
    return
        type == GGML_TYPE_IQ2_XXS ||
        type == GGML_TYPE_IQ2_XS  ||
        type == GGML_TYPE_IQ1_S;//   ||
        //type == GGML_TYPE_IQ1_M;
}

size_t ggml_quantize_chunk(
        enum ggml_type   type,
           const float * src,
                  void * dst,
               int64_t   start,
               int64_t   nrows,
               int64_t   n_per_row,
           const float * imatrix) {
    const int64_t n = nrows * n_per_row;

    if (ggml_quantize_requires_imatrix(type)) {
        GGML_ASSERT(imatrix != NULL);
    }

    GGML_ASSERT(start % type_traits[type].blck_size == 0);
    GGML_ASSERT(start % n_per_row == 0);

    ggml_quantize_init(type); // this is noop if already initialized

    const size_t start_row = start / n_per_row;
    const size_t row_size  = ggml_row_size(type, n_per_row);

    size_t result = 0;

    switch (type) {
        case GGML_TYPE_Q1_0:    result = quantize_q1_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q2_0:    result = quantize_q2_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q4_0:    result = quantize_q4_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q4_1:    result = quantize_q4_1   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q5_0:    result = quantize_q5_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q5_1:    result = quantize_q5_1   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q8_0:    result = quantize_q8_0   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_MXFP4:   result = quantize_mxfp4  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_NVFP4:   result = quantize_nvfp4  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_F8_E4M3: result = quantize_f8_e4m3(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_NF4:     result = quantize_nf4    (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ3_0:   result = quantize_tq3_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ4_0:   result = quantize_tq4_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_PQ5_0:   result = quantize_pq5_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_PQ3_0:   result = quantize_pq3_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_PQ4_0:   result = quantize_pq4_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_PQ4_1:   result = quantize_pq4_1  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_PQ4_2:   result = quantize_pq4_2  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_OSCAR2:  result = quantize_oscar2 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ2_QJL: result = quantize_tq2_qjl(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ3_QJL: result = quantize_tq3_qjl(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q2_K:    result = quantize_q2_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q3_K:    result = quantize_q3_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q4_K:    result = quantize_q4_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q5_K:    result = quantize_q5_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_Q6_K:    result = quantize_q6_K   (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ1_0:   result = quantize_tq1_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_TQ2_0:   result = quantize_tq2_0  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_PTQ1_0:  result = quantize_ptq1_0 (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ2_XXS: result = quantize_iq2_xxs(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ2_XS:  result = quantize_iq2_xs (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ3_XXS: result = quantize_iq3_xxs(src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ3_S:   result = quantize_iq3_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ2_S:   result = quantize_iq2_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ1_S:   result = quantize_iq1_s  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ1_M:   result = quantize_iq1_m  (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ4_NL:  result = quantize_iq4_nl (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_IQ4_XS:  result = quantize_iq4_xs (src + start, (char *) dst + start_row * row_size, nrows, n_per_row, imatrix); break;
        case GGML_TYPE_F16:
            {
                size_t elemsize = sizeof(ggml_fp16_t);
                ggml_fp32_to_fp16_row(src + start, (ggml_fp16_t *)dst + start, n);
                result = n * elemsize;
            } break;
        case GGML_TYPE_BF16:
            {
                size_t elemsize = sizeof(ggml_bf16_t);
                ggml_fp32_to_bf16_row_ref(src + start, (ggml_bf16_t *)dst + start, n);
                result = n * elemsize;
            } break;
        case GGML_TYPE_F32:
            {
                size_t elemsize = sizeof(float);
                result = n * elemsize;
                memcpy((uint8_t *)dst + start * elemsize, src + start, result);
            } break;
        default:
            assert(false);
    }

    GGML_ASSERT(result == nrows * row_size);

    return result;
}

////////////////////////////////////////////////////////////////////////////////

void ggml_log_get(ggml_log_callback * log_callback, void ** user_data) {
    *log_callback = g_logger_state.log_callback;
    *user_data    = g_logger_state.log_callback_user_data;
}

void ggml_log_set(ggml_log_callback log_callback, void * user_data) {
    g_logger_state.log_callback = log_callback ? log_callback : ggml_log_callback_default;
    g_logger_state.log_callback_user_data = user_data;
}

void ggml_threadpool_params_init(struct ggml_threadpool_params * p, int n_threads) {
    p->n_threads  = n_threads;
    p->prio       = 0;     // default priority (usually means normal or inherited)
    p->poll       = 50;    // hybrid-polling enabled
    p->strict_cpu = false; // no strict placement (all threads share same cpumask)
    p->paused     = false; // threads are ready to go
    memset(p->cpumask, 0, GGML_MAX_N_THREADS); // all-zero means use the default affinity (usually inherited)
}

struct ggml_threadpool_params ggml_threadpool_params_default(int n_threads) {
    struct ggml_threadpool_params p;
    ggml_threadpool_params_init(&p, n_threads);
    return p;
}

bool ggml_threadpool_params_match(const struct ggml_threadpool_params * p0, const struct ggml_threadpool_params * p1) {
    if (p0->n_threads  != p1->n_threads  ) return false;
    if (p0->prio       != p1->prio       ) return false;
    if (p0->poll       != p1->poll       ) return false;
    if (p0->strict_cpu != p1->strict_cpu ) return false;
    return memcmp(p0->cpumask, p1->cpumask, GGML_MAX_N_THREADS) == 0;
}
