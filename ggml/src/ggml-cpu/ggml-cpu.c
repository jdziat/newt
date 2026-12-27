#define _CRT_SECURE_NO_DEPRECATE // Disables "unsafe" warnings on Windows
#define _USE_MATH_DEFINES // For M_PI on MSVC

#include "ggml-backend-impl.h"
#include "ggml-backend.h"
#include "traits.h"
#include "ggml-cpu-impl.h"
#include "ggml-impl.h"
#include "quants.h"
#include "ggml-threading.h"
#include "unary-ops.h"
#include "binary-ops.h"
#include "vec.h"
#include "ops.h"
#include "ggml.h"

void ggml_compute_forward_bitcos_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_bitcos_mul_mat_id(const struct ggml_compute_params * params, struct ggml_tensor * dst);
#include "common.h"
#include "tiled/tiled.h"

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

#ifdef GGML_USE_OPENMP
#include <omp.h>
#endif

#if defined(__ARM_FEATURE_SVE) || defined(__ARM_FEATURE_MATMUL_INT8)
#undef GGML_USE_LLAMAFILE
#endif

#ifdef GGML_USE_LLAMAFILE
#include "llamafile/sgemm.h"
#endif

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
#    include "spacemit/ime.h"
#endif

// Note: once we move threading into a separate C++ file
// will use std::hardware_destructive_interference_size instead of hardcoding it here
// and we'll use C++ attribute syntax.
#define GGML_CACHE_LINE  64

#if defined(__clang__) || defined(__GNUC__)
#define GGML_CACHE_ALIGN __attribute__((aligned(GGML_CACHE_LINE)))
#endif

#if defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define GGML_TSAN_ENABLED 1
#endif
#else  // __has_feature
#if defined(__SANITIZE_THREAD__)
#define GGML_TSAN_ENABLED 1
#endif
#endif // __has_feature

#define UNUSED GGML_UNUSED
#define SWAP(x, y, T) do { T SWAP = x; (x) = y; (y) = SWAP; } while (0)

// precomputed f32 table for f16 (256 KB) (simd-mappings.h)
float ggml_table_f32_f16[1 << 16];

// precomputed f32 table for e8m0 half (1 KB) (simd-mappings.h)
float ggml_table_f32_e8m0_half[1 << 8];

// precomputed f32 table for ue4m3 (1 KB) (simd-mappings.h)
float ggml_table_f32_ue4m3[1 << 8];

// Signed FP8 needs its own table: UE4M3 ignores the sign, halves values for NVFP4, and maps NaN to zero.
float ggml_table_f32_f8_e4m3[1 << 8];
#if defined(__ARM_ARCH)
struct ggml_arm_arch_features_type {
    int sve_cnt;
} ggml_arm_arch_features = { 0 };
#endif

#if defined(__riscv)
struct ggml_riscv_arch_features_type {
    int rvv_vlen;
} ggml_riscv_arch_features = { 0 };
#endif

#if defined(_WIN32)

#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
    #define NOMINMAX
#endif
#include <windows.h>

#if defined(_MSC_VER) && !defined(__clang__)
#define GGML_CACHE_ALIGN __declspec(align(GGML_CACHE_LINE))

typedef volatile LONG atomic_int;
typedef atomic_int atomic_bool;
typedef atomic_int atomic_flag;

#define ATOMIC_FLAG_INIT 0

typedef enum {
    memory_order_relaxed,
    memory_order_consume,
    memory_order_acquire,
    memory_order_release,
    memory_order_acq_rel,
    memory_order_seq_cst
} memory_order;

static void atomic_store(atomic_int * ptr, LONG val) {
    InterlockedExchange(ptr, val);
}
static void atomic_store_explicit(atomic_int * ptr, LONG val, memory_order mo) {
    // TODO: add support for explicit memory order
    InterlockedExchange(ptr, val);
}
static LONG atomic_load(atomic_int * ptr) {
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_load_explicit(atomic_int * ptr, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedCompareExchange(ptr, 0, 0);
}
static LONG atomic_fetch_add(atomic_int * ptr, LONG inc) {
    return InterlockedExchangeAdd(ptr, inc);
}
static LONG atomic_fetch_add_explicit(atomic_int * ptr, LONG inc, memory_order mo) {
    // TODO: add support for explicit memory order
    return InterlockedExchangeAdd(ptr, inc);
}
static atomic_bool atomic_flag_test_and_set(atomic_flag * ptr) {
    return InterlockedExchange(ptr, 1);
}
static void atomic_flag_clear(atomic_flag * ptr) {
    InterlockedExchange(ptr, 0);
}
static void atomic_thread_fence(memory_order mo) {
    MemoryBarrier();
}
#else // clang
#include <stdatomic.h>
#endif

typedef HANDLE pthread_t;

typedef DWORD thread_ret_t;
static int pthread_create(pthread_t * out, void * unused, thread_ret_t(*func)(void *), void * arg) {
    (void) unused;
    HANDLE handle = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE) func, arg, 0, NULL);
    if (handle == NULL)
    {
        return EAGAIN;
    }

    *out = handle;
    return 0;
}

static int pthread_join(pthread_t thread, void * unused) {
    (void) unused;
    int ret = (int) WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return ret;
}

static int sched_yield (void) {
    Sleep (0);
    return 0;
}
#else

#include <pthread.h>
#include <stdatomic.h>
#include <sched.h>
#if defined(__FreeBSD__)
#include <pthread_np.h>
#endif

typedef void * thread_ret_t;

#include <sys/types.h>
#include <sys/stat.h>
#include <unistd.h>

#endif

typedef pthread_t ggml_thread_t;

#define GGML_THREADPOOL_N_THREADS_MASK (0xffffU)
#define GGML_THREADPOOL_N_THREADS_BITS (16)

#if defined(__APPLE__)
#include <unistd.h>
#include <mach/mach.h>
#include <TargetConditionals.h>
#endif

static const struct ggml_type_traits_cpu type_traits_cpu[GGML_TYPE_COUNT] = {
    [GGML_TYPE_F32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp32,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_F16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_fp16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_f16_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q1_0] = {
        .from_float               = quantize_row_q1_0,
        .vec_dot                  = ggml_vec_dot_q1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_0] = {
        .from_float               = quantize_row_q2_0,
        .vec_dot                  = ggml_vec_dot_q2_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_0] = {
        .from_float               = quantize_row_q4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q4_1] = {
        .from_float               = quantize_row_q4_1,
        .vec_dot                  = ggml_vec_dot_q4_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_0] = {
        .from_float               = quantize_row_q5_0,
        .vec_dot                  = ggml_vec_dot_q5_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q5_1] = {
        .from_float               = quantize_row_q5_1,
        .vec_dot                  = ggml_vec_dot_q5_1_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_0] = {
        .from_float               = quantize_row_q8_0,
        .vec_dot                  = ggml_vec_dot_q8_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q8_1] = {
        .from_float               = quantize_row_q8_1,
        .vec_dot_type             = GGML_TYPE_Q8_1,
        .nrows                    = 1,
    },
    [GGML_TYPE_MXFP4] = {
        .from_float               = quantize_row_mxfp4,
        .vec_dot                  = ggml_vec_dot_mxfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_NVFP4] = {
        .from_float               = quantize_row_nvfp4,
        .vec_dot                  = ggml_vec_dot_nvfp4_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_F8_E4M3] = {
        .from_float               = quantize_row_f8_e4m3,
        .vec_dot                  = ggml_vec_dot_f8_e4m3_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ3_0] = {
        .from_float               = quantize_row_tq3_0,
        .vec_dot                  = ggml_vec_dot_tq3_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ4_0] = {
        .from_float               = (ggml_from_float_t) quantize_row_tq4_0,
        .vec_dot                  = ggml_vec_dot_q4_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_PQ5_0] = {
        .from_float               = NULL, // PolarQuant uses dedicated quantize path
        .vec_dot                  = NULL, // uses dequant-to-float path
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_PQ3_0] = {
        .from_float               = NULL, // PolarQuant uses dedicated quantize path
        .vec_dot                  = NULL, // uses dequant-to-float path
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_PQ4_0] = {
        .from_float               = NULL, // PolarQuant uses dedicated quantize path
        .vec_dot                  = ggml_vec_dot_pq4_0_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_PQ4_1] = {
        .from_float               = NULL, // PolarQuant uses dedicated quantize path
        .vec_dot                  = ggml_vec_dot_pq4_1_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_PQ4_2] = {
        .from_float               = NULL, // PQ4_2 uses dedicated quantize path
        .vec_dot                  = ggml_vec_dot_pq4_2_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_OSCAR2] = {
        .from_float               = quantize_row_oscar2,
        .vec_dot                  = ggml_vec_dot_oscar2_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_QJL] = {
        .from_float               = quantize_row_tq2_qjl,
        .vec_dot                  = ggml_vec_dot_tq2_qjl_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ3_QJL] = {
        .from_float               = quantize_row_tq3_qjl,
        .vec_dot                  = ggml_vec_dot_tq3_qjl_f32,
        .vec_dot_type             = GGML_TYPE_F32,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q2_K] = {
        .from_float               = quantize_row_q2_K,
        .vec_dot                  = ggml_vec_dot_q2_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q3_K] = {
        .from_float               = quantize_row_q3_K,
        .vec_dot                  = ggml_vec_dot_q3_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q4_K] = {
        .from_float               = quantize_row_q4_K,
        .vec_dot                  = ggml_vec_dot_q4_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_Q5_K] = {
        .from_float               = quantize_row_q5_K,
        .vec_dot                  = ggml_vec_dot_q5_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q6_K] = {
        .from_float               = quantize_row_q6_K,
        .vec_dot                  = ggml_vec_dot_q6_K_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
#if defined (__ARM_FEATURE_MATMUL_INT8)
        .nrows                    = 2,
#else
        .nrows                    = 1,
#endif
    },
    [GGML_TYPE_IQ2_XXS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_XS] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq2_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_XXS] = {
        // NOTE: from_float for iq3 and iq2_s was removed because these quants require initialization in ggml_quantize_init
        //.from_float               = quantize_row_iq3_xxs,
        .vec_dot                  = ggml_vec_dot_iq3_xxs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ3_S] = {
        //.from_float               = quantize_row_iq3_s,
        .vec_dot                  = ggml_vec_dot_iq3_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ2_S] = {
        //.from_float               = quantize_row_iq2_s,
        .vec_dot                  = ggml_vec_dot_iq2_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_S] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_s_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ1_M] = {
        .from_float               = NULL,
        .vec_dot                  = ggml_vec_dot_iq1_m_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_NL] = {
        .from_float               = quantize_row_iq4_nl,
        .vec_dot                  = ggml_vec_dot_iq4_nl_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_IQ4_XS] = {
        .from_float               = quantize_row_iq4_xs,
        .vec_dot                  = ggml_vec_dot_iq4_xs_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_Q8_K] = {
        .from_float               = quantize_row_q8_K,
    },
    [GGML_TYPE_BF16] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_bf16,
        .vec_dot                  = (ggml_vec_dot_t) ggml_vec_dot_bf16,
        .vec_dot_type             = GGML_TYPE_BF16,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ1_0] = {
        .from_float               = quantize_row_tq1_0,
        .vec_dot                  = ggml_vec_dot_tq1_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_TQ2_0] = {
        .from_float               = quantize_row_tq2_0,
        .vec_dot                  = ggml_vec_dot_tq2_0_q8_K,
        .vec_dot_type             = GGML_TYPE_Q8_K,
        .nrows                    = 1,
    },
    [GGML_TYPE_PTQ1_0] = {
        .from_float               = quantize_row_ptq1_0,
        .vec_dot                  = ggml_vec_dot_ptq1_0_q8_0,
        .vec_dot_type             = GGML_TYPE_Q8_0,
        .nrows                    = 1,
    },
    [GGML_TYPE_I32] = {
        .from_float               = (ggml_from_float_t) ggml_cpu_fp32_to_i32,
    },
};

const struct ggml_type_traits_cpu * ggml_get_type_traits_cpu(enum ggml_type type) {
    return &type_traits_cpu[type];
}

//
// Threading defs
//

typedef pthread_t          ggml_thread_t;

#if defined(_WIN32)

typedef CONDITION_VARIABLE ggml_cond_t;
typedef SRWLOCK            ggml_mutex_t;

#define ggml_mutex_init(m)   InitializeSRWLock(m)
#define ggml_mutex_destroy(m)
#define ggml_mutex_lock(m)   AcquireSRWLockExclusive(m)
#define ggml_mutex_unlock(m) ReleaseSRWLockExclusive(m)
#define ggml_mutex_lock_shared(m)   AcquireSRWLockShared(m)
#define ggml_mutex_unlock_shared(m) ReleaseSRWLockShared(m)

#define ggml_cond_init(c)    InitializeConditionVariable(c)
#define ggml_cond_destroy(c)
#define ggml_cond_wait(c, m) SleepConditionVariableSRW(c, m, INFINITE, CONDITION_VARIABLE_LOCKMODE_SHARED)
#define ggml_cond_broadcast(c) WakeAllConditionVariable(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#else

typedef pthread_cond_t     ggml_cond_t;
typedef pthread_mutex_t    ggml_mutex_t;

#define ggml_mutex_init(m)          pthread_mutex_init(m, NULL)
#define ggml_mutex_destroy(m)       pthread_mutex_destroy(m)
#define ggml_mutex_lock(m)          pthread_mutex_lock(m)
#define ggml_mutex_unlock(m)        pthread_mutex_unlock(m)
#define ggml_mutex_lock_shared(m)   pthread_mutex_lock(m)
#define ggml_mutex_unlock_shared(m) pthread_mutex_unlock(m)

#define ggml_lock_init(x)    UNUSED(x)
#define ggml_lock_destroy(x) UNUSED(x)
#if defined(__x86_64__) || (defined(_MSC_VER) && defined(_M_AMD64) && !defined(_M_ARM64EC))
#define ggml_lock_lock(x)    _mm_pause()
#else
#define ggml_lock_lock(x)    UNUSED(x)
#endif
#define ggml_lock_unlock(x)  UNUSED(x)

#define GGML_LOCK_INITIALIZER 0
#define ggml_cond_init(c)      pthread_cond_init(c, NULL)
#define ggml_cond_destroy(c)   pthread_cond_destroy(c)
#define ggml_cond_wait(c, m)   pthread_cond_wait(c, m)
#define ggml_cond_broadcast(c) pthread_cond_broadcast(c)

#define ggml_thread_create pthread_create
#define ggml_thread_join   pthread_join

#endif

// Threadpool def
struct ggml_threadpool {
    ggml_mutex_t mutex;       // mutex for cond.var
    ggml_cond_t  cond;        // cond.var for waiting for new work

    struct ggml_cgraph * cgraph;
    struct ggml_cplan  * cplan;

    // synchronization primitives
    atomic_int n_graph;       // updated when there is work to be done (i.e each graph) holds graph and active thread counts.
    atomic_int GGML_CACHE_ALIGN n_barrier;
    atomic_int GGML_CACHE_ALIGN n_barrier_passed;
    atomic_int GGML_CACHE_ALIGN current_chunk; // currently processing chunk during Mat_Mul, shared between all the threads.

    // these are atomic as an annotation for thread-sanitizer
    atomic_bool stop;         // Used for stopping the threadpool altogether
    atomic_bool pause;        // Used for pausing the threadpool or individual threads
    atomic_int  abort;        // Used for aborting processing of a graph

    struct ggml_compute_state * workers;   // per thread state
    int          n_threads;   // Number of threads in the pool
    int32_t      prio;        // Scheduling priority
    uint32_t     poll;        // Polling level (0 - no polling)

    enum ggml_status ec;
};

// Per-thread state
struct ggml_compute_state {
#ifndef GGML_USE_OPENMP
    ggml_thread_t thrd;
    int  last_graph;
    bool pending;
#endif
    bool cpumask[GGML_MAX_N_THREADS];
    struct ggml_threadpool * threadpool;
    int ith;
};

// Helpers for polling loops
#if defined(__aarch64__) && ( defined(__clang__) || defined(__GNUC__) )
static inline void ggml_thread_cpu_relax(void) {
    __asm__ volatile("yield" ::: "memory");
}
#elif defined(__x86_64__)
static inline void ggml_thread_cpu_relax(void) {
    _mm_pause();
}
#elif defined(__riscv)
static inline void ggml_thread_cpu_relax(void) {
    #ifdef __riscv_zihintpause
        __asm__ __volatile__ ("pause");
    #else
        /* Encoding of the pause instruction */
        __asm__ __volatile__ (".4byte 0x100000F");
    #endif
}
#else
static inline void ggml_thread_cpu_relax(void) {;}
#endif

//
// NUMA support
//

#define GGML_NUMA_MAX_NODES 8
#define GGML_NUMA_MAX_CPUS 512

struct ggml_numa_node {
    uint32_t cpus[GGML_NUMA_MAX_CPUS]; // hardware threads on this node
    uint32_t n_cpus;
};

struct ggml_numa_nodes {
    enum ggml_numa_strategy numa_strategy;
    struct ggml_numa_node nodes[GGML_NUMA_MAX_NODES];
    uint32_t n_nodes;
    uint32_t total_cpus; // hardware threads on system
    uint32_t current_node; // node on which main process is execting
#if defined(__gnu_linux__)
    cpu_set_t cpuset; // cpuset from numactl
#else
    uint32_t cpuset; // no NUMA support outside of Linux at this time. Use a portable datatype
#endif
};

//
// ggml state
//

struct ggml_state {
    struct ggml_numa_nodes numa;
};

static struct ggml_state g_state = {0};

void ggml_barrier(struct ggml_threadpool * tp) {
    GGML_ASSERT(tp != NULL);
    int n_threads = atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_threads == 1) {
        return;
    }

#ifdef GGML_USE_OPENMP
    #pragma omp barrier
#else
    int n_passed = atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed);

    // enter barrier (full seq-cst fence)
    int n_barrier = atomic_fetch_add_explicit(&tp->n_barrier, 1, memory_order_seq_cst);

    if (n_barrier == (n_threads - 1)) {
        // last thread
        atomic_store_explicit(&tp->n_barrier, 0, memory_order_relaxed);

        // exit barrier (full seq-cst fence)
        atomic_fetch_add_explicit(&tp->n_barrier_passed, 1, memory_order_seq_cst);
        return;
    }

    // wait for other threads
    while (atomic_load_explicit(&tp->n_barrier_passed, memory_order_relaxed) == n_passed) {
        ggml_thread_cpu_relax();
    }

    // exit barrier (full seq-cst fence)
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&tp->n_barrier_passed, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
#endif
}

void ggml_threadpool_chunk_set(struct ggml_threadpool * tp, int value) {
    atomic_store_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

int ggml_threadpool_chunk_add(struct ggml_threadpool * tp, int value) {
    return atomic_fetch_add_explicit(&tp->current_chunk, value, memory_order_relaxed);
}

#if defined(__gnu_linux__)
static cpu_set_t ggml_get_numa_affinity(void) {
    cpu_set_t cpuset;
    pthread_t thread;
    thread = pthread_self();
    CPU_ZERO(&cpuset);
    pthread_getaffinity_np(thread, sizeof(cpu_set_t), &cpuset);
    return cpuset;
}
#else
static uint32_t ggml_get_numa_affinity(void) {
    return 0; // no NUMA support
}
#endif

void ggml_numa_init(enum ggml_numa_strategy numa_flag) {
    if (g_state.numa.n_nodes > 0) {
        fprintf(stderr, "ggml_numa_init: NUMA already initialized\n");

        return;
    }

#if defined(__gnu_linux__)
    struct stat st;
    char path[256];
    int rv;

    // set numa scheme
    g_state.numa.numa_strategy = numa_flag;

    GGML_PRINT_DEBUG("numa strategy %u\n",g_state.numa.numa_strategy);

    g_state.numa.cpuset = ggml_get_numa_affinity();

    // enumerate nodes
    while (g_state.numa.n_nodes < GGML_NUMA_MAX_NODES) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u", g_state.numa.n_nodes);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.n_nodes;
    }

    // enumerate CPUs
    while (g_state.numa.total_cpus < GGML_NUMA_MAX_CPUS) {
        rv = snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u", g_state.numa.total_cpus);
        GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
        if (stat(path, &st) != 0) { break; }
        ++g_state.numa.total_cpus;
    }

    GGML_PRINT_DEBUG("found %u numa nodes, %u CPUs\n", g_state.numa.n_nodes, g_state.numa.total_cpus);

    // figure out which node we're on
    uint current_cpu;
    int getcpu_ret = 0;
#if __GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ > 33) || defined(__COSMOPOLITAN__)
    getcpu_ret = getcpu(&current_cpu, &g_state.numa.current_node);
#else
    // old glibc doesn't have a wrapper for this call. Fall back on direct syscall
#   if !defined(SYS_getcpu) && defined(SYS_get_cpu)
#       define SYS_getcpu SYS_get_cpu // some older glibc versions use this name
#   endif
    getcpu_ret = syscall(SYS_getcpu, &current_cpu, &g_state.numa.current_node);
#endif

    if (g_state.numa.n_nodes < 1 || g_state.numa.total_cpus < 1 || getcpu_ret != 0) {
        g_state.numa.n_nodes = 0;
        return;
    }

    GGML_PRINT_DEBUG("found our process on numa node %u, CPU %u\n", g_state.numa.current_node, current_cpu);

    for (uint32_t n = 0; n < g_state.numa.n_nodes; ++n) {
        struct ggml_numa_node * node = &g_state.numa.nodes[n];
        GGML_PRINT_DEBUG("CPUs on node %u:", n);
        node->n_cpus = 0;
        for (uint32_t c = 0; c < g_state.numa.total_cpus; ++c) {
            rv = snprintf(path, sizeof(path), "/sys/devices/system/node/node%u/cpu%u", n, c);
            GGML_ASSERT(rv > 0 && (unsigned)rv < sizeof(path));
            if (stat(path, &st) == 0) {
                node->cpus[node->n_cpus++] = c;
                GGML_PRINT_DEBUG(" %u", c);
            }
        }
        GGML_PRINT_DEBUG("\n");
    }

    if (ggml_is_numa()) {
        FILE *fptr = fopen("/proc/sys/kernel/numa_balancing", "r");
        if (fptr != NULL) {
            char buf[42];
            if (fgets(buf, sizeof(buf), fptr) && strncmp(buf, "0\n", sizeof(buf)) != 0) {
                GGML_LOG_WARN("/proc/sys/kernel/numa_balancing is enabled, this has been observed to impair performance\n");
            }
            fclose(fptr);
        }
    }
#else
    UNUSED(numa_flag);
    // TODO
#endif
}

bool ggml_is_numa(void) {
    return g_state.numa.n_nodes > 1;
}

#if defined(__ARM_ARCH)
#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
static void ggml_init_arm_arch_features(void) {
    ggml_arm_arch_features.sve_cnt = svcntb();
}
#else
static void ggml_init_arm_arch_features(void) {}
#endif
#endif // __ARM_ARCH

#if defined(__riscv) && defined(__riscv_v)
#include <riscv_vector.h>
static void ggml_init_riscv_arch_features(void) {
    ggml_riscv_arch_features.rvv_vlen = __riscv_vlenb();
}
#else
static void ggml_init_riscv_arch_features(void) {}
#endif

struct ggml_tensor * ggml_new_i32(struct ggml_context * ctx, int32_t value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);

    ggml_set_i32(result, value);

    return result;
}

struct ggml_tensor * ggml_new_f32(struct ggml_context * ctx, float value) {
    GGML_ASSERT(!ggml_get_no_alloc(ctx));

    struct ggml_tensor * result = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);

    ggml_set_f32(result, value);

    return result;
}

struct ggml_tensor * ggml_set_i32 (struct ggml_tensor * tensor, int32_t value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

struct ggml_tensor * ggml_set_f32(struct ggml_tensor * tensor, float value) {
    const int n     = ggml_nrows(tensor);
    const int nc    = tensor->ne[0];
    const size_t n1 = tensor->nb[1];

    char * const data = tensor->data;

    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                assert(tensor->nb[0] == sizeof(int8_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i8(nc, (int8_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I16:
            {
                assert(tensor->nb[0] == sizeof(int16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i16(nc, (int16_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_I32:
            {
                assert(tensor->nb[0] == sizeof(int32_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_i32(nc, (int32_t *)(data + i*n1), value);
                }
            } break;
        case GGML_TYPE_F16:
            {
                assert(tensor->nb[0] == sizeof(ggml_fp16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f16(nc, (ggml_fp16_t *)(data + i*n1), GGML_CPU_FP32_TO_FP16(value));
                }
            } break;
        case GGML_TYPE_BF16:
            {
                assert(tensor->nb[0] == sizeof(ggml_bf16_t));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_bf16(nc, (ggml_bf16_t *)(data + i*n1), GGML_FP32_TO_BF16(value));
                }
            } break;
        case GGML_TYPE_F32:
            {
                assert(tensor->nb[0] == sizeof(float));
                for (int i = 0; i < n; i++) {
                    ggml_vec_set_f32(nc, (float *)(data + i*n1), value);
                }
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }

    return tensor;
}

int32_t ggml_get_i32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_i32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_i32_1d(const struct ggml_tensor * tensor, int i, int32_t value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_i32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int8_t));
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int16_t));
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(int32_t));
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_fp16_t));
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(ggml_bf16_t));
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                GGML_ASSERT(tensor->nb[0] == sizeof(float));
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

int32_t ggml_get_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_i32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, int32_t value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_1d(const struct ggml_tensor * tensor, int i) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        return ggml_get_f32_nd(tensor, id[0], id[1], id[2], id[3]);
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                return ((int8_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I16:
            {
                return ((int16_t *)(tensor->data))[i];
            }
        case GGML_TYPE_I32:
            {
                return ((int32_t *)(tensor->data))[i];
            }
        case GGML_TYPE_F16:
            {
                return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_BF16:
            {
                return GGML_BF16_TO_FP32(((ggml_bf16_t *)(tensor->data))[i]);
            }
        case GGML_TYPE_F32:
            {
                return ((float *)(tensor->data))[i];
            }
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

void ggml_set_f32_1d(const struct ggml_tensor * tensor, int i, float value) {
    if (!ggml_is_contiguous(tensor)) {
        int64_t id[4] = { 0, 0, 0, 0 };
        ggml_unravel_index(tensor, i, &id[0], &id[1], &id[2], &id[3]);
        ggml_set_f32_nd(tensor, id[0], id[1], id[2], id[3], value);
        return;
    }
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(tensor->data))[i] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(tensor->data))[i] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(tensor->data))[i] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(tensor->data))[i] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

float ggml_get_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            return ((int8_t *) data)[0];
        case GGML_TYPE_I16:
            return ((int16_t *) data)[0];
        case GGML_TYPE_I32:
            return ((int32_t *) data)[0];
        case GGML_TYPE_F16:
            return GGML_CPU_FP16_TO_FP32(((ggml_fp16_t *) data)[0]);
        case GGML_TYPE_BF16:
            return GGML_BF16_TO_FP32(((ggml_bf16_t *) data)[0]);
        case GGML_TYPE_F32:
            return ((float *) data)[0];
        default:
            GGML_ABORT("fatal error");
    }
}

void ggml_set_f32_nd(const struct ggml_tensor * tensor, int i0, int i1, int i2, int i3, float value) {
    void * data   = (char *) tensor->data + i0*tensor->nb[0] + i1*tensor->nb[1] + i2*tensor->nb[2] + i3*tensor->nb[3];
    switch (tensor->type) {
        case GGML_TYPE_I8:
            {
                ((int8_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I16:
            {
                ((int16_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_I32:
            {
                ((int32_t *)(data))[0] = value;
            } break;
        case GGML_TYPE_F16:
            {
                ((ggml_fp16_t *)(data))[0] = GGML_CPU_FP32_TO_FP16(value);
            } break;
        case GGML_TYPE_BF16:
            {
                ((ggml_bf16_t *)(data))[0] = GGML_FP32_TO_BF16(value);
            } break;
        case GGML_TYPE_F32:
            {
                ((float *)(data))[0] = value;
            } break;
        default:
            {
                GGML_ABORT("fatal error");
            }
    }
}

////////////////////////////////////////////////////////////////////////////////

static inline void ggml_deinterleave_f32(
        float * GGML_RESTRICT dst0,
        float * GGML_RESTRICT dst1,
        const float * GGML_RESTRICT src,
        int64_t n,
        size_t bs,
        int nrc) {
    GGML_ASSERT(nrc >= 1 && nrc <= 2);

    if (nrc == 1) {
        memcpy(dst0, src, n * sizeof(float));
        return;
    }

    for (int64_t i = 0; i < n; ++i) {
        dst0[i     ] = src[2*i + 0     ];
        dst1[i     ] = src[2*i + 1     ];
        dst0[bs + i] = src[2*i + 0 + 16];
        dst1[bs + i] = src[2*i + 1 + 16];
    }
}

// ggml_compute_forward_mul_mat

static void ggml_compute_forward_mul_mat_one_chunk(
    const struct ggml_compute_params * params,
    struct ggml_tensor * dst,
    const enum ggml_type type,
    const int64_t num_rows_per_vec_dot,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    const bool src1_cont = ggml_is_contiguous(src1);

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    // stores a BF16 result; an F32 result is stored by ggml_deinterleave_f32
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || num_rows_per_vec_dot == 1);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    //printf("ir0_start = %6lld, ir0_end = %6lld, ir1_start = %6lld, ir1_end = %6lld\n", ir0_start, ir0_end, ir1_start, ir1_end);

    // threads with no work simply yield (not sure if it helps)
    if (ir0_start >= ir0_end || ir1_start >= ir1_end) {
        return;
    }

    const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
    const size_t row_size = ggml_row_size(vec_dot_type, ne10);

    assert(ne12 % ne02 == 0);
    assert(ne13 % ne03 == 0);

    // block-tiling attempt
    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    const size_t src1_col_stride = src1_cont || src1->type != vec_dot_type ? row_size : nb11;

    // attempt to reduce false-sharing (does not seem to make a difference)
    // 16 * 2, accounting for mmla kernels
    float tmp[32];

    const int64_t nr0_split = (ir0_end - ir0_start) / num_rows_per_vec_dot; // rows per stream
    const int64_t ir0_end_split = ir0_start + nr0_split;
    const int64_t blck_0_split = blck_0 / num_rows_per_vec_dot;

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end_split; iir0 += blck_0_split) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ir1 += num_rows_per_vec_dot) {
                const int64_t i13 = (ir1 / (ne12 * ne1));
                const int64_t i12 = (ir1 - i13 * ne12 * ne1) / ne1;
                const int64_t i11 = (ir1 - i13 * ne12 * ne1 - i12 * ne1);

                // broadcast src0 into src1
                const int64_t i03 = i13 / r3;
                const int64_t i02 = i12 / r2;

                const int64_t i1 = i11;
                const int64_t i2 = i12;
                const int64_t i3 = i13;

                const char * src0_row = (const char*)src0->data + (0 + i02 * nb02 + i03 * nb03);

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char*)wdata +
                    (src1_cont || src1->type != vec_dot_type
                        ? (i11 + i12 * ne11 + i13 * ne12 * ne11) * row_size
                        : (i11 * nb11 + i12 * nb12 + i13 * nb13));
                char * dst_col = (char *) dst->data + (i1 * nb1 + i2 * nb2 + i3 * nb3);

                //for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                //    vec_dot(ne00, &dst_col[ir0], src0_row + ir0*nb01, src1_col);
                //}

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0_split && ir0 < ir0_end_split; ++ir0) {
                    vec_dot(ne00, &tmp[(ir0 - iir0) * num_rows_per_vec_dot], (num_rows_per_vec_dot > 1 ? 16 : 0), src0_row + ir0 * nb01, (num_rows_per_vec_dot > 1 ? nb01 * nr0_split : 0), src1_col, (num_rows_per_vec_dot > 1 ? src1_col_stride : 0), num_rows_per_vec_dot);
                }

                const int64_t n = MIN(iir0 + blck_0_split, ir0_end_split) - iir0;
                if (dst->type == GGML_TYPE_F32) {
                    float * dst0 = (float *) dst_col + iir0;
                    ggml_deinterleave_f32(dst0, dst0 + nr0_split, tmp, n, nb1 / nb0, num_rows_per_vec_dot);
                } else {
                    from_float_dst(tmp, dst_col + iir0 * nb0, n);
                }
            }
        }
    }
}

// src0 with a row stride -- nb00 != type size -- is what ggml_transpose() of a packed
// matrix produces, and it is what the MUL_MAT_LORA / MUL_MAT backward passes emit
// (mul_mat(transpose(W), grad)). Every vec_dot kernel below requires contiguous src0
// rows, so this shape used to hit `GGML_ASSERT(nb00 == ggml_type_size(src0->type))`
// and abort. Handle it here with a plain, unvectorized GEMM instead: correctness
// first, and it keeps the CPU usable as a reference for the shape (the CUDA backend
// used to answer it with garbage -- see tests/test-backend-ops.cpp MUL_MAT_LORA).
static void ggml_compute_forward_mul_mat_row_strided(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    GGML_TENSOR_BINARY_OP_LOCALS

    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(nb10 == sizeof(float));
    GGML_ASSERT(nb0  == sizeof(float));
    GGML_ASSERT(ne0  == ne01);
    GGML_ASSERT(ne1  == ne11);

    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // unit of work: one full dst row (ne0 values) for a fixed (i1, i2, i3)
    const int64_t nrows = ne1*ne2*ne3;

    for (int64_t ir = params->ith; ir < nrows; ir += params->nth) {
        const int64_t i3 =  ir/(ne2*ne1);
        const int64_t i2 = (ir - i3*ne2*ne1)/ne1;
        const int64_t i1 =  ir - i3*ne2*ne1 - i2*ne1;

        const float * s1 = (const float *)((const char *) src1->data + i1*nb11 + i2*nb12 + i3*nb13);
        const char  * s0 = (const char  *) src0->data + (i2/r2)*nb02 + (i3/r3)*nb03;
        float       * d  = (float *)((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);

        memset(d, 0, ne0*sizeof(float));

        for (int64_t p = 0; p < ne00; ++p) {
            // No `if (v1 == 0) continue;` shortcut: 0 * Inf and 0 * NaN must propagate
            // NaN like every other backend does, or a NaN silently disappears on CPU.
            const float v1 = s1[p];
            const char * col = s0 + p*nb00;
            switch (src0->type) {
                case GGML_TYPE_F32:
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        d[i0] += v1 * *(const float *)(col + i0*nb01);
                    }
                    break;
                case GGML_TYPE_F16:
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        d[i0] += v1 * GGML_CPU_FP16_TO_FP32(*(const ggml_fp16_t *)(col + i0*nb01));
                    }
                    break;
                case GGML_TYPE_BF16:
                    for (int64_t i0 = 0; i0 < ne0; ++i0) {
                        d[i0] += v1 * GGML_BF16_TO_FP32(*(const ggml_bf16_t *)(col + i0*nb01));
                    }
                    break;
                default:
                    GGML_ABORT("mul_mat: row-strided src0 of type %s is not supported",
                        ggml_type_name(src0->type));
            }
        }
    }
}

static bool ggml_compute_forward_mul_mat_is_row_strided(const struct ggml_tensor * dst) {
    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    return src0->nb[0] != ggml_type_size(src0->type)
        && src1->type == GGML_TYPE_F32
        && (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16);
}

// converts n BF16 values (whole blocks of vec_dot_type) to vec_dot_type: widened directly to F32, otherwise via F32 in chunks
static void ggml_cpu_bf16_to_vec_dot_type(const ggml_bf16_t * x, void * y, int64_t n, enum ggml_type vec_dot_type) {
    if (vec_dot_type == GGML_TYPE_F32) {
        ggml_cpu_bf16_to_fp32(x, (float *) y, n);
        return;
    }

    ggml_from_float_t const from_float = type_traits_cpu[vec_dot_type].from_float;
    const int64_t bs = ggml_blck_size(vec_dot_type);

    float tmp[1024];
    const int64_t chunk = (1024/bs)*bs;
    for (int64_t i = 0; i < n; i += chunk) {
        const int64_t nc = MIN(chunk, n - i);
        ggml_cpu_bf16_to_fp32(x + i, tmp, nc);
        from_float(tmp, (char *) y + (i/bs)*ggml_type_size(vec_dot_type), nc);
    }
}

// apply the scale of a (src[2]) carried by ggml_mul_mat_ext, broadcast over dst
static void ggml_compute_forward_mul_mat_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[2];
    if (!scale) {
        return;
    }

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2], nb3 = dst->nb[3];

    if (nth > 1) {
        ggml_barrier(params->threadpool);
    }

    const char * sd = (const char *) scale->data;
    const int64_t sne0 = scale->ne[0], sne1 = scale->ne[1], sne2 = scale->ne[2], sne3 = scale->ne[3];
    const int64_t nr = ne1 * ne2 * ne3;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = (ir / ne1) % ne2;
        const int64_t i3 = ir / (ne1 * ne2);
        const size_t so = (i1 % sne1)*scale->nb[1] + (i2 % sne2)*scale->nb[2] + (i3 % sne3)*scale->nb[3];
        if (dst->type == GGML_TYPE_BF16) {
            ggml_bf16_t * dp = (ggml_bf16_t *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[i0]) * *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so));
            }
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2 + i3*nb3);
        for (int64_t i0 = 0; i0 < ne0; i0++) {
            dp[i0] *= *(const float *) (sd + (i0 % sne0)*scale->nb[0] + so);
        }
    }
}

void ggml_compute_forward_mul_mat(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];

    // the FWHT writes F32 only, a BF16 dst takes the general path
    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    if (hint == GGML_HINT_SRC0_IS_HADAMARD && !params->use_ref && dst->type == GGML_TYPE_F32) {
        ggml_compute_forward_fwht(params, dst);
        return;
    }

    // If tiled is supported, it will execute the full op here and we return
    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    enum ggml_type    const vec_dot_type     = type_traits_cpu[src0->type].vec_dot_type;
    ggml_from_float_t const from_float       = type_traits_cpu[vec_dot_type].from_float;
    int64_t           const vec_dot_num_rows = type_traits_cpu[src0->type].nrows;

    // TODO: a more efficient F16 x F16 path can be used here if ggml_prec_get_src(dst, 1) allows converting src1 to F16
    //       the code needs to be refactored to enable this (src1 is currently converted based on vec_dot_type alone)

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // src0 with a row stride is handled separately (see the comment on the helper);
    // everything past this point requires contiguous src0 rows.
    if (ggml_compute_forward_mul_mat_is_row_strided(dst)) {
        ggml_compute_forward_mul_mat_row_strided(params, dst);
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(src0->type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // nb01 >= nb00 - src0 is not transposed
    //   compute by src0 rows

    // TODO: extract to "extra_op"
#if GGML_USE_LLAMAFILE
    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

    const bool src1_cont = ggml_is_contiguous(src1);

    if (!params->use_ref && src1_cont) {
        if (ne02 == 1 && ne03 == 1 && ggml_is_contiguous(dst) && nb1 == (size_t) ne0 * sizeof(float)) {
            if (llamafile_sgemm(params,
                                ne01, ne11 * ne12 * ne13, ne00/ggml_blck_size(src0->type),
                                src0->data, nb01/ggml_type_size(src0->type),
                                src1->data, nb11/ggml_type_size(src1->type),
                                dst->data,  nb1/ggml_type_size(dst->type),
                                src0->type, src1->type, dst->type)) {
                ggml_compute_forward_mul_mat_scale(params, dst);
                return;
            }
            goto UseGgmlGemm1;
        }
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)src1->data + i12*nb12 + i13*nb13,
                                     nb11/ggml_type_size(src1->type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     src1->type,
                                     dst->type))
                    goto UseGgmlGemm1;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm1:;
#endif

    const bool need_convert = (src1->type != vec_dot_type);

    if (need_convert) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        // src1 is either packed from F32 or BF16 into vec_dot_type, or widened from F16 or BF16 into the F32 work buffer
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16 ||
                    (src1->type == GGML_TYPE_F16 && vec_dot_type == GGML_TYPE_F32));

    #if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = ith; i11 < ne11; i11 += nth) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                                ne10);
                }
            }
        }
    #else
        const int64_t bs = ggml_blck_size(vec_dot_type);

        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;

                    const int64_t ne10_block_size = (ne10_block_end - ne10_block_start) * bs;

                    if (src1->type == GGML_TYPE_F16) {
                        ggml_cpu_fp16_to_fp32((const ggml_fp16_t *) src1_row, (float *) wdata_row, ne10_block_size);
                    } else if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, ne10_block_size, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, ne10_block_size);
                    }
                }
            }
        }
    #endif
    }

    // This is the size of the first dimension of the result, so we can iterate that way. (see the ASSERT above, these are the same numbers)
    const int64_t nr0 = ne0;

    // This is the size of the rest of the dimensions of the result
    const int64_t nr1 = ne1 * ne2 * ne3;

    // Now select a reasonable chunk size.
    int chunk_size = 16;

    // We need to step up the size if it's small
    if (nr0 == 1 || nr1 == 1) {
#if defined(__s390x__)
        chunk_size = 1024;
#else
        chunk_size = 64;
#endif
    }

    // distribute the work across the inner or outer loop based on which one is larger
    // The number of chunks in the 0/1 dim.
    // CEIL(nr0/chunk_size)
    int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
    int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

    // If the chunking is poor for the number of threads on this setup, scrap the whole plan.  Re-chunk it by thread.
    //   Also, chunking by thread was measured to have perform better on NUMA systems.  See https://github.com/ggml-org/llama.cpp/pull/6915
    //   In theory, chunking should be just as useful on NUMA and non NUMA systems, but testing disagreed with that.
    if (nth == 1 || nchunk0 * nchunk1 < nth * 4 || ggml_is_numa()) {
        // distribute the thread work across the inner or outer loop based on which one is larger
        nchunk0 = nr0 > nr1 ? nth : 1; // parallelize by src0 rows
        nchunk1 = nr0 > nr1 ? 1 : nth; // parallelize by src1 rows
    }

    const bool need_chunk_ctr = (nth < nchunk0 * nchunk1);
    if (need_chunk_ctr && ith == 0) {
        // Every thread starts at ith, so the first unprocessed chunk is nth.  This save a bit of coordination right at the start.
        atomic_store_explicit(&params->threadpool->current_chunk, nth, memory_order_relaxed);
    }

    if (nth > 1 && (need_convert || need_chunk_ctr)) {
        ggml_barrier(params->threadpool);
    }

#if GGML_USE_LLAMAFILE
    if (!params->use_ref && need_convert) {
        const void* wdata = params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        if (ne02 == 1 && ne03 == 1 && ggml_is_contiguous(dst) && nb1 == (size_t) ne0 * sizeof(float)) {
            if (llamafile_sgemm(params,
                                ne01, ne11 * ne12 * ne13, ne00/ggml_blck_size(src0->type),
                                src0->data, nb01/ggml_type_size(src0->type),
                                wdata,      row_size/ggml_type_size(vec_dot_type),
                                dst->data,  nb1/ggml_type_size(dst->type),
                                src0->type, vec_dot_type, dst->type)) {
                ggml_compute_forward_mul_mat_scale(params, dst);
                return;
            }
            goto UseGgmlGemm2;
        }
        for (int64_t i13 = 0; i13 < ne13; i13++)
            for (int64_t i12 = 0; i12 < ne12; i12++)
                if (!llamafile_sgemm(params,
                                     ne01, ne11, ne00/ggml_blck_size(src0->type),
                                     (const char *)src0->data + i12/r2*nb02 + i13/r3*nb03,
                                     nb01/ggml_type_size(src0->type),
                                     (const char *)wdata + (i12*ne11 + i13*ne12*ne11)*row_size,
                                     row_size/ggml_type_size(vec_dot_type),
                                     (char *)dst->data + i12*nb2 + i13*nb3,
                                     nb1/ggml_type_size(dst->type),
                                     src0->type,
                                     vec_dot_type,
                                     dst->type))
                    goto UseGgmlGemm2;
        ggml_compute_forward_mul_mat_scale(params, dst);
        return;
    }
UseGgmlGemm2:;
#endif

    // The number of elements in each chunk
    const int64_t dr0 = GGML_PAD((nr0 + nchunk0 - 1) / nchunk0, vec_dot_num_rows);
    const int64_t dr1 = GGML_PAD((nr1 + nchunk1 - 1) / nchunk1, vec_dot_num_rows);

    // The first chunk comes from our thread_id, the rest will get auto-assigned.
    int current_chunk = ith;

    while (current_chunk < nchunk0 * nchunk1) {
        const int64_t ith0 = current_chunk % nchunk0;
        const int64_t ith1 = current_chunk / nchunk0;

        const int64_t ir0_start = dr0 * ith0;
        const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

        const int64_t ir1_start = dr1 * ith1;
        const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

        // dot kernels can handle 1 row and col at a time, but mmla kernels can process 2 rows and cols
        int64_t num_rows_per_vec_dot = vec_dot_num_rows;

        // these checks are needed to avoid crossing dim1 boundaries
        // can be optimized, but the logic would become more complicated, so keeping it like this for simplicity
        if ((nr0 % 2 != 0) || (ne11 % 2 != 0) || ((ir0_end - ir0_start) % 2 != 0) || ((ir1_end - ir1_start) % 2 != 0)) {
            num_rows_per_vec_dot = 1;
        }
        // the 2-row (mmla) store de-interleaves F32 values, a BF16 dst is stored one row at a time
        if (dst->type != GGML_TYPE_F32) {
            num_rows_per_vec_dot = 1;
        }
        ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, num_rows_per_vec_dot, ir0_start, ir0_end, ir1_start, ir1_end);

        if (nth >= nchunk0 * nchunk1) {
            break;
        }

        current_chunk = atomic_fetch_add_explicit(&params->threadpool->current_chunk, 1, memory_order_relaxed);
    }

    ggml_compute_forward_mul_mat_scale(params, dst);
}

// ggml_compute_forward_mul_mat_id

#define MMID_MATRIX_ROW(row_id, i1) matrix_rows[(row_id)*ids->ne[0]*ids->ne[1] + (i1)]

struct mmid_row_mapping {
    int32_t i1;
    int32_t i2;
};

static void ggml_compute_forward_mul_mat_id_one_chunk(
    struct ggml_tensor * dst,
    const struct ggml_tensor * src0,
    const struct ggml_tensor * src1,
    const struct ggml_tensor * ids,
    const int64_t cur_a,
    const int64_t ir0_start,
    const int64_t ir0_end,
    const int64_t ir1_start,
    const int64_t ir1_end,
    const char * src0_cur,
    const struct mmid_row_mapping * matrix_rows,
    const size_t row_size,
    const bool src1_cont,
    const void * wdata) {

    GGML_TENSOR_BINARY_OP_LOCALS

    const enum ggml_type type = src0->type;

    ggml_vec_dot_t const vec_dot      = type_traits_cpu[type].vec_dot;
    enum ggml_type const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    // stores the result: F32 is copied, BF16 is rounded
    ggml_from_float_t const from_float_dst = type_traits_cpu[dst->type].from_float;

    const int64_t blck_0 = 16;
    const int64_t blck_1 = 16;

    float tmp[16];

    for (int64_t iir1 = ir1_start; iir1 < ir1_end; iir1 += blck_1) {
        for (int64_t iir0 = ir0_start; iir0 < ir0_end; iir0 += blck_0) {
            for (int64_t ir1 = iir1; ir1 < iir1 + blck_1 && ir1 < ir1_end; ++ir1) {
                const int64_t _i12 = ir1; // logical row index for this expert

                struct mmid_row_mapping row_mapping = MMID_MATRIX_ROW(cur_a, _i12);
                const int id       = row_mapping.i1; // selected expert index

                const int64_t  i11 = id % ne11;
                const int64_t  i12 = row_mapping.i2; // row index in src1

                const int64_t  i1 = id;  // selected expert index
                const int64_t  i2 = i12; // row

                // desc: when src1 is not a contiguous memory block we have to calculate the offset using the strides
                //       if it is, then we have either copied the data to params->wdata and made it contiguous or we are using
                //       the original src1 data pointer, so we should index using the indices directly
                // TODO: this is a bit of a hack, we should probably have a better way to handle this
                const char * src1_col = (const char *) wdata +
                    (src1_cont || src1->type != vec_dot_type
                    ? (i11      + i12*ne11)*row_size
                    : (i11*nb11 + i12*nb12));

                char * dst_col = (char *) dst->data + (i1*nb1 + i2*nb2);

                for (int64_t ir0 = iir0; ir0 < iir0 + blck_0 && ir0 < ir0_end; ++ir0) {
                    vec_dot(ne00, &tmp[ir0 - iir0], 0, src0_cur + ir0*nb01, 0, src1_col, 0, 1);
                }

                from_float_dst(tmp, dst_col + iir0*nb0, MIN(iir0 + blck_0, ir0_end) - iir0);
            }
        }
    }
}

static void * incr_ptr_aligned(void ** p, size_t size, size_t align) {

    void * ptr = *p;
    ptr = (void *) GGML_PAD((uintptr_t) ptr, align);
    *p = (void *) ((char *) ptr + size);
    return ptr;
}

// apply the scale of as (src[3]) carried by ggml_mul_mat_id_ext: per-tensor [1],
// per-expert [n_expert] or per-channel-per-expert [n_out, n_expert], indexed via ids
static void ggml_compute_forward_mul_mat_id_scale(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {
    const struct ggml_tensor * scale = dst->src[3];
    if (!scale) {
        return;
    }

    const struct ggml_tensor * ids = dst->src[2];

    const int ith = params->ith;
    const int nth = params->nth;

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2];
    const int64_t ne02 = dst->src[0]->ne[2];
    const size_t  nb1 = dst->nb[1], nb2 = dst->nb[2];

    if (nth > 1) {
        ggml_barrier(params->threadpool);
    }

    const char * sd = (const char *) scale->data;
    const bool per_ch_exp = scale->ne[0] == ne0 && scale->ne[1] == ne02;
    const bool per_expert = ggml_nelements(scale) == ne02;
    const int64_t nr = ne1 * ne2;
    for (int64_t ir = ith; ir < nr; ir += nth) {
        const int64_t i1 = ir % ne1;
        const int64_t i2 = ir / ne1;
        const int32_t expert = *(const int32_t *) ((const char *) ids->data + i1*ids->nb[0] + i2*ids->nb[1]);
        if (expert < 0) {
            continue;
        }
        if (dst->type == GGML_TYPE_BF16) {
            ggml_bf16_t * dp = (ggml_bf16_t *) ((char *) dst->data + i1*nb1 + i2*nb2);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                const float s = *(const float *) (sd + (per_ch_exp ? expert*scale->nb[1] + i0*scale->nb[0] : per_expert ? expert*scale->nb[0] : 0));
                dp[i0] = GGML_FP32_TO_BF16(GGML_BF16_TO_FP32(dp[i0]) * s);
            }
            continue;
        }
        float * dp = (float *) ((char *) dst->data + i1*nb1 + i2*nb2);
        if (per_ch_exp) {
            const char * sp = sd + expert*scale->nb[1];
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= *(const float *) (sp + i0*scale->nb[0]);
            }
        } else {
            const float s = *(const float *) (sd + (per_expert ? expert*scale->nb[0] : 0));
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                dp[i0] *= s;
            }
        }
    }
}

static void ggml_compute_forward_mul_mat_id(
        const struct ggml_compute_params * params,
              struct ggml_tensor * dst) {

    const struct ggml_tensor * src0 = dst->src[0];
    const struct ggml_tensor * src1 = dst->src[1];
    const struct ggml_tensor * ids = dst->src[2];

    GGML_TENSOR_BINARY_OP_LOCALS

    const int ith = params->ith;
    const int nth = params->nth;

    const enum ggml_type type = src0->type;

    const bool src1_cont = ggml_is_contiguous(src1);

    enum ggml_type    const vec_dot_type = type_traits_cpu[type].vec_dot_type;
    ggml_from_float_t const from_float   = type_traits_cpu[vec_dot_type].from_float;

    // TODO: a more efficient F16 x F16 path can be used here if ggml_prec_get_src(dst, 1) allows converting src1 to F16
    //       the code needs to be refactored to enable this (src1 is currently converted based on vec_dot_type alone)

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16);
    GGML_ASSERT(nb0 == ggml_type_size(dst->type));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    // row groups
    const int n_ids = ids->ne[0]; // n_expert_used
    const int n_as  = ne02;       // n_expert

    // Fast path: if every (token, slot) id is negative (e.g. super-expert bypass miss or EP padding),
    // zero dst directly and skip src1 quantization, metadata setup, and the internal barrier.
    {
        bool any_active = false;
        for (int64_t iid1 = 0; iid1 < ids->ne[1] && !any_active; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                if (*(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]) >= 0) {
                    any_active = true;
                    break;
                }
            }
        }
        if (!any_active) {
            const int64_t total_pairs = ids->ne[1] * n_ids;
            if (total_pairs == 1) {
                const int64_t dr = (ne0 + nth - 1) / nth;
                const int64_t r0 = dr * ith;
                const int64_t r1 = MIN(r0 + dr, ne0);
                if (r0 < r1) {
                    memset((float *) dst->data + r0, 0, (size_t)(r1 - r0) * sizeof(float));
                }
            } else {
                for (int64_t q = ith; q < total_pairs; q += nth) {
                    const int64_t iid1 = q / n_ids;
                    const int64_t id   = q % n_ids;
                    memset((char *) dst->data + id*nb1 + iid1*nb2, 0, (size_t) ne0 * sizeof(float));
                }
            }
            return;
        }
    }

    void * wdata_cur = params->wdata;

    if (src1->type != vec_dot_type) {
        incr_ptr_aligned(&wdata_cur, ggml_row_size(vec_dot_type, ggml_nelements(src1)), sizeof(int64_t));
    }

    int64_t * matrix_row_counts = // [n_as]
        incr_ptr_aligned(&wdata_cur, n_as*sizeof(int64_t), sizeof(int64_t));

    struct mmid_row_mapping * matrix_rows = // [n_as][ids->ne[0]*ids->ne[1]]
        incr_ptr_aligned(&wdata_cur, n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping), sizeof(int64_t));

    char (*atomic_current_chunk)[CACHE_LINE_SIZE] = // [n_as]
        incr_ptr_aligned(&wdata_cur, CACHE_LINE_SIZE * n_as, CACHE_LINE_SIZE);

    // Tiled matmul (see tiled.h); per-thread work buffers, 0 bytes when disabled. The
    // reservation is unconditional, the per expert eligibility is decided at dispatch time
    char * tiled_scratch = incr_ptr_aligned(&wdata_cur, ggml_tiled_wdata_size(nth, dst), 64);

    GGML_ASSERT(params->wsize >= (size_t)((char *) wdata_cur - (char *) params->wdata));

    if (src1->type != vec_dot_type) {
        char * wdata = params->wdata;

        const size_t nbw0 = ggml_type_size(vec_dot_type);
        const size_t nbw1 = ggml_row_size(vec_dot_type, ne10);
        const size_t nbw2 = nbw1*ne11;
        const size_t nbw3 = nbw2*ne12;

        assert(params->wsize >= ne13*nbw3);
        GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);

#if 0
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = ith; i12 < ne12; i12 += nth) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    from_float((float *)((char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11),
                               (void *)               (wdata + i13*nbw3 + i12*nbw2 + i11*nbw1),
                               ne10);
                }
            }
        }
#else
        for (int64_t i13 = 0; i13 < ne13; ++i13) {
            for (int64_t i12 = 0; i12 < ne12; ++i12) {
                for (int64_t i11 = 0; i11 < ne11; ++i11) {
                    size_t bs = ggml_blck_size(vec_dot_type);
                    int64_t ne10_block_start = (ith * ne10/bs) / nth;
                    int64_t ne10_block_end   = ((ith + 1) * ne10/bs) / nth;
                    const void * src1_row  = (const char *) src1->data + i13*nb13 + i12*nb12 + i11*nb11 + ne10_block_start*bs*nb10;
                    void       * wdata_row =                    wdata  + i13*nbw3 + i12*nbw2 + i11*nbw1 + ne10_block_start*nbw0;
                    if (src1->type == GGML_TYPE_BF16) {
                        ggml_cpu_bf16_to_vec_dot_type((const ggml_bf16_t *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs, vec_dot_type);
                    } else {
                        from_float((const float *) src1_row, wdata_row, (ne10_block_end - ne10_block_start) * bs);
                    }
                }
            }
        }
#endif
    }

    // A negative expert id marks a SKIPPED (token, slot) pair: no matmul runs for it and its dst row is zero. Expert-parallel training pads the row buffer of a rank to a static worst-case
    // shape and tags the rows past the live ones with -1, so the padding costs no compute (src/llama-ep.cpp, the sort-and-compact dispatch). Spread over the threads, ids are read only.
    for (int64_t q = ith; q < ids->ne[1]*n_ids; q += nth) {
        const int64_t iid1 = q / n_ids;
        const int64_t id   = q % n_ids;
        if (*(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]) < 0) {
            memset((char *) dst->data + id*nb1 + iid1*nb2, 0, ne0*nb0);
        }
    }

    if (ith == 0) {
        // initialize matrix_row_counts
        memset(matrix_row_counts, 0, n_as*sizeof(int64_t));

        // group rows by src0 matrix
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; ++iid1) {
            for (int id = 0; id < n_ids; ++id) {
                const int32_t i02 = *(const int32_t *) ((const char *) ids->data + iid1*ids->nb[1] + id*ids->nb[0]);

                if (i02 < 0) {
                    continue;   // skipped pair (see above): its dst row is zeroed before the barrier
                }
                assert(i02 < n_as);

                MMID_MATRIX_ROW(i02, matrix_row_counts[i02]) = (struct mmid_row_mapping) {id, iid1};
                matrix_row_counts[i02] += 1;
            }
        }
    }

    // reset current_chunk
    for (int cur_a = ith; cur_a < n_as; cur_a += nth) {
        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);
        *current_chunk_ctr = nth;
    }

    ggml_barrier(params->threadpool);

    for (int cur_a = 0; cur_a < n_as; ++cur_a) {
        const int64_t cne1 = matrix_row_counts[cur_a];

        if (cne1 == 0) {
            continue;
        }

        // tiled takes over if profitable for this expert (see tiled.h)
        if (ggml_compute_forward_mul_mat_id_tiled(params, dst, cur_a, cne1, (const int32_t *) &MMID_MATRIX_ROW(cur_a, 0), tiled_scratch)) {
            continue;
        }

        const char * src0_cur = (const char *) src0->data + cur_a * nb02;
        const void * wdata = (src1->type == vec_dot_type) ? src1->data : params->wdata;
        const size_t row_size = ggml_row_size(vec_dot_type, ne10);

        const int64_t nr0 = ne01;
        const int64_t nr1 = cne1;

        int chunk_size = 16;
        if (nr0 == 1 || nr1 == 1) {
            chunk_size = 64;
        }

        // disable for NUMA
        const bool disable_chunking = ggml_is_numa();

        int64_t nchunk0 = (nr0 + chunk_size - 1) / chunk_size;
        int64_t nchunk1 = (nr1 + chunk_size - 1) / chunk_size;

        if (nchunk0 * nchunk1 < nth * 4 || disable_chunking) {
            nchunk0 = nr0 > nr1 ? nth : 1;
            nchunk1 = nr0 > nr1 ? 1 : nth;
        }

        const int64_t dr0 = (nr0 + nchunk0 - 1) / nchunk0;
        const int64_t dr1 = (nr1 + nchunk1 - 1) / nchunk1;

        int current_chunk = ith;

        atomic_int * current_chunk_ctr = (atomic_int *)(atomic_current_chunk + cur_a);

        while (current_chunk < nchunk0 * nchunk1) {
            const int64_t ith0 = current_chunk % nchunk0;
            const int64_t ith1 = current_chunk / nchunk0;

            const int64_t ir0_start = dr0 * ith0;
            const int64_t ir0_end = MIN(ir0_start + dr0, nr0);

            const int64_t ir1_start = dr1 * ith1;
            const int64_t ir1_end = MIN(ir1_start + dr1, nr1);

            ggml_compute_forward_mul_mat_id_one_chunk(
                dst, src0, src1, ids, cur_a,
                ir0_start, ir0_end, ir1_start, ir1_end,
                src0_cur, matrix_rows, row_size, src1_cont, wdata
            );

            if (nth >= nchunk0 * nchunk1) {
                break;
            }

            current_chunk = atomic_fetch_add_explicit(current_chunk_ctr, 1, memory_order_relaxed);
        }
    }

    ggml_compute_forward_mul_mat_id_scale(params, dst);
}

/////////////////////////////////

static void ggml_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * tensor) {
    GGML_ASSERT(params);

    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {
        return;
    }

    // extra_buffer op?
    if (ggml_cpu_extra_compute_forward(params, tensor)) {
        if (tensor->op == GGML_OP_MUL_MAT) {
            ggml_compute_forward_mul_mat_scale(params, tensor);
        } else if (tensor->op == GGML_OP_MUL_MAT_ID) {
            ggml_compute_forward_mul_mat_id_scale(params, tensor);
        }
        return;
    }

    switch (tensor->op) {
        case GGML_OP_DUP:
            {
                ggml_compute_forward_dup(params, tensor);
            } break;
        case GGML_OP_ADD:
            {
                ggml_compute_forward_add(params, tensor);
            } break;
        case GGML_OP_ADD_ID:
            {
                ggml_compute_forward_add_id(params, tensor);
            } break;
        case GGML_OP_ACC:
            {
                ggml_compute_forward_acc(params, tensor);
            } break;
        case GGML_OP_SUB:
            {
                ggml_compute_forward_sub(params, tensor);
            } break;
        case GGML_OP_MUL:
            {
                ggml_compute_forward_mul(params, tensor);
            } break;
        case GGML_OP_DIV:
            {
                ggml_compute_forward_div(params, tensor);
            } break;
        case GGML_OP_SQR:
            {
                ggml_compute_forward_sqr(params, tensor);
            } break;
        case GGML_OP_SQRT:
            {
                ggml_compute_forward_sqrt(params, tensor);
            } break;
        case GGML_OP_LOG:
            {
                ggml_compute_forward_log(params, tensor);
            } break;
        case GGML_OP_SIN:
            {
                ggml_compute_forward_sin(params, tensor);
            } break;
        case GGML_OP_COS:
            {
                ggml_compute_forward_cos(params, tensor);
            } break;
        case GGML_OP_SUM:
            {
                ggml_compute_forward_sum(params, tensor);
            } break;
        case GGML_OP_SUM_ROWS:
            {
                ggml_compute_forward_sum_rows(params, tensor);
            } break;
        case GGML_OP_CUMSUM:
            {
                ggml_compute_forward_cumsum(params, tensor);
            } break;
        case GGML_OP_MEAN:
            {
                ggml_compute_forward_mean(params, tensor);
            } break;
        case GGML_OP_ARGMAX:
            {
                ggml_compute_forward_argmax(params, tensor);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                ggml_compute_forward_count_equal(params, tensor);
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_compute_forward_repeat(params, tensor);
            } break;
        case GGML_OP_REPEAT_BACK:
            {
                ggml_compute_forward_repeat_back(params, tensor);
            } break;
        case GGML_OP_CONCAT:
            {
                ggml_compute_forward_concat(params, tensor);
            } break;
        case GGML_OP_SILU_BACK:
            {
                ggml_compute_forward_silu_back(params, tensor);
            } break;
        case GGML_OP_GELU_BACK:
            {
                ggml_compute_forward_gelu_back(params, tensor);
            } break;
        case GGML_OP_SIGMOID_BACK:
            {
                ggml_compute_forward_sigmoid_back(params, tensor);
            } break;
        case GGML_OP_NORM:
            {
                ggml_compute_forward_norm(params, tensor);
            } break;
        case GGML_OP_NORM_BACK:
            {
                ggml_compute_forward_norm_back(params, tensor);
            } break;
        case GGML_OP_RMS_NORM:
            {
                ggml_compute_forward_rms_norm(params, tensor);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                ggml_compute_forward_rms_norm_back(params, tensor);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                ggml_compute_forward_group_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM:
            {
                ggml_compute_forward_l2_norm(params, tensor);
            } break;
        case GGML_OP_L2_NORM_BACK:
            {
                ggml_compute_forward_l2_norm_back(params, tensor);
            } break;
        case GGML_OP_MUL_MAT:
            {
                ggml_compute_forward_mul_mat(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                ggml_compute_forward_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_OUT_PROD:
            {
                ggml_compute_forward_out_prod(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID_BACK_W:
            {
                ggml_compute_forward_mul_mat_id_back_w(params, tensor);
            } break;
        case GGML_OP_MUL_MAT_ID_BACK_X:
            {
                ggml_compute_forward_mul_mat_id_back_x(params, tensor);
            } break;
        case GGML_OP_SCALE:
            {
                ggml_compute_forward_scale(params, tensor);
            } break;
        case GGML_OP_ADD_SCALED:
            {
                ggml_compute_forward_add_scaled(params, tensor);
            } break;
        case GGML_OP_MHC_PRE:
            {
                ggml_compute_forward_mhc_pre(params, tensor);
            } break;
        case GGML_OP_MHC_POST:
            {
                ggml_compute_forward_mhc_post(params, tensor);
            } break;
        case GGML_OP_DSA_ATTN:
            {
                ggml_compute_forward_dsa_attn(params, tensor);
            } break;
        case GGML_OP_DSA_IDX_REDUCE:
            {
                ggml_compute_forward_dsa_idx_reduce(params, tensor);
            } break;
        case GGML_OP_DSV4_ACTQ:
            {
                ggml_compute_forward_dsv4_actq(params, tensor);
            } break;
        case GGML_OP_DSV4_MOE_WSUM:
            {
                ggml_compute_forward_dsv4_moe_wsum(params, tensor);
            } break;
        case GGML_OP_DSV4_IDX_SCORE:
            {
                ggml_compute_forward_dsv4_idx_score(params, tensor);
            } break;
        case GGML_OP_DSV4_TOPK:
            {
                ggml_compute_forward_dsv4_topk(params, tensor);
            } break;
        case GGML_OP_LITTLEBIT_MUL_MAT:
            {
                ggml_compute_forward_littlebit_mul_mat(params, tensor);
            } break;
        case GGML_OP_LITTLEBIT_MUL_MAT_ID:
            {
                ggml_compute_forward_littlebit_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_LITTLEBIT_UNPACK:
            {
                ggml_compute_forward_littlebit_unpack(params, tensor);
            } break;
        case GGML_OP_TEQUILA_MUL_MAT:
            {
                ggml_compute_forward_tequila_mul_mat(params, tensor);
            } break;
        case GGML_OP_TEQUILA_MUL_MAT_ID:
            {
                ggml_compute_forward_tequila_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_BITCOS_MUL_MAT:
            {
                ggml_compute_forward_bitcos_mul_mat(params, tensor);
            } break;
        case GGML_OP_BITCOS_MUL_MAT_ID:
            {
                ggml_compute_forward_bitcos_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_TUCKER_CONTRACT:
            {
                ggml_compute_forward_tucker_contract(params, tensor);
            } break;
        case GGML_OP_SPARSE_CSR_MUL_MAT:
            {
                ggml_compute_forward_sparse_csr_mul_mat(params, tensor);
            } break;
        case GGML_OP_SPARSE_CSR_MUL_MAT_ID:
            {
                ggml_compute_forward_sparse_csr_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_SUPER_EXPERT_ROUTE:
            {
                ggml_compute_forward_super_expert_route(params, tensor);
            } break;
        case GGML_OP_NESTQUANT_E8_MUL_MAT:
            {
                ggml_compute_forward_nestquant_e8_mul_mat(params, tensor);
            } break;
        case GGML_OP_NESTQUANT_E8_MUL_MAT_ID:
            {
                ggml_compute_forward_nestquant_e8_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_FLUTE_LUT_MUL_MAT:
            {
                ggml_compute_forward_flute_lut_mul_mat(params, tensor);
            } break;
        case GGML_OP_FLUTE_LUT_MUL_MAT_ID:
            {
                ggml_compute_forward_flute_lut_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_QTIP_MUL_MAT:
            {
                ggml_compute_forward_qtip_mul_mat(params, tensor);
            } break;
        case GGML_OP_QTIP_MUL_MAT_ID:
            {
                ggml_compute_forward_qtip_mul_mat_id(params, tensor);
            } break;
        case GGML_OP_DYNAEXQ_OVERRIDE_ID:
            {
                ggml_compute_forward_dynaexq_override_id(params, tensor);
            } break;
        case GGML_OP_SET:
            {
                ggml_compute_forward_set(params, tensor);
            } break;
        case GGML_OP_CPY:
            {
                ggml_compute_forward_cpy(params, tensor);
            } break;
        case GGML_OP_CONT:
            {
                ggml_compute_forward_cont(params, tensor);
            } break;
        case GGML_OP_GET_ROWS:
            {
                ggml_compute_forward_get_rows(params, tensor);
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                ggml_compute_forward_get_rows_back(params, tensor);
            } break;
        case GGML_OP_SET_ROWS:
            {
                ggml_compute_forward_set_rows(params, tensor);
            } break;
        case GGML_OP_DIAG:
            {
                ggml_compute_forward_diag(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                ggml_compute_forward_soft_max(params, tensor);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                ggml_compute_forward_soft_max_ext_back(params, tensor);
            } break;
        case GGML_OP_ROPE:
            {
                ggml_compute_forward_rope(params, tensor);
            } break;
        case GGML_OP_ROPE_BACK:
            {
                ggml_compute_forward_rope_back(params, tensor);
            } break;
        case GGML_OP_CLAMP:
            {
                ggml_compute_forward_clamp(params, tensor);
            } break;
        case GGML_OP_FWHT:
            {
                ggml_compute_forward_fwht(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_compute_forward_conv_transpose_1d(params, tensor);
            } break;
        case GGML_OP_IM2COL:
            {
                ggml_compute_forward_im2col(params, tensor);
            } break;
        case GGML_OP_IM2COL_BACK:
            {
                ggml_compute_forward_im2col_back_f32(params, tensor);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                ggml_compute_forward_im2col_3d(params, tensor);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                ggml_compute_forward_col2im_1d(params, tensor);
            } break;
        case GGML_OP_CONV_2D:
            {
                ggml_compute_forward_conv_2d(params, tensor);
            } break;
        case GGML_OP_CONV_3D:
            {
                ggml_compute_forward_conv_3d(params, tensor);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                ggml_compute_forward_conv_2d_dw(params, tensor);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                ggml_compute_forward_conv_transpose_2d(params, tensor);
            } break;
        case GGML_OP_POOL_1D:
            {
                ggml_compute_forward_pool_1d(params, tensor);
            } break;
        case GGML_OP_POOL_2D:
            {
                ggml_compute_forward_pool_2d(params, tensor);
            } break;
        case GGML_OP_POOL_2D_BACK:
            {
                ggml_compute_forward_pool_2d_back(params, tensor);
            } break;
        case GGML_OP_UPSCALE:
            {
                ggml_compute_forward_upscale(params, tensor);
            } break;
        case GGML_OP_PAD:
            {
                ggml_compute_forward_pad(params, tensor);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                ggml_compute_forward_pad_reflect_1d(params, tensor);
            } break;
        case GGML_OP_ROLL:
            {
                ggml_compute_forward_roll(params, tensor);
            } break;
        case GGML_OP_ARANGE:
            {
                ggml_compute_forward_arange(params, tensor);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                ggml_compute_forward_timestep_embedding(params, tensor);
            } break;
        case GGML_OP_ARGSORT:
            {
                ggml_compute_forward_argsort(params, tensor);
            } break;
        case GGML_OP_TOP_K:
            {
                ggml_compute_forward_top_k(params, tensor);
            } break;
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_TOP_K_MASK_INPLACE:
            {
                ggml_compute_forward_top_k_mask(params, tensor);
            } break;
        case GGML_OP_MOE_SPEC_MASK:
            {
                ggml_compute_forward_moe_spec_mask(params, tensor);
            } break;
        case GGML_OP_KV_2KB_ENCODE:
            {
                ggml_compute_forward_kv_2kb_encode(params, tensor);
            } break;
        case GGML_OP_KV_2KB_ATTN:
            {
                ggml_compute_forward_kv_2kb_attn(params, tensor);
            } break;
        case GGML_OP_LEAKY_RELU:
            {
                ggml_compute_forward_leaky_relu(params, tensor);
            } break;
        case GGML_OP_TRI:
            {
                ggml_compute_forward_tri(params, tensor);
            } break;
        case GGML_OP_FILL:
            {
                ggml_compute_forward_fill(params, tensor);
            } break;
        case GGML_OP_SLEEP:
            {
                ggml_compute_forward_sleep(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                ggml_compute_forward_flash_attn_ext(params, tensor);
            } break;
        case GGML_OP_SPARSE_ATTN:
            {
                ggml_compute_forward_sparse_attn(params, tensor);
            } break;
        case GGML_OP_SKETCH_TOPK:
            {
                ggml_compute_forward_sketch_topk(params, tensor);
            } break;
        case GGML_OP_FLASH_ATTN_BACK:
            {
                ggml_compute_forward_flash_attn_back(params, tensor);
            } break;
        case GGML_OP_SSM_CONV:
            {
                ggml_compute_forward_ssm_conv(params, tensor);
            } break;
        case GGML_OP_SSM_CONV_BACK:
            {
                ggml_compute_forward_ssm_conv_back(params, tensor);
            } break;
        case GGML_OP_KDA_STEP:
            {
                ggml_compute_forward_kda_step(params, tensor);
            } break;
        case GGML_OP_KDA_CONV:
            {
                ggml_compute_forward_kda_conv(params, tensor);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                ggml_compute_forward_ssm_scan(params, tensor);
            } break;
        case GGML_OP_WIN_PART:
            {
                ggml_compute_forward_win_part(params, tensor);
            } break;
        case GGML_OP_WIN_UNPART:
            {
                ggml_compute_forward_win_unpart(params, tensor);
            } break;
        case GGML_OP_UNARY:
            {
                ggml_compute_forward_unary(params, tensor);
            } break;
        case GGML_OP_GLU:
            {
                ggml_compute_forward_glu(params, tensor);
            } break;
        case GGML_OP_GET_REL_POS:
            {
                ggml_compute_forward_get_rel_pos(params, tensor);
            } break;
        case GGML_OP_ADD_REL_POS:
            {
                ggml_compute_forward_add_rel_pos(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV6:
            {
                ggml_compute_forward_rwkv_wkv6(params, tensor);
            } break;
        case GGML_OP_GATED_LINEAR_ATTN:
            {
                ggml_compute_forward_gla(params, tensor);
            } break;
        case GGML_OP_RWKV_WKV7:
            {
                ggml_compute_forward_rwkv_wkv7(params, tensor);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                ggml_compute_forward_solve_tri(params, tensor);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                ggml_compute_forward_gated_delta_net(params, tensor);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                ggml_compute_forward_lightning_indexer(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_COMB:
            {
                ggml_compute_forward_dsv4_hc_comb(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                ggml_compute_forward_dsv4_hc_pre(params, tensor);
            } break;
        case GGML_OP_DSV4_HC_POST:
            {
                ggml_compute_forward_dsv4_hc_post(params, tensor);
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                ggml_compute_forward_map_custom1(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM2:
            {
                ggml_compute_forward_map_custom2(params, tensor);
            }
            break;
        case GGML_OP_MAP_CUSTOM3:
            {
                ggml_compute_forward_map_custom3(params, tensor);
            }
            break;
        case GGML_OP_CUSTOM:
            {
                ggml_compute_forward_custom(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            {
                ggml_compute_forward_cross_entropy_loss(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_back(params, tensor);
            }
            break;
        case GGML_OP_TOPK_TAIL_KL:
            {
                ggml_compute_forward_topk_tail_kl(params, tensor);
            }
            break;
        case GGML_OP_TOPK_TAIL_KL_BACK:
            {
                ggml_compute_forward_topk_tail_kl_back(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED:
            {
                ggml_compute_forward_cross_entropy_loss_chunked(params, tensor);
            }
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK:
            {
                ggml_compute_forward_cross_entropy_loss_chunked_back(params, tensor);
            }
            break;
        case GGML_OP_GLU_BACK:
            {
                ggml_compute_forward_glu_back(params, tensor);
            }
            break;
        case GGML_OP_MUL_MAT_LORA:
            {
                ggml_compute_forward_mul_mat_lora(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                ggml_compute_forward_opt_step_adamw(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_SGD:
            {
                ggml_compute_forward_opt_step_sgd(params, tensor);
            }
            break;
        case GGML_OP_OPT_STEP_EX:
            {
                ggml_compute_forward_opt_step_ex(params, tensor);
            }
            break;
        case GGML_OP_NONE:
            {
                // nop
            } break;
        case GGML_OP_RESHAPE:
            {
                // nop
            } break;
        case GGML_OP_PERMUTE:
            {
                // nop
            } break;
        case GGML_OP_VIEW:
            {
                // nop
            } break;
        case GGML_OP_TRANSPOSE:
            {
                // nop
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
    }
}

// Android's libc implementation "bionic" does not support setting affinity
#if defined(__gnu_linux__)
static void set_numa_thread_affinity(int thread_n) {
    if (!ggml_is_numa()) {
        return;
    }

    int node_num;
    int rv;
    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    switch(g_state.numa.numa_strategy) {
        case GGML_NUMA_STRATEGY_DISTRIBUTE:
            // run thread on node_num thread_n / (threads per node)
            node_num = thread_n % g_state.numa.n_nodes;
            break;
        case GGML_NUMA_STRATEGY_ISOLATE:
            // run thread on current_node
            node_num = g_state.numa.current_node;
            break;
        case GGML_NUMA_STRATEGY_NUMACTL:
            // use the cpuset that numactl gave us
            rv = pthread_setaffinity_np(pthread_self(), setsize, &g_state.numa.cpuset);
            if (rv) {
                fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n",strerror(rv));
            }
            return;
        default:
            return;
    }

    struct ggml_numa_node * node = &g_state.numa.nodes[node_num];

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (size_t i = 0; i < node->n_cpus; ++i) {
        CPU_SET_S(node->cpus[i], setsize, cpus);
    }

    rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
            fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}

static void clear_numa_thread_affinity(void) {
    if (!ggml_is_numa()) {
        return;
    }

    size_t setsize = CPU_ALLOC_SIZE(g_state.numa.total_cpus);

    cpu_set_t * cpus = CPU_ALLOC(g_state.numa.total_cpus);
    CPU_ZERO_S(setsize, cpus);
    for (unsigned i = 0; i < g_state.numa.total_cpus; ++i) {
        CPU_SET_S(i, setsize, cpus);
    }

    int rv = pthread_setaffinity_np(pthread_self(), setsize, cpus);
    if (rv) {
        fprintf(stderr, "warning: pthread_setaffinity_np() failed: %s\n", strerror(rv));
    }

    CPU_FREE(cpus);
}
#else
// TODO: Windows etc.
// (the linux implementation may also work on BSD, someone should test)
static void set_numa_thread_affinity(int thread_n) { UNUSED(thread_n);  }
static void clear_numa_thread_affinity(void) {}
#endif

static int ggml_get_n_tasks(struct ggml_tensor * node, int n_threads) {
    int n_tasks = 0;

    if (ggml_is_empty(node)) {
        // no need to multi-thread a no-op
        n_tasks = 1;
        return n_tasks;
    }

    switch (node->op) {
        case GGML_OP_CPY:
        case GGML_OP_DUP:
        case GGML_OP_CONT:
        case GGML_OP_ADD:
        case GGML_OP_ADD_SCALED:
        case GGML_OP_MHC_PRE:
        case GGML_OP_MHC_POST:
        case GGML_OP_ADD_ID:
        case GGML_OP_ACC:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_FILL:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SUB:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_LOG:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_ARGMAX:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_SOLVE_TRI:
        case GGML_OP_GATED_DELTA_NET:
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_REPEAT:
        case GGML_OP_REPEAT_BACK:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SLEEP:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(node)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                case GGML_UNARY_OP_SIGN_STE:
                case GGML_UNARY_OP_MXFP4_EDEN_STE:
                    {
                        n_tasks = 1;
                    } break;

                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_XIELU:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(node)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_LIMIT:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    {
                        n_tasks = n_threads;
                    } break;
                default:
                    GGML_ABORT("fatal error");
            }
            break;
        case GGML_OP_SILU_BACK:
        case GGML_OP_GELU_BACK:
        case GGML_OP_SIGMOID_BACK:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_NORM:
        case GGML_OP_NORM_BACK:
        case GGML_OP_RMS_NORM:
        case GGML_OP_RMS_NORM_BACK:
        case GGML_OP_L2_NORM:
        case GGML_OP_L2_NORM_BACK:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_CONCAT:
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_MUL_MAT_ID_BACK_W:
        case GGML_OP_MUL_MAT_ID_BACK_X:
        case GGML_OP_OUT_PROD:
        case GGML_OP_SET_ROWS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_GET_ROWS:
            {
                // waking the other threads costs more than a small lookup, e.g. when this is the only CPU node of an offloaded model
                n_tasks = ggml_nelements(node) >= 262144 ? n_threads : 1;
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_SET:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS_BACK:
        case GGML_OP_DIAG:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_SOFT_MAX_BACK:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
        case GGML_OP_ADD_REL_POS:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_CLAMP:
            {
                n_tasks = 1; //TODO
            } break;
        case GGML_OP_FWHT:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_tasks = MIN(n_threads, ggml_nrows(node->src[0]));
            } break;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_BACK:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_3D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_COL2IM_1D:
        case GGML_OP_CONV_TRANSPOSE_1D:
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_POOL_1D:
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_2D_BACK:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ROLL:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_TOP_K_MASK:
        case GGML_OP_TOP_K_MASK_INPLACE:
        case GGML_OP_MOE_SPEC_MASK:
        case GGML_OP_KV_2KB_ENCODE:
        case GGML_OP_KV_2KB_ATTN:
        case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_SPARSE_ATTN:
        case GGML_OP_SKETCH_TOPK:
        case GGML_OP_FLASH_ATTN_BACK:
        case GGML_OP_SSM_CONV:
        case GGML_OP_SSM_CONV_BACK:
        case GGML_OP_SSM_SCAN:
        case GGML_OP_KDA_STEP:
        case GGML_OP_KDA_CONV:
        case GGML_OP_DSA_ATTN:
        case GGML_OP_DSA_IDX_REDUCE:
        case GGML_OP_DSV4_ACTQ:
        case GGML_OP_DSV4_MOE_WSUM:
        case GGML_OP_DSV4_IDX_SCORE:
        case GGML_OP_DSV4_TOPK:
        case GGML_OP_LITTLEBIT_MUL_MAT:
        case GGML_OP_LITTLEBIT_MUL_MAT_ID:
        case GGML_OP_LITTLEBIT_UNPACK:
        case GGML_OP_TEQUILA_MUL_MAT:
        case GGML_OP_TEQUILA_MUL_MAT_ID:
        case GGML_OP_BITCOS_MUL_MAT:
        case GGML_OP_BITCOS_MUL_MAT_ID:
        case GGML_OP_TUCKER_CONTRACT:
        case GGML_OP_SPARSE_CSR_MUL_MAT:
        case GGML_OP_SPARSE_CSR_MUL_MAT_ID:
        case GGML_OP_SUPER_EXPERT_ROUTE:
        case GGML_OP_NESTQUANT_E8_MUL_MAT:
        case GGML_OP_NESTQUANT_E8_MUL_MAT_ID:
        case GGML_OP_FLUTE_LUT_MUL_MAT:
        case GGML_OP_FLUTE_LUT_MUL_MAT_ID:
        case GGML_OP_QTIP_MUL_MAT:
        case GGML_OP_QTIP_MUL_MAT_ID:
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            {
                const int64_t n_heads = node->src[1]->ne[1];
                n_tasks = MIN(n_threads, n_heads);
            } break;
        case GGML_OP_WIN_PART:
        case GGML_OP_WIN_UNPART:
        case GGML_OP_GET_REL_POS:
        case GGML_OP_DYNAEXQ_OVERRIDE_ID:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_MAP_CUSTOM1:
            {
                struct ggml_map_custom1_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM2:
            {
                struct ggml_map_custom2_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_MAP_CUSTOM3:
            {
                struct ggml_map_custom3_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CUSTOM:
            {
                struct ggml_custom_op_params p;
                memcpy(&p, node->op_params, sizeof(p));
                if (p.n_tasks == GGML_N_TASKS_MAX) {
                    n_tasks = n_threads;
                } else {
                    n_tasks = MIN(p.n_tasks, n_threads);
                }
            } break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_TOPK_TAIL_KL:
        case GGML_OP_TOPK_TAIL_KL_BACK:
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED:
        case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK:
        case GGML_OP_GLU_BACK:
        case GGML_OP_MUL_MAT_LORA:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_OPT_STEP_EX:
            {
                n_tasks = n_threads;
            } break;
        case GGML_OP_NONE:
            {
                n_tasks = 1;
            } break;
        case GGML_OP_COUNT:
            {
                GGML_ABORT("fatal error");
            }
        default:
            {
                fprintf(stderr, "%s: op not implemented: ", __func__);
                if (node->op < GGML_OP_COUNT) {
                    fprintf(stderr, "%s\n", ggml_op_name(node->op));
                } else {
                    fprintf(stderr, "%d\n", node->op);
                }
                GGML_ABORT("fatal error");
            }
    }

    assert(n_tasks > 0);

    return n_tasks;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data);

#if defined(_WIN32)
#include "windows.h"

// TODO: support > 64 CPUs
static bool ggml_thread_apply_affinity(bool * mask) {
    HANDLE    h = GetCurrentThread();
    uint64_t  bitmask = 0ULL;

    assert(GGML_MAX_N_THREADS >= 64);

    for (int32_t i = 0; i < 8; i++) {
        int32_t idx = i * 8;
        uint8_t val = 0;
        val |= mask[idx + 0] << 0;
        val |= mask[idx + 1] << 1;
        val |= mask[idx + 2] << 2;
        val |= mask[idx + 3] << 3;
        val |= mask[idx + 4] << 4;
        val |= mask[idx + 5] << 5;
        val |= mask[idx + 6] << 6;
        val |= mask[idx + 7] << 7;
        bitmask |= (uint64_t)val << idx;
    }

    for (int32_t i = 64; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            fprintf(stderr, "warn: setting thread-affinity for > 64 CPUs isn't supported on windows!\n");
            break;
        }
    }

    DWORD_PTR m = (DWORD_PTR)bitmask;

    m = SetThreadAffinityMask(h, m);

    return m != 0;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    // Note that on Windows the Process Priority Class must be updated in order to set Thread priority.
    // This is up to the applications.
    DWORD p = THREAD_PRIORITY_NORMAL;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      p = THREAD_PRIORITY_BELOW_NORMAL;  break;
        case GGML_SCHED_PRIO_NORMAL:   p = THREAD_PRIORITY_NORMAL;        break;
        case GGML_SCHED_PRIO_MEDIUM:   p = THREAD_PRIORITY_ABOVE_NORMAL;  break;
        case GGML_SCHED_PRIO_HIGH:     p = THREAD_PRIORITY_HIGHEST;       break;
        case GGML_SCHED_PRIO_REALTIME: p = THREAD_PRIORITY_TIME_CRITICAL; break;
    }

    if (prio != GGML_SCHED_PRIO_LOW) {
        // Tell Windows that this thread should not be throttled (needs its own CPU core).
        // Newer Windows 11 versions aggressively park (offline) CPU cores and often place
        // all our threads onto the first 4 cores which results in terrible performance with
        // n_threads > 4
        #if _WIN32_WINNT >= 0x0602
        THREAD_POWER_THROTTLING_STATE t;
        ZeroMemory(&t, sizeof(t));
        t.Version     = THREAD_POWER_THROTTLING_CURRENT_VERSION;
        t.ControlMask = THREAD_POWER_THROTTLING_EXECUTION_SPEED;
        t.StateMask   = 0;

        if (!SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &t, sizeof(t))) {
            GGML_LOG_DEBUG("failed to disable thread power throttling %d : (%d)\n", prio, (int) GetLastError());
            return false;
        }
        #endif
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    if (!SetThreadPriority(GetCurrentThread(), p)) {
        fprintf(stderr, "warn: failed to set thread priority %d : (%d)\n", prio, (int) GetLastError());
        return false;
    }

    return true;
}

#elif defined(__APPLE__)
#include <sys/types.h>
#include <sys/resource.h>

static bool ggml_thread_apply_affinity(const bool * mask) {
    // Not supported on Apple platforms
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        // TODO: there seems to be no way to set lower prio on Apple platforms
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#elif defined(__linux__)
// TODO: this may not work on BSD, to be verified

static bool ggml_thread_apply_affinity(const bool * mask) {
    cpu_set_t cpuset;
    int err;

    CPU_ZERO(&cpuset);

    for (uint32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) {
            GGML_PRINT_DEBUG("Thread %lx: adding %d to cpuset\n", pthread_self(), i);
            CPU_SET(i, &cpuset);
        }
    }

#ifdef __ANDROID__
    err = sched_setaffinity(0, sizeof(cpuset), &cpuset);
    if (err < 0) {
        err = errno;
    }
#else
    err = pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
#endif
    if (err != 0) {
        fprintf(stderr, "warn: failed to set affinity mask 0x%llx : %s (%d)\n", (unsigned long long)mask, strerror(err), err);
        return false;
    }

    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    struct sched_param p;
    int32_t policy = SCHED_OTHER;
    switch (prio) {
        case GGML_SCHED_PRIO_LOW:      policy = SCHED_BATCH; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_NORMAL:   policy = SCHED_OTHER; p.sched_priority = 0;  break;
        case GGML_SCHED_PRIO_MEDIUM:   policy = SCHED_FIFO;  p.sched_priority = 40; break;
        case GGML_SCHED_PRIO_HIGH:     policy = SCHED_FIFO;  p.sched_priority = 80; break;
        case GGML_SCHED_PRIO_REALTIME: policy = SCHED_FIFO;  p.sched_priority = 90; break;
    }

    if (prio == GGML_SCHED_PRIO_NORMAL) {
        // Keep inherited policy/priority
        return true;
    }

    int32_t err = pthread_setschedparam(pthread_self(), policy, &p);
    if (err != 0) {
        fprintf(stderr, "warn: failed to set thread priority %d : %s (%d)\n", prio, strerror(err), err);
        return false;
    }

    return true;
}

#else // unsupported platforms

static bool ggml_thread_apply_affinity(const bool * mask) {
    UNUSED(mask);
    return true;
}

static bool ggml_thread_apply_priority(int32_t prio) {
    UNUSED(prio);
    return true;
}

#endif

static bool ggml_thread_cpumask_is_valid(const bool * mask) {
    for (int i = 0; i < GGML_MAX_N_THREADS; i++) {
        if (mask[i]) { return true; }
    }
    return false;
}

static void ggml_thread_cpumask_next(const bool * global_mask, bool * local_mask, bool strict, int32_t* iter) {
    if (!strict) {
        memcpy(local_mask, global_mask, GGML_MAX_N_THREADS);
        return;
    } else {
        memset(local_mask, 0, GGML_MAX_N_THREADS);
        int32_t base_idx = *iter;
        for (int32_t i = 0; i < GGML_MAX_N_THREADS; i++) {
            int32_t idx = base_idx + i;
            if (idx >= GGML_MAX_N_THREADS) {
                // Just a cheaper modulo
                idx -= GGML_MAX_N_THREADS;
            }
            if (global_mask[idx]) {
                local_mask[idx] = 1;
                *iter = idx + 1;
                return;
            }
        }
    }
}

void ggml_threadpool_free(struct ggml_threadpool* threadpool) {
    if (!threadpool) return;

    const int n_threads = threadpool->n_threads;

#ifndef GGML_USE_OPENMP
    struct ggml_compute_state* workers = threadpool->workers;

    ggml_mutex_lock(&threadpool->mutex);

    threadpool->stop = true;
    threadpool->pause = false;

    ggml_cond_broadcast(&threadpool->cond);
    ggml_mutex_unlock(&threadpool->mutex);

    for (int j = 1; j < n_threads; j++) {
        int32_t rc = ggml_thread_join(workers[j].thrd, NULL);
        GGML_ASSERT(rc == GGML_EXIT_SUCCESS || rc == GGML_EXIT_ABORTED);
        UNUSED(rc);
    }

    ggml_mutex_destroy(&threadpool->mutex);
    ggml_cond_destroy(&threadpool->cond);
#endif // GGML_USE_OPENMP

    const size_t workers_size = sizeof(struct ggml_compute_state) * n_threads;
    ggml_aligned_free(threadpool->workers, workers_size);
    ggml_aligned_free(threadpool, sizeof(struct ggml_threadpool));
}

#ifndef GGML_USE_OPENMP
// pause/resume must be called under mutex
static void ggml_threadpool_pause_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Pausing threadpool\n");
    threadpool->pause = true;
    ggml_cond_broadcast(&threadpool->cond);
}

static void ggml_threadpool_resume_locked(struct ggml_threadpool * threadpool) {
    GGML_PRINT_DEBUG("Resuming threadpool\n");
    threadpool->pause = false;
    ggml_cond_broadcast(&threadpool->cond);
}
#endif

void ggml_threadpool_pause(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (!threadpool->pause) {
       ggml_threadpool_pause_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

void ggml_threadpool_resume(struct ggml_threadpool * threadpool) {
#ifndef GGML_USE_OPENMP
    ggml_mutex_lock(&threadpool->mutex);
    if (threadpool->pause) {
       ggml_threadpool_resume_locked(threadpool);
    }
    ggml_mutex_unlock(&threadpool->mutex);
#else
    UNUSED(threadpool);
#endif
}

struct ggml_cplan ggml_graph_plan(
          const struct ggml_cgraph * cgraph,
                               int   n_threads,
            struct ggml_threadpool * threadpool) {

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
    }
    if (n_threads <= 0) {
        n_threads = threadpool ? threadpool->n_threads : GGML_DEFAULT_N_THREADS;
    }

#if defined(__EMSCRIPTEN__) && !defined(__EMSCRIPTEN_PTHREADS__)
    // Emscripten without pthreads support can only use a single thread
    n_threads = 1;
#endif

#if defined(__wasi__)
    // WASI doesn't support parallelism yet
    n_threads = 1;
#endif

    size_t work_size = 0;

    struct ggml_cplan cplan;
    memset(&cplan, 0, sizeof(struct ggml_cplan));

    int max_tasks = 1;

    // thread scheduling for the different operations + work buffer size estimation
    for (int i = 0; i < cgraph->n_nodes; i++) {
        struct ggml_tensor * node = cgraph->nodes[i];

        // skipped nodes should not wake threads or grow the work buffer
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        const int n_tasks = ggml_get_n_tasks(node, n_threads);

        max_tasks = MAX(max_tasks, n_tasks);

        size_t cur = 0;

        if (!ggml_cpu_extra_work_size(n_threads, node, &cur)) {
            switch (node->op) {
                case GGML_OP_CPY:
                case GGML_OP_DUP:
                    {
                        if (ggml_is_quantized(node->type) ||
                            // F16 -> BF16 and BF16 -> F16 copies go through intermediate F32
                            (node->src[0]->type == GGML_TYPE_F16  && node->src[1] && node->src[1]->type == GGML_TYPE_BF16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->src[1] && node->src[1]->type == GGML_TYPE_F16) ||
                            // conversion between F32 and I32
                            (node->src[0]->type == GGML_TYPE_F32 && node->src[1] && node->src[1]->type == GGML_TYPE_I32) ||
                            (node->src[0]->type == GGML_TYPE_I32 && node->src[1] && node->src[1]->type == GGML_TYPE_F32)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ADD:
                case GGML_OP_ADD_ID:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_ACC:
                    {
                        if (ggml_is_quantized(node->src[0]->type)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[1]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_COUNT_EQUAL:
                    {
                        cur = ggml_type_size(node->type)*n_tasks;
                    } break;
                case GGML_OP_MUL_MAT:
                    {
                        const enum ggml_type vec_dot_type = type_traits_cpu[node->src[0]->type].vec_dot_type;
                        if (node->src[1]->type != vec_dot_type) {
                            cur = ggml_row_size(vec_dot_type, ggml_nelements(node->src[1]));
                        }
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_MUL_MAT_ID:
                    {
                        cur = 0;
                        const struct ggml_tensor * src0 = node->src[0];
                        const struct ggml_tensor * src1 = node->src[1];
                        const struct ggml_tensor * ids = node->src[2];
                        const enum ggml_type vec_dot_type = type_traits_cpu[src0->type].vec_dot_type;
                        const int n_as = src0->ne[2];
                        // src1
                        if (src1->type != vec_dot_type) {
                            cur += ggml_row_size(vec_dot_type, ggml_nelements(src1)) + sizeof(int64_t);
                        }
                        // matrix_row_counts
                        cur += n_as * sizeof(int64_t) + sizeof(int64_t);
                        // matrix_rows
                        cur += n_as*ids->ne[0]*ids->ne[1]*sizeof(struct mmid_row_mapping) + sizeof(int64_t);
                        // atomic_current_chunk
                        cur += CACHE_LINE_SIZE*n_as + CACHE_LINE_SIZE;
                        // Workspace for tiled (see tiled.h)
                        cur = GGML_PAD(cur, 64);
                        cur += ggml_tiled_wdata_size(n_tasks, node);
                    } break;
                case GGML_OP_MUL_MAT_ID_BACK_X:
                    {
                        // per thread: one dequantised F32 expert row and one F32 partial-sum vector
                        cur = 2 * ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                    } break;
                case GGML_OP_MUL_MAT_ID_BACK_W:
                    {
                        // one F32 copy of a b row per thread (only for F16/BF16 b)
                        cur = node->src[0]->type == GGML_TYPE_F32 ? 0 :
                            ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                    } break;
                case GGML_OP_OUT_PROD:
                    {
                        if (ggml_is_quantized(node->src[0]->type) || ggml_needs_scale(node->src[0]->type) ||
                            node->src[0]->type == GGML_TYPE_F16) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SET_ROWS:
                    {
                        if ((node->src[0]->type == GGML_TYPE_F16  && node->type != GGML_TYPE_F16) ||
                            (node->src[0]->type == GGML_TYPE_BF16 && node->type != GGML_TYPE_BF16)) {
                            cur = ggml_type_size(GGML_TYPE_F32) * node->src[0]->ne[0] * n_tasks;
                        }
                    } break;
                case GGML_OP_SOFT_MAX:
                case GGML_OP_ROPE:
                case GGML_OP_ROPE_BACK:
                    {
                        cur = ggml_type_size(GGML_TYPE_F32) * node->ne[0] * n_tasks;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_1D:
                    {
                        GGML_ASSERT(node->src[0]->ne[3] == 1);
                        GGML_ASSERT(node->src[1]->ne[2] == 1);
                        GGML_ASSERT(node->src[1]->ne[3] == 1);

                        const int64_t ne00 = node->src[0]->ne[0];  // K
                        const int64_t ne01 = node->src[0]->ne[1];  // Cout
                        const int64_t ne02 = node->src[0]->ne[2];  // Cin
                        const int64_t ne10 = node->src[1]->ne[0];  // L
                        const int64_t ne11 = node->src[1]->ne[1];  // Cin

                        if ((node->src[0]->type == GGML_TYPE_F16 ||
                             node->src[0]->type == GGML_TYPE_BF16) &&
                            node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne10*ne11;
                            cur += sizeof(ggml_fp16_t)*ne00*ne01*ne02;
                        } else if (node->src[0]->type == GGML_TYPE_F32 &&
                                   node->src[1]->type == GGML_TYPE_F32) {
                            cur += sizeof(float)*ne00*ne01*ne02;
                            cur += sizeof(float)*ne10*ne11;
                        } else {
                            GGML_ABORT("fatal error");
                        }
                    } break;
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_3D:
                    {
                        cur = GGML_IM2COL_WORK_SIZE;
                    } break;
                case GGML_OP_CONV_TRANSPOSE_2D:
                    {
                        const int64_t ne00 = node->src[0]->ne[0]; // W
                        const int64_t ne01 = node->src[0]->ne[1]; // H
                        const int64_t ne02 = node->src[0]->ne[2]; // Channels Out
                        const int64_t ne03 = node->src[0]->ne[3]; // Channels In

                        const int64_t ne10 = node->src[1]->ne[0]; // W
                        const int64_t ne11 = node->src[1]->ne[1]; // H
                        const int64_t ne12 = node->src[1]->ne[2]; // Channels In
                        const int64_t ne13 = node->src[1]->ne[3]; // Batch

                        GGML_ASSERT(node->src[0]->type == GGML_TYPE_F16 || node->src[0]->type == GGML_TYPE_F32);
                        GGML_ASSERT(node->src[1]->type == GGML_TYPE_F32);

                        cur += sizeof(float) * ne10 * ne11 * ne12 * ne13;
                        cur += ggml_type_size(node->src[0]->type) * ne00 * ne01 * ne02 * ne03;

                    } break;
                case GGML_OP_TOP_K:
                    {
                        cur += sizeof(int32_t)*node->src[0]->ne[0]*n_tasks;
                    } break;
                case GGML_OP_TOP_K_MASK:
                case GGML_OP_TOP_K_MASK_INPLACE:
                    {
                        if (node->src[1] == NULL) {
                            cur += sizeof(float)*node->ne[0]*n_tasks;
                        }
                    } break;
                case GGML_OP_MOE_SPEC_MASK:
                case GGML_OP_KV_2KB_ENCODE:
                case GGML_OP_KV_2KB_ATTN:
                    break;
                case GGML_OP_SPARSE_ATTN:
                    {
                        const int64_t K_top = node->src[3]->ne[0]; // indices ne[0]
                        const int64_t DV    = node->src[2]->ne[0]; // v ne[0]
                        cur = sizeof(float) * (K_top + DV) * n_tasks;
                    } break;
                case GGML_OP_LITTLEBIT_MUL_MAT:
                    {
                        // latent activations a[n, r] (F32), shared by all threads between the two phases
                        // plus two per-token activation scales (act bits < 16, see ggml_littlebit_set_act_bits)
                        int64_t rb_max = node->src[0]->ne[0];
                        if (node->src[6] != NULL && node->src[6]->ne[0] > rb_max) {
                            rb_max = node->src[6]->ne[0];
                        }
                        cur = ggml_littlebit_wsize(rb_max, node->src[2]->ne[1], node->src[1]->ne[1], ggml_littlebit_get_act_bits(node));
                    } break;
                case GGML_OP_LITTLEBIT_MUL_MAT_ID:
                    {
                        // latent activations a[n_used * n_tokens, r] (F32), shared by all threads between the two phases
                        int64_t rb_max = node->src[0]->ne[0];
                        if (node->src[7] != NULL && node->src[7]->ne[0] > rb_max) {
                            rb_max = node->src[7]->ne[0];
                        }
                        cur = sizeof(float) * rb_max * 8 * node->src[6]->ne[0] * node->src[6]->ne[1];
                    } break;
                case GGML_OP_SKETCH_TOPK:
                    {
                        // CPU impl materializes scores + index buffer per thread:
                        //   n_kv floats + n_kv int32s
                        const int64_t n_kv = node->src[0]->ne[1]; // sk ne[1]
                        cur = (sizeof(float) + sizeof(int32_t)) * n_kv * n_tasks;
                    } break;
                case GGML_OP_DSA_ATTN:
                case GGML_OP_DSA_IDX_REDUCE:
                case GGML_OP_DSV4_ACTQ:
                case GGML_OP_DSV4_MOE_WSUM:
                case GGML_OP_DSV4_IDX_SCORE:
                case GGML_OP_DSV4_TOPK:
                case GGML_OP_TEQUILA_MUL_MAT:
                case GGML_OP_TEQUILA_MUL_MAT_ID:
                case GGML_OP_BITCOS_MUL_MAT:
                case GGML_OP_BITCOS_MUL_MAT_ID:
                case GGML_OP_TUCKER_CONTRACT:
                case GGML_OP_SPARSE_CSR_MUL_MAT:
                case GGML_OP_SPARSE_CSR_MUL_MAT_ID:
                case GGML_OP_SUPER_EXPERT_ROUTE:
                case GGML_OP_NESTQUANT_E8_MUL_MAT:
                case GGML_OP_NESTQUANT_E8_MUL_MAT_ID:
                case GGML_OP_FLUTE_LUT_MUL_MAT:
                case GGML_OP_FLUTE_LUT_MUL_MAT_ID:
                case GGML_OP_QTIP_MUL_MAT:
                case GGML_OP_QTIP_MUL_MAT_ID:
                case GGML_OP_DYNAEXQ_OVERRIDE_ID:
                    {
                        // no work buffer: the kernels keep their scratch in per-thread std::vectors (ops.cpp) and never touch params->wdata
                        cur = 0;
                    } break;
                case GGML_OP_FLASH_ATTN_EXT:
                    {
                        const int64_t neq2 = node->src[0]->ne[2]; // number of query heads
                        const int64_t DK = node->src[1]->ne[0];
                        const int64_t DV = node->src[2]->ne[0];

                        // Tiled flash attention scratch (tile sizes defined in common.h)
                        // Per-thread: Q_q + KQ + mask + VKQ32 + V32 + K_f32 + k_tmp + padding
                        size_t prefill  = sizeof(float)*(GGML_FA_TILE_Q*DK + 2*GGML_FA_TILE_Q*GGML_FA_TILE_KV + GGML_FA_TILE_Q*DV + GGML_FA_TILE_KV*DV + GGML_FA_TILE_KV*DK + DK)*n_tasks;

                        // Decode path: n_kv_chunks = n_tasks (one chunk per thread)
                        // Per-thread: VKQ accmulator (DV), partial M, partial S + intra-thread scratch for V, Q and VKQ
                        size_t n_chunks = n_tasks;
                        size_t decode   = sizeof(float)*(neq2*n_chunks*(2+DV) + n_tasks*(DK + 2*DV));

                        cur += MAX(prefill, decode);
                    } break;
                case GGML_OP_FLASH_ATTN_BACK:
                    {
                        const int64_t    D = node->src[0]->ne[0];
                        const int64_t ne11 = ggml_up(node->src[1]->ne[1], GGML_SOFT_MAX_UNROLL);
                        const int64_t mxDn = MAX(D, ne11) * 2; // *2 because of S and SM in ggml_compute_forward_flash_attn_back
                        if (node->src[1]->type == GGML_TYPE_F32) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_F16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        } else if (node->src[1]->type == GGML_TYPE_BF16) {
                            cur  = sizeof(float)*mxDn*n_tasks; // TODO: this can become (n_tasks-1)
                            cur += sizeof(float)*mxDn*n_tasks; // this is overestimated by x2
                        }
                    } break;

                case GGML_OP_OPT_STEP_EX:
                    {
                        int32_t op[8]; memcpy(op, node->op_params, sizeof(op));
                        cur = sizeof(float)*ggml_opt_step_ex_work_floats(op[0], node->src[0]->ne, op[6]);
                    } break;
                case GGML_OP_CROSS_ENTROPY_LOSS:
                    {
                        cur = ggml_type_size(node->type)*(n_tasks + node->src[0]->ne[0]*n_tasks);
                    } break;
                case GGML_OP_TOPK_TAIL_KL:
                    {
                        cur = sizeof(float)*n_tasks;
                    } break;
                case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED:
                    {
                        cur = ggml_ce_chunked_work_size(n_tasks, node->src[0]->ne[1]);
                    } break;
                case GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED_BACK:
                    {
                        cur = ggml_ce_chunked_work_size(n_tasks, node->src[1]->ne[1]);
                    } break;
                case GGML_OP_MUL_MAT_LORA:
                    {
                        // Work buffer: AX intermediate [rank, seq_len] (shared)
                        //            + per-thread W row dequant buffer [hidden_in] * n_tasks
                        const int64_t rank      = node->src[2]->ne[1];
                        const int64_t seq_len   = node->src[1]->ne[1];
                        const int64_t hidden_in = node->src[0]->ne[0];
                        cur = sizeof(float) * (rank * seq_len + hidden_in * n_tasks);
                    } break;
                case GGML_OP_GATED_DELTA_NET:
                    {
                        const int64_t S_v  = node->src[2]->ne[0];
                        const int64_t K    = ggml_get_op_params_i32(node, 0);
                        const bool    keep = node->src[6] && ggml_get_op_params_i32(node, 2) != 0;
                        const int64_t per_thread = S_v + (K > 1 || keep ? S_v * S_v : 0) + (node->src[0]->type != GGML_TYPE_F32 ? 3 * S_v : 0);
                        cur = per_thread * sizeof(float) * n_tasks;
                    } break;
                case GGML_OP_COUNT:
                    {
                        GGML_ABORT("fatal error");
                    }
                case GGML_OP_LIGHTNING_INDEXER:
                    {
                        // temp buffer for dequantizing lightning indexer keys
                        const int64_t ne10 = node->src[1]->ne[0];
                        cur += sizeof(float)*ne10*n_tasks;
                    } break;
                default:
                    break;
            }
        }

        work_size = MAX(work_size, cur);
    }

    if (work_size > 0) {
        work_size += CACHE_LINE_SIZE*(n_threads);
    }

    cplan.threadpool = threadpool;
    cplan.n_threads  = MIN(max_tasks, n_threads);
    cplan.work_size  = work_size;
    cplan.work_data  = NULL;

    return cplan;
}

static int ggml_cpu_next_compute_node(const struct ggml_cgraph * cgraph, int start_idx) {
    for (int k = start_idx + 1; k < cgraph->n_nodes; ++k) {
        const struct ggml_tensor * n = cgraph->nodes[k];
        if (!ggml_op_is_empty(n->op) && (n->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            return k;
        }
    }
    return -1;
}

static int32_t ggml_cpu_tensor_use_count(const struct ggml_cgraph * cgraph, const struct ggml_tensor * t) {
    if (!t || !cgraph->use_counts || !cgraph->visited_hash_set.keys || cgraph->visited_hash_set.size == 0) {
        return -1;
    }
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

struct ggml_cpu_moe_overlay_match {
    struct ggml_tensor * csr;
    const struct ggml_tensor * bias_tbl;
    const struct ggml_tensor * se_ids;
    const struct ggml_tensor * se_weights;
    struct ggml_tensor * dst;
    int end_idx;
};

static bool ggml_cpu_tensors_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!a || !b || !a->data || !b->data) {
        return false;
    }
    const uintptr_t a0 = (uintptr_t) a->data;
    const uintptr_t a1 = a0 + ggml_nbytes(a);
    const uintptr_t b0 = (uintptr_t) b->data;
    const uintptr_t b1 = b0 + ggml_nbytes(b);
    return a0 < b1 && b0 < a1;
}

static bool ggml_cpu_match_moe_overlay(
        const struct ggml_cgraph * cgraph,
        int node_n,
        struct ggml_cpu_moe_overlay_match * out) {
    struct ggml_tensor * base = cgraph->nodes[node_n];
    if (base->op != GGML_OP_FLUTE_LUT_MUL_MAT_ID && base->op != GGML_OP_QTIP_MUL_MAT_ID) {
        return false;
    }
    const bool is_flute = (base->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
    const struct ggml_tensor * x   = is_flute ? base->src[3] : base->src[4];
    const struct ggml_tensor * ids = is_flute ? base->src[4] : base->src[5];
    if (!x || !ids ||
        x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }

    const int64_t d_in     = x->ne[0];
    const int64_t d_out    = base->ne[0];
    const int64_t n_expert = base->src[0]->ne[2];

    struct ggml_tensor * cur_y = base;
    struct ggml_tensor * csr_node = NULL;
    const struct ggml_tensor * bias_tbl = NULL;
    const struct ggml_tensor * se_ids = NULL;
    const struct ggml_tensor * se_weights = NULL;
    int end_idx = node_n;

    // Optional CSR + ADD
    {
        const int i1 = ggml_cpu_next_compute_node(cgraph, end_idx);
        const int i2 = (i1 >= 0) ? ggml_cpu_next_compute_node(cgraph, i1) : -1;
        if (i1 >= 0 && i2 >= 0) {
            struct ggml_tensor * n1 = cgraph->nodes[i1];
            struct ggml_tensor * n2 = cgraph->nodes[i2];
            if (n1->op == GGML_OP_SPARSE_CSR_MUL_MAT_ID &&
                n1->src[0] != NULL && n1->src[1] != NULL && n1->src[2] != NULL &&
                n1->src[0]->type == GGML_TYPE_I32 &&
                n1->src[1]->type == GGML_TYPE_I32 &&
                (n1->src[2]->type == GGML_TYPE_F16 || n1->src[2]->type == GGML_TYPE_F32) &&
                ggml_is_contiguous(n1->src[0]) &&
                ggml_is_contiguous(n1->src[1]) &&
                ggml_is_contiguous(n1->src[2]) &&
                n1->src[0]->ne[0] == n_expert * d_out + 1 &&
                n1->src[1]->ne[0] == n1->src[2]->ne[0] &&
                n1->src[3] == x && n1->src[4] == ids &&
                n2->op == GGML_OP_ADD &&
                ((n2->src[0] == cur_y && n2->src[1] == n1) || (n2->src[0] == n1 && n2->src[1] == cur_y)) &&
                (cur_y->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                (n1->flags    & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_cpu_tensor_use_count(cgraph, cur_y) == 1 &&
                ggml_cpu_tensor_use_count(cgraph, n1)    == 1) {
                csr_node = n1;
                cur_y    = n2;
                end_idx  = i2;
            }
        }
    }

    // Optional Bias (GET_ROWS + ADD)
    {
        const int i1 = ggml_cpu_next_compute_node(cgraph, end_idx);
        const int i2 = (i1 >= 0) ? ggml_cpu_next_compute_node(cgraph, i1) : -1;
        if (i1 >= 0 && i2 >= 0) {
            struct ggml_tensor * n1 = cgraph->nodes[i1];
            struct ggml_tensor * n2 = cgraph->nodes[i2];
            const bool ids_match =
                n1->src[1] == ids ||
                (n1->src[1] != NULL && n1->src[1]->view_src == ids &&
                 n1->src[1]->view_offs == 0 &&
                 ggml_nelements(n1->src[1]) == ggml_nelements(ids) &&
                 ggml_is_contiguous(ids));
            if (n1->op == GGML_OP_GET_ROWS &&
                n1->src[0] != NULL && n1->src[1] != NULL &&
                n1->src[0]->type == GGML_TYPE_F32 &&
                n1->src[0]->ne[0] == d_out &&
                n1->src[0]->ne[1] == n_expert &&
                ggml_is_contiguous(n1->src[0]) &&
                ids_match &&
                n2->op == GGML_OP_ADD) {
                const struct ggml_tensor * other = (n2->src[0] == cur_y) ? n2->src[1]
                                                 : (n2->src[1] == cur_y) ? n2->src[0] : NULL;
                const bool bias_other_match =
                    other != NULL &&
                    (other == n1 ||
                     (other->view_src == n1 &&
                      other->view_offs == 0 &&
                      ggml_nelements(other) == ggml_nelements(n1) &&
                      ggml_is_contiguous(other)));
                if (bias_other_match &&
                    (cur_y->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    (n1->flags    & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    (other->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                    ggml_cpu_tensor_use_count(cgraph, cur_y) == 1 &&
                    ggml_cpu_tensor_use_count(cgraph, n1)    == 1 &&
                    (other == n1 || ggml_cpu_tensor_use_count(cgraph, other) == 1)) {
                    bias_tbl = n1->src[0];
                    cur_y    = n2;
                    end_idx  = i2;
                }
            }
        }
    }

    // Optional Super-Expert bypass (supports both topological orders of m_se and inv_mask):
    //   Order A: SE_ROUTE(0) -> MUL_MAT_ID -> SE_ROUTE(1) -> MUL(y_se, mask) -> SCALE(-1,+1) -> MUL(y, inv) -> ADD
    //   Order B: SE_ROUTE(0) -> MUL_MAT_ID -> SE_ROUTE(1) -> SCALE(-1,+1) -> MUL -> MUL -> ADD
    {
        const int i_r0  = ggml_cpu_next_compute_node(cgraph, end_idx);
        const int i_se  = (i_r0 >= 0) ? ggml_cpu_next_compute_node(cgraph, i_r0) : -1;
        const int i_r1  = (i_se >= 0) ? ggml_cpu_next_compute_node(cgraph, i_se) : -1;
        const int i_a   = (i_r1 >= 0) ? ggml_cpu_next_compute_node(cgraph, i_r1) : -1;
        const int i_b   = (i_a  >= 0) ? ggml_cpu_next_compute_node(cgraph, i_a)  : -1;
        const int i_c   = (i_b  >= 0) ? ggml_cpu_next_compute_node(cgraph, i_b)  : -1;
        const int i_add = (i_c  >= 0) ? ggml_cpu_next_compute_node(cgraph, i_c)  : -1;
        if (i_add >= 0) {
            struct ggml_tensor * n_r0  = cgraph->nodes[i_r0];
            struct ggml_tensor * n_se  = cgraph->nodes[i_se];
            struct ggml_tensor * n_r1  = cgraph->nodes[i_r1];
            struct ggml_tensor * n_a   = cgraph->nodes[i_a];
            struct ggml_tensor * n_b   = cgraph->nodes[i_b];
            struct ggml_tensor * n_c   = cgraph->nodes[i_c];
            struct ggml_tensor * n_add = cgraph->nodes[i_add];

            struct ggml_tensor * n_inv = NULL;
            struct ggml_tensor * n_m1  = NULL;
            struct ggml_tensor * n_m2  = NULL;
            if (n_a->op == GGML_OP_MUL && n_b->op == GGML_OP_SCALE && n_c->op == GGML_OP_MUL) {
                n_m1 = n_a; n_inv = n_b; n_m2 = n_c;
            } else if (n_a->op == GGML_OP_SCALE && n_b->op == GGML_OP_MUL && n_c->op == GGML_OP_MUL) {
                n_inv = n_a; n_m1 = n_b; n_m2 = n_c;
            }

            if (n_inv && n_m1 && n_m2 && n_add->op == GGML_OP_ADD &&
                n_r0->op == GGML_OP_SUPER_EXPERT_ROUTE && n_r1->op == GGML_OP_SUPER_EXPERT_ROUTE &&
                n_se->op == GGML_OP_MUL_MAT_ID) {
                int32_t mode0 = -1, mode1 = -1;
                memcpy(&mode0, n_r0->op_params, sizeof(mode0));
                memcpy(&mode1, n_r1->op_params, sizeof(mode1));
                const float sc_s = ggml_get_op_params_f32(n_inv, 0);
                const float sc_b = ggml_get_op_params_f32(n_inv, 1);

                size_t se_extra_sz = 0;
                if (mode0 == 0 && mode1 == 1 &&
                    n_r0->src[0] == ids && n_r0->src[1] != NULL &&
                    n_r0->src[1]->type == GGML_TYPE_I32 &&
                    ggml_is_contiguous(n_r0->src[1]) &&
                    n_se->src[0] != NULL && n_se->src[1] == x && n_se->src[2] == n_r0 &&
                    n_se->src[0]->extra == NULL &&
                    n_se->src[0]->ne[0] == d_in &&
                    n_se->src[0]->ne[1] == d_out &&
                    n_r0->src[1]->ne[0] <= n_se->src[0]->ne[2] &&
                    n_se->src[0]->nb[0] == ggml_type_size(n_se->src[0]->type) &&
                    type_traits_cpu[n_se->src[0]->type].vec_dot != NULL &&
                    !ggml_cpu_extra_work_size(1, n_se, &se_extra_sz) &&
                    n_r1->src[0] == ids && n_r1->src[1] == n_r0->src[1] &&
                    n_inv->src[0] == n_r1 && sc_s == -1.0f && sc_b == 1.0f) {
                    const bool m1_is_se = (n_m1->src[0] == n_se && n_m1->src[1] == n_r1) || (n_m1->src[0] == n_r1 && n_m1->src[1] == n_se);
                    const bool m2_is_y  = (n_m2->src[0] == cur_y && n_m2->src[1] == n_inv) || (n_m2->src[0] == n_inv && n_m2->src[1] == cur_y);
                    const bool m1_is_y  = (n_m1->src[0] == cur_y && n_m1->src[1] == n_inv) || (n_m1->src[0] == n_inv && n_m1->src[1] == cur_y);
                    const bool m2_is_se = (n_m2->src[0] == n_se && n_m2->src[1] == n_r1) || (n_m2->src[0] == n_r1 && n_m2->src[1] == n_se);
                    const bool add_ok   = (n_add->src[0] == n_m1 && n_add->src[1] == n_m2) || (n_add->src[0] == n_m2 && n_add->src[1] == n_m1);
                    if (((m1_is_se && m2_is_y) || (m1_is_y && m2_is_se)) && add_ok &&
                        (cur_y->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (n_r0->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (n_se->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (n_r1->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (n_inv->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (n_m1->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        (n_m2->flags  & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                        ggml_cpu_tensor_use_count(cgraph, cur_y) == 1 &&
                        ggml_cpu_tensor_use_count(cgraph, n_r0)  == 1 &&
                        ggml_cpu_tensor_use_count(cgraph, n_se)  == 1 &&
                        ggml_cpu_tensor_use_count(cgraph, n_r1)  == 2 &&
                        ggml_cpu_tensor_use_count(cgraph, n_inv) == 1 &&
                        ggml_cpu_tensor_use_count(cgraph, n_m1)  == 1 &&
                        ggml_cpu_tensor_use_count(cgraph, n_m2)  == 1) {
                        se_ids     = n_r0->src[1];
                        se_weights = n_se->src[0];
                        cur_y      = n_add;
                        end_idx    = i_add;
                    }
                }
            }
        }
    }

    if (end_idx == node_n) {
        return false;
    }
    if (cur_y->type != GGML_TYPE_F32 || cur_y->nb[0] != sizeof(float) ||
        cur_y->ne[0] != base->ne[0] || cur_y->ne[1] != base->ne[1] || cur_y->ne[2] != base->ne[2] ||
        ggml_cpu_tensors_overlap(cur_y, x) || ggml_cpu_tensors_overlap(cur_y, ids) ||
        ggml_cpu_tensors_overlap(cur_y, bias_tbl) || ggml_cpu_tensors_overlap(cur_y, se_ids) ||
        ggml_cpu_tensors_overlap(cur_y, se_weights)) {
        return false;
    }

    out->csr        = csr_node;
    out->bias_tbl   = bias_tbl;
    out->se_ids     = se_ids;
    out->se_weights = se_weights;
    out->dst        = cur_y;
    out->end_idx    = end_idx;
    return true;
}

struct ggml_cpu_moe_gate_up_swiglu_match {
    struct ggml_tensor * gate_base;
    struct ggml_cpu_moe_overlay_match gate;
    struct ggml_tensor * up_base;
    struct ggml_cpu_moe_overlay_match up;
    struct ggml_tensor * dst;
    int end_idx;
};

static bool ggml_cpu_match_moe_proj_or_bare(
        const struct ggml_cgraph * cgraph,
        int node_n,
        struct ggml_cpu_moe_overlay_match * out) {
    struct ggml_tensor * base = cgraph->nodes[node_n];
    if (base->op != GGML_OP_FLUTE_LUT_MUL_MAT_ID && base->op != GGML_OP_QTIP_MUL_MAT_ID) {
        return false;
    }
    if (ggml_cpu_match_moe_overlay(cgraph, node_n, out)) {
        return true;
    }
    const bool is_flute = (base->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID);
    const struct ggml_tensor * x   = is_flute ? base->src[3] : base->src[4];
    const struct ggml_tensor * ids = is_flute ? base->src[4] : base->src[5];
    if (!x || !ids || base->type != GGML_TYPE_F32 || base->nb[0] != sizeof(float) ||
        x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) ||
        base->ne[3] != 1) {
        return false;
    }
    out->csr        = NULL;
    out->bias_tbl   = NULL;
    out->se_ids     = NULL;
    out->se_weights = NULL;
    out->dst        = base;
    out->end_idx    = node_n;
    return true;
}

static bool ggml_cpu_match_moe_gate_up_swiglu(
        const struct ggml_cgraph * cgraph,
        int node_n,
        struct ggml_cpu_moe_gate_up_swiglu_match * out) {
    struct ggml_cpu_moe_overlay_match m1, m2;
    if (!ggml_cpu_match_moe_proj_or_bare(cgraph, node_n, &m1)) {
        return false;
    }
    const int i2 = ggml_cpu_next_compute_node(cgraph, m1.end_idx);
    if (i2 < 0 || !ggml_cpu_match_moe_proj_or_bare(cgraph, i2, &m2)) {
        return false;
    }
    const int i_glu = ggml_cpu_next_compute_node(cgraph, m2.end_idx);
    if (i_glu < 0) {
        return false;
    }
    struct ggml_tensor * b1    = cgraph->nodes[node_n];
    struct ggml_tensor * b2    = cgraph->nodes[i2];
    struct ggml_tensor * n_glu = cgraph->nodes[i_glu];

    if (n_glu->op != GGML_OP_GLU || ggml_get_glu_op(n_glu) != GGML_GLU_OP_SWIGLU ||
        !n_glu->src[0] || !n_glu->src[1] ||
        n_glu->type != GGML_TYPE_F32 || n_glu->nb[0] != sizeof(float) ||
        !ggml_is_contiguous_1(n_glu) || !ggml_is_contiguous_1(m1.dst) || !ggml_is_contiguous_1(m2.dst)) {
        return false;
    }

    const struct ggml_tensor * x1   = (b1->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) ? b1->src[3] : b1->src[4];
    const struct ggml_tensor * ids1 = (b1->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) ? b1->src[4] : b1->src[5];
    const struct ggml_tensor * x2   = (b2->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) ? b2->src[3] : b2->src[4];
    const struct ggml_tensor * ids2 = (b2->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID) ? b2->src[4] : b2->src[5];
    if (x1 != x2 || ids1 != ids2 || b1->src[0]->ne[2] != b2->src[0]->ne[2]) {
        return false;
    }
    if (m1.dst->ne[0] != m2.dst->ne[0] || m1.dst->ne[1] != m2.dst->ne[1] ||
        m1.dst->ne[2] != m2.dst->ne[2] || m1.dst->ne[3] != 1 || m2.dst->ne[3] != 1 ||
        n_glu->ne[0] != m1.dst->ne[0] || n_glu->ne[1] != m1.dst->ne[1] ||
        n_glu->ne[2] != m1.dst->ne[2] || n_glu->ne[3] != 1 ||
        ggml_cpu_tensors_overlap(n_glu, x1) || ggml_cpu_tensors_overlap(n_glu, ids1) ||
        ggml_cpu_tensors_overlap(n_glu, m1.bias_tbl) || ggml_cpu_tensors_overlap(n_glu, m2.bias_tbl) ||
        ggml_cpu_tensors_overlap(n_glu, m1.se_ids) || ggml_cpu_tensors_overlap(n_glu, m2.se_ids) ||
        ggml_cpu_tensors_overlap(n_glu, m1.se_weights) || ggml_cpu_tensors_overlap(n_glu, m2.se_weights)) {
        return false;
    }
    if ((m1.dst->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (m2.dst->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_cpu_tensor_use_count(cgraph, m1.dst) != 1 ||
        ggml_cpu_tensor_use_count(cgraph, m2.dst) != 1) {
        return false;
    }

    if (n_glu->src[0] == m1.dst && n_glu->src[1] == m2.dst) {
        out->gate_base = b1;
        out->gate      = m1;
        out->up_base   = b2;
        out->up        = m2;
    } else if (n_glu->src[0] == m2.dst && n_glu->src[1] == m1.dst) {
        out->gate_base = b2;
        out->gate      = m2;
        out->up_base   = b1;
        out->up        = m1;
    } else {
        return false;
    }
    out->dst     = n_glu;
    out->end_idx = i_glu;
    return true;
}

struct ggml_cpu_flatquant_ost_match {
    const struct ggml_tensor * x;
    const struct ggml_tensor * pr;
    const struct ggml_tensor * pl;
    const struct ggml_tensor * pre_scale;
    const struct ggml_tensor * ost_scale;
    struct ggml_tensor * dst;
    int end_idx;
};

static bool ggml_cpu_is_1d_f32_vec(const struct ggml_tensor * t, int64_t n) {
    return t != NULL && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           t->ne[0] == n && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1;
}

static bool ggml_cpu_is_permute_1023_of(const struct ggml_tensor * p, const struct ggml_tensor * src) {
    return p != NULL && p->op == GGML_OP_PERMUTE && p->view_src == src && p->view_offs == 0 &&
           p->type == GGML_TYPE_F32 &&
           p->ne[0] == src->ne[1] && p->ne[1] == src->ne[0] &&
           p->ne[2] == src->ne[2] && p->ne[3] == src->ne[3] &&
           p->nb[0] == src->nb[1] && p->nb[1] == src->nb[0] &&
           p->nb[2] == src->nb[2] && p->nb[3] == src->nb[3];
}

static bool ggml_cpu_match_flatquant_ost(
        const struct ggml_cgraph * cgraph,
        int node_n,
        struct ggml_cpu_flatquant_ost_match * out) {
    struct ggml_tensor * n0 = cgraph->nodes[node_n];
    const struct ggml_tensor * pre_scale = NULL;
    const struct ggml_tensor * x_in      = NULL;
    struct ggml_tensor * n_pre           = NULL;
    int i_mm1                            = node_n;

    if (n0->op == GGML_OP_MUL) {
        if (n0->type != GGML_TYPE_F32 || !ggml_is_contiguous(n0) ||
            (n0->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
            ggml_cpu_tensor_use_count(cgraph, n0) != 1 ||
            !n0->src[0] || !n0->src[1]) {
            return false;
        }
        const int64_t d_in = n0->ne[0];
        if (ggml_cpu_is_1d_f32_vec(n0->src[1], d_in) && n0->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(n0->src[0])) {
            x_in      = n0->src[0];
            pre_scale = n0->src[1];
        } else if (ggml_cpu_is_1d_f32_vec(n0->src[0], d_in) && n0->src[1]->type == GGML_TYPE_F32 && ggml_is_contiguous(n0->src[1])) {
            x_in      = n0->src[1];
            pre_scale = n0->src[0];
        } else {
            return false;
        }
        n_pre = n0;
        i_mm1 = ggml_cpu_next_compute_node(cgraph, node_n);
        if (i_mm1 < 0) {
            return false;
        }
    } else if (n0->op != GGML_OP_MUL_MAT) {
        return false;
    }

    const int i_c1  = ggml_cpu_next_compute_node(cgraph, i_mm1);
    const int i_mm2 = (i_c1  >= 0) ? ggml_cpu_next_compute_node(cgraph, i_c1)  : -1;
    const int i_c2  = (i_mm2 >= 0) ? ggml_cpu_next_compute_node(cgraph, i_mm2) : -1;
    if (i_c2 < 0) {
        return false;
    }

    struct ggml_tensor * n_mm1 = cgraph->nodes[i_mm1];
    struct ggml_tensor * n_c1  = cgraph->nodes[i_c1];
    struct ggml_tensor * n_mm2 = cgraph->nodes[i_mm2];
    struct ggml_tensor * n_c2  = cgraph->nodes[i_c2];

    if (n_mm1->op != GGML_OP_MUL_MAT || n_c1->op != GGML_OP_CONT ||
        n_mm2->op != GGML_OP_MUL_MAT || n_c2->op != GGML_OP_CONT) {
        return false;
    }
    const struct ggml_tensor * pr = n_mm1->src[0];
    const struct ggml_tensor * xm = n_mm1->src[1];
    const struct ggml_tensor * pl = n_mm2->src[0];
    if (!pr || !xm || !pl || pr->type != GGML_TYPE_F32 || pl->type != GGML_TYPE_F32 ||
        xm->type != GGML_TYPE_F32 || n_mm1->type != GGML_TYPE_F32 || n_mm2->type != GGML_TYPE_F32 ||
        n_c1->type != GGML_TYPE_F32 || n_c2->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(pr) || !ggml_is_contiguous(pl) || !ggml_is_contiguous(xm) ||
        !ggml_is_contiguous(n_mm1) || !ggml_is_contiguous(n_c1) ||
        !ggml_is_contiguous(n_mm2) || !ggml_is_contiguous(n_c2)) {
        return false;
    }

    const int64_t d_r     = pr->ne[0];
    const int64_t d_l     = pl->ne[0];
    const int64_t n_batch = xm->ne[2];
    if (d_r <= 0 || d_l <= 0 || d_r > 128 || d_l > 128 || d_l * d_r > 8192 ||
        pr->ne[1] != d_r || pr->ne[2] != 1 || pr->ne[3] != 1 ||
        pl->ne[1] != d_l || pl->ne[2] != 1 || pl->ne[3] != 1 ||
        xm->ne[0] != d_r || xm->ne[1] != d_l || xm->ne[3] != 1 || n_batch <= 0) {
        return false;
    }
    if (n_pre != NULL) {
        if (xm->view_src != n_pre || xm->view_offs != 0 ||
            ggml_nelements(x_in) != d_l * d_r * n_batch ||
            ggml_cpu_tensor_use_count(cgraph, xm) != 1) {
            return false;
        }
    } else {
        x_in = xm;
    }

    if (!ggml_cpu_is_permute_1023_of(n_c1->src[0], n_mm1) ||
        n_mm2->src[1] != n_c1 ||
        !ggml_cpu_is_permute_1023_of(n_c2->src[0], n_mm2)) {
        return false;
    }
    if ((n_mm1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (n_c1->flags  & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (n_mm2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_cpu_tensor_use_count(cgraph, n_mm1)       != 1 ||
        ggml_cpu_tensor_use_count(cgraph, n_c1->src[0]) != 1 ||
        ggml_cpu_tensor_use_count(cgraph, n_c1)        != 1 ||
        ggml_cpu_tensor_use_count(cgraph, n_mm2)       != 1 ||
        ggml_cpu_tensor_use_count(cgraph, n_c2->src[0]) != 1) {
        return false;
    }

    struct ggml_tensor * dst       = n_c2;
    const struct ggml_tensor * osc = NULL;
    int end_idx                    = i_c2;

    // Optional trailing MUL(reshape(n_c2), ost_scale)
    const int i_post = ggml_cpu_next_compute_node(cgraph, i_c2);
    if (i_post >= 0) {
        struct ggml_tensor * n_post = cgraph->nodes[i_post];
        if (n_post->op == GGML_OP_MUL && n_post->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(n_post) && n_post->src[0] && n_post->src[1] &&
            (n_c2->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
            ggml_cpu_tensor_use_count(cgraph, n_c2) == 1) {
            const int64_t d_in = d_l * d_r;
            const struct ggml_tensor * y_arg = NULL;
            const struct ggml_tensor * s_arg = NULL;
            if (ggml_cpu_is_1d_f32_vec(n_post->src[1], d_in)) {
                y_arg = n_post->src[0];
                s_arg = n_post->src[1];
            } else if (ggml_cpu_is_1d_f32_vec(n_post->src[0], d_in)) {
                y_arg = n_post->src[1];
                s_arg = n_post->src[0];
            }
            const bool y_matches =
                y_arg != NULL &&
                (y_arg == n_c2 ||
                 (y_arg->view_src == n_c2 && y_arg->view_offs == 0 &&
                  ggml_is_contiguous(y_arg) && ggml_nelements(y_arg) == d_in * n_batch &&
                  (y_arg->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                  ggml_cpu_tensor_use_count(cgraph, y_arg) == 1));
            if (y_matches && ggml_nelements(n_post) == d_in * n_batch) {
                osc     = s_arg;
                dst     = n_post;
                end_idx = i_post;
            }
        }
    }

    if (ggml_cpu_tensors_overlap(dst, pr) || ggml_cpu_tensors_overlap(dst, pl) ||
        ggml_cpu_tensors_overlap(dst, pre_scale) || ggml_cpu_tensors_overlap(dst, osc) ||
        (dst->data != x_in->data && ggml_cpu_tensors_overlap(dst, x_in))) {
        return false;
    }

    out->x         = x_in;
    out->pr        = pr;
    out->pl        = pl;
    out->pre_scale = pre_scale;
    out->ost_scale = osc;
    out->dst       = dst;
    out->end_idx   = end_idx;
    return true;
}

struct ggml_cpu_zaya_res_scale_match {
    const struct ggml_tensor * h;
    const struct ggml_tensor * h_bias;
    const struct ggml_tensor * h_scale;
    const struct ggml_tensor * r;
    const struct ggml_tensor * r_bias;
    const struct ggml_tensor * r_scale;
    struct ggml_tensor * dst;
    int end_idx;
};

static bool ggml_cpu_match_zaya_res_scale(
        const struct ggml_cgraph * cgraph,
        int node_n,
        struct ggml_cpu_zaya_res_scale_match * out) {
    struct ggml_tensor * t1 = cgraph->nodes[node_n];
    if (t1->op != GGML_OP_ADD || t1->type != GGML_TYPE_F32 || !ggml_is_contiguous(t1)) {
        return false;
    }
    const int i2 = ggml_cpu_next_compute_node(cgraph, node_n);
    const int i3 = (i2 >= 0) ? ggml_cpu_next_compute_node(cgraph, i2) : -1;
    const int i4 = (i3 >= 0) ? ggml_cpu_next_compute_node(cgraph, i3) : -1;
    const int i5 = (i4 >= 0) ? ggml_cpu_next_compute_node(cgraph, i4) : -1;
    if (i5 < 0) {
        return false;
    }
    struct ggml_tensor * t2 = cgraph->nodes[i2];
    struct ggml_tensor * t3 = cgraph->nodes[i3];
    struct ggml_tensor * t4 = cgraph->nodes[i4];
    struct ggml_tensor * t5 = cgraph->nodes[i5];
    if (t2->op != GGML_OP_MUL || t3->op != GGML_OP_ADD || t4->op != GGML_OP_MUL || t5->op != GGML_OP_ADD) {
        return false;
    }
    if (t2->type != GGML_TYPE_F32 || t3->type != GGML_TYPE_F32 ||
        t4->type != GGML_TYPE_F32 || t5->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(t2) || !ggml_is_contiguous(t3) ||
        !ggml_is_contiguous(t4) || !ggml_is_contiguous(t5)) {
        return false;
    }
    const int64_t d  = t5->ne[0];
    const int64_t ne = ggml_nelements(t5);
    if (d <= 0 || ne <= 0 || (ne % d) != 0 ||
        t1->ne[0] != d || ggml_nelements(t1) != ne ||
        t2->ne[0] != d || ggml_nelements(t2) != ne ||
        t3->ne[0] != d || ggml_nelements(t3) != ne ||
        t4->ne[0] != d || ggml_nelements(t4) != ne) {
        return false;
    }
    if ((t1->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (t2->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (t3->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        (t4->flags & GGML_TENSOR_FLAG_OUTPUT) != 0 ||
        ggml_cpu_tensor_use_count(cgraph, t1) != 1 ||
        ggml_cpu_tensor_use_count(cgraph, t2) != 1 ||
        ggml_cpu_tensor_use_count(cgraph, t3) != 1 ||
        ggml_cpu_tensor_use_count(cgraph, t4) != 1) {
        return false;
    }
    const bool t5_ok = (t5->src[0] == t2 && t5->src[1] == t4) || (t5->src[0] == t4 && t5->src[1] == t2);
    if (!t5_ok || !t1->src[0] || !t1->src[1] || !t2->src[0] || !t2->src[1] ||
        !t3->src[0] || !t3->src[1] || !t4->src[0] || !t4->src[1]) {
        return false;
    }
    const struct ggml_tensor * h = NULL, * hb = NULL, * hs = NULL;
    const struct ggml_tensor * r = NULL, * rb = NULL, * rs = NULL;
    if (ggml_cpu_is_1d_f32_vec(t1->src[1], d) && t1->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(t1->src[0]) && ggml_nelements(t1->src[0]) == ne) {
        h = t1->src[0]; hb = t1->src[1];
    } else if (ggml_cpu_is_1d_f32_vec(t1->src[0], d) && t1->src[1]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(t1->src[1]) && ggml_nelements(t1->src[1]) == ne) {
        h = t1->src[1]; hb = t1->src[0];
    } else {
        return false;
    }
    if (t2->src[0] == t1 && ggml_cpu_is_1d_f32_vec(t2->src[1], d)) {
        hs = t2->src[1];
    } else if (t2->src[1] == t1 && ggml_cpu_is_1d_f32_vec(t2->src[0], d)) {
        hs = t2->src[0];
    } else {
        return false;
    }
    if (ggml_cpu_is_1d_f32_vec(t3->src[1], d) && t3->src[0]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(t3->src[0]) && ggml_nelements(t3->src[0]) == ne) {
        r = t3->src[0]; rb = t3->src[1];
    } else if (ggml_cpu_is_1d_f32_vec(t3->src[0], d) && t3->src[1]->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(t3->src[1]) && ggml_nelements(t3->src[1]) == ne) {
        r = t3->src[1]; rb = t3->src[0];
    } else {
        return false;
    }
    if (t4->src[0] == t3 && ggml_cpu_is_1d_f32_vec(t4->src[1], d)) {
        rs = t4->src[1];
    } else if (t4->src[1] == t3 && ggml_cpu_is_1d_f32_vec(t4->src[0], d)) {
        rs = t4->src[0];
    } else {
        return false;
    }

    if (ggml_cpu_tensors_overlap(t5, hb) || ggml_cpu_tensors_overlap(t5, hs) ||
        ggml_cpu_tensors_overlap(t5, rb) || ggml_cpu_tensors_overlap(t5, rs) ||
        (t5->data != h->data && ggml_cpu_tensors_overlap(t5, h)) ||
        (t5->data != r->data && ggml_cpu_tensors_overlap(t5, r))) {
        return false;
    }

    out->h       = h;
    out->h_bias  = hb;
    out->h_scale = hs;
    out->r       = r;
    out->r_bias  = rb;
    out->r_scale = rs;
    out->dst     = t5;
    out->end_idx = i5;
    return true;
}

static bool ggml_cpu_try_shared_src1_mul_mat(
        const struct ggml_cgraph * cgraph,
        int node_n,
        struct ggml_compute_params * params,
        int * out_end_idx) {
    struct ggml_tensor * m0 = cgraph->nodes[node_n];
    if (m0->op != GGML_OP_MUL_MAT || m0->type != GGML_TYPE_F32 || !ggml_is_contiguous(m0) ||
        m0->src[2] != NULL || ggml_get_op_params_i32(m0, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    const struct ggml_tensor * s1 = m0->src[1];
    const struct ggml_tensor * w0 = m0->src[0];
    if (!w0 || !s1 || s1->type != GGML_TYPE_F32 || !ggml_is_contiguous(s1)) {
        return false;
    }
    if (s1->ne[1] != 1 || s1->ne[2] != 1 || s1->ne[3] != 1) {
        return false;
    }
    const enum ggml_type wtype = w0->type;
    const enum ggml_type vdtype = type_traits_cpu[wtype].vec_dot_type;
    const ggml_vec_dot_t vec_dot = type_traits_cpu[wtype].vec_dot;
    const ggml_from_float_t from_float = type_traits_cpu[vdtype].from_float;
    if (!vec_dot || vdtype == GGML_TYPE_F32 || !from_float) {
        return false;
    }
    if (w0->ne[2] != 1 || w0->ne[3] != 1 || w0->nb[0] != ggml_type_size(wtype) || w0->extra != NULL || m0->data == s1->data) {
        return false;
    }
    size_t extra_sz = 0;
    if (ggml_cpu_extra_work_size(1, m0, &extra_sz)) {
        return false;
    }

    struct ggml_tensor * mats[4];
    mats[0] = m0;
    int n_mats = 1;
    int end_idx = node_n;

    for (int k = node_n + 1; k < cgraph->n_nodes && n_mats < 4; ++k) {
        struct ggml_tensor * mk = cgraph->nodes[k];
        if (ggml_op_is_empty(mk->op) || (mk->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (mk->op != GGML_OP_MUL_MAT || mk->type != GGML_TYPE_F32 || !ggml_is_contiguous(mk) ||
            mk->src[1] != s1 || mk->src[0] == NULL || mk->src[2] != NULL ||
            ggml_get_op_params_i32(mk, 1) == GGML_HINT_SRC0_IS_HADAMARD ||
            mk->src[0]->type != wtype ||
            mk->src[0]->ne[2] != 1 || mk->src[0]->ne[3] != 1 ||
            mk->src[0]->nb[0] != ggml_type_size(wtype) || mk->src[0]->extra != NULL ||
            mk->data == s1->data) {
            break;
        }
        size_t ex = 0;
        if (ggml_cpu_extra_work_size(1, mk, &ex)) {
            break;
        }
        mats[n_mats++] = mk;
        end_idx = k;
    }

    if (n_mats < 2) {
        return false;
    }

    const int ith = params->ith;
    const int nth = params->nth;
    const int64_t ne10 = s1->ne[0];
    const size_t bs = ggml_blck_size(vdtype);
    const size_t nbw0 = ggml_type_size(vdtype);
    const int64_t b0 = (ith * (ne10 / (int64_t) bs)) / nth;
    const int64_t b1 = ((ith + 1) * (ne10 / (int64_t) bs)) / nth;
    if (b0 < b1) {
        from_float((const float *) s1->data + b0 * (int64_t) bs,
                   (char *) params->wdata + (size_t) b0 * nbw0,
                   (b1 - b0) * (int64_t) bs);
    }

    if (nth > 1) {
        ggml_barrier(params->threadpool);
    }

    int64_t row_off[5];
    row_off[0] = 0;
    for (int j = 0; j < n_mats; ++j) {
        row_off[j + 1] = row_off[j] + mats[j]->ne[0];
    }
    const int64_t total_rows = row_off[n_mats];
    const int64_t dr = (total_rows + nth - 1) / nth;
    const int64_t gr0 = dr * ith;
    const int64_t gr1 = MIN(gr0 + dr, total_rows);

    for (int j = 0; j < n_mats; ++j) {
        const int64_t lo = MAX(gr0, row_off[j]);
        const int64_t hi = MIN(gr1, row_off[j + 1]);
        if (lo >= hi) {
            continue;
        }
        const struct ggml_tensor * wj = mats[j]->src[0];
        float * dst_j = (float *) mats[j]->data;
        const char * w_data = (const char *) wj->data;
        const size_t nb01 = wj->nb[1];
        for (int64_t r = lo - row_off[j]; r < hi - row_off[j]; ++r) {
            vec_dot((int) ne10, &dst_j[r], 0, w_data + (size_t) r * nb01, 0, params->wdata, 0, 1);
        }
    }

    *out_end_idx = end_idx;
    return true;
}

// Returns true ONLY for small ops whose CPU forward implementation is verified
// to never invoke ggml_barrier() (or only invokes it when params->nth > 1, as in
// ggml_compute_forward_mul_mat). Every op added here runs solely on thread 0 with
// params.nth = 1 while other pool threads wait at the trailing end-of-run barrier.
static bool ggml_cpu_is_tiny_serial_op(const struct ggml_tensor * node) {
    if (ggml_op_is_empty(node->op) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return false;
    }
    if (node->extra != NULL) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; ++i) {
        if (node->src[i] && node->src[i]->extra != NULL) {
            return false;
        }
    }
    const int64_t ne = ggml_nelements(node);
    switch (node->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SCALE:
        case GGML_OP_CLAMP:
        case GGML_OP_UNARY:
        case GGML_OP_GLU:
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_MEAN:
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_ROPE:
        case GGML_OP_CONCAT:
        case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K:
        case GGML_OP_REPEAT:
        case GGML_OP_SUPER_EXPERT_ROUTE: {
            if (ne > 4096 || ggml_is_quantized(node->type)) {
                return false;
            }
            if (node->src[0] && (ggml_is_quantized(node->src[0]->type) || ggml_nelements(node->src[0]) > 8192)) {
                return false;
            }
            if (node->src[1] && (ggml_is_quantized(node->src[1]->type) || ggml_nelements(node->src[1]) > 8192)) {
                return false;
            }
            size_t extra_sz = 0;
            return !ggml_cpu_extra_work_size(1, node, &extra_sz);
        }
        case GGML_OP_GET_ROWS:
            return ne <= 4096;
        case GGML_OP_MUL_MAT: {
            const struct ggml_tensor * s0 = node->src[0];
            const struct ggml_tensor * s1 = node->src[1];
            if (!s0 || !s1 || node->type != GGML_TYPE_F32 || s1->type != GGML_TYPE_F32) {
                return false;
            }
            if (s0->type != GGML_TYPE_F32 && s0->type != GGML_TYPE_F16) {
                return false;
            }
            // Only serialize L1-resident weight matrices (<= 32 KiB) so larger projections
            // (e.g. 256 KiB router MLP / 320 KiB CCA conv_grp) stay parallel across cores.
            if (ggml_nbytes(s0) > 32768) {
                return false;
            }
            const int64_t nr1 = s1->ne[1] * s1->ne[2] * s1->ne[3];
            if (nr1 > 64 || s0->ne[0] > 2048 || s0->ne[1] > 2048) {
                return false;
            }
            const int64_t macs = s0->ne[0] * s0->ne[1] * nr1;
            if (macs > 131072) {
                return false;
            }
            size_t extra_sz = 0;
            return !ggml_cpu_extra_work_size(1, node, &extra_sz);
        }
        default:
            return false;
    }
}

// Try to fuse the current node with subsequent nodes for better performance.
// Returns the number of nodes skipped by fusion (>=1), or 0 if no fusion was applied.
static bool ggml_cpu_disable_fusion = false;  // initialized once in ggml_cpu_init(), read-only afterwards

static int ggml_cpu_try_fuse_ops(
        const struct ggml_cgraph * cgraph,
        const int node_n,
        const struct ggml_compute_params * params,
        const struct ggml_cplan * cplan) {

    if (ggml_cpu_disable_fusion || cplan->use_ref) {
        return 0;
    }

    struct ggml_tensor * node = cgraph->nodes[node_n];

    if (node->op == GGML_OP_RMS_NORM) {
        // RMS_NORM + MUL fusion
        const enum ggml_op fuse_ops[] = { GGML_OP_RMS_NORM, GGML_OP_MUL };
        if (ggml_can_fuse(cgraph, node_n, fuse_ops, 2)) {
            struct ggml_tensor * mul_node = cgraph->nodes[node_n + 1];
            const struct ggml_tensor * mul_w = (mul_node->src[0] == node)
                ? mul_node->src[1] : mul_node->src[0];
            if (node->src[0]->type  == GGML_TYPE_F32 &&
                mul_node->type      == GGML_TYPE_F32 &&
                mul_w->type         == GGML_TYPE_F32 &&
                mul_w->ne[0]        == node->ne[0]   &&
                mul_w->nb[0]        == sizeof(float)) {

                ggml_compute_forward_rms_norm_mul_fused(params, node, mul_node);
                return 1;
            }
        }
    }

    return 0;
}

static thread_ret_t ggml_graph_compute_thread(void * data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool    * tp    = state->threadpool;

    const struct ggml_cgraph * cgraph = tp->cgraph;
    const struct ggml_cplan  * cplan  = tp->cplan;

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_set_numa_thread_affinity(state->ith);
#else
    set_numa_thread_affinity(state->ith);
#endif

    struct ggml_compute_params params = {
        /*.ith        =*/ state->ith,
        /*.nth        =*/ atomic_load_explicit(&tp->n_graph, memory_order_relaxed) & GGML_THREADPOOL_N_THREADS_MASK,
        /*.wsize      =*/ cplan->work_size,
        /*.wdata      =*/ cplan->work_data,
        /*.threadpool =*/ tp,
        /*.use_ref    =*/ cplan->use_ref,
    };

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-start cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    for (int node_n = 0; node_n < cgraph->n_nodes && atomic_load_explicit(&tp->abort, memory_order_relaxed) != node_n; node_n++) {
        struct ggml_tensor * node = cgraph->nodes[node_n];

        if (ggml_op_is_empty(node->op)) {
            // skip NOPs
            continue;
        }

        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }

        // Coalesce consecutive tiny single-threadable ops onto thread 0 with a single trailing barrier,
        // eliminating cross-core barrier overhead and L1/L2 cache-line bouncing on small decode ops.
        if (params.nth > 1 && ggml_cpu_is_tiny_serial_op(node)) {
            int run_end = node_n;
            for (int k = node_n + 1; k < cgraph->n_nodes; ++k) {
                struct ggml_tensor * next = cgraph->nodes[k];
                if (ggml_op_is_empty(next->op) || (next->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    run_end = k;
                    continue;
                }
                if (!ggml_cpu_is_tiny_serial_op(next)) {
                    break;
                }
                run_end = k;
            }

            if (state->ith == 0) {
                struct ggml_compute_params params_1t = params;
                params_1t.ith        = 0;
                params_1t.nth        = 1;
                params_1t.threadpool = NULL;
                for (int k = node_n; k <= run_end; ++k) {
                    struct ggml_tensor * cur_node = cgraph->nodes[k];
                    if (ggml_op_is_empty(cur_node->op) || (cur_node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                        continue;
                    }
                    if (cur_node->op == GGML_OP_MUL || cur_node->op == GGML_OP_MUL_MAT) {
                        struct ggml_cpu_flatquant_ost_match fq_m;
                        if (ggml_cpu_match_flatquant_ost(cgraph, k, &fq_m) && fq_m.end_idx <= run_end) {
                            ggml_compute_forward_flatquant_ost_fused(
                                &params_1t, fq_m.x, fq_m.pr, fq_m.pl, fq_m.pre_scale, fq_m.ost_scale, fq_m.dst);
                            k = fq_m.end_idx;
                            if (cplan->abort_callback && cplan->abort_callback(cplan->abort_callback_data)) {
                                atomic_store_explicit(&tp->abort, run_end + 1, memory_order_relaxed);
                                tp->ec = GGML_STATUS_ABORTED;
                                break;
                            }
                            continue;
                        }
                    }
                    if (cur_node->op == GGML_OP_ADD) {
                        struct ggml_cpu_zaya_res_scale_match rs_m;
                        if (ggml_cpu_match_zaya_res_scale(cgraph, k, &rs_m) && rs_m.end_idx <= run_end) {
                            ggml_compute_forward_zaya_res_scale_fused(
                                &params_1t, rs_m.h, rs_m.h_bias, rs_m.h_scale, rs_m.r, rs_m.r_bias, rs_m.r_scale, rs_m.dst);
                            k = rs_m.end_idx;
                            if (cplan->abort_callback && cplan->abort_callback(cplan->abort_callback_data)) {
                                atomic_store_explicit(&tp->abort, run_end + 1, memory_order_relaxed);
                                tp->ec = GGML_STATUS_ABORTED;
                                break;
                            }
                            continue;
                        }
                    }
                    ggml_compute_forward(&params_1t, cur_node);
                    if (cplan->abort_callback && cplan->abort_callback(cplan->abort_callback_data)) {
                        atomic_store_explicit(&tp->abort, run_end + 1, memory_order_relaxed);
                        tp->ec = GGML_STATUS_ABORTED;
                        break;
                    }
                }
            }

            node_n = run_end;
            if (node_n + 1 < cgraph->n_nodes) {
                ggml_barrier(state->threadpool);
            }
            continue;
        }

        // Fuse FlatQuant Kronecker OST rotation ([pre_scale] -> PR -> T -> PL -> T -> [ost_scale])
        if (node->op == GGML_OP_MUL || node->op == GGML_OP_MUL_MAT) {
            struct ggml_cpu_flatquant_ost_match fq_m;
            if (ggml_cpu_match_flatquant_ost(cgraph, node_n, &fq_m)) {
                ggml_compute_forward_flatquant_ost_fused(
                    &params, fq_m.x, fq_m.pr, fq_m.pl, fq_m.pre_scale, fq_m.ost_scale, fq_m.dst);
                if (state->ith == 0 && cplan->abort_callback &&
                        cplan->abort_callback(cplan->abort_callback_data)) {
                    atomic_store_explicit(&tp->abort, fq_m.end_idx + 1, memory_order_relaxed);
                    tp->ec = GGML_STATUS_ABORTED;
                }
                node_n = fq_m.end_idx;
                if (node_n + 1 < cgraph->n_nodes) {
                    ggml_barrier(state->threadpool);
                }
                continue;
            }
        }

        // Fuse ZAYA dual residual scaling: (h + h_bias) * h_scale + (r + r_bias) * r_scale
        if (node->op == GGML_OP_ADD) {
            struct ggml_cpu_zaya_res_scale_match rs_m;
            if (ggml_cpu_match_zaya_res_scale(cgraph, node_n, &rs_m)) {
                ggml_compute_forward_zaya_res_scale_fused(
                    &params, rs_m.h, rs_m.h_bias, rs_m.h_scale, rs_m.r, rs_m.r_bias, rs_m.r_scale, rs_m.dst);
                if (state->ith == 0 && cplan->abort_callback &&
                        cplan->abort_callback(cplan->abort_callback_data)) {
                    atomic_store_explicit(&tp->abort, rs_m.end_idx + 1, memory_order_relaxed);
                    tp->ec = GGML_STATUS_ABORTED;
                }
                node_n = rs_m.end_idx;
                if (node_n + 1 < cgraph->n_nodes) {
                    ggml_barrier(state->threadpool);
                }
                continue;
            }
        }

        // Fuse FLUTE/QTIP MoE Gate + Up + SwiGLU (+ optional CSR/bias/SE) into a single L1-tiled pass
        if (node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID || node->op == GGML_OP_QTIP_MUL_MAT_ID) {
            struct ggml_cpu_moe_gate_up_swiglu_match gu_m;
            if (ggml_cpu_match_moe_gate_up_swiglu(cgraph, node_n, &gu_m)) {
                ggml_compute_forward_moe_gate_up_swiglu_fused(
                    &params,
                    gu_m.gate_base, gu_m.gate.csr, gu_m.gate.bias_tbl, gu_m.gate.se_ids, gu_m.gate.se_weights,
                    gu_m.up_base,   gu_m.up.csr,   gu_m.up.bias_tbl,   gu_m.up.se_ids,   gu_m.up.se_weights,
                    gu_m.dst);
                if (state->ith == 0 && cplan->abort_callback &&
                        cplan->abort_callback(cplan->abort_callback_data)) {
                    atomic_store_explicit(&tp->abort, gu_m.end_idx + 1, memory_order_relaxed);
                    tp->ec = GGML_STATUS_ABORTED;
                }
                node_n = gu_m.end_idx;
                if (node_n + 1 < cgraph->n_nodes) {
                    ggml_barrier(state->threadpool);
                }
                continue;
            }
        }

        // Fuse FLUTE/QTIP MoE projection + optional CSR residual + bias + Super-Expert bypass into a single pass
        if (node->op == GGML_OP_FLUTE_LUT_MUL_MAT_ID || node->op == GGML_OP_QTIP_MUL_MAT_ID) {
            struct ggml_cpu_moe_overlay_match moe_m;
            if (ggml_cpu_match_moe_overlay(cgraph, node_n, &moe_m)) {
                ggml_compute_forward_moe_overlay_fused(
                    &params, node, moe_m.csr, moe_m.bias_tbl, moe_m.se_ids, moe_m.se_weights, moe_m.dst);
                if (state->ith == 0 && cplan->abort_callback &&
                        cplan->abort_callback(cplan->abort_callback_data)) {
                    atomic_store_explicit(&tp->abort, moe_m.end_idx + 1, memory_order_relaxed);
                    tp->ec = GGML_STATUS_ABORTED;
                }
                node_n = moe_m.end_idx;
                if (node_n + 1 < cgraph->n_nodes) {
                    ggml_barrier(state->threadpool);
                }
                continue;
            }
        }

        // Batch consecutive single-vector quantized MUL_MAT ops sharing the same src1 (e.g. Q/K/V_cur/V_del)
        if (node->op == GGML_OP_MUL_MAT) {
            int mm_end = node_n;
            if (ggml_cpu_try_shared_src1_mul_mat(cgraph, node_n, &params, &mm_end)) {
                if (state->ith == 0 && cplan->abort_callback &&
                        cplan->abort_callback(cplan->abort_callback_data)) {
                    atomic_store_explicit(&tp->abort, mm_end + 1, memory_order_relaxed);
                    tp->ec = GGML_STATUS_ABORTED;
                }
                node_n = mm_end;
                if (node_n + 1 < cgraph->n_nodes) {
                    ggml_barrier(state->threadpool);
                }
                continue;
            }
        }

        // TODO: move fused-op detection into ggml_graph_plan so fusion decisions are made once at planning time
        // Try fused ops, fall back to normal compute
        const int n_fused = ggml_cpu_try_fuse_ops(cgraph, node_n, &params, cplan);
        if (n_fused > 0) {
            node_n += n_fused;
        } else {
            ggml_compute_forward(&params, node);
        }

        if (state->ith == 0 && cplan->abort_callback &&
                cplan->abort_callback(cplan->abort_callback_data)) {
            atomic_store_explicit(&tp->abort, node_n + 1, memory_order_relaxed);
            tp->ec    = GGML_STATUS_ABORTED;
        }

        if (node_n + 1 < cgraph->n_nodes) {
            ggml_barrier(state->threadpool);
        }
    }

#ifdef GGML_USE_OPENMP
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p\n", state->ith, (const void *)cplan);
#else
    GGML_PRINT_DEBUG("thread #%d compute-done cplan %p last-graph %d\n", state->ith, (const void *)cplan, state->last_graph);
#endif

    ggml_barrier(state->threadpool);

#ifdef GGML_USE_CPU_RISCV64_SPACEMIT
    ggml_backend_cpu_riscv64_spacemit_clear_numa_thread_affinity_threaded(state->ith);
#endif

    return 0;
}

#ifndef GGML_USE_OPENMP

// check if thread is ready to proceed (exit from polling or sleeping)
// returns true if loops should exit, sets state->pending to indicate new work
static inline bool ggml_graph_compute_thread_ready(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (state->pending || threadpool->stop || threadpool->pause) { return true; }

    // check for new graph/work
    int n_graph   = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed);
    int n_threads = n_graph & GGML_THREADPOOL_N_THREADS_MASK;
    if (n_graph != state->last_graph) {
        state->pending    = (state->ith < n_threads);
        state->last_graph = n_graph;
        return true;
    }

    return false;
}

// sync thread state after polling
static inline void ggml_graph_compute_thread_sync(struct ggml_compute_state * state) {
    // TSAN doesn't support standalone fence yet, we use a dummy read-modify-write instead
    #ifdef GGML_TSAN_ENABLED
    atomic_fetch_add_explicit(&state->threadpool->n_graph, 0, memory_order_seq_cst);
    #else
    atomic_thread_fence(memory_order_seq_cst);
    #endif
    UNUSED(state);
}

static inline bool ggml_graph_compute_poll_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    // This seems to make 0 ... 100 a decent range for polling level across modern processors.
    // Perhaps, we can adjust it dynamically based on load and things.
    const uint64_t n_rounds = 1024UL * 128 * threadpool->poll;

    for (uint64_t i=0; !ggml_graph_compute_thread_ready(state) && i < n_rounds; i++) {
        // No new work. Keep polling.
        ggml_thread_cpu_relax();
    }

    return state->pending;
}

static inline bool ggml_graph_compute_check_for_work(struct ggml_compute_state * state) {
    struct ggml_threadpool * threadpool = state->threadpool;

    if (ggml_graph_compute_poll_for_work(state)) {
        ggml_graph_compute_thread_sync(state);
        return state->pending;
    }

    ggml_mutex_lock_shared(&threadpool->mutex);
    while (!ggml_graph_compute_thread_ready(state)) {
        // No new work. Wait for the signal.
        GGML_PRINT_DEBUG("thread #%d waiting for work (sleeping)\n", state->ith);
        ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
    }
    ggml_mutex_unlock_shared(&threadpool->mutex);

    return state->pending;
}

static thread_ret_t ggml_graph_compute_secondary_thread(void* data) {
    struct ggml_compute_state * state = (struct ggml_compute_state *) data;
    struct ggml_threadpool * threadpool = state->threadpool;

    ggml_thread_apply_priority(threadpool->prio);
    if (ggml_thread_cpumask_is_valid(state->cpumask)) {
        ggml_thread_apply_affinity(state->cpumask);
    }

    while (true) {
        // Check if we need to sleep
        while (threadpool->pause) {
            GGML_PRINT_DEBUG("thread #%d inside pause loop\n", state->ith);
            ggml_mutex_lock_shared(&threadpool->mutex);
            if (threadpool->pause) {
                ggml_cond_wait(&threadpool->cond, &threadpool->mutex);
            }
            GGML_PRINT_DEBUG("thread #%d resuming after wait\n", state->ith);
            ggml_mutex_unlock_shared(&threadpool->mutex);
        }

        // This needs to be checked for after the cond_wait
        if (threadpool->stop) break;

        // Check if there is new work
        // The main thread is the only one that can dispatch new work

        ggml_graph_compute_check_for_work(state);
        if (state->pending) {
            state->pending = false;
            ggml_graph_compute_thread(state);
        }
    }

    return (thread_ret_t) 0;
}

// Start processing new graph
static void ggml_graph_compute_kickoff(struct ggml_threadpool * threadpool, int n_threads)
{
    // Always take the mutex here because the worker threads are doing hybrid poll/wait

    ggml_mutex_lock(&threadpool->mutex);

    // Update the number of active threads and the graph count
    int n_graph = atomic_load_explicit(&threadpool->n_graph, memory_order_relaxed) >> GGML_THREADPOOL_N_THREADS_BITS;
    n_graph = ((n_graph + 1) << GGML_THREADPOOL_N_THREADS_BITS) | (n_threads & GGML_THREADPOOL_N_THREADS_MASK);

    GGML_PRINT_DEBUG("compute-kickoff: n_threads %d n_graph %d\n", n_threads, n_graph);

    // Indicate the graph is ready to be processed
    // We need the full seq-cst fence here because of the polling threads (used in thread_sync)
    atomic_store_explicit(&threadpool->n_graph, n_graph, memory_order_seq_cst);

    if (threadpool->pause) {
       // Update main thread prio and affinity to match the threadpool settings
       ggml_thread_apply_priority(threadpool->prio);
       if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
           ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
       }

       // resume does cond broadcast
       ggml_threadpool_resume_locked(threadpool);
    } else {
       ggml_cond_broadcast(&threadpool->cond);
    }

    ggml_mutex_unlock(&threadpool->mutex);
}

#endif // GGML_USE_OPENMP

static struct ggml_threadpool * ggml_threadpool_new_impl(
    struct ggml_threadpool_params * tpp,
               struct ggml_cgraph * cgraph,
                struct ggml_cplan * cplan) {

    struct ggml_threadpool * threadpool =
        ggml_aligned_malloc(sizeof(struct ggml_threadpool));
    {
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->n_graph          = 0;
        threadpool->n_barrier        = 0;
        threadpool->n_barrier_passed = 0;
        threadpool->current_chunk    = 0;
        threadpool->stop             = false;
        threadpool->pause            = tpp->paused;
        threadpool->abort            = -1;
        threadpool->workers          = NULL;
        threadpool->n_threads        = tpp->n_threads;
        threadpool->poll             = tpp->poll;
        threadpool->prio             = tpp->prio;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

    // Allocate and init workers state
    const size_t workers_size = sizeof(struct ggml_compute_state) * tpp->n_threads;
    struct ggml_compute_state * workers = ggml_aligned_malloc(workers_size);

    memset(workers, 0, workers_size);
    for (int j = 0; j < tpp->n_threads; j++) {
        workers[j].threadpool = threadpool;
        workers[j].ith        = j;
    }

    threadpool->workers = workers;

#ifdef GGML_USE_OPENMP
    int32_t cpumask_iter = 0;

    // Compute CPU masks for each thread
    for (int j = 0; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);
    }
#else // GGML_USE_OPENMP
    ggml_mutex_init(&threadpool->mutex);
    ggml_cond_init(&threadpool->cond);

    // Spin the threads for all workers, and update CPU placements.
    // Place the main thread last (towards the higher numbered CPU cores).

    int32_t cpumask_iter = 0;

    for (int j = 1; j < tpp->n_threads; j++) {
        ggml_thread_cpumask_next(tpp->cpumask, workers[j].cpumask, tpp->strict_cpu, &cpumask_iter);

        int32_t rc = ggml_thread_create(&workers[j].thrd, NULL, ggml_graph_compute_secondary_thread, &workers[j]);
        GGML_ASSERT(rc == 0);
    }

    ggml_thread_cpumask_next(tpp->cpumask, workers[0].cpumask, tpp->strict_cpu, &cpumask_iter);

    if (!threadpool->pause) {
        // Update main thread prio and affinity at the start, otherwise we'll do it in resume
        ggml_thread_apply_priority(threadpool->prio);
        if (ggml_thread_cpumask_is_valid(threadpool->workers[0].cpumask)) {
            ggml_thread_apply_affinity(threadpool->workers[0].cpumask);
        }
    }
#endif // GGML_USE_OPENMP

    return threadpool;
}

struct ggml_threadpool * ggml_threadpool_new(struct ggml_threadpool_params * tpp) {
    return ggml_threadpool_new_impl(tpp, NULL, NULL);
}

enum ggml_status ggml_graph_compute(struct ggml_cgraph * cgraph, struct ggml_cplan * cplan) {
    ggml_cpu_init();

    GGML_ASSERT(cplan);
    GGML_ASSERT(cplan->n_threads > 0);
    GGML_ASSERT(cplan->work_size == 0 || cplan->work_data != NULL);

    int n_threads                               = cplan->n_threads;
    struct ggml_threadpool * threadpool = cplan->threadpool;

    bool disposable_threadpool = false;

    if (threadpool == NULL) {
        //GGML_PRINT_DEBUG("Threadpool is not specified. Will create a disposable threadpool : n_threads %d\n", n_threads);
        disposable_threadpool = true;

        struct ggml_threadpool_params ttp = ggml_threadpool_params_default(n_threads);
        threadpool = ggml_threadpool_new_impl(&ttp, cgraph, cplan);
    } else {
        // Reset some of the parameters that need resetting
        // No worker threads should be accessing the parameters below at this stage
        threadpool->cgraph           = cgraph;
        threadpool->cplan            = cplan;
        threadpool->current_chunk    = 0;
        threadpool->abort            = -1;
        threadpool->ec               = GGML_STATUS_SUCCESS;
    }

#ifdef GGML_USE_OPENMP
    if (n_threads > 1) {
        #pragma omp parallel num_threads(n_threads)
        {
            #pragma omp single
            {
                // update the number of threads from the actual number of threads that we got from OpenMP
                n_threads = omp_get_num_threads();
                atomic_store_explicit(&threadpool->n_graph, n_threads, memory_order_relaxed);
            }

            // Apply thread CPU mask and priority
            int ith = omp_get_thread_num();

            ggml_thread_apply_priority(threadpool->prio);
            if (ggml_thread_cpumask_is_valid(threadpool->workers[ith].cpumask)) {
                ggml_thread_apply_affinity(threadpool->workers[ith].cpumask);
            }
            ggml_graph_compute_thread(&threadpool->workers[ith]);
        }
    } else {
        atomic_store_explicit(&threadpool->n_graph, 1, memory_order_relaxed);
        ggml_graph_compute_thread(&threadpool->workers[0]);
    }
#else
    if (n_threads > threadpool->n_threads) {
        GGML_LOG_WARN("cplan requested more threads (%d) than available (%d)\n", n_threads, threadpool->n_threads);
        n_threads = threadpool->n_threads;
    }

    // Kick all threads to start the new graph
    ggml_graph_compute_kickoff(threadpool, n_threads);

    // This is a work thread too
    ggml_graph_compute_thread(&threadpool->workers[0]);
#endif

    // don't leave affinity set on the main thread
    clear_numa_thread_affinity();

    enum ggml_status ret = threadpool->ec;

    if (disposable_threadpool) {
        ggml_threadpool_free(threadpool);
    }

    return ret;
}

enum ggml_status ggml_graph_compute_with_ctx(struct ggml_context * ctx, struct ggml_cgraph * cgraph, int n_threads) {
    struct ggml_cplan cplan = ggml_graph_plan(cgraph, n_threads, NULL);

    cplan.work_data = (uint8_t *)ggml_new_buffer(ctx, cplan.work_size);

    return ggml_graph_compute(cgraph, &cplan);
}

void ggml_cpu_fp32_to_fp32(const float * x, float * y, int64_t n) {
    memcpy(y, x, n * sizeof(float));
}

void ggml_cpu_fp32_to_fp16(const float * x, ggml_fp16_t * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m512 x_vec = _mm512_loadu_ps(x + i);
        __m256i y_vec = _mm512_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm256_storeu_si256((__m256i *)(y + i), y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m256 x_vec = _mm256_loadu_ps(x + i);
        __m128i y_vec = _mm256_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i *)(y + i), y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128 x_vec = _mm_loadu_ps(x + i);
        __m128i y_vec = _mm_cvtps_ph(x_vec, _MM_FROUND_TO_NEAREST_INT);
        _mm_storel_epi64((__m128i *)(y + i), y_vec);
    }
#elif defined(__riscv_zvfh)
    for (int vl; i < n; i += vl) {
        vl = __riscv_vsetvl_e32m2(n - i);
        vfloat32m2_t vx = __riscv_vle32_v_f32m2(&x[i], vl);
        vfloat16m1_t vy = __riscv_vfncvt_f_f_w_f16m1(vx, vl);
        __riscv_vse16_v_f16m1((ggml_riscv_f16_t *)&y[i], vy, vl);
    }
#elif defined(__VXE__) || defined(__VXE2__)
    for (; i + 7 < n; i += 8) {
        const uint32x4_t v_yl = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 0));
        const uint32x4_t v_yh = __lzs_f32cx4_to_f16(vec_xl(0, x + i + 4));
        vec_xst(vec_pack(v_yl, v_yh), 0, (uint16_t *)(y + i));
    }
#endif
    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP32_TO_FP16(x[i]);
    }
}

void ggml_cpu_fp16_to_fp32(const ggml_fp16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__F16C__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        __m256i x_vec = _mm256_loadu_si256((const __m256i *)(x + i));
        __m512 y_vec = _mm512_cvtph_ps(x_vec);
        _mm512_storeu_ps(y + i, y_vec);
    }
#endif
    for (; i + 7 < n; i += 8) {
        __m128i x_vec = _mm_loadu_si128((const __m128i *)(x + i));
        __m256 y_vec = _mm256_cvtph_ps(x_vec);
        _mm256_storeu_ps(y + i, y_vec);
    }
    for (; i + 3 < n; i += 4) {
        __m128i x_vec = _mm_loadl_epi64((const __m128i *)(x + i));
        __m128 y_vec = _mm_cvtph_ps(x_vec);
        _mm_storeu_ps(y + i, y_vec);
    }

#elif defined(__riscv_v) && defined(__riscv_zvfhmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vfloat16m2_t ax1 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvt_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vfloat16m2_t ax0 = __riscv_vle16_v_f16m2((const ggml_riscv_f16_t*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvt_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }

#endif

    for (; i < n; ++i) {
        y[i] = GGML_CPU_FP16_TO_FP32(x[i]);
    }
}

void ggml_cpu_fp32_to_bf16(const float * x, ggml_bf16_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = GGML_FP32_TO_BF16(x[i]);
    }
}

void ggml_cpu_fp32_to_i32(const float * x, int32_t * y, int64_t n) {
    int64_t i = 0;
    for (; i < n; ++i) {
        y[i] = x[i];
    }
}

void ggml_cpu_bf16_to_fp32(const ggml_bf16_t * x, float * y, int64_t n) {
    int64_t i = 0;
#if defined(__AVX2__)
#if defined(__AVX512F__)
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(y + i,
                        _mm512_castsi512_ps(
                            _mm512_slli_epi32(
                                _mm512_cvtepu16_epi32(
                                    _mm256_loadu_si256(
                                        (const __m256i *)(x + i))),
                                16)));
    }
#endif
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(y + i,
                        _mm256_castsi256_ps(
                            _mm256_slli_epi32(
                                _mm256_cvtepu16_epi32(
                                    _mm_loadu_si128(
                                        (const __m128i *)(x + i))),
                                16)));
    }
#elif defined(__riscv_v) && defined(__riscv_zvfbfmin)
    // calculate step size
    const int epr = __riscv_vsetvlmax_e16m2();
    const int step = epr * 2;
    const int np = (n & ~(step - 1));

    // unroll by 2
    for (; i < np; i += step) {
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, epr);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, epr);
        __riscv_vse32_v_f32m4(y + i, ay0, epr);

        vbfloat16m2_t ax1 = __riscv_vle16_v_bf16m2((const __bf16*)x + i + epr, epr);
        vfloat32m4_t ay1 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax1, epr);
        __riscv_vse32_v_f32m4(y + i + epr, ay1, epr);
    }

    // leftovers
    int vl;
    for (i = np; i < n; i += vl) {
        vl = __riscv_vsetvl_e16m2(n - i);
        vbfloat16m2_t ax0 = __riscv_vle16_v_bf16m2((const __bf16*)x + i, vl);
        vfloat32m4_t ay0 = __riscv_vfwcvtbf16_f_f_v_f32m4(ax0, vl);
        __riscv_vse32_v_f32m4(y + i, ay0, vl);
    }
#endif
    for (; i < n; i++) {
        y[i] = GGML_BF16_TO_FP32(x[i]);
    }
}

int ggml_cpu_has_avx(void) {
#if defined(__AVX__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx_vnni(void) {
#if defined(__AVXVNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx2(void) {
#if defined(__AVX2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512(void) {
#if defined(__AVX512F__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vbmi(void) {
#if defined(__AVX512VBMI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_vnni(void) {
#if defined(__AVX512VNNI__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_avx512_bf16(void) {
#if defined(__AVX512BF16__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_amx_int8(void) {
#if defined(__AMX_INT8__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_bmi2(void) {
#if defined(__BMI2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fma(void) {
#if defined(__FMA__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_arm_fma(void) {
#if defined(__ARM_FEATURE_FMA)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_riscv_v(void) {
#if defined(__riscv_v)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_rvv_vlen(void) {
#if defined(__riscv) && defined(__riscv_v)
    return ggml_riscv_arch_features.rvv_vlen;
#else
    return 0;
#endif
}

int ggml_cpu_has_f16c(void) {
#if defined(__F16C__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_fp16_va(void) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_wasm_simd(void) {
#if defined(__wasm_simd128__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_llamafile(void) {
#if defined(GGML_USE_LLAMAFILE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sse3(void) {
#if defined(__SSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_ssse3(void) {
#if defined(__SSSE3__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vsx(void) {
#if defined(__POWER9_VECTOR__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_vxe(void) {
#if defined(__VXE__) || defined(__VXE2__)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_neon(void) {
#if defined(__ARM_ARCH) && defined(__ARM_NEON)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_dotprod(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_DOTPROD)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sve(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_matmul_int8(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_MATMUL_INT8)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_get_sve_cnt(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SVE)
    return ggml_arm_arch_features.sve_cnt;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME)
    return 1;
#else
    return 0;
#endif
}

int ggml_cpu_has_sme2(void) {
#if defined(__ARM_ARCH) && defined(__ARM_FEATURE_SME2)
    return 1;
#else
    return 0;
#endif
}

void ggml_cpu_init(void) {
    // needed to initialize ggml_time
    {
        struct ggml_init_params params = { 0, NULL, false };
        struct ggml_context * ctx = ggml_init(params);
        ggml_free(ctx);
    }

    ggml_critical_section_start();

    static bool is_first_call = true;

    if (is_first_call) {
        // initialize GELU, Quick GELU, SILU and EXP F32 tables
        {
            const uint64_t t_start = ggml_time_us(); UNUSED(t_start);

            for (int i = 0; i < (1 << 16); ++i) {
                union {
                    uint16_t u16;
                    ggml_fp16_t fp16;
                } u = {i};
                float f = GGML_COMPUTE_FP16_TO_FP32(u.fp16);
                ggml_table_f32_f16[i] = f;
                ggml_table_gelu_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_f32(f));
                ggml_table_gelu_quick_f16[i] = GGML_CPU_FP32_TO_FP16(ggml_gelu_quick_f32(f));
            }

            // initialize E8M0 half table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_e8m0_half[i] = GGML_E8M0_TO_FP32_HALF(i);
            }

            // initialize UE4M3 table (256 entries)
            for (int i = 0; i < (1 << 8); ++i) {
                ggml_table_f32_ue4m3[i] = ggml_ue4m3_to_fp32(i);
                ggml_table_f32_f8_e4m3[i] = ggml_f8_e4m3_to_fp32(i);
            }
            const uint64_t t_end = ggml_time_us(); UNUSED(t_end);

            GGML_PRINT_DEBUG("%s: GELU, Quick GELU, SILU and EXP tables initialized in %f ms\n", __func__, (t_end - t_start)/1000.0);

#ifdef GGML_USE_OPENMP
            //if (!getenv("OMP_WAIT_POLICY")) {
            //    // set the wait policy to active, so that OpenMP threads don't sleep
            //    setenv("OMP_WAIT_POLICY", "active", 0)
            //}

            if (!getenv("KMP_BLOCKTIME")) {
                // set the time to wait before sleeping a thread
                // this is less aggressive than setting the wait policy to active, but should achieve similar results in most cases
#ifdef _WIN32
                _putenv_s("KMP_BLOCKTIME", "200"); // 200ms
#else
                setenv("KMP_BLOCKTIME", "200", 0); // 200ms
#endif
            }
#endif
        }

#if defined(__ARM_ARCH)
        ggml_init_arm_arch_features();
#endif

#if defined(__riscv)
        ggml_init_riscv_arch_features();
#endif

        {
            const char * env = getenv("GGML_CPU_DISABLE_FUSION");
            ggml_cpu_disable_fusion = (env != NULL && atoi(env) == 1);
        }

        is_first_call = false;
    }

    ggml_critical_section_end();
}
