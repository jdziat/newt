#include "llama-lowrank-head.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__)
#    include <immintrin.h>
#endif

namespace {

constexpr uint32_t kFileMagic          = 0x48524C53u; // "SLRH"
constexpr uint32_t kFileVersion        = 1u;
constexpr uint32_t kFlagHasSingular    = 1u << 0;
constexpr uint32_t kFlagBalancedScales = 1u << 1;
constexpr int32_t  kQ8BlockSize        = 32;
constexpr int32_t  kRowTile            = 256;

#pragma pack(push, 1)
struct q8_0_block {
    uint16_t d;
    int8_t   qs[kQ8BlockSize];
};

struct slrh_file_header {
    uint32_t magic;
    uint32_t version;
    int32_t  n_vocab;
    int32_t  d_model;
    int32_t  rank;
    uint32_t u_dtype;
    uint32_t v_dtype;
    uint32_t flags;
    uint64_t u_bytes;
    uint64_t v_bytes;
    uint64_t checksum_fnv1a;
};
#pragma pack(pop)

static_assert(sizeof(q8_0_block) == 34, "q8_0_block must be 34 bytes");
static_assert(sizeof(slrh_file_header) == 56, "slrh_file_header must be 56 bytes");

// -----------------------------------------------------------------------------
// IEEE 754 binary16 <-> binary32 conversion (hardware F16C when available)
// -----------------------------------------------------------------------------

static inline uint16_t f32_to_f16(float f) {
#if defined(__F16C__)
    return static_cast<uint16_t>(_cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
#else
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x47800000u) {
        if (absx > 0x7F800000u) {
            return static_cast<uint16_t>(sign | 0x7E00u); // NaN
        }
        return static_cast<uint16_t>(sign | 0x7C00u); // Inf
    }
    if (absx < 0x38800000u) {
        // Subnormal or zero
        if (absx < 0x33000000u) {
            return static_cast<uint16_t>(sign);
        }
        const uint32_t exp  = absx >> 23;
        const uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exp;
        const uint32_t half_m = (mant + ((1u << (shift - 1u)) - 1u) + ((mant >> shift) & 1u)) >> shift;
        return static_cast<uint16_t>(sign | half_m);
    }
    const uint32_t rounded = absx + 0xC8000FFFu + ((absx >> 13) & 1u);
    return static_cast<uint16_t>(sign | (rounded >> 13));
#endif
}

static inline float f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            out = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

// -----------------------------------------------------------------------------
// FNV-1a 64-bit checksum for binary serialization integrity
// -----------------------------------------------------------------------------

static inline uint64_t fnv1a_update(uint64_t hash, const void * data, size_t nbytes) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        hash ^= static_cast<uint64_t>(p[i]);
        hash *= 1099511628211ULL;
    }
    return hash;
}

static inline uint64_t fnv1a_init() {
    return 14695981039346656037ULL;
}

// -----------------------------------------------------------------------------
// Persistent lightweight thread pool to eliminate per-call thread spawn overhead
// -----------------------------------------------------------------------------

class simple_thread_pool {
public:
    static simple_thread_pool & instance() {
        static simple_thread_pool pool;
        return pool;
    }

    int32_t default_threads() const {
        return max_workers_;
    }

    void parallel_for(int32_t n_tasks, int32_t req_threads, const std::function<void(int32_t, int32_t, int32_t)> & fn) {
        if (n_tasks <= 0) {
            return;
        }
        int32_t n_threads = (req_threads <= 0) ? max_workers_ : std::min<int32_t>(req_threads, max_workers_);
        if (n_threads <= 1 || n_tasks == 1) {
            fn(0, 0, n_tasks);
            return;
        }
        n_threads = std::min<int32_t>(n_threads, n_tasks);

        std::unique_lock<std::mutex> exec_lock(exec_mutex_);
        ensure_workers(n_threads - 1);

        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            cur_fn_      = &fn;
            cur_n_tasks_ = n_tasks;
            cur_threads_ = n_threads;
            remaining_   = n_threads - 1;
            ++generation_;
        }
        cv_start_.notify_all();

        // Main thread runs chunk 0.
        const int32_t start0 = 0;
        const int32_t end0   = n_tasks / n_threads;
        if (end0 > start0) {
            fn(0, start0, end0);
        }

        std::unique_lock<std::mutex> lk(state_mutex_);
        cv_done_.wait(lk, [this]() { return remaining_ == 0; });
        cur_fn_ = nullptr;
    }

private:
    simple_thread_pool() {
        const unsigned int hw = std::thread::hardware_concurrency();
        max_workers_ = static_cast<int32_t>(hw == 0 ? 4u : std::min<unsigned int>(hw, 32u));
    }

    ~simple_thread_pool() {
        {
            std::lock_guard<std::mutex> lk(state_mutex_);
            stop_ = true;
            ++generation_;
        }
        cv_start_.notify_all();
        for (std::thread & t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }

    void ensure_workers(int32_t needed) {
        while (static_cast<int32_t>(workers_.size()) < needed) {
            const int32_t worker_id = static_cast<int32_t>(workers_.size()) + 1;
            workers_.emplace_back([this, worker_id]() {
                uint64_t seen_gen = 0;
                for (;;) {
                    const std::function<void(int32_t, int32_t, int32_t)> * fn = nullptr;
                    int32_t n_tasks   = 0;
                    int32_t n_threads = 0;
                    {
                        std::unique_lock<std::mutex> lk(state_mutex_);
                        cv_start_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
                        if (stop_) {
                            return;
                        }
                        seen_gen  = generation_;
                        fn        = cur_fn_;
                        n_tasks   = cur_n_tasks_;
                        n_threads = cur_threads_;
                    }
                    if (fn != nullptr && worker_id < n_threads) {
                        const int32_t start = (n_tasks * worker_id) / n_threads;
                        const int32_t end   = (n_tasks * (worker_id + 1)) / n_threads;
                        if (end > start) {
                            (*fn)(worker_id, start, end);
                        }
                        std::lock_guard<std::mutex> lk(state_mutex_);
                        if (--remaining_ == 0) {
                            cv_done_.notify_one();
                        }
                    }
                }
            });
        }
    }

    int32_t                  max_workers_ = 4;
    std::mutex               exec_mutex_;
    std::mutex               state_mutex_;
    std::condition_variable  cv_start_;
    std::condition_variable  cv_done_;
    std::vector<std::thread> workers_;
    bool                     stop_        = false;
    uint64_t                 generation_  = 0;
    int32_t                  remaining_   = 0;
    int32_t                  cur_n_tasks_ = 0;
    int32_t                  cur_threads_ = 1;
    const std::function<void(int32_t, int32_t, int32_t)> * cur_fn_ = nullptr;
};

// -----------------------------------------------------------------------------
// Deterministic SplitMix64 + Box-Muller Gaussian PRNG
// -----------------------------------------------------------------------------

struct rng_state {
    uint64_t s;
    explicit rng_state(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    inline uint64_t next_u64() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }

    inline double next_uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    inline float next_gaussian() {
        const double u1 = std::max(1e-12, next_uniform01());
        const double u2 = next_uniform01();
        return static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.28318530717958647692 * u2));
    }
};

// -----------------------------------------------------------------------------
// Linear Algebra primitives (zero external BLAS dependencies)
// -----------------------------------------------------------------------------

// Modified Gram-Schmidt with re-orthogonalization on columns of Q [rows, cols] (row-major).
// Returns effective orthonormal column count.
int32_t orthonormalize_columns(std::vector<float> & Q, int32_t rows, int32_t cols) {
    // Store transposed temporarily for contiguous dot products (cols x rows).
    std::vector<double> QT(static_cast<size_t>(cols) * static_cast<size_t>(rows));
    for (int32_t r = 0; r < rows; ++r) {
        const float * src = Q.data() + static_cast<size_t>(r) * cols;
        for (int32_t c = 0; c < cols; ++c) {
            QT[static_cast<size_t>(c) * rows + r] = static_cast<double>(src[c]);
        }
    }

    int32_t rank_out = 0;
    for (int32_t c = 0; c < cols; ++c) {
        double * vc = QT.data() + static_cast<size_t>(c) * rows;
        // Two passes of MGS for numerical stability.
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t prev = 0; prev < rank_out; ++prev) {
                const double * vp = QT.data() + static_cast<size_t>(prev) * rows;
                double dot = 0.0;
                for (int32_t r = 0; r < rows; ++r) {
                    dot += vp[r] * vc[r];
                }
                for (int32_t r = 0; r < rows; ++r) {
                    vc[r] -= dot * vp[r];
                }
            }
        }
        double norm2 = 0.0;
        for (int32_t r = 0; r < rows; ++r) {
            norm2 += vc[r] * vc[r];
        }
        if (norm2 > 1e-24) {
            const double inv_n = 1.0 / std::sqrt(norm2);
            double * dst = QT.data() + static_cast<size_t>(rank_out) * rows;
            for (int32_t r = 0; r < rows; ++r) {
                dst[r] = vc[r] * inv_n;
            }
            ++rank_out;
        }
    }

    for (int32_t r = 0; r < rows; ++r) {
        float * dst = Q.data() + static_cast<size_t>(r) * cols;
        for (int32_t c = 0; c < rank_out; ++c) {
            dst[c] = static_cast<float>(QT[static_cast<size_t>(c) * rows + r]);
        }
        for (int32_t c = rank_out; c < cols; ++c) {
            dst[c] = 0.0f;
        }
    }
    return rank_out;
}

// Symmetric eigendecomposition of an n x n symmetric matrix A (row-major, overwritten with eigenvectors in columns).
// Householder tridiagonalization (tred2) + implicit QL shift (tql2), O(n^3).
void symmetric_eigen_tred2_tql2(int32_t n, std::vector<double> & a, std::vector<double> & d) {
    d.assign(static_cast<size_t>(n), 0.0);
    std::vector<double> e(static_cast<size_t>(n), 0.0);

    auto A = [&](int32_t r, int32_t c) -> double & {
        return a[static_cast<size_t>(r) * n + c];
    };

    // 1. Householder reduction to tridiagonal form.
    for (int32_t i = n - 1; i > 0; --i) {
        const int32_t l = i - 1;
        double h     = 0.0;
        double scale = 0.0;
        if (l > 0) {
            for (int32_t k = 0; k <= l; ++k) {
                scale += std::fabs(A(i, k));
            }
            if (scale == 0.0) {
                e[i] = A(i, l);
            } else {
                const double inv_scale = 1.0 / scale;
                for (int32_t k = 0; k <= l; ++k) {
                    A(i, k) *= inv_scale;
                    h += A(i, k) * A(i, k);
                }
                double f = A(i, l);
                double g = (f >= 0.0) ? -std::sqrt(h) : std::sqrt(h);
                e[i]     = scale * g;
                h       -= f * g;
                A(i, l)  = f - g;
                f        = 0.0;
                for (int32_t j = 0; j <= l; ++j) {
                    A(j, i) = A(i, j) / h;
                    g = 0.0;
                    for (int32_t k = 0; k <= j; ++k) {
                        g += A(j, k) * A(i, k);
                    }
                    for (int32_t k = j + 1; k <= l; ++k) {
                        g += A(k, j) * A(i, k);
                    }
                    e[j] = g / h;
                    f   += e[j] * A(i, j);
                }
                const double hh = f / (h + h);
                for (int32_t j = 0; j <= l; ++j) {
                    f    = A(i, j);
                    g    = e[j] - hh * f;
                    e[j] = g;
                    for (int32_t k = 0; k <= j; ++k) {
                        A(j, k) -= f * e[k] + g * A(i, k);
                    }
                }
            }
        } else {
            e[i] = A(i, l);
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;

    // Accumulate transformation matrices.
    for (int32_t i = 0; i < n; ++i) {
        if (d[i] != 0.0) {
            for (int32_t j = 0; j < i; ++j) {
                double g = 0.0;
                for (int32_t k = 0; k < i; ++k) {
                    g += A(i, k) * A(k, j);
                }
                for (int32_t k = 0; k < i; ++k) {
                    A(k, j) -= g * A(k, i);
                }
            }
        }
        d[i]    = A(i, i);
        A(i, i) = 1.0;
        for (int32_t j = 0; j < i; ++j) {
            A(j, i) = 0.0;
            A(i, j) = 0.0;
        }
    }

    // 2. Implicit QL algorithm with shift.
    for (int32_t i = 1; i < n; ++i) {
        e[i - 1] = e[i];
    }
    e[n - 1] = 0.0;

    auto hypot_safe = [](double x, double y) -> double {
        x = std::fabs(x);
        y = std::fabs(y);
        if (x > y) {
            const double r = y / x;
            return x * std::sqrt(1.0 + r * r);
        }
        if (y == 0.0) {
            return 0.0;
        }
        const double r = x / y;
        return y * std::sqrt(1.0 + r * r);
    };

    for (int32_t l = 0; l < n; ++l) {
        int32_t iter = 0;
        int32_t m    = l;
        do {
            for (m = l; m < n - 1; ++m) {
                const double dd = std::fabs(d[m]) + std::fabs(d[m + 1]);
                if (std::fabs(e[m]) <= 1e-15 * dd) {
                    break;
                }
            }
            if (m != l) {
                if (++iter > 100) {
                    break;
                }
                double g = (d[l + 1] - d[l]) / (2.0 * e[l]);
                double r = hypot_safe(g, 1.0);
                g = d[m] - d[l] + e[l] / (g + std::copysign(r, g));
                double s = 1.0;
                double c = 1.0;
                double p = 0.0;
                for (int32_t i = m - 1; i >= l; --i) {
                    double f = s * e[i];
                    double b = c * e[i];
                    r        = hypot_safe(f, g);
                    e[i + 1] = r;
                    if (r == 0.0) {
                        d[i + 1] -= p;
                        e[m]      = 0.0;
                        break;
                    }
                    s        = f / r;
                    c        = g / r;
                    g        = d[i + 1] - p;
                    r        = (d[i] - g) * s + 2.0 * c * b;
                    p        = s * r;
                    d[i + 1] = g + p;
                    g        = c * r - b;
                    for (int32_t k = 0; k < n; ++k) {
                        f           = A(k, i + 1);
                        A(k, i + 1) = s * A(k, i) + c * f;
                        A(k, i)     = c * A(k, i) - s * f;
                    }
                }
                if (r == 0.0 && m > l) {
                    continue;
                }
                d[l] -= p;
                e[l]  = g;
                e[m]  = 0.0;
            }
        } while (m != l);
    }
}

// Cholesky decomposition of symmetric PSD matrix C + damp*I = L * L^T (lower triangular L, row-major [D, D]).
bool cholesky_lower(const float * C, int32_t D, float rel_damping, std::vector<float> & L) {
    double trace = 0.0;
    for (int32_t i = 0; i < D; ++i) {
        trace += std::max(0.0, static_cast<double>(C[static_cast<size_t>(i) * D + i]));
    }
    const double damp = std::max(1e-8, static_cast<double>(rel_damping) * (trace / std::max<int32_t>(1, D)));

    std::vector<double> Ld(static_cast<size_t>(D) * D, 0.0);
    for (int32_t i = 0; i < D; ++i) {
        for (int32_t j = 0; j <= i; ++j) {
            double sum = static_cast<double>(C[static_cast<size_t>(i) * D + j]);
            if (i == j) {
                sum += damp;
            }
            const double * li = Ld.data() + static_cast<size_t>(i) * D;
            const double * lj = Ld.data() + static_cast<size_t>(j) * D;
            for (int32_t k = 0; k < j; ++k) {
                sum -= li[k] * lj[k];
            }
            if (i == j) {
                if (sum <= 1e-18) {
                    return false;
                }
                Ld[static_cast<size_t>(i) * D + j] = std::sqrt(sum);
            } else {
                Ld[static_cast<size_t>(i) * D + j] = sum / lj[j];
            }
        }
    }

    L.resize(static_cast<size_t>(D) * D);
    for (size_t i = 0; i < Ld.size(); ++i) {
        L[i] = static_cast<float>(Ld[i]);
    }
    return true;
}

// Solve U * L = Qhat for U [r, D], where L [D, D] is lower triangular.
// For each row u of U (row q of Qhat): u[j] = (q[j] - sum_{k > j} u[k] * L[k, j]) / L[j, j].
void solve_right_lower_triangular(
        const std::vector<float> & Qhat,
        const std::vector<float> & L,
        int32_t                    r,
        int32_t                    D,
        std::vector<float>       & U) {
    U.resize(static_cast<size_t>(r) * D);
    for (int32_t row = 0; row < r; ++row) {
        const float * q = Qhat.data() + static_cast<size_t>(row) * D;
        float       * u = U.data() + static_cast<size_t>(row) * D;
        for (int32_t j = D - 1; j >= 0; --j) {
            double sum = static_cast<double>(q[j]);
            for (int32_t k = j + 1; k < D; ++k) {
                sum -= static_cast<double>(u[k]) * static_cast<double>(L[static_cast<size_t>(k) * D + j]);
            }
            const double diag = static_cast<double>(L[static_cast<size_t>(j) * D + j]);
            u[j] = static_cast<float>(sum / diag);
        }
    }
}

// -----------------------------------------------------------------------------
// SIMD-accelerated dot products for F32, F16, and Q8_0
// -----------------------------------------------------------------------------

#if defined(__AVX2__) && defined(__FMA__)
static inline float hsum256_ps(__m256 v) {
    const __m128 lo   = _mm256_castps256_ps128(v);
    const __m128 hi   = _mm256_extractf128_ps(v, 1);
    __m128       sum4 = _mm_add_ps(lo, hi);
    __m128       shuf = _mm_movehdup_ps(sum4);
    __m128       sums = _mm_add_ps(sum4, shuf);
    shuf              = _mm_movehl_ps(shuf, sums);
    sums              = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}
#endif

static inline float dot_f32_f32(const float * a, const float * b, int32_t n) {
    int32_t i = 0;
    float sum = 0.0f;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 15 < n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    sum = hsum256_ps(acc0);
#endif
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

static inline void dot4_f32_f32(
        const float * r0,
        const float * r1,
        const float * r2,
        const float * r3,
        const float * x,
        int32_t       n,
        float       & o0,
        float       & o1,
        float       & o2,
        float       & o3) {
    int32_t i = 0;
#if defined(__AVX2__) && defined(__FMA__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(r0 + i), vx, a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(r1 + i), vx, a1);
        a2 = _mm256_fmadd_ps(_mm256_loadu_ps(r2 + i), vx, a2);
        a3 = _mm256_fmadd_ps(_mm256_loadu_ps(r3 + i), vx, a3);
    }
    o0 = hsum256_ps(a0);
    o1 = hsum256_ps(a1);
    o2 = hsum256_ps(a2);
    o3 = hsum256_ps(a3);
#else
    o0 = o1 = o2 = o3 = 0.0f;
#endif
    for (; i < n; ++i) {
        const float vx = x[i];
        o0 += r0[i] * vx;
        o1 += r1[i] * vx;
        o2 += r2[i] * vx;
        o3 += r3[i] * vx;
    }
}

static inline float dot_f16_f32(const uint16_t * a, const float * b, int32_t n) {
    int32_t i = 0;
    float sum = 0.0f;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (; i + 15 < n; i += 16) {
        const __m256 va0 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)));
        const __m256 va1 = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i + 8)));
        acc0 = _mm256_fmadd_ps(va0, _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(va1, _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 7 < n; i += 8) {
        const __m256 va = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(a + i)));
        acc0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(b + i), acc0);
    }
    sum = hsum256_ps(acc0);
#endif
    for (; i < n; ++i) {
        sum += f16_to_f32(a[i]) * b[i];
    }
    return sum;
}

static inline void dot4_f16_f32(
        const uint16_t * r0,
        const uint16_t * r1,
        const uint16_t * r2,
        const uint16_t * r3,
        const float    * x,
        int32_t          n,
        float          & o0,
        float          & o1,
        float          & o2,
        float          & o3) {
    int32_t i = 0;
#if defined(__AVX2__) && defined(__FMA__) && defined(__F16C__)
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    for (; i + 7 < n; i += 8) {
        const __m256 vx = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r0 + i))), vx, a0);
        a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r1 + i))), vx, a1);
        a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r2 + i))), vx, a2);
        a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(r3 + i))), vx, a3);
    }
    o0 = hsum256_ps(a0);
    o1 = hsum256_ps(a1);
    o2 = hsum256_ps(a2);
    o3 = hsum256_ps(a3);
#else
    o0 = o1 = o2 = o3 = 0.0f;
#endif
    for (; i < n; ++i) {
        const float vx = x[i];
        o0 += f16_to_f32(r0[i]) * vx;
        o1 += f16_to_f32(r1[i]) * vx;
        o2 += f16_to_f32(r2[i]) * vx;
        o3 += f16_to_f32(r3[i]) * vx;
    }
}

static inline void quantize_row_q8_0(const float * src, int32_t n, q8_0_block * dst) {
    const int32_t nb = (n + kQ8BlockSize - 1) / kQ8BlockSize;
    for (int32_t b = 0; b < nb; ++b) {
        const int32_t off = b * kQ8BlockSize;
        const int32_t len = std::min<int32_t>(kQ8BlockSize, n - off);
        float amax = 0.0f;
        for (int32_t j = 0; j < len; ++j) {
            const float v = std::fabs(src[off + j]);
            if (v > amax) {
                amax = v;
            }
        }
        const float d   = amax / 127.0f;
        const float id  = d > 0.0f ? (1.0f / d) : 0.0f;
        dst[b].d        = f32_to_f16(d);
        for (int32_t j = 0; j < len; ++j) {
            const int32_t q = static_cast<int32_t>(std::lrintf(src[off + j] * id));
            dst[b].qs[j]    = static_cast<int8_t>(std::max<int32_t>(-127, std::min<int32_t>(127, q)));
        }
        for (int32_t j = len; j < kQ8BlockSize; ++j) {
            dst[b].qs[j] = 0;
        }
    }
}

// Q8_0 x F32 dot product where x_padded has length nb * 32 (zero-padded at tail).
static inline float dot_q8_0_f32(const q8_0_block * blocks, const float * x_padded, int32_t nb) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 total = _mm256_setzero_ps();
    for (int32_t b = 0; b < nb; ++b) {
        const float        scale = f16_to_f32(blocks[b].d);
        const int8_t     * qs    = blocks[b].qs;
        const float      * xp    = x_padded + b * kQ8BlockSize;
        const __m256       q0    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + 0))));
        const __m256       q1    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + 8))));
        const __m256       q2    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + 16))));
        const __m256       q3    = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + 24))));
        __m256 acc = _mm256_mul_ps(q0, _mm256_loadu_ps(xp + 0));
        acc        = _mm256_fmadd_ps(q1, _mm256_loadu_ps(xp + 8), acc);
        acc        = _mm256_fmadd_ps(q2, _mm256_loadu_ps(xp + 16), acc);
        acc        = _mm256_fmadd_ps(q3, _mm256_loadu_ps(xp + 24), acc);
        total      = _mm256_fmadd_ps(acc, _mm256_set1_ps(scale), total);
    }
    return hsum256_ps(total);
#else
    float total = 0.0f;
    for (int32_t b = 0; b < nb; ++b) {
        const float    scale = f16_to_f32(blocks[b].d);
        const int8_t * qs    = blocks[b].qs;
        const float  * xp    = x_padded + b * kQ8BlockSize;
        float acc = 0.0f;
        for (int32_t j = 0; j < kQ8BlockSize; ++j) {
            acc += static_cast<float>(qs[j]) * xp[j];
        }
        total += acc * scale;
    }
    return total;
#endif
}

static inline void dot4_q8_0_f32(
        const q8_0_block * r0,
        const q8_0_block * r1,
        const q8_0_block * r2,
        const q8_0_block * r3,
        const float      * x_padded,
        int32_t            nb,
        float            & o0,
        float            & o1,
        float            & o2,
        float            & o3) {
#if defined(__AVX2__) && defined(__FMA__)
    __m256 t0 = _mm256_setzero_ps();
    __m256 t1 = _mm256_setzero_ps();
    __m256 t2 = _mm256_setzero_ps();
    __m256 t3 = _mm256_setzero_ps();
    for (int32_t b = 0; b < nb; ++b) {
        const float * xp = x_padded + b * kQ8BlockSize;
        const __m256 x0  = _mm256_loadu_ps(xp + 0);
        const __m256 x1  = _mm256_loadu_ps(xp + 8);
        const __m256 x2  = _mm256_loadu_ps(xp + 16);
        const __m256 x3  = _mm256_loadu_ps(xp + 24);

        auto accum_row = [&](const q8_0_block & blk, __m256 & tot) {
            const int8_t * qs = blk.qs;
            __m256 acc = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + 0)))), x0);
            acc        = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + 8)))), x1, acc);
            acc        = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + 16)))), x2, acc);
            acc        = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(qs + 24)))), x3, acc);
            tot        = _mm256_fmadd_ps(acc, _mm256_set1_ps(f16_to_f32(blk.d)), tot);
        };
        accum_row(r0[b], t0);
        accum_row(r1[b], t1);
        accum_row(r2[b], t2);
        accum_row(r3[b], t3);
    }
    o0 = hsum256_ps(t0);
    o1 = hsum256_ps(t1);
    o2 = hsum256_ps(t2);
    o3 = hsum256_ps(t3);
#else
    o0 = dot_q8_0_f32(r0, x_padded, nb);
    o1 = dot_q8_0_f32(r1, x_padded, nb);
    o2 = dot_q8_0_f32(r2, x_padded, nb);
    o3 = dot_q8_0_f32(r3, x_padded, nb);
#endif
}

// -----------------------------------------------------------------------------
// Row reader abstraction for F32 / F16 dense LM head W
// -----------------------------------------------------------------------------

struct dense_weight_view {
    const float    * w_f32 = nullptr;
    const uint16_t * w_f16 = nullptr;
    int32_t          n_vocab = 0;
    int32_t          d_model = 0;

    inline void load_row_f32(int32_t row, float * dst) const {
        if (w_f32 != nullptr) {
            std::memcpy(dst, w_f32 + static_cast<size_t>(row) * d_model, static_cast<size_t>(d_model) * sizeof(float));
        } else {
            const uint16_t * src = w_f16 + static_cast<size_t>(row) * d_model;
            int32_t j = 0;
#if defined(__AVX2__) && defined(__F16C__)
            for (; j + 7 < d_model; j += 8) {
                const __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i *>(src + j)));
                _mm256_storeu_ps(dst + j, vf);
            }
#endif
            for (; j < d_model; ++j) {
                dst[j] = f16_to_f32(src[j]);
            }
        }
    }
};

// Apply column weighting (diagonal or full Cholesky factor L) to a row buffer [D] -> out [D].
// Notice: (W * L)[v, j] = sum_{k=j}^{D-1} W[v, k] * L[k, j] since L is lower triangular.
static inline void transform_row_col_weights(
        const float              * row_in,
        float                    * row_out,
        int32_t                    D,
        const std::vector<float> & col_sqrt,
        const std::vector<float> & chol_L) {
    if (!chol_L.empty()) {
        std::fill(row_out, row_out + D, 0.0f);
        for (int32_t k = 0; k < D; ++k) {
            const float   wk = row_in[k];
            const float * lk = chol_L.data() + static_cast<size_t>(k) * D;
            for (int32_t j = 0; j <= k; ++j) {
                row_out[j] += wk * lk[j];
            }
        }
    } else if (!col_sqrt.empty()) {
        for (int32_t j = 0; j < D; ++j) {
            row_out[j] = row_in[j] * col_sqrt[static_cast<size_t>(j)];
        }
    } else if (row_out != row_in) {
        std::memcpy(row_out, row_in, static_cast<size_t>(D) * sizeof(float));
    }
}

size_t compute_u_bytes(int32_t r, int32_t d_model, llama_lowrank_dtype dtype) {
    const size_t n = static_cast<size_t>(r) * static_cast<size_t>(d_model);
    if (dtype == LLAMA_LOWRANK_F16) {
        return n * sizeof(uint16_t);
    }
    return n * sizeof(float);
}

size_t compute_v_bytes(int32_t n_vocab, int32_t r, llama_lowrank_dtype dtype) {
    if (dtype == LLAMA_LOWRANK_Q8_0) {
        const size_t nb = static_cast<size_t>((r + kQ8BlockSize - 1) / kQ8BlockSize);
        return static_cast<size_t>(n_vocab) * nb * sizeof(q8_0_block);
    }
    const size_t n = static_cast<size_t>(n_vocab) * static_cast<size_t>(r);
    if (dtype == LLAMA_LOWRANK_F16) {
        return n * sizeof(uint16_t);
    }
    return n * sizeof(float);
}

} // namespace

struct llama_lowrank_head {
    int32_t                  n_vocab        = 0;
    int32_t                  d_model        = 0;
    int32_t                  rank           = 0;
    llama_lowrank_dtype u_dtype        = LLAMA_LOWRANK_F32;
    llama_lowrank_dtype v_dtype        = LLAMA_LOWRANK_Q8_0;
    bool                     balanced_scale = true;

    std::vector<float>   singular_values; // [rank]
    std::vector<float>   u_f32;           // [rank, d_model] when u_dtype == F32
    std::vector<float>   v_f32;           // [n_vocab, rank] when v_dtype == F32
    std::vector<uint8_t> u_data;          // [rank, d_model] when u_dtype != F32
    std::vector<uint8_t> v_data;          // [n_vocab, rank] when v_dtype != F32 (Q8_0 row-padded to 32)

    const void * u_raw_ptr() const {
        return u_dtype == LLAMA_LOWRANK_F32 ? static_cast<const void *>(u_f32.data()) : static_cast<const void *>(u_data.data());
    }
    size_t u_raw_bytes() const {
        return u_dtype == LLAMA_LOWRANK_F32 ? u_f32.size() * sizeof(float) : u_data.size();
    }
    const void * v_raw_ptr() const {
        return v_dtype == LLAMA_LOWRANK_F32 ? static_cast<const void *>(v_f32.data()) : static_cast<const void *>(v_data.data());
    }
    size_t v_raw_bytes() const {
        return v_dtype == LLAMA_LOWRANK_F32 ? v_f32.size() * sizeof(float) : v_data.size();
    }
};

namespace {

llama_lowrank_head * fit_lowrank_impl(
        const dense_weight_view            & W,
        const llama_lowrank_fit_params & params) {
    const int32_t M = W.n_vocab;
    const int32_t D = W.d_model;
    if (M <= 0 || D <= 0 || params.rank <= 0) {
        return nullptr;
    }

    const int32_t r = std::min<int32_t>(params.rank, std::min<int32_t>(M, D));
    const llama_lowrank_dtype u_dtype =
            (params.u_dtype == LLAMA_LOWRANK_F16) ? LLAMA_LOWRANK_F16 : LLAMA_LOWRANK_F32;
    const llama_lowrank_dtype v_dtype =
            (params.v_dtype == LLAMA_LOWRANK_F32 || params.v_dtype == LLAMA_LOWRANK_F16 ||
             params.v_dtype == LLAMA_LOWRANK_Q8_0)
                    ? params.v_dtype
                    : LLAMA_LOWRANK_Q8_0;

    const int32_t oversample    = std::max<int32_t>(0, params.oversample);
    const int32_t n_power_iters = std::max<int32_t>(0, params.n_power_iters);
    const int32_t l             = std::min<int32_t>(D, r + oversample);

    auto & pool = simple_thread_pool::instance();
    const int32_t n_threads = (params.n_threads <= 0)
            ? pool.default_threads()
            : std::min<int32_t>(params.n_threads, pool.default_threads());

    // Optional row weights sqrt(row_weights[v])
    std::vector<float> row_sqrt;
    if (params.row_weights != nullptr) {
        row_sqrt.resize(static_cast<size_t>(M));
        double sum_w = 0.0;
        for (int32_t v = 0; v < M; ++v) {
            const float w = (std::isfinite(params.row_weights[v]) && params.row_weights[v] > 0.0f)
                    ? params.row_weights[v]
                    : 0.0f;
            row_sqrt[static_cast<size_t>(v)] = std::sqrt(w);
            sum_w += static_cast<double>(w);
        }
        if (sum_w <= 0.0) {
            row_sqrt.clear();
        }
    }

    // Optional column weights / full hidden covariance Cholesky factor L
    std::vector<float> col_sqrt;
    std::vector<float> chol_L;
    if (params.hidden_cov != nullptr) {
        if (!cholesky_lower(params.hidden_cov, D, params.cov_damping > 0.0f ? params.cov_damping : 1e-4f, chol_L)) {
            chol_L.clear();
        }
    } else if (params.col_weights != nullptr) {
        col_sqrt.resize(static_cast<size_t>(D));
        double mean_c = 0.0;
        for (int32_t j = 0; j < D; ++j) {
            const float c = (std::isfinite(params.col_weights[j]) && params.col_weights[j] > 0.0f)
                    ? params.col_weights[j]
                    : 0.0f;
            mean_c += static_cast<double>(c);
        }
        mean_c /= static_cast<double>(D);
        const double floor_c = std::max(1e-12, mean_c * 1e-6);
        if (mean_c > 0.0) {
            for (int32_t j = 0; j < D; ++j) {
                const double c = (std::isfinite(params.col_weights[j]) && params.col_weights[j] > 0.0f)
                        ? static_cast<double>(params.col_weights[j])
                        : floor_c;
                col_sqrt[static_cast<size_t>(j)] = static_cast<float>(std::sqrt(std::max(c, floor_c)));
            }
        } else {
            col_sqrt.clear();
        }
    }

    // Step 1: Build orthonormal basis Q [D, l] spanning the top right singular subspace of W_tilde.
    // If l == D (small d_model or high rank), Q = I_D directly for exact full SVD!
    std::vector<float> Q(static_cast<size_t>(D) * static_cast<size_t>(l), 0.0f);
    int32_t eff_l = l;

    if (l == D) {
        for (int32_t i = 0; i < D; ++i) {
            Q[static_cast<size_t>(i) * l + i] = 1.0f;
        }
    } else {
        rng_state rng(params.seed);
        for (size_t i = 0; i < Q.size(); ++i) {
            Q[i] = rng.next_gaussian();
        }
        eff_l = orthonormalize_columns(Q, D, l);

        // Cache-tiled power iterations: Z = (W_tilde^T * W_tilde) * Q, then Q = orth(Z).
        // Never allocates an M x l matrix! Only one streaming pass over W per power iteration.
        const int32_t n_tiles = (M + kRowTile - 1) / kRowTile;
        std::vector<std::vector<double>> z_locals(static_cast<size_t>(n_threads));
        for (int32_t t = 0; t < n_threads; ++t) {
            z_locals[static_cast<size_t>(t)].resize(static_cast<size_t>(D) * static_cast<size_t>(l));
        }

        // Transpose Q [D, l] -> QT [l, D] for contiguous SIMD dot products with rows of W.
        std::vector<float> QT(static_cast<size_t>(l) * static_cast<size_t>(D));

        const int32_t total_iters = std::max<int32_t>(1, n_power_iters);
        for (int32_t it = 0; it < total_iters; ++it) {
            for (int32_t j = 0; j < D; ++j) {
                for (int32_t c = 0; c < eff_l; ++c) {
                    QT[static_cast<size_t>(c) * D + j] = Q[static_cast<size_t>(j) * l + c];
                }
            }
            for (int32_t t = 0; t < n_threads; ++t) {
                std::fill(z_locals[static_cast<size_t>(t)].begin(), z_locals[static_cast<size_t>(t)].end(), 0.0);
            }

            pool.parallel_for(n_tiles, n_threads, [&](int32_t tid, int32_t t_start, int32_t t_end) {
                std::vector<float> row_raw(static_cast<size_t>(D));
                std::vector<float> row_buf(static_cast<size_t>(D));
                std::vector<float> y_row(static_cast<size_t>(eff_l));
                double * z_acc = z_locals[static_cast<size_t>(tid)].data();

                for (int32_t tile = t_start; tile < t_end; ++tile) {
                    const int32_t r0 = tile * kRowTile;
                    const int32_t r1 = std::min<int32_t>(M, r0 + kRowTile);
                    for (int32_t row = r0; row < r1; ++row) {
                        const float rw = row_sqrt.empty() ? 1.0f : row_sqrt[static_cast<size_t>(row)];
                        if (rw == 0.0f) {
                            continue;
                        }
                        W.load_row_f32(row, row_raw.data());
                        transform_row_col_weights(row_raw.data(), row_buf.data(), D, col_sqrt, chol_L);
                        if (!row_sqrt.empty()) {
                            for (int32_t j = 0; j < D; ++j) {
                                row_buf[static_cast<size_t>(j)] *= rw;
                            }
                        }

                        // y_row = row_buf @ Q  (length eff_l)
                        int32_t c = 0;
                        for (; c + 3 < eff_l; c += 4) {
                            dot4_f32_f32(
                                    QT.data() + static_cast<size_t>(c + 0) * D,
                                    QT.data() + static_cast<size_t>(c + 1) * D,
                                    QT.data() + static_cast<size_t>(c + 2) * D,
                                    QT.data() + static_cast<size_t>(c + 3) * D,
                                    row_buf.data(), D,
                                    y_row[static_cast<size_t>(c + 0)],
                                    y_row[static_cast<size_t>(c + 1)],
                                    y_row[static_cast<size_t>(c + 2)],
                                    y_row[static_cast<size_t>(c + 3)]);
                        }
                        for (; c < eff_l; ++c) {
                            y_row[static_cast<size_t>(c)] =
                                    dot_f32_f32(QT.data() + static_cast<size_t>(c) * D, row_buf.data(), D);
                        }

                        // z_acc[j, c] += row_buf[j] * y_row[c]
                        for (int32_t j = 0; j < D; ++j) {
                            const double wj = static_cast<double>(row_buf[static_cast<size_t>(j)]);
                            double * zdst   = z_acc + static_cast<size_t>(j) * l;
                            for (int32_t col = 0; col < eff_l; ++col) {
                                zdst[col] += wj * static_cast<double>(y_row[static_cast<size_t>(col)]);
                            }
                        }
                    }
                }
            });

            std::fill(Q.begin(), Q.end(), 0.0f);
            for (int32_t t = 0; t < n_threads; ++t) {
                const double * zt = z_locals[static_cast<size_t>(t)].data();
                for (size_t idx = 0; idx < Q.size(); ++idx) {
                    Q[idx] += static_cast<float>(zt[idx]);
                }
            }
            eff_l = orthonormalize_columns(Q, D, eff_l);
            if (eff_l == 0) {
                return nullptr;
            }
        }
    }

    // Step 2: Form symmetric PSD Gram matrix G = (W_tilde * Q)^T * (W_tilde * Q) of shape [eff_l, eff_l] in double.
    std::vector<float> QT(static_cast<size_t>(eff_l) * static_cast<size_t>(D));
    for (int32_t j = 0; j < D; ++j) {
        for (int32_t c = 0; c < eff_l; ++c) {
            QT[static_cast<size_t>(c) * D + j] = Q[static_cast<size_t>(j) * l + c];
        }
    }

    const int32_t n_tiles = (M + kRowTile - 1) / kRowTile;
    std::vector<std::vector<double>> g_locals(static_cast<size_t>(n_threads));
    for (int32_t t = 0; t < n_threads; ++t) {
        g_locals[static_cast<size_t>(t)].assign(static_cast<size_t>(eff_l) * static_cast<size_t>(eff_l), 0.0);
    }

    pool.parallel_for(n_tiles, n_threads, [&](int32_t tid, int32_t t_start, int32_t t_end) {
        std::vector<float> row_raw(static_cast<size_t>(D));
        std::vector<float> row_buf(static_cast<size_t>(D));
        std::vector<float> y_row(static_cast<size_t>(eff_l));
        double * g_acc = g_locals[static_cast<size_t>(tid)].data();

        for (int32_t tile = t_start; tile < t_end; ++tile) {
            const int32_t r0 = tile * kRowTile;
            const int32_t r1 = std::min<int32_t>(M, r0 + kRowTile);
            for (int32_t row = r0; row < r1; ++row) {
                const float rw = row_sqrt.empty() ? 1.0f : row_sqrt[static_cast<size_t>(row)];
                if (rw == 0.0f) {
                    continue;
                }
                W.load_row_f32(row, row_raw.data());
                transform_row_col_weights(row_raw.data(), row_buf.data(), D, col_sqrt, chol_L);
                if (!row_sqrt.empty()) {
                    for (int32_t j = 0; j < D; ++j) {
                        row_buf[static_cast<size_t>(j)] *= rw;
                    }
                }

                if (l == D && eff_l == D) {
                    std::memcpy(y_row.data(), row_buf.data(), static_cast<size_t>(D) * sizeof(float));
                } else {
                    int32_t c = 0;
                    for (; c + 3 < eff_l; c += 4) {
                        dot4_f32_f32(
                                QT.data() + static_cast<size_t>(c + 0) * D,
                                QT.data() + static_cast<size_t>(c + 1) * D,
                                QT.data() + static_cast<size_t>(c + 2) * D,
                                QT.data() + static_cast<size_t>(c + 3) * D,
                                row_buf.data(), D,
                                y_row[static_cast<size_t>(c + 0)],
                                y_row[static_cast<size_t>(c + 1)],
                                y_row[static_cast<size_t>(c + 2)],
                                y_row[static_cast<size_t>(c + 3)]);
                    }
                    for (; c < eff_l; ++c) {
                        y_row[static_cast<size_t>(c)] =
                                dot_f32_f32(QT.data() + static_cast<size_t>(c) * D, row_buf.data(), D);
                    }
                }

                // Upper triangle of symmetric Gram accumulation.
                for (int32_t a = 0; a < eff_l; ++a) {
                    const double ya = static_cast<double>(y_row[static_cast<size_t>(a)]);
                    double * ga     = g_acc + static_cast<size_t>(a) * eff_l;
                    for (int32_t b = a; b < eff_l; ++b) {
                        ga[b] += ya * static_cast<double>(y_row[static_cast<size_t>(b)]);
                    }
                }
            }
        }
    });

    std::vector<double> G(static_cast<size_t>(eff_l) * static_cast<size_t>(eff_l), 0.0);
    for (int32_t t = 0; t < n_threads; ++t) {
        const double * gt = g_locals[static_cast<size_t>(t)].data();
        for (int32_t a = 0; a < eff_l; ++a) {
            for (int32_t b = a; b < eff_l; ++b) {
                G[static_cast<size_t>(a) * eff_l + b] += gt[static_cast<size_t>(a) * eff_l + b];
            }
        }
    }
    for (int32_t a = 0; a < eff_l; ++a) {
        for (int32_t b = 0; b < a; ++b) {
            G[static_cast<size_t>(a) * eff_l + b] = G[static_cast<size_t>(b) * eff_l + a];
        }
    }

    // Step 3: Eigendecomposition of G [eff_l, eff_l] -> top-r Ritz right singular vectors.
    std::vector<double> evals;
    symmetric_eigen_tred2_tql2(eff_l, G, evals);

    std::vector<int32_t> order(static_cast<size_t>(eff_l));
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
        return evals[static_cast<size_t>(a)] > evals[static_cast<size_t>(b)];
    });

    const int32_t final_r = std::min<int32_t>(r, eff_l);
    std::vector<float> singular_vals(static_cast<size_t>(final_r));
    for (int32_t k = 0; k < final_r; ++k) {
        const double ev = evals[static_cast<size_t>(order[static_cast<size_t>(k)])];
        singular_vals[static_cast<size_t>(k)] = static_cast<float>(ev > 0.0 ? std::sqrt(ev) : 0.0);
    }

    // Qhat [final_r, D] = (Q * E_r)^T  (orthonormal rows in whitened space).
    std::vector<float> Qhat(static_cast<size_t>(final_r) * static_cast<size_t>(D), 0.0f);
    for (int32_t k = 0; k < final_r; ++k) {
        const int32_t eig_col = order[static_cast<size_t>(k)];
        float * qrow = Qhat.data() + static_cast<size_t>(k) * D;
        if (l == D && eff_l == D) {
            for (int32_t j = 0; j < D; ++j) {
                qrow[j] = static_cast<float>(G[static_cast<size_t>(j) * eff_l + eig_col]);
            }
        } else {
            for (int32_t j = 0; j < D; ++j) {
                double acc = 0.0;
                const float * qj = Q.data() + static_cast<size_t>(j) * l;
                for (int32_t c = 0; c < eff_l; ++c) {
                    acc += static_cast<double>(qj[c]) * G[static_cast<size_t>(c) * eff_l + eig_col];
                }
                qrow[j] = static_cast<float>(acc);
            }
        }
    }

    // Step 4: Recover U [final_r, D] = Qhat * L^{-1} and projection matrix P [final_r, D] = Qhat * L^T
    // such that for every vocab row v: V[v, k] = dot(W[v], P[k]) = (W * L * Qhat^T)[v, k],
    // and V @ U = (W * L * Qhat^T) * (Qhat * L^{-1}) = W * L * Qhat^T * Qhat * L^{-1}.
    std::vector<float> U_f32(static_cast<size_t>(final_r) * static_cast<size_t>(D));
    std::vector<float> P_f32(static_cast<size_t>(final_r) * static_cast<size_t>(D));

    if (!chol_L.empty()) {
        solve_right_lower_triangular(Qhat, chol_L, final_r, D, U_f32);
        // P[k, j] = sum_{m=0}^j Qhat[k, m] * L[j, m]  (since L is lower triangular)
        for (int32_t k = 0; k < final_r; ++k) {
            const float * qk = Qhat.data() + static_cast<size_t>(k) * D;
            float       * pk = P_f32.data() + static_cast<size_t>(k) * D;
            for (int32_t j = 0; j < D; ++j) {
                const float * lj = chol_L.data() + static_cast<size_t>(j) * D;
                double sum = 0.0;
                for (int32_t m = 0; m <= j; ++m) {
                    sum += static_cast<double>(qk[m]) * static_cast<double>(lj[m]);
                }
                pk[j] = static_cast<float>(sum);
            }
        }
    } else if (!col_sqrt.empty()) {
        for (int32_t k = 0; k < final_r; ++k) {
            const float * qk = Qhat.data() + static_cast<size_t>(k) * D;
            float       * uk = U_f32.data() + static_cast<size_t>(k) * D;
            float       * pk = P_f32.data() + static_cast<size_t>(k) * D;
            for (int32_t j = 0; j < D; ++j) {
                const float cs = col_sqrt[static_cast<size_t>(j)];
                uk[j] = qk[j] / cs;
                pk[j] = qk[j] * cs;
            }
        }
    } else {
        U_f32 = Qhat;
        P_f32 = Qhat;
    }

    // Balance singular-value scale across U and V for F16 / Q8_0 dynamic range conditioning:
    // U[k, :] *= scale[k], V[:, k] /= scale[k]  (exact identity V*U unchanged).
    std::vector<float> inv_col_scale(static_cast<size_t>(final_r), 1.0f);
    if (params.balance_scales) {
        const double s_floor = (final_r > 0 && singular_vals[0] > 0.0f)
                ? std::max(1e-6, static_cast<double>(singular_vals[0]) * 1e-4)
                : 1e-6;
        for (int32_t k = 0; k < final_r; ++k) {
            const double sk = std::max(static_cast<double>(singular_vals[static_cast<size_t>(k)]), s_floor);
            const float  sc = static_cast<float>(std::sqrt(sk));
            inv_col_scale[static_cast<size_t>(k)] = 1.0f / sc;
            float * uk = U_f32.data() + static_cast<size_t>(k) * D;
            for (int32_t j = 0; j < D; ++j) {
                uk[j] *= sc;
            }
        }
    }

    // Step 5: Allocate head, pack U, and project+pack V = W * P^T * diag(inv_col_scale) in parallel.
    std::unique_ptr<llama_lowrank_head> head(new llama_lowrank_head());
    head->n_vocab         = M;
    head->d_model         = D;
    head->rank            = final_r;
    head->u_dtype         = u_dtype;
    head->v_dtype         = v_dtype;
    head->balanced_scale  = params.balance_scales;
    head->singular_values = std::move(singular_vals);

    if (u_dtype == LLAMA_LOWRANK_F32) {
        head->u_f32 = std::move(U_f32);
    } else {
        head->u_data.resize(compute_u_bytes(final_r, D, u_dtype));
        uint16_t * dst = reinterpret_cast<uint16_t *>(head->u_data.data());
        for (size_t i = 0; i < U_f32.size(); ++i) {
            dst[i] = f32_to_f16(U_f32[i]);
        }
    }

    if (v_dtype == LLAMA_LOWRANK_F32) {
        head->v_f32.resize(static_cast<size_t>(M) * static_cast<size_t>(final_r));
    } else {
        head->v_data.resize(compute_v_bytes(M, final_r, v_dtype));
    }
    const int32_t q8_nb = (final_r + kQ8BlockSize - 1) / kQ8BlockSize;

    // Pre-apply inv_col_scale to P_f32 rows so each row projection directly yields balanced V[v, :].
    for (int32_t k = 0; k < final_r; ++k) {
        const float isc = inv_col_scale[static_cast<size_t>(k)];
        if (isc != 1.0f) {
            float * pk = P_f32.data() + static_cast<size_t>(k) * D;
            for (int32_t j = 0; j < D; ++j) {
                pk[j] *= isc;
            }
        }
    }

    pool.parallel_for(n_tiles, n_threads, [&](int32_t, int32_t t_start, int32_t t_end) {
        std::vector<float> row_w(static_cast<size_t>(D));
        std::vector<float> v_row(static_cast<size_t>(final_r));

        for (int32_t tile = t_start; tile < t_end; ++tile) {
            const int32_t r0 = tile * kRowTile;
            const int32_t r1 = std::min<int32_t>(M, r0 + kRowTile);
            for (int32_t row = r0; row < r1; ++row) {
                W.load_row_f32(row, row_w.data());

                int32_t k = 0;
                for (; k + 3 < final_r; k += 4) {
                    dot4_f32_f32(
                            P_f32.data() + static_cast<size_t>(k + 0) * D,
                            P_f32.data() + static_cast<size_t>(k + 1) * D,
                            P_f32.data() + static_cast<size_t>(k + 2) * D,
                            P_f32.data() + static_cast<size_t>(k + 3) * D,
                            row_w.data(), D,
                            v_row[static_cast<size_t>(k + 0)],
                            v_row[static_cast<size_t>(k + 1)],
                            v_row[static_cast<size_t>(k + 2)],
                            v_row[static_cast<size_t>(k + 3)]);
                }
                for (; k < final_r; ++k) {
                    v_row[static_cast<size_t>(k)] =
                            dot_f32_f32(P_f32.data() + static_cast<size_t>(k) * D, row_w.data(), D);
                }

                if (v_dtype == LLAMA_LOWRANK_F32) {
                    float * dst = head->v_f32.data() + static_cast<size_t>(row) * final_r;
                    std::memcpy(dst, v_row.data(), static_cast<size_t>(final_r) * sizeof(float));
                } else if (v_dtype == LLAMA_LOWRANK_F16) {
                    uint16_t * dst = reinterpret_cast<uint16_t *>(head->v_data.data()) + static_cast<size_t>(row) * final_r;
                    for (int32_t j = 0; j < final_r; ++j) {
                        dst[j] = f32_to_f16(v_row[static_cast<size_t>(j)]);
                    }
                } else {
                    q8_0_block * dst = reinterpret_cast<q8_0_block *>(head->v_data.data()) + static_cast<size_t>(row) * q8_nb;
                    quantize_row_q8_0(v_row.data(), final_r, dst);
                }
            }
        }
    });

    return head.release();
}

void project_u_step(
        const llama_lowrank_head * head,
        const float                   * hidden,
        int32_t                         n_tokens,
        int32_t                         r_padded,
        std::vector<float>            & h_r) {
    const int32_t r = head->rank;
    const int32_t D = head->d_model;
    h_r.assign(static_cast<size_t>(n_tokens) * static_cast<size_t>(r_padded), 0.0f);

    for (int32_t t = 0; t < n_tokens; ++t) {
        const float * x   = hidden + static_cast<size_t>(t) * D;
        float       * out = h_r.data() + static_cast<size_t>(t) * r_padded;
        if (head->u_dtype == LLAMA_LOWRANK_F32) {
            const float * U = head->u_f32.data();
            int32_t k = 0;
            for (; k + 3 < r; k += 4) {
                dot4_f32_f32(
                        U + static_cast<size_t>(k + 0) * D,
                        U + static_cast<size_t>(k + 1) * D,
                        U + static_cast<size_t>(k + 2) * D,
                        U + static_cast<size_t>(k + 3) * D,
                        x, D, out[k + 0], out[k + 1], out[k + 2], out[k + 3]);
            }
            for (; k < r; ++k) {
                out[k] = dot_f32_f32(U + static_cast<size_t>(k) * D, x, D);
            }
        } else {
            const uint16_t * U = reinterpret_cast<const uint16_t *>(head->u_data.data());
            int32_t k = 0;
            for (; k + 3 < r; k += 4) {
                dot4_f16_f32(
                        U + static_cast<size_t>(k + 0) * D,
                        U + static_cast<size_t>(k + 1) * D,
                        U + static_cast<size_t>(k + 2) * D,
                        U + static_cast<size_t>(k + 3) * D,
                        x, D, out[k + 0], out[k + 1], out[k + 2], out[k + 3]);
            }
            for (; k < r; ++k) {
                out[k] = dot_f16_f32(U + static_cast<size_t>(k) * D, x, D);
            }
        }
    }
}

void project_v_range(
        const llama_lowrank_head * head,
        const float                   * h_r_tok,
        int32_t                         v_start,
        int32_t                         v_end,
        float                         * out_slice) {
    const int32_t r = head->rank;
    if (head->v_dtype == LLAMA_LOWRANK_F32) {
        const float * V = head->v_f32.data();
        int32_t v = v_start;
        for (; v + 3 < v_end; v += 4) {
            const int32_t o = v - v_start;
            dot4_f32_f32(
                    V + static_cast<size_t>(v + 0) * r,
                    V + static_cast<size_t>(v + 1) * r,
                    V + static_cast<size_t>(v + 2) * r,
                    V + static_cast<size_t>(v + 3) * r,
                    h_r_tok, r,
                    out_slice[o + 0], out_slice[o + 1], out_slice[o + 2], out_slice[o + 3]);
        }
        for (; v < v_end; ++v) {
            out_slice[v - v_start] = dot_f32_f32(V + static_cast<size_t>(v) * r, h_r_tok, r);
        }
    } else if (head->v_dtype == LLAMA_LOWRANK_F16) {
        const uint16_t * V = reinterpret_cast<const uint16_t *>(head->v_data.data());
        int32_t v = v_start;
        for (; v + 3 < v_end; v += 4) {
            const int32_t o = v - v_start;
            dot4_f16_f32(
                    V + static_cast<size_t>(v + 0) * r,
                    V + static_cast<size_t>(v + 1) * r,
                    V + static_cast<size_t>(v + 2) * r,
                    V + static_cast<size_t>(v + 3) * r,
                    h_r_tok, r,
                    out_slice[o + 0], out_slice[o + 1], out_slice[o + 2], out_slice[o + 3]);
        }
        for (; v < v_end; ++v) {
            out_slice[v - v_start] = dot_f16_f32(V + static_cast<size_t>(v) * r, h_r_tok, r);
        }
    } else {
        const int32_t      nb = (r + kQ8BlockSize - 1) / kQ8BlockSize;
        const q8_0_block * V  = reinterpret_cast<const q8_0_block *>(head->v_data.data());
        int32_t v = v_start;
        for (; v + 3 < v_end; v += 4) {
            const int32_t o = v - v_start;
            dot4_q8_0_f32(
                    V + static_cast<size_t>(v + 0) * nb,
                    V + static_cast<size_t>(v + 1) * nb,
                    V + static_cast<size_t>(v + 2) * nb,
                    V + static_cast<size_t>(v + 3) * nb,
                    h_r_tok, nb,
                    out_slice[o + 0], out_slice[o + 1], out_slice[o + 2], out_slice[o + 3]);
        }
        for (; v < v_end; ++v) {
            out_slice[v - v_start] = dot_q8_0_f32(V + static_cast<size_t>(v) * nb, h_r_tok, nb);
        }
    }
}

} // namespace

extern "C" {

struct llama_lowrank_fit_params llama_lowrank_fit_params_default(int32_t rank) {
    llama_lowrank_fit_params p{};
    p.rank           = rank > 0 ? rank : 512;
    p.oversample     = 16;
    p.n_power_iters  = 2;
    p.n_threads      = 0;
    p.seed           = 0x5A1A4A4D45520001ULL;
    p.u_dtype        = LLAMA_LOWRANK_F32;
    p.v_dtype        = LLAMA_LOWRANK_Q8_0;
    p.balance_scales = true;
    p.cov_damping    = 1e-4f;
    p.row_weights    = nullptr;
    p.col_weights    = nullptr;
    p.hidden_cov     = nullptr;
    return p;
}

struct llama_lowrank_head * llama_lowrank_head_fit_f32(
        const float                                * W,
        int32_t                                      n_vocab,
        int32_t                                      d_model,
        const struct llama_lowrank_fit_params * params) {
    if (W == nullptr || n_vocab <= 0 || d_model <= 0) {
        return nullptr;
    }
    const llama_lowrank_fit_params p =
            params != nullptr ? *params : llama_lowrank_fit_params_default(512);
    dense_weight_view view;
    view.w_f32   = W;
    view.n_vocab = n_vocab;
    view.d_model = d_model;
    return fit_lowrank_impl(view, p);
}

struct llama_lowrank_head * llama_lowrank_head_fit_f16(
        const uint16_t                             * W_f16,
        int32_t                                      n_vocab,
        int32_t                                      d_model,
        const struct llama_lowrank_fit_params * params) {
    if (W_f16 == nullptr || n_vocab <= 0 || d_model <= 0) {
        return nullptr;
    }
    const llama_lowrank_fit_params p =
            params != nullptr ? *params : llama_lowrank_fit_params_default(512);
    dense_weight_view view;
    view.w_f16   = W_f16;
    view.n_vocab = n_vocab;
    view.d_model = d_model;
    return fit_lowrank_impl(view, p);
}

void llama_lowrank_head_free(struct llama_lowrank_head * head) {
    delete head;
}

struct llama_lowrank_head_info llama_lowrank_head_get_info(
        const struct llama_lowrank_head * head) {
    llama_lowrank_head_info info{};
    if (head == nullptr) {
        return info;
    }
    info.n_vocab            = head->n_vocab;
    info.d_model            = head->d_model;
    info.rank               = head->rank;
    info.u_dtype            = head->u_dtype;
    info.v_dtype            = head->v_dtype;
    info.u_bytes            = head->u_raw_bytes();
    info.v_bytes            = head->v_raw_bytes();
    info.total_weight_bytes = info.u_bytes + info.v_bytes;
    info.dense_f16_bytes    = static_cast<uint64_t>(head->n_vocab) * static_cast<uint64_t>(head->d_model) * 2ULL;
    info.dense_f32_bytes    = static_cast<uint64_t>(head->n_vocab) * static_cast<uint64_t>(head->d_model) * 4ULL;

    const double dense_flops   = 2.0 * static_cast<double>(head->n_vocab) * static_cast<double>(head->d_model);
    const double lowrank_flops = 2.0 * static_cast<double>(head->rank) *
            (static_cast<double>(head->d_model) + static_cast<double>(head->n_vocab));
    info.flop_reduction = dense_flops > 0.0 ? (1.0 - lowrank_flops / dense_flops) : 0.0;
    info.bandwidth_reduction_vs_f16 = info.dense_f16_bytes > 0
            ? (1.0 - static_cast<double>(info.total_weight_bytes) / static_cast<double>(info.dense_f16_bytes))
            : 0.0;
    return info;
}

const float * llama_lowrank_head_singular_values(const struct llama_lowrank_head * head) {
    if (head == nullptr || head->singular_values.empty()) {
        return nullptr;
    }
    return head->singular_values.data();
}

const void * llama_lowrank_head_u_data(const struct llama_lowrank_head * head, size_t * out_bytes) {
    const size_t nbytes = (head != nullptr) ? head->u_raw_bytes() : 0;
    if (out_bytes) {
        *out_bytes = nbytes;
    }
    if (head == nullptr || nbytes == 0) {
        return nullptr;
    }
    return head->u_raw_ptr();
}

const void * llama_lowrank_head_v_data(const struct llama_lowrank_head * head, size_t * out_bytes) {
    const size_t nbytes = (head != nullptr) ? head->v_raw_bytes() : 0;
    if (out_bytes) {
        *out_bytes = nbytes;
    }
    if (head == nullptr || nbytes == 0) {
        return nullptr;
    }
    return head->v_raw_ptr();
}

bool llama_lowrank_head_forward_f32(
        const struct llama_lowrank_head * head,
        const float                          * hidden,
        int32_t                                n_tokens,
        float                                * out_logits,
        int32_t                                n_threads) {
    if (head == nullptr || hidden == nullptr || out_logits == nullptr || n_tokens <= 0) {
        return false;
    }
    const int32_t M        = head->n_vocab;
    const int32_t r_padded = ((head->rank + kQ8BlockSize - 1) / kQ8BlockSize) * kQ8BlockSize;

    std::vector<float> h_r;
    project_u_step(head, hidden, n_tokens, r_padded, h_r);

    const int32_t block_rows = 256;
    const int32_t n_blocks   = (M + block_rows - 1) / block_rows;
    auto & pool = simple_thread_pool::instance();
    const int32_t eff_threads = (n_threads == 1 || static_cast<int64_t>(M) * n_tokens < 4096) ? 1 : n_threads;

    pool.parallel_for(n_blocks, eff_threads, [&](int32_t, int32_t b_start, int32_t b_end) {
        const int32_t v0 = b_start * block_rows;
        const int32_t v1 = std::min<int32_t>(M, b_end * block_rows);
        for (int32_t t = 0; t < n_tokens; ++t) {
            project_v_range(
                    head,
                    h_r.data() + static_cast<size_t>(t) * r_padded,
                    v0,
                    v1,
                    out_logits + static_cast<size_t>(t) * M + v0);
        }
    });

    return true;
}

bool llama_lowrank_head_topk_f32(
        const struct llama_lowrank_head * head,
        const float                          * hidden,
        int32_t                                n_tokens,
        int32_t                                top_k,
        int32_t                              * out_ids,
        float                                * out_vals,
        float                                * out_logits_opt,
        int32_t                                n_threads) {
    if (head == nullptr || hidden == nullptr || out_ids == nullptr || n_tokens <= 0 ||
        top_k <= 0 || top_k > head->n_vocab) {
        return false;
    }

    const int32_t M        = head->n_vocab;
    const int32_t r_padded = ((head->rank + kQ8BlockSize - 1) / kQ8BlockSize) * kQ8BlockSize;

    std::vector<float> h_r;
    project_u_step(head, hidden, n_tokens, r_padded, h_r);

    auto & pool = simple_thread_pool::instance();
    const int32_t eff_threads = (n_threads == 1 || static_cast<int64_t>(M) * n_tokens < 4096)
            ? 1
            : (n_threads <= 0 ? pool.default_threads() : std::min<int32_t>(n_threads, pool.default_threads()));

    const int32_t n_chunks = std::min<int32_t>(eff_threads, std::max<int32_t>(1, M / 256));

    struct cand {
        int32_t id;
        float   val;
    };

    std::vector<std::vector<cand>> partial(static_cast<size_t>(n_chunks) * static_cast<size_t>(n_tokens));
    for (auto & vec : partial) {
        vec.reserve(static_cast<size_t>(top_k));
    }

    pool.parallel_for(n_chunks, eff_threads, [&](int32_t, int32_t c_start, int32_t c_end) {
        float tile_logits[kRowTile];
        for (int32_t chunk = c_start; chunk < c_end; ++chunk) {
            const int32_t v_begin = static_cast<int32_t>((static_cast<int64_t>(M) * chunk) / n_chunks);
            const int32_t v_end   = static_cast<int32_t>((static_cast<int64_t>(M) * (chunk + 1)) / n_chunks);

            for (int32_t t = 0; t < n_tokens; ++t) {
                const float * h_tok = h_r.data() + static_cast<size_t>(t) * r_padded;
                auto & heap = partial[static_cast<size_t>(chunk) * n_tokens + t];

                if (top_k == 1) {
                    int32_t best_id  = v_begin;
                    float   best_val = -std::numeric_limits<float>::infinity();
                    for (int32_t v0 = v_begin; v0 < v_end; v0 += kRowTile) {
                        const int32_t v1  = std::min<int32_t>(v_end, v0 + kRowTile);
                        const int32_t len = v1 - v0;
                        float * dst_slice = (out_logits_opt != nullptr)
                                ? (out_logits_opt + static_cast<size_t>(t) * M + v0)
                                : tile_logits;

                        project_v_range(head, h_tok, v0, v1, dst_slice);

                        for (int32_t j = 0; j < len; ++j) {
                            const float val = dst_slice[j];
                            if (val > best_val) {
                                best_val = val;
                                best_id  = v0 + j;
                            }
                        }
                    }
                    heap.push_back({ best_id, best_val });
                } else {
                    int32_t min_idx = 0;
                    float   min_val = std::numeric_limits<float>::infinity();

                    for (int32_t v0 = v_begin; v0 < v_end; v0 += kRowTile) {
                        const int32_t v1  = std::min<int32_t>(v_end, v0 + kRowTile);
                        const int32_t len = v1 - v0;
                        float * dst_slice = (out_logits_opt != nullptr)
                                ? (out_logits_opt + static_cast<size_t>(t) * M + v0)
                                : tile_logits;

                        project_v_range(head, h_tok, v0, v1, dst_slice);

                        for (int32_t j = 0; j < len; ++j) {
                            const float val = dst_slice[j];
                            if (static_cast<int32_t>(heap.size()) < top_k) {
                                heap.push_back({ v0 + j, val });
                                if (val < min_val) {
                                    min_val = val;
                                    min_idx = static_cast<int32_t>(heap.size()) - 1;
                                }
                            } else if (val > min_val) {
                                heap[static_cast<size_t>(min_idx)] = { v0 + j, val };
                                min_val = heap[0].val;
                                min_idx = 0;
                                for (int32_t u = 1; u < top_k; ++u) {
                                    if (heap[static_cast<size_t>(u)].val < min_val) {
                                        min_val = heap[static_cast<size_t>(u)].val;
                                        min_idx = u;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    });

    // Merge per-chunk top-k lists.
    std::vector<cand> merged;
    merged.reserve(static_cast<size_t>(n_chunks) * static_cast<size_t>(top_k));
    for (int32_t t = 0; t < n_tokens; ++t) {
        merged.clear();
        for (int32_t chunk = 0; chunk < n_chunks; ++chunk) {
            const auto & p = partial[static_cast<size_t>(chunk) * n_tokens + t];
            merged.insert(merged.end(), p.begin(), p.end());
        }
        const int32_t k_eff = std::min<int32_t>(top_k, static_cast<int32_t>(merged.size()));
        if (k_eff <= 0) {
            return false;
        }
        std::partial_sort(
                merged.begin(),
                merged.begin() + k_eff,
                merged.end(),
                [](const cand & a, const cand & b) {
                    if (a.val != b.val) {
                        return a.val > b.val;
                    }
                    return a.id < b.id;
                });
        for (int32_t k = 0; k < k_eff; ++k) {
            out_ids[static_cast<size_t>(t) * top_k + k] = merged[static_cast<size_t>(k)].id;
            if (out_vals != nullptr) {
                out_vals[static_cast<size_t>(t) * top_k + k] = merged[static_cast<size_t>(k)].val;
            }
        }
    }

    return true;
}

bool llama_lowrank_head_save(
        const struct llama_lowrank_head * head,
        const char                           * path) {
    if (head == nullptr || path == nullptr || path[0] == '\0') {
        return false;
    }

    slrh_file_header hdr{};
    hdr.magic   = kFileMagic;
    hdr.version = kFileVersion;
    hdr.n_vocab = head->n_vocab;
    hdr.d_model = head->d_model;
    hdr.rank    = head->rank;
    hdr.u_dtype = static_cast<uint32_t>(head->u_dtype);
    hdr.v_dtype = static_cast<uint32_t>(head->v_dtype);
    hdr.flags   = (!head->singular_values.empty() ? kFlagHasSingular : 0u) |
                  (head->balanced_scale ? kFlagBalancedScales : 0u);
    hdr.u_bytes = static_cast<uint64_t>(head->u_raw_bytes());
    hdr.v_bytes = static_cast<uint64_t>(head->v_raw_bytes());

    uint64_t hash = fnv1a_init();
    if (!head->singular_values.empty()) {
        hash = fnv1a_update(hash, head->singular_values.data(), head->singular_values.size() * sizeof(float));
    }
    hash = fnv1a_update(hash, head->u_raw_ptr(), head->u_raw_bytes());
    hash = fnv1a_update(hash, head->v_raw_ptr(), head->v_raw_bytes());
    hdr.checksum_fnv1a = hash;

    FILE * fp = std::fopen(path, "wb");
    if (fp == nullptr) {
        return false;
    }

    bool ok = (std::fwrite(&hdr, sizeof(hdr), 1, fp) == 1);
    if (ok && !head->singular_values.empty()) {
        ok = (std::fwrite(head->singular_values.data(), sizeof(float), head->singular_values.size(), fp) ==
              head->singular_values.size());
    }
    if (ok && head->u_raw_bytes() > 0) {
        ok = (std::fwrite(head->u_raw_ptr(), 1, head->u_raw_bytes(), fp) == head->u_raw_bytes());
    }
    if (ok && head->v_raw_bytes() > 0) {
        ok = (std::fwrite(head->v_raw_ptr(), 1, head->v_raw_bytes(), fp) == head->v_raw_bytes());
    }
    if (std::fclose(fp) != 0) {
        ok = false;
    }
    return ok;
}

struct llama_lowrank_head * llama_lowrank_head_load(const char * path) {
    if (path == nullptr || path[0] == '\0') {
        return nullptr;
    }
    FILE * fp = std::fopen(path, "rb");
    if (fp == nullptr) {
        return nullptr;
    }

    slrh_file_header hdr{};
    if (std::fread(&hdr, sizeof(hdr), 1, fp) != 1) {
        std::fclose(fp);
        return nullptr;
    }

    if (hdr.magic != kFileMagic || hdr.version != kFileVersion ||
        hdr.n_vocab <= 0 || hdr.d_model <= 0 || hdr.rank <= 0 ||
        hdr.rank > hdr.n_vocab || hdr.rank > hdr.d_model) {
        std::fclose(fp);
        return nullptr;
    }
    if ((hdr.u_dtype != LLAMA_LOWRANK_F32 && hdr.u_dtype != LLAMA_LOWRANK_F16) ||
        (hdr.v_dtype != LLAMA_LOWRANK_F32 && hdr.v_dtype != LLAMA_LOWRANK_F16 &&
         hdr.v_dtype != LLAMA_LOWRANK_Q8_0)) {
        std::fclose(fp);
        return nullptr;
    }

    const auto u_dt = static_cast<llama_lowrank_dtype>(hdr.u_dtype);
    const auto v_dt = static_cast<llama_lowrank_dtype>(hdr.v_dtype);
    const size_t expected_u = compute_u_bytes(hdr.rank, hdr.d_model, u_dt);
    const size_t expected_v = compute_v_bytes(hdr.n_vocab, hdr.rank, v_dt);
    if (hdr.u_bytes != expected_u || hdr.v_bytes != expected_v) {
        std::fclose(fp);
        return nullptr;
    }

    std::unique_ptr<llama_lowrank_head> head(new llama_lowrank_head());
    head->n_vocab        = hdr.n_vocab;
    head->d_model        = hdr.d_model;
    head->rank           = hdr.rank;
    head->u_dtype        = u_dt;
    head->v_dtype        = v_dt;
    head->balanced_scale = (hdr.flags & kFlagBalancedScales) != 0;

    bool ok = true;
    if ((hdr.flags & kFlagHasSingular) != 0) {
        head->singular_values.resize(static_cast<size_t>(hdr.rank));
        ok = (std::fread(head->singular_values.data(), sizeof(float), head->singular_values.size(), fp) ==
              head->singular_values.size());
    }
    if (ok) {
        if (u_dt == LLAMA_LOWRANK_F32) {
            head->u_f32.resize(expected_u / sizeof(float));
            ok = (std::fread(head->u_f32.data(), sizeof(float), head->u_f32.size(), fp) == head->u_f32.size());
        } else {
            head->u_data.resize(expected_u);
            ok = (std::fread(head->u_data.data(), 1, expected_u, fp) == expected_u);
        }
    }
    if (ok) {
        if (v_dt == LLAMA_LOWRANK_F32) {
            head->v_f32.resize(expected_v / sizeof(float));
            ok = (std::fread(head->v_f32.data(), sizeof(float), head->v_f32.size(), fp) == head->v_f32.size());
        } else {
            head->v_data.resize(expected_v);
            ok = (std::fread(head->v_data.data(), 1, expected_v, fp) == expected_v);
        }
    }
    std::fclose(fp);
    if (!ok) {
        return nullptr;
    }

    uint64_t hash = fnv1a_init();
    if (!head->singular_values.empty()) {
        hash = fnv1a_update(hash, head->singular_values.data(), head->singular_values.size() * sizeof(float));
    }
    hash = fnv1a_update(hash, head->u_raw_ptr(), head->u_raw_bytes());
    hash = fnv1a_update(hash, head->v_raw_ptr(), head->v_raw_bytes());
    if (hash != hdr.checksum_fnv1a) {
        return nullptr;
    }

    return head.release();
}

const char * llama_lowrank_dtype_name(enum llama_lowrank_dtype dtype) {
    switch (dtype) {
        case LLAMA_LOWRANK_F32:  return "F32";
        case LLAMA_LOWRANK_F16:  return "F16";
        case LLAMA_LOWRANK_Q8_0: return "Q8_0";
        default:                      return "UNKNOWN";
    }
}

} // extern "C"
