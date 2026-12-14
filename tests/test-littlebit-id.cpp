// LittleBit expert op tests: GGML_OP_LITTLEBIT_MUL_MAT_ID (docs/littlebit/format.md, "Expert stacks").
//
//   dst[:, s, t] = LittleBit_e(x[:, s % n_x, t]),  e = ids[s, t]
//
// where expert e has its own factors U_e, V_e, h_e, g_e, l_e stored as the e-th slice of 3D tensors.
// The reference below rebuilds every expert's dense matrix in F64 from the raw sign bits (its own bit
// unpacking, no code shared with the op or the packer) and applies it to the right activation.
//
// Backends: the CPU always; with env LB_TEST_BACKEND=<name> (e.g. CUDA0) also that device, against the same
// reference (the CUDA path accumulates in F32, so the tolerance is relative to the max output).
//
// Controls (each must be able to FAIL, otherwise the comparison proves nothing):
//   - the reference with two experts' ids swapped must differ from the op by far more than the tolerance
//   - one flipped sign bit of one expert must be seen
//   - supports_op rejects wrong types and a wrong expert count
//
// CUDA runs every shape twice, GGML_CUDA_LITTLEBIT_ID=mv (the fused mat-vec kernels) and =group (the sorted per-expert tensor-core
// GEMM path used for prefill), so the grouped path is exercised at every size, not only above its batch threshold. The routing
// patterns cover what a real router produces: spread over all experts, a hot subset (the other experts empty), one expert for
// every pair, and an expert repeated inside one token's list.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

static constexpr double REL_TOL = 1e-4;
// The grouped CUDA path rounds x*g and (acc*l) to F16 between its two GEMMs (unit roundoff 4.9e-4), so it is held to 1e-3 of the max
// output instead; measured worst case 2.8e-4. The controls below always use the strict REL_TOL scale (a wrong expert is O(1)).
static constexpr double REL_TOL_F16 = 1e-3;
static bool f16_path = false;
static constexpr double SCRATCH_LIMIT_MB = 4.0;   // tile path: scratch the op may keep in the pool (the old unpack-to-F16 path needed 19 MB / 16 MB here)
static int failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        failures++;
    }
}

static float round_f16(float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); }

struct id_shape {
    int64_t d_out, d_in, r, n_exp, n_used, n_x, n_tok;
    bool random_padding; // leave the padding bits past rank r random: the op must ignore them
    int  pattern = 0;    // 0 distinct experts per token, 1 only the first 2*n_used experts (rest empty), 2 the same list for every token, 3 slot 1 repeats slot 0
};

struct expert_data {
    std::vector<uint8_t> u, v;         // [E][d_out][rb], [E][d_in][rb]
    std::vector<float> h, g, l;        // F16-rounded values, [E][d_out], [E][d_in], [E][r]
};

static expert_data make_experts(const id_shape & s, std::mt19937 & rng) {
    const int64_t rb = (s.r + 7) / 8;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);
    expert_data d;
    d.u.resize(s.n_exp * s.d_out * rb);
    d.v.resize(s.n_exp * s.d_in * rb);
    for (auto & b : d.u) b = (uint8_t) byte_dist(rng);
    for (auto & b : d.v) b = (uint8_t) byte_dist(rng);
    if (s.r % 8 != 0 && !s.random_padding) {
        const uint8_t mask = (uint8_t) ((1u << (s.r % 8)) - 1u);
        for (int64_t i = 0; i < s.n_exp * s.d_out; i++) d.u[i * rb + rb - 1] &= mask;
        for (int64_t i = 0; i < s.n_exp * s.d_in;  i++) d.v[i * rb + rb - 1] &= mask;
    }
    d.h.resize(s.n_exp * s.d_out); d.g.resize(s.n_exp * s.d_in); d.l.resize(s.n_exp * s.r);
    for (auto & x : d.h) x = round_f16(val(rng));
    for (auto & x : d.g) x = round_f16(val(rng));
    for (auto & x : d.l) x = round_f16(val(rng));
    return d;
}

// y[k] = h[k] sum_j U[k][j] l[j] sum_i V[i][j] g[i] x[i], in F64, for expert e
static void ref_expert(const id_shape & s, const expert_data & d, int64_t e, const float * x, double * y) {
    const int64_t rb = (s.r + 7) / 8;
    auto sgn = [&](const std::vector<uint8_t> & b, int64_t base_rows, int64_t row, int64_t j) {
        return ((b[((size_t) base_rows + row) * rb + j / 8] >> (j % 8)) & 1) ? 1.0 : -1.0;
    };
    std::vector<double> a(s.r, 0.0);
    for (int64_t j = 0; j < s.r; j++) {
        double acc = 0.0;
        for (int64_t i = 0; i < s.d_in; i++) {
            acc += sgn(d.v, e * s.d_in, i, j) * (double) d.g[e * s.d_in + i] * (double) x[i];
        }
        a[j] = acc * (double) d.l[e * s.r + j];
    }
    for (int64_t k = 0; k < s.d_out; k++) {
        double acc = 0.0;
        for (int64_t j = 0; j < s.r; j++) acc += sgn(d.u, e * s.d_out, k, j) * a[j];
        y[k] = acc * (double) d.h[e * s.d_out + k];
    }
}

struct case_out {
    std::vector<float> y;  // [n_tok][n_used][d_out]
    bool ok = false;
};

static case_out run_on(ggml_backend_t backend, const id_shape & s, const expert_data & d,
                       const std::vector<float> & x, const std::vector<int32_t> & ids) {
    const int64_t rb = (s.r + 7) / 8;
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * u  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, s.d_out, s.n_exp);
    ggml_tensor * v  = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, s.d_in, s.n_exp);
    ggml_tensor * ht = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.d_out, s.n_exp);
    ggml_tensor * gt = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.d_in, s.n_exp);
    ggml_tensor * lt = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.r, s.n_exp);
    ggml_tensor * xt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.d_in, s.n_x, s.n_tok);
    ggml_tensor * it = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_used, s.n_tok);
    ggml_tensor * y  = ggml_littlebit_mul_mat_id(ctx, u, xt, v, ht, gt, lt, it);

    case_out out;
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return out; }
    auto f16 = [](const std::vector<float> & f) {
        std::vector<ggml_fp16_t> o(f.size());
        for (size_t i = 0; i < f.size(); i++) o[i] = ggml_fp32_to_fp16(f[i]);
        return o;
    };
    const auto h16 = f16(d.h), g16 = f16(d.g), l16 = f16(d.l);
    ggml_backend_tensor_set(u, d.u.data(), 0, d.u.size());
    ggml_backend_tensor_set(v, d.v.data(), 0, d.v.size());
    ggml_backend_tensor_set(ht, h16.data(), 0, h16.size() * 2);
    ggml_backend_tensor_set(gt, g16.data(), 0, g16.size() * 2);
    ggml_backend_tensor_set(lt, l16.data(), 0, l16.size() * 2);
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(it, ids.data(), 0, ids.size() * sizeof(int32_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    out.ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    out.y.resize((size_t) s.n_tok * s.n_used * s.d_out);
    ggml_backend_tensor_get(y, out.y.data(), 0, out.y.size() * sizeof(float));
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return out;
}

static double max_abs_diff(const std::vector<float> & a, const std::vector<double> & b, double * ref_max) {
    double e = 0.0, m = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        e = std::fmax(e, std::fabs((double) a[i] - b[i]));
        m = std::fmax(m, std::fabs(b[i]));
    }
    *ref_max = m;
    return e;
}

static bool run_case(ggml_backend_t backend, const char * bname, const id_shape & s, std::mt19937 & rng) {
    expert_data d = make_experts(s, rng);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);
    std::vector<float> x((size_t) s.d_in * s.n_x * s.n_tok);
    for (auto & v : x) v = val(rng);
    // ids: distinct experts inside one token's list (like a top-k router), repeats across tokens
    std::vector<int32_t> ids((size_t) s.n_used * s.n_tok);
    for (int64_t t = 0; t < s.n_tok; t++) {
        const int64_t pool = s.pattern == 1 ? std::min<int64_t>(s.n_exp, 2 * s.n_used) : s.n_exp;
        std::vector<int32_t> perm(pool);
        for (int64_t e = 0; e < pool; e++) perm[e] = (int32_t) e;
        std::shuffle(perm.begin(), perm.end(), rng);
        for (int64_t k = 0; k < s.n_used; k++) ids[t * s.n_used + k] = s.pattern == 2 && t > 0 ? ids[k] : perm[k];
        if (s.pattern == 3 && s.n_used >= 2) ids[t * s.n_used + 1] = ids[t * s.n_used];
    }

    auto reference = [&](const std::vector<int32_t> & use_ids, const expert_data & dd) {
        std::vector<double> ref((size_t) s.n_tok * s.n_used * s.d_out);
        for (int64_t t = 0; t < s.n_tok; t++) {
            for (int64_t k = 0; k < s.n_used; k++) {
                const float * xr = &x[((size_t) t * s.n_x + (k % s.n_x)) * s.d_in];
                ref_expert(s, dd, use_ids[t * s.n_used + k], xr, &ref[((size_t) t * s.n_used + k) * s.d_out]);
            }
        }
        return ref;
    };
    const std::vector<double> ref = reference(ids, d);
    const case_out got = run_on(backend, s, d, x, ids);
    double ref_max = 0.0;
    const double err = got.ok ? max_abs_diff(got.y, ref, &ref_max) : 1e30;
    const double tol = REL_TOL * std::fmax(ref_max, 1.0);
    const double cmp_tol = f16_path ? REL_TOL_F16 * std::fmax(ref_max, 1.0) : tol;
    bool ok = got.ok && err <= cmp_tol;

    // control 1: the reference with the ids of two slots swapped must be far from the op output
    std::vector<int32_t> swapped = ids;
    bool swap_possible = false;
    if (s.n_used >= 2) {
        for (int64_t t = 0; t < s.n_tok; t++) {
            if (swapped[t * s.n_used] != swapped[t * s.n_used + 1]) { swap_possible = true; }
            std::swap(swapped[t * s.n_used], swapped[t * s.n_used + 1]);
        }
    }
    if (swap_possible) {
        double rm = 0.0;
        const double e_swap = max_abs_diff(got.y, reference(swapped, d), &rm);
        if (!(e_swap > 100 * tol)) { std::fprintf(stderr, "FAIL: control (swapped ids) error %.3g not above 100 x tol %.3g\n", e_swap, tol); ok = false; }
    }
    // control 2: one flipped sign bit of the first used expert's U, row 0, rank 0, must be seen
    {
        expert_data dd = d;
        const int64_t rb = (s.r + 7) / 8;
        dd.u[(size_t) ids[0] * s.d_out * rb] ^= 1;
        double rm = 0.0;
        const double e_flip = max_abs_diff(got.y, reference(ids, dd), &rm);
        if (!(e_flip > 10 * tol)) { std::fprintf(stderr, "FAIL: control (flipped bit) error %.3g not above 10 x tol %.3g\n", e_flip, tol); ok = false; }
    }

    std::printf("%s %s pat=%d d_out=%lld d_in=%lld r=%lld E=%lld used=%lld n_x=%lld tokens=%lld pad=%d max_err=%.3g tol=%.3g\n",
            ok ? "ok  " : "FAIL", bname, s.pattern, (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n_exp,
            (long long) s.n_used, (long long) s.n_x, (long long) s.n_tok, (int) s.random_padding, err, cmp_tol);
    return ok;
}

// supports_op accepts the documented layout and rejects wrong types and a wrong expert count
static void check_supports_op(ggml_backend_t backend, const char * bname) {
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    auto make = [&](ggml_type ut, int64_t e_u, ggml_type ht_, ggml_type ids_t, int64_t n_x) {
        ggml_tensor * u = ggml_new_tensor_3d(ctx, ut, 2, 7, e_u);
        ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 13, n_x, 3);
        ggml_tensor * v = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, 2, 13, 4);
        ggml_tensor * h = ggml_new_tensor_2d(ctx, ht_, 7, 4);
        ggml_tensor * g = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 13, 4);
        ggml_tensor * l = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 9, 4);
        ggml_tensor * ids = ggml_new_tensor_2d(ctx, ids_t, 2, 3);
        ggml_tensor * y = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 7, 2, 3);
        y->op = GGML_OP_LITTLEBIT_MUL_MAT_ID;
        y->src[0] = u; y->src[1] = x; y->src[2] = v; y->src[3] = h; y->src[4] = g; y->src[5] = l; y->src[6] = ids;
        return y;
    };
    std::string n(bname);
    check(ggml_backend_supports_op(backend, make(GGML_TYPE_I8, 4, GGML_TYPE_F16, GGML_TYPE_I32, 1)), (n + ": supports the documented layout").c_str());
    check(ggml_backend_supports_op(backend, make(GGML_TYPE_I8, 4, GGML_TYPE_F16, GGML_TYPE_I32, 2)), (n + ": supports n_x == n_used").c_str());
    check(!ggml_backend_supports_op(backend, make(GGML_TYPE_F16, 4, GGML_TYPE_F16, GGML_TYPE_I32, 1)), (n + ": rejects F16 signs").c_str());
    check(!ggml_backend_supports_op(backend, make(GGML_TYPE_I8, 4, GGML_TYPE_F32, GGML_TYPE_I32, 1)), (n + ": rejects F32 row scale").c_str());
    check(!ggml_backend_supports_op(backend, make(GGML_TYPE_I8, 3, GGML_TYPE_F16, GGML_TYPE_I32, 1)), (n + ": rejects expert count mismatch").c_str());
    check(!ggml_backend_supports_op(backend, make(GGML_TYPE_I8, 4, GGML_TYPE_F16, GGML_TYPE_I64, 1)), (n + ": rejects non-I32 ids").c_str());
    check(!ggml_backend_supports_op(backend, make(GGML_TYPE_I8, 4, GGML_TYPE_F16, GGML_TYPE_I32, 3)), (n + ": rejects n_x not dividing n_used").c_str());
    ggml_free(ctx);
}


// The tile path reads the packed signs straight into shared-memory tiles: no F16 copy of the weights may be materialised.
// Measured as the device memory the backend's pool keeps after one call on a fresh backend, with the tensors' own buffer
// released (granitemoe gate shape at the grouped threshold, 1536 pairs: the unpack-to-F16 path kept 19 MB; and a 4096 x 4096
// plain linear at n = 32: 16 MB).
static double pool_mb(ggml_backend_dev_t dev, bool id_op, const char * mode) {
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    setenv(id_op ? "GGML_CUDA_LITTLEBIT_ID" : "GGML_CUDA_LITTLEBIT", mode, 1);
    std::mt19937 rng(5);
    size_t free0 = 0, free1 = 0, total = 0;
    ggml_backend_dev_memory(dev, &free0, &total);
    bool ok = true;
    if (id_op) {
        id_shape s = { 512, 1024, 153, 32, 8, 1, 192, true, 0 };
        expert_data d = make_experts(s, rng);
        std::vector<float> x((size_t) s.d_in * s.n_x * s.n_tok, 0.5f);
        std::vector<int32_t> ids((size_t) s.n_used * s.n_tok);
        for (int64_t t = 0; t < s.n_tok; t++) for (int k = 0; k < 8; k++) ids[t * 8 + k] = (int32_t) ((t + k * 4) % 32);
        ok = run_on(be, s, d, x, ids).ok;
    } else {
        const int64_t dd = 4096, r = 1006, rb = (r + 7) / 8, n = 32;
        ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
        ggml_context * ctx = ggml_init(params);
        ggml_tensor * u = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, dd);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, dd);
        ggml_tensor * h = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, dd);
        ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, dd);
        ggml_tensor * l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, r);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dd, n);
        ggml_tensor * y = ggml_littlebit_mul_mat(ctx, u, x, v, h, g, l);
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        std::vector<uint8_t> bits(ggml_nbytes(u), 0x5a);
        ggml_backend_tensor_set(u, bits.data(), 0, bits.size());
        ggml_backend_tensor_set(v, bits.data(), 0, bits.size());
        std::vector<ggml_fp16_t> sc(dd, ggml_fp32_to_fp16(0.01f));
        ggml_backend_tensor_set(h, sc.data(), 0, ggml_nbytes(h));
        ggml_backend_tensor_set(g, sc.data(), 0, ggml_nbytes(g));
        ggml_backend_tensor_set(l, sc.data(), 0, ggml_nbytes(l));
        std::vector<float> xs((size_t) dd * n, 0.25f);
        ggml_backend_tensor_set(x, xs.data(), 0, ggml_nbytes(x));
        ggml_cgraph * gf = ggml_new_graph(ctx);
        ggml_build_forward_expand(gf, y);
        ok = ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS;
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_dev_memory(dev, &free1, &total);
    unsetenv(id_op ? "GGML_CUDA_LITTLEBIT_ID" : "GGML_CUDA_LITTLEBIT");
    ggml_backend_free(be);
    return ok ? ((double) free0 - (double) free1) / (1024.0 * 1024.0) : 1e9;
}

static bool scratch_footprint(ggml_backend_dev_t dev) {
    bool ok = true;
    for (int id_op = 0; id_op < 2; id_op++) {
        // context start-up (cuBLAS workspace, handles) is a fixed cost of the first call: subtract the mat-vec run of the same op,
        // which keeps only a few KB of scratch, so the difference is what the tile / unpack path adds
        const double base = pool_mb(dev, id_op != 0, "mv");
        const double mb = pool_mb(dev, id_op != 0, "tile") - base;
        std::printf("%s tile scratch (%s): pool grew %.2f MB over the mat-vec run (limit %.1f)\n", mb <= SCRATCH_LIMIT_MB ? "ok  " : "FAIL", id_op ? "ID" : "plain", mb, SCRATCH_LIMIT_MB);
        ok = ok && mb <= SCRATCH_LIMIT_MB;
    }
    return ok;
}

static bool run_shared_basis_case(ggml_backend_t backend, const char * bname, int64_t n_x, std::mt19937 & rng) {
    // Verifies the BitsMoE/MoE-SVD shared-basis graph (build_littlebit_mm_id):
    //   y = LB_id(x, ids) + alpha[ids] * LB_shared(x)
    const id_shape s = { 24, 32, 8, 6, 3, n_x, 5, false, 0 };
    const id_shape sh_s = { 24, 32, 8, 1, 1, 1, 1, false, 0 };
    expert_data d = make_experts(s, rng);
    expert_data ds = make_experts(sh_s, rng);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);
    std::vector<float> x((size_t) s.d_in * s.n_x * s.n_tok);
    for (auto & v : x) v = val(rng);
    std::vector<float> alpha((size_t) s.n_exp);
    for (auto & a : alpha) a = val(rng);
    std::vector<int32_t> ids((size_t) s.n_used * s.n_tok);
    for (int64_t t = 0; t < s.n_tok; ++t) {
        for (int64_t k = 0; k < s.n_used; ++k) ids[t * s.n_used + k] = (int32_t) ((t + k * 2) % s.n_exp);
    }

    std::vector<double> ref((size_t) s.n_tok * s.n_used * s.d_out, 0.0);
    std::vector<double> tmp_sh((size_t) s.d_out, 0.0);
    for (int64_t t = 0; t < s.n_tok; ++t) {
        for (int64_t k = 0; k < s.n_used; ++k) {
            const float * xr = &x[((size_t) t * s.n_x + (k % s.n_x)) * s.d_in];
            const int32_t e = ids[t * s.n_used + k];
            double * out_r = &ref[((size_t) t * s.n_used + k) * s.d_out];
            ref_expert(s, d, e, xr, out_r);
            ref_expert(sh_s, ds, 0, xr, tmp_sh.data());
            for (int64_t o = 0; o < s.d_out; ++o) out_r[o] += (double) alpha[e] * tmp_sh[o];
        }
    }

    ggml_init_params gp = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    const int64_t rb = (s.r + 7) / 8;
    ggml_tensor * tu = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, s.d_out, s.n_exp);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, s.d_in, s.n_exp);
    ggml_tensor * th = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.d_out, s.n_exp);
    ggml_tensor * tg = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.d_in, s.n_exp);
    ggml_tensor * tl = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.r, s.n_exp);
    ggml_tensor * su = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, s.d_out);
    ggml_tensor * sv = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, s.d_in);
    ggml_tensor * sh = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.d_out);
    ggml_tensor * sg = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.d_in);
    ggml_tensor * sl = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.r);
    ggml_tensor * sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.n_exp);
    ggml_tensor * tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.d_in, s.n_x, s.n_tok);
    ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_used, s.n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    auto set_f16 = [&](ggml_tensor * t, const std::vector<float> & f) {
        std::vector<ggml_fp16_t> h16(f.size());
        ggml_fp32_to_fp16_row(f.data(), h16.data(), (int64_t) f.size());
        ggml_backend_tensor_set(t, h16.data(), 0, h16.size() * sizeof(ggml_fp16_t));
    };
    ggml_backend_tensor_set(tu, d.u.data(), 0, d.u.size());
    ggml_backend_tensor_set(tv, d.v.data(), 0, d.v.size());
    set_f16(th, d.h);
    set_f16(tg, d.g);
    set_f16(tl, d.l);
    ggml_backend_tensor_set(su, ds.u.data(), 0, ds.u.size());
    ggml_backend_tensor_set(sv, ds.v.data(), 0, ds.v.size());
    set_f16(sh, ds.h);
    set_f16(sg, ds.g);
    set_f16(sl, ds.l);
    ggml_backend_tensor_set(sa, alpha.data(), 0, alpha.size() * 4);
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * 4);
    ggml_backend_tensor_set(ti, ids.data(), 0, ids.size() * 4);

    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * y = ggml_littlebit_mul_mat_id(gctx, tu, tx, tv, th, tg, tl, ti);
    ggml_tensor * cur_2d = ggml_reshape_2d(gctx, tx, s.d_in, s.n_x * s.n_tok);
    ggml_tensor * y_sh = ggml_littlebit_mul_mat(gctx, su, cur_2d, sv, sh, sg, sl);
    y_sh = ggml_reshape_3d(gctx, y_sh, s.d_out, s.n_x, s.n_tok);
    if (s.n_x != s.n_used) {
        y_sh = ggml_repeat(gctx, y_sh, y);
    }
    ggml_tensor * a2d = ggml_reshape_2d(gctx, sa, 1, s.n_exp);
    ggml_tensor * iflat = ggml_reshape_1d(gctx, ti, s.n_used * s.n_tok);
    ggml_tensor * asel = ggml_reshape_3d(gctx, ggml_get_rows(gctx, a2d, iflat), 1, s.n_used, s.n_tok);
    y = ggml_add(gctx, y, ggml_mul(gctx, y_sh, asel));

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, y);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = ggml_gallocr_alloc_graph(ga, gf) && ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> got((size_t) s.n_tok * s.n_used * s.d_out);
    if (ok) ggml_backend_tensor_get(y, got.data(), 0, got.size() * 4);
    double ref_max = 0.0;
    const double err = ok ? max_abs_diff(got, ref, &ref_max) : 1e30;
    const double tol = (f16_path ? REL_TOL_F16 : REL_TOL) * std::fmax(ref_max, 1.0);
    ok = ok && err <= tol;
    std::printf("%s %s shared_basis n_x=%lld max_err=%.3g tol=%.3g\n",
            ok ? "ok  " : "FAIL", bname, (long long) n_x, err, tol);
    ggml_gallocr_free(ga);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool run_submoe_clustered_shared_case(ggml_backend_t backend, const char * bname, int64_t n_x, std::mt19937 & rng) {
    // Verifies Sub-MoE K-cluster shared-basis graph (build_littlebit_mm_id):
    //   y = LB_id(x, ids) + alpha[ids] * LB_shared_id(x, group_ids[ids])
    const int64_t n_groups = 3;
    const id_shape s = { 24, 32, 8, 9, 3, n_x, 5, false, 0 };
    const id_shape sh_s = { 24, 32, 8, n_groups, 3, n_x, 5, false, 0 };
    expert_data d = make_experts(s, rng);
    expert_data ds = make_experts(sh_s, rng);
    std::uniform_real_distribution<float> val(-1.0f, 1.0f);
    std::vector<float> x((size_t) s.d_in * s.n_x * s.n_tok);
    for (auto & v : x) v = val(rng);
    std::vector<float> alpha((size_t) s.n_exp);
    for (auto & a : alpha) a = val(rng);
    std::vector<int32_t> group_ids((size_t) s.n_exp);
    for (int64_t e = 0; e < s.n_exp; ++e) group_ids[(size_t) e] = (int32_t) (e % n_groups);
    std::vector<int32_t> ids((size_t) s.n_used * s.n_tok);
    for (int64_t t = 0; t < s.n_tok; ++t) {
        for (int64_t k = 0; k < s.n_used; ++k) ids[t * s.n_used + k] = (int32_t) ((t + k * 2) % s.n_exp);
    }

    std::vector<double> ref((size_t) s.n_tok * s.n_used * s.d_out, 0.0);
    std::vector<double> tmp_sh((size_t) s.d_out, 0.0);
    for (int64_t t = 0; t < s.n_tok; ++t) {
        for (int64_t k = 0; k < s.n_used; ++k) {
            const float * xr = &x[((size_t) t * s.n_x + (k % s.n_x)) * s.d_in];
            const int32_t e = ids[t * s.n_used + k];
            const int32_t g = group_ids[(size_t) e];
            double * out_r = &ref[((size_t) t * s.n_used + k) * s.d_out];
            ref_expert(s, d, e, xr, out_r);
            ref_expert(sh_s, ds, g, xr, tmp_sh.data());
            for (int64_t o = 0; o < s.d_out; ++o) out_r[o] += (double) alpha[(size_t) e] * tmp_sh[(size_t) o];
        }
    }

    ggml_init_params gp = { 32 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(gp);
    const int64_t rb = (s.r + 7) / 8;
    ggml_tensor * tu = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, s.d_out, s.n_exp);
    ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, s.d_in, s.n_exp);
    ggml_tensor * th = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.d_out, s.n_exp);
    ggml_tensor * tg = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.d_in, s.n_exp);
    ggml_tensor * tl = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.r, s.n_exp);
    ggml_tensor * su = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, s.d_out, n_groups);
    ggml_tensor * sv = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, rb, s.d_in, n_groups);
    ggml_tensor * sh = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.d_out, n_groups);
    ggml_tensor * sg = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.d_in, n_groups);
    ggml_tensor * sl = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, s.r, n_groups);
    ggml_tensor * sa = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, s.n_exp);
    ggml_tensor * gid_map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, s.n_exp);
    ggml_tensor * tx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, s.d_in, s.n_x, s.n_tok);
    ggml_tensor * ti = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, s.n_used, s.n_tok);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    auto set_f16 = [&](ggml_tensor * t, const std::vector<float> & f) {
        std::vector<ggml_fp16_t> h16(f.size());
        ggml_fp32_to_fp16_row(f.data(), h16.data(), (int64_t) f.size());
        ggml_backend_tensor_set(t, h16.data(), 0, h16.size() * sizeof(ggml_fp16_t));
    };
    ggml_backend_tensor_set(tu, d.u.data(), 0, d.u.size());
    ggml_backend_tensor_set(tv, d.v.data(), 0, d.v.size());
    set_f16(th, d.h); set_f16(tg, d.g); set_f16(tl, d.l);
    ggml_backend_tensor_set(su, ds.u.data(), 0, ds.u.size());
    ggml_backend_tensor_set(sv, ds.v.data(), 0, ds.v.size());
    set_f16(sh, ds.h); set_f16(sg, ds.g); set_f16(sl, ds.l);
    ggml_backend_tensor_set(sa, alpha.data(), 0, alpha.size() * 4);
    ggml_backend_tensor_set(gid_map, group_ids.data(), 0, group_ids.size() * 4);
    ggml_backend_tensor_set(tx, x.data(), 0, x.size() * 4);
    ggml_backend_tensor_set(ti, ids.data(), 0, ids.size() * 4);

    ggml_context * gctx = ggml_init(gp);
    ggml_tensor * y = ggml_littlebit_mul_mat_id(gctx, tu, tx, tv, th, tg, tl, ti);
    ggml_tensor * iflat = ggml_reshape_1d(gctx, ti, s.n_used * s.n_tok);
    ggml_tensor * gmap_2d = ggml_reshape_2d(gctx, gid_map, 1, s.n_exp);
    ggml_tensor * gids = ggml_reshape_2d(gctx, ggml_get_rows(gctx, gmap_2d, iflat), s.n_used, s.n_tok);
    ggml_tensor * y_sh = ggml_littlebit_mul_mat_id(gctx, su, tx, sv, sh, sg, sl, gids);
    ggml_tensor * a2d = ggml_reshape_2d(gctx, sa, 1, s.n_exp);
    ggml_tensor * asel = ggml_reshape_3d(gctx, ggml_get_rows(gctx, a2d, iflat), 1, s.n_used, s.n_tok);
    y = ggml_add(gctx, y, ggml_mul(gctx, y_sh, asel));

    ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, y);
    ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    bool ok = ggml_gallocr_alloc_graph(ga, gf) && ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    std::vector<float> got((size_t) s.n_tok * s.n_used * s.d_out);
    if (ok) ggml_backend_tensor_get(y, got.data(), 0, got.size() * 4);
    double ref_max = 0.0;
    const double err = ok ? max_abs_diff(got, ref, &ref_max) : 1e30;
    const double tol = (f16_path ? REL_TOL_F16 : REL_TOL) * std::fmax(ref_max, 1.0);
    ok = ok && err <= tol;
    std::printf("%s %s submoe_clustered_shared n_x=%lld max_err=%.3g tol=%.3g\n",
            ok ? "ok  " : "FAIL", bname, (long long) n_x, err, tol);
    ggml_gallocr_free(ga);
    ggml_free(gctx);
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ok;
}

static bool run_backend(ggml_backend_t backend, const char * bname, const char * cuda_mode = nullptr) {
    std::mt19937 rng(777);
    if (cuda_mode) setenv("GGML_CUDA_LITTLEBIT_ID", cuda_mode, 1);
    f16_path = cuda_mode && (std::string(cuda_mode) == "group" || std::string(cuda_mode) == "tile");
    const id_shape shapes[] = {
        // d_out d_in r  E  used n_x tok pad
        {  1,  1,  1, 1, 1, 1, 1, false },
        {  7, 13,  3, 4, 2, 1, 1, false },  // decode: one token, gate/up style (one activation shared by the slots)
        {  7, 13,  3, 4, 2, 2, 5, true  },  // down style: one activation per slot, random padding bits
        { 16, 24,  8, 5, 3, 1, 4, true  },
        {  5,  9, 17, 6, 2, 2, 7, true  },  // rank spans three bytes
        { 33, 65,  9, 8, 4, 1, 1, false },
        { 33, 65,  9, 8, 4, 4, 33, true },
        { 37, 71, 100, 7, 3, 1, 9, false }, // wider rank
        { 64, 96, 24, 32, 8, 1, 17, true }, // granite-like routing: 8 of 32 experts
        // prefill-sized batches and ragged routing (the grouped path): empty experts, one expert for every pair, a repeated expert
        { 40, 72, 20, 32, 4, 1, 97, true,  1 },
        { 40, 72, 20, 32, 4, 4, 61, false, 2 },
        { 40, 72, 20, 16, 3, 1, 50, true,  3 },
        { 33, 65,  9,  8, 2, 2, 40, true,  3 },
        { 512, 1024, 153, 32, 8, 1, 70, false, 0 },   // granitemoe gate / up
        { 1024, 512, 153, 32, 8, 8, 40, false, 1 },   // granitemoe down, 2 x 8 hot experts
        { 8, 16, 5, 32, 8, 1, 1, true,  2 },          // one token: 24 empty experts
    };
    bool all_ok = true;
    for (const auto & s : shapes) all_ok = run_case(backend, bname, s, rng) && all_ok;
    all_ok = run_shared_basis_case(backend, bname, 1, rng) && all_ok;
    all_ok = run_shared_basis_case(backend, bname, 3, rng) && all_ok;
    all_ok = run_submoe_clustered_shared_case(backend, bname, 1, rng) && all_ok;
    all_ok = run_submoe_clustered_shared_case(backend, bname, 3, rng) && all_ok;
    check_supports_op(backend, bname);
    if (cuda_mode) unsetenv("GGML_CUDA_LITTLEBIT_ID");
    f16_path = false;
    return all_ok;
}

int main() {
    bool all_ok = true;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    all_ok = run_backend(cpu, "CPU") && all_ok;
    ggml_backend_free(cpu);

    if (const char * name = std::getenv("LB_TEST_BACKEND")) {
        ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
        if (!dev) {
            std::fprintf(stderr, "FAIL: backend device %s not found\n", name);
            return 1;
        }
        ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
        if (std::string(name).rfind("CUDA", 0) == 0) {
            all_ok = run_backend(be, (std::string(name) + "/mv").c_str(), "mv") && all_ok;
            all_ok = run_backend(be, (std::string(name) + "/group").c_str(), "group") && all_ok;
            all_ok = run_backend(be, (std::string(name) + "/tile").c_str(), "tile") && all_ok;
            all_ok = scratch_footprint(dev) && all_ok;
        } else {
            all_ok = run_backend(be, name) && all_ok;
        }
        ggml_backend_free(be);
    }
    if (!all_ok || failures) {
        std::fprintf(stderr, "test-littlebit-id: FAILED (%d supports_op failures)\n", failures);
        return 1;
    }
    std::printf("test-littlebit-id: OK\n");
    return 0;
}
