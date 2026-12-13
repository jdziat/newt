// LittleBit op tests: GGML_OP_LITTLEBIT_MUL_MAT (CPU) against an independent F64 dense
// reconstruction W = diag(h) U_sign diag(l) V_sign^T diag(g), Y = X W^T.
//
// Format: docs/littlebit/format.md. Sign bit convention: bit (j % 8) of byte (j / 8) of row i
// is the sign of rank j, 1 = +1, 0 = -1. The reference below unpacks bits on its own, so it
// does not share code with the op or the packer under test.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <random>
#include <vector>

// Relative tolerance on the max-abs error. F32 accumulation over d_in <= 128 terms.
static constexpr double REL_TOL = 1e-4;

struct lb_shape {
    int64_t d_out;
    int64_t d_in;
    int64_t r;
    int64_t n;
};

static int failures = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        failures++;
    }
}

static float round_f16(float v) {
    return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
}

static bool run_case(const lb_shape & s, std::mt19937 & rng) {
    const int64_t rb = (s.r + 7) / 8;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> val_dist(-1.0f, 1.0f);

    // Packed sign bytes: u is [rb, d_out], v is [rb, d_in] (ggml ne0 = bytes per row).
    std::vector<uint8_t> u_bytes(rb * s.d_out), v_bytes(rb * s.d_in);
    for (auto & b : u_bytes) b = (uint8_t) byte_dist(rng);
    for (auto & b : v_bytes) b = (uint8_t) byte_dist(rng);
    // Mask the padding bits past rank r so the reference and the op see the same bits.
    if (s.r % 8 != 0) {
        const uint8_t mask = (uint8_t) ((1u << (s.r % 8)) - 1u);
        for (int64_t i = 0; i < s.d_out; i++) u_bytes[i * rb + rb - 1] &= mask;
        for (int64_t i = 0; i < s.d_in; i++)  v_bytes[i * rb + rb - 1] &= mask;
    }

    std::vector<float> h(s.d_out), g(s.d_in), l(s.r), x(s.d_in * s.n);
    for (auto & v : h) v = round_f16(val_dist(rng));
    for (auto & v : g) v = round_f16(val_dist(rng));
    for (auto & v : l) v = round_f16(val_dist(rng));
    for (auto & v : x) v = val_dist(rng);

    // Ground truth: materialise W in F64 from the bits, then Y[b][k] = sum_i x[b][i] W[k][i].
    auto sign_at = [](const std::vector<uint8_t> & bytes, int64_t rb_, int64_t row, int64_t j) {
        const uint8_t byte = bytes[row * rb_ + j / 8];
        return ((byte >> (j % 8)) & 1) ? 1.0 : -1.0;
    };
    std::vector<double> w((size_t) s.d_out * s.d_in, 0.0);
    for (int64_t k = 0; k < s.d_out; k++) {
        for (int64_t i = 0; i < s.d_in; i++) {
            double acc = 0.0;
            for (int64_t j = 0; j < s.r; j++) {
                acc += sign_at(u_bytes, rb, k, j) * (double) l[j] * sign_at(v_bytes, rb, i, j);
            }
            w[(size_t) k * s.d_in + i] = acc * (double) h[k] * (double) g[i];
        }
    }
    std::vector<double> ref((size_t) s.n * s.d_out, 0.0);
    double ref_max = 0.0;
    for (int64_t b = 0; b < s.n; b++) {
        for (int64_t k = 0; k < s.d_out; k++) {
            double acc = 0.0;
            for (int64_t i = 0; i < s.d_in; i++) {
                acc += (double) x[b * s.d_in + i] * w[(size_t) k * s.d_in + i];
            }
            ref[(size_t) b * s.d_out + k] = acc;
            ref_max = std::fmax(ref_max, std::fabs(acc));
        }
    }

    // Build the graph: u, x, v, h, g, l.
    ggml_init_params params = {
        /*.mem_size   =*/ 64 * 1024 * 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * u = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, s.d_out);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.d_in, s.n);
    ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, s.d_in);
    ggml_tensor * ht = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.d_out);
    ggml_tensor * gt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.d_in);
    ggml_tensor * lt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.r);
    ggml_tensor * y = ggml_littlebit_mul_mat(ctx, u, xt, v, ht, gt, lt);

    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "alloc");

    std::vector<ggml_fp16_t> h16(s.d_out), g16(s.d_in), l16(s.r);
    for (int64_t i = 0; i < s.d_out; i++) h16[i] = ggml_fp32_to_fp16(h[i]);
    for (int64_t i = 0; i < s.d_in;  i++) g16[i] = ggml_fp32_to_fp16(g[i]);
    for (int64_t i = 0; i < s.r;     i++) l16[i] = ggml_fp32_to_fp16(l[i]);
    ggml_backend_tensor_set(u, u_bytes.data(), 0, u_bytes.size());
    ggml_backend_tensor_set(v, v_bytes.data(), 0, v_bytes.size());
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(ht, h16.data(), 0, h16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(gt, g16.data(), 0, g16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(lt, l16.data(), 0, l16.size() * sizeof(ggml_fp16_t));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    check(st == GGML_STATUS_SUCCESS, "graph compute");

    std::vector<float> out((size_t) s.n * s.d_out);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    double max_err = 0.0;
    for (size_t i = 0; i < out.size(); i++) {
        max_err = std::fmax(max_err, std::fabs((double) out[i] - ref[i]));
    }
    const double tol = REL_TOL * std::fmax(ref_max, 1.0);
    const bool ok = max_err <= tol;
    std::printf("%s d_out=%lld d_in=%lld r=%lld n=%lld max_err=%.3g tol=%.3g\n",
            ok ? "ok  " : "FAIL", (long long) s.d_out, (long long) s.d_in,
            (long long) s.r, (long long) s.n, max_err, tol);

    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

// Activation rounding (W1Ax, ggml_littlebit_set_act_bits): the op against a naive float reference that applies the documented grid
// at the two points (t = x * g and a = (t V) * l), with its own half-to-even rounding. Same summation order, so the result is exact
// up to the last bit; token 1 of the batch is all zeros (its grid scale is 1 and the row stays 0).
// LB_TEST_BACKEND = CUDA0 (any ggml device name) runs the activation cases on that backend instead of the CPU. A node the device does not
// support makes the run fail (there is no scheduler here, so no CPU fallback can hide behind it): this is the R1b "no CPU fallback" check.
static ggml_backend_t make_test_backend(const ggml_tensor * node) {
    const char * name = std::getenv("LB_TEST_BACKEND");
    if (name == nullptr || name[0] == '\0') {
        return ggml_backend_cpu_init();
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(name);
    if (dev == nullptr) {
        std::fprintf(stderr, "FAIL: no backend %s\n", name);
        std::exit(2);
    }
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    static bool printed = false;
    if (!printed) {   // requested vs actual backend, read by the CI backend_regex
        std::printf("backend requested: %s\nbackend: %s\n", name, ggml_backend_name(be));
        printed = true;
    }
    check(ggml_backend_supports_op(be, node), "the device supports the integer-activation node (no CPU fallback)");
    return be;
}

static void set_test_threads(ggml_backend_t be, int n) {
    if (std::getenv("LB_TEST_BACKEND") == nullptr) {
        ggml_backend_cpu_set_n_threads(be, n);
    }
}

static float half_even(float v) {
    const float f = std::floor(v);
    const float d = v - f;
    if (d < 0.5f) return f;
    if (d > 0.5f) return f + 1.0f;
    return std::fmod(f, 2.0f) == 0.0f ? f : f + 1.0f;
}

static std::vector<float> grid_row(const std::vector<float> & row, int qmax) {
    float amax = 0.0f;
    for (float v : row) amax = std::fmax(amax, std::fabs(v));
    const float s = amax > 0.0f ? amax / (float) qmax : 1.0f;
    std::vector<float> out(row.size());
    for (size_t i = 0; i < row.size(); i++) {
        out[i] = std::fmin(std::fmax(half_even(row[i] / s), (float) -qmax), (float) qmax) * s;
    }
    return out;
}

static bool run_act_case(const lb_shape & s, int act_bits, std::mt19937 & rng) {
    const int64_t rb = (s.r + 7) / 8;
    const int qmax = (1 << (act_bits - 1)) - 1;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> val_dist(-1.0f, 1.0f);
    std::vector<uint8_t> u_bytes(rb * s.d_out), v_bytes(rb * s.d_in);
    for (auto & b : u_bytes) b = (uint8_t) byte_dist(rng);
    for (auto & b : v_bytes) b = (uint8_t) byte_dist(rng);
    if (s.r % 8 != 0) {
        const uint8_t mask = (uint8_t) ((1u << (s.r % 8)) - 1u);
        for (int64_t i = 0; i < s.d_out; i++) u_bytes[i * rb + rb - 1] &= mask;
        for (int64_t i = 0; i < s.d_in; i++)  v_bytes[i * rb + rb - 1] &= mask;
    }
    std::vector<float> h(s.d_out), g(s.d_in), l(s.r), x(s.d_in * s.n);
    for (auto & v : h) v = round_f16(val_dist(rng));
    for (auto & v : g) v = round_f16(val_dist(rng));
    for (auto & v : l) v = round_f16(val_dist(rng));
    for (auto & v : x) v = val_dist(rng);
    if (s.n > 1) {
        for (int64_t i = 0; i < s.d_in; i++) x[s.d_in + i] = 0.0f;   // token 1: zeros
    }
    auto bit = [&](const std::vector<uint8_t> & bytes, int64_t row, int64_t j) {
        return ((bytes[row * rb + j / 8] >> (j % 8)) & 1) ? 1.0f : -1.0f;
    };
    std::vector<float> ref((size_t) s.n * s.d_out);
    for (int64_t b = 0; b < s.n; b++) {
        std::vector<float> t(s.d_in);
        for (int64_t i = 0; i < s.d_in; i++) t[i] = x[b * s.d_in + i] * g[i];
        t = grid_row(t, qmax);
        std::vector<float> a(s.r);
        for (int64_t j = 0; j < s.r; j++) {
            float acc = 0.0f;
            for (int64_t i = 0; i < s.d_in; i++) acc += bit(v_bytes, i, j) * t[i];
            a[j] = acc * l[j];
        }
        a = grid_row(a, qmax);
        for (int64_t k = 0; k < s.d_out; k++) {
            float acc = 0.0f;
            for (int64_t j = 0; j < s.r; j++) acc += bit(u_bytes, k, j) * a[j];
            ref[b * s.d_out + k] = acc * h[k];
        }
    }

    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * u = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, s.d_out);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.d_in, s.n);
    ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, s.d_in);
    ggml_tensor * ht = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.d_out);
    ggml_tensor * gt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.d_in);
    ggml_tensor * lt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.r);
    ggml_tensor * y = ggml_littlebit_mul_mat(ctx, u, xt, v, ht, gt, lt);
    ggml_littlebit_set_act_bits(y, act_bits);
    check(ggml_littlebit_get_act_bits(y) == act_bits, "act bits round trip");
    ggml_backend_t backend = make_test_backend(y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "alloc");
    std::vector<ggml_fp16_t> h16(s.d_out), g16(s.d_in), l16(s.r);
    for (int64_t i = 0; i < s.d_out; i++) h16[i] = ggml_fp32_to_fp16(h[i]);
    for (int64_t i = 0; i < s.d_in;  i++) g16[i] = ggml_fp32_to_fp16(g[i]);
    for (int64_t i = 0; i < s.r;     i++) l16[i] = ggml_fp32_to_fp16(l[i]);
    ggml_backend_tensor_set(u, u_bytes.data(), 0, u_bytes.size());
    ggml_backend_tensor_set(v, v_bytes.data(), 0, v_bytes.size());
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(ht, h16.data(), 0, h16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(gt, g16.data(), 0, g16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(lt, l16.data(), 0, l16.size() * sizeof(ggml_fp16_t));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute");
    std::vector<float> out((size_t) s.n * s.d_out);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    double max_err = 0.0, ref_max = 0.0;
    for (size_t i = 0; i < out.size(); i++) {
        max_err = std::fmax(max_err, std::fabs((double) out[i] - (double) ref[i]));
        ref_max = std::fmax(ref_max, std::fabs((double) ref[i]));
    }
    bool zero_ok = true;
    if (s.n > 1) for (int64_t k = 0; k < s.d_out; k++) zero_ok = zero_ok && out[s.d_out + k] == 0.0f;
    const bool ok = max_err <= 1e-5 * std::fmax(ref_max, 1.0) && zero_ok;
    std::printf("%s act%d d_out=%lld d_in=%lld r=%lld n=%lld max_err=%.3g zero_token_ok=%d\n", ok ? "ok  " : "FAIL", act_bits,
            (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n, max_err, (int) zero_ok);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

// R1a: the integer kernel against an independent integer reference. The reference rounds t = x * g and a = (t V) * l to int8 codes with
// its own half-to-even rounding, accumulates +-code in int32 (exact) and rescales ((float) acc * s) * scale, the documented order, so the
// op must match it BIT FOR BIT (==), not within a tolerance. Input modes put the data at the extremes of the grid:
//   0 uniform, 1 one spike (every other code rounds to 0), 2 all equal (every code is +-qmax: the clamp edge), 3 huge (1e30), 4 tiny (1e-30),
//   5 tie values (v / s exactly k + 0.5: rounding must go to even).
static bool run_int_case(const lb_shape & s, int act_bits, int mode, std::mt19937 & rng) {
    const int64_t rb = (s.r + 7) / 8;
    const int qmax = (1 << (act_bits - 1)) - 1;
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> val_dist(-1.0f, 1.0f);
    std::vector<uint8_t> u_bytes(rb * s.d_out), v_bytes(rb * s.d_in);
    for (auto & b : u_bytes) b = (uint8_t) byte_dist(rng);
    for (auto & b : v_bytes) b = (uint8_t) byte_dist(rng);
    if (s.r % 8 != 0) {
        const uint8_t mask = (uint8_t) ((1u << (s.r % 8)) - 1u);
        for (int64_t i = 0; i < s.d_out; i++) u_bytes[i * rb + rb - 1] &= mask;
        for (int64_t i = 0; i < s.d_in; i++)  v_bytes[i * rb + rb - 1] &= mask;
    }
    std::vector<float> h(s.d_out), g(s.d_in, 1.0f), l(s.r), x(s.d_in * s.n);
    for (auto & v : h) v = round_f16(val_dist(rng));
    for (auto & v : l) v = round_f16(val_dist(rng));
    if (mode == 0 || mode == 1) for (auto & v : g) v = round_f16(val_dist(rng));
    for (int64_t b = 0; b < s.n; b++) {
        for (int64_t i = 0; i < s.d_in; i++) {
            float v = val_dist(rng);
            if (mode == 1) v = (i == (b % s.d_in)) ? 1000.0f : v * 1e-3f;
            if (mode == 2) v = (b % 2) ? -0.75f : 0.75f;
            if (mode == 3) v *= 1e30f;
            if (mode == 4) v *= 1e-30f;
            if (mode == 5) v = (float) (((i % (2 * qmax + 1)) - qmax)) + ((i % 2) ? 0.5f : -0.5f);   // grid scale is then 1 up to rounding of amax / qmax
            x[b * s.d_in + i] = v;
        }
        if (mode == 5) x[b * s.d_in] = (float) qmax;   // pins amax = qmax so s == 1 exactly and v / s == v
    }
    auto bit = [&](const std::vector<uint8_t> & bytes, int64_t row, int64_t j) { return ((bytes[row * rb + j / 8] >> (j % 8)) & 1) ? 1 : -1; };
    auto codes = [&](const std::vector<float> & row, float & scale) {
        float amax = 0.0f;
        for (float v : row) amax = std::fmax(amax, std::fabs(v));
        scale = amax > 0.0f ? amax / (float) qmax : 1.0f;
        std::vector<int32_t> q(row.size());
        for (size_t i = 0; i < row.size(); i++) {
            q[i] = (int32_t) std::fmin(std::fmax(half_even(row[i] / scale), (float) -qmax), (float) qmax);
        }
        return q;
    };
    std::vector<float> ref((size_t) s.n * s.d_out);
    std::vector<int64_t> acc1_sum((size_t) s.n, 0);
    for (int64_t b = 0; b < s.n; b++) {
        std::vector<float> t(s.d_in);
        for (int64_t i = 0; i < s.d_in; i++) t[i] = x[b * s.d_in + i] * g[i];
        float st = 0.0f;
        const std::vector<int32_t> qt = codes(t, st);
        std::vector<float> a(s.r);
        for (int64_t j = 0; j < s.r; j++) {
            int32_t acc = 0;
            for (int64_t i = 0; i < s.d_in; i++) acc += bit(v_bytes, i, j) * qt[i];
            acc1_sum[b] += acc;
            a[j] = ((float) acc * st) * l[j];
        }
        float sa = 0.0f;
        const std::vector<int32_t> qa = codes(a, sa);
        for (int64_t k = 0; k < s.d_out; k++) {
            int32_t acc = 0;
            for (int64_t j = 0; j < s.r; j++) acc += bit(u_bytes, k, j) * qa[j];
            ref[b * s.d_out + k] = ((float) acc * sa) * h[k];
        }
    }
    ggml_init_params params = { 64 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * u = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, s.d_out);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s.d_in, s.n);
    ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, s.d_in);
    ggml_tensor * ht = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.d_out);
    ggml_tensor * gt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.d_in);
    ggml_tensor * lt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, s.r);
    ggml_tensor * y = ggml_littlebit_mul_mat(ctx, u, xt, v, ht, gt, lt);
    ggml_littlebit_set_act_bits(y, act_bits);
    ggml_backend_t backend = make_test_backend(y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "alloc");
    std::vector<ggml_fp16_t> h16(s.d_out), g16(s.d_in), l16(s.r);
    for (int64_t i = 0; i < s.d_out; i++) h16[i] = ggml_fp32_to_fp16(h[i]);
    for (int64_t i = 0; i < s.d_in;  i++) g16[i] = ggml_fp32_to_fp16(g[i]);
    for (int64_t i = 0; i < s.r;     i++) l16[i] = ggml_fp32_to_fp16(l[i]);
    ggml_backend_tensor_set(u, u_bytes.data(), 0, u_bytes.size());
    ggml_backend_tensor_set(v, v_bytes.data(), 0, v_bytes.size());
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * sizeof(float));
    ggml_backend_tensor_set(ht, h16.data(), 0, h16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(gt, g16.data(), 0, g16.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(lt, l16.data(), 0, l16.size() * sizeof(ggml_fp16_t));
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    set_test_threads(backend, 3);   // the threaded barriers between the integer phases are part of what is tested
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute");
    std::vector<float> out((size_t) s.n * s.d_out);
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));
    size_t mism = 0;
    for (size_t i = 0; i < out.size(); i++) {
        uint32_t a = 0, c = 0;
        std::memcpy(&a, &out[i], 4);
        std::memcpy(&c, &ref[i], 4);
        mism += a != c;
    }
    const bool ok = mism == 0;
    std::printf("%s int act%d mode%d d_out=%lld d_in=%lld r=%lld n=%lld bit_mismatches=%zu\n", ok ? "ok  " : "FAIL", act_bits, mode,
            (long long) s.d_out, (long long) s.d_in, (long long) s.r, (long long) s.n, mism);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

// The overflow bound: max(d_in, 8 * rb) * qmax < 2^31. A8 at the largest shape of the fixtures (d_in 1.1M would be needed to overflow),
// and the edge itself (the helper must flip exactly at the bound).
static void check_overflow_bound() {
    check(ggml_littlebit_act_overflow_ok(2048 / 8, 8192, 8), "A8 at d_in 8192 fits");
    check(ggml_littlebit_act_overflow_ok(1, 1 << 24, 8), "A8 at d_in 2^24 fits (2^24 * 127 < 2^31)");
    check(!ggml_littlebit_act_overflow_ok(1, 1 << 25, 8), "A8 at d_in 2^25 overflows");
    check(!ggml_littlebit_act_overflow_ok(1 << 22, 8, 8), "A8 at rank 2^25 overflows");
    check(ggml_littlebit_act_overflow_ok(1, 16909320, 8), "A8 edge: 16909320 * 127 < 2^31");
    check(!ggml_littlebit_act_overflow_ok(1, 16909321, 8), "A8 edge + 1 overflows");
    check(ggml_littlebit_act_overflow_ok(1, 1 << 30, 16), "A16 has no integer accumulation");
}

// Cross-language check: a fixture written by scripts/littlebit/make_act_fixture.py (numpy reference of the activation grid) run through the op.
static bool run_act_fixture(const std::string & path) {
    FILE * fh = std::fopen(path.c_str(), "rb");
    if (!fh) { std::fprintf(stderr, "FAIL: cannot open %s\n", path.c_str()); return false; }
    int32_t hd[5];
    if (std::fread(hd, sizeof(int32_t), 5, fh) != 5) { std::fclose(fh); return false; }
    const int64_t d_out = hd[0], d_in = hd[1], r = hd[2], n = hd[3];
    const int act_bits = hd[4];
    const int64_t rb = (r + 7) / 8;
    std::vector<uint8_t> ub(rb * d_out), vb(rb * d_in);
    std::vector<float> h(d_out), g(d_in), l(r), x(n * d_in), y(n * d_out);
    bool ok_read = std::fread(ub.data(), 1, ub.size(), fh) == ub.size() && std::fread(vb.data(), 1, vb.size(), fh) == vb.size() &&
                   std::fread(h.data(), 4, h.size(), fh) == h.size() && std::fread(g.data(), 4, g.size(), fh) == g.size() &&
                   std::fread(l.data(), 4, l.size(), fh) == l.size() && std::fread(x.data(), 4, x.size(), fh) == x.size() &&
                   std::fread(y.data(), 4, y.size(), fh) == y.size();
    std::fclose(fh);
    if (!ok_read) { std::fprintf(stderr, "FAIL: short fixture %s\n", path.c_str()); return false; }
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * u = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, d_out);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n);
    ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, rb, d_in);
    ggml_tensor * ht = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_out);
    ggml_tensor * gt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, d_in);
    ggml_tensor * lt = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, r);
    ggml_tensor * out_t = ggml_littlebit_mul_mat(ctx, u, xt, v, ht, gt, lt);
    ggml_littlebit_set_act_bits(out_t, act_bits);
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<ggml_fp16_t> h16(d_out), g16(d_in), l16(r);
    for (int64_t i = 0; i < d_out; i++) h16[i] = ggml_fp32_to_fp16(h[i]);
    for (int64_t i = 0; i < d_in;  i++) g16[i] = ggml_fp32_to_fp16(g[i]);
    for (int64_t i = 0; i < r;     i++) l16[i] = ggml_fp32_to_fp16(l[i]);
    ggml_backend_tensor_set(u, ub.data(), 0, ub.size());
    ggml_backend_tensor_set(v, vb.data(), 0, vb.size());
    ggml_backend_tensor_set(xt, x.data(), 0, x.size() * 4);
    ggml_backend_tensor_set(ht, h16.data(), 0, h16.size() * 2);
    ggml_backend_tensor_set(gt, g16.data(), 0, g16.size() * 2);
    ggml_backend_tensor_set(lt, l16.data(), 0, l16.size() * 2);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out_t);
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "act fixture compute");
    std::vector<float> got(n * d_out);
    ggml_backend_tensor_get(out_t, got.data(), 0, got.size() * 4);
    double max_err = 0.0, ref_max = 0.0;
    for (size_t i = 0; i < got.size(); i++) {
        max_err = std::fmax(max_err, std::fabs((double) got[i] - (double) y[i]));
        ref_max = std::fmax(ref_max, std::fabs((double) y[i]));
    }
    const bool ok = max_err <= 1e-5 * std::fmax(ref_max, 1.0);
    std::printf("%s act fixture %s act%d d_out=%lld d_in=%lld r=%lld n=%lld max_err=%.3g\n", ok ? "ok  " : "FAIL",
            path.c_str(), act_bits, (long long) d_out, (long long) d_in, (long long) r, (long long) n, max_err);
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);
    return ok;
}

// supports_op must accept the documented layout and reject the wrong types and shapes.
static void check_supports_op() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    ggml_init_params params = { 16 * 1024 * 1024, nullptr, true };
    ggml_context * ctx = ggml_init(params);

    // Build the node by hand so malformed inputs reach supports_op (the builder asserts first otherwise).
    auto make = [&](ggml_type ut, int64_t rb_u, int64_t r_l, ggml_type ht_, int64_t d_out_) {
        ggml_tensor * u = ggml_new_tensor_2d(ctx, ut, rb_u, d_out_);
        ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 13, 2);
        ggml_tensor * v = ggml_new_tensor_2d(ctx, GGML_TYPE_I8, 2, 13);
        ggml_tensor * h = ggml_new_tensor_1d(ctx, ht_, d_out_);
        ggml_tensor * g = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 13);
        ggml_tensor * l = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, r_l);
        ggml_tensor * y = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_out_, 2);
        y->op = GGML_OP_LITTLEBIT_MUL_MAT;
        y->src[0] = u; y->src[1] = x; y->src[2] = v; y->src[3] = h; y->src[4] = g; y->src[5] = l;
        return y;
    };

    ggml_tensor * good = make(GGML_TYPE_I8, 2, 9, GGML_TYPE_F16, 7);
    check(ggml_backend_supports_op(backend, good), "cpu supports the documented layout");

    ggml_tensor * bad_u_type = make(GGML_TYPE_F16, 2, 9, GGML_TYPE_F16, 7);
    check(!ggml_backend_supports_op(backend, bad_u_type), "cpu rejects F16 sign tensor");

    ggml_tensor * bad_h_type = make(GGML_TYPE_I8, 2, 9, GGML_TYPE_F32, 7);
    check(!ggml_backend_supports_op(backend, bad_h_type), "cpu rejects F32 row scale");

    ggml_tensor * bad_bytes = make(GGML_TYPE_I8, 1, 9, GGML_TYPE_F16, 7);
    check(!ggml_backend_supports_op(backend, bad_bytes), "cpu rejects byte count != ceil(r/8)");

    ggml_free(ctx);
    ggml_backend_free(backend);
}

// Cross-language check: a GGUF written by scripts/littlebit/make_fixture.py (primary + residual path),
// run through the op, compared against the output numpy computed from the same factors.
static bool run_fixture(const std::string & dir) {
    int d_out, d_in, r, n;
    {
        FILE * f = std::fopen((dir + "/shape.txt").c_str(), "r");
        if (!f || std::fscanf(f, "%d %d %d %d", &d_out, &d_in, &r, &n) != 4) {
            std::fprintf(stderr, "FAIL: cannot read %s/shape.txt\n", dir.c_str());
            return false;
        }
        std::fclose(f);
    }
    auto read_f32 = [&](const std::string & name, size_t count) {
        std::vector<float> v(count);
        FILE * f = std::fopen((dir + "/" + name).c_str(), "rb");
        const bool ok = f && std::fread(v.data(), sizeof(float), count, f) == count;
        if (f) std::fclose(f);
        if (!ok) { std::fprintf(stderr, "FAIL: cannot read %s\n", name.c_str()); v.clear(); }
        return v;
    };
    std::vector<float> x = read_f32("x.bin", (size_t) n * d_in);
    std::vector<float> y_ref = read_f32("y.bin", (size_t) n * d_out);
    if (x.empty() || y_ref.empty()) return false;

    ggml_context * wctx = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ false, /*.ctx =*/ &wctx };
    gguf_context * gctx = gguf_init_from_file((dir + "/lb.gguf").c_str(), gp);
    if (!gctx) { std::fprintf(stderr, "FAIL: gguf load\n"); return false; }

    auto T = [&](const char * prefix, const char * field) {
        const std::string name = std::string("blk.0.ffn_up.") + prefix + "." + field;
        ggml_tensor * t = ggml_get_tensor(wctx, name.c_str());
        if (!t) std::fprintf(stderr, "FAIL: missing tensor %s\n", name.c_str());
        return t;
    };

    ggml_init_params params = { 64 * 1024 * 1024, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * xt = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_in, n);
    std::memcpy(xt->data, x.data(), x.size() * sizeof(float));

    ggml_tensor * pri = ggml_littlebit_mul_mat(ctx, T("lb", "u_sign"), xt, T("lb", "v_sign"), T("lb", "h"), T("lb", "g"), T("lb", "l"));
    ggml_tensor * res = ggml_littlebit_mul_mat(ctx, T("lb_res", "u_sign"), xt, T("lb_res", "v_sign"), T("lb_res", "h"), T("lb_res", "g"), T("lb_res", "l"));
    ggml_tensor * y = ggml_add(ctx, pri, res);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, y);
    const ggml_status st = ggml_graph_compute_with_ctx(ctx, gf, 4);

    double max_err = 0.0, ref_max = 1.0;
    for (size_t i = 0; i < y_ref.size(); i++) {
        max_err = std::fmax(max_err, std::fabs((double) ((float *) y->data)[i] - y_ref[i]));
        ref_max = std::fmax(ref_max, std::fabs((double) y_ref[i]));
    }
    const double tol = REL_TOL * ref_max;
    const bool ok = st == GGML_STATUS_SUCCESS && max_err <= tol;
    std::printf("%s fixture d_out=%d d_in=%d r=%d n=%d (primary+residual) max_err=%.3g tol=%.3g\n",
            ok ? "ok  " : "FAIL", d_out, d_in, r, n, max_err, tol);

    ggml_free(ctx);
    ggml_free(wctx);
    gguf_free(gctx);
    return ok;
}

int main(int argc, char ** argv) {
    std::mt19937 rng(12345);
    const lb_shape shapes[] = {
        { 1,  1,  1,   1},
        { 7, 13,  3,   1},  // odd shapes, rank not a multiple of 8
        { 7, 13,  3,   2},
        {16, 24,  8,   8},
        { 5,  9, 17,   2},  // rank spans three bytes
        {33, 65,  9,  512},
        {64, 128, 16, 512},
    };
    bool all_ok = true;
    for (const auto & s : shapes) {
        all_ok = run_case(s, rng) && all_ok;
    }
    // the rank the converter picks at 0.1 ... 2.0 bits per weight (Eq. 17, residual on, floored) for a few model shapes
    for (double bpw : {0.1, 0.3, 0.55, 0.7, 1.0, 1.5, 2.0}) {
        const int64_t dims[][2] = {{256, 192}, {192, 256}, {96, 384}, {512, 512}};
        for (const auto & d : dims) {
            const double sum = (double) (d[0] + d[1]);
            const double rr = (bpw * (double) d[0] * (double) d[1] / 2.0 - 16.0 * sum) / (sum + 16.0);
            const int64_t r = std::max<int64_t>(1, std::min<int64_t>((int64_t) std::floor(rr), std::min(d[0], d[1])));
            for (int64_t n : {1, 3, 17}) {
                all_ok = run_case({d[0], d[1], r, n}, rng) && all_ok;
            }
        }
    }
    // activation bits x the bpw ranks of the sweep above (odd ranks, rank 1, byte boundaries), decode and batch
    for (int act_bits : {8, 6, 4}) {
        for (const lb_shape & sh : {lb_shape{37, 71, 1, 3}, lb_shape{37, 71, 9, 1}, lb_shape{64, 96, 16, 4}, lb_shape{33, 65, 33, 5},
                                    lb_shape{256, 192, 63, 3}, lb_shape{512, 512, 236, 2}, lb_shape{96, 384, 98, 17}}) {
            all_ok = run_act_case(sh, act_bits, rng) && all_ok;
        }
    }
    for (int act_bits : {8, 6, 4}) {
        for (int mode = 0; mode <= 5; mode++) {
            for (const lb_shape & sh : {lb_shape{37, 71, 1, 3}, lb_shape{37, 71, 9, 2}, lb_shape{64, 96, 16, 4}, lb_shape{33, 65, 33, 5},
                                        lb_shape{256, 192, 63, 3}, lb_shape{96, 384, 98, 17}}) {
                all_ok = run_int_case(sh, act_bits, mode, rng) && all_ok;
            }
        }
    }
    check_overflow_bound();
    check_supports_op();
    if (argc > 2 && std::string(argv[1]) == "--act-fixture") {
        for (int i = 2; i < argc; i++) all_ok = run_act_fixture(argv[i]) && all_ok;
    } else if (argc > 1) {
        all_ok = run_fixture(argv[1]) && all_ok;
    }
    if (!all_ok || failures) {
        std::fprintf(stderr, "test-littlebit: FAILED (%d supports_op/alloc failures)\n", failures);
        return 1;
    }
    std::printf("test-littlebit: OK\n");
    return 0;
}
