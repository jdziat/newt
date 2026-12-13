// LoRA on routed (MUL_MAT_ID) experts: which backward paths does a training graph actually reach, and are the gradients right?
//
// Three graphs, each on the CPU backend and on every GPU backend that supports the ops (SKIP otherwise), gradients checked against an explicit double-precision
// reference that shares no code with ggml:
//
//   shared_lora_frozen_mxfp4   the DS4 design (llm_graph_context::build_lora_mm_id): frozen MXFP4 experts [k, m, E], ONE trainable A [k, r] and B [r, m] shared by
//                              all experts, y = mul_mat_id(W, x, ids) + s * B (A x). ANSWER (asserted): the backward graph holds NO MUL_MAT_ID_BACK_W node: the
//                              base expert weights are not a parameter and A / B are not the src0 of a MUL_MAT_ID, so the src0 backward is never reached. Only the
//                              src1 path (d x through the transposed dequantised experts) is built, and it matters because the next layer's LoRA reads this one's x.
//   expert_lora_frozen_mxfp4   per-expert LoRA: A [k, r, E], B [r, m, E] trainable, y = mul_mat_id(W, x, ids) + s * mul_mat_id(B, mul_mat_id(A, x, ids), ids).
//                              Here A and B ARE the src0 of a MUL_MAT_ID: the backward graph holds MUL_MAT_ID_BACK_W nodes (asserted) and the gradients match.
//   full_expert_weights_f32    the experts themselves trainable (F32 [k, m, E]): MUL_MAT_ID_BACK_W is the only source of dL/dW.
//
// Also a mutation hook: TEST_MMID_LORA_BREAK=1 makes the reference deliberately wrong, which must fail the run (the RED half of every comparison).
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

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); fprintf(stderr, __VA_ARGS__); fprintf(stderr, "\n"); g_fail++; } } while (0)

static std::vector<float> rnd(size_t n, std::mt19937 & g, float s = 1.0f) {
    std::uniform_real_distribution<float> d(-s, s);
    std::vector<float> v(n);
    for (auto & x : v) { x = d(g); }
    return v;
}

// writes v into t (rounded to t's type, MXFP4 included) and returns the values the tensor now holds
static std::vector<float> set_typed(ggml_tensor * t, const std::vector<float> & v) {
    std::vector<float> back(v.size());
    if (t->type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        return v;
    }
    std::vector<char> buf(ggml_nbytes(t));
    ggml_get_type_traits(t->type)->from_float_ref(v.data(), buf.data(), (int64_t) v.size());
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
    ggml_get_type_traits(t->type)->to_float(buf.data(), back.data(), (int64_t) v.size());
    return back;
}

static std::vector<float> get_f32(const ggml_tensor * t) {
    std::vector<float> out(ggml_nelements(t));
    ggml_backend_tensor_get(t, out.data(), 0, out.size()*sizeof(float));
    return out;
}

static int count_op(ggml_cgraph * g, ggml_op op) {
    int n = 0;
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) { n += ggml_graph_node(g, i)->op == op; }
    return n;
}

static double max_rel(const std::vector<float> & a, const std::vector<double> & ref) {
    double scale = 0, err = 0;
    for (double r : ref) { scale = std::fmax(scale, std::fabs(r)); }
    for (size_t i = 0; i < ref.size(); ++i) { err = std::fmax(err, std::fabs((double) a[i] - ref[i])); }
    return err / std::fmax(scale, 1e-12);
}

struct dims { int64_t k, m, r, E, used, T; };

// ids [used, T]: the last expert is never routed. Default: the experts of one token are DISTINCT, as a top-k router produces them (the CUDA mul_mat_id kernels for few tokens
// assume that, see TEST_MMID_LORA_REPEAT). TEST_MMID_LORA_REPEAT=1: token 1 repeats one expert in every slot (valid for the CPU backend and the CUDA many-token path).
static std::vector<int32_t> make_ids(const dims & d, std::mt19937 & g) {
    std::vector<int32_t> ids(d.used*d.T);
    std::vector<int> perm(d.E - 1);
    for (int64_t t = 0; t < d.T; ++t) {
        for (size_t i = 0; i < perm.size(); ++i) { perm[i] = (int) i; }
        std::shuffle(perm.begin(), perm.end(), g);
        for (int64_t s = 0; s < d.used; ++s) { ids[t*d.used + s] = perm[s]; }
    }
    if (getenv("TEST_MMID_LORA_REPEAT")) { for (int64_t s = 0; s < d.used; ++s) { ids[d.used + s] = 0; } }
    return ids;
}

// W [k, m, E] (column i fastest), x [k, nb, T] (nb: 1 = broadcast over the slots, or used), returns y [m, used, T]
static std::vector<double> ref_mmid(const dims & d, const std::vector<float> & W, const std::vector<float> & x, int64_t nb, const std::vector<int32_t> & ids) {
    std::vector<double> y(d.m*d.used*d.T, 0.0);
    for (int64_t t = 0; t < d.T; ++t) for (int64_t s = 0; s < d.used; ++s) {
        const int64_t e = ids[t*d.used + s];
        for (int64_t j = 0; j < d.m; ++j) {
            double a = 0;
            for (int64_t i = 0; i < d.k; ++i) { a += (double) W[(e*d.m + j)*d.k + i] * (double) x[(t*nb + s % nb)*d.k + i]; }
            y[(t*d.used + s)*d.m + j] = a;
        }
    }
    return y;
}

struct fn_pack {
    ggml_backend_t backend;
    const char * name;
};

static bool supports_all(ggml_backend_t be, ggml_cgraph * g) {
    for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
        if (!ggml_backend_supports_op(be, ggml_graph_node(g, i))) { return false; }
    }
    return true;
}

// loss = sum(y * wgt) with a fixed random wgt [m, used, T]: dL/dy = wgt
struct built {
    ggml_context * ctx = nullptr;
    ggml_cgraph  * gb  = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ggml_tensor * W = nullptr, * A = nullptr, * B = nullptr, * x = nullptr, * ids = nullptr, * wgt = nullptr;
    int n_back_w = 0;
};

static void release(built & b) { if (b.buf) { ggml_backend_buffer_free(b.buf); } if (b.ctx) { ggml_free(b.ctx); } b = built(); }

enum lora_mode { SHARED_LORA, EXPERT_LORA, FULL_WEIGHTS };

static const float LORA_SCALE = 0.7f;

// the graph under test. For SHARED_LORA the composition is exactly llm_graph_context::build_lora_mm_id (repeat to the expert-output shape, add_scaled)
static bool build(built & b, ggml_backend_t be, ggml_backend_t cpu, lora_mode mode, const dims & d, ggml_type wtype, int64_t nb) {
    ggml_init_params ip = { ggml_tensor_overhead()*96 + ggml_graph_overhead_custom(512, true)*2, nullptr, true };
    b.ctx = ggml_init(ip);
    ggml_context * ctx = b.ctx;
    b.W   = ggml_new_tensor_3d(ctx, wtype, d.k, d.m, d.E);
    b.x   = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d.k, nb, d.T);
    b.ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, d.used, d.T);
    b.wgt = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d.m, d.used, d.T);
    ggml_set_param(b.x);
    ggml_tensor * y = ggml_mul_mat_id(ctx, b.W, b.x, b.ids);
    if (mode == SHARED_LORA) {
        b.A = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.k, d.r);
        b.B = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d.r, d.m);
        ggml_set_param(b.A); ggml_set_param(b.B);
        ggml_tensor * ab = ggml_mul_mat(ctx, b.B, ggml_mul_mat(ctx, b.A, b.x));       // [m, nb, T]
        if (!ggml_are_same_shape(ab, y)) { ab = ggml_repeat(ctx, ab, y); }
        y = ggml_add_scaled(ctx, y, ab, LORA_SCALE);
    } else if (mode == EXPERT_LORA) {
        b.A = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d.k, d.r, d.E);
        b.B = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d.r, d.m, d.E);
        ggml_set_param(b.A); ggml_set_param(b.B);
        ggml_tensor * ax = ggml_mul_mat_id(ctx, b.A, b.x, b.ids);                     // [r, used, T]
        ggml_tensor * ab = ggml_mul_mat_id(ctx, b.B, ax, b.ids);                      // [m, used, T]
        y = ggml_add_scaled(ctx, y, ab, LORA_SCALE);
    } else {
        ggml_set_param(b.W);
    }
    ggml_tensor * loss = ggml_sum(ctx, ggml_mul(ctx, y, b.wgt));
    ggml_set_loss(loss);
    b.gb = ggml_new_graph_custom(ctx, 512, true);
    ggml_build_forward_expand(b.gb, loss);
    // the activation x is a parameter too: d x is what the layer below receives (src1 path)
    ggml_build_backward_expand(ctx, b.gb, nullptr, GGML_TYPE_F32, nullptr);
    b.n_back_w = count_op(b.gb, GGML_OP_MUL_MAT_ID_BACK_W);
    if (be != cpu && !supports_all(be, b.gb)) { return false; }
    b.buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    return true;
}

static void run_case(ggml_backend_t be, ggml_backend_t cpu, const char * be_name, lora_mode mode, ggml_type wtype, int64_t nb, std::mt19937 & g, int64_t T = 7) {
    const dims d = { 64, 32, 4, 5, 2, T };   // k and m multiples of 32 (MXFP4 block)
    const char * mname = mode == SHARED_LORA ? "shared_lora_frozen" : mode == EXPERT_LORA ? "expert_lora_frozen" : "full_expert_weights";
    char desc[128];
    snprintf(desc, sizeof desc, "%s %s W=%s x_nb=%lld T=%lld", be_name, mname, ggml_type_name(wtype), (long long) nb, (long long) T);
    built b;
    if (!build(b, be, cpu, mode, d, wtype, nb)) {
        printf("  SKIP %s (backend does not support every op of the graph)\n", desc);
        release(b);
        return;
    }
    const std::vector<int32_t> ids = make_ids(d, g);
    const std::vector<float> Wv = set_typed(b.W, rnd(d.k*d.m*d.E, g));
    const std::vector<float> xv = rnd(d.k*nb*d.T, g);
    const std::vector<float> wv = rnd(d.m*d.used*d.T, g);
    ggml_backend_tensor_set(b.x, xv.data(), 0, ggml_nbytes(b.x));
    ggml_backend_tensor_set(b.wgt, wv.data(), 0, ggml_nbytes(b.wgt));
    ggml_backend_tensor_set(b.ids, ids.data(), 0, ggml_nbytes(b.ids));
    std::vector<float> Av, Bv;
    if (mode != FULL_WEIGHTS) {
        Av = rnd(ggml_nelements(b.A), g, 0.4f); Bv = rnd(ggml_nelements(b.B), g, 0.4f);
        ggml_backend_tensor_set(b.A, Av.data(), 0, ggml_nbytes(b.A));
        ggml_backend_tensor_set(b.B, Bv.data(), 0, ggml_nbytes(b.B));
    }
    ggml_graph_reset(b.gb);
    CHECK(ggml_backend_graph_compute(be, b.gb) == GGML_STATUS_SUCCESS, "%s: compute", desc);

    // ---- double-precision reference of the gradients (dL/dy = wgt) ----
    const int64_t k = d.k, m = d.m, r = d.r, U = d.used;
    const bool broken = getenv("TEST_MMID_LORA_BREAK") != nullptr;
    std::vector<double> dx(k*nb*d.T, 0.0), dW, dA, dB;
    auto accum_dx_through = [&](const std::vector<float> & Wt, int64_t kk, int64_t mm, const std::vector<double> & gy) {   // dx += W[e]^T gy  (W [kk, mm, E], gy [mm, U, T])
        for (int64_t t = 0; t < d.T; ++t) for (int64_t s = 0; s < U; ++s) {
            const int64_t e = ids[t*U + s];
            for (int64_t i = 0; i < kk; ++i) {
                double a = 0;
                for (int64_t j = 0; j < mm; ++j) { a += (double) Wt[(e*mm + j)*kk + i] * gy[(t*U + s)*mm + j]; }
                dx[(t*nb + s % nb)*k + i] += a;
            }
        }
    };
    std::vector<double> gy(wv.begin(), wv.end());
    accum_dx_through(Wv, k, m, gy);                                                   // base experts
    if (mode == FULL_WEIGHTS) {
        dW.assign(k*m*d.E, 0.0);
        for (int64_t t = 0; t < d.T; ++t) for (int64_t s = 0; s < U; ++s) {
            const int64_t e = ids[t*U + s];
            for (int64_t j = 0; j < m; ++j) for (int64_t i = 0; i < k; ++i) {
                dW[(e*m + j)*k + i] += gy[(t*U + s)*m + j] * (double) xv[(t*nb + s % nb)*k + i];
            }
        }
    } else if (mode == SHARED_LORA) {
        // y += s B A x for every slot; per (t, s): u = A x_s [r], gB += s gy u^T, gu = s B^T gy, gA += gu x^T, dx += A^T gu
        dA.assign(k*r, 0.0); dB.assign(r*m, 0.0);
        for (int64_t t = 0; t < d.T; ++t) for (int64_t s = 0; s < U; ++s) {
            const float * xs = &xv[(t*nb + s % nb)*k];
            std::vector<double> u(r, 0.0), gu(r, 0.0);
            for (int64_t q = 0; q < r; ++q) for (int64_t i = 0; i < k; ++i) { u[q] += (double) Av[q*k + i] * (double) xs[i]; }
            for (int64_t j = 0; j < m; ++j) {
                const double gj = LORA_SCALE * gy[(t*U + s)*m + j];
                for (int64_t q = 0; q < r; ++q) { dB[j*r + q] += gj * u[q]; gu[q] += (double) Bv[j*r + q] * gj; }
            }
            for (int64_t q = 0; q < r; ++q) for (int64_t i = 0; i < k; ++i) {
                dA[q*k + i] += gu[q] * (double) xs[i];
                dx[(t*nb + s % nb)*k + i] += gu[q] * (double) Av[q*k + i];
            }
        }
    } else {
        // per-expert: y += s B_e A_e x
        dA.assign(k*r*d.E, 0.0); dB.assign(r*m*d.E, 0.0);
        for (int64_t t = 0; t < d.T; ++t) for (int64_t s = 0; s < U; ++s) {
            const int64_t e = ids[t*U + s];
            const float * xs = &xv[(t*nb + s % nb)*k];
            std::vector<double> u(r, 0.0), gu(r, 0.0);
            for (int64_t q = 0; q < r; ++q) for (int64_t i = 0; i < k; ++i) { u[q] += (double) Av[(e*r + q)*k + i] * (double) xs[i]; }
            for (int64_t j = 0; j < m; ++j) {
                const double gj = LORA_SCALE * gy[(t*U + s)*m + j];
                for (int64_t q = 0; q < r; ++q) { dB[(e*m + j)*r + q] += gj * u[q]; gu[q] += (double) Bv[(e*m + j)*r + q] * gj; }
            }
            for (int64_t q = 0; q < r; ++q) for (int64_t i = 0; i < k; ++i) {
                dA[(e*r + q)*k + i] += gu[q] * (double) xs[i];
                dx[(t*nb + s % nb)*k + i] += gu[q] * (double) Av[(e*r + q)*k + i];
            }
        }
    }
    if (broken && !dx.empty()) { dx[0] += 1.0; }   // mutation: a wrong reference must fail the comparison

    const double tol = be == cpu ? 1e-4 : 3e-3;   // GPU: TF32 / Q8_1-quantised activations (mmq) measured at 4e-4 .. 8e-4, a wrong gradient is >= 0.3
    {
        const double e = max_rel(get_f32(ggml_graph_get_grad(b.gb, b.x)), dx);
        if (getenv("TEST_MMID_DEBUG") && e >= tol) {   // diagnosis: per-token first two elements of dL/dx, got vs reference
            const auto gx = get_f32(ggml_graph_get_grad(b.gb, b.x));
            for (int64_t t = 0; t < d.T; ++t) {
                printf("    t=%lld ids %d %d  got %.4f %.4f ref %.4f %.4f\n", (long long) t, ids[t*d.used], ids[t*d.used + 1], gx[t*nb*d.k], gx[t*nb*d.k + 1], dx[t*nb*d.k], dx[t*nb*d.k + 1]);
            }
        }
        CHECK(e < tol, "%s: dL/dx rel err %g", desc, e);
        printf("  %-62s dx rel err %.2e", desc, e);
    }
    if (mode == FULL_WEIGHTS) {
        const double e = max_rel(get_f32(ggml_graph_get_grad(b.gb, b.W)), dW);
        CHECK(e < tol, "%s: dL/dW rel err %g", desc, e);
        printf("  dW %.2e", e);
    } else {
        const double ea = max_rel(get_f32(ggml_graph_get_grad(b.gb, b.A)), dA), eb = max_rel(get_f32(ggml_graph_get_grad(b.gb, b.B)), dB);
        CHECK(ea < tol && eb < tol, "%s: dL/dA %g dL/dB %g", desc, ea, eb);
        printf("  dA %.2e dB %.2e", ea, eb);
    }
    // which backward ops the graph holds: the answer to "does LoRA on frozen experts reach the src0 backward?"
    printf("  MUL_MAT_ID_BACK_W nodes: %d\n", b.n_back_w);
    if (mode == SHARED_LORA) {
        CHECK(b.n_back_w == 0, "%s: shared LoRA on frozen experts must not build the src0 backward, found %d MUL_MAT_ID_BACK_W", desc, b.n_back_w);
    } else if (mode == EXPERT_LORA) {
        CHECK(b.n_back_w == 2, "%s: per-expert LoRA has two trainable src0 (A, B), found %d MUL_MAT_ID_BACK_W", desc, b.n_back_w);
    } else {
        CHECK(b.n_back_w == 1, "%s: full expert weights have one trainable src0, found %d MUL_MAT_ID_BACK_W", desc, b.n_back_w);
    }
    release(b);
}

int main() {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(cpu, 4);
    std::mt19937 g(77);

    std::vector<std::pair<ggml_backend_t, std::string>> bes = { { cpu, "CPU" } };
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU) {   // IGPU: Vulkan on a unified-memory APU
            ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
            if (be) { bes.push_back({ be, std::string(ggml_backend_dev_name(dev)) }); }
        }
    }
    for (auto & [be, name] : bes) {
        printf("backend %s\n", name.c_str());
        for (int64_t nb : { 1, 2 }) {   // 1: the up / gate input (one activation shared by the slots), 2 = n_used: the down input
            run_case(be, cpu, name.c_str(), SHARED_LORA, GGML_TYPE_MXFP4, nb, g);
            run_case(be, cpu, name.c_str(), EXPERT_LORA, GGML_TYPE_MXFP4, nb, g);
            run_case(be, cpu, name.c_str(), FULL_WEIGHTS, GGML_TYPE_F32, nb, g);
        }
        // more than 16 tokens: the GPU backends switch to the sorted-ids kernels (mmq / mmf with the ids helper)
        run_case(be, cpu, name.c_str(), SHARED_LORA, GGML_TYPE_MXFP4, 1, g, 40);
        run_case(be, cpu, name.c_str(), FULL_WEIGHTS, GGML_TYPE_F32, 2, g, 40);
    }
    for (auto & [be, name] : bes) { ggml_backend_free(be); }
    if (g_fail) { fprintf(stderr, "%d check(s) failed\n", g_fail); return 1; }
    printf("test-mul-mat-id-lora: OK\n");
    return 0;
}
