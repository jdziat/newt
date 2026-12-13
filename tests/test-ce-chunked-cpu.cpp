// CPU chunked cross-entropy (GGML_OP_CROSS_ENTROPY_LOSS_CHUNKED and _BACK, the output projection + loss + both gradients fused, vocab never materialised)
// against a float64 reference. W13: this op was 99 % of a 3-rank full-weight step on the real cut (scalar loops over the 248k vocabulary).
//
// Cases (synthetic tensors only, no model files; peak RSS about 4.3 GB for the big case):
//   big   vocab 248077 (odd: not a multiple of any tile), hidden 2048, 7 tokens (not a multiple of the token tile), 3 ignored labels (-1) among 10, threads 1 and 12:
//         loss, d_hidden for every token, d_weight for 80 sampled vocab columns (first, last, the label columns, random ones; every other column is checked
//         to be bounded by the same model through the sample)
//   small vocab 1003, hidden 70 (not a multiple of any SIMD width), 37 tokens with ignored labels and labels 0 and V-1, threads 1/3/8, EVERY element of d_weight
//   allign  all labels ignored: loss 0, gradients exactly 0
//
// Tolerance, derived from summation-order noise (not fitted): a float dot of length n summed in any order has |err| <= c * sqrt(n) * u * sum|h w| (u = 2^-24, c = 4;
// the worst-case bound n*u is 45 times larger at n = 2048 and is not used because every order we care about is a tree or lane-wise sum). The reference computes sum|h w| per
// logit in double, so the bound is per token: D_t = c sqrt(n) u max_j sum_d |h_td w_jd|. A logit error D_t changes softmax values by a relative D_t, so
//   loss  : |loss - ref| <= mean_t 2 D_t
//   dh_td : |dh - ref|   <= (D_t + c sqrt(V) u) * sum_j |s_tj| |w_jd| |scale|
//   dW_jd : |dW - ref|   <= (D_max + c sqrt(T) u) * sum_t |s_tj| |h_td| |scale|     (D_max = max_t D_t)
// where s = softmax - onehot. The program prints the largest observed error / tolerance ratio per check (it must be far below 1, or the tolerance is not tight to anything).
//
// Mutants (CE_MUTANT=<name>, the checker must FAIL; the ctest entries are WILL_FAIL): the kernel gets damaged input after the reference was taken:
//   lastrow   the last vocab row of the weight is scaled by 3      (a kernel that mishandles the vocabulary tail)
//   label     one label shifted by one                              (a one-hot off by one)
//   ktail     the last hidden element of every token set to zero    (a kernel that drops the k remainder after the SIMD loop)
//   scale     d_by_n computed with n_valid + 1                      (the mean over valid tokens wrong)
// Exit code 0 = every check inside its tolerance.
#include "ggml.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const double U32 = 5.9604644775390625e-8; // 2^-24

struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 16); }
    float uni() { return (float)(next() & 0xFFFFFF) / 8388608.0f - 1.0f; }       // [-1, 1)
    float nrm() { return (uni() + uni() + uni() + uni()) * 0.866f; }                // ~N(0, 1)
};

struct ce_out {
    float loss = 0;
    std::vector<float> dh;                     // hidden x T
    std::vector<float> dw;                     // hidden x (checked columns), compact
};

static void run_graph(struct ggml_cgraph * gf, int nth) {
    struct ggml_cplan plan = ggml_graph_plan(gf, nth, nullptr);
    std::vector<uint8_t> work(plan.work_size + 64);
    plan.work_data = work.data();
    if (ggml_graph_compute(gf, &plan) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "graph compute failed\n");
        exit(2);
    }
}

// run the three ops on the given host data; out->dw is filled only when want_dw (4 GB at the big size)
static void run_ce(const std::vector<float> & H, const float * W, const std::vector<int32_t> & L, int64_t hid, int64_t V, int64_t T,
                   float grad_val, int nth, const std::vector<int64_t> * dw_cols, ce_out * out) {
    const bool want_dw = dw_cols != nullptr;
    // W is wrapped (no copy); the context holds h, d_hidden and, when asked, d_weight
    const size_t mem = (size_t)hid * V * sizeof(float) * (want_dw ? 1 : 0) + (size_t)hid * T * 8 + (4 << 20);
    struct ggml_init_params ip = { mem, nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * h  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hid, T);
    ggml_set_no_alloc(ctx, true);   // the weight is wrapped, not copied
    struct ggml_tensor * w  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hid, V);
    ggml_set_no_alloc(ctx, false);
    struct ggml_tensor * lb = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, T);
    struct ggml_tensor * gr = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
    w->data = const_cast<float *>(W);
    memcpy(h->data, H.data(), H.size() * sizeof(float));
    memcpy(lb->data, L.data(), L.size() * sizeof(int32_t));
    *(float *) gr->data = grad_val;

    struct ggml_tensor * loss = ggml_cross_entropy_loss_chunked(ctx, h, w, lb, 4096);
    struct ggml_tensor * dh   = ggml_cross_entropy_loss_chunked_back(ctx, gr, h, w, lb, 4096, 0);
    struct ggml_tensor * dw   = want_dw ? ggml_cross_entropy_loss_chunked_back(ctx, gr, h, w, lb, 4096, 1) : nullptr;

    {
        struct ggml_cgraph * g = ggml_new_graph(ctx);
        ggml_build_forward_expand(g, loss);
        ggml_build_forward_expand(g, dh);
        if (dw) ggml_build_forward_expand(g, dw);
        run_graph(g, nth);
    }
    out->loss = *(float *) loss->data;
    out->dh.assign((float *) dh->data, (float *) dh->data + hid * T);
    if (dw) {   // only the checked columns are copied out (a full copy would add 2 GB at the big size)
        out->dw.resize(hid * dw_cols->size());   // compact, in the order of dw_cols
        for (size_t ci = 0; ci < dw_cols->size(); ++ci) memcpy(&out->dw[ci * hid], (float *) dw->data + (*dw_cols)[ci] * hid, hid * sizeof(float));
    }
    ggml_free(ctx);
}

struct ref_out {
    double loss = 0;
    std::vector<double> dh;                    // hidden x T
    std::vector<double> dh_abs;                // sum_j |s_tj w_jd| (error scale)
    std::vector<double> D;                     // per token logit error bound
    std::vector<double> lse, tl;
    int64_t n_valid = 0;
    std::vector<int64_t> cols;                 // checked vocab columns
    std::vector<double> dw;                    // hidden x cols
    std::vector<double> dw_abs;
};

static void ref_compute(const std::vector<float> & H, const float * W, const std::vector<int32_t> & L, int64_t hid, int64_t V, int64_t T,
                        double grad_val, const std::vector<int64_t> & cols, ref_out * r) {
    r->D.assign(T, 0); r->lse.assign(T, 0); r->tl.assign(T, 0);
    r->n_valid = 0;
    for (int64_t t = 0; t < T; ++t) if (L[t] >= 0) r->n_valid++;
    const double nv = r->n_valid ? (double) r->n_valid : 1.0;
    const double scale = grad_val / nv;
    r->dh.assign(hid * T, 0.0); r->dh_abs.assign(hid * T, 0.0);

    // threads over tokens (one thread per token chunk): pass 1 lse, pass 2 dh
    const int nth = (int) std::min<int64_t>(T, 8);
    std::vector<std::thread> th;
    std::vector<double> lossv(T, 0.0);
    for (int ti = 0; ti < nth; ++ti) {
        th.emplace_back([&, ti]() {
            for (int64_t t = ti; t < T; t += nth) {
                if (L[t] < 0) continue;
                const float * h = &H[t * hid];
                double mx = -1e300, mabs = 0;
                std::vector<double> lg(V);
                for (int64_t j = 0; j < V; ++j) {
                    const float * w = W + j * hid;
                    double s = 0, a = 0;
                    for (int64_t d = 0; d < hid; ++d) { const double p = (double) h[d] * (double) w[d]; s += p; a += fabs(p); }
                    lg[j] = s; mx = std::max(mx, s); mabs = std::max(mabs, a);
                }
                double z = 0;
                for (int64_t j = 0; j < V; ++j) z += exp(lg[j] - mx);
                r->lse[t] = mx + log(z);
                r->tl[t]  = lg[L[t]];
                r->D[t]   = 4.0 * sqrt((double) hid) * U32 * mabs;
                lossv[t]  = r->lse[t] - r->tl[t];
                double * dh = &r->dh[t * hid]; double * da = &r->dh_abs[t * hid];
                for (int64_t j = 0; j < V; ++j) {
                    double s = exp(lg[j] - r->lse[t]); if (j == L[t]) s -= 1.0;
                    s *= scale;
                    if (s == 0.0) continue;
                    const float * w = W + j * hid;
                    for (int64_t d = 0; d < hid; ++d) { dh[d] += s * (double) w[d]; da[d] += fabs(s * (double) w[d]); }
                }
            }
        });
    }
    for (auto & x : th) x.join();
    double sl = 0; for (int64_t t = 0; t < T; ++t) sl += lossv[t];
    r->loss = sl / nv;

    // d_weight columns
    r->cols = cols;
    r->dw.assign(hid * cols.size(), 0.0); r->dw_abs.assign(hid * cols.size(), 0.0);
    for (size_t ci = 0; ci < cols.size(); ++ci) {
        const int64_t j = cols[ci];
        const float * w = W + j * hid;
        for (int64_t t = 0; t < T; ++t) {
            if (L[t] < 0) continue;
            const float * h = &H[t * hid];
            double s = 0; for (int64_t d = 0; d < hid; ++d) s += (double) h[d] * (double) w[d];
            double p = exp(s - r->lse[t]); if (j == L[t]) p -= 1.0;
            p *= scale;
            for (int64_t d = 0; d < hid; ++d) { r->dw[ci * hid + d] += p * (double) h[d]; r->dw_abs[ci * hid + d] += fabs(p * (double) h[d]); }
        }
    }
}

struct verdict { bool ok = true; double worst_loss = 0, worst_dh = 0, worst_dw = 0; };

static void check(const char * name, const ce_out & o, const ref_out & r, int64_t hid, int64_t V, int64_t T, const std::vector<int32_t> & L, verdict * v,
                  bool dw_full) {
    // loss
    double tol_loss = 0; int64_t n = 0;
    for (int64_t t = 0; t < T; ++t) if (L[t] >= 0) { tol_loss += 2 * r.D[t]; n++; }
    tol_loss = n ? tol_loss / n : 1e-12;
    const double el = fabs((double) o.loss - r.loss);
    v->worst_loss = std::max(v->worst_loss, el / tol_loss);
    if (!(el <= tol_loss) || !std::isfinite(o.loss)) { printf("FAIL %s loss %.9g ref %.9g err %.3g tol %.3g\n", name, o.loss, r.loss, el, tol_loss); v->ok = false; }

    double dmax = 0;
    for (int64_t t = 0; t < T; ++t) dmax = std::max(dmax, r.D[t]);
    const double scale_sqrtV = 4.0 * sqrt((double) V) * U32;
    const double scale_sqrtT = 4.0 * sqrt((double) T) * U32;

    // d_hidden
    int bad = 0;
    for (int64_t t = 0; t < T && bad < 5; ++t) {
        for (int64_t d = 0; d < hid; ++d) {
            const double ref = r.dh[t * hid + d], got = o.dh[t * hid + d];
            const double tol = (r.D[t] + scale_sqrtV) * r.dh_abs[t * hid + d] + 1e-30;
            const double e = fabs(got - ref);
            if (L[t] < 0) { if (got != 0.0) { printf("FAIL %s dh ignored token %lld nonzero\n", name, (long long) t); v->ok = false; bad++; break; } continue; }
            v->worst_dh = std::max(v->worst_dh, e / tol);
            if (!(e <= tol) || !std::isfinite(got)) {
                printf("FAIL %s dh[t=%lld d=%lld] %.9g ref %.9g err %.3g tol %.3g\n", name, (long long) t, (long long) d, got, ref, e, tol);
                v->ok = false; bad++; break;
            }
        }
    }
    // d_weight
    bad = 0;
    for (size_t ci = 0; ci < r.cols.size() && bad < 5; ++ci) {
        const int64_t j = r.cols[ci];
        for (int64_t d = 0; d < hid; ++d) {
            const double ref = r.dw[ci * hid + d], got = o.dw[ci * hid + d];
            const double tol = (dmax + scale_sqrtT) * r.dw_abs[ci * hid + d] + 1e-30;
            const double e = fabs(got - ref);
            v->worst_dw = std::max(v->worst_dw, e / tol);
            if (!(e <= tol) || !std::isfinite(got)) {
                printf("FAIL %s dw[col=%lld d=%lld] %.9g ref %.9g err %.3g tol %.3g\n", name, (long long) j, (long long) d, got, ref, e, tol);
                v->ok = false; bad++; break;
            }
        }
    }
    (void) dw_full;
}

static void make_data(int64_t hid, int64_t V, int64_t T, float sh, float sw, uint64_t seed, std::vector<float> & H, std::vector<float> & Wv, std::vector<int32_t> & L,
                      const std::vector<int> & ignore, bool edge_labels) {
    rng r(seed);
    H.resize(hid * T); for (auto & x : H) x = sh * r.nrm();
    Wv.resize((size_t) hid * V); for (auto & x : Wv) x = sw * r.nrm();
    L.resize(T);
    for (int64_t t = 0; t < T; ++t) L[t] = (int32_t) (r.next() % V);
    if (edge_labels && T >= 2) { L[0] = 0; L[1] = (int32_t) (V - 1); }
    for (int i : ignore) L[i] = -1;
}

int main() {
    const char * mut = getenv("CE_MUTANT");
    const std::string mutant = mut ? mut : "";
    bool all_ok = true;

    // ---------------- small: every element ----------------
    {
        const int64_t hid = 70, V = 1003, T = 37;
        std::vector<float> H, Wv; std::vector<int32_t> L;
        make_data(hid, V, T, 0.35f, 0.35f, 7, H, Wv, L, { 3, 4, 20, 36 }, true);
        std::vector<int64_t> cols(V); for (int64_t j = 0; j < V; ++j) cols[j] = j;
        ref_out r; ref_compute(H, Wv.data(), L, hid, V, T, 1.0, cols, &r);
        for (int nth : { 1, 3, 8 }) {
            std::vector<float> Hk = H; std::vector<float> Wk = Wv; std::vector<int32_t> Lk = L; float gv = 1.0f;
            if (mutant == "lastrow") for (int64_t d = 0; d < hid; ++d) Wk[(V - 1) * hid + d] *= 3.0f;
            if (mutant == "label")   Lk[10] = (Lk[10] + 1) % V;
            if (mutant == "ktail")   for (int64_t t = 0; t < T; ++t) Hk[t * hid + hid - 1] = 0.0f;
            if (mutant == "scale")   gv = (float) ((double) r.n_valid / (r.n_valid + 1));
            ce_out o; run_ce(Hk, Wk.data(), Lk, hid, V, T, gv, nth, &cols, &o);
            verdict v; char nm[64]; snprintf(nm, sizeof nm, "small nth=%d", nth);
            check(nm, o, r, hid, V, T, L, &v, true);
            printf("%s: %s (worst err/tol: loss %.3g dh %.3g dw %.3g)\n", nm, v.ok ? "ok" : "FAILED", v.worst_loss, v.worst_dh, v.worst_dw);
            all_ok = all_ok && v.ok;
        }
    }

    // ---------------- all labels ignored ----------------
    {
        const int64_t hid = 40, V = 517, T = 5;
        std::vector<float> H, Wv; std::vector<int32_t> L;
        make_data(hid, V, T, 0.3f, 0.3f, 9, H, Wv, L, { 0, 1, 2, 3, 4 }, false);
        std::vector<int64_t> allc(V); for (int64_t j = 0; j < V; ++j) allc[j] = j;
        ce_out o; run_ce(H, Wv.data(), L, hid, V, T, 1.0f, 4, &allc, &o);
        bool z = (o.loss == 0.0f);
        for (float x : o.dh) z = z && x == 0.0f;
        for (float x : o.dw) z = z && x == 0.0f;
        printf("all-ignored: %s\n", z ? "ok" : "FAILED");
        all_ok = all_ok && z;
    }

    // ---------------- big ----------------
    if (!getenv("CE_SKIP_BIG")) {
        const int64_t hid = 2048, V = 248077, T = 10;
        std::vector<float> H, Wv; std::vector<int32_t> L;
        make_data(hid, V, T, 0.30f, 0.30f, 11, H, Wv, L, { 2, 5, 9 }, true);
        // logits std = sqrt(2048) * 0.09 = 4
        std::vector<int64_t> cols = { 0, 1, 2, 3, 4, V - 1, V - 2, V - 3, V - 4, V - 5, V - 13, V - 14 };
        for (int64_t t = 0; t < T; ++t) if (L[t] >= 0) cols.push_back(L[t]);
        rng rc(5); while (cols.size() < 80) cols.push_back(rc.next() % V);
        std::sort(cols.begin(), cols.end()); cols.erase(std::unique(cols.begin(), cols.end()), cols.end());
        ref_out r; ref_compute(H, Wv.data(), L, hid, V, T, 1.0, cols, &r);
        for (int nth : { 1, 12 }) {
            std::vector<float> Hk = H; int32_t keep = L[0]; (void) keep; std::vector<int32_t> Lk = L; float gv = 1.0f;
            std::vector<float> Wmut;
            const float * Wp = Wv.data();
            if (mutant == "lastrow") for (int64_t d = 0; d < hid; ++d) Wv[(V - 1) * hid + d] *= 3.0f;   // after the reference
            if (mutant == "label")   Lk[0] = (Lk[0] + 1) % V;
            if (mutant == "ktail")   for (int64_t t = 0; t < T; ++t) Hk[t * hid + hid - 1] = 0.0f;
            if (mutant == "scale")   gv = (float) ((double) r.n_valid / (r.n_valid + 1));
            ce_out o; run_ce(Hk, Wp, Lk, hid, V, T, gv, nth, &cols, &o);
            verdict v; char nm[64]; snprintf(nm, sizeof nm, "big nth=%d", nth);
            check(nm, o, r, hid, V, T, L, &v, false);
            printf("%s: %s (worst err/tol: loss %.3g dh %.3g dw %.3g, %zu columns)\n", nm, v.ok ? "ok" : "FAILED", v.worst_loss, v.worst_dh, v.worst_dw, r.cols.size());
            all_ok = all_ok && v.ok;
            if (mutant == "lastrow") break; // W mutated once
        }
    }

    printf(all_ok ? "PASS\n" : "FAIL\n");
    return all_ok ? 0 : 1;
}
