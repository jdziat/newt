// tp_reduce kernels (task 17): the AVX2/F16C paths and the worker pool must be bit-identical to the scalar ggml references.
#include "llama-tp-reduce.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>

static int g_fail = 0;
#define CHECK(c, ...) do { if (!(c)) { printf("  CHECK FAILED line %d: %s ", __LINE__, #c); printf(__VA_ARGS__); printf("\n"); g_fail++; } } while (0)

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main() {
    printf("avx2+f16c: %d\n", (int) tp_reduce::have_avx2_f16c());
    std::mt19937 rng(7);
    // random floats over the whole finite range incl. denormal-in-half, overflow-to-inf, exact ties
    std::vector<float> x;
    for (int i = 0; i < 1000003; i++) {
        uint32_t bits = rng();
        float f;
        switch (i % 5) {
            case 0: memcpy(&f, &bits, 4); if (!std::isfinite(f)) f = 1.0f; break;                       // any exponent
            case 1: f = std::ldexp((float) (rng() & 0xffffff) / 16777216.0f, -(int) (rng() % 30)); break; // half denormals / small
            case 2: f = (float) ((int) (rng() % 131072) - 65536);  break;                               // up to overflow
            case 3: f = (float) ((int) (rng() % 4096) - 2048) / 1024.0f; break;                          // exact half values + ties
            default: f = (float) ((double) rng() / 4294967296.0 * 2.0 - 1.0); break;
        }
        x.push_back(f);
    }
    const size_t n = x.size();
    // F32 -> F16: identical to ggml's scalar conversion (NaN payloads excluded: both reject NaN)
    std::vector<uint16_t> ref(n), got(n);
    tp_reduce::f32_to_f16_scalar(x.data(), ref.data(), n);
    tp_reduce::f32_to_f16(x.data(), got.data(), n);
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) bad += ref[i] != got[i];
    CHECK(bad == 0, "f32->f16 mismatches %zu", bad);
    // F16 -> F32 (all 65536 patterns, incl. denormals/inf; NaNs compared by class)
    std::vector<uint16_t> allh(65536);
    for (int i = 0; i < 65536; i++) allh[i] = (uint16_t) i;
    std::vector<float> fr(65536), fg(65536);
    tp_reduce::f16_to_f32_scalar(allh.data(), fr.data(), 65536);
    tp_reduce::f16_to_f32(allh.data(), fg.data(), 65536);
    bad = 0;
    for (int i = 0; i < 65536; i++) {
        if (std::isnan(fr[i])) { bad += !std::isnan(fg[i]); } else { bad += memcmp(&fr[i], &fg[i], 4) != 0; }
    }
    CHECK(bad == 0, "f16->f32 mismatches %zu", bad);
    // accumulate, odd lengths and offsets
    std::vector<float> a0(n), a1(n);
    for (size_t i = 0; i < n; i++) a0[i] = a1[i] = x[(i * 7) % n] * 0.25f;
    std::vector<uint16_t> hv(n);
    tp_reduce::f32_to_f16_scalar(x.data(), hv.data(), n);
    for (size_t off : { (size_t) 0, (size_t) 3 }) {
        std::vector<float> r0 = a0, r1 = a1;
        const size_t len = n - off - 5;
        tp_reduce::f16_acc_scalar(r0.data() + off, hv.data() + off, len);
        tp_reduce::f16_acc(r1.data() + off, hv.data() + off, len);
        bad = 0;
        for (size_t i = 0; i < n; i++) { if (std::isnan(r0[i])) bad += !std::isnan(r1[i]); else bad += memcmp(&r0[i], &r1[i], 4) != 0; }
        CHECK(bad == 0, "f16_acc mismatches %zu (off %zu)", bad, off);
    }
    {   // f32 acc
        std::vector<float> r0 = a0, r1 = a1;
        for (size_t i = 0; i < n; i++) r0[i] += x[i];
        tp_reduce::f32_acc(r1.data(), x.data(), n);
        bad = 0;
        for (size_t i = 0; i < n; i++) bad += memcmp(&r0[i], &r1[i], 4) != 0;
        CHECK(bad == 0, "f32_acc mismatches");
    }
    // checks: position of the first offender, in every lane and tail position
    for (size_t len : { (size_t) 1, (size_t) 7, (size_t) 8, (size_t) 15, (size_t) 16, (size_t) 17, (size_t) 100, (size_t) 1000 }) {
        for (size_t pos = 0; pos < len; pos += (len > 40 ? 13 : 1)) {
            std::vector<float> f(len, 1.0f);
            f[pos] = 70000.0f;
            CHECK(tp_reduce::first_unrepresentable_f32(f.data(), len) == (int64_t) pos, "unrepr len %zu pos %zu", len, pos);
            f[pos] = NAN;
            CHECK(tp_reduce::first_unrepresentable_f32(f.data(), len) == (int64_t) pos, "unrepr nan");
            CHECK(tp_reduce::first_nonfinite_f32(f.data(), len) == (int64_t) pos, "nonfinite f32 nan");
            f[pos] = -INFINITY;
            CHECK(tp_reduce::first_nonfinite_f32(f.data(), len) == (int64_t) pos, "nonfinite f32 inf");
            f[pos] = 65519.0f;
            CHECK(tp_reduce::first_unrepresentable_f32(f.data(), len) == -1 && tp_reduce::first_nonfinite_f32(f.data(), len) == -1, "65519 is fine");
            f[pos] = -65520.0f;
            CHECK(tp_reduce::first_unrepresentable_f32(f.data(), len) == (int64_t) pos, "-65520 overflows");
            std::vector<uint16_t> h(len, 0x3c00);
            h[pos] = 0x7c00;
            CHECK(tp_reduce::first_nonfinite_half(h.data(), len) == (int64_t) pos, "half inf len %zu pos %zu", len, pos);
            h[pos] = 0xfe01;
            CHECK(tp_reduce::first_nonfinite_half(h.data(), len) == (int64_t) pos, "half nan");
            h[pos] = 0x7bff;
            CHECK(tp_reduce::first_nonfinite_half(h.data(), len) == -1, "max half is finite");
        }
    }
    // the pool: identical results for any thread count; first offender is the lowest index even with two
    for (int th : { 1, 2, 4, 7 }) {
        tp_reduce::pool p(th);
        std::vector<uint16_t> g2(n);
        tp_reduce::f32_to_f16(p, x.data(), g2.data(), n);
        CHECK(memcmp(g2.data(), ref.data(), n * 2) == 0, "pool f32->f16 (%d threads)", th);
        std::vector<float> back(n), backr(n);
        tp_reduce::f16_to_f32(p, ref.data(), back.data(), n);
        tp_reduce::f16_to_f32_scalar(ref.data(), backr.data(), n);
        bad = 0;
        for (size_t i = 0; i < n; i++) { if (std::isnan(backr[i])) bad += !std::isnan(back[i]); else bad += memcmp(&backr[i], &back[i], 4) != 0; }
        CHECK(bad == 0, "pool f16->f32 (%d threads)", th);
        std::vector<float> f(n, 0.5f);
        f[n - 1] = 1e9f; f[n / 2 + 3] = 1e9f;
        CHECK(tp_reduce::first_unrepresentable_f32(p, f.data(), n) == (int64_t) (n / 2 + 3), "pool first offender");
        f[n / 2 + 3] = 0.5f; f[n - 1] = 0.5f;
        CHECK(tp_reduce::first_unrepresentable_f32(p, f.data(), n) == -1, "pool clean");
        for (int rep = 0; rep < 2000; rep++) { tp_reduce::f32_to_f16(p, x.data(), g2.data(), n); }   // pool reuse / races
        CHECK(memcmp(g2.data(), ref.data(), n * 2) == 0, "pool reuse");
    }
    // speed (1M elements = 2 MB F16)
    {
        std::vector<uint16_t> h(n); std::vector<float> d(n, 0.f);
        const int R = 50;
        double t0 = now_ms(); for (int i = 0; i < R; i++) tp_reduce::f32_to_f16_scalar(x.data(), h.data(), n); const double s1 = (now_ms() - t0) / R;
        t0 = now_ms(); for (int i = 0; i < R; i++) tp_reduce::f32_to_f16(x.data(), h.data(), n); const double v1 = (now_ms() - t0) / R;
        tp_reduce::pool p(4);
        t0 = now_ms(); for (int i = 0; i < R; i++) tp_reduce::f32_to_f16(p, x.data(), h.data(), n); const double m1 = (now_ms() - t0) / R;
        t0 = now_ms(); for (int i = 0; i < R; i++) tp_reduce::f16_acc_scalar(d.data(), ref.data(), n); const double s2 = (now_ms() - t0) / R;
        t0 = now_ms(); for (int i = 0; i < R; i++) tp_reduce::f16_acc(d.data(), ref.data(), n); const double v2 = (now_ms() - t0) / R;
        printf("1M elems: f32->f16 scalar %.3f ms, avx2 %.3f ms, 4 threads %.3f ms | f16 acc scalar %.3f ms, avx2 %.3f ms\n", s1, v1, m1, s2, v2);
    }
    // ---- q8 wire: AVX2 vs scalar bit-identical, error bound, tails, specials, pool ----
    {
        const size_t N = 100003; // not a block multiple
        std::vector<float> v(N);
        for (size_t i = 0; i < N; i++) {
            // heavy-tailed + exact zeros + tiny blocks (scale underflows in F16) + big blocks
            const size_t blk = i / 32;
            float f = (float) ((double) rng() / 4294967296.0 * 2.0 - 1.0) * (blk % 7 == 0 ? 1e-9f : blk % 5 == 0 ? 3000.0f : 1.0f);
            v[i] = blk % 11 == 0 ? 0.0f : f;
        }
        std::vector<uint8_t> qs(tp_reduce::q8_bytes(N)), qv(tp_reduce::q8_bytes(N)), qp(tp_reduce::q8_bytes(N));
        const bool oks = tp_reduce::q8_quantize_scalar(v.data(), qs.data(), N);
        const bool okv = tp_reduce::q8_quantize(v.data(), qv.data(), N);
        tp_reduce::pool p4(4);
        const bool okp = tp_reduce::q8_quantize(p4, v.data(), qp.data(), N);
        CHECK(oks && okv && okp, "finite input must quantise");
        CHECK(qs == qv, "q8 quantise: avx2 differs from the scalar reference");
        CHECK(qs == qp, "q8 quantise: pool differs from the single thread");
        // dequantise-accumulate: avx2 == scalar, and each element within amax/254 (+ clamp slack) of the input
        std::vector<float> d0(N, 0.0f), d1(N, 0.0f);
        tp_reduce::q8_acc_scalar(d0.data(), qs.data(), N);
        tp_reduce::q8_acc(d1.data(), qs.data(), N);
        CHECK(memcmp(d0.data(), d1.data(), N * 4) == 0, "q8 acc: avx2 differs from the scalar reference");
        size_t viol = 0;
        double e2 = 0, r2 = 0;
        for (size_t b = 0; b < N; b += 32) {
            float amax = 0;
            for (size_t j = b; j < std::min(N, b + 32); j++) amax = std::max(amax, std::fabs(v[j]));
            for (size_t j = b; j < std::min(N, b + 32); j++) {
                viol += std::fabs(d0[j] - v[j]) > amax / 254.0f * 1.002f + 4e-6f /* a block with amax < 3.8e-6 has an F16 scale that underflows to 0: it reads back as zeros */;
                e2 += (double) (d0[j] - v[j]) * (d0[j] - v[j]);
                r2 += (double) v[j] * v[j];
            }
        }
        printf("q8 round trip: relative L2 error %.3e, bound violations %zu\n", std::sqrt(e2 / r2), viol);
        CHECK(viol == 0, "q8 error bound violated %zu times", viol);
        CHECK(std::sqrt(e2 / r2) < 5e-3, "q8 relative error");
        // accumulation adds (not overwrites)
        std::vector<float> d2(N, 1.0f);
        tp_reduce::q8_acc(d2.data(), qs.data(), N);
        for (size_t i = 0; i < N; i += 997) CHECK(d2[i] == 1.0f + d0[i], "acc at %zu", i);
        // a non-finite or out-of-range value is reported (and the other blocks stay valid)
        for (float bad : { std::nanf(""), INFINITY, 1e9f }) {
            std::vector<float> w(96, 0.5f);
            w[40] = bad;
            std::vector<uint8_t> q(tp_reduce::q8_bytes(96)), q2(tp_reduce::q8_bytes(96));
            CHECK(!tp_reduce::q8_quantize(w.data(), q.data(), 96), "bad value %g must be reported", bad);
            CHECK(!tp_reduce::q8_quantize_scalar(w.data(), q2.data(), 96), "scalar: bad value %g must be reported", bad);
        }
        // all zeros: scale 0, nothing divides by it
        std::vector<float> z(64, 0.0f), zo(64, 5.0f);
        std::vector<uint8_t> zq(tp_reduce::q8_bytes(64));
        CHECK(tp_reduce::q8_quantize(z.data(), zq.data(), 64), "zero block quantises");
        tp_reduce::q8_acc(zo.data(), zq.data(), 64);
        for (float f : zo) CHECK(f == 5.0f, "zero block must add nothing");
    }
    printf(g_fail ? "FAILED (%d)\n" : "OK\n", g_fail);
    return g_fail != 0;
}
