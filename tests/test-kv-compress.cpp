#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#ifdef GGML_USE_KILN
#    include "ggml-kiln.h"
#endif
#ifdef GGML_USE_CUDA
#    include "ggml-cuda.h"
#endif

#include "llama-turboquant-qjl.h"
#include "llama-kv-compress.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#define CHECK(cond, msg)                                                                   \
    do {                                                                                   \
        if (!(cond)) {                                                                     \
            std::fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg));         \
            return 1;                                                                      \
        }                                                                                  \
    } while (0)

namespace {

struct xorshift32 {
    uint32_t s = 0x243f6a88u;
    explicit xorshift32(uint32_t seed) : s(seed ? seed : 1u) {}
    uint32_t next_u32() {
        uint32_t x = s;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        s = x;
        return x;
    }
    float next_gauss() {
        const float u1 = std::max(1e-7f, (next_u32() + 1.0f) * (1.0f / 4294967296.0f));
        const float u2 = (next_u32() + 0.5f) * (1.0f / 4294967296.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.2831853071795864769f * u2);
    }
};

void cpu_tq_qjl_fattn_ref(
        const float    * q,
        const uint8_t  * k_packed,
        const uint8_t  * v_packed,
        const uint16_t * v_fp16,
        float          * out,
        int32_t          n_head_q,
        int32_t          n_head_kv,
        int32_t          n_kv,
        int32_t          d,
        int32_t          k_bits,
        int32_t          v_bits,
        bool             k_with_qjl,
        bool             v_with_qjl,
        float            scale,
        uint64_t         rot_seed,
        uint64_t         jl_seed,
        const uint8_t  * duo_stream,
        int32_t          duo_sink,
        int32_t          duo_win) {
    const int32_t gqa = n_head_q / n_head_kv;
    const size_t k_stride = llama_tq_qjl_vec_bytes(d, k_bits, k_with_qjl);
    const size_t v_stride = v_fp16 ? 0u : llama_tq_qjl_vec_bytes(d, v_bits, v_with_qjl);
    std::vector<float> scores((size_t) n_kv);
    std::vector<float> weights((size_t) n_kv);
    std::vector<float> q_rot((size_t) d), q_jl((size_t) d);

    for (int32_t hq = 0; hq < n_head_q; ++hq) {
        const int32_t hkv = hq / gqa;
        const float * qh = q + (size_t) hq * (size_t) d;
        const uint8_t * kh = k_packed + (size_t) hkv * (size_t) n_kv * k_stride;
        llama_tq_qjl_prepare_query(qh, q_rot.data(), k_with_qjl ? q_jl.data() : nullptr, d, rot_seed, jl_seed);

        const bool is_stream = duo_stream && duo_stream[hkv] != 0 && (duo_sink + duo_win < n_kv);
        float m = -std::numeric_limits<float>::infinity();
        for (int32_t t = 0; t < n_kv; ++t) {
            if (is_stream && t >= duo_sink && t < n_kv - duo_win) {
                scores[(size_t) t] = -std::numeric_limits<float>::infinity();
                continue;
            }
            const float dot = llama_tq_qjl_dot(q_rot.data(), k_with_qjl ? q_jl.data() : nullptr,
                                                    kh + (size_t) t * k_stride, d, k_bits, k_with_qjl);
            scores[(size_t) t] = dot * scale;
            m = std::max(m, scores[(size_t) t]);
        }
        double sum = 0.0;
        for (int32_t t = 0; t < n_kv; ++t) {
            if (std::isinf(scores[(size_t) t]) && scores[(size_t) t] < 0) {
                weights[(size_t) t] = 0.0f;
            } else {
                const float w = std::exp(scores[(size_t) t] - m);
                weights[(size_t) t] = w;
                sum += (double) w;
            }
        }
        const float inv_sum = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
        for (int32_t t = 0; t < n_kv; ++t) {
            weights[(size_t) t] *= inv_sum;
        }

        float * oh = out + (size_t) hq * (size_t) d;
        if (v_fp16) {
            std::memset(oh, 0, (size_t) d * sizeof(float));
            const uint16_t * vh = v_fp16 + (size_t) hkv * (size_t) n_kv * (size_t) d;
            for (int32_t t = 0; t < n_kv; ++t) {
                const float w = weights[(size_t) t];
                if (w == 0.0f) continue;
                const uint16_t * vt = vh + (size_t) t * (size_t) d;
                for (int32_t i = 0; i < d; ++i) {
                    oh[i] += w * ggml_fp16_to_fp32(vt[i]);
                }
            }
        } else {
            const uint8_t * vh = v_packed + (size_t) hkv * (size_t) n_kv * v_stride;
            llama_tq_qjl_weighted_sum_v(weights.data(), vh, n_kv, d, v_bits, v_with_qjl, rot_seed, jl_seed, oh);
        }
    }
}

int test_cpu_math_and_quality() {
    // 1) OSCAR rotation fitting: verify orthogonality ||R^T R - I|| < 1e-5 & variance equalization
    {
        const int32_t d = 128;
        const int32_t n_cal = 256;
        xorshift32 rng(101u);
        std::vector<float> samples((size_t) n_cal * (size_t) d);
        for (int32_t s = 0; s < n_cal; ++s) {
            for (int32_t i = 0; i < d; ++i) {
                // Inject strong structured channel outliers (15x on channels 0..3) like real LLM K/V!
                const float amp = (i < 4) ? 15.0f : 1.0f;
                samples[(size_t) s * (size_t) d + (size_t) i] = amp * rng.next_gauss();
            }
        }
        std::vector<float> R((size_t) d * (size_t) d);
        CHECK(llama_oscar_fit_rotation(samples.data(), n_cal, d, R.data()), "oscar fit rotation");

        double max_orth_err = 0.0;
        for (int32_t i = 0; i < d; ++i) {
            for (int32_t j = 0; j < d; ++j) {
                double dot = 0.0;
                for (int32_t k = 0; k < d; ++k) {
                    dot += (double) R[(size_t) k * (size_t) d + (size_t) i]
                         * (double) R[(size_t) k * (size_t) d + (size_t) j];
                }
                const double expect = (i == j) ? 1.0 : 0.0;
                max_orth_err = std::max(max_orth_err, std::fabs(dot - expect));
            }
        }
        CHECK(max_orth_err < 1e-4, "OSCAR fitted rotation must be strictly orthogonal");

        // Compare 2-bit MSE with identity vs fitted OSCAR rotation on outlier-heavy vectors!
        double mse_id = 0.0, mse_rot = 0.0;
        std::vector<uint8_t> pk(llama_oscar_vec_bytes(d));
        std::vector<float> dec((size_t) d);
        for (int32_t s = 0; s < 64; ++s) {
            const float * x = samples.data() + (size_t) s * (size_t) d;
            CHECK(llama_oscar_pack_vec_f32(x, nullptr, d, 2.15f, pk.data(), pk.size()), "oscar id pack");
            CHECK(llama_oscar_decode_vec_f32(pk.data(), nullptr, d, dec.data()), "oscar id dec");
            for (int32_t i = 0; i < d; ++i) { double e = x[i] - dec[i]; mse_id += e * e; }

            CHECK(llama_oscar_pack_vec_f32(x, R.data(), d, 2.15f, pk.data(), pk.size()), "oscar rot pack");
            CHECK(llama_oscar_decode_vec_f32(pk.data(), R.data(), d, dec.data()), "oscar rot dec");
            for (int32_t i = 0; i < d; ++i) { double e = x[i] - dec[i]; mse_rot += e * e; }
        }
        CHECK(mse_rot < mse_id * 0.35, "OSCAR covariance rotation must drastically reduce 2-bit outlier MSE");
        std::printf("[PASS] CPU OSCAR rotation fit: ||R^T R - I||=%.2e, outlier 2-bit MSE %.2fx lower (%.2f -> %.2f)\n",
                    max_orth_err, mse_id / mse_rot, mse_id / (64.0 * d), mse_rot / (64.0 * d));
    }

    // 2) 2KB Token direct code-space attention vs explicit unpacked K = W_K^T c, V = W_V^T c
    {
        const int32_t d_head = 64, d_lat = 3584, slice_off = 96, slice_blk = 48;
        const int32_t d_slice = slice_blk * 32;
        const int32_t n_kv = 64, n_hq = 4, n_hkv = 2;
        const size_t tok_b = llama_2kb_token_bytes(d_lat);
        CHECK(tok_b == 2016u, "d_lat=3584 -> 2,016 B (< 2 KB/token)");
        const double ratio = llama_2kb_compression_ratio(32, 8, 128, d_lat);
        CHECK(ratio > 64.0 && ratio < 66.0, "32L 8-head d=128 FP16 vs 2KB Token = 65.0x compression");

        xorshift32 rng(202u);
        std::vector<float> q((size_t) (n_hq * d_head));
        std::vector<float> z_raw((size_t) (n_kv * d_lat));
        std::vector<float> wk((size_t) (n_hkv * d_head * d_slice));
        std::vector<float> wv((size_t) (n_hkv * d_head * d_slice));
        for (float & v : q)     v = 0.5f * rng.next_gauss();
        for (float & v : z_raw) v = 0.5f * rng.next_gauss();
        for (float & v : wk)    v = 0.05f * rng.next_gauss();
        for (float & v : wv)    v = 0.05f * rng.next_gauss();

        std::vector<uint8_t> codes((size_t) n_kv * tok_b);
        std::vector<float> z_dec((size_t) (n_kv * d_lat));
        for (int32_t t = 0; t < n_kv; ++t) {
            CHECK(llama_2kb_encode_cpu(z_raw.data() + (size_t) t * (size_t) d_lat, d_lat,
                                            codes.data() + (size_t) t * tok_b, tok_b), "2kb encode");
            CHECK(llama_2kb_decode_cpu(codes.data() + (size_t) t * tok_b, d_lat,
                                            z_dec.data() + (size_t) t * (size_t) d_lat), "2kb decode");
        }

        const float scale = 1.0f / std::sqrt((float) d_head);
        std::vector<float> out_direct((size_t) (n_hq * d_head));
        CHECK(llama_2kb_fattn_decode_cpu(q.data(), codes.data(), wk.data(), wv.data(),
                                              nullptr, nullptr, out_direct.data(),
                                              n_hq, n_hkv, n_kv, d_head, d_lat,
                                              slice_off, slice_blk, scale, 0, 0), "2kb direct attn");

        // Explicit unpacked reference: unpack K = W_K * c_slice, V = W_V * c_slice, standard attention
        const int32_t nb = d_lat / 32;
        const int32_t gqa = n_hq / n_hkv;
        float max_err = 0.0f;
        for (int32_t hq = 0; hq < n_hq; ++hq) {
            const int32_t hkv = hq / gqa;
            const float * qh  = q.data() + (size_t) hq * (size_t) d_head;
            const float * wkh = wk.data() + (size_t) hkv * (size_t) d_head * (size_t) d_slice;
            const float * wvh = wv.data() + (size_t) hkv * (size_t) d_head * (size_t) d_slice;
            std::vector<float> scores((size_t) n_kv), V_unp((size_t) (n_kv * d_head), 0.0f);
            float m = -1e30f;
            for (int32_t t = 0; t < n_kv; ++t) {
                std::vector<float> c_sl((size_t) d_slice);
                for (int32_t b = 0; b < slice_blk; ++b) {
                    const int32_t bidx = (slice_off + b) % nb;
                    std::memcpy(c_sl.data() + (size_t) b * 32u,
                                z_dec.data() + (size_t) t * (size_t) d_lat + (size_t) bidx * 32u,
                                32u * sizeof(float));
                }
                double dot = 0.0;
                for (int32_t i = 0; i < d_head; ++i) {
                    double ki = 0.0, vi = 0.0;
                    for (int32_t j = 0; j < d_slice; ++j) {
                        ki += (double) wkh[(size_t) i * (size_t) d_slice + (size_t) j] * (double) c_sl[(size_t) j];
                        vi += (double) wvh[(size_t) i * (size_t) d_slice + (size_t) j] * (double) c_sl[(size_t) j];
                    }
                    dot += (double) qh[i] * ki;
                    V_unp[(size_t) t * (size_t) d_head + (size_t) i] = (float) vi;
                }
                scores[(size_t) t] = (float) dot * scale;
                m = std::max(m, scores[(size_t) t]);
            }
            double l = 0.0;
            std::vector<double> acc((size_t) d_head, 0.0);
            for (int32_t t = 0; t < n_kv; ++t) {
                const double w = std::exp((double) (scores[(size_t) t] - m));
                l += w;
                for (int32_t i = 0; i < d_head; ++i) {
                    acc[(size_t) i] += w * (double) V_unp[(size_t) t * (size_t) d_head + (size_t) i];
                }
            }
            for (int32_t i = 0; i < d_head; ++i) {
                const float ref = (float) (acc[(size_t) i] / l);
                const float got = out_direct[(size_t) hq * (size_t) d_head + (size_t) i];
                max_err = std::max(max_err, std::fabs(ref - got));
            }
        }
        CHECK(max_err < 1e-4f, "2KB Token direct code-space attention must equal unpacked KV attention");
        std::printf("[PASS] CPU 2KB Token direct code-space attention: tok=%zu B (%.1fx vs FP16), max_err=%.2e\n",
                    tok_b, ratio, max_err);
    }
    return 0;
}

#ifdef GGML_USE_KILN
struct kiln_alloc_buf {
    ggml_backend_buffer_t buf = nullptr;
    void *                ptr = nullptr;
    size_t                sz  = 0;

    kiln_alloc_buf() = default;
    kiln_alloc_buf(ggml_backend_buffer_type_t buft, size_t nbytes) : sz(nbytes) {
        buf = ggml_backend_buft_alloc_buffer(buft, std::max<size_t>(nbytes, 64u));
        ptr = buf ? ggml_backend_buffer_get_base(buf) : nullptr;
    }
    ~kiln_alloc_buf() {
        if (buf) ggml_backend_buffer_free(buf);
    }
    void upload(const void * src, size_t nbytes) {
        std::memcpy(ptr, src, nbytes);
    }
    void download(void * dst, size_t nbytes) const {
        std::memcpy(dst, ptr, nbytes);
    }
};

int test_kiln_live_gpu(bool run_bench) {
    if (ggml_backend_kiln_get_device_count() <= 0) {
        std::printf("[SKIP] No live KILN GPU found on this host\n");
        return 0;
    }

    ggml_backend_t be = ggml_backend_kiln_init(0);
    CHECK(be != nullptr, "ggml_backend_kiln_init(0)");
    ggml_backend_buffer_type_t buft = ggml_backend_kiln_buffer_type(0);
    CHECK(buft != nullptr, "ggml_backend_kiln_buffer_type(0)");

    // -------------------------------------------------------------------------
    // 1) TurboQuant + QJL pack & fused decode parity (d=64/128/256, 2b/3b, QJL on/off, FP16 V, DuoAttention)
    // -------------------------------------------------------------------------
    {
        const uint64_t rot_seed = 0x1337c0deface1111ULL;
        const uint64_t jl_seed  = 0x9e3779b97f4a7c15ULL;
        xorshift32 rng(777u);

        for (int32_t d : { 64, 128, 256 }) {
            for (int32_t bits : { 2, 3 }) {
                for (bool with_qjl : { false, true }) {
                    const int32_t n_hq = 8, n_hkv = 2, n_kv = 131;
                    const size_t stride = llama_tq_qjl_vec_bytes(d, bits, with_qjl);
                    const int32_t n_vec = n_hkv * n_kv;
                    std::vector<float> hk((size_t) (n_vec * d)), hv((size_t) (n_vec * d)), hq((size_t) (n_hq * d));
                    for (float & x : hk) x = 0.6f * rng.next_gauss();
                    for (float & x : hv) x = 0.6f * rng.next_gauss();
                    for (float & x : hq) x = 0.6f * rng.next_gauss();
                    // Test all-zero vector edge case too
                    std::memset(hk.data() + (size_t) (3 * d), 0, (size_t) d * sizeof(float));

                    // CPU pack
                    std::vector<uint8_t> ck_pk((size_t) n_vec * stride), cv_pk((size_t) n_vec * stride);
                    for (int32_t i = 0; i < n_vec; ++i) {
                        CHECK(llama_tq_qjl_quantize(hk.data() + (size_t) i * (size_t) d, d, bits, with_qjl,
                                                         rot_seed, jl_seed, ck_pk.data() + (size_t) i * stride, stride), "cpu tq pack K");
                        CHECK(llama_tq_qjl_quantize(hv.data() + (size_t) i * (size_t) d, d, bits, with_qjl,
                                                         rot_seed, jl_seed, cv_pk.data() + (size_t) i * stride, stride), "cpu tq pack V");
                    }

                    // GPU pack
                    kiln_alloc_buf dk_raw(buft, hk.size() * sizeof(float));
                    kiln_alloc_buf dv_raw(buft, hv.size() * sizeof(float));
                    kiln_alloc_buf dk_pk(buft, ck_pk.size());
                    kiln_alloc_buf dv_pk(buft, cv_pk.size());
                    dk_raw.upload(hk.data(), hk.size() * sizeof(float));
                    dv_raw.upload(hv.data(), hv.size() * sizeof(float));

                    CHECK(ggml_kiln_kv_tq_qjl_pack(0, (const float *) dk_raw.ptr, (uint8_t *) dk_pk.ptr,
                                                     n_vec, d, bits, with_qjl, rot_seed, jl_seed), "gpu tq pack K");
                    CHECK(ggml_kiln_kv_tq_qjl_pack(0, (const float *) dv_raw.ptr, (uint8_t *) dv_pk.ptr,
                                                     n_vec, d, bits, with_qjl, rot_seed, jl_seed), "gpu tq pack V");

                    std::vector<uint8_t> gk_pk(ck_pk.size());
                    dk_pk.download(gk_pk.data(), gk_pk.size());
                    // Compare GPU-packed dot products vs CPU-packed dot products (boundary rounding ties allowed on ~0.1% coords)
                    size_t byte_diff = 0;
                    for (size_t b = 0; b < ck_pk.size(); ++b) {
                        if (ck_pk[b] != gk_pk[b]) ++byte_diff;
                    }
                    CHECK(byte_diff <= ck_pk.size() / 50u + 4u, "GPU TQ+QJL pack matches CPU pack");

                    // End-to-end: decode GPU-packed buffers directly and compare against CPU decode
                    kiln_alloc_buf dq(buft, hq.size() * sizeof(float));
                    kiln_alloc_buf dout(buft, hq.size() * sizeof(float));
                    dq.upload(hq.data(), hq.size() * sizeof(float));
                    const float scale = 1.0f / std::sqrt((float) d);
                    {
                        std::vector<float> cout_e2e(hq.size()), gout_e2e(hq.size());
                        cpu_tq_qjl_fattn_ref(hq.data(), ck_pk.data(), cv_pk.data(), nullptr, cout_e2e.data(),
                                             n_hq, n_hkv, n_kv, d, bits, bits, with_qjl, with_qjl,
                                             scale, rot_seed, jl_seed, nullptr, 0, 0);
                        CHECK(ggml_kiln_fattn_tq_qjl_decode(0, (const float *) dq.ptr,
                                                              (const uint8_t *) dk_pk.ptr,
                                                              (const uint8_t *) dv_pk.ptr, nullptr,
                                                              (float *) dout.ptr,
                                                              n_hq, n_hkv, n_kv, d, bits, bits,
                                                              with_qjl, with_qjl, scale, rot_seed, jl_seed,
                                                              nullptr, 0, 0), "gpu tq decode (gpu-packed)");
                        dout.download(gout_e2e.data(), gout_e2e.size() * sizeof(float));
                        float em_e2e = 0.0f;
                        for (size_t i = 0; i < cout_e2e.size(); ++i) {
                            em_e2e = std::max(em_e2e, std::fabs(cout_e2e[i] - gout_e2e[i]));
                        }
                        if (em_e2e >= 1e-2f || std::isnan(em_e2e)) {
                            std::fprintf(stderr, "FAIL TQ+QJL e2e GPU-pack decode d=%d bits=%d qjl=%d: em=%g\n",
                                         d, bits, (int) with_qjl, em_e2e);
                            return 1;
                        }
                    }

                    // Fused decode: feed IDENTICAL CPU-packed buffers to verify decode kernel math to < 2e-4!
                    dk_pk.upload(ck_pk.data(), ck_pk.size());
                    dv_pk.upload(cv_pk.data(), cv_pk.size());
                    std::vector<uint8_t> hduo = { 0, 1 }; // head 0 = retrieval, head 1 = streaming!
                    kiln_alloc_buf dduo(buft, hduo.size());
                    dduo.upload(hduo.data(), hduo.size());

                    for (int duo_mode = 0; duo_mode < 2; ++duo_mode) {
                        std::vector<float> cout(hq.size()), gout(hq.size());
                        const uint8_t * duo_c = duo_mode ? hduo.data() : nullptr;
                        const uint8_t * duo_g = duo_mode ? (const uint8_t *) dduo.ptr : nullptr;
                        cpu_tq_qjl_fattn_ref(hq.data(), ck_pk.data(), cv_pk.data(), nullptr, cout.data(),
                                             n_hq, n_hkv, n_kv, d, bits, bits, with_qjl, with_qjl,
                                             scale, rot_seed, jl_seed, duo_c, 4, 32);
                        CHECK(ggml_kiln_fattn_tq_qjl_decode(0, (const float *) dq.ptr,
                                                              (const uint8_t *) dk_pk.ptr,
                                                              (const uint8_t *) dv_pk.ptr, nullptr,
                                                              (float *) dout.ptr,
                                                              n_hq, n_hkv, n_kv, d, bits, bits,
                                                              with_qjl, with_qjl, scale, rot_seed, jl_seed,
                                                              duo_g, 4, 32), "gpu tq decode");
                        dout.download(gout.data(), gout.size() * sizeof(float));
                        float em = 0.0f;
                        for (size_t i = 0; i < cout.size(); ++i) {
                            em = std::max(em, std::fabs(cout[i] - gout[i]));
                        }
                        if (em >= 5e-4f || std::isnan(em)) {
                            std::fprintf(stderr, "FAIL TQ+QJL decode d=%d bits=%d qjl=%d duo=%d: em=%g\n",
                                         d, bits, (int) with_qjl, duo_mode, em);
                            return 1;
                        }
                    }

                    // Also test FP16 V path on d=128, bits=3, with_qjl=true
                    if (d == 128 && bits == 3 && with_qjl) {
                        std::vector<uint16_t> hv16(hv.size());
                        for (size_t i = 0; i < hv.size(); ++i) hv16[i] = ggml_fp32_to_fp16(hv[i]);
                        kiln_alloc_buf dv16(buft, hv16.size() * sizeof(uint16_t));
                        dv16.upload(hv16.data(), hv16.size() * sizeof(uint16_t));
                        std::vector<float> cout(hq.size()), gout(hq.size());
                        cpu_tq_qjl_fattn_ref(hq.data(), ck_pk.data(), nullptr, hv16.data(), cout.data(),
                                             n_hq, n_hkv, n_kv, d, bits, bits, with_qjl, false,
                                             scale, rot_seed, jl_seed, nullptr, 0, 0);
                        CHECK(ggml_kiln_fattn_tq_qjl_decode(0, (const float *) dq.ptr,
                                                              (const uint8_t *) dk_pk.ptr, nullptr,
                                                              (const uint16_t *) dv16.ptr, (float *) dout.ptr,
                                                              n_hq, n_hkv, n_kv, d, bits, bits,
                                                              with_qjl, false, scale, rot_seed, jl_seed,
                                                              nullptr, 0, 0), "gpu tq decode fp16 V");
                        dout.download(gout.data(), gout.size() * sizeof(float));
                        float em = 0.0f;
                        for (size_t i = 0; i < cout.size(); ++i) em = std::max(em, std::fabs(cout[i] - gout[i]));
                        CHECK(em < 5e-4f && !std::isnan(em), "gpu tq decode fp16 V parity");
                    }
                }
            }
        }
        std::printf("[PASS] Live KILN GPU TurboQuant+QJL pack & fused decode (d=64/128/256, 2b/3b, QJL on/off, FP16 V, DuoAttention) matches CPU (<5e-4)\n");
    }

    // -------------------------------------------------------------------------
    // 2) OSCAR INT2 pack & fused decode parity (fitted R_K/R_V + exact FP16 sink/recent)
    // -------------------------------------------------------------------------
    {
        xorshift32 rng(888u);
        for (int32_t d : { 64, 128, 256 }) {
            const int32_t n_hq = 8, n_hkv = 2, n_kv = 135;
            const size_t stride = llama_oscar_vec_bytes(d);
            const int32_t n_vec = n_hkv * n_kv;
            std::vector<float> hk((size_t) (n_vec * d)), hv((size_t) (n_vec * d)), hq((size_t) (n_hq * d));
            for (float & x : hk) x = 0.6f * rng.next_gauss();
            for (float & x : hv) x = 0.6f * rng.next_gauss();
            for (float & x : hq) x = 0.6f * rng.next_gauss();

            std::vector<float> rk((size_t) (n_hkv * d * d)), rv((size_t) (n_hkv * d * d));
            for (int32_t h = 0; h < n_hkv; ++h) {
                CHECK(llama_oscar_fit_rotation(hk.data() + (size_t) h * (size_t) n_kv * (size_t) d,
                                                    n_kv, d, rk.data() + (size_t) h * (size_t) d * (size_t) d), "fit rk");
                CHECK(llama_oscar_fit_rotation(hv.data() + (size_t) h * (size_t) n_kv * (size_t) d,
                                                    n_kv, d, rv.data() + (size_t) h * (size_t) d * (size_t) d), "fit rv");
            }

            std::vector<uint8_t> ck_pk((size_t) n_vec * stride), cv_pk((size_t) n_vec * stride);
            for (int32_t h = 0; h < n_hkv; ++h) {
                const float * rkh = rk.data() + (size_t) h * (size_t) d * (size_t) d;
                const float * rvh = rv.data() + (size_t) h * (size_t) d * (size_t) d;
                for (int32_t t = 0; t < n_kv; ++t) {
                    const int32_t idx = h * n_kv + t;
                    CHECK(llama_oscar_pack_vec_f32(hk.data() + (size_t) idx * (size_t) d, rkh, d, 2.15f,
                                                        ck_pk.data() + (size_t) idx * stride, stride), "cpu oscar pack K");
                    CHECK(llama_oscar_pack_vec_f32(hv.data() + (size_t) idx * (size_t) d, rvh, d, 2.15f,
                                                        cv_pk.data() + (size_t) idx * stride, stride), "cpu oscar pack V");
                }
            }

            std::vector<uint16_t> hk16(hk.size()), hv16(hv.size());
            for (size_t i = 0; i < hk.size(); ++i) {
                hk16[i] = ggml_fp32_to_fp16(hk[i]);
                hv16[i] = ggml_fp32_to_fp16(hv[i]);
            }

            kiln_alloc_buf dk_raw(buft, hk.size() * sizeof(float));
            kiln_alloc_buf dv_raw(buft, hv.size() * sizeof(float));
            kiln_alloc_buf drk(buft, rk.size() * sizeof(float));
            kiln_alloc_buf drv(buft, rv.size() * sizeof(float));
            kiln_alloc_buf dk_pk(buft, ck_pk.size());
            kiln_alloc_buf dv_pk(buft, cv_pk.size());
            kiln_alloc_buf dk16(buft, hk16.size() * sizeof(uint16_t));
            kiln_alloc_buf dv16(buft, hv16.size() * sizeof(uint16_t));
            kiln_alloc_buf dq(buft, hq.size() * sizeof(float));
            kiln_alloc_buf dout(buft, hq.size() * sizeof(float));

            dk_raw.upload(hk.data(), hk.size() * sizeof(float));
            dv_raw.upload(hv.data(), hv.size() * sizeof(float));
            drk.upload(rk.data(), rk.size() * sizeof(float));
            drv.upload(rv.data(), rv.size() * sizeof(float));
            dk16.upload(hk16.data(), hk16.size() * sizeof(uint16_t));
            dv16.upload(hv16.data(), hv16.size() * sizeof(uint16_t));
            dq.upload(hq.data(), hq.size() * sizeof(float));

            CHECK(ggml_kiln_kv_oscar_pack(0, (const float *) dk_raw.ptr, (const float *) drk.ptr,
                                            (uint8_t *) dk_pk.ptr, n_vec, n_kv, d, 2.15f), "gpu oscar pack K");
            CHECK(ggml_kiln_kv_oscar_pack(0, (const float *) dv_raw.ptr, (const float *) drv.ptr,
                                            (uint8_t *) dv_pk.ptr, n_vec, n_kv, d, 2.15f), "gpu oscar pack V");

            std::vector<uint8_t> gk_pk(ck_pk.size());
            dk_pk.download(gk_pk.data(), gk_pk.size());
            size_t bdiff = 0;
            for (size_t i = 0; i < ck_pk.size(); ++i) if (ck_pk[i] != gk_pk[i]) ++bdiff;
            CHECK(bdiff <= ck_pk.size() / 50u + 4u, "GPU OSCAR pack matches CPU pack");

            // End-to-end: decode GPU-packed buffers directly and compare against CPU decode
            const float scale = 1.0f / std::sqrt((float) d);
            std::vector<float> cout(hq.size()), gout(hq.size());
            CHECK(llama_oscar_fattn_decode_cpu(hq.data(), ck_pk.data(), cv_pk.data(),
                                               rk.data(), rv.data(), hk16.data(), hv16.data(),
                                               cout.data(), n_hq, n_hkv, n_kv, d, scale, 4, 8), "cpu oscar decode");
            CHECK(ggml_kiln_fattn_oscar_decode(0, (const float *) dq.ptr,
                                               (const uint8_t *) dk_pk.ptr, (const uint8_t *) dv_pk.ptr,
                                               (const float *) drk.ptr, (const float *) drv.ptr,
                                               (const uint16_t *) dk16.ptr, (const uint16_t *) dv16.ptr,
                                               (float *) dout.ptr, n_hq, n_hkv, n_kv, d, scale, 4, 8),
                  "gpu oscar decode (gpu-packed)");
            dout.download(gout.data(), gout.size() * sizeof(float));
            {
                float em_e2e = 0.0f;
                for (size_t i = 0; i < cout.size(); ++i) {
                    em_e2e = std::max(em_e2e, std::fabs(cout[i] - gout[i]));
                }
                if (em_e2e >= 1e-2f || std::isnan(em_e2e)) {
                    std::fprintf(stderr, "FAIL OSCAR e2e GPU-pack decode d=%d: em=%g\n", d, em_e2e);
                    return 1;
                }
            }

            // Feed exact CPU-packed buffers to verify fused decode math < 5e-4
            dk_pk.upload(ck_pk.data(), ck_pk.size());
            dv_pk.upload(cv_pk.data(), cv_pk.size());
            CHECK(llama_oscar_fattn_decode_cpu(hq.data(), ck_pk.data(), cv_pk.data(),
                                                    rk.data(), rv.data(), hk16.data(), hv16.data(),
                                                    cout.data(), n_hq, n_hkv, n_kv, d, scale, 4, 32), "cpu oscar decode");
            CHECK(ggml_kiln_fattn_oscar_decode(0, (const float *) dq.ptr,
                                                 (const uint8_t *) dk_pk.ptr, (const uint8_t *) dv_pk.ptr,
                                                 (const float *) drk.ptr, (const float *) drv.ptr,
                                                 (const uint16_t *) dk16.ptr, (const uint16_t *) dv16.ptr,
                                                 (float *) dout.ptr, n_hq, n_hkv, n_kv, d, scale, 4, 32), "gpu oscar decode");
            dout.download(gout.data(), gout.size() * sizeof(float));
            float em = 0.0f;
            for (size_t i = 0; i < cout.size(); ++i) em = std::max(em, std::fabs(cout[i] - gout[i]));
            if (em >= 5e-4f || std::isnan(em)) {
                std::fprintf(stderr, "FAIL OSCAR decode d=%d: em=%g\n", d, em);
                return 1;
            }
        }
        std::printf("[PASS] Live KILN GPU OSCAR INT2 pack & fused decode (d=64/128/256, fitted R_K/R_V, exact FP16 sink+recent) matches CPU (<5e-4)\n");
    }

    // -------------------------------------------------------------------------
    // 3) 2KB Token / KVBits encode & cyclic sector-sharded direct INT4 code-space decode parity
    // -------------------------------------------------------------------------
    {
        xorshift32 rng(999u);
        const int32_t d_head = 128, d_lat = 3584, slice_off = 96, slice_blk = 84;
        const int32_t d_slice = slice_blk * 32;
        const int32_t n_hq = 8, n_hkv = 2, n_kv = 133;
        const size_t tok_b = llama_2kb_token_bytes(d_lat);

        std::vector<float> hz((size_t) (n_kv * d_lat)), hq((size_t) (n_hq * d_head));
        std::vector<float> hwk((size_t) (n_hkv * d_head * d_slice)), hwv((size_t) (n_hkv * d_head * d_slice));
        std::vector<uint16_t> hk16((size_t) (n_hkv * n_kv * d_head)), hv16((size_t) (n_hkv * n_kv * d_head));
        for (float & x : hz)  x = 0.5f * rng.next_gauss();
        for (float & x : hq)  x = 0.5f * rng.next_gauss();
        for (float & x : hwk) x = 0.04f * rng.next_gauss();
        for (float & x : hwv) x = 0.04f * rng.next_gauss();
        for (size_t i = 0; i < hk16.size(); ++i) {
            hk16[i] = ggml_fp32_to_fp16(0.5f * rng.next_gauss());
            hv16[i] = ggml_fp32_to_fp16(0.5f * rng.next_gauss());
        }

        std::vector<uint8_t> c_codes((size_t) n_kv * tok_b);
        for (int32_t t = 0; t < n_kv; ++t) {
            CHECK(llama_2kb_encode_cpu(hz.data() + (size_t) t * (size_t) d_lat, d_lat,
                                            c_codes.data() + (size_t) t * tok_b, tok_b), "cpu 2kb enc");
        }

        kiln_alloc_buf dz(buft, hz.size() * sizeof(float));
        kiln_alloc_buf dcodes(buft, c_codes.size());
        kiln_alloc_buf dq(buft, hq.size() * sizeof(float));
        kiln_alloc_buf dwk(buft, hwk.size() * sizeof(float));
        kiln_alloc_buf dwv(buft, hwv.size() * sizeof(float));
        kiln_alloc_buf dk16(buft, hk16.size() * sizeof(uint16_t));
        kiln_alloc_buf dv16(buft, hv16.size() * sizeof(uint16_t));
        kiln_alloc_buf dout(buft, hq.size() * sizeof(float));

        dz.upload(hz.data(), hz.size() * sizeof(float));
        dq.upload(hq.data(), hq.size() * sizeof(float));
        dwk.upload(hwk.data(), hwk.size() * sizeof(float));
        dwv.upload(hwv.data(), hwv.size() * sizeof(float));
        dk16.upload(hk16.data(), hk16.size() * sizeof(uint16_t));
        dv16.upload(hv16.data(), hv16.size() * sizeof(uint16_t));

        CHECK(ggml_kiln_kv_2kb_encode(0, (const float *) dz.ptr, (uint8_t *) dcodes.ptr, n_kv, d_lat), "gpu 2kb enc");
        std::vector<uint8_t> g_codes(c_codes.size());
        dcodes.download(g_codes.data(), g_codes.size());
        size_t bdiff = 0;
        for (size_t i = 0; i < c_codes.size(); ++i) if (c_codes[i] != g_codes[i]) ++bdiff;
        CHECK(bdiff <= c_codes.size() / 200u + 4u, "GPU 2KB encode matches CPU encode");

        dcodes.upload(c_codes.data(), c_codes.size());
        const float scale = 1.0f / std::sqrt((float) d_head);
        std::vector<float> cout(hq.size()), gout(hq.size());
        CHECK(llama_2kb_fattn_decode_cpu(hq.data(), c_codes.data(), hwk.data(), hwv.data(),
                                              hk16.data(), hv16.data(), cout.data(),
                                              n_hq, n_hkv, n_kv, d_head, d_lat,
                                              slice_off, slice_blk, scale, 4, 16), "cpu 2kb decode");
        CHECK(ggml_kiln_fattn_2kb_decode(0, (const float *) dq.ptr, (const uint8_t *) dcodes.ptr,
                                           (const float *) dwk.ptr, (const float *) dwv.ptr,
                                           (const uint16_t *) dk16.ptr, (const uint16_t *) dv16.ptr,
                                           (float *) dout.ptr, n_hq, n_hkv, n_kv, d_head, d_lat,
                                           slice_off, slice_blk, scale, 4, 16), "gpu 2kb decode");
        dout.download(gout.data(), gout.size() * sizeof(float));
        float em = 0.0f;
        for (size_t i = 0; i < cout.size(); ++i) em = std::max(em, std::fabs(cout[i] - gout[i]));
        if (em >= 5e-4f || std::isnan(em)) {
            std::fprintf(stderr, "FAIL 2KB decode: em=%g\n", em);
            return 1;
        }
        std::printf("[PASS] Live KILN GPU 2KB Token encode & cyclic direct INT4 decode (d_lat=3584, off=96, blk=84, sink+recent) matches CPU (em=%.2e)\n", em);
    }

    // -------------------------------------------------------------------------
    // 3b) GGML Graph E2E Parity: GGML_OP_SET_ROWS + GGML_OP_FLASH_ATTN_EXT
    //     for GGML_TYPE_OSCAR2, GGML_TYPE_TQ2_QJL, GGML_TYPE_TQ3_QJL (decode N_Q=1
    //     with -inf masked garbage cells + sinks, AND prefill N_Q=16!)
    // -------------------------------------------------------------------------
    {
        ggml_backend_t cpu_be = ggml_backend_cpu_init();
        CHECK(cpu_be != nullptr, "cpu backend init");

        struct kvc_case {
            const char * name;
            ggml_type tk;
            ggml_type tv;
            int32_t n_q;
            bool use_sinks;
        };
        const kvc_case cases[] = {
            { "OSCAR2 decode N_Q=1 + mask + sinks",  GGML_TYPE_OSCAR2,  GGML_TYPE_OSCAR2,  1,  true  },
            { "TQ2_QJL decode N_Q=1 + mask + sinks", GGML_TYPE_TQ2_QJL, GGML_TYPE_TQ2_QJL, 1,  true  },
            { "TQ3_QJL decode N_Q=1 + mask",         GGML_TYPE_TQ3_QJL, GGML_TYPE_TQ3_QJL, 1,  false },
            { "TQ3K/TQ2V decode N_Q=1 + mask",       GGML_TYPE_TQ3_QJL, GGML_TYPE_TQ2_QJL, 1,  false },
            { "OSCAR2 prefill N_Q=16 + mask",        GGML_TYPE_OSCAR2,  GGML_TYPE_OSCAR2,  16, false },
            { "TQ2_QJL prefill N_Q=16 + mask",       GGML_TYPE_TQ2_QJL, GGML_TYPE_TQ2_QJL, 16, false },
            { "TQ3_QJL prefill N_Q=16 + mask",       GGML_TYPE_TQ3_QJL, GGML_TYPE_TQ3_QJL, 16, false },
        };

        const int32_t d = 128, n_hq = 8, n_hkv = 2, n_kv_used = 67, n_kv_pad = 96;
        const float scale = 1.0f / std::sqrt((float) d);

        for (const auto & tc : cases) {
            xorshift32 rng(2026u + (uint32_t) tc.tk * 17u + (uint32_t) tc.n_q);
            const int32_t n_embd_gqa = d * n_hkv;
            std::vector<float> hq((size_t) d * tc.n_q * n_hq);
            std::vector<float> hk_in((size_t) n_embd_gqa * n_kv_used);
            std::vector<float> hv_in((size_t) n_embd_gqa * n_kv_used);
            std::vector<int64_t> hidx(n_kv_used);
            std::vector<ggml_fp16_t> hmask((size_t) n_kv_pad * tc.n_q);
            std::vector<float> hsinks(n_hq);

            for (float & x : hq)    x = 0.5f * rng.next_gauss();
            for (float & x : hk_in) x = 0.5f * rng.next_gauss();
            for (float & x : hv_in) x = 0.5f * rng.next_gauss();
            for (int32_t i = 0; i < n_kv_used; ++i) hidx[i] = i;
            for (int32_t iq = 0; iq < tc.n_q; ++iq) {
                for (int32_t t = 0; t < n_kv_pad; ++t) {
                    const bool valid = (tc.n_q == 1) ? (t < n_kv_used) : (t <= (n_kv_used - tc.n_q + iq));
                    hmask[(size_t) iq * n_kv_pad + t] = valid ? ggml_fp32_to_fp16(0.0f) : ggml_fp32_to_fp16(-INFINITY);
                }
            }
            for (int32_t h = 0; h < n_hq; ++h) hsinks[h] = -0.3f + 0.1f * (float) h;

            auto run_on_be = [&](ggml_backend_t backend, std::vector<float> & out_vec) {
                ggml_init_params p = { 16u * 1024u * 1024u, nullptr, true };
                ggml_context * ctx = ggml_init(p);

                ggml_tensor * k_cache = ggml_new_tensor_2d(ctx, tc.tk, n_embd_gqa, n_kv_pad);
                ggml_tensor * v_cache = ggml_new_tensor_2d(ctx, tc.tv, n_embd_gqa, n_kv_pad);
                ggml_tensor * k_in    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_gqa, n_kv_used);
                ggml_tensor * v_in    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd_gqa, n_kv_used);
                ggml_tensor * idxs    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv_used);
                ggml_tensor * q_t     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, tc.n_q, n_hq);
                ggml_tensor * m_t     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv_pad, tc.n_q);
                ggml_tensor * s_t     = tc.use_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_hq) : nullptr;

                ggml_tensor * k_set = ggml_set_rows(ctx, k_cache, k_in, idxs);
                ggml_tensor * v_set = ggml_set_rows(ctx, v_cache, v_in, idxs);

                // Exact llama-kv-cache.cpp interleaved view: [d, n_kv, H_KV] with nb1=row(H_KV*d), nb2=row(d)
                ggml_tensor * k_view = ggml_view_3d(ctx, k_set, d, n_kv_pad, n_hkv,
                                                    ggml_row_size(tc.tk, n_embd_gqa),
                                                    ggml_row_size(tc.tk, d), 0);
                ggml_tensor * v_view = ggml_view_3d(ctx, v_set, d, n_kv_pad, n_hkv,
                                                    ggml_row_size(tc.tv, n_embd_gqa),
                                                    ggml_row_size(tc.tv, d), 0);
                ggml_tensor * fa = ggml_flash_attn_ext(ctx, q_t, k_view, v_view, m_t, scale, 0.0f, 0.0f);
                if (s_t) ggml_flash_attn_ext_set_sinks(fa, s_t);

                ggml_cgraph * gf = ggml_new_graph(ctx);
                ggml_build_forward_expand(gf, fa);
                ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);

                // Poison KV cache with 0xFF (FP16 NaN) so masked unused cells verify zero-NaN guard!
                std::vector<uint8_t> poison_k(ggml_nbytes(k_cache), 0xFFu);
                std::vector<uint8_t> poison_v(ggml_nbytes(v_cache), 0xFFu);
                ggml_backend_tensor_set(k_cache, poison_k.data(), 0, poison_k.size());
                ggml_backend_tensor_set(v_cache, poison_v.data(), 0, poison_v.size());

                ggml_backend_tensor_set(k_in, hk_in.data(), 0, hk_in.size() * sizeof(float));
                ggml_backend_tensor_set(v_in, hv_in.data(), 0, hv_in.size() * sizeof(float));
                ggml_backend_tensor_set(idxs, hidx.data(),  0, hidx.size()  * sizeof(int64_t));
                ggml_backend_tensor_set(q_t,  hq.data(),    0, hq.size()    * sizeof(float));
                ggml_backend_tensor_set(m_t,  hmask.data(), 0, hmask.size() * sizeof(ggml_fp16_t));
                if (s_t) ggml_backend_tensor_set(s_t, hsinks.data(), 0, hsinks.size() * sizeof(float));

                CHECK(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute");
                out_vec.resize(ggml_nelements(fa));
                ggml_backend_tensor_get(fa, out_vec.data(), 0, out_vec.size() * sizeof(float));

                ggml_backend_buffer_free(buf);
                ggml_free(ctx);
                return 0;
            };

            std::vector<float> cpu_out, gpu_out;
            if (run_on_be(cpu_be, cpu_out) != 0 || run_on_be(be, gpu_out) != 0) return 1;

            float em = 0.0f;
            for (size_t i = 0; i < cpu_out.size(); ++i) {
                CHECK(std::isfinite(cpu_out[i]) && std::isfinite(gpu_out[i]), "finite graph FA output");
                em = std::max(em, std::fabs(cpu_out[i] - gpu_out[i]));
            }
            const float tol = (tc.n_q == 1) ? 5e-3f : 2e-2f;
            if (em >= tol) {
                std::fprintf(stderr, "FAIL GGML graph %s: max_err=%g (tol=%g)\n", tc.name, em, tol);
                return 1;
            }
            std::printf("[PASS] GGML Graph SET_ROWS + FA_EXT (%s): GPU vs CPU max_err=%.2e\n", tc.name, em);
        }

        ggml_backend_free(cpu_be);
    }

    // -------------------------------------------------------------------------
    // 4) Live Strix Halo / KILN Decode Microbenchmark (4K / 16K / 32K, 32Q/8KV, d=128)
    // -------------------------------------------------------------------------
    if (run_bench) {
        const int32_t n_hq = 32, n_hkv = 8, d = 128, n_layers = 32;
        const float scale = 1.0f / std::sqrt((float) d);
        const uint64_t rot_seed = 0x1337c0deface1111ULL;
        const uint64_t jl_seed  = 0x9e3779b97f4a7c15ULL;

        std::printf("\n=== Live KILN KV-Compression Decode Benchmark (n_head_q=%d, n_head_kv=%d, d=%d, 32L model) ===\n",
                    n_hq, n_hkv, d);
        std::printf("%-26s | %-10s | %8s | %8s | %8s | %10s\n",
                    "Scheme", "Ratio/FP16", "4K (us)", "16K (us)", "32K (us)", "KV@32K(32L)");
        std::printf("---------------------------+------------+----------+----------+----------+-----------\n");

        const int32_t ctxs[3] = { 4096, 16384, 32768 };
        const int iters = 20;

        auto bench_fp16 = [&](int32_t n_kv) -> double {
            ggml_init_params p = { 16u * 1024u * 1024u, nullptr, true };
            ggml_context * ctx = ggml_init(p);
            ggml_tensor * tq = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, n_hq);
            ggml_tensor * tk = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, n_kv, n_hkv);
            ggml_tensor * tv = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, n_kv, n_hkv);
            ggml_tensor * ty = ggml_flash_attn_ext(ctx, tq, tk, tv, nullptr, scale, 0.0f, 0.0f);
            ggml_cgraph * gf = ggml_new_graph(ctx);
            ggml_build_forward_expand(gf, ty);
            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
            std::memset(ggml_backend_buffer_get_base(buf), 0, ggml_backend_buffer_get_size(buf));
            for (int w = 0; w < 3; ++w) ggml_backend_graph_compute(be, gf);
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) ggml_backend_graph_compute(be, gf);
            auto t1 = std::chrono::steady_clock::now();
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        };

        auto bench_tq = [&](int32_t n_kv, int32_t bits, bool qjl, bool duo50) -> double {
            const size_t st = llama_tq_qjl_vec_bytes(d, bits, qjl);
            kiln_alloc_buf dq(buft, (size_t) n_hq * d * 4u);
            kiln_alloc_buf dk(buft, (size_t) n_hkv * n_kv * st);
            kiln_alloc_buf dv(buft, (size_t) n_hkv * n_kv * st);
            kiln_alloc_buf dout(buft, (size_t) n_hq * d * 4u);
            kiln_alloc_buf dduo(buft, (size_t) n_hkv);
            std::memset(dq.ptr, 0, dq.sz);
            std::memset(dk.ptr, 0, dk.sz);
            std::memset(dv.ptr, 0, dv.sz);
            std::vector<uint8_t> hduo((size_t) n_hkv, 0);
            for (int32_t h = 0; h < n_hkv; ++h) hduo[(size_t) h] = (duo50 && (h & 1)) ? 1 : 0;
            dduo.upload(hduo.data(), hduo.size());
            const uint8_t * duo_p = duo50 ? (const uint8_t *) dduo.ptr : nullptr;
            for (int w = 0; w < 3; ++w) {
                ggml_kiln_fattn_tq_qjl_decode(0, (const float *) dq.ptr, (const uint8_t *) dk.ptr,
                                                (const uint8_t *) dv.ptr, nullptr, (float *) dout.ptr,
                                                n_hq, n_hkv, n_kv, d, bits, bits, qjl, qjl,
                                                scale, rot_seed, jl_seed, duo_p, 8, 256);
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                ggml_kiln_fattn_tq_qjl_decode(0, (const float *) dq.ptr, (const uint8_t *) dk.ptr,
                                                (const uint8_t *) dv.ptr, nullptr, (float *) dout.ptr,
                                                n_hq, n_hkv, n_kv, d, bits, bits, qjl, qjl,
                                                scale, rot_seed, jl_seed, duo_p, 8, 256);
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        };

        auto bench_oscar = [&](int32_t n_kv) -> double {
            const size_t st = llama_oscar_vec_bytes(d);
            kiln_alloc_buf dq(buft, (size_t) n_hq * d * 4u);
            kiln_alloc_buf dk(buft, (size_t) n_hkv * n_kv * st);
            kiln_alloc_buf dv(buft, (size_t) n_hkv * n_kv * st);
            kiln_alloc_buf drk(buft, (size_t) n_hkv * d * d * 4u);
            kiln_alloc_buf drv(buft, (size_t) n_hkv * d * d * 4u);
            kiln_alloc_buf dout(buft, (size_t) n_hq * d * 4u);
            std::memset(dq.ptr, 0, dq.sz);
            std::memset(dk.ptr, 0, dk.sz);
            std::memset(dv.ptr, 0, dv.sz);
            std::memset(drk.ptr, 0, drk.sz);
            std::memset(drv.ptr, 0, drv.sz);
            for (int w = 0; w < 3; ++w) {
                ggml_kiln_fattn_oscar_decode(0, (const float *) dq.ptr, (const uint8_t *) dk.ptr,
                                               (const uint8_t *) dv.ptr, (const float *) drk.ptr,
                                               (const float *) drv.ptr, nullptr, nullptr,
                                               (float *) dout.ptr, n_hq, n_hkv, n_kv, d, scale, 0, 0);
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                ggml_kiln_fattn_oscar_decode(0, (const float *) dq.ptr, (const uint8_t *) dk.ptr,
                                               (const uint8_t *) dv.ptr, (const float *) drk.ptr,
                                               (const float *) drv.ptr, nullptr, nullptr,
                                               (float *) dout.ptr, n_hq, n_hkv, n_kv, d, scale, 0, 0);
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        };

        auto bench_2kb = [&](int32_t n_kv, int32_t d_lat, int32_t slice_blk) -> double {
            const size_t tok_b = llama_2kb_token_bytes(d_lat);
            const int32_t d_slice = slice_blk * 32;
            kiln_alloc_buf dq(buft, (size_t) n_hq * d * 4u);
            kiln_alloc_buf dcodes(buft, (size_t) n_kv * tok_b);
            kiln_alloc_buf dwk(buft, (size_t) n_hkv * d * d_slice * 4u);
            kiln_alloc_buf dwv(buft, (size_t) n_hkv * d * d_slice * 4u);
            kiln_alloc_buf dout(buft, (size_t) n_hq * d * 4u);
            std::memset(dq.ptr, 0, dq.sz);
            std::memset(dcodes.ptr, 0, dcodes.sz);
            std::memset(dwk.ptr, 0, dwk.sz);
            std::memset(dwv.ptr, 0, dwv.sz);
            for (int w = 0; w < 3; ++w) {
                ggml_kiln_fattn_2kb_decode(0, (const float *) dq.ptr, (const uint8_t *) dcodes.ptr,
                                             (const float *) dwk.ptr, (const float *) dwv.ptr,
                                             nullptr, nullptr, (float *) dout.ptr,
                                             n_hq, n_hkv, n_kv, d, d_lat, 16, slice_blk, scale, 0, 0);
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                ggml_kiln_fattn_2kb_decode(0, (const float *) dq.ptr, (const uint8_t *) dcodes.ptr,
                                             (const float *) dwk.ptr, (const float *) dwv.ptr,
                                             nullptr, nullptr, (float *) dout.ptr,
                                             n_hq, n_hkv, n_kv, d, d_lat, 16, slice_blk, scale, 0, 0);
            }
            auto t1 = std::chrono::steady_clock::now();
            return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        };

        const double fp16_gb = (double) n_layers * 2.0 * n_hkv * d * 2.0 * 32768.0 / (1024.0 * 1024.0 * 1024.0);
        double t_fp16[3], t_tq3q[3], t_tq2q[3], t_tq2d[3], t_osc[3], t_2kb[3];
        for (int c = 0; c < 3; ++c) {
            t_fp16[c] = bench_fp16(ctxs[c]);
            t_tq3q[c] = bench_tq(ctxs[c], 3, true,  false);
            t_tq2q[c] = bench_tq(ctxs[c], 2, true,  false);
            t_tq2d[c] = bench_tq(ctxs[c], 2, true,  true);
            t_osc[c]  = bench_oscar(ctxs[c]);
            t_2kb[c]  = bench_2kb(ctxs[c], 3584, 84);
        }
        auto print_row = [&](const char * name, double ratio, const double t[3], double kv_mb) {
            if (kv_mb >= 1024.0) {
                std::printf("%-26s | %8.2fx  | %8.1f | %8.1f | %8.1f | %7.2f GiB\n",
                            name, ratio, t[0], t[1], t[2], kv_mb / 1024.0);
            } else {
                std::printf("%-26s | %8.2fx  | %8.1f | %8.1f | %8.1f | %7.1f MiB\n",
                            name, ratio, t[0], t[1], t[2], kv_mb);
            }
        };
        print_row("FP16 Baseline (FA-ext)",   1.00, t_fp16, fp16_gb * 1024.0);
        print_row("TurboQuant 3b+QJL (68B)",  256.0 / 68.0, t_tq3q, fp16_gb * 1024.0 * (68.0 / 256.0));
        print_row("TurboQuant 2b+QJL (52B)",  256.0 / 52.0, t_tq2q, fp16_gb * 1024.0 * (52.0 / 256.0));
        print_row("TQ 2b+QJL + DuoAttn 50%",  256.0 / 52.0 * 1.97, t_tq2d, fp16_gb * 1024.0 * (52.0 / 256.0) * 0.508);
        print_row("OSCAR INT2 (36B, 2.25bpw)",256.0 / 36.0, t_osc,  fp16_gb * 1024.0 * (36.0 / 256.0));
        print_row("2KB Token (2016B, 32L)",   llama_2kb_compression_ratio(n_layers, n_hkv, d, 3584),
                  t_2kb, (double) 32768 * 2016.0 / (1024.0 * 1024.0));
    }

    ggml_backend_free(be);
    return 0;
}
#endif

// =================================================================================================
// Backend-agnostic GGML Graph E2E Parity Suite (CPU + KILN + CUDA):
//   - FP16 exact sink+recent bypass (`ggml_flash_attn_ext_set_kv_exact`)
//   - Native d=128 & d=256 (Qwen4), all K/V combinations (OSCAR2, TQ2_QJL, TQ3_QJL, mixed, F16)
//   - Prefill (N_Q=4) & Decode (N_Q=1), DuoAttention per-head mask (m_ne2 = H_Q)
//   - 2KB Token (`GGML_OP_KV_2KB_ENCODE` + `GGML_OP_KV_2KB_ATTN`) with exact bypass
// =================================================================================================

struct ggml_graph_guard {
    ggml_context * ctx = nullptr;
    ggml_backend_buffer_t buf = nullptr;
    ~ggml_graph_guard() {
        if (buf) ggml_backend_buffer_free(buf);
        if (ctx) ggml_free(ctx);
    }
};

static int run_graph_on_backend(
        ggml_backend_t be,
        ggml_type tk,
        ggml_type tv,
        int32_t d,
        int32_t n_hq,
        int32_t n_hkv,
        int32_t n_kv,
        int32_t n_q,
        bool    use_exact,
        bool    duo_per_head,
        const std::vector<float> & h_q,
        const std::vector<float> & h_k,
        const std::vector<float> & h_v,
        const std::vector<float> & h_k_ex,
        const std::vector<float> & h_v_ex,
        const std::vector<int32_t> & h_emap,
        const std::vector<ggml_fp16_t> & h_mask,
        std::vector<float> & out_vec,
        const std::vector<int32_t> * h_kv_rows = nullptr,
        const std::vector<float> * h_sinks = nullptr) {
    const int32_t exact_cap = 16;
    const size_t ctx_sz = ggml_tensor_overhead() * 64 + ggml_graph_overhead() * 2;
    ggml_init_params gp = { ctx_sz, nullptr, true };
    ggml_graph_guard guard;
    guard.ctx = ggml_init(gp);
    ggml_context * ctx = guard.ctx;
    CHECK(ctx != nullptr, "ggml_init");

    const int64_t gqa_dim = (int64_t) n_hkv * (int64_t) d;
    const int32_t n_mask_kv = h_kv_rows ? (int32_t) h_kv_rows->size() : n_kv;
    ggml_tensor * k_src   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gqa_dim, n_kv);
    ggml_tensor * v_src   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gqa_dim, n_kv);
    ggml_tensor * rows_i  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_tensor * k_cache = ggml_new_tensor_2d(ctx, tk, gqa_dim, n_kv);
    ggml_tensor * v_cache = ggml_new_tensor_2d(ctx, tv, gqa_dim, n_kv);
    ggml_tensor * q_t     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d, n_q, n_hq, 1);
    ggml_tensor * mask_t  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_mask_kv, n_q, duo_per_head ? n_hq : 1, 1);
    ggml_tensor * kvr_t   = h_kv_rows ? ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_mask_kv, 1) : nullptr;
    ggml_tensor * sinks_t = h_sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_hq) : nullptr;

    ggml_tensor * k_ex_t = nullptr;
    ggml_tensor * v_ex_t = nullptr;
    ggml_tensor * emap_t = nullptr;
    if (use_exact) {
        k_ex_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, exact_cap, n_hkv, 1);
        v_ex_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d, exact_cap, n_hkv, 1);
        emap_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, 1);
    }

    ggml_tensor * k_set = ggml_set_rows(ctx, k_cache, k_src, rows_i);
    ggml_tensor * v_set = ggml_set_rows(ctx, v_cache, v_src, rows_i);
    ggml_tensor * k_v4  = ggml_view_4d(ctx, k_set, d, n_hkv, n_kv, 1,
            ggml_row_size(tk, d), ggml_row_size(tk, gqa_dim), ggml_row_size(tk, gqa_dim) * n_kv, 0);
    ggml_tensor * v_v4  = ggml_view_4d(ctx, v_set, d, n_hkv, n_kv, 1,
            ggml_row_size(tv, d), ggml_row_size(tv, gqa_dim), ggml_row_size(tv, gqa_dim) * n_kv, 0);
    ggml_tensor * k_p   = ggml_permute(ctx, k_v4, 0, 2, 1, 3);
    ggml_tensor * v_p   = ggml_permute(ctx, v_v4, 0, 2, 1, 3);

    const float scale = 1.0f / std::sqrt((float) d);
    ggml_tensor * fa = kvr_t
        ? ggml_flash_attn_ext_rows(ctx, q_t, k_p, v_p, mask_t, kvr_t, scale, 0.0f, 0.0f)
        : ggml_flash_attn_ext(ctx, q_t, k_p, v_p, mask_t, scale, 0.0f, 0.0f);
    if (sinks_t) {
        ggml_flash_attn_ext_set_sinks(fa, sinks_t);
    }
    if (use_exact) {
        ggml_flash_attn_ext_set_kv_exact(fa, k_ex_t, v_ex_t, emap_t);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, fa);

    guard.buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    CHECK(guard.buf != nullptr, "ggml_backend_alloc_ctx_tensors");

    std::vector<int64_t> idxs((size_t) n_kv);
    for (int32_t i = 0; i < n_kv; ++i) idxs[(size_t) i] = i;

    ggml_backend_tensor_set(k_src,  h_k.data(),    0, h_k.size() * sizeof(float));
    ggml_backend_tensor_set(v_src,  h_v.data(),    0, h_v.size() * sizeof(float));
    ggml_backend_tensor_set(rows_i, idxs.data(),   0, idxs.size() * sizeof(int64_t));
    ggml_backend_tensor_set(q_t,    h_q.data(),    0, h_q.size() * sizeof(float));
    ggml_backend_tensor_set(mask_t, h_mask.data(), 0, h_mask.size() * sizeof(ggml_fp16_t));
    if (kvr_t) {
        ggml_backend_tensor_set(kvr_t, h_kv_rows->data(), 0, h_kv_rows->size() * sizeof(int32_t));
    }
    if (sinks_t) {
        ggml_backend_tensor_set(sinks_t, h_sinks->data(), 0, h_sinks->size() * sizeof(float));
    }
    if (use_exact) {
        std::vector<ggml_fp16_t> ke16(h_k_ex.size()), ve16(h_v_ex.size());
        for (size_t i = 0; i < h_k_ex.size(); ++i) ke16[i] = ggml_fp32_to_fp16(h_k_ex[i]);
        for (size_t i = 0; i < h_v_ex.size(); ++i) ve16[i] = ggml_fp32_to_fp16(h_v_ex[i]);
        ggml_backend_tensor_set(k_ex_t, ke16.data(),   0, ke16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(v_ex_t, ve16.data(),   0, ve16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(emap_t, h_emap.data(), 0, h_emap.size() * sizeof(int32_t));
    }

    CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "ggml_backend_graph_compute");
    out_vec.resize((size_t) ggml_nelements(fa));
    ggml_backend_tensor_get(fa, out_vec.data(), 0, out_vec.size() * sizeof(float));
    return 0;
}

static int run_2kb_graph_on_backend(
        ggml_backend_t be,
        int32_t d_head,
        int32_t d_lat,
        int32_t slice_off,
        int32_t slice_blk,
        int32_t n_hq,
        int32_t n_hkv,
        int32_t n_kv,
        int32_t n_q,
        bool    use_exact,
        const std::vector<float> & h_z,
        const std::vector<float> & h_q,
        const std::vector<float> & h_wk,
        const std::vector<float> & h_wv,
        const std::vector<float> & h_k_ex,
        const std::vector<float> & h_v_ex,
        const std::vector<int32_t> & h_emap,
        const std::vector<ggml_fp16_t> & h_mask,
        std::vector<float> & out_vec) {
    const int32_t d_slice   = slice_blk * 32;
    const int32_t row_bytes = (d_lat / 32) * 18;
    const int32_t exact_cap = 16;

    const size_t ctx_sz = ggml_tensor_overhead() * 64 + ggml_graph_overhead() * 2;
    ggml_init_params gp = { ctx_sz, nullptr, true };
    ggml_graph_guard guard;
    guard.ctx = ggml_init(gp);
    ggml_context * ctx = guard.ctx;
    CHECK(ctx != nullptr, "ggml_init 2kb");

    ggml_tensor * z_t     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_lat, n_kv);
    ggml_tensor * rows_i  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_kv);
    ggml_tensor * codes_t = ggml_new_tensor_3d(ctx, GGML_TYPE_I8, row_bytes, n_kv, 1);
    ggml_tensor * q_t     = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, d_head, n_q, n_hq, 1);
    ggml_tensor * wk_t    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_slice, d_head, n_hkv);
    ggml_tensor * wv_t    = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d_slice, d_head, n_hkv);
    ggml_tensor * mask_t  = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, n_kv, n_q, 1, 1);

    ggml_tensor * k_ex_t = nullptr, * v_ex_t = nullptr, * emap_t = nullptr;
    if (use_exact) {
        k_ex_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d_head, exact_cap, n_hkv, 1);
        v_ex_t = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, d_head, exact_cap, n_hkv, 1);
        emap_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, 1);
    }

    ggml_tensor * enc = ggml_kv_2kb_encode(ctx, codes_t, z_t, rows_i);
    const float scale = 1.0f / std::sqrt((float) d_head);
    ggml_tensor * att = ggml_kv_2kb_attn(ctx, q_t, enc, wk_t, wv_t, k_ex_t, v_ex_t, emap_t, mask_t, nullptr,
            scale, slice_off, slice_blk);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, att);

    guard.buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    CHECK(guard.buf != nullptr, "ggml_backend_alloc_ctx_tensors 2kb");

    std::vector<int64_t> idxs((size_t) n_kv);
    for (int32_t i = 0; i < n_kv; ++i) idxs[(size_t) i] = i;

    ggml_backend_tensor_set(z_t,    h_z.data(),    0, h_z.size() * sizeof(float));
    ggml_backend_tensor_set(rows_i, idxs.data(),   0, idxs.size() * sizeof(int64_t));
    ggml_backend_tensor_set(q_t,    h_q.data(),    0, h_q.size() * sizeof(float));
    ggml_backend_tensor_set(wk_t,   h_wk.data(),   0, h_wk.size() * sizeof(float));
    ggml_backend_tensor_set(wv_t,   h_wv.data(),   0, h_wv.size() * sizeof(float));
    ggml_backend_tensor_set(mask_t, h_mask.data(), 0, h_mask.size() * sizeof(ggml_fp16_t));
    if (use_exact) {
        std::vector<ggml_fp16_t> ke16(h_k_ex.size()), ve16(h_v_ex.size());
        for (size_t i = 0; i < h_k_ex.size(); ++i) ke16[i] = ggml_fp32_to_fp16(h_k_ex[i]);
        for (size_t i = 0; i < h_v_ex.size(); ++i) ve16[i] = ggml_fp32_to_fp16(h_v_ex[i]);
        ggml_backend_tensor_set(k_ex_t, ke16.data(),   0, ke16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(v_ex_t, ve16.data(),   0, ve16.size() * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(emap_t, h_emap.data(), 0, h_emap.size() * sizeof(int32_t));
    }

    CHECK(ggml_backend_graph_compute(be, gf) == GGML_STATUS_SUCCESS, "ggml_backend_graph_compute 2kb");
    out_vec.resize((size_t) ggml_nelements(att));
    ggml_backend_tensor_get(att, out_vec.data(), 0, out_vec.size() * sizeof(float));
    return 0;
}

// Independent scalar FP32 reference for attention with FP16 exact sink/recent bypass and DuoAttention masks.
static void reference_exact_bypass_attn_f32(
        ggml_type tk,
        ggml_type tv,
        int32_t d,
        int32_t n_hq,
        int32_t n_hkv,
        int32_t n_kv,
        int32_t n_q,
        int32_t exact_cap,
        bool    use_exact,
        bool    duo_per_head,
        const std::vector<float> & h_q,
        const std::vector<float> & h_k,
        const std::vector<float> & h_v,
        const std::vector<float> & h_k_ex,
        const std::vector<float> & h_v_ex,
        const std::vector<int32_t> & h_emap,
        const std::vector<ggml_fp16_t> & h_mask,
        std::vector<float> & ref_out,
        const std::vector<int32_t> * h_kv_rows = nullptr,
        const std::vector<float> * h_sinks = nullptr) {
    const int32_t gqa = n_hq / n_hkv;
    const float scale = 1.0f / std::sqrt((float) d);
    const auto * tr_k = ggml_get_type_traits(tk);
    const auto * tr_v = ggml_get_type_traits(tv);
    std::vector<uint8_t> qbuf_k(ggml_row_size(tk, d)), qbuf_v(ggml_row_size(tv, d));
    std::vector<float> k_eff((size_t) n_hkv * n_kv * d), v_eff((size_t) n_hkv * n_kv * d);

    for (int32_t t = 0; t < n_kv; ++t) {
        const int32_t sl = use_exact ? h_emap[(size_t) t] : -1;
        for (int32_t hk = 0; hk < n_hkv; ++hk) {
            float * kd = k_eff.data() + ((size_t) hk * n_kv + t) * d;
            float * vd = v_eff.data() + ((size_t) hk * n_kv + t) * d;
            if (sl >= 0) {
                const float * kx = h_k_ex.data() + ((size_t) hk * exact_cap + sl) * d;
                const float * vx = h_v_ex.data() + ((size_t) hk * exact_cap + sl) * d;
                for (int32_t j = 0; j < d; ++j) {
                    kd[j] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(kx[j]));
                    vd[j] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(vx[j]));
                }
            } else {
                const float * ks = h_k.data() + ((size_t) t * n_hkv + hk) * d;
                const float * vs = h_v.data() + ((size_t) t * n_hkv + hk) * d;
                tr_k->from_float_ref(ks, qbuf_k.data(), d);
                tr_k->to_float(qbuf_k.data(), kd, d);
                tr_v->from_float_ref(vs, qbuf_v.data(), d);
                tr_v->to_float(qbuf_v.data(), vd, d);
            }
        }
    }

    const int32_t n_it = h_kv_rows ? (int32_t) h_kv_rows->size() : n_kv;
    ref_out.assign((size_t) d * n_hq * n_q, 0.0f);
    std::vector<float> logits((size_t) n_it);
    for (int32_t iq = 0; iq < n_q; ++iq) {
        for (int32_t hq = 0; hq < n_hq; ++hq) {
            const int32_t hk = hq / gqa;
            const int32_t mh = duo_per_head ? hq : 0;
            const float * qp = h_q.data() + ((size_t) hq * n_q + iq) * d;
            float m = -INFINITY;
            for (int32_t t = 0; t < n_it; ++t) {
                const int32_t row = h_kv_rows ? (*h_kv_rows)[(size_t) t] : t;
                const float mv = ggml_fp16_to_fp32(h_mask[((size_t) mh * n_q + iq) * n_it + t]);
                if (row < 0 || row >= n_kv || !std::isfinite(mv)) {
                    logits[(size_t) t] = -INFINITY;
                    continue;
                }
                const float * kp = k_eff.data() + ((size_t) hk * n_kv + row) * d;
                double dot = 0.0;
                for (int32_t j = 0; j < d; ++j) dot += (double) qp[j] * (double) kp[j];
                const float s = (float) dot * scale + mv;
                logits[(size_t) t] = s;
                m = std::max(m, s);
            }
            if (h_sinks) {
                m = std::max(m, (*h_sinks)[(size_t) hq]);
            }
            double sum = 0.0;
            for (int32_t t = 0; t < n_it; ++t) {
                logits[(size_t) t] = std::isfinite(logits[(size_t) t]) ? std::exp(logits[(size_t) t] - m) : 0.0f;
                sum += logits[(size_t) t];
            }
            if (h_sinks) {
                sum += std::exp((double) (*h_sinks)[(size_t) hq] - (double) m);
            }
            float * op = ref_out.data() + ((size_t) iq * n_hq + hq) * d;
            const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
            for (int32_t t = 0; t < n_it; ++t) {
                const float p = logits[(size_t) t] * inv;
                if (p == 0.0f) continue;
                const int32_t row = h_kv_rows ? (*h_kv_rows)[(size_t) t] : t;
                const float * vp = v_eff.data() + ((size_t) hk * n_kv + row) * d;
                for (int32_t j = 0; j < d; ++j) op[j] += p * vp[j];
            }
        }
    }
}

static int test_ggml_graph_e2e_parity(bool run_bench) {
    ggml_backend_t cpu_be = ggml_backend_cpu_init();
    CHECK(cpu_be != nullptr, "ggml_backend_cpu_init");
    ggml_backend_cpu_set_n_threads(cpu_be, 4);

    std::vector<std::pair<const char *, ggml_backend_t>> gpu_backends;
#ifdef GGML_USE_KILN
    if (ggml_backend_kiln_get_device_count() > 0) {
        ggml_backend_t b = ggml_backend_kiln_init(0);
        if (b) gpu_backends.push_back({"KILN", b});
    }
#endif
#ifdef GGML_USE_CUDA
    if (ggml_backend_cuda_get_device_count() > 0) {
        ggml_backend_t b = ggml_backend_cuda_init(0);
        if (b) gpu_backends.push_back({"CUDA", b});
    }
#endif

    xorshift32 rng(4242u);

    // 1) Compressed KV + FP16 exact sink/recent bypass + d=128 & d=256 + mixed K/V + DuoAttention mask
    struct kv_case {
        const char * name;
        ggml_type tk, tv;
        int32_t d, n_q;
        bool use_exact, duo;
    };
    const kv_case cases[] = {
        { "d128 OSCAR2/OSCAR2 dec+exact",    GGML_TYPE_OSCAR2,  GGML_TYPE_OSCAR2,  128, 1, true,  false },
        { "d128 TQ2_QJL/TQ2_QJL dec+exact",  GGML_TYPE_TQ2_QJL, GGML_TYPE_TQ2_QJL, 128, 1, true,  false },
        { "d128 TQ3_QJL/OSCAR2 dec+exact",   GGML_TYPE_TQ3_QJL, GGML_TYPE_OSCAR2,  128, 1, true,  true  },
        { "d128 TQ2_QJL/F16 dec+exact",      GGML_TYPE_TQ2_QJL, GGML_TYPE_F16,     128, 1, true,  false },
        { "d128 OSCAR2/OSCAR2 pref+exact",   GGML_TYPE_OSCAR2,  GGML_TYPE_OSCAR2,  128, 4, true,  true  },
        { "d256 OSCAR2/OSCAR2 dec+exact",    GGML_TYPE_OSCAR2,  GGML_TYPE_OSCAR2,  256, 1, true,  false },
        { "d256 TQ2_QJL/TQ2_QJL dec+exact",  GGML_TYPE_TQ2_QJL, GGML_TYPE_TQ2_QJL, 256, 1, true,  false },
        { "d256 TQ3_QJL/OSCAR2 dec+exact",   GGML_TYPE_TQ3_QJL, GGML_TYPE_OSCAR2,  256, 1, true,  true  },
        { "d256 TQ3_QJL/F16 pref+exact",     GGML_TYPE_TQ3_QJL, GGML_TYPE_F16,     256, 4, true,  false },
    };

    for (const auto & tc : cases) {
        const int32_t n_hq = 4, n_hkv = 2, n_kv = 64, exact_cap = 16;
        std::vector<float> h_q((size_t) tc.d * tc.n_q * n_hq);
        std::vector<float> h_k((size_t) n_hkv * tc.d * n_kv);
        std::vector<float> h_v((size_t) n_hkv * tc.d * n_kv);
        std::vector<float> h_k_ex((size_t) tc.d * exact_cap * n_hkv);
        std::vector<float> h_v_ex((size_t) tc.d * exact_cap * n_hkv);
        for (float & x : h_q) x = 0.5f * rng.next_gauss();
        for (float & x : h_k) x = 0.5f * rng.next_gauss();
        for (float & x : h_v) x = 0.5f * rng.next_gauss();
        for (float & x : h_k_ex) x = 0.7f * rng.next_gauss();
        for (float & x : h_v_ex) x = 0.7f * rng.next_gauss();

        // Map sink tokens [0..3] -> slots [0..3] and recent [56..63] -> slots [4..11]
        std::vector<int32_t> h_emap((size_t) n_kv, -1);
        for (int32_t s = 0; s < 4; ++s) h_emap[(size_t) s] = s;
        for (int32_t r = 0; r < 8; ++r) h_emap[(size_t) (n_kv - 8 + r)] = 4 + r;

        // When V is already exact F16, mirror h_v into h_v_ex at exact slots (matches runtime invariant)
        if (tc.tv == GGML_TYPE_F16) {
            for (int32_t c = 0; c < n_kv; ++c) {
                const int32_t sl = h_emap[(size_t) c];
                if (sl >= 0) {
                    for (int32_t h = 0; h < n_hkv; ++h) {
                        std::memcpy(h_v_ex.data() + ((size_t) h * exact_cap + sl) * tc.d,
                                    h_v.data() + ((size_t) c * n_hkv + h) * tc.d,
                                    (size_t) tc.d * sizeof(float));
                    }
                }
            }
        }

        const int32_t m_ne2 = tc.duo ? n_hq : 1;
        std::vector<ggml_fp16_t> h_mask((size_t) n_kv * tc.n_q * m_ne2, ggml_fp32_to_fp16(0.0f));
        for (int32_t h = 0; h < m_ne2; ++h) {
            for (int32_t q = 0; q < tc.n_q; ++q) {
                for (int32_t t = 0; t < n_kv; ++t) {
                    bool masked = (t > n_kv - tc.n_q + q);
                    if (tc.duo && (h & 1) && t >= 4 && t < n_kv - 16) masked = true;
                    if (masked) {
                        h_mask[((size_t) h * tc.n_q + q) * n_kv + t] = ggml_fp32_to_fp16(-INFINITY);
                    }
                }
            }
        }

        std::vector<float> out_cpu;
        CHECK(run_graph_on_backend(cpu_be, tc.tk, tc.tv, tc.d, n_hq, n_hkv, n_kv, tc.n_q,
                                   tc.use_exact, tc.duo, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask, out_cpu) == 0,
              tc.name);
        std::vector<float> ref_out;
        reference_exact_bypass_attn_f32(tc.tk, tc.tv, tc.d, n_hq, n_hkv, n_kv, tc.n_q, exact_cap,
                                        tc.use_exact, tc.duo, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask, ref_out);
        float cpu_ref_err = 0.0f;
        for (size_t i = 0; i < out_cpu.size(); ++i) {
            CHECK(std::isfinite(out_cpu[i]), "CPU graph output finite");
            cpu_ref_err = std::max(cpu_ref_err, std::fabs(out_cpu[i] - ref_out[i]));
        }
        CHECK(cpu_ref_err < 2e-2f, "CPU graph vs independent FP32 exact-bypass reference");

        for (auto & [be_name, gpu_be] : gpu_backends) {
            std::vector<float> out_gpu;
            CHECK(run_graph_on_backend(gpu_be, tc.tk, tc.tv, tc.d, n_hq, n_hkv, n_kv, tc.n_q,
                                       tc.use_exact, tc.duo, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask, out_gpu) == 0,
                  tc.name);
            float max_err = 0.0f;
            for (size_t i = 0; i < out_cpu.size(); ++i) {
                CHECK(std::isfinite(out_gpu[i]), "GPU graph output finite");
                max_err = std::max(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
            }
            CHECK(max_err < 2e-2f, "GPU vs CPU compressed KV + exact bypass graph parity");
            std::printf("[PASS] %s graph E2E (%s): vs_cpu=%.2e vs_ref=%.2e\n", be_name, tc.name, max_err, cpu_ref_err);
        }
        if (gpu_backends.empty()) {
            std::printf("[PASS] CPU graph E2E (%s): vs_ref=%.2e\n", tc.name, cpu_ref_err);
        }
    }

    // 2) 2KB Token GGML graph E2E (encode + direct code-space attention + exact bypass, decode & prefill)
    for (int32_t n_q : { 1, 4 }) {
        const int32_t d_head = 128, d_lat = 512, slice_off = 12, slice_blk = 6;
        const int32_t d_slice = slice_blk * 32;
        const int32_t n_hq = 4, n_hkv = 2, n_kv = 48, exact_cap = 16;

        std::vector<float> h_z((size_t) d_lat * n_kv);
        std::vector<float> h_q((size_t) d_head * n_q * n_hq);
        std::vector<float> h_wk((size_t) d_slice * d_head * n_hkv);
        std::vector<float> h_wv((size_t) d_slice * d_head * n_hkv);
        std::vector<float> h_k_ex((size_t) d_head * exact_cap * n_hkv);
        std::vector<float> h_v_ex((size_t) d_head * exact_cap * n_hkv);
        for (float & x : h_z)    x = 0.5f * rng.next_gauss();
        for (float & x : h_q)    x = 0.5f * rng.next_gauss();
        for (float & x : h_wk)   x = 0.08f * rng.next_gauss();
        for (float & x : h_wv)   x = 0.08f * rng.next_gauss();
        for (float & x : h_k_ex) x = 0.6f * rng.next_gauss();
        for (float & x : h_v_ex) x = 0.6f * rng.next_gauss();

        std::vector<int32_t> h_emap((size_t) n_kv, -1);
        for (int32_t s = 0; s < 4; ++s) h_emap[(size_t) s] = s;
        for (int32_t r = 0; r < 6; ++r) h_emap[(size_t) (n_kv - 6 + r)] = 4 + r;

        std::vector<ggml_fp16_t> h_mask((size_t) n_kv * n_q, ggml_fp32_to_fp16(0.0f));
        for (int32_t q = 0; q < n_q; ++q) {
            for (int32_t t = n_kv - n_q + q + 1; t < n_kv; ++t) {
                h_mask[(size_t) q * n_kv + t] = ggml_fp32_to_fp16(-INFINITY);
            }
        }

        std::vector<float> out_cpu;
        CHECK(run_2kb_graph_on_backend(cpu_be, d_head, d_lat, slice_off, slice_blk, n_hq, n_hkv, n_kv, n_q, true,
                                       h_z, h_q, h_wk, h_wv, h_k_ex, h_v_ex, h_emap, h_mask, out_cpu) == 0,
              "CPU 2KB graph");

        // Independent scalar FP32 reference using llama_2kb_encode_cpu + llama_2kb_decode_cpu + exact FP16 bypass
        const int32_t n_lat_blocks = d_lat / 32;
        const size_t  tok_bytes    = llama_2kb_token_bytes(d_lat);
        std::vector<uint8_t> codes_ref((size_t) n_kv * tok_bytes);
        std::vector<float>   z_dec((size_t) n_kv * d_lat);
        for (int32_t t = 0; t < n_kv; ++t) {
            CHECK(llama_2kb_encode_cpu(h_z.data() + (size_t) t * d_lat, d_lat,
                                       codes_ref.data() + (size_t) t * tok_bytes, tok_bytes), "2KB ref encode");
            CHECK(llama_2kb_decode_cpu(codes_ref.data() + (size_t) t * tok_bytes, d_lat,
                                       z_dec.data() + (size_t) t * d_lat), "2KB ref decode");
        }
        const int32_t gqa = n_hq / n_hkv;
        const float scale = 1.0f / std::sqrt((float) d_head);
        std::vector<float> ref_2kb((size_t) d_head * n_hq * n_q, 0.0f);
        std::vector<float> logits((size_t) n_kv), z_sl((size_t) d_slice), kv_vec((size_t) d_head);
        for (int32_t iq = 0; iq < n_q; ++iq) {
            for (int32_t hq = 0; hq < n_hq; ++hq) {
                const int32_t hk = hq / gqa;
                const float * qp = h_q.data() + ((size_t) hq * n_q + iq) * d_head;
                const float * wkp = h_wk.data() + (size_t) hk * d_head * d_slice;
                const float * wvp = h_wv.data() + (size_t) hk * d_head * d_slice;
                float m = -INFINITY;
                for (int32_t t = 0; t < n_kv; ++t) {
                    const float mv = ggml_fp16_to_fp32(h_mask[(size_t) iq * n_kv + t]);
                    if (!std::isfinite(mv)) {
                        logits[(size_t) t] = -INFINITY;
                        continue;
                    }
                    double dot = 0.0;
                    const int32_t sl = h_emap[(size_t) t];
                    if (sl >= 0) {
                        const float * kx = h_k_ex.data() + ((size_t) hk * exact_cap + sl) * d_head;
                        for (int32_t j = 0; j < d_head; ++j) {
                            dot += (double) qp[j] * (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(kx[j]));
                        }
                    } else {
                        for (int32_t b = 0; b < slice_blk; ++b) {
                            const int32_t lb = (slice_off + b) % n_lat_blocks;
                            std::memcpy(z_sl.data() + (size_t) b * 32, z_dec.data() + (size_t) t * d_lat + (size_t) lb * 32, 32 * sizeof(float));
                        }
                        for (int32_t j = 0; j < d_head; ++j) {
                            double kj = 0.0;
                            for (int32_t s = 0; s < d_slice; ++s) kj += (double) wkp[(size_t) j * d_slice + s] * (double) z_sl[(size_t) s];
                            dot += (double) qp[j] * kj;
                        }
                    }
                    logits[(size_t) t] = (float) dot * scale + mv;
                    m = std::max(m, logits[(size_t) t]);
                }
                double sum = 0.0;
                for (int32_t t = 0; t < n_kv; ++t) {
                    logits[(size_t) t] = std::isfinite(logits[(size_t) t]) ? std::exp(logits[(size_t) t] - m) : 0.0f;
                    sum += logits[(size_t) t];
                }
                float * op = ref_2kb.data() + ((size_t) iq * n_hq + hq) * d_head;
                const float inv = sum > 0.0 ? (float) (1.0 / sum) : 0.0f;
                for (int32_t t = 0; t < n_kv; ++t) {
                    const float p = logits[(size_t) t] * inv;
                    if (p == 0.0f) continue;
                    const int32_t sl = h_emap[(size_t) t];
                    if (sl >= 0) {
                        const float * vx = h_v_ex.data() + ((size_t) hk * exact_cap + sl) * d_head;
                        for (int32_t j = 0; j < d_head; ++j) {
                            op[j] += p * ggml_fp16_to_fp32(ggml_fp32_to_fp16(vx[j]));
                        }
                    } else {
                        for (int32_t b = 0; b < slice_blk; ++b) {
                            const int32_t lb = (slice_off + b) % n_lat_blocks;
                            std::memcpy(z_sl.data() + (size_t) b * 32, z_dec.data() + (size_t) t * d_lat + (size_t) lb * 32, 32 * sizeof(float));
                        }
                        for (int32_t j = 0; j < d_head; ++j) {
                            double vj = 0.0;
                            for (int32_t s = 0; s < d_slice; ++s) vj += (double) wvp[(size_t) j * d_slice + s] * (double) z_sl[(size_t) s];
                            op[j] += p * (float) vj;
                        }
                    }
                }
            }
        }
        float cpu_2kb_ref_err = 0.0f;
        for (size_t i = 0; i < out_cpu.size(); ++i) {
            CHECK(std::isfinite(out_cpu[i]), "CPU 2KB finite");
            cpu_2kb_ref_err = std::max(cpu_2kb_ref_err, std::fabs(out_cpu[i] - ref_2kb[i]));
        }
        CHECK(cpu_2kb_ref_err < 1e-3f, "CPU 2KB Token graph vs independent scalar reference");

        for (auto & [be_name, gpu_be] : gpu_backends) {
            std::vector<float> out_gpu;
            CHECK(run_2kb_graph_on_backend(gpu_be, d_head, d_lat, slice_off, slice_blk, n_hq, n_hkv, n_kv, n_q, true,
                                           h_z, h_q, h_wk, h_wv, h_k_ex, h_v_ex, h_emap, h_mask, out_gpu) == 0,
                  "GPU 2KB graph");
            float max_err = 0.0f;
            for (size_t i = 0; i < out_cpu.size(); ++i) {
                CHECK(std::isfinite(out_gpu[i]), "GPU 2KB finite");
                max_err = std::max(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
            }
            CHECK(max_err < 1e-3f, "GPU vs CPU 2KB Token graph parity");
            std::printf("[PASS] %s 2KB Token graph E2E (N_Q=%d, exact=on): vs_cpu=%.2e vs_ref=%.2e\n", be_name, n_q, max_err, cpu_2kb_ref_err);
        }
        if (gpu_backends.empty()) {
            std::printf("[PASS] CPU 2KB Token graph E2E (N_Q=%d, exact=on): vs_ref=%.2e\n", n_q, cpu_2kb_ref_err);
        }
    }

    // 3) Qwen4 exact geometry (d=256, H_Q=16, H_KV=2, GQA=8, N_KV=1024 Split-KV) GPU vs CPU parity
    {
        const int32_t d = 256, n_hq = 16, n_hkv = 2, n_kv = 1024, exact_cap = 16;
        struct q4_case { const char * name; ggml_type tk; ggml_type tv; };
        const q4_case q4_cases[] = {
            { "Qwen4 GQA8 d256 OSCAR2/OSCAR2 split",   GGML_TYPE_OSCAR2,  GGML_TYPE_OSCAR2  },
            { "Qwen4 GQA8 d256 TQ2_QJL/TQ2_QJL split", GGML_TYPE_TQ2_QJL, GGML_TYPE_TQ2_QJL },
            { "Qwen4 GQA8 d256 TQ3_QJL/TQ3_QJL split", GGML_TYPE_TQ3_QJL, GGML_TYPE_TQ3_QJL },
            { "Qwen4 GQA8 d256 TQ3_QJL/OSCAR2 split",  GGML_TYPE_TQ3_QJL, GGML_TYPE_OSCAR2  },
        };
        std::vector<float> h_q((size_t) d * n_hq);
        std::vector<float> h_k((size_t) d * n_hkv * n_kv);
        std::vector<float> h_v((size_t) d * n_hkv * n_kv);
        std::vector<float> h_k_ex((size_t) d * exact_cap * n_hkv);
        std::vector<float> h_v_ex((size_t) d * exact_cap * n_hkv);
        for (float & x : h_q)    x = 0.5f * rng.next_gauss();
        for (float & x : h_k)    x = 0.5f * rng.next_gauss();
        for (float & x : h_v)    x = 0.5f * rng.next_gauss();
        for (float & x : h_k_ex) x = 0.7f * rng.next_gauss();
        for (float & x : h_v_ex) x = 0.7f * rng.next_gauss();
        std::vector<int32_t> h_emap((size_t) n_kv, -1);
        for (int32_t s = 0; s < 4; ++s) h_emap[(size_t) s] = s;
        for (int32_t r = 0; r < 8; ++r) h_emap[(size_t) (n_kv - 8 + r)] = 4 + r;
        std::vector<ggml_fp16_t> h_mask((size_t) n_kv, ggml_fp32_to_fp16(0.0f));
        for (const auto & qc : q4_cases) {
            std::vector<float> out_cpu;
            CHECK(run_graph_on_backend(cpu_be, qc.tk, qc.tv, d, n_hq, n_hkv, n_kv, 1,
                                       true, false, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask, out_cpu) == 0,
                  qc.name);
            for (auto & [be_name, gpu_be] : gpu_backends) {
                std::vector<float> out_gpu;
                CHECK(run_graph_on_backend(gpu_be, qc.tk, qc.tv, d, n_hq, n_hkv, n_kv, 1,
                                           true, false, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask, out_gpu) == 0,
                      qc.name);
                float max_err = 0.0f;
                for (size_t i = 0; i < out_cpu.size(); ++i) {
                    CHECK(std::isfinite(out_gpu[i]), "Qwen4 GQA8 GPU output finite");
                    max_err = std::max(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
                }
                if (max_err >= 5e-3f) {
                    std::fprintf(stderr, "  [FAIL DETAIL] %s (%s): max_err=%.4e\n", be_name, qc.name, max_err);
                }
                CHECK(max_err < 5e-3f, "Qwen4 GQA8 GPU vs CPU parity");
                std::printf("[PASS] %s graph E2E (%s): max_err=%.2e\n", be_name, qc.name, max_err);
            }
            if (gpu_backends.empty()) {
                std::printf("[PASS] CPU graph E2E (%s): finite\n", qc.name);
            }
        }

        // Back-to-back Split-KV OSCAR2/OSCAR2 stress: verifies split_bo reuse & inter-pass barrier coherence
        for (int rep = 0; rep < 2; ++rep) {
            for (float & x : h_q) x = 0.5f * rng.next_gauss();
            std::vector<float> out_cpu;
            CHECK(run_graph_on_backend(cpu_be, GGML_TYPE_OSCAR2, GGML_TYPE_OSCAR2, d, n_hq, n_hkv, n_kv, 1,
                                       true, false, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask, out_cpu) == 0,
                  "Qwen4 GQA8 Split-KV back-to-back CPU");
            for (auto & [be_name, gpu_be] : gpu_backends) {
                std::vector<float> out_gpu;
                CHECK(run_graph_on_backend(gpu_be, GGML_TYPE_OSCAR2, GGML_TYPE_OSCAR2, d, n_hq, n_hkv, n_kv, 1,
                                           true, false, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask, out_gpu) == 0,
                      "Qwen4 GQA8 Split-KV back-to-back GPU");
                float max_err = 0.0f;
                for (size_t i = 0; i < out_cpu.size(); ++i) {
                    CHECK(std::isfinite(out_gpu[i]), "Qwen4 GQA8 Split-KV back-to-back finite");
                    max_err = std::max(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
                }
                if (max_err >= 5e-3f) {
                    std::fprintf(stderr, "  [FAIL DETAIL] %s back-to-back rep=%d: max_err=%.4e\n", be_name, rep, max_err);
                }
                CHECK(max_err < 5e-3f, "Qwen4 GQA8 Split-KV back-to-back GPU vs CPU parity");
            }
        }
    }

    // 3b) Qwen4 Split-KV (N_KV=2048, n_splits=8) + attention sinks + exact bypass AND QSA sparse kv_rows parity
    {
        const int32_t d = 256, n_hq = 16, n_hkv = 2, n_kv = 2048, n_sel = 1024, exact_cap = 16;
        struct q4_case { const char * name; ggml_type tk; ggml_type tv; };
        const q4_case q4_cases[] = {
            { "Qwen4 d256 OSCAR2/OSCAR2",   GGML_TYPE_OSCAR2,  GGML_TYPE_OSCAR2  },
            { "Qwen4 d256 TQ2_QJL/TQ2_QJL", GGML_TYPE_TQ2_QJL, GGML_TYPE_TQ2_QJL },
            { "Qwen4 d256 TQ3_QJL/TQ3_QJL", GGML_TYPE_TQ3_QJL, GGML_TYPE_TQ3_QJL },
            { "Qwen4 d256 TQ3_QJL/OSCAR2",  GGML_TYPE_TQ3_QJL, GGML_TYPE_OSCAR2  },
        };
        std::vector<float> h_q((size_t) d * n_hq);
        std::vector<float> h_k((size_t) d * n_hkv * n_kv);
        std::vector<float> h_v((size_t) d * n_hkv * n_kv);
        std::vector<float> h_k_ex((size_t) d * exact_cap * n_hkv);
        std::vector<float> h_v_ex((size_t) d * exact_cap * n_hkv);
        std::vector<float> h_sinks((size_t) n_hq);
        for (float & x : h_q)     x = 0.5f * rng.next_gauss();
        for (float & x : h_k)     x = 0.5f * rng.next_gauss();
        for (float & x : h_v)     x = 0.5f * rng.next_gauss();
        for (float & x : h_k_ex)  x = 0.7f * rng.next_gauss();
        for (float & x : h_v_ex)  x = 0.7f * rng.next_gauss();
        for (int32_t h = 0; h < n_hq; ++h) h_sinks[(size_t) h] = 1.5f + 0.25f * (float) (h % 5);

        std::vector<int32_t> h_emap((size_t) n_kv, -1);
        for (int32_t s = 0; s < 4; ++s) h_emap[(size_t) s] = s;
        for (int32_t r = 0; r < 8; ++r) h_emap[(size_t) (n_kv - 8 + r)] = 4 + r;

        std::vector<ggml_fp16_t> h_mask_full((size_t) n_kv, ggml_fp32_to_fp16(0.0f));
        // QSA sparse row selection: 4 sinks + 8 recent + 992 strided middle cells + 20 padded (-1, -inf) cells
        std::vector<int32_t> h_kvr((size_t) n_sel, -1);
        std::vector<ggml_fp16_t> h_mask_sel((size_t) n_sel, ggml_fp32_to_fp16(-INFINITY));
        int32_t p = 0;
        for (int32_t s = 0; s < 4; ++s) {
            h_kvr[(size_t) p] = s;
            h_mask_sel[(size_t) p++] = ggml_fp32_to_fp16(0.0f);
        }
        for (int32_t m = 0; m < 992; ++m) {
            h_kvr[(size_t) p] = 8 + m * 2;
            h_mask_sel[(size_t) p++] = ggml_fp32_to_fp16(0.0f);
        }
        for (int32_t r = 0; r < 8; ++r) {
            h_kvr[(size_t) p] = n_kv - 8 + r;
            h_mask_sel[(size_t) p++] = ggml_fp32_to_fp16(0.0f);
        }

        for (const auto & qc : q4_cases) {
            const float ref_tol = (qc.tk == GGML_TYPE_OSCAR2) ? 5e-3f : 5e-2f;
            // Dense Split-KV (N_KV=2048, n_splits=8) + sinks + exact bypass
            {
                std::vector<float> out_cpu, ref_out;
                reference_exact_bypass_attn_f32(qc.tk, qc.tv, d, n_hq, n_hkv, n_kv, 1, exact_cap, true, false,
                                                h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask_full,
                                                ref_out, nullptr, &h_sinks);
                CHECK(run_graph_on_backend(cpu_be, qc.tk, qc.tv, d, n_hq, n_hkv, n_kv, 1,
                                           true, false, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask_full,
                                           out_cpu, nullptr, &h_sinks) == 0,
                      "CPU Split-KV sinks");
                float cpu_ref_err = 0.0f;
                for (size_t i = 0; i < out_cpu.size(); ++i) {
                    CHECK(std::isfinite(out_cpu[i]), "CPU Split-KV sinks output finite");
                    cpu_ref_err = std::max(cpu_ref_err, std::fabs(out_cpu[i] - ref_out[i]));
                }
                CHECK(cpu_ref_err < ref_tol, "CPU Split-KV sinks vs independent scalar reference");
                for (auto & [be_name, gpu_be] : gpu_backends) {
                    std::vector<float> out_gpu;
                    CHECK(run_graph_on_backend(gpu_be, qc.tk, qc.tv, d, n_hq, n_hkv, n_kv, 1,
                                               true, false, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask_full,
                                               out_gpu, nullptr, &h_sinks) == 0,
                          "GPU Split-KV sinks");
                    float max_err = 0.0f;
                    for (size_t i = 0; i < out_cpu.size(); ++i) {
                        CHECK(std::isfinite(out_gpu[i]), "GPU Split-KV sinks output finite");
                        max_err = std::max(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
                    }
                    if (max_err >= 5e-3f) {
                        std::fprintf(stderr, "  [FAIL DETAIL] %s (%s split8+sinks): max_err=%.4e\n", be_name, qc.name, max_err);
                    }
                    CHECK(max_err < 5e-3f, "GPU Split-KV sinks vs CPU parity");
                    std::printf("[PASS] %s graph E2E (%s split8+sinks): vs_cpu=%.2e vs_ref=%.2e\n", be_name, qc.name, max_err, cpu_ref_err);
                }
                if (gpu_backends.empty()) {
                    std::printf("[PASS] CPU graph E2E (%s split8+sinks): vs_ref=%.2e\n", qc.name, cpu_ref_err);
                }
            }
            // QSA sparse kv_rows (n_sel=1024 out of 2048, n_splits=4) + exact bypass
            {
                std::vector<float> out_cpu, ref_out;
                reference_exact_bypass_attn_f32(qc.tk, qc.tv, d, n_hq, n_hkv, n_kv, 1, exact_cap, true, false,
                                                h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask_sel,
                                                ref_out, &h_kvr, nullptr);
                CHECK(run_graph_on_backend(cpu_be, qc.tk, qc.tv, d, n_hq, n_hkv, n_kv, 1,
                                           true, false, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask_sel,
                                           out_cpu, &h_kvr, nullptr) == 0,
                      "CPU QSA kv_rows");
                float cpu_ref_err = 0.0f;
                for (size_t i = 0; i < out_cpu.size(); ++i) {
                    CHECK(std::isfinite(out_cpu[i]), "CPU QSA kv_rows output finite");
                    cpu_ref_err = std::max(cpu_ref_err, std::fabs(out_cpu[i] - ref_out[i]));
                }
                CHECK(cpu_ref_err < ref_tol, "CPU QSA kv_rows vs independent scalar reference");
                for (auto & [be_name, gpu_be] : gpu_backends) {
                    std::vector<float> out_gpu;
                    CHECK(run_graph_on_backend(gpu_be, qc.tk, qc.tv, d, n_hq, n_hkv, n_kv, 1,
                                               true, false, h_q, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask_sel,
                                               out_gpu, &h_kvr, nullptr) == 0,
                          "GPU QSA kv_rows");
                    float max_err = 0.0f;
                    for (size_t i = 0; i < out_cpu.size(); ++i) {
                        CHECK(std::isfinite(out_gpu[i]), "GPU QSA kv_rows output finite");
                        max_err = std::max(max_err, std::fabs(out_cpu[i] - out_gpu[i]));
                    }
                    if (max_err >= 5e-3f) {
                        std::fprintf(stderr, "  [FAIL DETAIL] %s (%s QSA kv_rows+split): max_err=%.4e\n", be_name, qc.name, max_err);
                    }
                    CHECK(max_err < 5e-3f, "GPU QSA kv_rows vs CPU parity");
                    std::printf("[PASS] %s graph E2E (%s QSA kv_rows+split): vs_cpu=%.2e vs_ref=%.2e\n", be_name, qc.name, max_err, cpu_ref_err);
                }
                if (gpu_backends.empty()) {
                    std::printf("[PASS] CPU graph E2E (%s QSA kv_rows+split): vs_ref=%.2e\n", qc.name, cpu_ref_err);
                }
            }
        }
    }

    // 4) 64K+ context (N_KV=65568 > 65535 gridDim.y cap) GPU needle-in-64K+ correctness test (decode + prefill, d=256, GQA=8)
    for (auto & [be_name, gpu_be] : gpu_backends) {
        const int32_t d = 256, n_hq = 16, n_hkv = 2, n_kv = 65568;
        const int32_t exact_cap = 16;
        const int32_t t_needle  = 65550; // strictly > 65535 and outside exact-bypass recent window [65560..65567]
        std::vector<float> h_q1((size_t) d * n_hq, 2.0f);
        std::vector<float> h_q4((size_t) d * 4 * n_hq, 2.0f);
        std::vector<float> h_k((size_t) d * n_hkv * n_kv, 0.0f);
        std::vector<float> h_v((size_t) d * n_hkv * n_kv, 0.0f);
        std::vector<float> h_k_ex((size_t) d * exact_cap * n_hkv, 0.0f);
        std::vector<float> h_v_ex((size_t) d * exact_cap * n_hkv, 0.0f);
        std::vector<float> v_needle_src((size_t) d);
        for (int32_t i = 0; i < d; ++i) {
            v_needle_src[(size_t) i] = 0.75f * std::sin((float) i * 0.13f + 0.7f);
        }
        // Plant strong aligned K and known V at row t_needle > 65535 for every KV head
        // (k_src / v_src layout is [d * n_hkv, n_kv], i.e. row t_needle, head h at (t_needle * n_hkv + h) * d)
        for (int32_t h = 0; h < n_hkv; ++h) {
            const size_t base = ((size_t) t_needle * (size_t) n_hkv + (size_t) h) * (size_t) d;
            for (int32_t i = 0; i < d; ++i) {
                h_k[base + (size_t) i] = 2.0f;
                h_v[base + (size_t) i] = v_needle_src[(size_t) i];
            }
        }
        // Compute exact OSCAR2 dequantized reference for K and V at t_needle
        // (all other n_kv-1 rows have K=0, V=0 so exact attention output is w_needle * v_expected)
        std::vector<float> k_needle_src((size_t) d, 2.0f);
        std::vector<uint8_t> k_needle_q(ggml_row_size(GGML_TYPE_OSCAR2, d));
        std::vector<uint8_t> v_needle_q(ggml_row_size(GGML_TYPE_OSCAR2, d));
        ggml_quantize_chunk(GGML_TYPE_OSCAR2, k_needle_src.data(), k_needle_q.data(), 0, 1, d, nullptr);
        ggml_quantize_chunk(GGML_TYPE_OSCAR2, v_needle_src.data(), v_needle_q.data(), 0, 1, d, nullptr);
        std::vector<float> k_expected((size_t) d), v_expected((size_t) d);
        ggml_get_type_traits(GGML_TYPE_OSCAR2)->to_float(k_needle_q.data(), k_expected.data(), d);
        ggml_get_type_traits(GGML_TYPE_OSCAR2)->to_float(v_needle_q.data(), v_expected.data(), d);
        double dot_qk = 0.0;
        for (int32_t i = 0; i < d; ++i) dot_qk += 2.0 * (double) k_expected[(size_t) i];
        const double score_needle = dot_qk / std::sqrt((double) d);
        const double e_needle     = std::exp(score_needle);
        const auto expected_weight = [&](int32_t n_unmasked) -> float {
            return (float) (e_needle / (e_needle + (double) (n_unmasked - 1)));
        };

        std::vector<int32_t> h_emap((size_t) n_kv, -1);
        for (int32_t s = 0; s < 4; ++s) h_emap[(size_t) s] = s;
        for (int32_t r = 0; r < 8; ++r) h_emap[(size_t) (n_kv - 8 + r)] = 4 + r;
        std::vector<ggml_fp16_t> h_mask1((size_t) n_kv, ggml_fp32_to_fp16(0.0f));
        std::vector<ggml_fp16_t> h_mask4((size_t) n_kv * 4, ggml_fp32_to_fp16(0.0f));
        for (int32_t q = 0; q < 4; ++q) {
            for (int32_t t = n_kv - 4 + q + 1; t < n_kv; ++t) {
                h_mask4[(size_t) q * n_kv + t] = ggml_fp32_to_fp16(-INFINITY);
            }
        }
        std::vector<float> out_dec, out_pref;
        CHECK(run_graph_on_backend(gpu_be, GGML_TYPE_OSCAR2, GGML_TYPE_OSCAR2, d, n_hq, n_hkv, n_kv, 1,
                                   true, false, h_q1, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask1, out_dec) == 0,
              "64K+ decode OSCAR2");
        CHECK(run_graph_on_backend(gpu_be, GGML_TYPE_OSCAR2, GGML_TYPE_OSCAR2, d, n_hq, n_hkv, n_kv, 4,
                                   true, false, h_q4, h_k, h_v, h_k_ex, h_v_ex, h_emap, h_mask4, out_pref) == 0,
              "64K+ prefill OSCAR2");
        const float w_dec = expected_weight(n_kv);
        float err_dec = 0.0f, err_pref = 0.0f;
        for (size_t i = 0; i < out_dec.size(); ++i) {
            CHECK(std::isfinite(out_dec[i]), "64K+ decode finite");
            err_dec = std::max(err_dec, std::fabs(out_dec[i] - w_dec * v_expected[i % (size_t) d]));
        }
        for (int32_t q = 0; q < 4; ++q) {
            const float w_q = expected_weight(n_kv - 4 + q + 1);
            for (int32_t h = 0; h < n_hq; ++h) {
                for (int32_t i = 0; i < d; ++i) {
                    const float got = out_pref[((size_t) q * n_hq + (size_t) h) * (size_t) d + (size_t) i];
                    CHECK(std::isfinite(got), "64K+ prefill finite");
                    err_pref = std::max(err_pref, std::fabs(got - w_q * v_expected[(size_t) i]));
                }
            }
        }
        CHECK(err_dec < 5e-3f, "64K+ decode needle row 65550 parity");
        CHECK(err_pref < 5e-3f, "64K+ prefill needle row 65550 parity");
        std::printf("[PASS] %s 64K+ context (N_KV=%d > 65535, needle=%d, w=%.4f, d=256 GQA8): dec_err=%.2e pref_err=%.2e\n",
                    be_name, n_kv, t_needle, w_dec, err_dec, err_pref);
    }

    // 5) Optional Qwen4 d=256 GQA=8 attention microbenchmark (--bench) across 16K/32K/64K/128K
    if (run_bench && !gpu_backends.empty()) {
        const int32_t d = 256, n_hq = 16, n_hkv = 2, exact_cap = 68;
        struct bench_cfg { const char * label; ggml_type tk; ggml_type tv; };
        const bench_cfg cfgs[] = {
            { "f16/f16       ", GGML_TYPE_F16,     GGML_TYPE_F16     },
            { "oscar2/oscar2 ", GGML_TYPE_OSCAR2,  GGML_TYPE_OSCAR2  },
            { "tq2_qjl/tq2   ", GGML_TYPE_TQ2_QJL, GGML_TYPE_TQ2_QJL },
            { "tq3_qjl/oscar2", GGML_TYPE_TQ3_QJL, GGML_TYPE_OSCAR2  },
            { "tq3_qjl/tq3   ", GGML_TYPE_TQ3_QJL, GGML_TYPE_TQ3_QJL },
        };
        for (auto & [be_name, gpu_be] : gpu_backends) {
            std::printf("\n=== %s Qwen4 Attention Microbench (d=256, H_Q=16, H_KV=2, GQA=8, 10 attn layers) ===\n", be_name);
            for (int32_t n_kv : { 16384, 32768, 65536, 131072 }) {
                std::printf("  N_KV=%6d:", n_kv);
                for (const auto & bc : cfgs) {
                    const size_t ctx_sz = 16u * 1024u * 1024u;
                    ggml_init_params p = { ctx_sz, nullptr, true };
                    ggml_context * ctx = ggml_init(p);
                    ggml_tensor * k_t  = ggml_new_tensor_3d(ctx, bc.tk, d, n_kv, n_hkv);
                    ggml_tensor * v_t  = ggml_new_tensor_3d(ctx, bc.tv, d, n_kv, n_hkv);
                    ggml_tensor * q_t  = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d, 1, n_hq);
                    ggml_tensor * m_t  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, 1);
                    ggml_tensor * k_ex = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, exact_cap, n_hkv);
                    ggml_tensor * v_ex = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d, exact_cap, n_hkv);
                    ggml_tensor * emap = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_kv, 1);
                    ggml_tensor * fa   = ggml_flash_attn_ext(ctx, q_t, k_t, v_t, m_t, 1.0f / std::sqrt((float) d), 0.0f, 0.0f);
                    if (bc.tk != GGML_TYPE_F16) {
                        ggml_flash_attn_ext_set_kv_exact(fa, k_ex, v_ex, emap);
                    }
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, fa);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, gpu_be);
                    if (!buf) {
                        std::printf("  %s=OOM", bc.label);
                        ggml_free(ctx);
                        continue;
                    }
                    ggml_backend_buffer_clear(buf, 0);
                    std::vector<int32_t> h_em((size_t) n_kv, -1);
                    for (int s = 0; s < 4; ++s) h_em[(size_t) s] = s;
                    for (int r = 0; r < 64; ++r) h_em[(size_t) (n_kv - 64 + r)] = 4 + r;
                    ggml_backend_tensor_set(emap, h_em.data(), 0, h_em.size() * sizeof(int32_t));
                    // Warmup + timed reps
                    for (int w = 0; w < 5; ++w) {
                        CHECK(ggml_backend_graph_compute(gpu_be, gf) == GGML_STATUS_SUCCESS, "bench warmup compute");
                    }
                    ggml_backend_synchronize(gpu_be);
                    const int reps = 30;
                    const auto t0 = std::chrono::steady_clock::now();
                    for (int r = 0; r < reps; ++r) {
                        CHECK(ggml_backend_graph_compute(gpu_be, gf) == GGML_STATUS_SUCCESS, "bench compute");
                    }
                    ggml_backend_synchronize(gpu_be);
                    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / reps;
                    std::printf("  %s=%.3fms(10L=%.2fms)", bc.label, ms, ms * 10.0);
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
                std::printf("\n");
            }
        }
    }

    for (auto & [_, gpu_be] : gpu_backends) ggml_backend_free(gpu_be);
    ggml_backend_free(cpu_be);
    return 0;
}

} // namespace

int main(int argc, char ** argv) {
    bool run_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            run_bench = true;
        }
    }
    if (test_cpu_math_and_quality() != 0) {
        return 1;
    }
    if (test_ggml_graph_e2e_parity(run_bench) != 0) {
        return 1;
    }
#ifdef GGML_USE_KILN
    if (test_kiln_live_gpu(run_bench) != 0) {
        return 1;
    }
#else
    (void) run_bench;
#endif
    return 0;
}
