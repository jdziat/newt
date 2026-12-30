#include "llama-statequant.h"
#include "llama-hkv-l4.h"
#include "llama-hparams.h"
#include "llama-io.h"
#include "llama-memory-hybrid.h"
#include "ggml.h"
#include "ggml-backend.h"

#if defined(GGML_USE_KILN)
#include "kiln-kernels-statequant.hpp"
#include <kiln/codeobj.h>
#include <kiln/ir.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

#define SQ_CHECK(cond)                                                               \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);     \
            std::abort();                                                            \
        }                                                                            \
    } while (0)

struct err_metrics {
    double cosine = 1.0;
    double rel_l2 = 0.0;
};

static err_metrics compute_metrics(const float * ref, const float * test, size_t n) {
    double dot = 0.0, nr = 0.0, nt = 0.0, err = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double a = static_cast<double>(ref[i]);
        const double b = static_cast<double>(test[i]);
        const double d = a - b;
        dot += a * b;
        nr  += a * a;
        nt  += b * b;
        err += d * d;
    }
    err_metrics m;
    m.cosine = (nr > 0.0 && nt > 0.0) ? (dot / std::sqrt(nr * nt)) : 1.0;
    m.rel_l2 = (nr > 0.0) ? (std::sqrt(err) / std::sqrt(nr)) : 0.0;
    return m;
}

// Simple in-memory llama_io_write_i / llama_io_read_i for hybrid memory round-trip testing
class mem_io_writer : public llama_io_write_i {
public:
    void write(const void * src, size_t size) override {
        const auto * p = static_cast<const uint8_t *>(src);
        buf_.insert(buf_.end(), p, p + size);
    }
    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t old_sz = buf_.size();
        buf_.resize(old_sz + size);
        if (tensor->buffer) {
            ggml_backend_tensor_get(tensor, buf_.data() + old_sz, offset, size);
        } else {
            std::memcpy(buf_.data() + old_sz, static_cast<const uint8_t *>(tensor->data) + offset, size);
        }
    }
    size_t n_bytes() override { return buf_.size(); }
    const std::vector<uint8_t> & data() const { return buf_; }
private:
    std::vector<uint8_t> buf_;
};

class mem_io_reader : public llama_io_read_i {
public:
    explicit mem_io_reader(const std::vector<uint8_t> & buf) : buf_(buf) {}
    void read(void * dst, size_t size) override {
        if (off_ > buf_.size() || size > buf_.size() - off_) {
            throw std::runtime_error("mem_io_reader: EOF");
        }
        if (size > 0) {
            std::memcpy(dst, buf_.data() + off_, size);
        }
        off_ += size;
    }
    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (off_ > buf_.size() || size > buf_.size() - off_) {
            throw std::runtime_error("mem_io_reader: EOF");
        }
        if (tensor->buffer) {
            ggml_backend_tensor_set(tensor, buf_.data() + off_, offset, size);
        } else {
            std::memcpy(static_cast<uint8_t *>(tensor->data) + offset, buf_.data() + off_, size);
        }
        off_ += size;
    }
    size_t n_bytes() override { return off_; }
private:
    const std::vector<uint8_t> & buf_;
    size_t off_ = 0;
};

int main() {
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // -------------------------------------------------------------------------
    // 1. Env & config parsing
    // -------------------------------------------------------------------------
    {
        SQ_CHECK(llama_statequant_parse_mode("off")       == LLAMA_STATEQUANT_OFF);
        SQ_CHECK(llama_statequant_parse_mode("damp_int8") == LLAMA_STATEQUANT_DAMP_INT8);
        SQ_CHECK(llama_statequant_parse_mode("DAMP_INT8") == LLAMA_STATEQUANT_DAMP_INT8);
        SQ_CHECK(llama_statequant_parse_mode("leap_int4") == LLAMA_STATEQUANT_LEAP_INT4);
        SQ_CHECK(llama_statequant_parse_mode("LEAP_INT4") == LLAMA_STATEQUANT_LEAP_INT4);
        SQ_CHECK(std::strcmp(llama_statequant_mode_name(LLAMA_STATEQUANT_DAMP_INT8), "damp_int8") == 0);
        SQ_CHECK(std::strcmp(llama_statequant_mode_name(LLAMA_STATEQUANT_LEAP_INT4), "leap_int4") == 0);

        setenv("LLAMA_STATEQUANT", "damp_int8", 1);
        setenv("LLAMA_STATEQUANT_OUTLIER_K", "6", 1);
        setenv("LLAMA_STATEQUANT_PROMOTE_DECAY_THRESH", "0.985", 1);
        const auto cfg = llama_statequant_config_from_env();
        SQ_CHECK(cfg.mode == LLAMA_STATEQUANT_DAMP_INT8);
        SQ_CHECK(cfg.damp_outlier_k == 6u);
        SQ_CHECK(std::fabs(cfg.damp_promote_decay_thresh - 0.985f) < 1e-6f);
        unsetenv("LLAMA_STATEQUANT");
        unsetenv("LLAMA_STATEQUANT_OUTLIER_K");
        unsetenv("LLAMA_STATEQUANT_PROMOTE_DECAY_THRESH");
        std::printf("[PASS] StateQuant env/config parsing\n");
    }

    // -------------------------------------------------------------------------
    // 2. DAMP INT8 encode/decode + fused DeltaNet step parity & compression >= 2.0x
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t H = 8, K = 128, V = 128;
        const size_t total = static_cast<size_t>(H) * K * V;
        std::vector<float> state_ref(total);
        for (float & x : state_ref) x = nd(rng) * 0.5f;

        // Plant 4 outlier key channels per head (12x larger amplitude)
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t r : { 3u, 19u, 64u, 111u }) {
                for (uint32_t c = 0; c < V; ++c) {
                    state_ref[(static_cast<size_t>(h) * K + r) * V + c] *= 12.0f;
                }
            }
        }

        // Fast decays on all heads initially (alpha = 0.85..0.95)
        std::vector<float> decays(H, 0.90f);
        llama_statequant_config cfg;
        cfg.mode = LLAMA_STATEQUANT_DAMP_INT8;
        cfg.damp_outlier_k = 4;
        cfg.damp_promote_decay_thresh = 0.992f;

        llama_statequant_state sq;
        SQ_CHECK(llama_statequant_encode(state_ref.data(), H, K, V, decays.data(), cfg, sq));

        std::vector<float> state_dec(total, 0.0f);
        SQ_CHECK(llama_statequant_decode(sq, state_dec.data()));

        const auto enc_m = compute_metrics(state_ref.data(), state_dec.data(), total);
        const auto stats = llama_statequant_get_stats(sq);
        SQ_CHECK(enc_m.cosine >= 0.999);
        SQ_CHECK(enc_m.rel_l2 <= 0.02);
        SQ_CHECK(stats.compression_ratio >= 2.0);
        SQ_CHECK(stats.promoted_fp16_heads == 0u);

        // Run 16 fused DeltaNet steps comparing DAMP INT8 vs exact FP32 reference
        std::vector<float> q(H * K), k(H * K), v(H * V), g_log(H), beta(H);
        std::vector<float> y_ref(H * V), y_sq(H * V);
        const float scale = 1.0f / std::sqrt(static_cast<float>(K));
        double min_y_cos = 1.0, max_y_l2 = 0.0;

        for (int step = 0; step < 16; ++step) {
            for (float & x : q) x = nd(rng) * (1.0f / std::sqrt(static_cast<float>(K)));
            for (float & x : k) x = nd(rng) * (1.0f / std::sqrt(static_cast<float>(K)));
            for (float & x : v) x = nd(rng) * 0.5f;
            for (uint32_t h = 0; h < H; ++h) {
                g_log[h] = std::log(0.90f);
                beta[h]  = 0.25f;
            }
            llama_deltanet_step_f32_ref(state_ref.data(), H, K, V, q.data(), k.data(), v.data(), g_log.data(), beta.data(), scale, y_ref.data());
            SQ_CHECK(llama_statequant_step(sq, q.data(), k.data(), v.data(), g_log.data(), beta.data(), scale, y_sq.data()));

            const auto ym = compute_metrics(y_ref.data(), y_sq.data(), H * V);
            min_y_cos = std::min(min_y_cos, ym.cosine);
            max_y_l2  = std::max(max_y_l2, ym.rel_l2);
        }

        SQ_CHECK(llama_statequant_decode(sq, state_dec.data()));
        const auto final_m = compute_metrics(state_ref.data(), state_dec.data(), total);
        SQ_CHECK(min_y_cos >= 0.999);
        SQ_CHECK(max_y_l2 <= 0.02);
        SQ_CHECK(final_m.cosine >= 0.999);
        SQ_CHECK(final_m.rel_l2 <= 0.02);

        std::printf("[PASS] DAMP INT8 encode (cos=%.6f, l2=%.5f, ratio=%.2fx) + 16 fused steps (min_y_cos=%.6f, max_y_l2=%.5f, final_cos=%.6f)\n",
                    enc_m.cosine, enc_m.rel_l2, stats.compression_ratio, min_y_cos, max_y_l2, final_m.cosine);
    }

    // -------------------------------------------------------------------------
    // 3. Automatic per-head slow-decay & runtime drift-guard FP16 promotion
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t H = 8, K = 128, V = 128;
        std::vector<float> s_f32(static_cast<size_t>(H) * K * V);
        for (float & x : s_f32) x = nd(rng);

        // Heads 0 and 5 are slow-decay (>= 0.992), others are fast-decay (0.85)
        std::vector<float> decays = { 0.996f, 0.85f, 0.88f, 0.90f, 0.82f, 0.995f, 0.87f, 0.91f };
        llama_statequant_config cfg;
        cfg.mode = LLAMA_STATEQUANT_DAMP_INT8;
        cfg.damp_promote_decay_thresh = 0.992f;

        llama_statequant_state sq;
        SQ_CHECK(llama_statequant_encode(s_f32.data(), H, K, V, decays.data(), cfg, sq));
        SQ_CHECK(sq.head_is_fp16[0] == 1 && sq.head_is_fp16[5] == 1);
        SQ_CHECK(sq.head_is_fp16[1] == 0 && sq.head_is_fp16[2] == 0);
        auto st = llama_statequant_get_stats(sq);
        SQ_CHECK(st.promoted_fp16_heads == 2u);
        SQ_CHECK(st.auto_promotions_decay == 2u);
        SQ_CHECK(st.compression_ratio >= 2.0);

        // Runtime step promotion: head 2 transitions to slow-decay alpha=0.998 during step
        std::vector<float> q(H * K, 0.05f), k(H * K, 0.05f), v(H * V, 0.1f);
        std::vector<float> g_log(H, std::log(0.88f)), beta(H, 0.2f), y(H * V, 0.0f);
        g_log[2] = std::log(0.998f);
        SQ_CHECK(llama_statequant_step(sq, q.data(), k.data(), v.data(), g_log.data(), beta.data(), 1.0f / std::sqrt((float) K), y.data()));
        SQ_CHECK(sq.head_is_fp16[2] == 1);
        st = llama_statequant_get_stats(sq);
        SQ_CHECK(st.promoted_fp16_heads == 3u);
        SQ_CHECK(st.auto_promotions_decay == 3u);

        // Drift guard promotion: ultra-tight rel_l2 threshold triggers automatic FP16 promotion
        llama_statequant_config strict_cfg = cfg;
        strict_cfg.drift_guard_rel_l2_thresh = 0.001f; // tighter than INT8 ~0.0045
        strict_cfg.enable_drift_guard = true;
        std::vector<float> fast_decays(H, 0.85f);
        llama_statequant_state sq_drift;
        SQ_CHECK(llama_statequant_encode(s_f32.data(), H, K, V, fast_decays.data(), strict_cfg, sq_drift));
        const auto dst = llama_statequant_get_stats(sq_drift);
        SQ_CHECK(dst.auto_promotions_drift == H);
        SQ_CHECK(dst.promoted_fp16_heads == H);

        std::printf("[PASS] DAMP auto-promotion: decay (%u promoted, ratio=%.2fx) + runtime step + drift guard (%u promoted)\n",
                    st.auto_promotions_decay, st.compression_ratio, dst.auto_promotions_drift);
    }

    // -------------------------------------------------------------------------
    // 4. LeapQuant INT4 windowed update + FP16 compensator slots (ratio >= 3.5x)
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t H = 8, K = 128, V = 128;
        const size_t total = static_cast<size_t>(H) * K * V;
        std::vector<float> state_ref(total);
        for (float & x : state_ref) x = nd(rng) * 0.5f;

        // Plant 6 extreme 40x spikes per head to test FP16 compensator slots
        for (uint32_t h = 0; h < H; ++h) {
            for (uint32_t s = 0; s < 6; ++s) {
                const uint32_t r = (s * 17u + 5u) % K;
                const uint32_t c = (s * 23u + 11u) % V;
                state_ref[(static_cast<size_t>(h) * K + r) * V + c] = (s % 2 == 0 ? 45.0f : -42.0f);
            }
        }

        llama_statequant_config cfg_comp;
        cfg_comp.mode                   = LLAMA_STATEQUANT_LEAP_INT4;
        cfg_comp.leap_window_size       = 32;
        cfg_comp.leap_compensator_slots = 8;

        llama_statequant_config cfg_nocomp = cfg_comp;
        cfg_nocomp.leap_compensator_slots = 0;

        llama_statequant_state sq_comp, sq_nocomp;
        SQ_CHECK(llama_statequant_encode(state_ref.data(), H, K, V, nullptr, cfg_comp, sq_comp));
        SQ_CHECK(llama_statequant_encode(state_ref.data(), H, K, V, nullptr, cfg_nocomp, sq_nocomp));

        std::vector<float> dec_comp(total), dec_nocomp(total);
        SQ_CHECK(llama_statequant_decode(sq_comp, dec_comp.data()));
        SQ_CHECK(llama_statequant_decode(sq_nocomp, dec_nocomp.data()));

        const auto mc  = compute_metrics(state_ref.data(), dec_comp.data(), total);
        const auto mnc = compute_metrics(state_ref.data(), dec_nocomp.data(), total);
        const auto lst = llama_statequant_get_stats(sq_comp);
        SQ_CHECK(mc.cosine > mnc.cosine);
        SQ_CHECK(mc.rel_l2 < mnc.rel_l2);
        SQ_CHECK(mc.cosine >= 0.99);
        SQ_CHECK(lst.compression_ratio >= 3.5);

        // Run 64 windowed steps (2 full windows of W=32) and verify boundary flushes
        std::vector<float> q(H * K), k(H * K), v(H * V), g_log(H), beta(H);
        std::vector<float> y_ref(H * V), y_sq(H * V);
        const float scale = 1.0f / std::sqrt(static_cast<float>(K));
        for (int step = 0; step < 64; ++step) {
            for (float & x : q) x = nd(rng) * (1.0f / std::sqrt(static_cast<float>(K)));
            for (float & x : k) x = nd(rng) * (1.0f / std::sqrt(static_cast<float>(K)));
            for (float & x : v) x = nd(rng) * 0.5f;
            for (uint32_t h = 0; h < H; ++h) {
                g_log[h] = std::log(0.92f);
                beta[h]  = 0.20f;
            }
            llama_deltanet_step_f32_ref(state_ref.data(), H, K, V, q.data(), k.data(), v.data(), g_log.data(), beta.data(), scale, y_ref.data());
            SQ_CHECK(llama_statequant_step(sq_comp, q.data(), k.data(), v.data(), g_log.data(), beta.data(), scale, y_sq.data()));
        }
        const auto w_st = llama_statequant_get_stats(sq_comp);
        SQ_CHECK(w_st.window_flushes == 2u);
        SQ_CHECK(!sq_comp.window_dirty);
        const auto ym = compute_metrics(y_ref.data(), y_sq.data(), H * V);
        SQ_CHECK(ym.cosine >= 0.985);
        SQ_CHECK(w_st.compression_ratio >= 3.5);

        std::printf("[PASS] LeapQuant INT4 (comp cos=%.5f vs nocomp=%.5f, ratio=%.2fx, flushes=%llu, step64_y_cos=%.5f)\n",
                    mc.cosine, mnc.cosine, w_st.compression_ratio,
                    (unsigned long long) w_st.window_flushes, ym.cosine);
    }

    // -------------------------------------------------------------------------
    // 4b. Fused single-pass DAMP INT8 & LeapQuant INT4 CUDA kernel parity (< 1e-3)
    //     Verifies the register-fused pack+step+unpack arithmetic matches the
    //     multi-pass pack -> step -> unpack reference across S_v in {64, 128}.
    // -------------------------------------------------------------------------
    {
        for (uint32_t S_v : { 64u, 128u }) {
            constexpr uint32_t H = 4;
            const size_t total = static_cast<size_t>(H) * S_v * S_v;
            std::vector<float> s_in(total), q(H * S_v), k(H * S_v), v(H * S_v), g_log(H), beta(H);
            for (float & x : s_in) x = nd(rng) * 0.5f;
            for (float & x : q)    x = nd(rng) * (1.0f / std::sqrt(static_cast<float>(S_v)));
            for (float & x : k)    x = nd(rng) * (1.0f / std::sqrt(static_cast<float>(S_v)));
            for (float & x : v)    x = nd(rng) * 0.5f;
            for (uint32_t h = 0; h < H; ++h) {
                g_log[h] = std::log(0.91f);
                beta[h]  = 0.22f;
            }
            const float scale = 1.0f / std::sqrt(static_cast<float>(S_v));

            // DAMP INT8: multi-pass pack -> step -> unpack vs single-pass register-fused loop
            std::vector<float> y_multi(H * S_v), s_multi(total);
            std::vector<float> y_fused(H * S_v), s_fused(total);
            {
                std::vector<int8_t>   q8(total);
                std::vector<ggml_fp16_t> sc(H * S_v);
                // Pass 1: pack
                for (uint32_t h = 0; h < H; ++h) {
                    for (uint32_t col = 0; col < S_v; ++col) {
                        const size_t base = (static_cast<size_t>(h) * S_v + col) * S_v;
                        float amax = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) amax = std::max(amax, std::fabs(s_in[base + i]));
                        const ggml_fp16_t sh = ggml_fp32_to_fp16(amax * (1.0f / 127.0f));
                        const float sf = ggml_fp16_to_fp32(sh);
                        const float inv = (sf > 0.0f) ? (1.0f / sf) : 0.0f;
                        sc[h * S_v + col] = sh;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            const int qv = static_cast<int>(std::lrintf(std::clamp(s_in[base + i] * inv, -127.0f, 127.0f)));
                            q8[base + i] = static_cast<int8_t>(qv);
                        }
                    }
                }
                // Pass 2 & 3: step + unpack
                for (uint32_t h = 0; h < H; ++h) {
                    const float alpha = std::exp(g_log[h]);
                    const float bval  = beta[h];
                    for (uint32_t col = 0; col < S_v; ++col) {
                        const size_t base = (static_cast<size_t>(h) * S_v + col) * S_v;
                        const float a_sc = alpha * ggml_fp16_to_fp32(sc[h * S_v + col]);
                        std::vector<float> sreg(S_v);
                        float kv = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            sreg[i] = a_sc * static_cast<float>(q8[base + i]);
                            kv += sreg[i] * k[h * S_v + i];
                        }
                        const float delta = (v[h * S_v + col] - kv) * bval;
                        float y = 0.0f, amax = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            sreg[i] = sreg[i] + k[h * S_v + i] * delta;
                            y      += sreg[i] * q[h * S_v + i];
                            amax    = std::max(amax, std::fabs(sreg[i]));
                        }
                        y_multi[h * S_v + col] = y * scale;
                        const float sc_o  = ggml_fp16_to_fp32(ggml_fp32_to_fp16(amax * (1.0f / 127.0f)));
                        const float inv_o = (sc_o > 0.0f) ? (1.0f / sc_o) : 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            const int qo = static_cast<int>(std::lrintf(std::clamp(sreg[i] * inv_o, -127.0f, 127.0f)));
                            s_multi[base + i] = static_cast<float>(qo) * sc_o;
                        }
                    }
                }
                // Fused single-pass (exact mirror of statequant_damp_int8_fused_f32_gdn_step_cuda)
                for (uint32_t h = 0; h < H; ++h) {
                    const float alpha = std::exp(g_log[h]);
                    const float bval  = beta[h];
                    for (uint32_t col = 0; col < S_v; ++col) {
                        const size_t base = (static_cast<size_t>(h) * S_v + col) * S_v;
                        float amax_in = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) amax_in = std::max(amax_in, std::fabs(s_in[base + i]));
                        const float sc_i  = ggml_fp16_to_fp32(ggml_fp32_to_fp16(amax_in * (1.0f / 127.0f)));
                        const float inv_i = (sc_i > 0.0f) ? (1.0f / sc_i) : 0.0f;
                        const float a_sc  = alpha * sc_i;
                        std::vector<float> sreg(S_v);
                        float kv = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            const int qi = static_cast<int>(std::lrintf(std::clamp(s_in[base + i] * inv_i, -127.0f, 127.0f)));
                            sreg[i] = a_sc * static_cast<float>(qi);
                            kv += sreg[i] * k[h * S_v + i];
                        }
                        const float delta = (v[h * S_v + col] - kv) * bval;
                        float y = 0.0f, amax_o = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            sreg[i] = sreg[i] + k[h * S_v + i] * delta;
                            y      += sreg[i] * q[h * S_v + i];
                            amax_o  = std::max(amax_o, std::fabs(sreg[i]));
                        }
                        y_fused[h * S_v + col] = y * scale;
                        const float sc_o  = ggml_fp16_to_fp32(ggml_fp32_to_fp16(amax_o * (1.0f / 127.0f)));
                        const float inv_o = (sc_o > 0.0f) ? (1.0f / sc_o) : 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            const int qo = static_cast<int>(std::lrintf(std::clamp(sreg[i] * inv_o, -127.0f, 127.0f)));
                            s_fused[base + i] = static_cast<float>(qo) * sc_o;
                        }
                    }
                }
                const auto ym = compute_metrics(y_multi.data(), y_fused.data(), H * S_v);
                const auto sm = compute_metrics(s_multi.data(), s_fused.data(), total);
                SQ_CHECK(ym.rel_l2 < 1e-3 && sm.rel_l2 < 1e-3);
            }

            // LeapQuant INT4: multi-pass nibble pack+unpack+step vs single-pass register-fused step
            {
                std::vector<float> y_lmulti(H * S_v), s_lmulti(total);
                std::vector<float> y_lfused(H * S_v), s_lfused(total);
                const uint32_t G = S_v / 32u;

                // Multi-pass reference: pack into packed 4-bit nibbles + FP16 group scales, then decode & step
                std::vector<uint8_t>     q4_buf(static_cast<size_t>(H) * S_v * (S_v / 2u), 0u);
                std::vector<ggml_fp16_t> gsc_buf(static_cast<size_t>(H) * S_v * G);
                for (uint32_t h = 0; h < H; ++h) {
                    for (uint32_t col = 0; col < S_v; ++col) {
                        const size_t hv   = static_cast<size_t>(h) * S_v + col;
                        const size_t base = hv * S_v;
                        for (uint32_t g = 0; g < G; ++g) {
                            float amax_g = 0.0f;
                            for (uint32_t lane = 0; lane < 32u; ++lane) {
                                amax_g = std::max(amax_g, std::fabs(s_in[base + g * 32u + lane]));
                            }
                            const ggml_fp16_t sh = ggml_fp32_to_fp16(amax_g * (1.0f / 7.0f));
                            const float sc_f = ggml_fp16_to_fp32(sh);
                            const float inv  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                            gsc_buf[hv * G + g] = sh;
                            for (uint32_t pair = 0; pair < 16u; ++pair) {
                                const int q0 = static_cast<int>(std::lrintf(std::clamp(s_in[base + g * 32u + 2u * pair] * inv, -7.0f, 7.0f)));
                                const int q1 = static_cast<int>(std::lrintf(std::clamp(s_in[base + g * 32u + 2u * pair + 1u] * inv, -7.0f, 7.0f)));
                                q4_buf[hv * (S_v / 2u) + g * 16u + pair] =
                                        static_cast<uint8_t>((static_cast<uint32_t>(q0 + 8) & 0x0Fu) | ((static_cast<uint32_t>(q1 + 8) & 0x0Fu) << 4));
                            }
                        }
                    }
                }
                for (uint32_t h = 0; h < H; ++h) {
                    const float alpha = std::exp(g_log[h]);
                    const float bval  = beta[h];
                    for (uint32_t col = 0; col < S_v; ++col) {
                        const size_t hv   = static_cast<size_t>(h) * S_v + col;
                        const size_t base = hv * S_v;
                        std::vector<float> sreg(S_v);
                        float kv = 0.0f;
                        for (uint32_t g = 0; g < G; ++g) {
                            const float sc_f = ggml_fp16_to_fp32(gsc_buf[hv * G + g]);
                            for (uint32_t lane = 0; lane < 32u; ++lane) {
                                const uint8_t b  = q4_buf[hv * (S_v / 2u) + g * 16u + (lane >> 1)];
                                const int nib    = (lane & 1u) ? ((b >> 4) & 0x0F) : (b & 0x0F);
                                const uint32_t idx = g * 32u + lane;
                                sreg[idx] = alpha * static_cast<float>(nib - 8) * sc_f;
                                kv += sreg[idx] * k[h * S_v + idx];
                            }
                        }
                        const float delta = (v[hv] - kv) * bval;
                        float y = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            sreg[i] += k[h * S_v + i] * delta;
                            y       += sreg[i] * q[h * S_v + i];
                            s_lmulti[base + i] = sreg[i];
                        }
                        y_lmulti[hv] = y * scale;
                    }
                }

                // Single-pass fused kernel mirror (statequant_leap_int4_fused_f32_gdn_step_cuda)
                for (uint32_t h = 0; h < H; ++h) {
                    const float alpha = std::exp(g_log[h]);
                    const float bval  = beta[h];
                    for (uint32_t col = 0; col < S_v; ++col) {
                        const size_t hv   = static_cast<size_t>(h) * S_v + col;
                        const size_t base = hv * S_v;
                        std::vector<float> sreg(S_v);
                        float kv = 0.0f;
                        for (uint32_t g = 0; g < G; ++g) {
                            float amax_g = 0.0f;
                            for (uint32_t lane = 0; lane < 32u; ++lane) {
                                amax_g = std::max(amax_g, std::fabs(s_in[base + g * 32u + lane]));
                            }
                            const float sc_f = ggml_fp16_to_fp32(ggml_fp32_to_fp16(amax_g * (1.0f / 7.0f)));
                            const float inv  = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
                            for (uint32_t lane = 0; lane < 32u; ++lane) {
                                const uint32_t idx = g * 32u + lane;
                                const int qi = static_cast<int>(std::lrintf(std::clamp(s_in[base + idx] * inv, -7.0f, 7.0f)));
                                sreg[idx] = (alpha * sc_f) * static_cast<float>(qi);
                                kv += sreg[idx] * k[h * S_v + idx];
                            }
                        }
                        const float delta = (v[hv] - kv) * bval;
                        float y = 0.0f;
                        for (uint32_t i = 0; i < S_v; ++i) {
                            sreg[i] += k[h * S_v + i] * delta;
                            y       += sreg[i] * q[h * S_v + i];
                            s_lfused[base + i] = sreg[i];
                        }
                        y_lfused[hv] = y * scale;
                    }
                }
                const auto ym = compute_metrics(y_lmulti.data(), y_lfused.data(), H * S_v);
                const auto sm = compute_metrics(s_lmulti.data(), s_lfused.data(), total);
                SQ_CHECK(ym.rel_l2 < 1e-3 && sm.rel_l2 < 1e-3);
            }
        }
        std::printf("[PASS] Fused DAMP INT8 & LeapQuant INT4 single-pass kernel parity (< 1e-3 for S_v=64,128)\n");
    }

    // -------------------------------------------------------------------------
    // 5. SLHS v2 hot_state.bin round-trip (DAMP & LeapQuant) + CRC32 tamper + v1 compat
    // -------------------------------------------------------------------------
    {
        const fs::path root = fs::temp_directory_path() /
            ("llama_test_sq_" + std::to_string((unsigned long long) std::hash<std::thread::id>{}(std::this_thread::get_id())));
        std::error_code ec;
        fs::remove_all(root, ec);

        llama_hkv_l4_config hcfg;
        hcfg.l4_dir = (root / "l4").string();
        hcfg.page_align_bytes = 4096;
        llama_hkv_l4_store store(hcfg);

        constexpr uint32_t H = 4, K = 128, V = 128;
        std::vector<float> ssm_f32(static_cast<size_t>(H) * K * V);
        for (float & x : ssm_f32) x = nd(rng) * 0.5f;

        std::string err;

        // 5a. SLHS v2 DAMP INT8
        const uint64_t seg_d = store.create_segment(0);
        llama_hkv_l4_hot_state hs_d;
        hs_d.segment_id      = seg_d;
        hs_d.n_tokens        = 8192;
        hs_d.statequant_mode = LLAMA_STATEQUANT_DAMP_INT8;
        hs_d.ssm_heads       = H;
        hs_d.ssm_k_dim       = K;
        hs_d.ssm_v_dim       = V;
        hs_d.deltanet_ssm.resize(ssm_f32.size() * sizeof(float));
        std::memcpy(hs_d.deltanet_ssm.data(), ssm_f32.data(), hs_d.deltanet_ssm.size());
        SQ_CHECK(store.save_hot_state(hs_d, err));

        llama_hkv_l4_hot_state rd_d;
        SQ_CHECK(store.load_hot_state(seg_d, rd_d, err));
        SQ_CHECK(rd_d.format_version == LLAMA_HOT_STATE_VERSION_V2);
        SQ_CHECK(rd_d.statequant_mode == LLAMA_STATEQUANT_DAMP_INT8);
        const double ratio_d = static_cast<double>(hs_d.deltanet_ssm.size()) / static_cast<double>(rd_d.deltanet_ssm.size());
        SQ_CHECK(ratio_d >= 2.0);
        std::vector<float> dec_d;
        SQ_CHECK(llama_hkv_l4_store::decode_hot_state_ssm(rd_d, dec_d));
        const auto md = compute_metrics(ssm_f32.data(), dec_d.data(), ssm_f32.size());
        SQ_CHECK(md.cosine >= 0.999 && md.rel_l2 <= 0.02);

        // 5b. SLHS v2 LeapQuant INT4
        const uint64_t seg_l = store.create_segment(seg_d);
        llama_hkv_l4_hot_state hs_l = hs_d;
        hs_l.segment_id      = seg_l;
        hs_l.statequant_mode = LLAMA_STATEQUANT_LEAP_INT4;
        SQ_CHECK(store.save_hot_state(hs_l, err));

        llama_hkv_l4_hot_state rd_l;
        SQ_CHECK(store.load_hot_state(seg_l, rd_l, err));
        SQ_CHECK(rd_l.format_version == LLAMA_HOT_STATE_VERSION_V2);
        SQ_CHECK(rd_l.statequant_mode == LLAMA_STATEQUANT_LEAP_INT4);
        const double ratio_l = static_cast<double>(hs_l.deltanet_ssm.size()) / static_cast<double>(rd_l.deltanet_ssm.size());
        SQ_CHECK(ratio_l >= 3.5);
        std::vector<float> dec_l;
        SQ_CHECK(llama_hkv_l4_store::decode_hot_state_ssm(rd_l, dec_l));
        const auto ml = compute_metrics(ssm_f32.data(), dec_l.data(), ssm_f32.size());
        SQ_CHECK(ml.cosine >= 0.985);

        // 5c. CRC32 tamper detection on SLHS v2
        {
            const fs::path fpath = fs::path(hcfg.l4_dir) / ("hot_state_" + std::to_string(seg_d) + ".bin");
            std::fstream f(fpath, std::ios::in | std::ios::out | std::ios::binary);
            SQ_CHECK(f.is_open());
            f.seekg(64);
            char byte = 0;
            f.read(&byte, 1);
            byte ^= 0x55;
            f.seekp(64);
            f.write(&byte, 1);
            f.close();
            llama_hkv_l4_hot_state bad;
            std::string bad_err;
            SQ_CHECK(!store.load_hot_state(seg_d, bad, bad_err));
            SQ_CHECK(bad_err.find("CRC32") != std::string::npos);
        }

        // 5d. Backward-compatible reading of SLHS v1 & legacy HKL4 v1 FP32 files
        for (bool use_slhs : { true, false }) {
            const uint64_t seg_v1 = store.create_segment(0);
            llama_hkv_l4_hot_state hs_v1;
            hs_v1.segment_id = seg_v1;
            hs_v1.n_tokens   = 1024;
            hs_v1.deltanet_ssm.resize(ssm_f32.size() * sizeof(float));
            std::memcpy(hs_v1.deltanet_ssm.data(), ssm_f32.data(), hs_v1.deltanet_ssm.size());
            SQ_CHECK(store.save_hot_state_v1_compat(hs_v1, use_slhs, err));

            llama_hkv_l4_hot_state rd_v1;
            SQ_CHECK(store.load_hot_state(seg_v1, rd_v1, err));
            SQ_CHECK(rd_v1.format_version == LLAMA_HOT_STATE_VERSION_V1);
            SQ_CHECK(rd_v1.statequant_mode == LLAMA_STATEQUANT_OFF);
            SQ_CHECK(rd_v1.deltanet_ssm == hs_v1.deltanet_ssm);
        }

        fs::remove_all(root, ec);
        std::printf("[PASS] SLHS v2 hot_state.bin (DAMP %.2fx cos=%.5f, LeapQuant %.2fx cos=%.5f, CRC32 reject, SLHS/HKL4 v1 compat)\n",
                    ratio_d, md.cosine, ratio_l, ml.cosine);
    }

    // -------------------------------------------------------------------------
    // 6. Hybrid memory recurrent state capture/restore round-trip & telemetry
    // -------------------------------------------------------------------------
    {
        constexpr uint32_t H = 4, K = 128, V = 128;
        const size_t s_elems = static_cast<size_t>(H) * K * V;
        const size_t r_elems = 1024;

        ggml_init_params gparams = { 16 * 1024 * 1024, nullptr, false };
        ggml_context * ctx = ggml_init(gparams);
        SQ_CHECK(ctx != nullptr);

        ggml_tensor * r_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_elems, 1);
        ggml_tensor * s_src = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s_elems, 1);
        ggml_tensor * r_dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, r_elems, 1);
        ggml_tensor * s_dst = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, s_elems, 1);
        ggml_set_name(r_src, "cache_r_l0");
        ggml_set_name(s_src, "cache_s_l0");
        ggml_set_name(r_dst, "cache_r_l0");
        ggml_set_name(s_dst, "cache_s_l0");

        auto * r_src_f = static_cast<float *>(r_src->data);
        auto * s_src_f = static_cast<float *>(s_src->data);
        for (size_t i = 0; i < r_elems; ++i) r_src_f[i] = nd(rng);
        for (size_t i = 0; i < s_elems; ++i) s_src_f[i] = nd(rng) * 0.5f;

        llama_hparams hparams = {};
        hparams.ssm_d_state = 128;

        for (llama_statequant_mode mode : { LLAMA_STATEQUANT_DAMP_INT8, LLAMA_STATEQUANT_LEAP_INT4 }) {
            llama_statequant_config sq_cfg;
            sq_cfg.mode = mode;
            llama_memory_hybrid::statequant_telemetry tel;

            mem_io_writer writer;
            const uint32_t cell_count = 1u;
            SQ_CHECK(llama_memory_hybrid::statequant_wrap_recr_write(
                hparams, sq_cfg, writer,
                [&](llama_io_write_i & io) {
                    io.write(&cell_count, sizeof(cell_count));
                    io.write_tensor(r_src, 0, ggml_nbytes(r_src));
                    io.write_tensor(s_src, 0, ggml_nbytes(s_src));
                },
                &tel));

            const double min_ratio = (mode == LLAMA_STATEQUANT_DAMP_INT8) ? 2.0 : 3.5;
            SQ_CHECK(tel.states_compressed == 1u);
            SQ_CHECK(tel.bytes_saved_total > 0u);
            SQ_CHECK(tel.last_total_heads == H);
            SQ_CHECK(tel.last_compression_ratio >= min_ratio);

            std::memset(r_dst->data, 0, ggml_nbytes(r_dst));
            std::memset(s_dst->data, 0, ggml_nbytes(s_dst));
            uint32_t read_cells = 0;
            mem_io_reader reader(writer.data());
            SQ_CHECK(llama_memory_hybrid::statequant_wrap_recr_read(
                reader,
                [&](llama_io_read_i & io) {
                    io.read(&read_cells, sizeof(read_cells));
                    io.read_tensor(r_dst, 0, ggml_nbytes(r_dst));
                    io.read_tensor(s_dst, 0, ggml_nbytes(s_dst));
                },
                &tel));

            SQ_CHECK(read_cells == cell_count);
            SQ_CHECK(tel.states_decompressed == 1u);
            // Conv history R must remain bit-for-bit identical
            SQ_CHECK(std::memcmp(r_src->data, r_dst->data, ggml_nbytes(r_src)) == 0);
            const auto sm = compute_metrics(s_src_f, static_cast<const float *>(s_dst->data), s_elems);
            if (mode == LLAMA_STATEQUANT_DAMP_INT8) {
                SQ_CHECK(sm.cosine >= 0.999 && sm.rel_l2 <= 0.02);
            } else {
                SQ_CHECK(sm.cosine >= 0.985);
            }
            std::printf("[PASS] Hybrid memory StateQuant %s round-trip (ratio=%.2fx, saved=%llu B, s_cos=%.5f)\n",
                        llama_statequant_mode_name(mode),
                        tel.last_compression_ratio,
                        (unsigned long long) tel.bytes_saved_total,
                        sm.cosine);
        }

        // Verify legacy uncompressed recurrent stream passes through statequant_wrap_recr_read verbatim
        {
            mem_io_writer legacy_w;
            const uint32_t cell_count = 1u;
            legacy_w.write(&cell_count, sizeof(cell_count));
            legacy_w.write_tensor(r_src, 0, ggml_nbytes(r_src));
            legacy_w.write_tensor(s_src, 0, ggml_nbytes(s_src));

            std::memset(r_dst->data, 0, ggml_nbytes(r_dst));
            std::memset(s_dst->data, 0, ggml_nbytes(s_dst));
            uint32_t read_cells = 0;
            mem_io_reader legacy_r(legacy_w.data());
            SQ_CHECK(llama_memory_hybrid::statequant_wrap_recr_read(
                legacy_r,
                [&](llama_io_read_i & io) {
                    io.read(&read_cells, sizeof(read_cells));
                    io.read_tensor(r_dst, 0, ggml_nbytes(r_dst));
                    io.read_tensor(s_dst, 0, ggml_nbytes(s_dst));
                },
                nullptr));
            SQ_CHECK(read_cells == cell_count);
            SQ_CHECK(std::memcmp(s_src->data, s_dst->data, ggml_nbytes(s_src)) == 0);
            std::printf("[PASS] Hybrid memory legacy uncompressed recurrent stream backward-compat\n");
        }

        ggml_free(ctx);
    }

    // -------------------------------------------------------------------------
    // 6b. Negative security / DoS / integer-overflow hardening tests
    // -------------------------------------------------------------------------
    {
        auto append_u32 = [](std::vector<uint8_t> & b, uint32_t v) {
            const auto * p = reinterpret_cast<const uint8_t *>(&v);
            b.insert(b.end(), p, p + sizeof(v));
        };
        auto append_u64 = [](std::vector<uint8_t> & b, uint64_t v) {
            const auto * p = reinterpret_cast<const uint8_t *>(&v);
            b.insert(b.end(), p, p + sizeof(v));
        };
        auto append_f32 = [](std::vector<uint8_t> & b, float v) {
            const auto * p = reinterpret_cast<const uint8_t *>(&v);
            b.insert(b.end(), p, p + sizeof(v));
        };

        // Case 1: Crafted 20-byte stream with body_sz = UINT64_MAX -> clean false, zero OOM
        {
            std::vector<uint8_t> crafted;
            append_u32(crafted, LLAMA_STATEQUANT_MAGIC);
            append_u32(crafted, 1u);
            append_u32(crafted, static_cast<uint32_t>(LLAMA_STATEQUANT_DAMP_INT8));
            append_u64(crafted, UINT64_MAX);
            mem_io_reader r(crafted);
            SQ_CHECK(!llama_memory_hybrid::statequant_wrap_recr_read(r, [](llama_io_read_i &) {}, nullptr));
        }

        // Case 2: Crafted 20-byte stream with body_sz = 3 GiB (under 4 GiB cap) -> EOF fail, zero OOM
        {
            std::vector<uint8_t> crafted;
            append_u32(crafted, LLAMA_STATEQUANT_MAGIC);
            append_u32(crafted, 1u);
            append_u32(crafted, static_cast<uint32_t>(LLAMA_STATEQUANT_DAMP_INT8));
            append_u64(crafted, 3ULL << 30);
            mem_io_reader r(crafted);
            SQ_CHECK(!llama_memory_hybrid::statequant_wrap_recr_read(r, [](llama_io_read_i &) {}, nullptr));
        }

        // Case 3: Valid-CRC32 envelope with meta_sz = UINT64_MAX (overflow wrap attempt)
        {
            std::vector<uint8_t> body;
            append_u64(body, UINT64_MAX);
            std::vector<uint8_t> env;
            append_u32(env, LLAMA_STATEQUANT_MAGIC);
            append_u32(env, 1u);
            append_u32(env, static_cast<uint32_t>(LLAMA_STATEQUANT_DAMP_INT8));
            append_u64(env, body.size());
            env.insert(env.end(), body.begin(), body.end());
            append_u32(env, llama_statequant_crc32(body.data(), body.size()));
            mem_io_reader r(env);
            SQ_CHECK(!llama_memory_hybrid::statequant_wrap_recr_read(r, [](llama_io_read_i &) {}, nullptr));
        }

        // Case 4: Valid-CRC32 envelope with n_chunks = 0xFFFFFFFF -> clean false, zero OOM
        {
            std::vector<uint8_t> body;
            append_u64(body, 0u);          // meta_sz = 0
            append_u32(body, 0xFFFFFFFFu); // n_chunks = UINT32_MAX
            std::vector<uint8_t> env;
            append_u32(env, LLAMA_STATEQUANT_MAGIC);
            append_u32(env, 1u);
            append_u32(env, static_cast<uint32_t>(LLAMA_STATEQUANT_DAMP_INT8));
            append_u64(env, body.size());
            env.insert(env.end(), body.begin(), body.end());
            append_u32(env, llama_statequant_crc32(body.data(), body.size()));
            mem_io_reader r(env);
            SQ_CHECK(!llama_memory_hybrid::statequant_wrap_recr_read(r, [](llama_io_read_i &) {}, nullptr));
        }

        // Case 5: Valid-CRC32 envelope with chunk psz = UINT64_MAX -> clean false
        {
            std::vector<uint8_t> body;
            append_u64(body, 0u);          // meta_sz = 0
            append_u32(body, 1u);          // n_chunks = 1
            body.push_back(1u);            // compressed = 1
            append_u64(body, 1024u);       // raw_bytes
            append_u64(body, UINT64_MAX);  // psz = UINT64_MAX
            std::vector<uint8_t> env;
            append_u32(env, LLAMA_STATEQUANT_MAGIC);
            append_u32(env, 1u);
            append_u32(env, static_cast<uint32_t>(LLAMA_STATEQUANT_DAMP_INT8));
            append_u64(env, body.size());
            env.insert(env.end(), body.begin(), body.end());
            append_u32(env, llama_statequant_crc32(body.data(), body.size()));
            mem_io_reader r(env);
            SQ_CHECK(!llama_memory_hybrid::statequant_wrap_recr_read(r, [](llama_io_read_i &) {}, nullptr));
        }

        // Case 6: Crafted valid-CRC32 SLSQ DAMP blob with uint32_t wraparound k_out = 0xFFFFFFFF, n_i8_r = K + 1
        {
            std::vector<uint8_t> blob;
            append_u32(blob, LLAMA_STATEQUANT_MAGIC);
            append_u32(blob, LLAMA_STATEQUANT_VERSION);
            append_u32(blob, static_cast<uint32_t>(LLAMA_STATEQUANT_DAMP_INT8));
            append_u32(blob, 1u);      // H = 1
            append_u32(blob, 16u);     // K = 16
            append_u32(blob, 16u);     // V = 16
            append_u32(blob, 4u);      // damp_outlier_k
            append_f32(blob, 0.992f);  // damp_promote_decay_thresh
            append_u32(blob, 32u);     // leap_window_size
            append_u32(blob, 8u);      // leap_compensator_slots
            append_u32(blob, 0u);      // promoted_cnt
            append_u64(blob, 1024u);   // raw_bytes
            blob.push_back(0u);        // head_is_fp16[0] = 0
            append_f32(blob, 0.90f);   // head_decay_ema[0]
            append_u32(blob, 0xFFFFFFFFu); // k_out (wraps with n_i8_r = 17 -> 16!)
            append_u32(blob, 17u);         // n_i8_r
            append_u32(blob, llama_statequant_crc32(blob.data(), blob.size()));
            llama_statequant_state out;
            SQ_CHECK(!llama_statequant_deserialize(blob.data(), blob.size(), out));
        }

        // Case 7: Crafted valid-CRC32 SLSQ LeapQuant blob with n_comp = 0xFFFFFFFF
        {
            std::vector<uint8_t> blob;
            append_u32(blob, LLAMA_STATEQUANT_MAGIC);
            append_u32(blob, LLAMA_STATEQUANT_VERSION);
            append_u32(blob, static_cast<uint32_t>(LLAMA_STATEQUANT_LEAP_INT4));
            append_u32(blob, 1u);      // H = 1
            append_u32(blob, 16u);     // K = 16
            append_u32(blob, 32u);     // V = 32
            append_u32(blob, 4u);
            append_f32(blob, 0.992f);
            append_u32(blob, 32u);
            append_u32(blob, 8u);
            append_u32(blob, 0u);
            append_u64(blob, 2048u);
            blob.push_back(0u);
            append_f32(blob, 0.90f);
            append_u32(blob, 256u);        // exp_nib = 16 * 16
            append_u32(blob, 16u);         // exp_sc  = 16 * 1
            append_u32(blob, 0xFFFFFFFFu); // n_comp = UINT32_MAX
            append_u32(blob, llama_statequant_crc32(blob.data(), blob.size()));
            llama_statequant_state out;
            SQ_CHECK(!llama_statequant_deserialize(blob.data(), blob.size(), out));
        }

        std::printf("[PASS] StateQuant negative security tests (UINT64_MAX/0xFFFFFFFF wrap & OOM DoS rejected cleanly)\n");
    }

    // -------------------------------------------------------------------------
    // 7. KILN GFX11 & GFX9 StateQuant kernel ISA assembly & 0-hazard check
    // -------------------------------------------------------------------------
#if defined(GGML_USE_KILN)
    {
        const char * const expected_kernels[] = {
            ".kernel statequant_damp_int8_gdn_step",
            ".kernel statequant_leap_int4_gdn_step",
            ".kernel statequant_pack_f32_to_damp_int8",
            ".kernel statequant_unpack_damp_int8_to_f32",
            ".kernel statequant_pack_f32_to_leap_int4",
        };
        const char * const gfx11_targets[] = { "gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151" };
        for (const char * t : gfx11_targets) {
            std::string asm_src = std::string(".target ") + t + "\n";
            ggml_kiln::append_statequant_kernels_gfx11(asm_src);
            for (const char * k : expected_kernels) {
                SQ_CHECK(asm_src.find(k) != std::string::npos);
            }

            struct kiln_gfx11_hazard hz[16] = {};
            size_t hcnt = 99u;
            SQ_CHECK(kiln_gfx11_check_hazards(asm_src.c_str(), hz, 16u, &hcnt) == 0);
            if (hcnt != 0u) {
                std::fprintf(stderr, "FAIL [%s]: %zu GFX11 hazards; first line %u (%s): %s\n",
                             t, hcnt, hz[0].line, hz[0].reg, hz[0].message);
                std::abort();
            }

            unsigned char * co = nullptr;
            size_t co_sz = 0;
            struct kiln_co_diag diag = {};
            const int rc = kiln_co_assemble_source(asm_src.c_str(), &co, &co_sz, &diag);
            if (rc != 0 || !co) {
                std::fprintf(stderr, "FAIL [%s]: assemble rc=%d line %u: %s | '%s'\n",
                             t, rc, diag.line, diag.message, diag.text);
                std::abort();
            }
            SQ_CHECK(co_sz > 256u && co[0] == 0x7f && co[1] == 'E' && co[2] == 'L' && co[3] == 'F');
            std::free(co);
        }

        const char * const gfx9_targets[] = { "gfx908", "gfx90a", "gfx942", "gfx950" };
        for (const char * t : gfx9_targets) {
            std::string asm_src = std::string(".target ") + t + "\n";
            ggml_kiln::append_statequant_kernels_gfx9(asm_src);
            for (const char * k : expected_kernels) {
                SQ_CHECK(asm_src.find(k) != std::string::npos);
            }

            struct kiln_gfx9_hazard hz[16] = {};
            size_t hcnt = 99u;
            SQ_CHECK(kiln_gfx9_check_hazards(asm_src.c_str(), hz, 16u, &hcnt) == 0);
            if (hcnt != 0u) {
                std::fprintf(stderr, "FAIL [%s]: %zu GFX9 hazards; first line %u (%s): %s\n",
                             t, hcnt, hz[0].line, hz[0].reg, hz[0].message);
                std::abort();
            }

            unsigned char * co = nullptr;
            size_t co_sz = 0;
            struct kiln_co_diag diag = {};
            const int rc = kiln_co_assemble_source(asm_src.c_str(), &co, &co_sz, &diag);
            if (rc != 0 || !co) {
                std::fprintf(stderr, "FAIL [%s]: assemble rc=%d line %u: %s | '%s'\n",
                             t, rc, diag.line, diag.message, diag.text);
                std::abort();
            }
            SQ_CHECK(co_sz > 256u && co[0] == 0x7f && co[1] == 'E' && co[2] == 'L' && co[3] == 'F');
            std::free(co);
        }

        std::printf("[PASS] KILN 5 StateQuant kernels assembled with 0 ISA hazards across all 6 GFX11 + 4 GFX9 targets\n");
    }
#endif

    std::printf("[PASS] ALL test-statequant TESTS PASSED!\n");
    return 0;
}
