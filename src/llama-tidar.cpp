#include "llama-tidar.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr float kNegInf = -std::numeric_limits<float>::infinity();
constexpr ggml_fp16_t kFp16Zero   = 0x0000u;
constexpr ggml_fp16_t kFp16NegInf = 0xFC00u;
constexpr float kEps = 1e-12f;

// Deterministic SplitMix64 / XorShift64* PRNG for reproducible stochastic verification.
struct TidarRng {
    uint64_t state;

    explicit TidarRng(uint64_t seed)
        : state(seed ? seed : 0x9E3779B97F4A7C15ULL) {}

    uint64_t next_u64() {
        uint64_t x = state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        state = x;
        return x * 0x2545F4914F6CDD1DULL;
    }

    // Uniform double in [0, 1)
    double next_uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }
};

static int32_t clamp_i32(int32_t v, int32_t lo, int32_t hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static float clamp_f32(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static int32_t argmax_logits(const float * row, int32_t n_vocab) {
    int32_t best_id = 0;
    float   best_v  = row[0];
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (row[v] > best_v) {
            best_v  = row[v];
            best_id = v;
        }
    }
    return best_id;
}

// Compute numerically stable softmax(logits / temp) into `probs`, returning argmax token and max prob.
static void softmax_row(
        const float * logits,
        int32_t       n_vocab,
        float         temp,
        float       * probs,
        int32_t     * out_argmax,
        float       * out_max_prob) {
    const float inv_t = (temp > 0.0f) ? (1.0f / temp) : 1.0f;
    float max_l = logits[0] * inv_t;
    int32_t argmax = 0;
    for (int32_t v = 1; v < n_vocab; ++v) {
        const float s = logits[v] * inv_t;
        if (s > max_l) {
            max_l  = s;
            argmax = v;
        }
    }

    double sum = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        const float e = std::exp(logits[v] * inv_t - max_l);
        probs[v] = e;
        sum += static_cast<double>(e);
    }

    const float inv_sum = (sum > 0.0) ? static_cast<float>(1.0 / sum) : (1.0f / static_cast<float>(n_vocab));
    float max_p = 0.0f;
    for (int32_t v = 0; v < n_vocab; ++v) {
        probs[v] *= inv_sum;
        if (probs[v] > max_p) {
            max_p = probs[v];
        }
    }
    if (out_argmax) {
        *out_argmax = argmax;
    }
    if (out_max_prob) {
        *out_max_prob = max_p;
    }
}

static int32_t sample_categorical(const float * probs, int32_t n_vocab, TidarRng & rng) {
    const double u = rng.next_uniform();
    double cdf = 0.0;
    int32_t last_nonzero = 0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        if (probs[v] > 0.0f) {
            last_nonzero = v;
            cdf += static_cast<double>(probs[v]);
            if (u < cdf) {
                return v;
            }
        }
    }
    return last_nonzero;
}

// Sample from residual distribution r(v) = norm(max(0, p(v) - q(v))).
// When q is NULL (deterministic draft token `rejected_tok`), uses q = one_hot(rejected_tok).
static int32_t sample_residual(
        const float * p,
        const float * q,
        int32_t       rejected_tok,
        int32_t       n_vocab,
        float       * scratch,
        TidarRng    & rng) {
    double sum = 0.0;
    if (q != nullptr) {
        for (int32_t v = 0; v < n_vocab; ++v) {
            const float diff = p[v] - q[v];
            const float r    = (diff > 0.0f) ? diff : 0.0f;
            scratch[v] = r;
            sum += static_cast<double>(r);
        }
    } else {
        for (int32_t v = 0; v < n_vocab; ++v) {
            const float r = (v == rejected_tok) ? 0.0f : p[v];
            scratch[v] = r;
            sum += static_cast<double>(r);
        }
    }

    if (sum <= 1e-12) {
        return sample_categorical(p, n_vocab, rng);
    }

    const float inv_sum = static_cast<float>(1.0 / sum);
    for (int32_t v = 0; v < n_vocab; ++v) {
        scratch[v] *= inv_sum;
    }
    return sample_categorical(scratch, n_vocab, rng);
}

// Compute KL(p || q) in nats when q != NULL, or top-1 NLL gap log(p_max / p[cand]) when q == NULL.
static float compute_verify_kl(
        const float * p,
        const float * q,
        int32_t       cand,
        float         p_max,
        int32_t       n_vocab) {
    if (q != nullptr) {
        double kl = 0.0;
        for (int32_t v = 0; v < n_vocab; ++v) {
            if (p[v] > kEps) {
                const double pv = static_cast<double>(p[v]);
                const double qv = std::max(static_cast<double>(q[v]), static_cast<double>(kEps));
                kl += pv * std::log(pv / qv);
            }
        }
        return static_cast<float>(std::max(0.0, kl));
    }
    const double pm = std::max(static_cast<double>(p_max), static_cast<double>(kEps));
    const double pc = (cand >= 0 && cand < n_vocab)
                          ? std::max(static_cast<double>(p[cand]), static_cast<double>(kEps))
                          : static_cast<double>(kEps);
    return static_cast<float>(std::max(0.0, std::log(pm / pc)));
}

static bool validate_s2d2_config(const llama_tidar_s2d2_config & cfg) {
    if (cfg.d_min < 1 || cfg.d_max < cfg.d_min) {
        return false;
    }
    if (cfg.d_init < cfg.d_min || cfg.d_init > cfg.d_max) {
        return false;
    }
    if (cfg.ewma_alpha <= 0.0f || cfg.ewma_alpha > 1.0f) {
        return false;
    }
    if (cfg.shrink_factor <= 0.0f || cfg.shrink_factor >= 1.0f) {
        return false;
    }
    if (cfg.expand_step < 1 || cfg.expand_streak_req < 1) {
        return false;
    }
    if (cfg.low_conf_threshold > cfg.high_conf_threshold ||
        cfg.low_accept_threshold > cfg.high_accept_threshold) {
        return false;
    }
    return true;
}

} // namespace

struct llama_tidar_state {
    llama_tidar_config      cfg;
    llama_tidar_s2d2_state  s2d2;
    TidarRng                     rng;
    llama_tidar_stats       stats;
    double                       sum_draft_conf;
    std::vector<float>           prob_buf;
    std::vector<float>           residual_buf;
    std::vector<float>           draft_conf_buf;

    explicit llama_tidar_state(const llama_tidar_config & c)
        : cfg(c)
        , rng(c.seed)
        , sum_draft_conf(0.0) {
        std::memset(&stats, 0, sizeof(stats));
        llama_tidar_s2d2_init(&s2d2, &cfg.s2d2);
        stats.current_d = s2d2.current_d;
        prob_buf.resize(static_cast<size_t>(cfg.n_vocab));
        residual_buf.resize(static_cast<size_t>(cfg.n_vocab));
    }
};

// =================================================================================================
// IEEE-754 F32 <-> F16 Conversion (self-contained, exact NaN/Inf/Subnormal/Rounding)
// =================================================================================================

ggml_fp16_t llama_tidar_fp32_to_fp16(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));

    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;

    if (exp == 0xFFu) {
        if (mant == 0u) {
            return static_cast<ggml_fp16_t>(sign | 0x7C00u); // +/- Inf
        }
        // NaN: preserve quiet NaN bit
        const uint32_t nan_mant = (mant >> 13) | 0x0200u;
        return static_cast<ggml_fp16_t>(sign | 0x7C00u | (nan_mant & 0x03FFu));
    }

    const int32_t exp_unbiased = static_cast<int32_t>(exp) - 127;
    if (exp_unbiased > 15) {
        return static_cast<ggml_fp16_t>(sign | 0x7C00u); // overflow to Inf
    }
    if (exp_unbiased < -25) {
        return static_cast<ggml_fp16_t>(sign); // underflow to +/- 0
    }
    if (exp_unbiased < -14) {
        // Subnormal half
        const uint32_t full_mant = mant | 0x800000u;
        const int32_t  shift     = -14 - exp_unbiased + 13;
        uint32_t       half_mant = full_mant >> shift;
        const uint32_t rem       = full_mant & ((1u << shift) - 1u);
        const uint32_t halfway   = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (half_mant & 1u))) {
            half_mant += 1u;
        }
        return static_cast<ggml_fp16_t>(sign | half_mant);
    }

    const uint32_t half_exp  = static_cast<uint32_t>(exp_unbiased + 15);
    uint32_t       half_mant = mant >> 13;
    const uint32_t rem       = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half_mant & 1u))) {
        half_mant += 1u;
        if (half_mant == 0x0400u) {
            half_mant = 0u;
            if (half_exp + 1u >= 31u) {
                return static_cast<ggml_fp16_t>(sign | 0x7C00u);
            }
            return static_cast<ggml_fp16_t>(sign | ((half_exp + 1u) << 10));
        }
    }
    return static_cast<ggml_fp16_t>(sign | (half_exp << 10) | half_mant);
}

float llama_tidar_fp16_to_fp32(ggml_fp16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;

    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            // Subnormal half -> normalized float
            int32_t  e = -14;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }

    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// =================================================================================================
// Default Configurations
// =================================================================================================

llama_tidar_s2d2_config llama_tidar_s2d2_default_config(bool training_free_mode) {
    llama_tidar_s2d2_config cfg{};
    cfg.enabled               = true;
    cfg.training_free_mode    = training_free_mode;
    cfg.d_min                 = 1;
    cfg.d_max                 = training_free_mode ? 8 : 16;
    cfg.d_init                = training_free_mode ? 2 : 4;
    cfg.ewma_alpha            = training_free_mode ? 0.35f : 0.30f;
    cfg.high_conf_threshold   = training_free_mode ? 0.80f : 0.75f;
    cfg.low_conf_threshold    = training_free_mode ? 0.45f : 0.40f;
    cfg.high_accept_threshold = training_free_mode ? 0.75f : 0.70f;
    cfg.low_accept_threshold  = training_free_mode ? 0.40f : 0.35f;
    cfg.token_conf_gate       = training_free_mode ? 0.35f : 0.0f;
    cfg.expand_step           = training_free_mode ? 1 : 2;
    cfg.expand_streak_req     = 2;
    cfg.shrink_factor         = 0.50f;
    return cfg;
}

llama_tidar_config llama_tidar_default_config(
        int32_t          n_vocab,
        llama_token mask_token_id,
        bool             training_free_mode) {
    llama_tidar_config cfg{};
    cfg.n_vocab              = n_vocab;
    cfg.mask_token_id        = mask_token_id;
    cfg.verify_mode          = LLAMA_TIDAR_VERIFY_STRICT;
    cfg.temperature          = 0.0f;
    cfg.draft_temperature    = 0.0f;
    cfg.judi_kl_threshold    = 0.0f;
    cfg.judi_min_target_prob = 0.0f;
    cfg.verify_anchor_len    = -1; // full verify block visible to draft block
    cfg.seed                 = 42ULL;
    cfg.s2d2                 = llama_tidar_s2d2_default_config(training_free_mode);
    return cfg;
}

// =================================================================================================
// Structured Hybrid Attention Mask & Batch Builders
// =================================================================================================

bool llama_tidar_build_mask_f32(
        int32_t n_past,
        int32_t n_verify,
        int32_t n_draft,
        int32_t verify_anchor_len,
        float * out_mask) {
    if (n_past < 0 || n_verify < 0 || n_draft < 0 || out_mask == nullptr) {
        return false;
    }
    const int32_t q_len = n_verify + n_draft;
    if (q_len <= 0) {
        return false;
    }
    if (verify_anchor_len > n_verify) {
        return false;
    }

    const int32_t eff_anchor = (verify_anchor_len < 0) ? n_verify : verify_anchor_len;
    const int32_t n_kv       = n_past + q_len;
    const int32_t draft_col0 = n_past + n_verify;

    // Verify block rows: i in [0, n_verify - 1]
    for (int32_t i = 0; i < n_verify; ++i) {
        float * row = out_mask + static_cast<size_t>(i) * static_cast<size_t>(n_kv);
        // 1. Prefix [0 .. n_past - 1]: always visible
        for (int32_t k = 0; k < n_past; ++k) {
            row[k] = 0.0f;
        }
        // 2. Verify [n_past .. n_past + n_verify - 1]: strictly causal (j <= i)
        for (int32_t j = 0; j < n_verify; ++j) {
            row[n_past + j] = (j <= i) ? 0.0f : kNegInf;
        }
        // 3. Draft [n_past + n_verify .. n_kv - 1]: strictly blocked (no draft leakage into verify)
        for (int32_t d = 0; d < n_draft; ++d) {
            row[draft_col0 + d] = kNegInf;
        }
    }

    // Draft block rows: q = n_verify + d, d in [0, n_draft - 1]
    for (int32_t d = 0; d < n_draft; ++d) {
        float * row = out_mask + static_cast<size_t>(n_verify + d) * static_cast<size_t>(n_kv);
        // 1. Prefix [0 .. n_past - 1]: always visible
        for (int32_t k = 0; k < n_past; ++k) {
            row[k] = 0.0f;
        }
        // 2. Verify [n_past .. n_past + n_verify - 1]: visible up to verify anchor prefix eff_anchor
        for (int32_t j = 0; j < n_verify; ++j) {
            row[n_past + j] = (j < eff_anchor) ? 0.0f : kNegInf;
        }
        // 3. Draft [n_past + n_verify .. n_kv - 1]: fully bidirectional within draft block
        for (int32_t j = 0; j < n_draft; ++j) {
            row[draft_col0 + j] = 0.0f;
        }
    }

    return true;
}

bool llama_tidar_build_mask_f16(
        int32_t       n_past,
        int32_t       n_verify,
        int32_t       n_draft,
        int32_t       verify_anchor_len,
        ggml_fp16_t * out_mask) {
    if (n_past < 0 || n_verify < 0 || n_draft < 0 || out_mask == nullptr) {
        return false;
    }
    const int32_t q_len = n_verify + n_draft;
    if (q_len <= 0) {
        return false;
    }
    if (verify_anchor_len > n_verify) {
        return false;
    }

    const int32_t eff_anchor = (verify_anchor_len < 0) ? n_verify : verify_anchor_len;
    const int32_t n_kv       = n_past + q_len;
    const int32_t draft_col0 = n_past + n_verify;

    for (int32_t i = 0; i < n_verify; ++i) {
        ggml_fp16_t * row = out_mask + static_cast<size_t>(i) * static_cast<size_t>(n_kv);
        for (int32_t k = 0; k < n_past; ++k) {
            row[k] = kFp16Zero;
        }
        for (int32_t j = 0; j < n_verify; ++j) {
            row[n_past + j] = (j <= i) ? kFp16Zero : kFp16NegInf;
        }
        for (int32_t d = 0; d < n_draft; ++d) {
            row[draft_col0 + d] = kFp16NegInf;
        }
    }

    for (int32_t d = 0; d < n_draft; ++d) {
        ggml_fp16_t * row = out_mask + static_cast<size_t>(n_verify + d) * static_cast<size_t>(n_kv);
        for (int32_t k = 0; k < n_past; ++k) {
            row[k] = kFp16Zero;
        }
        for (int32_t j = 0; j < n_verify; ++j) {
            row[n_past + j] = (j < eff_anchor) ? kFp16Zero : kFp16NegInf;
        }
        for (int32_t j = 0; j < n_draft; ++j) {
            row[draft_col0 + j] = kFp16Zero;
        }
    }

    return true;
}

bool llama_tidar_build_positions(
        int32_t          n_past,
        int32_t          n_verify,
        int32_t          n_draft,
        int32_t          verify_anchor_len,
        llama_pos * out_positions) {
    if (n_past < 0 || n_verify < 0 || n_draft < 0 || out_positions == nullptr) {
        return false;
    }
    if (n_verify + n_draft <= 0 || verify_anchor_len > n_verify) {
        return false;
    }
    const int32_t eff_anchor = (verify_anchor_len < 0) ? n_verify : verify_anchor_len;

    for (int32_t i = 0; i < n_verify; ++i) {
        out_positions[i] = static_cast<llama_pos>(n_past + i);
    }
    for (int32_t d = 0; d < n_draft; ++d) {
        out_positions[n_verify + d] = static_cast<llama_pos>(n_past + eff_anchor + d);
    }
    return true;
}

bool llama_tidar_prepare_batch(
        int32_t                  n_past,
        llama_token         anchor_token,
        const llama_token * candidate_tokens,
        int32_t                  n_candidates,
        int32_t                  n_draft,
        llama_token         mask_token_id,
        int32_t                  verify_anchor_len,
        llama_token       * out_tokens,
        llama_pos         * out_positions,
        float                  * out_mask_f32,
        ggml_fp16_t            * out_mask_f16) {
    if (n_past < 0 || n_candidates < 0 || n_draft < 0 || out_tokens == nullptr || out_positions == nullptr) {
        return false;
    }
    if (n_candidates > 0 && candidate_tokens == nullptr) {
        return false;
    }
    const int32_t n_verify = 1 + n_candidates;
    if (verify_anchor_len > n_verify) {
        return false;
    }

    out_tokens[0] = anchor_token;
    for (int32_t i = 0; i < n_candidates; ++i) {
        out_tokens[1 + i] = candidate_tokens[i];
    }
    for (int32_t d = 0; d < n_draft; ++d) {
        out_tokens[n_verify + d] = mask_token_id;
    }

    if (!llama_tidar_build_positions(n_past, n_verify, n_draft, verify_anchor_len, out_positions)) {
        return false;
    }
    if (out_mask_f32 != nullptr) {
        if (!llama_tidar_build_mask_f32(n_past, n_verify, n_draft, verify_anchor_len, out_mask_f32)) {
            return false;
        }
    }
    if (out_mask_f16 != nullptr) {
        if (!llama_tidar_build_mask_f16(n_past, n_verify, n_draft, verify_anchor_len, out_mask_f16)) {
            return false;
        }
    }
    return true;
}

// =================================================================================================
// S2D2 Adaptive Block-Size Controller
// =================================================================================================

bool llama_tidar_s2d2_init(
        llama_tidar_s2d2_state        * s2d2,
        const llama_tidar_s2d2_config * cfg) {
    if (s2d2 == nullptr || cfg == nullptr || !validate_s2d2_config(*cfg)) {
        return false;
    }
    s2d2->cfg = *cfg;
    llama_tidar_s2d2_reset(s2d2);
    return true;
}

void llama_tidar_s2d2_reset(llama_tidar_s2d2_state * s2d2) {
    if (s2d2 == nullptr) {
        return;
    }
    s2d2->current_d          = s2d2->cfg.d_init;
    s2d2->ewma_accept        = 0.5f * (s2d2->cfg.low_accept_threshold + s2d2->cfg.high_accept_threshold);
    s2d2->ewma_conf          = 0.5f * (s2d2->cfg.low_conf_threshold + s2d2->cfg.high_conf_threshold);
    s2d2->expand_streak      = 0;
    s2d2->low_streak         = 0;
    s2d2->zero_accept_streak = 0;
    s2d2->n_updates          = 0;
}

int32_t llama_tidar_s2d2_update(
        llama_tidar_s2d2_state * s2d2,
        float                         accept_ratio,
        float                         mean_draft_confidence) {
    if (s2d2 == nullptr) {
        return 1;
    }
    const auto & cfg = s2d2->cfg;
    if (!cfg.enabled) {
        return s2d2->current_d;
    }

    const bool  has_accept = (accept_ratio >= 0.0f);
    const float clamped_a  = has_accept ? clamp_f32(accept_ratio, 0.0f, 1.0f) : s2d2->ewma_accept;
    const float clamped_c  = clamp_f32(mean_draft_confidence, 0.0f, 1.0f);

    if (s2d2->n_updates == 0) {
        if (has_accept) {
            s2d2->ewma_accept = clamped_a;
        }
        s2d2->ewma_conf = clamped_c;
    } else {
        const float a = cfg.ewma_alpha;
        if (has_accept) {
            s2d2->ewma_accept = a * clamped_a + (1.0f - a) * s2d2->ewma_accept;
        }
        s2d2->ewma_conf = a * clamped_c + (1.0f - a) * s2d2->ewma_conf;
    }
    s2d2->n_updates += 1;

    if (has_accept && clamped_a <= 1e-6f) {
        s2d2->zero_accept_streak += 1;
    } else if (has_accept) {
        s2d2->zero_accept_streak = 0;
    }

    const bool low_accept = has_accept && (clamped_a < cfg.low_accept_threshold ||
                                           s2d2->ewma_accept < cfg.low_accept_threshold);
    const bool low_conf   = (clamped_c < cfg.low_conf_threshold ||
                             s2d2->ewma_conf < cfg.low_conf_threshold);

    const bool high_accept = (!has_accept) ||
                             (clamped_a >= cfg.high_accept_threshold &&
                              s2d2->ewma_accept >= cfg.high_accept_threshold);
    const bool high_conf   = (clamped_c >= cfg.high_conf_threshold &&
                              s2d2->ewma_conf >= cfg.high_conf_threshold);

    if (low_accept || low_conf) {
        s2d2->expand_streak = 0;
        s2d2->low_streak += 1;

        if (cfg.training_free_mode && s2d2->zero_accept_streak >= 2) {
            s2d2->current_d = cfg.d_min;
        } else if (s2d2->current_d > cfg.d_min) {
            int32_t shrunk = static_cast<int32_t>(std::floor(
                    static_cast<float>(s2d2->current_d) * cfg.shrink_factor));
            if (shrunk >= s2d2->current_d) {
                shrunk = s2d2->current_d - 1;
            }
            s2d2->current_d = clamp_i32(shrunk, cfg.d_min, cfg.d_max);
        }
    } else if (high_accept && high_conf) {
        s2d2->low_streak = 0;
        s2d2->expand_streak += 1;
        if (s2d2->expand_streak >= cfg.expand_streak_req) {
            s2d2->current_d     = clamp_i32(s2d2->current_d + cfg.expand_step, cfg.d_min, cfg.d_max);
            s2d2->expand_streak = 0;
        }
    } else {
        s2d2->expand_streak = 0;
        s2d2->low_streak    = 0;
    }

    return s2d2->current_d;
}

// =================================================================================================
// TiDAR Single-Pass Step State Machine
// =================================================================================================

llama_tidar_state * llama_tidar_create(const llama_tidar_config * cfg) {
    if (cfg == nullptr || cfg->n_vocab <= 0) {
        return nullptr;
    }
    if (!validate_s2d2_config(cfg->s2d2)) {
        return nullptr;
    }
    return new llama_tidar_state(*cfg);
}

void llama_tidar_destroy(llama_tidar_state * state) {
    delete state;
}

void llama_tidar_reset(llama_tidar_state * state) {
    if (state == nullptr) {
        return;
    }
    state->rng            = TidarRng(state->cfg.seed);
    state->sum_draft_conf = 0.0;
    std::memset(&state->stats, 0, sizeof(state->stats));
    llama_tidar_s2d2_reset(&state->s2d2);
    state->stats.current_d = state->s2d2.current_d;
}

int32_t llama_tidar_get_block_size(const llama_tidar_state * state) {
    return (state != nullptr) ? state->s2d2.current_d : 0;
}

bool llama_tidar_get_stats(
        const llama_tidar_state * state,
        llama_tidar_stats       * out_stats) {
    if (state == nullptr || out_stats == nullptr) {
        return false;
    }
    *out_stats = state->stats;
    out_stats->current_d = state->s2d2.current_d;
    out_stats->mean_accept_rate = (state->stats.total_draft_candidates > 0)
        ? (static_cast<double>(state->stats.total_draft_accepted) /
           static_cast<double>(state->stats.total_draft_candidates))
        : 0.0;
    out_stats->mean_emitted_per_step = (state->stats.total_steps > 0)
        ? (static_cast<double>(state->stats.total_emitted) /
           static_cast<double>(state->stats.total_steps))
        : 0.0;
    out_stats->mean_draft_confidence = (state->stats.total_steps > 0)
        ? (state->sum_draft_conf / static_cast<double>(state->stats.total_steps))
        : 0.0;
    return true;
}

bool llama_tidar_step(
        llama_tidar_state       * state,
        int32_t                        n_past,
        const llama_token       * verify_tokens,
        int32_t                        n_verify,
        int32_t                        n_draft,
        int32_t                        verify_anchor_len,
        const float                  * logits,
        const float                  * prev_draft_probs,
        llama_token             * out_emitted,
        int32_t                        max_emitted,
        llama_token             * out_next_draft,
        int32_t                        max_next_draft,
        float                        * out_next_draft_probs,
        llama_tidar_step_result * out_result) {
    if (state == nullptr || n_past < 0 || verify_tokens == nullptr || n_verify < 1 || n_draft < 0 ||
        logits == nullptr || out_emitted == nullptr || out_result == nullptr) {
        return false;
    }
    if (max_emitted < n_verify || verify_anchor_len > n_verify) {
        return false;
    }
    if (n_draft > 0 && out_next_draft != nullptr && max_next_draft < 0) {
        return false;
    }

    const int32_t n_vocab      = state->cfg.n_vocab;
    const int32_t n_candidates = n_verify - 1;
    const bool    is_greedy    = (state->cfg.temperature <= 0.0f);
    const bool    use_judi     = (state->cfg.verify_mode == LLAMA_TIDAR_VERIFY_JUDI_KL) &&
                                 (state->cfg.judi_kl_threshold > 0.0f);
    const int32_t eff_anchor   = (verify_anchor_len < 0) ? n_verify : verify_anchor_len;

    float * p_buf = state->prob_buf.data();
    float * r_buf = state->residual_buf.data();

    // -------------------------------------------------------------------------
    // Phase 1: Verify candidates verify_tokens[1 .. V-1] using logits[0 .. V-2]
    // -------------------------------------------------------------------------
    int32_t          n_draft_accepted     = 0;
    int32_t          judi_relaxed_accepts = 0;
    llama_token bonus_token          = 0;
    double           kl_accum             = 0.0;
    int32_t          kl_count             = 0;
    bool             rejected             = false;

    for (int32_t k = 0; k < n_candidates; ++k) {
        const float * row_logits = logits + static_cast<size_t>(k) * static_cast<size_t>(n_vocab);
        const llama_token cand = verify_tokens[k + 1];
        const float * q_row = (prev_draft_probs != nullptr)
            ? (prev_draft_probs + static_cast<size_t>(k) * static_cast<size_t>(n_vocab))
            : nullptr;

        if (is_greedy && !use_judi) {
            const int32_t tgt_tok = argmax_logits(row_logits, n_vocab);
            if (cand == tgt_tok) {
                out_emitted[n_draft_accepted++] = cand;
            } else {
                bonus_token = tgt_tok;
                rejected    = true;
                break;
            }
            continue;
        }

        // Compute target probabilities for stochastic verification and/or JuDi KL evaluation.
        const float eval_temp = (state->cfg.temperature > 0.0f) ? state->cfg.temperature : 1.0f;
        int32_t tgt_argmax = 0;
        float   tgt_p_max  = 0.0f;
        softmax_row(row_logits, n_vocab, eval_temp, p_buf, &tgt_argmax, &tgt_p_max);

        const float kl_k = compute_verify_kl(p_buf, q_row, cand, tgt_p_max, n_vocab);
        kl_accum += static_cast<double>(kl_k);
        kl_count += 1;

        bool accepted = false;
        bool via_judi = false;

        if (is_greedy) {
            if (cand == tgt_argmax) {
                accepted = true;
            } else if (use_judi && cand >= 0 && cand < n_vocab &&
                       kl_k <= state->cfg.judi_kl_threshold &&
                       p_buf[cand] >= state->cfg.judi_min_target_prob) {
                accepted = true;
                via_judi = true;
            }
        } else {
            // Stochastic lossless rejection sampling
            const float p_cand = (cand >= 0 && cand < n_vocab) ? p_buf[cand] : 0.0f;
            float accept_prob = 0.0f;
            if (q_row != nullptr) {
                const float q_cand = (cand >= 0 && cand < n_vocab) ? q_row[cand] : 0.0f;
                accept_prob = (q_cand > kEps) ? std::min(1.0f, p_cand / q_cand) : (p_cand > 0.0f ? 1.0f : 0.0f);
            } else {
                accept_prob = clamp_f32(p_cand, 0.0f, 1.0f);
            }

            if (state->rng.next_uniform() < static_cast<double>(accept_prob)) {
                accepted = true;
            } else if (use_judi && cand >= 0 && cand < n_vocab &&
                       kl_k <= state->cfg.judi_kl_threshold &&
                       p_cand >= state->cfg.judi_min_target_prob) {
                accepted = true;
                via_judi = true;
            }
        }

        if (accepted) {
            out_emitted[n_draft_accepted++] = cand;
            if (via_judi) {
                judi_relaxed_accepts += 1;
            }
        } else {
            if (is_greedy) {
                bonus_token = tgt_argmax;
            } else {
                bonus_token = sample_residual(p_buf, q_row, cand, n_vocab, r_buf, state->rng);
            }
            rejected = true;
            break;
        }
    }

    // If all candidates were accepted (or V == 1), decode bonus token from logits[n_candidates].
    if (!rejected) {
        const float * bonus_logits = logits + static_cast<size_t>(n_candidates) * static_cast<size_t>(n_vocab);
        if (is_greedy) {
            bonus_token = argmax_logits(bonus_logits, n_vocab);
        } else {
            softmax_row(bonus_logits, n_vocab, state->cfg.temperature, p_buf, nullptr, nullptr);
            bonus_token = sample_categorical(p_buf, n_vocab, state->rng);
        }
    }

    // Emit accepted drafts followed by bonus token (1..V emitted tokens).
    out_emitted[n_draft_accepted] = bonus_token;
    const int32_t n_accepted = 1 + n_draft_accepted; // verify tokens committed to KV [anchor, d_0..d_{m-1}]
    const int32_t n_emitted  = n_accepted;

    // -------------------------------------------------------------------------
    // Phase 2: Exact O(1) KV Commit / Rollback Range
    // -------------------------------------------------------------------------
    const int32_t kv_keep_len    = n_past + n_accepted;
    const int32_t kv_drop_verify = n_verify - n_accepted;
    const int32_t kv_drop_draft  = n_draft;
    const int32_t kv_drop_total  = kv_drop_verify + kv_drop_draft;
    const bool    draft_exact    = (eff_anchor <= n_accepted);

    // -------------------------------------------------------------------------
    // Phase 3: Extract Next Parallel Draft Tokens from Draft-Block Logits
    // -------------------------------------------------------------------------
    state->draft_conf_buf.resize(static_cast<size_t>(n_draft));
    double  conf_sum         = 0.0;
    int32_t n_draft_decoded  = 0;
    const bool draft_greedy  = (state->cfg.draft_temperature <= 0.0f);
    const float draft_t_eval = (state->cfg.draft_temperature > 0.0f) ? state->cfg.draft_temperature : 1.0f;

    for (int32_t d = 0; d < n_draft; ++d) {
        const float * d_logits = logits + static_cast<size_t>(n_verify + d) * static_cast<size_t>(n_vocab);
        int32_t d_argmax = 0;
        float   d_max_p  = 0.0f;
        softmax_row(d_logits, n_vocab, draft_t_eval, p_buf, &d_argmax, &d_max_p);

        state->draft_conf_buf[static_cast<size_t>(d)] = d_max_p;
        conf_sum += static_cast<double>(d_max_p);

        const llama_token tok = draft_greedy ? d_argmax : sample_categorical(p_buf, n_vocab, state->rng);
        if (out_next_draft != nullptr && d < max_next_draft) {
            out_next_draft[d] = tok;
            n_draft_decoded   = d + 1;
        }
        if (out_next_draft_probs != nullptr && d < max_next_draft) {
            std::memcpy(
                    out_next_draft_probs + static_cast<size_t>(d) * static_cast<size_t>(n_vocab),
                    p_buf,
                    static_cast<size_t>(n_vocab) * sizeof(float));
        }
    }

    const float mean_draft_conf = (n_draft > 0)
        ? static_cast<float>(conf_sum / static_cast<double>(n_draft))
        : 0.0f;

    // -------------------------------------------------------------------------
    // Phase 4: S2D2 Confidence-Gated Adaptive Block-Size Controller Update
    // -------------------------------------------------------------------------
    const float accept_ratio = (n_candidates > 0)
        ? (static_cast<float>(n_draft_accepted) / static_cast<float>(n_candidates))
        : -1.0f;
    const int32_t next_d = llama_tidar_s2d2_update(&state->s2d2, accept_ratio, mean_draft_conf);

    // Optional per-token confidence gating in S2D2 training-free mode:
    // truncate emitted next_draft at first low-confidence position (keeping at least d_min).
    int32_t n_next_draft_out = n_draft_decoded;
    if (n_next_draft_out > 0 && state->cfg.s2d2.enabled) {
        if (state->cfg.s2d2.token_conf_gate > 0.0f) {
            int32_t gated = 0;
            for (int32_t d = 0; d < n_next_draft_out; ++d) {
                if (state->draft_conf_buf[static_cast<size_t>(d)] >= state->cfg.s2d2.token_conf_gate) {
                    gated = d + 1;
                } else {
                    break;
                }
            }
            const int32_t min_keep = std::min(state->cfg.s2d2.d_min, n_next_draft_out);
            n_next_draft_out = std::max(min_keep, gated);
        }
        if (n_next_draft_out > next_d) {
            n_next_draft_out = next_d;
        }
    }

    // -------------------------------------------------------------------------
    // Phase 5: Update Cumulative Stats & Populate Step Result
    // -------------------------------------------------------------------------
    state->stats.total_steps                += 1;
    state->stats.total_verify_tokens        += static_cast<uint64_t>(n_verify);
    state->stats.total_draft_candidates     += static_cast<uint64_t>(n_candidates);
    state->stats.total_draft_accepted       += static_cast<uint64_t>(n_draft_accepted);
    state->stats.total_emitted              += static_cast<uint64_t>(n_emitted);
    state->stats.total_judi_relaxed_accepts += static_cast<uint64_t>(judi_relaxed_accepts);
    state->stats.total_kv_cells_dropped     += static_cast<uint64_t>(kv_drop_total);
    state->stats.current_d                   = next_d;
    state->sum_draft_conf                   += static_cast<double>(mean_draft_conf);

    std::memset(out_result, 0, sizeof(*out_result));
    out_result->n_verify                 = n_verify;
    out_result->n_draft_in               = n_draft;
    out_result->n_draft_candidates       = n_candidates;
    out_result->n_draft_accepted         = n_draft_accepted;
    out_result->n_accepted               = n_accepted;
    out_result->n_emitted                = n_emitted;
    out_result->bonus_token              = bonus_token;
    out_result->kv_keep_start            = 0;
    out_result->kv_keep_len              = kv_keep_len;
    out_result->kv_drop_start            = kv_keep_len;
    out_result->kv_drop_verify           = kv_drop_verify;
    out_result->kv_drop_draft            = kv_drop_draft;
    out_result->kv_drop_total            = kv_drop_total;
    out_result->n_next_draft             = n_next_draft_out;
    out_result->next_draft_block_size    = next_d;
    out_result->mean_draft_confidence    = mean_draft_conf;
    out_result->mean_verify_kl           = (kl_count > 0)
        ? static_cast<float>(kl_accum / static_cast<double>(kl_count))
        : 0.0f;
    out_result->judi_relaxed_accepts     = judi_relaxed_accepts;
    out_result->draft_conditioning_exact = draft_exact;
    out_result->all_accepted             = (n_draft_accepted == n_candidates);

    return true;
}
