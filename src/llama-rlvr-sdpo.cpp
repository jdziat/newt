#include "llama-rlvr-sdpo.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <limits>
#include <map>
#include <utility>

namespace {

static std::string to_lower_ascii(const std::string & s) {
    std::string out = s;
    for (char & c : out) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return out;
}

static std::string trim_ws(const std::string & s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) {
        ++a;
    }
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) {
        --b;
    }
    return s.substr(a, b - a);
}

static bool is_utf8_continuation(unsigned char c) {
    return (c & 0xC0u) == 0x80u;
}

static std::string strip_reasoning_and_stops(const std::string & raw) {
    std::string s = raw;

    // ATEM channel extraction: prefer last `to=user<|message|>` block
    const std::string user_marker = "to=user<|message|>";
    const size_t u_pos = s.rfind(user_marker);
    if (u_pos != std::string::npos) {
        s = s.substr(u_pos + user_marker.size());
    } else {
        const size_t t_end = s.rfind("</think>");
        const size_t m_end = s.rfind("[/THINK]");
        if (t_end != std::string::npos) {
            s = s.substr(t_end + 8);
        } else if (m_end != std::string::npos) {
            s = s.substr(m_end + 8);
        }
    }

    static const char * kStopTokens[] = {
        "<|eot|>", "<|eom|>", "<|im_end|>", "<|endoftext|>", "</s>", "<|start|>"
    };
    for (const char * tok : kStopTokens) {
        const std::string t(tok);
        size_t pos = 0;
        while ((pos = s.find(t, pos)) != std::string::npos) {
            s.erase(pos, t.size());
        }
    }
    return trim_ws(s);
}

static std::string extract_last_boxed_balanced(const std::string & text) {
    const std::string key = "\\boxed{";
    const size_t pos = text.rfind(key);
    if (pos == std::string::npos) {
        return "";
    }
    size_t i = pos + key.size();
    int depth = 1;
    std::string inner;
    while (i < text.size() && depth > 0) {
        const char c = text[i++];
        if (c == '{') {
            ++depth;
            inner.push_back(c);
        } else if (c == '}') {
            --depth;
            if (depth > 0) {
                inner.push_back(c);
            }
        } else {
            inner.push_back(c);
        }
    }
    return (depth == 0) ? trim_ws(inner) : "";
}

static std::string extract_last_fenced_block(const std::string & text) {
    std::string best;
    size_t pos = 0;
    while (pos < text.size()) {
        const size_t open = text.find("```", pos);
        if (open == std::string::npos) {
            break;
        }
        size_t body_start = text.find('\n', open + 3);
        if (body_start == std::string::npos) {
            break;
        }
        body_start += 1;
        const size_t close = text.find("```", body_start);
        if (close == std::string::npos) {
            break;
        }
        const std::string body = trim_ws(text.substr(body_start, close - body_start));
        if (!body.empty()) {
            best = body;
        }
        pos = close + 3;
    }
    return best;
}

static bool is_formatted_number(const std::string & s) {
    if (s.empty()) {
        return false;
    }
    size_t i = 0;
    if (s[i] == '+' || s[i] == '-') {
        ++i;
    }
    bool has_digit = false;
    bool has_dot = false;
    for (; i < s.size(); ++i) {
        const unsigned char c = static_cast<unsigned char>(s[i]);
        if (std::isdigit(c)) {
            has_digit = true;
        } else if (c == ',') {
            continue;
        } else if (c == '.' && !has_dot) {
            has_dot = true;
        } else {
            return false;
        }
    }
    return has_digit;
}

static std::string normalize_answer_text(const std::string & raw) {
    std::string s = trim_ws(raw);
    if (s.empty()) {
        return "";
    }

    // Iteratively strip trailing sentence punctuation and surrounding delimiters (`$...$`, quotes, backticks)
    bool changed = true;
    while (changed && !s.empty()) {
        changed = false;
        while (!s.empty()) {
            const char c = s.back();
            if (c == '.' || c == '!' || c == '?' || c == ';' || c == ':' || c == ',') {
                s.pop_back();
                changed = true;
            } else {
                break;
            }
        }
        s = trim_ws(s);
        while (s.size() >= 2 &&
               ((s.front() == '$' && s.back() == '$') ||
                (s.front() == '`' && s.back() == '`') ||
                (s.front() == '"' && s.back() == '"') ||
                (s.front() == '\'' && s.back() == '\''))) {
            s = trim_ws(s.substr(1, s.size() - 2));
            changed = true;
        }
    }
    if (s.empty()) {
        return "";
    }

    // Lowercase and collapse internal whitespace runs to a single space
    std::string out;
    out.reserve(s.size());
    bool prev_ws = false;
    for (char ch : s) {
        const unsigned char uch = static_cast<unsigned char>(ch);
        if (std::isspace(uch)) {
            if (!prev_ws) {
                out.push_back(' ');
                prev_ws = true;
            }
        } else {
            out.push_back(static_cast<char>(std::tolower(uch)));
            prev_ws = false;
        }
    }
    out = trim_ws(out);

    // Normalize thousands commas on pure numbers (e.g. "1,234" -> "1234")
    if (is_formatted_number(out)) {
        std::string num;
        num.reserve(out.size());
        for (char c : out) {
            if (c != ',') {
                num.push_back(c);
            }
        }
        out = std::move(num);
    }

    return out;
}

} // namespace

// ----------------------------------------------------------------------------
// Mode & Enum Parsing
// ----------------------------------------------------------------------------

bool llama_rlvr_v2_mode_from_str(const char * s, llama_rlvr_v2_mode & out) {
    if (!s) {
        return false;
    }
    const std::string v = to_lower_ascii(trim_ws(s));
    if (v == "dapo") {
        out = LLAMA_RLVR_V2_DAPO;
        return true;
    }
    if (v == "sdpo") {
        out = LLAMA_RLVR_V2_SDPO;
        return true;
    }
    if (v == "gspo") {
        out = LLAMA_RLVR_V2_GSPO;
        return true;
    }
    if (v == "cispo") {
        out = LLAMA_RLVR_V2_CISPO;
        return true;
    }
    if (v == "sdpo-gspo" || v == "sdpo_gspo") {
        out = LLAMA_RLVR_V2_SDPO_GSPO;
        return true;
    }
    if (v == "sdpo-cispo" || v == "sdpo_cispo") {
        out = LLAMA_RLVR_V2_SDPO_CISPO;
        return true;
    }
    if (v == "ttrl") {
        out = LLAMA_RLVR_V2_TTRL;
        return true;
    }
    return false;
}

const char * llama_rlvr_v2_mode_name(llama_rlvr_v2_mode mode) {
    switch (mode) {
        case LLAMA_RLVR_V2_DAPO:       return "dapo";
        case LLAMA_RLVR_V2_SDPO:       return "sdpo";
        case LLAMA_RLVR_V2_GSPO:       return "gspo";
        case LLAMA_RLVR_V2_CISPO:      return "cispo";
        case LLAMA_RLVR_V2_SDPO_GSPO:  return "sdpo-gspo";
        case LLAMA_RLVR_V2_TTRL:       return "ttrl";
        case LLAMA_RLVR_V2_SDPO_CISPO: return "sdpo-cispo";
    }
    return "dapo";
}

bool llama_rlvr_mode_uses_sdpo(llama_rlvr_v2_mode mode) {
    return mode == LLAMA_RLVR_V2_SDPO ||
           mode == LLAMA_RLVR_V2_SDPO_GSPO ||
           mode == LLAMA_RLVR_V2_SDPO_CISPO;
}

bool llama_sdpo_kl_mode_from_str(const char * s, llama_sdpo_kl_mode & out) {
    if (!s) {
        return false;
    }
    const std::string v = to_lower_ascii(trim_ws(s));
    if (v == "forward" || v == "fkl") {
        out = LLAMA_SDPO_KL_FORWARD;
        return true;
    }
    if (v == "reverse" || v == "rkl") {
        out = LLAMA_SDPO_KL_REVERSE;
        return true;
    }
    if (v == "js" || v == "jsd") {
        out = LLAMA_SDPO_KL_JS;
        return true;
    }
    return false;
}

const char * llama_sdpo_kl_mode_name(llama_sdpo_kl_mode mode) {
    switch (mode) {
        case LLAMA_SDPO_KL_FORWARD: return "forward";
        case LLAMA_SDPO_KL_REVERSE: return "reverse";
        case LLAMA_SDPO_KL_JS:      return "js";
    }
    return "reverse";
}

// ----------------------------------------------------------------------------
// 1. Feedback Sanitization & Self-Conditioned Teacher Prompt
// ----------------------------------------------------------------------------

std::string llama_sdpo_sanitize_feedback(const std::string & raw_feedback, size_t max_bytes) {
    if (max_bytes == 0 || raw_feedback.empty()) {
        return "";
    }

    std::string clean;
    clean.reserve(raw_feedback.size());

    const size_t n = raw_feedback.size();
    size_t i = 0;
    while (i < n) {
        const unsigned char c = static_cast<unsigned char>(raw_feedback[i]);
        if (c == 0x00u) {
            ++i;
            continue;
        }
        if (c == 0x1Bu) {
            // ANSI / VT100 escape sequence
            ++i;
            if (i >= n) {
                break;
            }
            const unsigned char next = static_cast<unsigned char>(raw_feedback[i]);
            if (next == '[') {
                // CSI: ESC [ <param 0x30..0x3F>* <interm 0x20..0x2F>* <final 0x40..0x7E>
                ++i;
                while (i < n) {
                    const unsigned char b = static_cast<unsigned char>(raw_feedback[i]);
                    ++i;
                    if (b >= 0x40u && b <= 0x7Eu) {
                        break;
                    }
                }
            } else if (next == ']') {
                // OSC: ESC ] ... (BEL or ESC \)
                ++i;
                while (i < n) {
                    const unsigned char b = static_cast<unsigned char>(raw_feedback[i]);
                    if (b == 0x07u) {
                        ++i;
                        break;
                    }
                    if (b == 0x1Bu && i + 1 < n && raw_feedback[i + 1] == '\\') {
                        i += 2;
                        break;
                    }
                    ++i;
                }
            } else {
                // 2-byte escape sequence
                ++i;
            }
            continue;
        }
        if (c == '\r') {
            if (i + 1 < n && raw_feedback[i + 1] == '\n') {
                ++i;
            }
            clean.push_back('\n');
            ++i;
            continue;
        }
        if (c < 0x20u && c != '\n' && c != '\t') {
            ++i;
            continue;
        }
        if (c == 0x7Fu) {
            ++i;
            continue;
        }
        clean.push_back(static_cast<char>(c));
        ++i;
    }

    if (clean.size() <= max_bytes) {
        return clean;
    }

    const std::string marker = "\n...[truncated]...\n";
    if (max_bytes <= marker.size()) {
        size_t tail_start = clean.size() - max_bytes;
        while (tail_start < clean.size() &&
               is_utf8_continuation(static_cast<unsigned char>(clean[tail_start]))) {
            ++tail_start;
        }
        return clean.substr(tail_start);
    }

    const size_t avail    = max_bytes - marker.size();
    size_t       head_len = avail / 4; // 2 KiB head / 6 KiB tail at default 8192 B
    size_t       tail_len = avail - head_len;

    while (head_len > 0 && is_utf8_continuation(static_cast<unsigned char>(clean[head_len]))) {
        --head_len;
    }
    size_t tail_start = clean.size() - tail_len;
    while (tail_start < clean.size() &&
           is_utf8_continuation(static_cast<unsigned char>(clean[tail_start]))) {
        ++tail_start;
    }

    std::string out;
    out.reserve(head_len + marker.size() + (clean.size() - tail_start));
    out.append(clean.data(), head_len);
    out.append(marker);
    out.append(clean.data() + tail_start, clean.size() - tail_start);
    return out;
}

std::string llama_sdpo_build_teacher_prompt(
        const std::string                & original_prompt,
        const std::string                & verifier_feedback,
        const llama_sdpo_prompt_cfg & cfg) {
    const std::string sanitized = llama_sdpo_sanitize_feedback(verifier_feedback, cfg.max_feedback_bytes);
    if (sanitized.empty()) {
        return original_prompt;
    }

    const std::string & instr = !cfg.reflection_instruction.empty()
        ? cfg.reflection_instruction
        : std::string(
            "Inspect the verifier feedback carefully, diagnose the exact root cause of the failure, "
            "and write a corrected solution that resolves every reported error.");

    std::string out;
    out.reserve(original_prompt.size() + sanitized.size() + instr.size() + 64);
    out.append(original_prompt);
    if (!out.empty() && out.back() != '\n') {
        out.push_back('\n');
    }
    out.append("\n[Verifier Feedback]\n");
    out.append(sanitized);
    if (out.back() != '\n') {
        out.push_back('\n');
    }
    out.append("\n[Reflection Instruction]\n");
    out.append(instr);
    out.push_back('\n');
    return out;
}

// ----------------------------------------------------------------------------
// 2. SDPO Per-Token KL Distillation Loss, Gradients & Advantage Shaping
// ----------------------------------------------------------------------------

llama_sdpo_token_kl_result llama_sdpo_compute_token_kl(
        const float                  * log_p_teacher,
        const float                  * log_p_student,
        size_t                         n_bins,
        const llama_sdpo_kl_cfg & cfg) {
    llama_sdpo_token_kl_result res;
    if (n_bins == 0 || !log_p_teacher || !log_p_student) {
        return res;
    }
    res.grad_student.assign(n_bins, 0.0f);

    if (!std::isfinite(cfg.sdpo_alpha) || !std::isfinite(cfg.sdpo_temp) || cfg.sdpo_temp <= 0.0f) {
        return res;
    }

    // Strict NaN/Inf rejection so corrupted logits never poison training updates.
    for (size_t k = 0; k < n_bins; ++k) {
        if (!std::isfinite(log_p_teacher[k]) || !std::isfinite(log_p_student[k])) {
            return res;
        }
    }

    const double temp  = std::max(1e-4, static_cast<double>(cfg.sdpo_temp));
    const double inv_t = 1.0 / temp;
    const double alpha = std::max(0.0, static_cast<double>(cfg.sdpo_alpha));
    const double eps   = std::max(1e-15, std::min(1e-4, static_cast<double>(
                             std::isfinite(cfg.min_prob) ? cfg.min_prob : 1e-12f)));

    // Compute exact temperature-scaled log-softmax in double precision
    double max_t = -std::numeric_limits<double>::infinity();
    double max_s = -std::numeric_limits<double>::infinity();
    for (size_t k = 0; k < n_bins; ++k) {
        const double ut = static_cast<double>(log_p_teacher[k]) * inv_t;
        const double us = static_cast<double>(log_p_student[k]) * inv_t;
        if (ut > max_t) max_t = ut;
        if (us > max_s) max_s = us;
    }

    double sum_et = 0.0;
    double sum_es = 0.0;
    std::vector<double> p(n_bins, 0.0);
    std::vector<double> q(n_bins, 0.0);
    std::vector<double> lp(n_bins, 0.0);
    std::vector<double> lq(n_bins, 0.0);

    for (size_t k = 0; k < n_bins; ++k) {
        const double dt = std::max(-700.0, static_cast<double>(log_p_teacher[k]) * inv_t - max_t);
        const double ds = std::max(-700.0, static_cast<double>(log_p_student[k]) * inv_t - max_s);
        p[k] = std::exp(dt);
        q[k] = std::exp(ds);
        sum_et += p[k];
        sum_es += q[k];
    }

    const double lse_t = max_t + std::log(std::max(sum_et, eps));
    const double lse_s = max_s + std::log(std::max(sum_es, eps));
    const double inv_et = 1.0 / std::max(sum_et, eps);
    const double inv_es = 1.0 / std::max(sum_es, eps);

    for (size_t k = 0; k < n_bins; ++k) {
        p[k] *= inv_et;
        q[k] *= inv_es;
        lp[k] = std::max(-80.0, static_cast<double>(log_p_teacher[k]) * inv_t - lse_t);
        lq[k] = std::max(-80.0, static_cast<double>(log_p_student[k]) * inv_t - lse_s);
    }

    double div = 0.0;
    const double scale_grad = alpha * temp; // d(alpha * T^2 * D) / d(z_k) = alpha * T * dD / d(u_k)

    if (cfg.kl_mode == LLAMA_SDPO_KL_FORWARD) {
        // KL(p_teacher || p_student) = sum_k p_k * (lp_k - lq_k)
        // dD / du_k = q_k - p_k
        for (size_t k = 0; k < n_bins; ++k) {
            if (p[k] > 0.0) {
                div += p[k] * (lp[k] - lq[k]);
            }
            res.grad_student[k] = static_cast<float>(scale_grad * (q[k] - p[k]));
        }
    } else if (cfg.kl_mode == LLAMA_SDPO_KL_REVERSE) {
        // KL(p_student || p_teacher) = sum_k q_k * (lq_k - lp_k)
        // dD / du_k = q_k * ((lq_k - lp_k) - D)
        for (size_t k = 0; k < n_bins; ++k) {
            if (q[k] > 0.0) {
                div += q[k] * (lq[k] - lp[k]);
            }
        }
        const double raw_rkl = div;
        for (size_t k = 0; k < n_bins; ++k) {
            const double diff_k = lq[k] - lp[k];
            res.grad_student[k] = static_cast<float>(scale_grad * q[k] * (diff_k - raw_rkl));
        }
    } else {
        // Symmetric JS: 0.5 * KL(p || m) + 0.5 * KL(q || m), m = 0.5 * (p + q)
        // dD_JS / du_k = 0.5 * q_k * ((lq_k - log m_k) - KL(q || m))
        double kl_pm = 0.0;
        double kl_qm = 0.0;
        std::vector<double> lm(n_bins, 0.0);
        for (size_t k = 0; k < n_bins; ++k) {
            const double m = 0.5 * (p[k] + q[k]);
            lm[k] = std::log(std::max(m, eps));
            if (p[k] > 0.0) {
                kl_pm += p[k] * (lp[k] - lm[k]);
            }
            if (q[k] > 0.0) {
                kl_qm += q[k] * (lq[k] - lm[k]);
            }
        }
        div = 0.5 * (kl_pm + kl_qm);
        for (size_t k = 0; k < n_bins; ++k) {
            const double g_u = 0.5 * q[k] * ((lq[k] - lm[k]) - kl_qm);
            res.grad_student[k] = static_cast<float>(scale_grad * g_u);
        }
    }

    div = std::max(0.0, div);
    res.raw_kl = static_cast<float>(div);
    res.loss   = static_cast<float>(alpha * temp * temp * div);
    res.valid  = std::isfinite(res.loss) && std::isfinite(res.raw_kl);
    if (!res.valid) {
        res.loss   = 0.0f;
        res.raw_kl = 0.0f;
        std::fill(res.grad_student.begin(), res.grad_student.end(), 0.0f);
    }
    return res;
}

std::vector<float> llama_sdpo_shape_token_advantages(
        float                          scalar_adv,
        const float                  * log_p_teacher,
        const float                  * log_p_student,
        size_t                         n_tokens,
        const llama_sdpo_kl_cfg & cfg,
        float                        * out_mean_kl) {
    if (out_mean_kl) {
        *out_mean_kl = 0.0f;
    }
    std::vector<float> out(n_tokens, 0.0f);
    if (n_tokens == 0) {
        return out;
    }

    const double base_adv = std::isfinite(scalar_adv) ? static_cast<double>(scalar_adv) : 0.0;
    const double alpha    = std::isfinite(cfg.sdpo_alpha)
        ? std::max(0.0, std::min(1.0, static_cast<double>(cfg.sdpo_alpha))) : 0.5;
    const double temp     = (std::isfinite(cfg.sdpo_temp) && cfg.sdpo_temp > 1e-4f)
        ? static_cast<double>(cfg.sdpo_temp) : 1.0;
    const double clip     = (std::isfinite(cfg.kl_clip) && cfg.kl_clip > 0.0f)
        ? static_cast<double>(cfg.kl_clip) : 5.0;

    double kl_sum = 0.0;
    size_t kl_cnt = 0;

    for (size_t t = 0; t < n_tokens; ++t) {
        if (log_p_teacher && log_p_student &&
            std::isfinite(log_p_teacher[t]) && std::isfinite(log_p_student[t])) {
            const double raw_diff = static_cast<double>(log_p_teacher[t]) - static_cast<double>(log_p_student[t]);
            const double scaled   = raw_diff / temp;
            const double clamped  = std::max(-clip, std::min(clip, scaled));
            out[t] = static_cast<float>((1.0 - alpha) * base_adv + alpha * clamped);

            const double d_k3 = std::max(-10.0, std::min(10.0, raw_diff));
            const double k3   = std::max(0.0, std::exp(d_k3) - 1.0 - d_k3);
            kl_sum += k3;
            ++kl_cnt;
        } else {
            out[t] = static_cast<float>(base_adv);
        }
    }

    if (out_mean_kl && kl_cnt > 0) {
        *out_mean_kl = static_cast<float>(kl_sum / static_cast<double>(kl_cnt));
    }
    return out;
}

// ----------------------------------------------------------------------------
// 3. GSPO & CISPO
// ----------------------------------------------------------------------------

float llama_gspo_sequence_ratio(
        const float * logp_cur,
        const float * logp_old,
        size_t        n_tokens,
        float         log_ratio_clamp) {
    if (n_tokens == 0 || !logp_cur || !logp_old) {
        return 1.0f;
    }
    const double lim = (std::isfinite(log_ratio_clamp) && log_ratio_clamp > 0.0f)
        ? std::min(20.0, static_cast<double>(log_ratio_clamp))
        : 10.0;

    double sum_lr = 0.0;
    size_t valid  = 0;
    for (size_t t = 0; t < n_tokens; ++t) {
        if (std::isfinite(logp_cur[t]) && std::isfinite(logp_old[t])) {
            const double d = static_cast<double>(logp_cur[t]) - static_cast<double>(logp_old[t]);
            sum_lr += std::max(-200.0, std::min(200.0, d));
            ++valid;
        }
    }
    if (valid == 0) {
        return 1.0f;
    }
    const double mean_lr = std::max(-lim, std::min(lim, sum_lr / static_cast<double>(valid)));
    return static_cast<float>(std::exp(mean_lr));
}

llama_gspo_result llama_gspo_sequence_surrogate(
        const float * logp_cur,
        const float * logp_old,
        size_t        n_tokens,
        float         advantage,
        float         eps_low,
        float         eps_high,
        float         log_ratio_clamp) {
    llama_gspo_result res;
    if (n_tokens == 0 || !logp_cur || !logp_old || !std::isfinite(advantage)) {
        return res;
    }
    const double e_lo = std::isfinite(eps_low)  ? std::max(0.0, static_cast<double>(eps_low))  : 0.20;
    const double e_hi = std::isfinite(eps_high) ? std::max(0.0, static_cast<double>(eps_high)) : 0.28;
    const double r_lo = std::max(1e-4, 1.0 - e_lo);
    const double r_hi = std::max(r_lo, 1.0 + e_hi);

    const double r      = static_cast<double>(llama_gspo_sequence_ratio(logp_cur, logp_old, n_tokens, log_ratio_clamp));
    const double r_clip = std::max(r_lo, std::min(r_hi, r));
    const double adv    = static_cast<double>(advantage);

    const double s1 = r * adv;
    const double s2 = r_clip * adv;
    const bool pess_clip = (s2 < s1);

    res.seq_ratio      = static_cast<float>(r);
    res.clipped_ratio  = static_cast<float>(r_clip);
    res.surrogate_loss = static_cast<float>(-std::min(s1, s2));
    res.clipped        = (r < r_lo || r > r_hi);
    res.grad_scale     = pess_clip ? 0.0f : static_cast<float>(-r * adv);
    return res;
}

llama_cispo_token_result llama_cispo_token_loss(
        float logp_cur,
        float logp_old,
        float advantage,
        float eps_low,
        float eps_high) {
    llama_cispo_token_result res;
    if (!std::isfinite(logp_cur) || !std::isfinite(logp_old) || !std::isfinite(advantage)) {
        return res;
    }

    const double e_lo = std::isfinite(eps_low)  ? std::max(0.0, static_cast<double>(eps_low))  : 0.20;
    const double e_hi = std::isfinite(eps_high) ? std::max(0.0, static_cast<double>(eps_high)) : 0.28;
    const double r_lo = std::max(1e-4, 1.0 - e_lo);
    const double r_hi = std::max(r_lo, 1.0 + e_hi);

    const double diff = std::max(-20.0, std::min(20.0, static_cast<double>(logp_cur) - static_cast<double>(logp_old)));
    const double r    = std::exp(diff);
    const double w    = std::max(r_lo, std::min(r_hi, r));
    const double adv  = static_cast<double>(advantage);

    res.raw_ratio      = static_cast<float>(r);
    res.clipped_weight = static_cast<float>(w);
    res.clipped        = (r < r_lo || r > r_hi);
    res.grad_logp_cur  = static_cast<float>(-w * adv);
    res.loss           = static_cast<float>(-w * adv * static_cast<double>(logp_cur));
    return res;
}

// ----------------------------------------------------------------------------
// 4. Unified RLVR v2 Step Weights & Per-Step Telemetry
// ----------------------------------------------------------------------------

llama_rlvr_step_weights llama_rlvr_compute_step_weights(
        const std::vector<float>       & logp_cur,
        const std::vector<float>       & logp_old,
        const std::vector<float>       & scalar_seq_adv,
        const std::vector<float>       & token_mask,
        const std::vector<size_t>      & seq_offsets,
        const std::vector<float>       * logp_teacher,
        const llama_rlvr_step_cfg & cfg) {
    llama_rlvr_step_weights out;
    const size_t T = std::min({ logp_cur.size(), logp_old.size(), token_mask.size() });
    const size_t B = seq_offsets.size() >= 2 ? (seq_offsets.size() - 1) : 0;

    out.is_weights.assign(T, 0.0f);
    out.shaped_adv.assign(T, 0.0f);
    out.effective_adv.assign(T, 0.0f);
    out.seq_ratios.assign(B, 1.0f);

    if (T == 0 || B == 0) {
        return out;
    }

    const double e_lo    = std::isfinite(cfg.eps_low)         ? std::max(0.0, static_cast<double>(cfg.eps_low))         : 0.20;
    const double e_hi    = std::isfinite(cfg.eps_high)        ? std::max(0.0, static_cast<double>(cfg.eps_high))        : 0.28;
    const double r_lo    = std::max(1e-4, 1.0 - e_lo);
    const double r_hi    = std::max(r_lo, 1.0 + e_hi);
    const double lr_lim  = (std::isfinite(cfg.log_ratio_clamp) && cfg.log_ratio_clamp > 0.0f)
        ? std::min(20.0, static_cast<double>(cfg.log_ratio_clamp)) : 10.0;
    const double adv_lim = (std::isfinite(cfg.adv_clip) && cfg.adv_clip > 0.0f)
        ? static_cast<double>(cfg.adv_clip) : 0.0;

    const bool use_sdpo  = llama_rlvr_mode_uses_sdpo(cfg.mode);
    const bool use_gspo  = (cfg.mode == LLAMA_RLVR_V2_GSPO || cfg.mode == LLAMA_RLVR_V2_SDPO_GSPO);
    const bool use_cispo = (cfg.mode == LLAMA_RLVR_V2_CISPO || cfg.mode == LLAMA_RLVR_V2_SDPO_CISPO);

    double seq_ratio_sum  = 0.0;
    size_t active_seqs    = 0;
    size_t clipped_tokens = 0;
    size_t active_tokens  = 0;
    double sdpo_kl_sum    = 0.0;
    size_t sdpo_kl_cnt    = 0;
    double grad_sq_sum    = 0.0;

    for (size_t s = 0; s < B; ++s) {
        const size_t t0 = std::min(seq_offsets[s], T);
        const size_t t1 = std::min(seq_offsets[s + 1], T);
        if (t1 <= t0) {
            continue;
        }

        // Compute sequence-level geometric mean ratio over active finite tokens
        double sum_lr = 0.0;
        size_t seq_cnt = 0;
        for (size_t t = t0; t < t1; ++t) {
            if (!std::isfinite(token_mask[t]) || token_mask[t] <= 0.0f) {
                continue;
            }
            if (std::isfinite(logp_cur[t]) && std::isfinite(logp_old[t])) {
                const double d = static_cast<double>(logp_cur[t]) - static_cast<double>(logp_old[t]);
                sum_lr += std::max(-200.0, std::min(200.0, d));
                ++seq_cnt;
            }
        }
        if (seq_cnt == 0) {
            continue;
        }

        const double mean_lr = std::max(-lr_lim, std::min(lr_lim, sum_lr / static_cast<double>(seq_cnt)));
        const double seq_r   = std::exp(mean_lr);
        out.seq_ratios[s] = static_cast<float>(seq_r);
        seq_ratio_sum += seq_r;
        ++active_seqs;

        double s_adv = (s < scalar_seq_adv.size() && std::isfinite(scalar_seq_adv[s]))
            ? static_cast<double>(scalar_seq_adv[s]) : 0.0;
        if (adv_lim > 0.0) {
            s_adv = std::max(-adv_lim, std::min(adv_lim, s_adv));
        }

        const bool has_teacher_span = use_sdpo && logp_teacher != nullptr && logp_teacher->size() >= t1;
        std::vector<float> sdpo_advs;
        if (has_teacher_span) {
            float span_kl = 0.0f;
            sdpo_advs = llama_sdpo_shape_token_advantages(
                static_cast<float>(s_adv),
                logp_teacher->data() + t0,
                logp_cur.data() + t0,
                t1 - t0,
                cfg.sdpo_cfg,
                &span_kl);
            size_t span_finite = 0;
            for (size_t t = t0; t < t1; ++t) {
                if (std::isfinite(logp_cur[t]) && std::isfinite((*logp_teacher)[t])) {
                    ++span_finite;
                }
            }
            if (span_finite > 0 && std::isfinite(span_kl)) {
                sdpo_kl_sum += static_cast<double>(span_kl) * static_cast<double>(span_finite);
                sdpo_kl_cnt += span_finite;
            }
        }

        for (size_t t = t0; t < t1; ++t) {
            if (!std::isfinite(token_mask[t]) || token_mask[t] <= 0.0f) {
                continue;
            }
            if (!std::isfinite(logp_cur[t]) || !std::isfinite(logp_old[t])) {
                continue;
            }

            double adv_t = s_adv;
            if (has_teacher_span && std::isfinite((*logp_teacher)[t])) {
                adv_t = static_cast<double>(sdpo_advs[t - t0]);
            }

            double w_t = 1.0;
            bool is_clipped = false;

            if (use_gspo) {
                // Authentic GSPO sequence-level pessimistic PPO surrogate (aligned with llama_gspo_sequence_surrogate):
                // zeroes gradient (w_t = 0) when sequence ratio clips pessimistically, otherwise applies uniform seq_r.
                const bool pess_clip = (adv_t > 0.0 && seq_r > r_hi) || (adv_t < 0.0 && seq_r < r_lo);
                if (pess_clip) {
                    w_t        = 0.0;
                    is_clipped = true;
                } else {
                    w_t        = seq_r;
                    is_clipped = false;
                }
            } else if (use_cispo) {
                const auto cispo = llama_cispo_token_loss(
                    logp_cur[t], logp_old[t], static_cast<float>(adv_t),
                    static_cast<float>(e_lo), static_cast<float>(e_hi));
                w_t        = static_cast<double>(cispo.clipped_weight);
                is_clipped = cispo.clipped;
            } else {
                // DAPO / SDPO / TTRL token-level PPO clip-higher surrogate
                const double d   = std::max(-lr_lim, std::min(lr_lim,
                                    static_cast<double>(logp_cur[t]) - static_cast<double>(logp_old[t])));
                const double r_t = std::exp(d);
                const bool pess_clip = (adv_t > 0.0 && r_t > r_hi) || (adv_t < 0.0 && r_t < r_lo);
                if (pess_clip) {
                    w_t        = 0.0;
                    is_clipped = true;
                } else {
                    w_t        = r_t;
                    is_clipped = false;
                }
            }

            const double eff = w_t * adv_t;
            out.is_weights[t]    = static_cast<float>(w_t);
            out.shaped_adv[t]    = static_cast<float>(adv_t);
            out.effective_adv[t] = static_cast<float>(eff);

            const double g = eff * static_cast<double>(token_mask[t]);
            grad_sq_sum += g * g;
            if (is_clipped) {
                ++clipped_tokens;
            }
            ++active_tokens;
        }
    }

    out.telemetry.active_tokens = active_tokens;
    out.telemetry.mean_seq_ratio = active_seqs > 0
        ? static_cast<float>(seq_ratio_sum / static_cast<double>(active_seqs)) : 1.0f;
    out.telemetry.clip_frac = active_tokens > 0
        ? static_cast<float>(static_cast<double>(clipped_tokens) / static_cast<double>(active_tokens)) : 0.0f;
    out.telemetry.mean_sdpo_kl = sdpo_kl_cnt > 0
        ? static_cast<float>(sdpo_kl_sum / static_cast<double>(sdpo_kl_cnt)) : 0.0f;
    out.telemetry.effective_grad_norm = active_tokens > 0
        ? static_cast<float>(std::sqrt(grad_sq_sum) / static_cast<double>(active_tokens)) : 0.0f;

    return out;
}

llama_rlvr_group_filter_result llama_rlvr_filter_group(
        const std::vector<llama_rlvr_group_item> & items,
        const llama_rlvr_group_filter_cfg        & cfg) {
    llama_rlvr_group_filter_result res;
    const size_t G = items.size();
    res.keep.assign(G, false);
    res.sdpo_only.assign(G, false);
    res.advantage.assign(G, 0.0f);
    if (G == 0) {
        return res;
    }

    const bool   use_sdpo = llama_rlvr_mode_uses_sdpo(cfg.mode);
    const double adv_lim  = (std::isfinite(cfg.adv_clip) && cfg.adv_clip > 0.0f)
        ? static_cast<double>(cfg.adv_clip) : 2.5;
    const float  all_pass_adv = std::isfinite(cfg.keep_all_pass_adv) ? cfg.keep_all_pass_adv : 0.0f;

    bool group_has_feedback = false;
    size_t n_elig = 0;
    size_t n_elig_pass = 0;
    double elig_mean = 0.0;
    for (size_t g = 0; g < G; ++g) {
        if (items[g].passed) {
            ++res.n_pass;
        }
        if (!items[g].passed && items[g].has_feedback) {
            group_has_feedback = true;
        }
        const double r = std::isfinite(items[g].reward) ? static_cast<double>(items[g].reward) : 0.0;
        res.mean_reward += r;
        const bool is_overlong = cfg.mask_overlong && items[g].truncated;
        if (!is_overlong) {
            ++n_elig;
            if (items[g].passed) {
                ++n_elig_pass;
            }
            elig_mean += r;
        }
    }
    res.mean_reward /= static_cast<double>(G);

    double elig_std = 0.0;
    if (n_elig > 0) {
        elig_mean /= static_cast<double>(n_elig);
        double var_r = 0.0;
        for (size_t g = 0; g < G; ++g) {
            const bool is_overlong = cfg.mask_overlong && items[g].truncated;
            if (is_overlong) {
                continue;
            }
            const double r = std::isfinite(items[g].reward) ? static_cast<double>(items[g].reward) : 0.0;
            const double d = r - elig_mean;
            var_r += d * d;
        }
        elig_std = std::sqrt(var_r / static_cast<double>(n_elig));
    }
    res.std_reward = elig_std;

    for (size_t g = 0; g < G; ++g) {
        const auto & it = items[g];
        const bool is_overlong = cfg.mask_overlong && it.truncated;
        const bool can_sdpo    = use_sdpo && !it.passed && it.has_feedback;

        if (res.n_pass == G && cfg.hard_only) {
            res.skipped_trivial_all_pass = true;
        } else if (is_overlong) {
            // Mask overlong rollouts from scalar PG noise, but in SDPO modes still learn dense
            // per-token teacher KL from real verifier feedback on failing rollouts.
            if (can_sdpo) {
                res.keep[g]      = true;
                res.sdpo_only[g] = true;
                res.advantage[g] = 0.0f;
            }
        } else if (n_elig > 0 && n_elig_pass == n_elig) {
            if (all_pass_adv > 0.0f) {
                res.keep[g]      = true;
                res.advantage[g] = all_pass_adv;
            }
        } else if (elig_std < 1e-4) {
            // Zero-variance non-all-pass eligible group:
            // Pure DAPO/GSPO/CISPO skips it (prevents uncentered positive drift when masked
            // overlong failures differ from identical non-overlong failures), whereas SDPO modes
            // keep failing rollouts carrying verifier feedback with scalar advantage = 0.0f.
            if (use_sdpo && group_has_feedback && it.has_feedback) {
                res.keep[g]      = true;
                res.sdpo_only[g] = true;
                res.advantage[g] = 0.0f;
            }
        } else {
            const double r = std::isfinite(it.reward) ? static_cast<double>(it.reward) : 0.0;
            const double a = (r - elig_mean) / std::max(elig_std, 1e-4);
            res.advantage[g] = static_cast<float>(std::max(-adv_lim, std::min(adv_lim, a)));
            res.keep[g]      = true;
        }

        if (res.keep[g]) {
            ++res.n_kept;
            if (can_sdpo) {
                ++res.n_sdpo_kept;
            }
        }
    }

    // Hard informative group: non-trivial (pass_rate < 1.0) AND has kept traces
    // (either mixed 0 < pass < G, partial-test variance, or 0%-pass SDPO traceback traces).
    res.is_hard_informative = (res.n_pass < G) && (res.n_kept > 0);
    return res;
}

size_t llama_rlvr_apply_pass_conciseness(
        std::vector<float>      & rewards,
        const std::vector<bool> & passed_flags,
        const std::vector<int>  & gen_token_counts,
        float                     weight) {
    const size_t G = rewards.size();
    if (G < 2 || passed_flags.size() != G || gen_token_counts.size() != G ||
        !std::isfinite(weight) || weight <= 0.0f) {
        return 0;
    }

    size_t n_pass  = 0;
    int    min_len = std::numeric_limits<int>::max();
    int    max_len = std::numeric_limits<int>::min();
    for (size_t i = 0; i < G; ++i) {
        if (!passed_flags[i]) {
            continue;
        }
        const int len = std::max(0, gen_token_counts[i]);
        if (len < min_len) min_len = len;
        if (len > max_len) max_len = len;
        ++n_pass;
    }

    if (n_pass < 2 || max_len <= min_len) {
        return 0;
    }

    const float denom = static_cast<float>(std::max(1, max_len - min_len));
    size_t adjusted = 0;
    for (size_t i = 0; i < G; ++i) {
        if (!passed_flags[i]) {
            continue;
        }
        const int   len      = std::max(0, gen_token_counts[i]);
        const float len_norm = static_cast<float>(max_len - len) / denom; // 1.0 for shortest, 0.0 for longest
        const float base_r   = std::isfinite(rewards[i]) ? rewards[i] : 1.0f;
        const float shaped   = base_r + weight * (len_norm - 0.5f);
        // Strictly clamp every passing rollout >= 0.75 so a pass ALWAYS dominates partial/failing rollouts.
        rewards[i] = std::max(0.75f, shaped);
        ++adjusted;
    }
    return adjusted;
}

// ----------------------------------------------------------------------------
// 5. TTRL Unsupervised Majority-Vote Consensus Engine
// ----------------------------------------------------------------------------

std::string llama_ttrl_extract_canonical_answer(const std::string & completion) {
    if (completion.empty()) {
        return "";
    }
    const std::string visible = strip_reasoning_and_stops(completion);
    if (visible.empty()) {
        return "";
    }

    // 1. \boxed{...}
    std::string ans = extract_last_boxed_balanced(visible);
    if (ans.empty()) {
        ans = extract_last_boxed_balanced(completion);
    }
    if (!ans.empty()) {
        return normalize_answer_text(ans);
    }

    // 2. GSM8K-style "#### <answer>"
    const size_t hash_pos = visible.rfind("####");
    if (hash_pos != std::string::npos) {
        std::string rest = visible.substr(hash_pos + 4);
        const size_t nl = rest.find('\n');
        if (nl != std::string::npos) {
            rest.resize(nl);
        }
        ans = normalize_answer_text(rest);
        if (!ans.empty()) {
            return ans;
        }
    }

    // 3. Last fenced code / stdout block
    const std::string fenced = extract_last_fenced_block(visible);
    if (!fenced.empty()) {
        return normalize_answer_text(fenced);
    }

    // 4. Final non-empty line
    size_t end = visible.size();
    while (end > 0) {
        size_t nl = visible.rfind('\n', end - 1);
        size_t start = (nl == std::string::npos) ? 0 : (nl + 1);
        std::string line = trim_ws(visible.substr(start, end - start));
        if (!line.empty()) {
            return normalize_answer_text(line);
        }
        if (nl == std::string::npos) {
            break;
        }
        end = nl;
    }

    return "";
}

llama_ttrl_group_result llama_ttrl_score_group(
        const std::vector<std::string> & completions,
        const llama_ttrl_cfg      & cfg) {
    llama_ttrl_group_result res;
    const size_t G = completions.size();
    res.extracted_answers.resize(G);
    res.rewards.assign(G, 0.0f);
    res.advantages.assign(G, 0.0f);

    if (G == 0) {
        return res;
    }

    std::map<std::string, size_t> counts;
    size_t empty_count = 0;
    for (size_t i = 0; i < G; ++i) {
        res.extracted_answers[i] = llama_ttrl_extract_canonical_answer(completions[i]);
        if (res.extracted_answers[i].empty()) {
            ++empty_count;
        } else {
            counts[res.extracted_answers[i]] += 1;
        }
    }

    // Find majority consensus answer and check for ties
    size_t      best_count = 0;
    size_t      n_at_best  = 0;
    std::string best_ans;
    for (const auto & kv : counts) {
        if (kv.second > best_count) {
            best_count = kv.second;
            best_ans   = kv.first;
            n_at_best  = 1;
        } else if (kv.second == best_count) {
            ++n_at_best;
        }
    }

    res.mode_count      = best_count;
    res.consensus_ratio = static_cast<float>(static_cast<double>(best_count) / static_cast<double>(G));
    res.has_tie         = (best_count > 0 && n_at_best > 1);

    // Shannon entropy over vote distribution (each empty answer treated as distinct miss)
    double ent = 0.0;
    const double inv_g = 1.0 / static_cast<double>(G);
    for (const auto & kv : counts) {
        const double p = static_cast<double>(kv.second) * inv_g;
        if (p > 0.0) {
            ent -= p * std::log(p);
        }
    }
    if (empty_count > 0) {
        const double p_single = inv_g;
        ent -= static_cast<double>(empty_count) * p_single * std::log(p_single);
    }
    res.entropy = static_cast<float>(std::max(0.0, ent));

    if (G >= 2) {
        const double max_ent   = std::log(static_cast<double>(G));
        const double norm_cert = (max_ent > 1e-12) ? std::max(0.0, std::min(1.0, 1.0 - ent / max_ent)) : 0.0;
        res.confidence = static_cast<float>(static_cast<double>(res.consensus_ratio) * norm_cert);
    } else {
        res.confidence = 0.0f;
    }

    const float min_cons = std::isfinite(cfg.min_consensus) ? std::max(0.0f, std::min(1.0f, cfg.min_consensus)) : 0.4f;
    const bool rejected =
        (G < 2) ||
        best_ans.empty() ||
        (cfg.reject_ties && res.has_tie) ||
        (res.consensus_ratio < min_cons);

    if (rejected) {
        res.accepted = false;
        res.consensus_answer.clear();
        return res;
    }

    res.accepted         = true;
    res.consensus_answer = best_ans;

    double mean_r = 0.0;
    for (size_t i = 0; i < G; ++i) {
        res.rewards[i] = (res.extracted_answers[i] == best_ans) ? 1.0f : 0.0f;
        mean_r += static_cast<double>(res.rewards[i]);
    }
    mean_r *= inv_g;

    double var_r = 0.0;
    for (size_t i = 0; i < G; ++i) {
        const double d = static_cast<double>(res.rewards[i]) - mean_r;
        var_r += d * d;
    }
    const double std_r   = std::sqrt(var_r * inv_g);
    const double eps     = (std::isfinite(cfg.adv_eps) && cfg.adv_eps > 0.0f) ? static_cast<double>(cfg.adv_eps) : 1e-6;
    const double adv_lim = (std::isfinite(cfg.adv_clip) && cfg.adv_clip > 0.0f) ? static_cast<double>(cfg.adv_clip) : 0.0;

    if (std_r <= eps) {
        // Unanimous consensus: zero-mean advantages remain 0.0f
        return res;
    }

    double max_abs = 0.0;
    std::vector<double> adv_d(G, 0.0);
    for (size_t i = 0; i < G; ++i) {
        adv_d[i] = (static_cast<double>(res.rewards[i]) - mean_r) / std_r;
        const double a = std::fabs(adv_d[i]);
        if (a > max_abs) {
            max_abs = a;
        }
    }

    // Uniform rescaling preserves BOTH exact zero-mean and |adv_i| <= adv_clip
    const double scale = (adv_lim > 0.0 && max_abs > adv_lim) ? (adv_lim / max_abs) : 1.0;
    for (size_t i = 0; i < G; ++i) {
        res.advantages[i] = static_cast<float>(adv_d[i] * scale);
    }
    return res;
}
