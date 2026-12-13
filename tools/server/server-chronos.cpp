#include "server-chronos.h"
#include "server-common.h"
#include "common.h"
#include "log.h"

#include "llama-chronos.h"
#include "llama-chronos-categorical.h"

#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>
#include <string>
#include <algorithm>
#include <unordered_map>
#include <unordered_set>

// ─────────────────────────────────────────────────────────────────────────────
// Helpers
// ─────────────────────────────────────────────────────────────────────────────

// RAII guard: sets is_forecasting=true on construction, resets to false on
// destruction (even if llama_chronos_forecast throws).
struct ForecastingGuard {
    std::atomic<bool> & flag;
    explicit ForecastingGuard(std::atomic<bool> & f) : flag(f) { flag.store(true); }
    ~ForecastingGuard() { flag.store(false); }
    // Non-copyable, non-movable
    ForecastingGuard(const ForecastingGuard &)            = delete;
    ForecastingGuard & operator=(const ForecastingGuard &) = delete;
};

// Parse role string → chronos_role enum.  Returns -1 on unrecognised.
static int parse_role(const std::string & s) {
    if (s == "target")                                  { return CHRONOS_ROLE_TARGET; }
    if (s == "past_covariate" || s == "past")           { return CHRONOS_ROLE_PAST_COVARIATE; }
    if (s == "future_covariate" ||
        s == "known_covariate"  || s == "future")       { return CHRONOS_ROLE_FUTURE_COVARIATE; }
    return -1;
}

// Canonical role name for user-facing error messages (round-4: don't mislabel
// every role as "target").
static const char * role_name(int role) {
    switch (role) {
        case CHRONOS_ROLE_TARGET:           return "target";
        case CHRONOS_ROLE_PAST_COVARIATE:   return "past_covariate";
        case CHRONOS_ROLE_FUTURE_COVARIATE: return "future_covariate";
        default:                            return "series";
    }
}

// ── robust_scaling (opt-in) winsorization helpers ───────────────────────────
// Linear-interpolated percentile of a *sorted* vector (numpy 'linear' method).
static float chronos_sorted_percentile(const std::vector<float> & s, double p) {
    if (s.empty())      { return std::numeric_limits<float>::quiet_NaN(); }
    if (s.size() == 1)  { return s[0]; }
    const double pos  = p * (double)(s.size() - 1);
    const size_t i    = (size_t)std::floor(pos);
    if (i + 1 >= s.size()) { return s.back(); }
    const double frac = pos - (double)i;
    return (float)((1.0 - frac) * (double)s[i] + frac * (double)s[i + 1]);
}

// Compute robust winsorization bounds [lo, hi] from the finite values of v.
//   median ± K·(1.4826·MAD)  with K=5 (std-equivalent 5-sigma clamp).
//   If MAD==0 (≥50% identical values) fall back to an IQR-based bound, and if
//   the IQR is also 0 (very flat / halted series) to a tight absolute band
//   around the median.  A naive [p1, p99] fallback is NOT robust: on a flat
//   series with a lone spike, p99 interpolates TOWARD the outlier so the clamp
//   fails to contain it (round-5 HIGH).
//
// Round-7 outlier-ISOLATION gate (applies to every bounds path — MAD>0
// five-sigma, IQR fallback, and the tight absolute band): after computing
// [lo, hi], count the finite observed values strictly outside the band.  If
// more than max(1, 5% of the finite observations) are out-of-band, they are
// SIGNAL (a regime shift, event dummies, a sparse covariate), not isolated
// bad ticks — winsorization is skipped for the series entirely (returns
// false, so neither the values nor the future observations are clamped).
// The flag's contract is taming ISOLATED outliers only.  Residual honesty:
// a very fresh regime shift occupying ≤5% of the window is indistinguishable
// from an isolated outlier and is still clamped; conversely multiple bad
// ticks exceeding 5% of the window will NOT be tamed.
//
// Returns false if there are no finite values (nothing to clamp) or the
// isolation gate decides the out-of-band points are signal.
static bool chronos_winsor_bounds(const std::vector<float> & v, float & lo, float & hi) {
    std::vector<float> f;
    f.reserve(v.size());
    for (float x : v) { if (std::isfinite(x)) { f.push_back(x); } }
    if (f.empty()) { return false; }
    std::sort(f.begin(), f.end());
    const float median = chronos_sorted_percentile(f, 0.5);

    std::vector<float> dev;
    dev.reserve(f.size());
    for (float x : f) { dev.push_back(std::fabs(x - median)); }
    std::sort(dev.begin(), dev.end());
    const float mad = chronos_sorted_percentile(dev, 0.5);

    if (mad > 0.0f) {
        const float sigma = 1.4826f * mad;   // MAD≈σ for normal data
        const float k     = 5.0f;
        lo = median - k * sigma;
        hi = median + k * sigma;
    } else {
        // MAD==0 (≥50% identical values). Derive a genuinely robust bound that a
        // single outlier cannot drag: use the inter-quartile range. If IQR is
        // also 0 (very flat / halted series) fall back to a tight absolute band
        // around the median, so a lone far spike collapses to the flat level.
        const float q25 = chronos_sorted_percentile(f, 0.25);
        const float q75 = chronos_sorted_percentile(f, 0.75);
        const float iqr = q75 - q25;
        if (iqr > 0.0f) {
            const float k = 3.0f;
            lo = q25 - k * iqr;
            hi = q75 + k * iqr;
        } else {
            // Nonzero absolute-deviation floor: max(ε, |median|·1%).
            const float band = std::max(1e-6f, std::fabs(median) * 0.01f);
            lo = median - band;
            hi = median + band;
        }
    }

    // Round-7 isolation gate (see the function comment): out-of-band points
    // beyond max(1, 5% of finite observations) are signal, not outliers.
    size_t n_out = 0;
    for (float x : f) {
        if (x < lo || x > hi) { n_out++; }
    }
    const size_t max_isolated = std::max((size_t)1, (size_t)(0.05 * (double)f.size()));
    if (n_out > max_isolated) {
        return false;  // skip winsorization entirely for this series
    }
    return true;
}

// Clamp each finite value of v into [lo, hi]; leave NaN/inf (missing) untouched.
static void chronos_winsor_apply(std::vector<float> & v, float lo, float hi) {
    for (float & x : v) {
        if (std::isfinite(x)) {
            if      (x < lo) { x = lo; }
            else if (x > hi) { x = hi; }
        }
    }
}

// Emit a float as JSON (non-finite → null), e.g. for building nlohmann JSON values
static nlohmann::ordered_json float_to_json(float v) {
    if (!std::isfinite(v)) {
        return nullptr;  // JSON null
    }
    return v;
}

// ─────────────────────────────────────────────────────────────────────────────
// server_chronos_routes implementation
// ─────────────────────────────────────────────────────────────────────────────

server_chronos_routes::server_chronos_routes(chronos_model_pool & pool)
    : pool_(pool)
{
    // Pool is constructed and owned by server.cpp (shared with collections_routes).
    // All four handlers below operate on the pool identically to prior behaviour;
    // no functional change — purely a lifetime/ownership refactor (Task 5).
    // T6 will add per-collection dispatch.

    // ── POST /v1/forecast ───────────────────────────────────────────────────
    //
    // Request JSON:
    //   { "horizon": <int, required, 1..1024>,
    //     "context_length": <int, optional, default 2048>,
    //     "cross_learning": <bool, optional, default false>,
    //     "group_id": <int, optional top-level default group>,
    //     "quantile_levels": <float[], optional; omit => native 21>,
    //     "series": [{ "id": <str, required>,
    //                  "role": "target"|"past_covariate"|"future_covariate"
    //                          (aliases: "past"=past_covariate, "future"/"known_covariate"=future_covariate),
    //                  "dtype": "numeric"|"categorical" (default "numeric"),
    //                  "values": [...], "future": [...] (future_covariate only),
    //                  "group_id": <int, optional per-series> }] }
    //
    this->post_forecast = [this](const server_http_req & req) -> server_http_res_ptr {
        // ── 0. Model availability ──
        if (!pool_.base_is_ready()) {
            return make_error("No Chronos-2 model loaded. Use POST /v1/chronos/models/load or "
                              "start with --chronos-model.", 503);
        }

        // Belt: catch any nlohmann type_error that slips past inline guards → 400.
        try {

        // ── 1. Parse JSON ──
        // Bound the parse before building a DOM: reject an over-large raw body up front
        // so a giant payload can't amplify into a multi-GB nlohmann DOM. (The largest
        // legitimate request — CHRONOS_MAX_TOTAL_CELLS≈200k numbers — is a few MiB.)
        // NOTE: req.body is already buffered by the HTTP layer; a true raw-body memory
        // bound would need an HTTP-level payload limit, which is a server-wide concern.
        static constexpr size_t CHRONOS_MAX_BODY_BYTES = 32u * 1024u * 1024u;  // 32 MiB
        if (req.body.size() > CHRONOS_MAX_BODY_BYTES) {
            return make_error("request body too large (max 32 MiB)", 400);
        }
        json body;
        try {
            body = json::parse(req.body);
        } catch (const std::exception & e) {
            return make_error(std::string("Invalid JSON: ") + e.what(), 400);
        }

        // ── 1b. collection routing (T6) ──
        // Optional string field.  Absent or "" → base model (unchanged behaviour).
        // Non-empty → validated against the DB; unknown collection → 404.
        if (body.contains("collection") &&
                !body["collection"].is_null() &&
                !body["collection"].is_string()) {
            return make_error("'collection' must be a string", 400);
        }
        const std::string collection_id = json_value(body, "collection", std::string(""));

        // ── 2. horizon ──
        if (!body.contains("horizon") || body["horizon"].is_null()) {
            return make_error("'horizon' is required", 400);
        }
        if (!body["horizon"].is_number_integer()) {
            return make_error("'horizon' must be an integer", 400);
        }
        const int horizon = body["horizon"].get<int>();
        if (horizon < 1 || horizon > 1024) {
            return make_error("'horizon' must be in [1, 1024]; "
                              "long-horizon autoregressive unrolling is deferred (Phase 8)", 400);
        }

        // ── 3. series ──
        if (!body.contains("series") || !body["series"].is_array() || body["series"].empty()) {
            return make_error("'series' must be a non-empty array", 400);
        }
        const auto & jseries = body["series"];

        // ── 3b. Resource caps (server-side DoS bound; same MAX_SERIES / MAX_TOTAL_CELLS
        //        values as the webui constants/forecast.ts client validator). A direct
        //        API caller must not be able to submit unbounded series/cells. NOTE: this
        //        counts BOTH values and future cells, so it is slightly STRICTER than the
        //        client (which counts only values[]) — a future-heavy payload the client
        //        accepts may be 400'd here; that is intentional (the engine processes both). ──
        static constexpr size_t CHRONOS_MAX_SERIES      = 64;
        static constexpr size_t CHRONOS_MAX_TOTAL_CELLS = 200000;
        if (jseries.size() > CHRONOS_MAX_SERIES) {
            return make_error("too many series (max " + std::to_string(CHRONOS_MAX_SERIES) + ")", 400);
        }
        size_t total_cells = 0;
        for (const auto & js : jseries) {
            if (js.contains("values") && js["values"].is_array())  { total_cells += js["values"].size(); }
            if (js.contains("future") && js["future"].is_array())  { total_cells += js["future"].size(); }
            if (total_cells > CHRONOS_MAX_TOTAL_CELLS) {
                return make_error("request too large: total series cells exceed " +
                                  std::to_string(CHRONOS_MAX_TOTAL_CELLS), 400);
            }
        }

        // ── 4. Optional top-level fields ──
        // context_length must be an integer when present (not a string or float)
        if (body.contains("context_length") && !body["context_length"].is_null() &&
                !body["context_length"].is_number_integer()) {
            return make_error("'context_length' must be an integer", 400);
        }
        const int     context_length  = json_value(body, "context_length", 2048);
        if (context_length < 1 || context_length > 8192) {
            return make_error("'context_length' must be in [1, 8192]", 400);
        }
        const bool    cross_learning  = json_value(body, "cross_learning",  false);
        const int     default_gid     = json_value(body, "group_id",       -1);   // -1 = not set

        // ── 4b. Opt-in forecast robustness flags (default OFF) ──
        // Both are SERVER-LAYER pre/post-processing; when OFF the forecast is
        // byte-identical to today (the reference-parity gate stays green).
        // json_value silently ignores wrong types, so validate booleans explicitly
        // (400 if present-but-not-bool, mirroring the other typed guards).
        if (body.contains("robust_scaling") && !body["robust_scaling"].is_null() &&
                !body["robust_scaling"].is_boolean()) {
            return make_error("'robust_scaling' must be a boolean", 400);
        }
        if (body.contains("non_negative") && !body["non_negative"].is_null() &&
                !body["non_negative"].is_boolean()) {
            return make_error("'non_negative' must be a boolean", 400);
        }
        const bool    robust_scaling  = json_value(body, "robust_scaling",  false);
        const bool    non_negative    = json_value(body, "non_negative",    false);

        // ── 5. Parse quantile_levels ──
        // Omitting the field OR passing [] both map to "native 21" behaviour.
        // The engine always returns all 21 native quantiles; the server then
        // performs host-side interpolation when custom levels are requested.
        // An empty array [] is treated as "native 21" (same as omitting the field).
        std::vector<float> req_quantile_levels;
        bool               custom_quantiles = false;
        if (body.contains("quantile_levels") && !body["quantile_levels"].is_null()) {
            if (!body["quantile_levels"].is_array()) {
                return make_error("'quantile_levels' must be a float array", 400);
            }
            for (const auto & qj : body["quantile_levels"]) {
                if (!qj.is_number()) {
                    return make_error("'quantile_levels' entries must be numbers", 400);
                }
                const float ql = qj.get<float>();
                if (ql < 0.0f || ql > 1.0f) {
                    return make_error("'quantile_levels' entries must be in [0, 1]", 400);
                }
                req_quantile_levels.push_back(ql);
            }
            // [] (empty array) → treat as native 21 (custom_quantiles stays false)
            custom_quantiles = !req_quantile_levels.empty();

            // Round-7: bound the level COUNT (response-amplification guard).
            // 4000 levels × horizon 1024 forced a 78MB response; nothing
            // legitimate needs more than 128 distinct levels.
            static constexpr size_t CHRONOS_MAX_QUANTILE_LEVELS = 128;
            if (req_quantile_levels.size() > CHRONOS_MAX_QUANTILE_LEVELS) {
                return make_error("'quantile_levels' supports at most " +
                                  std::to_string(CHRONOS_MAX_QUANTILE_LEVELS) + " levels", 400);
            }

            // Fix 4: reject near-duplicate levels that collapse to the same %.4g
            // response key (e.g. 0.5, 0.50001, 0.50002 all format as "0.5").
            if (custom_quantiles) {
                std::unordered_set<std::string> ql_seen_keys;
                for (float ql : req_quantile_levels) {
                    char key_buf[16];
                    snprintf(key_buf, sizeof(key_buf), "%.4g", (double)ql);
                    if (!ql_seen_keys.insert(key_buf).second) {
                        return make_error(
                            std::string("duplicate/near-duplicate quantile level: "
                                        "multiple entries format to the same response key '") +
                            key_buf +
                            "' (the response uses %.4g notation for quantile keys); "
                            "use distinct levels separated by at least 5e-5", 400);
                    }
                }
            }
        }

        // ── 6. Parse per-series data into arena storage ──
        // We keep all backing buffers alive until after llama_chronos_forecast.

        // String id storage
        std::vector<std::string>       id_storage;
        id_storage.reserve(jseries.size());

        // Numeric float buffers (values + future)
        std::vector<std::vector<float>> past_storage;
        std::vector<std::vector<float>> future_storage;
        past_storage.reserve(jseries.size());
        future_storage.reserve(jseries.size());

        // Categorical: raw string pointer arrays (into json string values)
        //   We store the extracted string values persistently so we can take c_str() pointers.
        struct cat_strings {
            std::vector<std::string>        past_strs;    // strings for past values (empty = null)
            std::vector<bool>               past_null;    // true => NULL pointer
            std::vector<std::string>        future_strs;
            std::vector<bool>               future_null;
            std::vector<const char *>       past_ptrs;   // pointers into past_strs
            std::vector<const char *>       future_ptrs; // pointers into future_strs
        };
        std::vector<cat_strings>      cat_storage;
        cat_storage.reserve(jseries.size());

        std::vector<chronos_series>    series_vec;
        series_vec.reserve(jseries.size());

        std::vector<int32_t>           gids;
        gids.reserve(jseries.size());

        // Count targets; validate roles in this first pass so that an unknown
        // role returns "Unknown role" BEFORE the "must contain at least one
        // target" fallback (Fix 5 — role-validation ordering).
        int n_targets = 0;
        for (const auto & js : jseries) {
            const std::string role_str = json_value(js, "role", std::string("target"));
            const int role_pre = parse_role(role_str);
            if (role_pre < 0) {
                // Emit the accurate "Unknown role" error before the target-count check.
                const std::string sid = js.contains("id") && js["id"].is_string()
                                        ? js["id"].get<std::string>() : "?";
                return make_error(std::string("Unknown role '") + role_str +
                                  "' for series '" + sid +
                                  "'; expected target, past_covariate, or future_covariate "
                                  "(aliases: past, future, known_covariate)", 400);
            }
            if (role_pre == CHRONOS_ROLE_TARGET) { ++n_targets; }
        }
        if (n_targets == 0) {
            return make_error("'series' must contain at least one 'target' series", 400);
        }

        // Round-7: bound total OUTPUT cells (response-amplification guard).
        // Each input cap can be individually satisfied while the PRODUCT
        // n_target_series × n_quantile_levels × horizon still amplifies into a
        // giant response. Native-21 requests at the series/horizon maxima
        // (64 × 21 × 1024 = 1,376,256 cells) stay under the cap by design.
        {
            static constexpr size_t CHRONOS_MAX_OUTPUT_CELLS = 2000000;
            const size_t n_levels_out = custom_quantiles ? req_quantile_levels.size()
                                                         : (size_t)CHRONOS_MAX_QUANTILES;  // native 21
            const size_t total_out_cells = (size_t)n_targets * n_levels_out * (size_t)horizon;
            if (total_out_cells > CHRONOS_MAX_OUTPUT_CELLS) {
                return make_error("forecast output too large: " + std::to_string(n_targets) +
                                  " target series x " + std::to_string(n_levels_out) +
                                  " quantile levels x horizon " + std::to_string(horizon) +
                                  " = " + std::to_string(total_out_cells) +
                                  " output cells exceeds the cap of " +
                                  std::to_string(CHRONOS_MAX_OUTPUT_CELLS) +
                                  "; reduce quantile_levels, horizon, or the number of target series",
                                  400);
            }
        }

        // We need the single target's float values for target encoding (n_targets==1 case).
        // Collect them first if applicable.
        std::vector<float> single_target_values;  // populated below if n_targets==1
        if (n_targets == 1) {
            for (const auto & js : jseries) {
                const std::string role_str = json_value(js, "role", std::string("target"));
                if (parse_role(role_str) != CHRONOS_ROLE_TARGET) { continue; }
                if (!js.contains("values") || !js["values"].is_array()) { continue; }
                // dtype-aware: a categorical target carries string values, not
                // numbers. The numeric pre-pass below is only meaningful for a
                // numeric target (its floats seed target-encoding of covariates).
                // Skip it for a categorical target so it is handled consistently
                // with the multi-target case (which never runs this pre-pass) —
                // the per-series categorical branch encodes it via ordinal codes
                // and use_target_encode stays false (single_target_values empty).
                const std::string dtype = json_value(js, "dtype", std::string("numeric"));
                if (dtype == "categorical") { break; }
                for (const auto & v : js["values"]) {
                    if (!v.is_null() && !v.is_number()) {
                        return make_error("Target series 'values' entries must be numbers or null", 400);
                    }
                    single_target_values.push_back(v.is_null() ? std::numeric_limits<float>::quiet_NaN()
                                                                : v.get<float>());
                }
                break;
            }
        }

        // Collect per-series lengths for equal-length validation
        std::vector<size_t>   series_n_values;
        series_n_values.reserve(jseries.size());

        for (size_t b = 0; b < jseries.size(); ++b) {
            const auto & js = jseries[b];

            // role
            const std::string role_str = json_value(js, "role", std::string("target"));
            const int role = parse_role(role_str);
            if (role < 0) {
                return make_error(std::string("Unknown role '") + role_str +
                                  "'; expected target, past_covariate, or future_covariate "
                                  "(aliases: past, future, known_covariate)", 400);
            }

            // id
            if (!js.contains("id") || !js["id"].is_string()) {
                return make_error("Each series must have a string 'id'", 400);
            }
            id_storage.push_back(js["id"].get<std::string>());

            // values
            if (!js.contains("values") || !js["values"].is_array() || js["values"].empty()) {
                return make_error(std::string("Series '") + id_storage.back() +
                                  "': 'values' must be a non-empty array", 400);
            }
            const auto & jvalues = js["values"];
            series_n_values.push_back(jvalues.size());

            // future (optional)
            bool has_future = js.contains("future") && js["future"].is_array() && !js["future"].empty();
            if (has_future && role != CHRONOS_ROLE_FUTURE_COVARIATE) {
                return make_error(std::string("Series '") + id_storage.back() +
                                  "': 'future' is only valid for role 'future_covariate'", 400);
            }

            // dtype
            const std::string dtype = json_value(js, "dtype", std::string("numeric"));
            if (dtype != "numeric" && dtype != "categorical") {
                return make_error(std::string("Series '") + id_storage.back() +
                                  "': unknown dtype '" + dtype +
                                  "'; expected 'numeric' or 'categorical'", 400);
            }
            const bool is_categorical = (dtype == "categorical");

            if (is_categorical) {
                // ── Categorical path: collect raw strings, derive codes, encode ──
                cat_strings cs;
                cs.past_strs.reserve(jvalues.size());
                cs.past_null.reserve(jvalues.size());
                for (const auto & v : jvalues) {
                    if (v.is_null()) {
                        cs.past_strs.emplace_back("");
                        cs.past_null.push_back(true);
                    } else {
                        std::string sv = v.is_string() ? v.get<std::string>()
                                                       : v.dump();  // stringify non-strings
                        cs.past_strs.push_back(std::move(sv));
                        cs.past_null.push_back(false);
                    }
                }
                // Build pointer array (NULL for missing)
                cs.past_ptrs.resize(cs.past_strs.size());
                for (size_t i = 0; i < cs.past_strs.size(); ++i) {
                    cs.past_ptrs[i] = cs.past_null[i] ? nullptr : cs.past_strs[i].c_str();
                }

                // Round-4: reject a categorical TARGET whose every value is
                // null/absent — it has no observed category, so the engine can
                // produce no meaningful forecast (mirrors the numeric all-null
                // guard, which lived only in the numeric branch).
                if (role == CHRONOS_ROLE_TARGET) {
                    bool any_observed = false;
                    for (bool is_null : cs.past_null) { if (!is_null) { any_observed = true; break; } }
                    if (!any_observed) {
                        return make_error(std::string("target series '") + id_storage.back() +
                                          "' contains no observed values (all null/NaN); "
                                          "at least one finite value is required for forecasting",
                                          400);
                    }
                }

                // future strings (NaN-pad/crop to horizon)
                if (has_future) {
                    const auto & jfut = js["future"];
                    const int    fut_len = (int)jfut.size();
                    // Warn if length != horizon (we accept anyway — engine pads/crops)
                    if (fut_len != horizon) {
                        LOG_WRN("%s: series '%s' future length %d != horizon %d; engine will pad/crop\n",
                                __func__, id_storage.back().c_str(), fut_len, horizon);
                    }
                    cs.future_strs.reserve(jfut.size());
                    cs.future_null.reserve(jfut.size());
                    for (const auto & v : jfut) {
                        if (v.is_null()) {
                            cs.future_strs.emplace_back("");
                            cs.future_null.push_back(true);
                        } else {
                            cs.future_strs.push_back(v.is_string() ? v.get<std::string>()
                                                                    : v.dump());
                            cs.future_null.push_back(false);
                        }
                    }
                    cs.future_ptrs.resize(cs.future_strs.size());
                    for (size_t i = 0; i < cs.future_strs.size(); ++i) {
                        cs.future_ptrs[i] = cs.future_null[i] ? nullptr : cs.future_strs[i].c_str();
                    }
                }

                // Derive codes
                const int n_past = (int)cs.past_ptrs.size();
                const int n_fut  = (int)cs.future_ptrs.size();
                std::vector<int> past_codes(n_past, 0);
                std::vector<int> fut_codes(n_fut, 0);
                const int n_real = chronos_cat_derive_codes(
                    cs.past_ptrs.data(),   n_past,
                    n_fut > 0 ? cs.future_ptrs.data() : nullptr, n_fut,
                    past_codes.data(),
                    n_fut > 0 ? fut_codes.data() : nullptr);

                // Encode: use target encoding when n_targets==1 and there's a target series
                // with equal length; fall back to ordinal otherwise.
                bool use_target_encode = (n_targets == 1) &&
                                         !single_target_values.empty() &&
                                         (single_target_values.size() == (size_t)n_past);

                std::vector<float> enc_past(n_past);
                std::vector<float> enc_future(n_fut);

                if (use_target_encode) {
                    // n_items=1: all rows belong to item 0
                    std::vector<int> id_codes(n_past, 0);    // all item 0
                    std::vector<int> fid_codes(n_fut, 0);
                    const int n_categories = n_real + 1;     // real + NaN slot
                    chronos_cat_encode_target(
                        id_codes.data(), past_codes.data(),
                        single_target_values.data(), n_past,
                        /*n_items=*/1, n_categories, /*smooth=*/1.0,
                        n_fut > 0 ? fid_codes.data()  : nullptr, n_fut,
                        n_fut > 0 ? fut_codes.data()  : nullptr,
                        enc_past.data(),
                        n_fut > 0 ? enc_future.data() : nullptr);
                } else {
                    chronos_cat_encode_ordinal(
                        past_codes.data(), n_past,
                        n_fut > 0 ? fut_codes.data()  : nullptr, n_fut,
                        n_real,
                        enc_past.data(),
                        n_fut > 0 ? enc_future.data() : nullptr);
                }

                past_storage.push_back(std::move(enc_past));
                future_storage.push_back(std::move(enc_future));
                cat_storage.push_back(std::move(cs));

            } else {
                // ── Numeric path: JSON null → NaN ──
                // robust_scaling: per-series winsorization bounds derived from the
                // finite PAST values, applied to both past and future observations.
                float wlo = 0.0f, whi = 0.0f;
                bool  wapplied = false;
                std::vector<float> vals;
                vals.reserve(jvalues.size());
                for (size_t vi = 0; vi < (size_t)jvalues.size(); ++vi) {
                    const auto & v = jvalues[vi];
                    if (!v.is_null() && !v.is_number()) {
                        return make_error(std::string("Series '") + id_storage.back() +
                                          "': 'values' entries must be numbers or null", 400);
                    }
                    if (v.is_null()) {
                        vals.push_back(std::numeric_limits<float>::quiet_NaN());
                    } else {
                        const float fv = v.get<float>();
                        // Reject numeric values that overflow to inf/-inf on float32
                        // (e.g. 1e300 → inf) — they silently poison the entire forecast.
                        // JSON null is allowed (maps to NaN, the documented missing-value path).
                        if (!std::isfinite(fv)) {
                            return make_error(std::string(role_name(role)) + " series '" +
                                              id_storage.back() +
                                              "' contains a non-finite value at index " +
                                              std::to_string(vi) +
                                              " (inf/-inf from numeric overflow); "
                                              "use null for missing values", 400);
                        }
                        vals.push_back(fv);
                    }
                }
                // Fix 1: reject a TARGET series whose every value is null/NaN —
                // the engine can produce no meaningful forecast from zero observations.
                if (role == CHRONOS_ROLE_TARGET) {
                    bool any_finite = false;
                    for (float fv : vals) { if (std::isfinite(fv)) { any_finite = true; break; } }
                    if (!any_finite) {
                        return make_error(std::string("target series '") + id_storage.back() +
                                          "' contains no observed values (all null/NaN); "
                                          "at least one finite value is required for forecasting",
                                          400);
                    }
                }
                // robust_scaling: winsorize the finite observed values BEFORE the
                // engine sees them (tames instance-normalization against outliers).
                if (robust_scaling && chronos_winsor_bounds(vals, wlo, whi)) {
                    chronos_winsor_apply(vals, wlo, whi);
                    wapplied = true;
                }
                past_storage.push_back(std::move(vals));

                std::vector<float> fut_vals;
                if (has_future) {
                    const auto & jfut = js["future"];
                    if ((int)jfut.size() != horizon) {
                        LOG_WRN("%s: series '%s' future length %zu != horizon %d; engine will pad/crop\n",
                                __func__, id_storage.back().c_str(), jfut.size(), (int)horizon);
                    }
                    fut_vals.reserve(jfut.size());
                    for (size_t fi = 0; fi < jfut.size(); ++fi) {
                        const auto & v = jfut[fi];
                        if (!v.is_null() && !v.is_number()) {
                            return make_error(std::string("Series '") + id_storage.back() +
                                              "': 'future' entries must be numbers or null", 400);
                        }
                        if (v.is_null()) {
                            fut_vals.push_back(std::numeric_limits<float>::quiet_NaN());
                        } else {
                            const float fv = v.get<float>();
                            // Reject numeric values that overflow to inf/-inf on float32
                            // (e.g. 1e300 → inf) — they silently poison the entire forecast.
                            // JSON null is allowed (maps to NaN, the documented missing-value path).
                            if (!std::isfinite(fv)) {
                                return make_error(std::string("future array of series '") +
                                                  id_storage.back() +
                                                  "' contains a non-finite value at index " +
                                                  std::to_string(fi) +
                                                  " (inf/-inf from numeric overflow); "
                                                  "use null for missing values", 400);
                            }
                            fut_vals.push_back(fv);
                        }
                    }
                }
                // robust_scaling: clamp future covariate observations to the SAME
                // per-series bounds so past/future stay on a consistent scale.
                if (robust_scaling && wapplied && !fut_vals.empty()) {
                    chronos_winsor_apply(fut_vals, wlo, whi);
                }
                future_storage.push_back(std::move(fut_vals));
                cat_storage.emplace_back();  // empty placeholder to keep indices aligned
            }

            // group_id
            int gid = (int)b;  // default = arange (each series its own group)
            if (cross_learning) {
                gid = 0;  // collapse all to group 0
            } else if (js.contains("group_id") && !js["group_id"].is_null()) {
                if (!js["group_id"].is_number_integer()) {
                    return make_error(std::string("Series '") + id_storage.back() +
                                      "': 'group_id' must be an integer", 400);
                }
                gid = js["group_id"].get<int>();
            } else if (default_gid >= 0) {
                gid = default_gid;
            }
            gids.push_back(gid);

            // Build chronos_series (pointers into storage — no realloc after this)
            chronos_series ser{};
            ser.id            = id_storage.back().c_str();
            ser.role          = role;
            ser.values        = past_storage.back().data();
            ser.n_values      = past_storage.back().size();
            ser.future_values = future_storage.back().empty() ? nullptr
                                                              : future_storage.back().data();
            ser.n_future      = future_storage.back().size();
            series_vec.push_back(ser);
        }

        // ── 7. Single-group-or-equal-length validation ──
        // Within each group, all series must have the same length (the group-attention matrix
        // requires aligned time indices across series in the same group).
        // Series in DIFFERENT groups may have different lengths.
        //
        // Special case: cross_learning collapses all series to group 0, so length equality
        // is also required when cross_learning=true.
        {
            std::unordered_map<int, size_t> gid_to_len;
            for (size_t b = 0; b < gids.size(); ++b) {
                const int    gid = gids[b];
                const size_t len = series_n_values[b];
                auto it = gid_to_len.find(gid);
                if (it == gid_to_len.end()) {
                    gid_to_len[gid] = len;
                } else if (it->second != len) {
                    return make_error(
                        "All series within the same group must have equal lengths "
                        "(group-attention requires aligned time indices); "
                        "ragged series within a group are not supported in v1", 400);
                }
            }
        }

        // ── 8. Determine whether to pass group_ids to the engine ──
        // group_ids=NULL means arange (engine infers each series is its own group).
        // We pass explicit group_ids only when cross_learning or any explicit gid was set.
        bool all_arange = !cross_learning && (default_gid < 0);
        if (all_arange) {
            for (size_t b = 0; b < jseries.size(); ++b) {
                if (jseries[b].contains("group_id") && !jseries[b]["group_id"].is_null()) {
                    all_arange = false;
                    break;
                }
            }
        }
        const int32_t * group_ids_ptr = all_arange ? nullptr : gids.data();

        // ── 9. Assemble chronos_request ──
        chronos_request creq{};
        creq.series           = series_vec.data();
        creq.n_series         = series_vec.size();
        creq.horizon          = horizon;
        creq.context_length   = context_length;
        creq.group_ids        = group_ids_ptr;
        creq.dump_dir         = nullptr;

        // Quantile levels: pass to engine only when custom (engine interpolates since T7)
        if (custom_quantiles) {
            creq.quantile_levels   = req_quantile_levels.data();
            creq.n_quantile_levels = req_quantile_levels.size();
        } else {
            creq.quantile_levels   = nullptr;
            creq.n_quantile_levels = 0;
        }

        // ── 10. Single-flight forecast ──
        // Acquire the model lease from the pool:
        //   - collection_id == "" → base entry (unchanged P1 path)
        //   - collection_id non-empty → validated via acquire() which checks DB:
        //       unknown collection → 404; no trained model (P1 reality) → base (200).
        // Behaviour is identical to the prior chronos_ctx_ single-ctx approach:
        //   - fast-reject via busy flag (atomic, no lock)
        //   - lock the per-entry mutex for the actual inference call
        //   - RAII guard resets busy on scope exit
        chronos_result cresult{};
        std::string served_model;  // "base" or "collection:<collection_id>" — surfaced in the response
        {
            chronos_model_pool::lease ls;
            if (collection_id.empty()) {
                ls = pool_.base();
            } else {
                std::string pool_err;
                int         pool_status = 503;
                if (!pool_.acquire(collection_id, ls, pool_err, pool_status)) {
                    return make_error(pool_err, pool_status);
                }
            }
            served_model = ls.served_model;

            // Fast-reject: if another forecast is in progress, return 503.
            if (ls.busy->load()) {
                return make_error("Forecast already in progress; please retry", 503);
            }
            std::lock_guard<std::mutex> lock(*ls.mtx);
            // Re-check under lock via the live ctx_ptr (not a stale copy):
            // a concurrent unload may have freed+nulled entry.ctx between base()
            // releasing pool_mtx_ and this lock being acquired.  Reading through
            // ctx_ptr here sees the current value because it points directly into
            // the stable map entry (std::map does not move elements).
            if (*ls.ctx_ptr == nullptr) {
                return make_error("No Chronos-2 model loaded", 503);
            }
            // RAII guard ensures is_forecasting is reset even if the engine throws.
            ForecastingGuard fg(*ls.busy);
            const int rc = llama_chronos_forecast(*ls.ctx_ptr, &creq, &cresult);
            if (rc != 0) {
                return make_error("Forecast failed (engine returned non-zero status)", 500);
            }
        }

        // ── 11a. Isotonic sort (Fix 3, corrected) ──
        // Standard Chronos post-processing: sort each horizon-step's quantile values
        // to be non-decreasing across quantile LEVELS, preventing quantile crossing.
        //
        // CRITICAL: the user may send quantile_levels in any order (e.g. [0.5, 0.05, 0.95]).
        // The engine stores values at positions matching the requested level order —
        // position qi holds the value for level cresult.quantile_levels[qi].
        // To ensure label→value consistency after the isotonic pass, we must:
        //   1. Build sorted_by_level: indices that sort levels ascending.
        //   2. Gather values IN LEVEL-ASCENDING ORDER into tmp_q.
        //   3. Apply std::sort (isotonic sort) to tmp_q.
        //   4. Scatter each sorted value BACK to its original label position.
        // This preserves the invariant: label L always holds the L-quantile value.
        //
        // For the native-21 path (levels already ascending), sorted_by_level == identity,
        // gather/scatter are no-ops, and the sort is byte-identical to the prior code.
        {
            const int H_is   = cresult.horizon;
            const int n_q_is = cresult.n_quantiles;

            // Build sorted_by_level once (same for all series and horizon steps).
            std::vector<int> sorted_by_level(n_q_is);
            std::iota(sorted_by_level.begin(), sorted_by_level.end(), 0);
            std::sort(sorted_by_level.begin(), sorted_by_level.end(), [&](int a, int b) {
                return cresult.quantile_levels[a] < cresult.quantile_levels[b];
            });

            std::vector<float> tmp_q(n_q_is);
            for (int s = 0; s < cresult.n_series; ++s) {
                for (int h = 0; h < H_is; ++h) {
                    // Gather in level-ascending order (index by sorted_by_level[i]).
                    // Layout: cresult.quantiles[(s * n_q + qi) * H + h]
                    for (int i = 0; i < n_q_is; ++i) {
                        tmp_q[i] = cresult.quantiles[((size_t)s * n_q_is + sorted_by_level[i]) * H_is + h];
                    }
                    // Isotonic sort: make values non-decreasing with level.
                    std::sort(tmp_q.begin(), tmp_q.end());
                    // Scatter back to ORIGINAL label positions (label-preserving).
                    for (int i = 0; i < n_q_is; ++i) {
                        cresult.quantiles[((size_t)s * n_q_is + sorted_by_level[i]) * H_is + h] = tmp_q[i];
                    }
                }
            }
            // Sync cresult.mean with the new sorted q=0.5 column so the "mean" field
            // in the response matches the returned quantile["0.5"] exactly.
            // Scan by LEVEL VALUE (not position) so unsorted level arrays are handled correctly.
            if (cresult.mean != nullptr) {
                // Find the slot whose level is nearest to 0.5 (scan all levels).
                int q50_idx = -1;
                for (int qi = 0; qi < n_q_is; ++qi) {
                    if (std::fabs(cresult.quantile_levels[qi] - 0.5f) < 1e-5f) {
                        q50_idx = qi;
                        break;
                    }
                }
                if (q50_idx >= 0) {
                    for (int s = 0; s < cresult.n_series; ++s) {
                        for (int h = 0; h < H_is; ++h) {
                            cresult.mean[(size_t)s * H_is + h] =
                                cresult.quantiles[((size_t)s * n_q_is + q50_idx) * H_is + h];
                        }
                    }
                }
            }
        }

        // ── 11b. non_negative (opt-in) floor ──
        // Clamp every final forecast output (median + quantile columns + mean) to
        // max(value, 0) AFTER the isotonic sort. Flooring at 0 preserves the
        // non-decreasing order across levels, so monotonicity is not broken.
        // Non-finite (NaN → null) entries are left untouched.
        if (non_negative) {
            const size_t n_q_total = (size_t)cresult.n_series *
                                     (size_t)cresult.n_quantiles *
                                     (size_t)cresult.horizon;
            for (size_t i = 0; i < n_q_total; ++i) {
                float & x = cresult.quantiles[i];
                if (std::isfinite(x) && x < 0.0f) { x = 0.0f; }
            }
            if (cresult.mean != nullptr) {
                const size_t n_m_total = (size_t)cresult.n_series * (size_t)cresult.horizon;
                for (size_t i = 0; i < n_m_total; ++i) {
                    float & x = cresult.mean[i];
                    if (std::isfinite(x) && x < 0.0f) { x = 0.0f; }
                }
            }
        }

        // ── 11. Build response ──
        // Round-7: conditional top-level "warnings" array — present ONLY when
        // non-empty so requests that trigger no warning stay byte-identical.
        // Two conditions are surfaced:
        //   (a) output quantile/mean cells that were non-finite and serialized
        //       as JSON null (float32 overflow inside the engine) — counted
        //       per target series during serialization below;
        //   (b) covariate series whose (effective) group contains no target —
        //       they silently have NO effect on the forecast.
        std::vector<std::string> warnings;
        {
            // gids[] holds the EFFECTIVE group of every series in all cases:
            // arange default (gid=b), cross_learning collapse (0), top-level
            // default group, and per-series overrides.
            std::unordered_set<int> target_groups;
            for (size_t b = 0; b < series_vec.size(); ++b) {
                if (series_vec[b].role == CHRONOS_ROLE_TARGET) {
                    target_groups.insert(gids[b]);
                }
            }
            for (size_t b = 0; b < series_vec.size(); ++b) {
                if (series_vec[b].role == CHRONOS_ROLE_TARGET) { continue; }
                if (target_groups.count(gids[b]) == 0) {
                    warnings.push_back("series '" + id_storage[b] + "' (" +
                                       role_name(series_vec[b].role) +
                                       "): no target shares its group; it has NO effect on the "
                                       "forecast (set group_id or cross_learning)");
                }
            }
        }

        // Reconstruct target ids in engine-output order:
        //   result row s → s-th TARGET series in request (in request order)
        std::vector<std::string> target_ids;
        target_ids.reserve((size_t)cresult.n_series);
        for (size_t b = 0; b < series_vec.size() && (int)target_ids.size() < cresult.n_series; ++b) {
            if (series_vec[b].role == CHRONOS_ROLE_TARGET) {
                target_ids.push_back(id_storage[b]);
            }
        }

        const int H   = cresult.horizon;
        const int n_q = cresult.n_quantiles;

        // Build quantile_levels JSON array (what was actually returned)
        json resp_quantile_levels = json::array();
        for (int q = 0; q < n_q; ++q) {
            resp_quantile_levels.push_back(cresult.quantile_levels[q]);
        }

        // Build forecasts array
        json forecasts = json::array();
        for (int s = 0; s < cresult.n_series; ++s) {
            json forecast;
            const std::string fc_id = (s < (int)target_ids.size()) ? target_ids[s]
                                                                   : std::to_string(s);
            forecast["id"] = fc_id;

            // Round-7 (a): count this series' non-finite output cells (they are
            // serialized as null below, unchanged) so the response can WARN
            // instead of silently nulling.
            size_t n_nonfinite = 0;

            // quantiles: { "0.1": [H...], ... }
            json quantiles_obj = json::object();
            for (int q = 0; q < n_q; ++q) {
                char key_buf[16];
                snprintf(key_buf, sizeof(key_buf), "%.4g", (double)cresult.quantile_levels[q]);
                json qvals = json::array();
                const float * row = cresult.quantiles + ((size_t)s * n_q + q) * H;
                for (int h = 0; h < H; ++h) {
                    if (!std::isfinite(row[h])) { n_nonfinite++; }
                    qvals.push_back(float_to_json(row[h]));
                }
                quantiles_obj[key_buf] = std::move(qvals);
            }
            forecast["quantiles"] = std::move(quantiles_obj);

            // mean: native q=0.5 column, always populated independent of quantile_levels
            if (cresult.mean != nullptr) {
                json mean_vals = json::array();
                const float * mrow = cresult.mean + (size_t)s * H;
                for (int h = 0; h < H; ++h) {
                    if (!std::isfinite(mrow[h])) { n_nonfinite++; }
                    mean_vals.push_back(float_to_json(mrow[h]));
                }
                forecast["mean"] = std::move(mean_vals);
            }

            if (n_nonfinite > 0) {
                warnings.push_back("series '" + fc_id + "': " + std::to_string(n_nonfinite) +
                                   " non-finite forecast cells serialized as null "
                                   "(float32 overflow)");
            }

            forecasts.push_back(std::move(forecast));
        }

        llama_chronos_result_free(&cresult);

        json response;
        response["horizon"]          = H;
        response["quantile_levels"]  = std::move(resp_quantile_levels);
        response["forecasts"]        = std::move(forecasts);
        // Which model actually served this request (T6 pool lease tag; T8 formalises).
        if (!served_model.empty()) {
            response["served_model"] = served_model;
        }
        // Round-7: conditional warnings — key present ONLY when non-empty, so
        // requests that trigger no warning stay byte-identical to before.
        if (!warnings.empty()) {
            json jwarn = json::array();
            for (const auto & w : warnings) { jwarn.push_back(w); }
            response["warnings"] = std::move(jwarn);
        }

        auto res      = std::make_unique<server_http_res>();
        res->status   = 200;
        res->data     = safe_json_to_str(response);
        return res;

        } catch (const nlohmann::json::exception & e) {
            return make_error(std::string("invalid request json: ") + e.what(), 400);
        }
    };

    // ── POST /v1/chronos/models/load ────────────────────────────────────────
    this->post_chronos_models_load = [this](const server_http_req & req) -> server_http_res_ptr {
        json body;
        try {
            body = json::parse(req.body);
        } catch (...) {
            return make_error("Invalid JSON body", 400);
        }

        if (!body.contains("model") || !body["model"].is_string()) {
            return make_error("'model' (path to GGUF) is required", 400);
        }
        const std::string path = body["model"].get<std::string>();

        // Acquire base entry lock and reject if a forecast is in progress.
        {
            chronos_model_pool::lease ls = pool_.base();
            std::lock_guard<std::mutex> lock(*ls.mtx);
            if (ls.busy->load()) {
                return make_error("Cannot load model while a forecast is in progress", 409);
            }
            if (!pool_.load_base_locked(path)) {
                return make_error("Failed to load model from: " + path, 500);
            }
        }

        json resp;
        resp["model_loaded"]  = true;
        resp["model_path"]    = pool_.base_model_path();

        auto res    = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(resp);
        return res;
    };

    // ── POST /v1/chronos/models/unload ──────────────────────────────────────
    this->post_chronos_models_unload = [this](const server_http_req & /*req*/) -> server_http_res_ptr {
        {
            chronos_model_pool::lease ls = pool_.base();
            if (ls.busy->load()) {
                return make_error("Cannot unload model while a forecast is in progress", 503);
            }
            std::lock_guard<std::mutex> lock(*ls.mtx);
            if (ls.busy->load()) {
                return make_error("Cannot unload model while a forecast is in progress", 503);
            }
            pool_.unload_base_locked();
        }

        json resp;
        resp["model_loaded"] = false;

        auto res    = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(resp);
        return res;
    };

    // ── GET /v1/chronos/models/status ───────────────────────────────────────
    this->get_chronos_models_status = [this](const server_http_req & /*req*/) -> server_http_res_ptr {
        chronos_model_pool::lease ls = pool_.base();

        json resp;
        resp["model_loaded"]   = pool_.base_is_ready();
        resp["model_path"]     = pool_.base_model_path();
        resp["is_forecasting"] = ls.busy->load();
        resp["backend"]        = pool_.base_backend();

        auto res    = std::make_unique<server_http_res>();
        res->status = 200;
        res->data   = safe_json_to_str(resp);
        return res;
    };
}

// ─────────────────────────────────────────────────────────────────────────────
// make_error
// ─────────────────────────────────────────────────────────────────────────────

server_http_res_ptr server_chronos_routes::make_error(const std::string & message, int status) {
    auto res    = std::make_unique<server_http_res>();
    res->status = status;

    json error_obj = {
        {"error", {
            {"message", message},
            {"type",    status >= 500 ? "server_error" : "invalid_request_error"},
            {"code",    status}
        }}
    };

    res->data = safe_json_to_str(error_obj);
    return res;
}
