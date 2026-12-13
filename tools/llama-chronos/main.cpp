// Llama Chronos-2 CLI
// Phase 2 Task 1: --model <path> --print-hparams
// Phase 2 Task 2: --input <series-file> --horizon <int>
//                 --context-length <int> --dump-stages <dir>

#include "llama-chronos.h"
// T6 train smoke (--train-smoke/--train-overfit/--gradcheck) and the T9
// round-trip test drive internal training functions.  The T10 --train path
// exclusively uses the PUBLIC API (llama_chronos_train / _default_params).
#include "llama-chronos-internal.h"  // for chronos_build_forward, chronos_opt_init
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-opt.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

static void print_usage(const char * prog) {
    printf("Usage: %s [options]\n\n", prog);
    printf("Llama Chronos-2 - Probabilistic time-series forecasting\n\n");
    printf("Options:\n");
    printf("  -m, --model PATH         Path to Chronos-2 GGUF model file\n");
    printf("  --print-hparams          Print model hyperparameters and exit\n");
    printf("  --input PATH             Input series file (one float per line)\n");
    printf("  --inputs PATH            Multi-series input file (one series per line, space-separated floats)\n");
    printf("  --series PATH:ROLE:GROUP Covariate-aware series (repeatable).\n");
    printf("                           PATH = file with floats; ROLE = target|past|future\n");
    printf("                           (past=past_covariate, future=future_covariate on the HTTP API);\n");
    printf("                           GROUP = integer group id (shared group = cross-attention).\n");
    printf("                           For ROLE=future: line 1 = past values, line 2 = future values.\n");
    printf("  --horizon INT            Forecast horizon (number of future steps, 1..1024)\n");
    printf("  --context-length INT     Max context length (default: from model, 8192)\n");
    printf("  --quantile-levels LEVELS Comma-separated quantile levels in [0,1] to return (default: native 21).\n");
    printf("                           Alias: --quantiles.  E.g. 0.1,0.5,0.9.  Levels not in the native\n");
    printf("                           set are interpolated.\n");
    printf("  --dump-stages DIR        Write stage .bin + manifest.json to DIR\n");
    printf("  --cross-learning         Set all group_ids to 0 (shared group, full cross-series attention)\n");
    printf("  --group-ids CSV          Comma-separated group ids for --inputs mode (e.g. 0,0,1,1).\n");
    printf("                           Overrides the default arange assignment. Ignored with --series.\n");
    printf("  --backend NAME           Compute backend: cpu (default), auto, vulkan, cuda, rocm\n");
    printf("  --list-backends          Print available backends and exit\n");
    printf("  --count-trainable-params Load model, mark all tensors as PARAM, print count\n");
    printf("  --train-sched-smoke      Create training backend sched, run trivial graph, assert result, exit\n");
    printf("  --pinball-test           Run the chronos_pinball_loss subgraph vs a host oracle, assert, exit\n");
    printf("  --train-smoke            Run one forward+pinball+backward eval step through ggml_opt, assert, exit\n");
    printf("  --train-overfit          Train one synthetic batch many steps; assert loss halves, exit\n");
    printf("  --gradcheck              Finite-difference vs analytic gradient check (backward correctness gate), exit\n");
    printf("  --gradparity BACKEND     GPU-vs-CPU gradient parity smoke (the GPU-training gate).\n");
    printf("                           Compares analytic grads on cpu vs BACKEND (cpu|vulkan|cuda|rocm).\n");
    printf("                           --gradparity cpu proves harness soundness (max rel ~0); GPU cases\n");
    printf("                           verify the GPU backward within atol=1e-2/rtol=1e-1.\n");
    printf("                           Exits: 0=pass, 1=tol-fail, 2=backend-unavailable(skip), 3=error.\n");
    printf("  --save-roundtrip PATH    Save weights to PATH (no training), reload, forecast, assert bit-identical, exit\n");
    printf("  --validate-against PATH  Validate --model as a Chronos-2 fine-tune of PATH (base GGUF);\n");
    printf("                           prints 'VALIDATE ok' or 'VALIDATE fail: <msg>', exits 0/1.\n");
    printf("\nFine-tuning (T10 — public training API):\n");
    printf("  --train                  Enable training mode (requires --dataset and --out)\n");
    printf("  --dataset PATH           JSONL dataset file. Each line: JSON object with fields:\n");
    printf("                             id (string), role (target|past_covariate|future_covariate,\n");
    printf("                             aliases past|future), dtype (optional), values ([float,…]),\n");
    printf("                             future ([float,…], FUTURE_COVARIATE only), group_id (int, opt)\n");
    printf("  --out PATH               Output GGUF path for the fine-tuned model\n");
    printf("  --epochs INT             Number of training epochs (default: 100)\n");
    printf("  --lr FLOAT               Learning rate (default: 5e-4)\n");
    printf("  --eps FLOAT              AdamW eps (default: 1e-2, fine-tuning-safe; 1e-8 diverges)\n");
    printf("  --batch INT              Reserved; not yet used (windows processed one at a time)\n");
    printf("  --holdout-fraction F     Temporal holdout in [0, 0.5]: exclude the LAST ceil(F * n_windows)\n");
    printf("                           window offsets from training and evaluate them forward-only at the\n");
    printf("                           end of each epoch (prints per-epoch eval_loss= alongside loss=).\n");
    printf("  -h, --help               Show this help message\n");
}

// Read one float per non-empty line; returns false on parse error.
static bool read_series(const std::string & path, std::vector<float> & out) {
    FILE * fp = fopen(path.c_str(), "r");
    if (!fp) {
        fprintf(stderr, "Error: cannot open series file '%s'\n", path.c_str());
        return false;
    }
    out.clear();
    char line[256];
    while (fgets(line, sizeof(line), fp)) {
        // trim whitespace / newlines
        char * p = line;
        while (*p == ' ' || *p == '\t') { p++; }
        if (*p == '\0' || *p == '\n' || *p == '\r' || *p == '#') { continue; }
        char * end;
        float v = strtof(p, &end);
        if (end == p) {
            fprintf(stderr, "Error: non-numeric token in series file: '%s'\n", p);
            fclose(fp);
            return false;
        }
        // Reject non-finite (inf/-inf) values. strtof accepts "inf"/"Infinity"
        // and overflows (e.g. 1e300) to +/-inf; such a value silently poisons
        // per-series normalization → an all-null forecast (round-5 MEDIUM).
        // NaN is permitted as a missing-value marker.
        if (!std::isfinite(v) && !std::isnan(v)) {
            fprintf(stderr, "Error: non-finite value (inf/-inf) at index %zu in series file '%s' "
                    "(inf/-inf is not allowed; use nan for missing values)\n",
                    out.size(), path.c_str());
            fclose(fp);
            return false;
        }
        out.push_back(v);
    }
    fclose(fp);
    return true;
}

// Read one line of space-separated floats from *fs* into *out*.
// Returns true if a non-empty line was parsed, false on EOF (empty out) or error.
static bool read_float_line(std::istream & fs, std::vector<float> & out) {
    out.clear();
    std::string line;
    while (std::getline(fs, line)) {
        const char * p = line.c_str();
        while (*p == ' ' || *p == '\t') { p++; }
        if (*p == '\0' || *p == '#') { continue; }  // skip blank / comment lines
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t') { p++; }
            if (*p == '\0') { break; }
            char * end;
            // Accept "nan"/"NaN"/"-nan" as NaN for future-values with missing entries.
            float v = strtof(p, &end);
            if (end == p) {
                fprintf(stderr, "Error: non-numeric token in series file: '%.20s'\n", p);
                return false;
            }
            // Reject non-finite (inf/-inf) values; NaN stays allowed as a
            // missing-value marker (round-5 MEDIUM — symmetric with --input).
            if (!std::isfinite(v) && !std::isnan(v)) {
                fprintf(stderr, "Error: non-finite value (inf/-inf) at index %zu in series file "
                        "(inf/-inf is not allowed; use nan for missing values)\n", out.size());
                return false;
            }
            out.push_back(v);
            p = end;
        }
        if (!out.empty()) { return true; }  // successfully parsed a non-empty line
    }
    return false;  // EOF or no non-comment line found
}

// Parse --series PATH:ROLE:GROUP into its three components.
// Returns false on malformed input.
static bool parse_series_arg(const std::string & arg,
                              std::string & path_out,
                              int         & role_out,
                              int32_t     & group_out)
{
    // Find last two ':' delimiters (path may contain ':' on Windows — take from right).
    size_t pos2 = arg.rfind(':');
    if (pos2 == std::string::npos || pos2 == 0) {
        fprintf(stderr, "Error: --series argument must be PATH:ROLE:GROUP, got '%s'\n", arg.c_str());
        return false;
    }
    size_t pos1 = arg.rfind(':', pos2 - 1);
    if (pos1 == std::string::npos || pos1 == 0) {
        fprintf(stderr, "Error: --series argument must be PATH:ROLE:GROUP, got '%s'\n", arg.c_str());
        return false;
    }
    path_out       = arg.substr(0, pos1);
    std::string role_str  = arg.substr(pos1 + 1, pos2 - pos1 - 1);
    std::string group_str = arg.substr(pos2 + 1);

    if (role_str == "target") {
        role_out = CHRONOS_ROLE_TARGET;
    } else if (role_str == "past") {
        role_out = CHRONOS_ROLE_PAST_COVARIATE;
    } else if (role_str == "future") {
        role_out = CHRONOS_ROLE_FUTURE_COVARIATE;
    } else {
        fprintf(stderr, "Error: unknown ROLE '%s' in --series (must be target|past|future)\n",
                role_str.c_str());
        return false;
    }

    char * end;
    group_out = (int32_t)strtol(group_str.c_str(), &end, 10);
    if (*end != '\0') {
        fprintf(stderr, "Error: GROUP '%s' in --series is not an integer\n", group_str.c_str());
        return false;
    }
    return true;
}

// Read multi-series file: each non-empty line is one series of space-separated floats.
// Returns false on parse error.
static bool read_multi_series(const std::string & path,
                               std::vector<std::vector<float>> & out) {
    std::ifstream fs(path);
    if (!fs.is_open()) {
        fprintf(stderr, "Error: cannot open inputs file '%s'\n", path.c_str());
        return false;
    }
    out.clear();
    std::string line;
    while (std::getline(fs, line)) {
        const char * p = line.c_str();
        while (*p == ' ' || *p == '\t') { p++; }
        if (*p == '\0' || *p == '#') { continue; }
        std::vector<float> row;
        while (*p != '\0') {
            while (*p == ' ' || *p == '\t') { p++; }
            if (*p == '\0') { break; }
            char * end;
            float v = strtof(p, &end);
            if (end == p) {
                fprintf(stderr, "Error: non-numeric token in inputs file: '%.20s'\n", p);
                return false;
            }
            // Reject non-finite (inf/-inf) — one bad value must not silently null
            // the whole forecast (including clean sibling series). NaN is allowed
            // as a missing-value marker (round-5 MEDIUM).
            if (!std::isfinite(v) && !std::isnan(v)) {
                fprintf(stderr, "Error: non-finite value (inf/-inf) in inputs file '%s' at "
                        "series %zu, index %zu (inf/-inf is not allowed; use nan for missing)\n",
                        path.c_str(), out.size(), row.size());
                return false;
            }
            row.push_back(v);
            p = end;
        }
        if (!row.empty()) { out.push_back(std::move(row)); }
    }
    return true;
}

// Storage for --series: path, role, group_id, plus the parsed data.
struct series_arg_entry {
    std::string path;
    int         role;
    int32_t     group_id;
};

// ---------------------------------------------------------------------------
// T10 — minimal JSONL dataset parser for the training path
//
// Each line is a JSON object with (required) "values" float array and optional
// "id" (string), "role" (string), "dtype" (string), "future" (float array),
// "group_id" (int).  This parser is intentionally minimal: it handles the
// fields produced by the Phase-1 dataset scripts and does not attempt to cover
// all of JSON.  Use nlohmann/json for a full parser if richer formats are needed.
//
// Parse a JSON string value: scans for the opening '"', reads until closing '"'
// (handling \\ and \" escapes), stores in *out, returns pointer past the closing
// '"'.  Returns NULL on malformed input.
static const char * json_parse_string(const char * p, std::string & out) {
    while (*p == ' ' || *p == '\t') { p++; }
    if (*p != '"') { return nullptr; }
    p++;  // skip opening '"'
    out.clear();
    while (*p && *p != '"') {
        if (*p == '\\' && *(p+1)) {
            p++;
            switch (*p) {
                case '"':  out += '"';  break;
                case '\\': out += '\\'; break;
                case '/':  out += '/';  break;
                case 'n':  out += '\n'; break;
                case 'r':  out += '\r'; break;
                case 't':  out += '\t'; break;
                default:   out += *p;   break;
            }
            p++;
        } else {
            out += *p++;
        }
    }
    if (*p != '"') { return nullptr; }
    return p + 1;  // skip closing '"'
}

// Parse a JSON float array: expects '[' then comma-separated floats then ']'.
// Fills *out with the parsed values.  Returns pointer past ']', or NULL on error.
static const char * json_parse_float_array(const char * p, std::vector<float> & out) {
    out.clear();
    while (*p == ' ' || *p == '\t') { p++; }
    if (*p != '[') { return nullptr; }
    p++;
    while (true) {
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r') { p++; }
        if (*p == ']') { return p + 1; }
        if (!out.empty()) {
            if (*p != ',') { return nullptr; }
            p++;
            while (*p == ' ' || *p == '\t') { p++; }
        }
        if (*p == ']') { return p + 1; }  // trailing comma
        char * end;
        float v = strtof(p, &end);
        if (end == p) {
            // Accept JSON null as NaN (missing value marker)
            if (strncmp(p, "null", 4) == 0) { v = std::numeric_limits<float>::quiet_NaN(); end = const_cast<char*>(p) + 4; }
            else { return nullptr; }
        }
        out.push_back(v);
        p = end;
    }
}

// Parsed training series from one JSONL line.
struct jsonl_series_entry {
    std::string       id;
    int               role     = 0;   // CHRONOS_ROLE_*
    std::vector<float> values;
    std::vector<float> future;
    int32_t           group_id = 0;
};

// Parse one JSONL line into a jsonl_series_entry.
// Returns true on success (even if some optional fields were absent).
static bool parse_jsonl_line(const std::string & line, jsonl_series_entry & out) {
    const char * p = line.c_str();
    // Skip leading whitespace
    while (*p == ' ' || *p == '\t') { p++; }
    if (*p != '{') {
        fprintf(stderr, "parse_jsonl_line: expected '{', got '%.20s'\n", p);
        return false;
    }
    p++;

    // Clear defaults
    out.id.clear();
    out.role     = CHRONOS_ROLE_TARGET;
    out.values.clear();
    out.future.clear();
    out.group_id = 0;
    bool has_values = false;

    while (true) {
        // Skip whitespace / commas
        while (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r' || *p == ',') { p++; }
        if (*p == '}') { break; }
        if (*p == '\0') { break; }

        // Parse key
        std::string key;
        const char * after_key = json_parse_string(p, key);
        if (!after_key) {
            fprintf(stderr, "parse_jsonl_line: expected string key near '%.20s'\n", p);
            return false;
        }
        p = after_key;

        // Skip ':'
        while (*p == ' ' || *p == '\t') { p++; }
        if (*p != ':') {
            fprintf(stderr, "parse_jsonl_line: expected ':' after key '%s', got '%.10s'\n",
                    key.c_str(), p);
            return false;
        }
        p++;
        while (*p == ' ' || *p == '\t') { p++; }

        if (key == "id") {
            const char * after = json_parse_string(p, out.id);
            if (!after) {
                fprintf(stderr, "parse_jsonl_line: failed to parse 'id' value\n");
                return false;
            }
            p = after;
        } else if (key == "role") {
            std::string role_str;
            const char * after = json_parse_string(p, role_str);
            if (!after) {
                fprintf(stderr, "parse_jsonl_line: failed to parse 'role' value\n");
                return false;
            }
            p = after;
            if (role_str == "target") {
                out.role = CHRONOS_ROLE_TARGET;
            } else if (role_str == "past_covariate" || role_str == "past") {
                out.role = CHRONOS_ROLE_PAST_COVARIATE;
            } else if (role_str == "future_covariate" || role_str == "future") {
                out.role = CHRONOS_ROLE_FUTURE_COVARIATE;
            } else {
                fprintf(stderr, "parse_jsonl_line: unknown role '%s'\n", role_str.c_str());
                return false;
            }
        } else if (key == "dtype") {
            // dtype is informational; skip the string value
            std::string dummy;
            const char * after = json_parse_string(p, dummy);
            if (!after) {
                // not a string? skip until next comma or '}'
                while (*p && *p != ',' && *p != '}') { p++; }
            } else {
                p = after;
            }
        } else if (key == "values") {
            const char * after = json_parse_float_array(p, out.values);
            if (!after) {
                fprintf(stderr, "parse_jsonl_line: failed to parse 'values' array\n");
                return false;
            }
            p = after;
            has_values = true;
        } else if (key == "future") {
            const char * after = json_parse_float_array(p, out.future);
            if (!after) {
                fprintf(stderr, "parse_jsonl_line: failed to parse 'future' array\n");
                return false;
            }
            p = after;
        } else if (key == "group_id") {
            char * end;
            out.group_id = (int32_t)strtol(p, &end, 10);
            if (end == p) {
                fprintf(stderr, "parse_jsonl_line: failed to parse 'group_id'\n");
                return false;
            }
            p = end;
        } else {
            // Unknown key: skip value (string, number, array, or object).
            // Simple heuristic: skip balanced brackets or a primitive.
            while (*p == ' ' || *p == '\t') { p++; }
            if (*p == '"') {
                std::string dummy;
                const char * after = json_parse_string(p, dummy);
                p = after ? after : (p + 1);
            } else if (*p == '[') {
                int depth = 0;
                while (*p) {
                    if (*p == '[') { depth++; }
                    else if (*p == ']') { if (--depth == 0) { p++; break; } }
                    else if (*p == '"') { std::string d; const char * a = json_parse_string(p, d); if (a) { p = a; continue; } }
                    p++;
                }
            } else if (*p == '{') {
                int depth = 0;
                while (*p) {
                    if (*p == '{') { depth++; }
                    else if (*p == '}') { if (--depth == 0) { p++; break; } }
                    else if (*p == '"') { std::string d; const char * a = json_parse_string(p, d); if (a) { p = a; continue; } }
                    p++;
                }
            } else {
                while (*p && *p != ',' && *p != '}') { p++; }
            }
        }
    }  // while (true) — field parsing loop

    if (!has_values) {
        fprintf(stderr, "parse_jsonl_line: 'values' field is required but missing\n");
        return false;
    }
    return true;
}

// Read a JSONL training dataset from *path*.
// Each non-empty, non-comment ('#') line must parse to a valid series.
// Populates *entries* on success; returns false on parse error.
static bool read_jsonl_dataset(const std::string & path,
                               std::vector<jsonl_series_entry> & entries)
{
    std::ifstream fs(path);
    if (!fs.is_open()) {
        fprintf(stderr, "Error: cannot open dataset file '%s'\n", path.c_str());
        return false;
    }
    entries.clear();
    std::string line;
    int lineno = 0;
    while (std::getline(fs, line)) {
        lineno++;
        const char * p = line.c_str();
        while (*p == ' ' || *p == '\t') { p++; }
        if (*p == '\0' || *p == '#') { continue; }  // skip blank/comment lines
        jsonl_series_entry e;
        if (!parse_jsonl_line(line, e)) {
            fprintf(stderr, "Error: failed to parse dataset line %d: '%.80s'\n", lineno, line.c_str());
            return false;
        }
        if (e.id.empty()) {
            e.id = "series_" + std::to_string(entries.size());
        }
        // Reject non-finite values in either the past or future window.
        // strtof accepts "Infinity" / "inf" (POSIX) and also produces +/-inf
        // for overflow values like 1e300.  Such values poison per-series
        // normalization so all labels become NaN-masked → loss=0, silent no-op.
        for (size_t vi = 0; vi < e.values.size(); ++vi) {
            if (!std::isfinite(e.values[vi]) && !std::isnan(e.values[vi])) {
                fprintf(stderr, "Error: dataset series '%s' contains a non-finite value at index %zu "
                        "(inf/-inf is not allowed; use null/NaN for missing values)\n",
                        e.id.c_str(), vi);
                return false;
            }
        }
        for (size_t fi = 0; fi < e.future.size(); ++fi) {
            if (!std::isfinite(e.future[fi]) && !std::isnan(e.future[fi])) {
                fprintf(stderr, "Error: dataset series '%s' contains a non-finite value at future index %zu "
                        "(inf/-inf is not allowed; use null/NaN for missing values)\n",
                        e.id.c_str(), fi);
                return false;
            }
        }
        entries.push_back(std::move(e));
    }
    return true;
}

// ---------------------------------------------------------------------------
// T10 — run_train: JSONL dataset → llama_chronos_train → save_to_file
// ---------------------------------------------------------------------------
static int run_train(chronos_ctx    * ctx,
                     const char     * dataset_path,
                     const char     * out_path,
                     int              context_length,
                     int              horizon,
                     int              epochs,
                     float            lr,
                     float            eps,
                     int              batch,
                     float            holdout_fraction,  // < 0 => flag absent (no holdout)
                     const char     * backend_name)
{
    // 1. Parse the JSONL dataset.
    std::vector<jsonl_series_entry> entries;
    if (!read_jsonl_dataset(dataset_path, entries)) {
        return 1;
    }
    if (entries.empty()) {
        fprintf(stderr, "Error: dataset '%s' contains no series\n", dataset_path);
        return 1;
    }
    fprintf(stderr, "Loaded %zu series from dataset '%s'\n", entries.size(), dataset_path);

    // 2. Build chronos_train_series[] (public C-ABI type).
    std::vector<struct chronos_train_series> pub_series(entries.size());
    for (size_t i = 0; i < entries.size(); i++) {
        const jsonl_series_entry & e = entries[i];
        struct chronos_train_series & s = pub_series[i];
        s.id       = e.id.c_str();
        s.role     = e.role;
        s.dtype    = 0;
        s.values   = e.values.empty()  ? nullptr : e.values.data();
        s.n_values = e.values.size();
        s.future   = e.future.empty()  ? nullptr : e.future.data();
        s.n_future = e.future.size();
        s.group_id = e.group_id;
    }

    // 3. Build training params from CLI flags.
    struct chronos_train_params params = llama_chronos_train_default_params();
    if (context_length > 0) { params.context_length = context_length; }
    if (horizon > 0)        { params.horizon        = horizon;        }
    if (epochs > 0)         { params.epochs         = epochs;         }
    if (lr > 0.0f)          { params.lr             = lr;             }
    if (eps > 0.0f)         { params.eps            = eps;            }
    if (batch > 0)          { params.batch          = batch;          }
    // Round-7: wire --holdout-fraction into the real --train path (it was
    // parsed but silently ignored — only --train-cb-test consumed it).  The
    // engine performs a temporal holdout split: the LAST ceil(f * n_windows)
    // window offsets are excluded from training and evaluated forward-only at
    // the end of each epoch (eval_loss printed by the callback below).
    if (holdout_fraction >= 0.0f) {
        if (holdout_fraction > 0.5f) {
            fprintf(stderr, "Error: --holdout-fraction must be in [0, 0.5]; got %.3f\n",
                    (double)holdout_fraction);
            return 1;
        }
        params.holdout_fraction = holdout_fraction;
    }
    params.seed = 1234u;

    fprintf(stderr,
            "Training: backend=%s context_length=%d horizon=%d epochs=%d lr=%.2e eps=%.2e max_grad_norm=%.2f holdout_fraction=%.2f\n",
            backend_name ? backend_name : "cpu",
            params.context_length, params.horizon, params.epochs,
            (double)params.lr, (double)params.eps, (double)params.max_grad_norm,
            (double)params.holdout_fraction);

    // 4. Fine-tune via the PUBLIC API with a progress callback that prints
    //    per-epoch loss to stderr (Fix 6: --train loss visibility).
    //    The callback is invoked per-window (mean_loss < 0, skip printing) and
    //    per-epoch (mean_loss >= 0, print).  Returning true continues training.
    struct train_progress_state { int n_epochs; };
    train_progress_state cb_state;
    cb_state.n_epochs = params.epochs;

    auto loss_cb = [](void * ud, const struct chronos_train_progress * p) -> bool {
        if (p->mean_loss < 0.0) { return true; }   // window call — skip
        const train_progress_state * st = static_cast<const train_progress_state *>(ud);
        if (p->eval_loss >= 0.0) {
            fprintf(stderr, "epoch %d/%d  loss=%.6f  eval_loss=%.6f\n",
                    p->epoch + 1, st->n_epochs,
                    p->mean_loss, p->eval_loss);
        } else {
            fprintf(stderr, "epoch %d/%d  loss=%.6f\n",
                    p->epoch + 1, st->n_epochs, p->mean_loss);
        }
        return true;   // don't cancel
    };

    // Use the callback variant; cancelled (rc==2) can't happen here (no cancel).
    int rc = llama_chronos_train_cb(ctx,
                                         pub_series.data(), pub_series.size(),
                                         &params,
                                         loss_cb, &cb_state);
    if (rc != 0) {
        fprintf(stderr, "Error: training failed (llama_chronos_train returned %d)\n", rc);
        if (rc == 1) {
            fprintf(stderr, "Hint: check that the dataset has at least one finite target "
                    "value and that ctx_len+horizon <= series_length.\n");
        }
        return 1;
    }
    printf("train: OK\n");

    // 5. Save the fine-tuned weights.
    if (!llama_chronos_save_to_file(ctx, out_path)) {
        fprintf(stderr, "Error: failed to save model to '%s'\n", out_path);
        return 1;
    }
    printf("train: model saved to '%s'\n", out_path);
    return 0;
}

// ---------------------------------------------------------------------------
// T5 — pinball-loss unit test (self-contained, no model required)
//
// Builds a small gctx, creates out_pred [H,n_q,B] as a known F32 input leaf,
// calls chronos_pinball_loss, allocates + computes the graph on a CPU backend,
// uploads deterministic host data for out_pred/target/q/q1, reads back the
// "pinball_elems" [H,n_q,B] tensor, and compares element-wise (and the summed
// scalar loss) against a host pinball oracle computed from the SAME arrays.
// Returns 0 on success (prints "pinball loss test: OK (loss=...)"), 1 on failure.
// ---------------------------------------------------------------------------
static int run_pinball_test() {
    const int64_t H   = 4;   // horizon_full
    const int64_t n_q = 21;  // num_quantiles
    const int64_t B   = 2;   // batch

    // ---- host data (deterministic; produces a mix of over/under predictions) ----
    // out_pred layout: ne0=H (fastest), ne1=n_q, ne2=B → flat = h + H*i + H*n_q*b
    std::vector<float> h_pred((size_t)H * n_q * B);
    for (int64_t b = 0; b < B; b++) {
        for (int64_t i = 0; i < n_q; i++) {
            for (int64_t h = 0; h < H; h++) {
                size_t idx = (size_t)h + H * i + (size_t)H * n_q * b;
                h_pred[idx] = 0.7f * (float)h - 1.3f * (float)b + 0.05f * (float)i - 1.0f;
            }
        }
    }
    // target layout: ne0=H, ne1=1, ne2=B → flat = h + H*b
    std::vector<float> h_target((size_t)H * 1 * B);
    for (int64_t b = 0; b < B; b++) {
        for (int64_t h = 0; h < H; h++) {
            h_target[(size_t)h + H * b] = 0.5f * (float)h + 0.2f * (float)b;
        }
    }
    // q layout: ne0=1, ne1=n_q, ne2=1 → flat = i.  Levels in (0,1); q1 = 1 - q.
    std::vector<float> h_q((size_t)n_q);
    std::vector<float> h_q1((size_t)n_q);
    for (int64_t i = 0; i < n_q; i++) {
        float qi = (float)(i + 1) / (float)(n_q + 1);  // 1/22 .. 21/22
        h_q[i]  = qi;
        h_q1[i] = 1.0f - qi;
    }

    // ---- host oracle: elems[h,i,b] = q*under + (1-q)*over ----
    std::vector<float> oracle((size_t)H * n_q * B);
    double oracle_sum = 0.0;
    for (int64_t b = 0; b < B; b++) {
        for (int64_t i = 0; i < n_q; i++) {
            for (int64_t h = 0; h < H; h++) {
                size_t idx = (size_t)h + H * i + (size_t)H * n_q * b;
                float yhat  = h_pred[idx];
                float y     = h_target[(size_t)h + H * b];
                float d     = yhat - y;
                float over  = d > 0.0f ? d : 0.0f;   // relu(y_hat - y)
                float under = d < 0.0f ? -d : 0.0f;  // relu(y - y_hat)
                float elem  = h_q[i] * under + h_q1[i] * over;
                oracle[idx] = elem;
                oracle_sum += (double)elem;
            }
        }
    }

    // ---- build graph ----
    struct ggml_init_params gp = {
        /* mem_size   = */ ggml_tensor_overhead() * 32 + ggml_graph_overhead(),
        /* mem_buffer = */ nullptr,
        /* no_alloc   = */ true,
    };
    struct ggml_context * gctx = ggml_init(gp);
    if (!gctx) { fprintf(stderr, "pinball loss test: FAIL (ggml_init NULL)\n"); return 1; }

    struct ggml_tensor * out_pred = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, H, n_q, B);
    ggml_set_input(out_pred);
    ggml_set_name(out_pred, "out_pred");

    struct ggml_tensor * target = nullptr, * q = nullptr, * q1 = nullptr;
    struct ggml_tensor * elems = chronos_pinball_loss(gctx, out_pred, &target, &q, &q1);
    if (!elems || !target || !q || !q1) {
        fprintf(stderr, "pinball loss test: FAIL (chronos_pinball_loss returned NULL leaf)\n");
        ggml_free(gctx);
        return 1;
    }
    // Verify the composed shapes are exactly what we expect.
    if (elems->ne[0] != H || elems->ne[1] != n_q || elems->ne[2] != B ||
        target->ne[0] != H || target->ne[1] != 1 || target->ne[2] != B ||
        q->ne[0] != 1 || q->ne[1] != n_q || q->ne[2] != 1 ||
        q1->ne[0] != 1 || q1->ne[1] != n_q || q1->ne[2] != 1) {
        fprintf(stderr, "pinball loss test: FAIL (unexpected composed shapes)\n");
        ggml_free(gctx);
        return 1;
    }
    ggml_set_output(elems);  // test-only: so we can read it back (the function itself does not)

    struct ggml_cgraph * gf = ggml_new_graph(gctx);
    ggml_build_forward_expand(gf, elems);

    // ---- allocate on a CPU backend ----
    ggml_backend_t backend = ggml_backend_cpu_init();
    if (!backend) { fprintf(stderr, "pinball loss test: FAIL (cpu_init NULL)\n"); ggml_free(gctx); return 1; }

    ggml_gallocr_t galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    if (!galloc || !ggml_gallocr_alloc_graph(galloc, gf)) {
        fprintf(stderr, "pinball loss test: FAIL (alloc graph)\n");
        if (galloc) { ggml_gallocr_free(galloc); }
        ggml_backend_free(backend);
        ggml_free(gctx);
        return 1;
    }

    // ---- upload host data ----
    ggml_backend_tensor_set(out_pred, h_pred.data(),   0, ggml_nbytes(out_pred));
    ggml_backend_tensor_set(target,   h_target.data(), 0, ggml_nbytes(target));
    ggml_backend_tensor_set(q,        h_q.data(),      0, ggml_nbytes(q));
    ggml_backend_tensor_set(q1,       h_q1.data(),     0, ggml_nbytes(q1));

    // ---- compute ----
    enum ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "pinball loss test: FAIL (graph_compute status=%d)\n", (int)st);
        ggml_gallocr_free(galloc);
        ggml_backend_free(backend);
        ggml_free(gctx);
        return 1;
    }

    // ---- read back + compare ----
    std::vector<float> got((size_t)H * n_q * B);
    ggml_backend_tensor_get(elems, got.data(), 0, ggml_nbytes(elems));

    double got_sum = 0.0;
    float  max_abs_diff = 0.0f;
    for (size_t k = 0; k < got.size(); k++) {
        got_sum += (double)got[k];
        float d = std::fabs(got[k] - oracle[k]);
        if (d > max_abs_diff) { max_abs_diff = d; }
    }
    double sum_diff = std::fabs(got_sum - oracle_sum);

    ggml_gallocr_free(galloc);
    ggml_backend_free(backend);
    ggml_free(gctx);

    if (max_abs_diff >= 1e-5f || sum_diff >= 1e-4) {
        fprintf(stderr,
                "pinball loss test: FAIL (max|elem diff|=%.3e, |sum diff|=%.3e; "
                "graph sum=%.6f oracle sum=%.6f)\n",
                (double)max_abs_diff, sum_diff, got_sum, oracle_sum);
        return 1;
    }

    printf("pinball loss test: OK (loss=%.6f, max|diff|=%.2e)\n", got_sum, (double)max_abs_diff);
    return 0;
}

// ---------------------------------------------------------------------------
// T6 — one-step training eval smoke (the optimizer-integration milestone)
//
// Builds the full chronos forward + pinball-loss graph at a small fixed shape,
// wires it through ggml_opt (AdamW, SUM loss, grad-clip via chronos_opt_init),
// runs TWO eval steps, and asserts:
//   - the reported loss is FINITE and > 0 on both steps, and
//   - a sampled trainable weight (final RMSNorm) changes across the AdamW step.
// Prints "train smoke: OK (...)" on success.  Requires a CPU-loaded model so the
// in-place AdamW weight update is observable.  Returns 0 on success, 1 on failure.
// ---------------------------------------------------------------------------
static int run_train_smoke(chronos_ctx * ctx) {
    // 1. Mark all weights trainable (PARAM) for the backward pass.
    const int n_marked = chronos_mark_params(ctx);
    if (n_marked <= 0) {
        fprintf(stderr, "train smoke: FAIL (chronos_mark_params marked %d tensors)\n", n_marked);
        return 1;
    }

    const chronos_hparams * hp = llama_chronos_hparams(ctx);
    if (!hp) { fprintf(stderr, "train smoke: FAIL (null hparams)\n"); return 1; }
    if (!ctx->output_norm_weight) {
        fprintf(stderr, "train smoke: FAIL (output_norm_weight not bound)\n");
        return 1;
    }

    // 2. Fixed train dims + synthetic request (B=2: 1 target + 1 past covariate,
    //    shared group so cross-series GroupSelfAttention is exercised).
    const int ctx_len = 64;
    const int horizon = 16;
    const int N       = ctx_len;

    std::vector<float> vals0(N), vals1(N);
    for (int i = 0; i < N; i++) {
        vals0[i] = std::sin(0.10f * (float)i) + 0.05f * (float)i;   // target
        vals1[i] = std::cos(0.07f * (float)i) * 2.0f + 1.0f;        // covariate
    }

    chronos_series series[2];
    memset(series, 0, sizeof(series));
    series[0].id = "target"; series[0].role = CHRONOS_ROLE_TARGET;
    series[0].values = vals0.data(); series[0].n_values = (size_t)N;
    series[1].id = "cov";    series[1].role = CHRONOS_ROLE_PAST_COVARIATE;
    series[1].values = vals1.data(); series[1].n_values = (size_t)N;

    int32_t group_ids[2] = {0, 0};
    chronos_request req;
    memset(&req, 0, sizeof(req));
    req.series         = series;
    req.n_series       = 2;
    req.horizon        = horizon;
    req.context_length = ctx_len;
    req.group_ids      = group_ids;

    // 3. ctx_compute (no_alloc, generously sized for forward + loss + backward +
    //    optimizer graphs) and a grads=true cgraph with a large node count.
    const size_t FWD_GRAPH_NODES = 8192;     // forward graph slots (>> needed for this shape)
    const size_t META_TENSORS    = 1u << 16; // 65536 tensor-overhead slots (covers 2 graph builds)
    struct ggml_init_params cparams = {
        /* mem_size   = */ META_TENSORS * ggml_tensor_overhead()
                           + 4 * ggml_graph_overhead_custom(FWD_GRAPH_NODES, /*grads=*/true),
        /* mem_buffer = */ nullptr,
        /* no_alloc   = */ true,
    };
    struct ggml_context * ctx_compute = ggml_init(cparams);
    if (!ctx_compute) { fprintf(stderr, "train smoke: FAIL (ggml_init NULL)\n"); return 1; }

    struct ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute, FWD_GRAPH_NODES, /*grads=*/true);

    // 4. Build forward graph + pinball loss subgraph.
    chronos_graph_inputs gi = chronos_build_forward(ctx_compute, gf, ctx, &req,
                                                    /*fixed_ctx_len=*/ctx_len,
                                                    /*fixed_horizon=*/horizon);
    struct ggml_tensor * target = nullptr, * q = nullptr, * q1 = nullptr;
    struct ggml_tensor * pinball = chronos_pinball_loss(ctx_compute, gi.out_pred, &target, &q, &q1);
    if (!pinball || !target || !q || !q1) {
        fprintf(stderr, "train smoke: FAIL (chronos_pinball_loss returned NULL)\n");
        ggml_free(ctx_compute);
        return 1;
    }

    const int64_t H   = gi.out_pred->ne[0];  // horizon_full
    const int64_t n_q = gi.out_pred->ne[1];  // num_quantiles
    const int64_t Bn  = gi.out_pred->ne[2];  // batch (== n_series)

    // 5. Training backend sched + ggml_opt context.
    ggml_backend_t cpu_fb = nullptr;
    ggml_backend_sched_t sched = chronos_create_train_sched(ctx, FWD_GRAPH_NODES * 4, &cpu_fb);
    if (!sched) {
        fprintf(stderr, "train smoke: FAIL (chronos_create_train_sched NULL)\n");
        ggml_free(ctx_compute);
        return 1;
    }

    chronos_train_cfg cfg;
    cfg.lr = 1e-4f;  // default fine-tune LR; AdamW still moves weights ~1e-4 >> the 1e-6 check

    ggml_opt_context_t opt = chronos_opt_init(sched, ctx_compute, gf, gi.l_feat_ctx, pinball, cfg);
    if (!opt) {
        fprintf(stderr, "train smoke: FAIL (chronos_opt_init NULL)\n");
        ggml_backend_sched_free(sched);
        if (cpu_fb) { ggml_backend_free(cpu_fb); }
        ggml_free(ctx_compute);
        return 1;
    }

    // Sample a trainable weight BEFORE any optimizer step (final RMSNorm weight is
    // reliably on the backward path and marked PARAM).
    struct ggml_tensor * sample_w = ctx->output_norm_weight;
    const int n_sample = (int)std::min<int64_t>(8, ggml_nelements(sample_w));
    std::vector<float> w_before(n_sample), w_after(n_sample);
    ggml_backend_tensor_get(sample_w, w_before.data(), 0, (size_t)n_sample * sizeof(float));

    // 6. Non-static wiring: prepare_alloc → reuse → alloc(backward=true).
    ggml_opt_prepare_alloc(opt, ctx_compute, gf, gi.l_feat_ctx, pinball);
    ggml_opt_set_reuse_graphs(opt, true);          // reuse the backward/opt graph for step 2
    ggml_opt_alloc(opt, /*backward=*/true);        // ALWAYS true
    if (ggml_opt_alloc_failed(opt)) {
        fprintf(stderr, "train smoke: FAIL (ggml_opt_alloc failed)\n");
        ggml_opt_free(opt);
        ggml_backend_sched_free(sched);
        if (cpu_fb) { ggml_backend_free(cpu_fb); }
        ggml_free(ctx_compute);
        return 1;
    }

    // Quantile leaves: q = native levels, q1 = 1 - q.
    std::vector<float> hq((size_t)n_q), hq1((size_t)n_q);
    for (int64_t i = 0; i < n_q; i++) { hq[i] = hp->quantiles[i]; hq1[i] = 1.0f - hp->quantiles[i]; }

    // Synthetic targets in NORMALIZED (pre-inverse-instance-norm) space: out_pred
    // lives there, so normalize each row's future value with that row's own
    // instance-norm loc/scale (+arcsinh).  target layout [H,1,B]: flat = h + H*b.
    std::vector<float> htarget((size_t)H * Bn, 0.0f);
    for (int64_t b = 0; b < Bn; b++) {
        const double loc = gi.loc[(size_t)b], scale = gi.scale[(size_t)b];
        for (int64_t h = 0; h < H; h++) {
            double fv = std::sin(0.10 * (double)(ctx_len + h)) + 0.05 * (double)(ctx_len + h);
            double v  = (fv - loc) / scale;
            if (hp->use_arcsinh) { v = std::asinh(v); }
            htarget[(size_t)h + (size_t)H * b] = (float)v;
        }
    }

    auto upload_inputs = [&]() {
        ggml_backend_tensor_set(gi.l_feat_ctx,   gi.pfc.data(),             0, ggml_nbytes(gi.l_feat_ctx));
        ggml_backend_tensor_set(gi.l_feat_fut,   gi.pff.data(),             0, ggml_nbytes(gi.l_feat_fut));
        ggml_backend_tensor_set(gi.l_time_mask,  gi.host_time_mask.data(),  0, ggml_nbytes(gi.l_time_mask));
        ggml_backend_tensor_set(gi.l_group_mask, gi.host_group_mask.data(), 0, ggml_nbytes(gi.l_group_mask));
        ggml_backend_tensor_set(gi.l_pos,        gi.host_pos.data(),        0, ggml_nbytes(gi.l_pos));
        ggml_backend_tensor_set(target,          htarget.data(),            0, ggml_nbytes(target));
        ggml_backend_tensor_set(q,               hq.data(),                 0, ggml_nbytes(q));
        ggml_backend_tensor_set(q1,              hq1.data(),                0, ggml_nbytes(q1));
    };
    upload_inputs();

    // Step 1.
    ggml_opt_result_t res1 = ggml_opt_result_init();
    ggml_opt_eval(opt, res1);
    if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "train smoke: optimizer compute failed (%d)\n",
                (int) ggml_opt_last_compute_status(opt));
        ggml_opt_result_free(res1);
        ggml_opt_free(opt);
        ggml_backend_sched_free(sched);
        if (cpu_fb) { ggml_backend_free(cpu_fb); }
        ggml_free(ctx_compute);
        return 1;
    }
    double loss1 = 0.0, unc1 = 0.0;
    ggml_opt_result_loss(res1, &loss1, &unc1);
    ggml_opt_result_free(res1);

    // Step 2 (reuse fast path; weights have changed → loss differs slightly).
    ggml_opt_alloc(opt, /*backward=*/true);
    upload_inputs();
    ggml_opt_result_t res2 = ggml_opt_result_init();
    ggml_opt_eval(opt, res2);
    if (ggml_opt_last_compute_status(opt) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "train smoke: optimizer compute failed (%d)\n",
                (int) ggml_opt_last_compute_status(opt));
        ggml_opt_result_free(res2);
        ggml_opt_free(opt);
        ggml_backend_sched_free(sched);
        if (cpu_fb) { ggml_backend_free(cpu_fb); }
        ggml_free(ctx_compute);
        return 1;
    }
    double loss2 = 0.0, unc2 = 0.0;
    ggml_opt_result_loss(res2, &loss2, &unc2);
    ggml_opt_result_free(res2);

    // Sample the weight AFTER the optimizer steps.
    ggml_backend_tensor_get(sample_w, w_after.data(), 0, (size_t)n_sample * sizeof(float));
    float max_dw = 0.0f;
    for (int i = 0; i < n_sample; i++) {
        max_dw = std::max(max_dw, std::fabs(w_after[i] - w_before[i]));
    }

    // Cleanup (order: opt → sched → cpu_fb → ctx_compute).
    ggml_opt_free(opt);
    ggml_backend_sched_free(sched);
    if (cpu_fb) { ggml_backend_free(cpu_fb); }
    ggml_free(ctx_compute);

    const bool loss_ok = std::isfinite(loss1) && loss1 > 0.0 &&
                         std::isfinite(loss2) && loss2 > 0.0;
    const bool dw_ok   = (max_dw > 1e-6f);
    if (!loss_ok || !dw_ok) {
        fprintf(stderr,
                "train smoke: FAIL (loss step1=%.6f step2=%.6f finite&positive=%d; "
                "max|dW|=%.3e weights-changed=%d)\n",
                loss1, loss2, (int)loss_ok, (double)max_dw, (int)dw_ok);
        return 1;
    }

    printf("train smoke: OK (loss step1=%.6f, step2=%.6f, max|dW|=%.3e, params=%d)\n",
           loss1, loss2, (double)max_dw, n_marked);
    return 0;
}

// ---------------------------------------------------------------------------
// T9 — bit-identical GGUF round-trip test
//
// 1. Forecast on a small fixed series → record F_base.
// 2. llama_chronos_save_to_file (no training; weights unchanged).
// 3. Reload from saved GGUF via llama_chronos_load_dev.
// 4. Forecast again → F_reload.
// 5. Assert F_reload == F_base bit-identically (max|diff| < 1e-6).
//    Catches any offset, type, or metadata bug in the saver.
// Returns 0 on success.
// ---------------------------------------------------------------------------
static int run_save_roundtrip(chronos_ctx * ctx,
                               const char  * out_path,
                               const char  * backend_name) {
    const int N_rt = 64;
    const int H_rt = 8;
    std::vector<float> rt_vals(N_rt);
    for (int i = 0; i < N_rt; i++) {
        rt_vals[i] = std::sin(0.15f * (float)i) * 3.0f + (float)i * 0.05f;
    }

    chronos_series rt_ser;
    memset(&rt_ser, 0, sizeof(rt_ser));
    rt_ser.id       = "rt_target";
    rt_ser.role     = CHRONOS_ROLE_TARGET;
    rt_ser.values   = rt_vals.data();
    rt_ser.n_values = (size_t)N_rt;

    chronos_request rt_req;
    memset(&rt_req, 0, sizeof(rt_req));
    rt_req.series         = &rt_ser;
    rt_req.n_series       = 1;
    rt_req.horizon        = H_rt;
    rt_req.context_length = N_rt;

    // Step 1: forecast with base model.
    chronos_result rt_base;
    memset(&rt_base, 0, sizeof(rt_base));
    if (llama_chronos_forecast(ctx, &rt_req, &rt_base) != 0) {
        fprintf(stderr, "save-roundtrip: FAIL (base forecast failed)\n");
        return 1;
    }
    const int     rt_n_q    = rt_base.n_quantiles;
    const int     rt_ns     = rt_base.n_series;
    const int     rt_h      = rt_base.horizon;
    const size_t  rt_n_vals = (size_t)rt_ns * rt_n_q * rt_h;

    // Step 2: save weights to file (no training).
    if (!llama_chronos_save_to_file(ctx, out_path)) {
        fprintf(stderr, "save-roundtrip: FAIL (llama_chronos_save_to_file failed)\n");
        llama_chronos_result_free(&rt_base);
        return 1;
    }

    // Step 3: reload from the saved file on the same backend.
    chronos_ctx * ctx2 = llama_chronos_load_dev(out_path, backend_name);
    if (!ctx2) {
        fprintf(stderr, "save-roundtrip: FAIL (reload from '%s' failed)\n", out_path);
        llama_chronos_result_free(&rt_base);
        return 1;
    }

    // Step 4: forecast with reloaded model.
    chronos_result rt_reload;
    memset(&rt_reload, 0, sizeof(rt_reload));
    if (llama_chronos_forecast(ctx2, &rt_req, &rt_reload) != 0) {
        fprintf(stderr, "save-roundtrip: FAIL (reload forecast failed)\n");
        llama_chronos_result_free(&rt_base);
        llama_chronos_free(ctx2);
        return 1;
    }

    // Step 5: assert bit-identical.
    const bool dims_ok = (rt_reload.n_series    == rt_ns &&
                          rt_reload.n_quantiles == rt_n_q &&
                          rt_reload.horizon     == rt_h);
    float max_diff = 0.0f;
    if (dims_ok) {
        for (size_t k = 0; k < rt_n_vals; k++) {
            float d = std::fabs(rt_reload.quantiles[k] - rt_base.quantiles[k]);
            if (d > max_diff) { max_diff = d; }
        }
    }

    llama_chronos_result_free(&rt_base);
    llama_chronos_result_free(&rt_reload);
    llama_chronos_free(ctx2);

    if (!dims_ok) {
        fprintf(stderr, "save-roundtrip: FAIL (result dimensions mismatch after reload)\n");
        return 1;
    }
    if (max_diff >= 1e-6f) {
        fprintf(stderr, "save-roundtrip: FAIL (max|diff|=%.3e >= 1e-6 — not bit-identical)\n",
                (double)max_diff);
        return 1;
    }
    printf("save-roundtrip: OK (max|diff|=%.2e)\n", (double)max_diff);
    return 0;
}

int main(int argc, char ** argv) {
    std::string model_path;
    std::string input_path;
    std::string inputs_path;     // --inputs FILE (multi-series, one per line of space-sep floats)
    std::vector<series_arg_entry> series_args;  // --series PATH:ROLE:GROUP (repeatable)
    std::string dump_stages_dir;
    std::string quantile_levels_csv;  // optional; comma-separated levels for --quantile-levels
    std::string group_ids_csv;   // optional; comma-separated group ids for --inputs mode
    std::string backend        = "cpu";  // --backend NAME (default: cpu)
    int         horizon        = 48;  // default per task brief
    int         context_length = 0;   // 0 => use model default (8192)
    bool        print_hparams  = false;
    bool        cross_learning = false;  // --cross-learning sets all group_ids to 0
    bool        list_backends  = false;  // --list-backends: enumerate and exit
    bool        count_trainable_params = false;  // --count-trainable-params
    bool        train_sched_smoke = false;  // --train-sched-smoke: T4 smoke test
    bool        pinball_test   = false;  // --pinball-test: T5 pinball loss vs host oracle
    bool        train_smoke    = false;  // --train-smoke: T6 one-step opt eval
    bool        train_overfit  = false;  // --train-overfit: T7 overfit-convergence proof
    bool        gradcheck      = false;  // --gradcheck: T8 finite-difference backward check
    std::string gradparity_backend;     // --gradparity BACKEND: P3-T3 GPU-vs-CPU parity smoke
    std::string save_roundtrip_path;    // --save-roundtrip PATH: T9 bit-identical round-trip test
    // T10 — training mode
    bool        do_train       = false; // --train
    std::string dataset_path;           // --dataset PATH
    std::string out_path;               // --out PATH (trained GGUF)
    int         train_epochs   = 0;     // --epochs INT (0 => use default)
    float       train_lr       = 0.0f;  // --lr FLOAT (0 => use default)
    float       train_eps      = 0.0f;  // --eps FLOAT (0 => use default 1e-2)
    int         train_batch    = 0;     // --batch INT (reserved)
    bool        help           = false;
    // Phase-3 Task 1: callback smoke test
    bool        train_cb_test        = false; // --train-cb-test
    int         cancel_after_epoch   = -1;    // --cancel-after-epoch K
    float       cb_holdout_fraction  = -1.0f; // --holdout-fraction F (<0 => flag absent)
    // Phase-3 Task 2: pre-serve GGUF validation gate
    std::string validate_against_path;        // --validate-against BASE.GGUF

    for (int i = 1; i < argc; i++) {
        const char * arg = argv[i];
        if ((strcmp(arg, "-m") == 0 || strcmp(arg, "--model") == 0) && i + 1 < argc) {
            model_path = argv[++i];
        } else if (strcmp(arg, "--print-hparams") == 0) {
            print_hparams = true;
        } else if (strcmp(arg, "--input") == 0 && i + 1 < argc) {
            input_path = argv[++i];
        } else if (strcmp(arg, "--inputs") == 0 && i + 1 < argc) {
            inputs_path = argv[++i];
        } else if (strcmp(arg, "--series") == 0 && i + 1 < argc) {
            // --series PATH:ROLE:GROUP (repeatable)
            series_arg_entry e;
            if (!parse_series_arg(argv[++i], e.path, e.role, e.group_id)) {
                return 1;
            }
            series_args.push_back(std::move(e));
        } else if (strcmp(arg, "--cross-learning") == 0) {
            cross_learning = true;
        } else if (strcmp(arg, "--group-ids") == 0 && i + 1 < argc) {
            group_ids_csv = argv[++i];
        } else if (strcmp(arg, "--horizon") == 0 && i + 1 < argc) {
            const char * hz_str = argv[++i];
            char * hz_end;
            long hz_val = strtol(hz_str, &hz_end, 10);
            if (hz_end == hz_str || *hz_end != '\0' || hz_val <= 0) {
                fprintf(stderr, "Error: --horizon requires a positive integer; got '%s'\n", hz_str);
                return 1;
            }
            horizon = (int)hz_val;
        } else if (strcmp(arg, "--context-length") == 0 && i + 1 < argc) {
            context_length = atoi(argv[++i]);
        } else if ((strcmp(arg, "--quantile-levels") == 0 || strcmp(arg, "--quantiles") == 0)
                   && i + 1 < argc) {
            quantile_levels_csv = argv[++i];
        } else if (strcmp(arg, "--dump-stages") == 0 && i + 1 < argc) {
            dump_stages_dir = argv[++i];
        } else if (strcmp(arg, "--backend") == 0 && i + 1 < argc) {
            backend = argv[++i];
        } else if (strcmp(arg, "--list-backends") == 0) {
            list_backends = true;
        } else if (strcmp(arg, "--count-trainable-params") == 0) {
            count_trainable_params = true;
        } else if (strcmp(arg, "--train-sched-smoke") == 0) {
            train_sched_smoke = true;
        } else if (strcmp(arg, "--pinball-test") == 0) {
            pinball_test = true;
        } else if (strcmp(arg, "--train-smoke") == 0) {
            train_smoke = true;
        } else if (strcmp(arg, "--train-overfit") == 0) {
            train_overfit = true;
        } else if (strcmp(arg, "--gradcheck") == 0) {
            gradcheck = true;
        } else if (strcmp(arg, "--gradparity") == 0 && i + 1 < argc) {
            gradparity_backend = argv[++i];
        } else if (strcmp(arg, "--save-roundtrip") == 0 && i + 1 < argc) {
            save_roundtrip_path = argv[++i];
        // T10 — training flags
        } else if (strcmp(arg, "--train") == 0) {
            do_train = true;
        } else if (strcmp(arg, "--dataset") == 0 && i + 1 < argc) {
            dataset_path = argv[++i];
        } else if (strcmp(arg, "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (strcmp(arg, "--epochs") == 0 && i + 1 < argc) {
            const char * ep_str = argv[++i];
            char * ep_end;
            long ep_val = strtol(ep_str, &ep_end, 10);
            if (ep_end == ep_str || *ep_end != '\0' || ep_val <= 0) {
                fprintf(stderr, "Error: --epochs requires a positive integer; got '%s'\n", ep_str);
                return 1;
            }
            train_epochs = (int)ep_val;
        } else if (strcmp(arg, "--lr") == 0 && i + 1 < argc) {
            const char * lr_str = argv[++i];
            char * lr_end;
            float lr_val = strtof(lr_str, &lr_end);
            if (lr_end == lr_str || *lr_end != '\0' || lr_val <= 0.0f || !std::isfinite(lr_val)) {
                fprintf(stderr, "Error: --lr requires a positive finite float; got '%s'\n", lr_str);
                return 1;
            }
            train_lr = lr_val;
        } else if (strcmp(arg, "--eps") == 0 && i + 1 < argc) {
            train_eps = (float)atof(argv[++i]);
        } else if (strcmp(arg, "--batch") == 0 && i + 1 < argc) {
            train_batch = atoi(argv[++i]);
        } else if (strcmp(arg, "--train-cb-test") == 0) {
            train_cb_test = true;
        } else if (strcmp(arg, "--cancel-after-epoch") == 0 && i + 1 < argc) {
            cancel_after_epoch = atoi(argv[++i]);
        } else if (strcmp(arg, "--holdout-fraction") == 0 && i + 1 < argc) {
            cb_holdout_fraction = (float)atof(argv[++i]);
        } else if (strcmp(arg, "--validate-against") == 0 && i + 1 < argc) {
            validate_against_path = argv[++i];
        } else if (strcmp(arg, "-h") == 0 || strcmp(arg, "--help") == 0) {
            help = true;
        } else {
            fprintf(stderr, "Unknown argument: %s\n", arg);
            print_usage(argv[0]);
            return 1;
        }
    }

    if (list_backends) {
        const size_t n_devs = ggml_backend_dev_count();
        printf("Available backends (%zu):\n", n_devs);
        for (size_t i = 0; i < n_devs; ++i) {
            ggml_backend_dev_t  dev  = ggml_backend_dev_get(i);
            ggml_backend_reg_t  reg  = ggml_backend_dev_backend_reg(dev);
            enum ggml_backend_dev_type dtype = ggml_backend_dev_type(dev);
            const char * type_str = "UNKNOWN";
            switch (dtype) {
                case GGML_BACKEND_DEVICE_TYPE_CPU:   type_str = "CPU";   break;
                case GGML_BACKEND_DEVICE_TYPE_GPU:   type_str = "GPU";   break;
                case GGML_BACKEND_DEVICE_TYPE_IGPU:  type_str = "iGPU";  break;
                case GGML_BACKEND_DEVICE_TYPE_ACCEL: type_str = "ACCEL"; break;
            }
            printf("  %-16s [%s]\n", ggml_backend_reg_name(reg), type_str);
        }
        return 0;
    }

    // Self-contained pinball-loss unit test — no model required.
    if (pinball_test) {
        return run_pinball_test();
    }

    if (help || model_path.empty()) {
        print_usage(argv[0]);
        return help ? 0 : 1;
    }

    // Phase-3 Task 2: --validate-against BASE.GGUF
    // The validate function loads both models internally (always on CPU), so we
    // handle this BEFORE the normal model load to avoid a redundant second load.
    if (!validate_against_path.empty()) {
        char err_buf[512] = {};
        bool ok = llama_chronos_validate_file(
                model_path.c_str(), validate_against_path.c_str(),
                err_buf, sizeof(err_buf));
        if (ok) {
            printf("VALIDATE ok\n");
            return 0;
        } else {
            printf("VALIDATE fail: %s\n", err_buf);
            return 1;
        }
    }

    // Load model
    chronos_ctx * ctx = llama_chronos_load_dev(model_path.c_str(), backend.c_str());
    if (!ctx) {
        fprintf(stderr, "Error: failed to load model from '%s'\n", model_path.c_str());
        return 1;
    }

    // T6 one-step training eval smoke (requires a loaded model; CPU recommended).
    if (train_smoke) {
        int rc = run_train_smoke(ctx);
        llama_chronos_free(ctx);
        return rc;
    }

    // T7 overfit-convergence proof (requires a loaded model; CPU recommended).
    if (train_overfit) {
        int rc = chronos_train_overfit(ctx);
        llama_chronos_free(ctx);
        return rc;
    }

    // T8 finite-difference gradient check (requires a CPU-loaded model).
    if (gradcheck) {
        int rc = chronos_gradcheck(ctx);
        llama_chronos_free(ctx);
        return rc;
    }

    // P3-T3 GPU-vs-CPU gradient parity smoke.
    // --backend cpu is recommended (ctx is the CPU reference); --gradparity BACKEND
    // loads a second context on BACKEND and compares analytic gradients element-wise.
    if (!gradparity_backend.empty()) {
        int rc = chronos_gradparity(ctx, gradparity_backend.c_str());
        llama_chronos_free(ctx);
        return rc;
    }

    // Phase-3 Task 1 — callback smoke test.
    // Builds the same synthetic overfit dataset as chronos_train_overfit, trains it
    // for --epochs N steps with a callback that:
    //   (a) prints "CB epoch <e> window <w> mean=<m> wl=<l>" per invocation, and
    //   (b) returns (epoch < cancel_after_epoch) to request cancellation after epoch K.
    // Prints "RESULT cancelled=<0|1> epochs_run=<n>" and exits with 0 on success.
    if (train_cb_test) {
        const int ctx_len = 64;
        const int horizon = 16;
        // With --holdout-fraction the series is extended so several sliding
        // windows exist (stride == horizon → 4 windows); the plain cb test
        // keeps the original single-window overfit dataset.
        const bool holdout_mode = (cb_holdout_fraction >= 0.0f);
        const int total   = holdout_mode ? (ctx_len + 4 * horizon) : (ctx_len + horizon);

        struct spec { const char * id; int role; int32_t grp; double a, freq, slope, off; };
        const spec specs[4] = {
            {"t0", CHRONOS_ROLE_TARGET,         0, 1.0,  0.10, 0.050,  0.0},
            {"t1", CHRONOS_ROLE_TARGET,         1, 2.0,  0.07, -0.030, 5.0},
            {"t2", CHRONOS_ROLE_TARGET,         2, 0.5,  0.20, 0.015, -2.0},
            {"c0", CHRONOS_ROLE_PAST_COVARIATE, 0, 1.5,  0.05, 0.000,  1.0},
        };

        // Storage for series values.
        std::vector<std::vector<float>> vals(4, std::vector<float>(total));
        for (int k = 0; k < 4; k++) {
            for (int i = 0; i < total; i++) {
                vals[k][i] = (float)(specs[k].off
                                     + specs[k].slope * (double)i
                                     + specs[k].a * std::sin(specs[k].freq * (double)i));
            }
        }

        struct chronos_train_series pub_series[4];
        for (int k = 0; k < 4; k++) {
            pub_series[k].id       = specs[k].id;
            pub_series[k].role     = specs[k].role;
            pub_series[k].dtype    = 0;
            pub_series[k].values   = vals[k].data();
            pub_series[k].n_values = (size_t)total;
            pub_series[k].future   = nullptr;
            pub_series[k].n_future = 0;
            pub_series[k].group_id = specs[k].grp;
        }

        struct chronos_train_params params = llama_chronos_train_default_params();
        params.context_length = ctx_len;
        params.horizon        = horizon;
        params.epochs         = (train_epochs > 0) ? train_epochs : 6;
        // Use a modest LR so the run is fast but still converges for the overfit case.
        if (train_lr > 0.0f) { params.lr = train_lr; }
        if (holdout_mode)    { params.holdout_fraction = cb_holdout_fraction; }

        const int n_epochs_req      = params.epochs;
        const int cancel_k          = (cancel_after_epoch >= 0) ? cancel_after_epoch : n_epochs_req;

        // Callback state (epochs_run tracks how many epoch-end callbacks fired).
        struct CbState {
            int cancel_k;
            int epochs_run;
        } state{ cancel_k, 0 };

        auto cb = [](void * ud, const struct chronos_train_progress * p) -> bool {
            CbState * s = static_cast<CbState *>(ud);
            printf("CB epoch %d window %d mean=%.6f wl=%.6f nw=%d eval=%.6f mpl=%.6f wpl=%.6f\n",
                   p->epoch, p->window,
                   p->mean_loss < 0.0 ? 0.0 : p->mean_loss,
                   p->last_window_loss < 0.0 ? 0.0 : p->last_window_loss,
                   p->n_windows,
                   p->eval_loss,
                   p->mean_loss_per_label,
                   p->last_window_loss_per_label);
            fflush(stdout);
            // Track epoch completions (end-of-epoch call: window == n_windows).
            if (p->window == p->n_windows) {
                s->epochs_run = p->epoch + 1;
            }
            // Cancel after epoch K: return false on any call once epoch >= cancel_k.
            return (p->epoch < s->cancel_k);
        };

        int rc = llama_chronos_train_cb(ctx, pub_series, 4, &params, cb, &state);
        const int cancelled = (rc == 2) ? 1 : 0;
        printf("RESULT cancelled=%d epochs_run=%d\n", cancelled, state.epochs_run);

        // Determinism fingerprint: forecast t0 with the trained weights and print
        // every quantile value.  Two runs with the same seed must print identical
        // FORECAST lines (guards "reporting-only": holdout/per-label reporting
        // must not change training dynamics).
        if (rc == 0) {
            chronos_series fp_ser;
            memset(&fp_ser, 0, sizeof(fp_ser));
            fp_ser.id       = "t0";
            fp_ser.role     = CHRONOS_ROLE_TARGET;
            fp_ser.values   = vals[0].data();
            fp_ser.n_values = (size_t)ctx_len;

            chronos_request fp_req;
            memset(&fp_req, 0, sizeof(fp_req));
            fp_req.series         = &fp_ser;
            fp_req.n_series       = 1;
            fp_req.horizon        = horizon;
            fp_req.context_length = ctx_len;

            chronos_result fp_res;
            memset(&fp_res, 0, sizeof(fp_res));
            if (llama_chronos_forecast(ctx, &fp_req, &fp_res) == 0) {
                const size_t n_vals = (size_t)fp_res.n_series * fp_res.n_quantiles * fp_res.horizon;
                printf("FORECAST");
                for (size_t k = 0; k < n_vals; k++) { printf(" %.9e", fp_res.quantiles[k]); }
                printf("\n");
                llama_chronos_result_free(&fp_res);
            } else {
                fprintf(stderr, "train-cb-test: post-train forecast failed (fingerprint skipped)\n");
            }
        }
        llama_chronos_free(ctx);
        // Return 0 whether the run completed or was cancelled (both are valid outcomes).
        return (rc == 0 || rc == 2) ? 0 : 1;
    }

    // T10 — fine-tuning via the PUBLIC training API.
    // Uses ONLY the public header functions (carry-forward a: no internal.h for --train).
    if (do_train) {
        if (dataset_path.empty()) {
            fprintf(stderr, "Error: --train requires --dataset <file>\n");
            llama_chronos_free(ctx);
            return 1;
        }
        if (out_path.empty()) {
            fprintf(stderr, "Error: --train requires --out <trained.gguf>\n");
            llama_chronos_free(ctx);
            return 1;
        }
        // Round-4: the inference path, --help, and the HTTP contract all cap the
        // horizon at 1024.  Training past that produces a contaminated objective
        // and writes a GGUF the inference path then refuses to serve — reject it
        // up front so --train and inference share one horizon contract.
        if (horizon < 1 || horizon > 1024) {
            fprintf(stderr, "Error: --horizon must be in [1,1024]; got %d\n", horizon);
            llama_chronos_free(ctx);
            return 1;
        }
        int rc = run_train(ctx,
                           dataset_path.c_str(),
                           out_path.c_str(),
                           context_length,
                           horizon,
                           train_epochs,
                           train_lr,
                           train_eps,
                           train_batch,
                           cb_holdout_fraction,
                           backend.c_str());
        llama_chronos_free(ctx);
        return rc;
    }

    // T9 bit-identical round-trip test (extracted to run_save_roundtrip above).
    if (!save_roundtrip_path.empty()) {
        int rc = run_save_roundtrip(ctx, save_roundtrip_path.c_str(), backend.c_str());
        llama_chronos_free(ctx);
        return rc;
    }

    if (count_trainable_params) {
        int n_bound  = llama_chronos_tensors_bound(ctx);
        int n_marked = chronos_mark_params(ctx);
        // If any tensor was non-F32, n_marked < n_bound and chronos_mark_params
        // already logged the skipped tensors to stderr.
        const char * all_f32 = (n_marked == n_bound) ? "yes" : "no";
        printf("trainable params: %d (all F32: %s)\n", n_marked, all_f32);
        llama_chronos_free(ctx);
        return 0;
    }

    // ------------------------------------------------------------------
    // T4 smoke test: create training backend sched, run a trivial graph
    // (c = a + b where a=3, b=5), assert c==8, print OK.
    // ------------------------------------------------------------------
    if (train_sched_smoke) {
        ggml_backend_t cpu_fallback = nullptr;
        ggml_backend_sched_t sched = chronos_create_train_sched(ctx, 2048, &cpu_fallback);
        if (!sched) {
            fprintf(stderr, "train sched smoke: FAIL (chronos_create_train_sched returned NULL)\n");
            llama_chronos_free(ctx);
            return 1;
        }

        // Build a trivial compute graph: c = a + b (F32 scalars)
        struct ggml_init_params gp = {
            /* mem_size   = */ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
            /* mem_buffer = */ nullptr,
            /* no_alloc   = */ true,
        };
        struct ggml_context * gctx = ggml_init(gp);
        if (!gctx) {
            fprintf(stderr, "train sched smoke: FAIL (ggml_init returned NULL)\n");
            ggml_backend_sched_free(sched);
            if (cpu_fallback) { ggml_backend_free(cpu_fallback); }
            llama_chronos_free(ctx);
            return 1;
        }

        struct ggml_tensor * a = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        struct ggml_tensor * b = ggml_new_tensor_1d(gctx, GGML_TYPE_F32, 1);
        struct ggml_tensor * c = ggml_add(gctx, a, b);
        ggml_set_name(a, "a");
        ggml_set_name(b, "b");
        ggml_set_name(c, "c");

        struct ggml_cgraph * gf = ggml_new_graph(gctx);
        ggml_build_forward_expand(gf, c);

        // Reserve memory for this graph shape
        bool ok = ggml_backend_sched_reserve(sched, gf);
        if (!ok) {
            fprintf(stderr, "train sched smoke: FAIL (ggml_backend_sched_reserve failed)\n");
            ggml_free(gctx);
            ggml_backend_sched_free(sched);
            if (cpu_fallback) { ggml_backend_free(cpu_fallback); }
            llama_chronos_free(ctx);
            return 1;
        }

        // Reset sched and allocate the graph
        ggml_backend_sched_reset(sched);
        ok = ggml_backend_sched_alloc_graph(sched, gf);
        if (!ok) {
            fprintf(stderr, "train sched smoke: FAIL (ggml_backend_sched_alloc_graph failed)\n");
            ggml_free(gctx);
            ggml_backend_sched_free(sched);
            if (cpu_fallback) { ggml_backend_free(cpu_fallback); }
            llama_chronos_free(ctx);
            return 1;
        }

        // Set inputs: a=3, b=5 (expected: c=8)
        float va = 3.0f;
        float vb = 5.0f;
        ggml_backend_tensor_set(a, &va, 0, sizeof(float));
        ggml_backend_tensor_set(b, &vb, 0, sizeof(float));

        // Compute
        enum ggml_status status = ggml_backend_sched_graph_compute(sched, gf);
        if (status != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "train sched smoke: FAIL (graph_compute status=%d)\n", (int)status);
            ggml_free(gctx);
            ggml_backend_sched_free(sched);
            if (cpu_fallback) { ggml_backend_free(cpu_fallback); }
            llama_chronos_free(ctx);
            return 1;
        }

        // Read back result
        float vc = 0.0f;
        ggml_backend_tensor_get(c, &vc, 0, sizeof(float));

        ggml_free(gctx);
        ggml_backend_sched_free(sched);
        if (cpu_fallback) { ggml_backend_free(cpu_fallback); }
        llama_chronos_free(ctx);

        if (vc != 8.0f) {
            fprintf(stderr, "train sched smoke: FAIL (expected c=8, got c=%g)\n", (double)vc);
            return 1;
        }
        printf("train sched smoke: OK\n");
        return 0;
    }

    if (print_hparams) {
        const chronos_hparams * hp = llama_chronos_hparams(ctx);

        printf("d_model=%d\n",              hp->d_model);
        printf("n_layers=%d\n",             hp->n_layers);
        printf("n_heads=%d\n",              hp->n_heads);
        printf("d_kv=%d\n",                 hp->d_kv);
        printf("d_ff=%d\n",                 hp->d_ff);
        printf("input_patch_size=%d\n",     hp->input_patch_size);
        printf("input_patch_stride=%d\n",   hp->input_patch_stride);
        printf("output_patch_size=%d\n",    hp->output_patch_size);
        printf("max_output_patches=%d\n",   hp->max_output_patches);
        printf("context_length=%d\n",       hp->context_length);
        printf("time_encoding_scale=%d\n",  hp->time_encoding_scale);
        printf("num_quantiles=%d\n",        hp->num_quantiles);
        printf("layer_norm_epsilon=%g\n",   (double)hp->layer_norm_epsilon);
        printf("instance_norm_eps=%g\n",    (double)hp->instance_norm_eps);
        printf("rope_theta=%g\n",           (double)hp->rope_theta);
        printf("use_arcsinh=%d\n",          (int)hp->use_arcsinh);
        printf("use_reg_token=%d\n",        (int)hp->use_reg_token);
        printf("reg_token_id=%d\n",         hp->reg_token_id);

        for (int i = 0; i < hp->num_quantiles && i < CHRONOS_MAX_QUANTILES; i++) {
            printf("quantiles[%d]=%g\n", i, (double)hp->quantiles[i]);
        }

        // Report the real count of tensors bound during load (from the context field, not formula)
        printf("tensors_bound=%d\n", llama_chronos_tensors_bound(ctx));
    }

    // ------------------------------------------------------------------
    // Forecast mode: --input / --inputs / --series required (or --dump-stages for debug)
    // ------------------------------------------------------------------
    if (!input_path.empty() || !inputs_path.empty() || !series_args.empty() || !dump_stages_dir.empty()) {
        // Storage that keeps all parsed float data alive for the duration of the call.
        // series_past_storage[i] = past values for series i
        // series_future_storage[i] = future values for series i (only populated for FUTURE_COVARIATE)
        std::vector<std::vector<float>> series_past_storage;
        std::vector<std::vector<float>> series_future_storage;
        // string storage for ids (must outlive series_vec)
        std::vector<std::string>        series_id_storage;

        std::vector<chronos_series>     series_vec;
        std::vector<int32_t>            gids;

        if (!series_args.empty()) {
            // --series PATH:ROLE:GROUP (repeatable, covariate-aware mode)
            series_past_storage.resize(series_args.size());
            series_future_storage.resize(series_args.size());
            series_id_storage.resize(series_args.size());

            for (size_t s = 0; s < series_args.size(); s++) {
                const series_arg_entry & e = series_args[s];

                std::ifstream fs(e.path);
                if (!fs.is_open()) {
                    fprintf(stderr, "Error: cannot open series file '%s'\n", e.path.c_str());
                    llama_chronos_free(ctx);
                    return 1;
                }

                // Line 1: past values (all roles)
                if (!read_float_line(fs, series_past_storage[s]) || series_past_storage[s].empty()) {
                    fprintf(stderr, "Error: series file '%s' has no past values\n", e.path.c_str());
                    llama_chronos_free(ctx);
                    return 1;
                }

                // Line 2: future values (FUTURE_COVARIATE only)
                if (e.role == CHRONOS_ROLE_FUTURE_COVARIATE) {
                    if (!read_float_line(fs, series_future_storage[s])) {
                        fprintf(stderr, "Error: FUTURE_COVARIATE file '%s' needs a 2nd line of future values\n",
                                e.path.c_str());
                        llama_chronos_free(ctx);
                        return 1;
                    }
                }

                // Build id from filename basename
                std::string base = e.path;
                size_t slash = base.find_last_of("/\\");
                if (slash != std::string::npos) { base = base.substr(slash + 1); }
                size_t dot = base.rfind('.');
                if (dot != std::string::npos) { base = base.substr(0, dot); }
                series_id_storage[s] = base + "_" + std::to_string(s);

                chronos_series ser;
                ser.id           = series_id_storage[s].c_str();
                ser.role         = e.role;
                ser.values       = series_past_storage[s].data();
                ser.n_values     = series_past_storage[s].size();
                ser.future_values = series_future_storage[s].empty()
                                   ? nullptr
                                   : series_future_storage[s].data();
                ser.n_future     = series_future_storage[s].size();
                series_vec.push_back(ser);
                gids.push_back(e.group_id);
            }

            if (cross_learning) {
                for (auto & g : gids) { g = 0; }
            }

            fprintf(stderr, "Loaded %zu covariate series via --series\n", series_args.size());

        } else if (!inputs_path.empty()) {
            // Multi-series mode: --inputs FILE (all TARGET, distinct ids per series)
            std::vector<std::vector<float>> multi_values;
            if (!read_multi_series(inputs_path, multi_values)) {
                llama_chronos_free(ctx);
                return 1;
            }
            if (multi_values.empty()) {
                fprintf(stderr, "Error: inputs file '%s' has no series\n", inputs_path.c_str());
                llama_chronos_free(ctx);
                return 1;
            }
            series_past_storage = std::move(multi_values);
            series_id_storage.resize(series_past_storage.size());
            series_future_storage.resize(series_past_storage.size());
            series_vec.resize(series_past_storage.size());
            for (size_t s = 0; s < series_past_storage.size(); s++) {
                // Task-5 Minor: distinct id per series instead of all "target"
                series_id_storage[s] = "series_" + std::to_string(s);
                series_vec[s].id            = series_id_storage[s].c_str();
                series_vec[s].role          = CHRONOS_ROLE_TARGET;
                series_vec[s].values        = series_past_storage[s].data();
                series_vec[s].n_values      = series_past_storage[s].size();
                series_vec[s].future_values = nullptr;
                series_vec[s].n_future      = 0;
            }
            gids.resize(series_past_storage.size());
            if (cross_learning) {
                for (auto & g : gids) { g = 0; }
            } else if (!group_ids_csv.empty()) {
                // Parse --group-ids CSV (e.g. "0,0,1,1") into gids.
                const char * p = group_ids_csv.c_str();
                size_t       n = 0;
                while (*p) {
                    while (*p == ' ' || *p == '\t') { p++; }
                    if (*p == '\0') { break; }
                    char * end;
                    int32_t gid = (int32_t)strtol(p, &end, 10);
                    if (end == p) {
                        fprintf(stderr, "Error: --group-ids: non-integer token '%s'\n", p);
                        llama_chronos_free(ctx);
                        return 1;
                    }
                    if (n >= gids.size()) {
                        fprintf(stderr, "Error: --group-ids: more ids (%zu+) than series (%zu)\n",
                                n + 1, gids.size());
                        llama_chronos_free(ctx);
                        return 1;
                    }
                    gids[n++] = gid;
                    p = end;
                    while (*p == ',' || *p == ' ') { p++; }
                }
                if (n != gids.size()) {
                    fprintf(stderr, "Error: --group-ids: expected %zu ids, got %zu\n",
                            gids.size(), n);
                    llama_chronos_free(ctx);
                    return 1;
                }
            } else {
                for (size_t s = 0; s < gids.size(); s++) { gids[s] = (int32_t)s; }
            }
            fprintf(stderr, "Loaded %zu series from '%s'%s\n",
                    series_past_storage.size(), inputs_path.c_str(),
                    cross_learning ? " (cross-learning: all group_ids=0)" : "");
        } else {
            // Single-series mode: --input FILE (existing path)
            if (input_path.empty()) {
                fprintf(stderr, "Error: --input, --inputs, or --series is required when --dump-stages is specified\n");
                llama_chronos_free(ctx);
                return 1;
            }
            series_past_storage.resize(1);
            series_id_storage.resize(1);
            series_future_storage.resize(1);
            if (!read_series(input_path, series_past_storage[0])) {
                llama_chronos_free(ctx);
                return 1;
            }
            if (series_past_storage[0].empty()) {
                fprintf(stderr, "Error: series file '%s' is empty\n", input_path.c_str());
                llama_chronos_free(ctx);
                return 1;
            }
            fprintf(stderr, "Loaded %zu time-series values from '%s'\n",
                    series_past_storage[0].size(), input_path.c_str());
            series_id_storage[0] = "target";
            chronos_series ser;
            ser.id            = series_id_storage[0].c_str();
            ser.role          = CHRONOS_ROLE_TARGET;
            ser.values        = series_past_storage[0].data();
            ser.n_values      = series_past_storage[0].size();
            ser.future_values = nullptr;
            ser.n_future      = 0;
            series_vec.push_back(ser);
            gids.push_back(0);  // single series, group 0
        }

        if (horizon <= 0) {
            fprintf(stderr, "Error: --horizon must be a positive integer (default: 48)\n");
            llama_chronos_free(ctx);
            return 1;
        }

        // Parse --quantile-levels CSV (e.g. "0.1,0.5,0.9")
        std::vector<float> req_q_levels;
        if (!quantile_levels_csv.empty()) {
            const char * p = quantile_levels_csv.c_str();
            while (*p != '\0') {
                while (*p == ',' || *p == ' ') { p++; }
                if (*p == '\0') { break; }
                char * end;
                float v = strtof(p, &end);
                if (end == p) {
                    fprintf(stderr, "Error: invalid value in --quantile-levels: '%s'\n", p);
                    return 1;
                }
                if (v < 0.0f || v > 1.0f) {
                    fprintf(stderr, "Error: --quantile-levels value %g is outside [0,1]\n", (double)v);
                    return 1;
                }
                req_q_levels.push_back(v);
                p = end;
            }
        }

        chronos_request req;
        memset(&req, 0, sizeof(req));
        req.series          = series_vec.data();
        req.n_series        = (int)series_vec.size();
        req.horizon         = horizon;
        req.context_length  = context_length;
        req.quantile_levels   = req_q_levels.empty() ? nullptr : req_q_levels.data();
        req.n_quantile_levels = req_q_levels.size();
        // Provide group_ids whenever there are multiple series OR when --series explicitly specified
        // groups (even for a single series, since the group_id assignment matters for covariate tasks).
        req.group_ids       = (series_vec.size() > 1 || !series_args.empty())
                              ? gids.data() : nullptr;
        req.dump_dir        = dump_stages_dir.empty() ? nullptr : dump_stages_dir.c_str();

        chronos_result result;
        memset(&result, 0, sizeof(result));

        int rc = llama_chronos_forecast(ctx, &req, &result);
        if (rc != 0) {
            fprintf(stderr, "Error: forecast failed with code %d\n", rc);
            llama_chronos_free(ctx);
            return rc;
        }

        // ------------------------------------------------------------------
        // Emit forecast JSON to stdout.
        //
        // Schema:
        //   {
        //     "horizon": H,
        //     "quantile_levels": [0.01, ..., 0.99],   // native 21 levels
        //     "forecasts": [
        //       {
        //         "id": "target",
        //         "quantiles": { "0.1": [...], "0.5": [...], ... },
        //         "median": [...]     // q=0.5 row (native index 10)
        //       }
        //     ]
        //   }
        //
        // result.quantiles layout: [n_series * n_quantiles * horizon], row-major (s,q,h)
        // Element (s, q, h): ((s)*n_q + q)*horizon + h
        // ------------------------------------------------------------------
        {
            const int H   = result.horizon;
            const int n_q = result.n_quantiles;

            // Helper: print a JSON float (compact, no trailing zeros)
            auto emit_float = [](float v) {
                if (!std::isfinite(v)) {
                    printf("null");
                } else {
                    // Use enough precision for round-trip float32
                    printf("%.7g", (double)v);
                }
            };

            // Helper: print a JSON float array on one line
            auto emit_float_array = [&](const float * data, int len) {
                printf("[");
                for (int i = 0; i < len; i++) {
                    if (i > 0) { printf(","); }
                    emit_float(data[i]);
                }
                printf("]");
            };

            printf("{");
            printf("\"horizon\":%d,", H);

            // quantile_levels array
            printf("\"quantile_levels\":");
            emit_float_array(result.quantile_levels, n_q);
            printf(",");

            printf("\"forecasts\":[");

            // Build target_rows: indices into req.series for role==TARGET, in order.
            // result.n_series == n_targets from the engine; output index s maps to
            // req.series[target_rows[s]].id (not req.series[s].id, which is wrong when
            // covariates precede targets in the series list).
            std::vector<int> target_rows_cli;
            for (int sr = 0; sr < (int)req.n_series; sr++) {
                if (req.series[sr].role == CHRONOS_ROLE_TARGET) {
                    target_rows_cli.push_back(sr);
                }
            }

            // One entry per TARGET series
            for (int s = 0; s < result.n_series; s++) {
                if (s > 0) { printf(","); }
                printf("{");
                // id: map output index s → the s-th TARGET series in the request
                const char * sid = "target";
                if (req.series && s < (int)target_rows_cli.size() &&
                    req.series[target_rows_cli[s]].id) {
                    sid = req.series[target_rows_cli[s]].id;
                }
                printf("\"id\":\"%s\",", sid);

                // quantiles object: key = stringified level, value = array of H
                printf("\"quantiles\":{");
                for (int q = 0; q < n_q; q++) {
                    if (q > 0) { printf(","); }
                    // Format quantile level key (e.g. 0.01, 0.5, 0.99)
                    // Use %.2g to get compact form: "0.1", "0.5", "0.99"
                    // But some levels need more digits (e.g. 0.01, 0.99)
                    char key_buf[16];
                    snprintf(key_buf, sizeof(key_buf), "%.4g", (double)result.quantile_levels[q]);
                    printf("\"%s\":", key_buf);
                    const float * row_start = result.quantiles + ((size_t)s * n_q + q) * H;
                    emit_float_array(row_start, H);
                }
                printf("}");

                // median: only emit when a level within 1e-4 of 0.5 exists in result.quantile_levels
                // (when custom quantile_levels exclude 0.5, omit "median" rather than emitting wrong data)
                int median_idx = -1;
                for (int q = 0; q < n_q; q++) {
                    if (std::fabs(result.quantile_levels[q] - 0.5f) < 1e-4f) {
                        median_idx = q;
                        break;
                    }
                }
                if (median_idx >= 0) {
                    printf(",\"median\":");
                    const float * med_start = result.quantiles + ((size_t)s * n_q + median_idx) * H;
                    emit_float_array(med_start, H);
                }

                // mean: native q=0.5 column from result.mean (always populated,
                // independent of requested quantile_levels).
                if (result.mean) {
                    printf(",\"mean\":");
                    emit_float_array(result.mean + (size_t)s * H, H);
                }

                printf("}");
            }

            printf("]}\n");
        }

        llama_chronos_result_free(&result);
    }

    llama_chronos_free(ctx);
    return 0;
}
