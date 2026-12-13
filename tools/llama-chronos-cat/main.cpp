// Llama Chronos-2 categorical encoder CLI
//
// Reads a text-format encoding request from a file (given as the sole argument,
// or from stdin if no argument) and writes the encoded float arrays to stdout.
//
// This binary exists solely for the C++↔Python unit tests so the tests can
// exercise the C++ encoder without pybind/FFI.
//
// ============================================================
// EXISTING MODES: ordinal / target
// (pre-computed integer codes in; float32 encoded arrays out)
// ============================================================
//
// Input format (one key-value pair per line):
//   mode         <ordinal|target>
//   n_items      <int>
//   n_real       <int>
//   n_past       <int>
//   past_id_codes    <space-separated ints>
//   past_cat_codes   <space-separated ints>
//   past_target      <space-separated floats/"nan">   (required for mode=target only)
//   n_future     <int>
//   future_id_codes  <space-separated ints>           (omit when n_future==0)
//   future_cat_codes <space-separated ints>           (omit when n_future==0)
//
// Output:
//   encoded_past     <space-separated floats/"nan">
//   encoded_future   <space-separated floats/"nan">   (only when n_future > 0)
//
// ============================================================
// NEW MODES: derive / derive_ordinal / derive_target
// (raw strings in; derive pandas-compatible integer codes then optionally encode)
// ============================================================
//
// Input format (key-value pairs + value blocks):
//   mode           <derive|derive_ordinal|derive_target>
//   n_items        <int>           # required for derive_target (default 1)
//   n_future       <int>           # default 0
//   past_id_codes  <ints>          # required for derive_target
//   future_id_codes <ints>         # required for derive_target when n_future > 0
//   past_target    <floats/"nan">  # required for derive_target
//   past_values_begin <n_past>     # starts a string-value block for past
//   <n_past lines, each: "0" for NULL/missing OR "1 <verbatim string value>">
//   # "1 " (one space then end) = empty string ""; "1 apple" = "apple"
//   past_values_end
//   future_values_begin <n_future> # starts a string-value block for future
//   <n_future lines>
//   future_values_end              # (omit the whole future block when n_future==0)
//
// Output (derive):
//   n_real <int>
//   past_codes <space-separated ints>
//   future_codes <space-separated ints>  (only when n_future > 0)
//
// Output (derive_ordinal):
//   n_real <int>
//   past_codes <space-separated ints>
//   future_codes <space-separated ints>  (only when n_future > 0)
//   encoded_past <space-separated floats/"nan">
//   encoded_future <space-separated floats/"nan">  (only when n_future > 0)
//
// Output (derive_target):
//   n_real <int>
//   past_codes <space-separated ints>
//   future_codes <space-separated ints>  (only when n_future > 0)
//   encoded_past <space-separated floats/"nan">
//   encoded_future <space-separated floats/"nan">  (only when n_future > 0)
//
// Exit codes: 0 = success, 1 = parse/logic error.

#include "llama-chronos-categorical.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void print_usage(const char * prog) {
    fprintf(stderr,
            "Usage: %s [<request-file>]\n"
            "\n"
            "Encode a categorical covariate column using ordinal, target, or string-derive encoding.\n"
            "Modes: ordinal, target (pre-computed codes in) / derive, derive_ordinal, derive_target (strings in).\n"
            "Reads the encoding request from <request-file> or stdin.\n"
            "Writes encoded results to stdout.\n",
            prog);
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

// Parse all ints from `line` after skipping the first token (the key name).
static std::vector<int> parse_int_list(const std::string & line) {
    std::istringstream ss(line);
    std::string key;
    ss >> key;
    std::vector<int> out;
    int v;
    while (ss >> v) { out.push_back(v); }
    return out;
}

// Parse all floats (including "nan") from `line` after the key token.
static std::vector<float> parse_float_list(const std::string & line) {
    std::istringstream ss(line);
    std::string key;
    ss >> key;
    std::vector<float> out;
    std::string tok;
    while (ss >> tok) {
        if (tok == "nan" || tok == "NaN" || tok == "NAN") {
            out.push_back(std::numeric_limits<float>::quiet_NaN());
        } else {
            out.push_back(std::stof(tok));
        }
    }
    return out;
}

// Write a float row to stdout.
static void write_float_row(const char * label, const float * arr, int n) {
    printf("%s", label);
    for (int i = 0; i < n; i++) {
        if (std::isnan(arr[i])) {
            printf(" nan");
        } else {
            printf(" %.9g", arr[i]);
        }
    }
    printf("\n");
}

// Write an int row to stdout.
static void write_int_row(const char * label, const int * arr, int n) {
    printf("%s", label);
    for (int i = 0; i < n; i++) {
        printf(" %d", arr[i]);
    }
    printf("\n");
}

// ---------------------------------------------------------------------------
// Parse a string-value block from a stream.
//
// The caller has already consumed the "past_values_begin <N>" or
// "future_values_begin <N>" header line.  This function reads `count` lines
// from `in`, each of the form:
//   "0"          → NULL (missing)
//   "1 <string>" → the string after the first space (may be empty if just "1 ")
// Returns the decoded strings (using std::optional<std::string> to represent NULL).
// ---------------------------------------------------------------------------
static std::vector<std::optional<std::string>>
parse_string_block(std::istream & in, int count, const std::string & end_marker) {
    std::vector<std::optional<std::string>> result;
    result.reserve(count);

    std::string line;
    int read = 0;
    while (read < count && std::getline(in, line)) {
        if (line.empty()) {
            // Empty line is not a valid entry — skip
            // (shouldn't happen in well-formed input)
            continue;
        }
        if (line[0] == '0' && (line.size() == 1 || line[1] == '\r')) {
            result.emplace_back(std::nullopt);
        } else if (line[0] == '1') {
            // Everything after "1 " is the verbatim value.  "1 " alone = "".
            std::string val;
            if (line.size() >= 2 && line[1] == ' ') {
                val = line.substr(2);
            }
            // Strip trailing \r (Windows line endings)
            if (!val.empty() && val.back() == '\r') {
                val.pop_back();
            }
            result.emplace_back(std::move(val));
        } else {
            fprintf(stderr, "Error: unexpected string-block line (expected '0' or '1 ...'): '%s'\n",
                    line.c_str());
            throw std::runtime_error("bad string-block line");
        }
        ++read;
    }

    // Consume the end marker line
    while (std::getline(in, line)) {
        // Strip trailing \r
        if (!line.empty() && line.back() == '\r') { line.pop_back(); }
        if (line == end_marker) { break; }
        // Skip blank lines before the end marker
        if (!line.empty()) {
            fprintf(stderr, "Error: expected '%s', got '%s'\n", end_marker.c_str(), line.c_str());
            throw std::runtime_error("missing end marker");
        }
    }

    if ((int)result.size() != count) {
        fprintf(stderr, "Error: string block expected %d entries, got %d\n",
                count, (int)result.size());
        throw std::runtime_error("wrong block count");
    }
    return result;
}

// ---------------------------------------------------------------------------
// Run the existing ordinal/target modes (pre-computed integer codes in)
// ---------------------------------------------------------------------------
static int run_existing_modes(std::istream & in, const std::string & initial_mode) {
    std::string mode = initial_mode;
    int n_items  = -1;
    int n_real   = -1;
    int n_past   = -1;
    int n_future = -1;
    std::vector<int>   past_id_codes;
    std::vector<int>   past_cat_codes;
    std::vector<float> past_target;
    std::vector<int>   future_id_codes;
    std::vector<int>   future_cat_codes;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') { continue; }

        std::string key;
        {
            std::istringstream ss(line);
            ss >> key;
        }

        if (key == "mode") {
            std::istringstream ss(line); ss >> key >> mode;
        } else if (key == "n_items") {
            std::istringstream ss(line); ss >> key >> n_items;
        } else if (key == "n_real") {
            std::istringstream ss(line); ss >> key >> n_real;
        } else if (key == "n_past") {
            std::istringstream ss(line); ss >> key >> n_past;
        } else if (key == "n_future") {
            std::istringstream ss(line); ss >> key >> n_future;
        } else if (key == "past_id_codes") {
            past_id_codes   = parse_int_list(line);
        } else if (key == "past_cat_codes") {
            past_cat_codes  = parse_int_list(line);
        } else if (key == "past_target") {
            past_target     = parse_float_list(line);
        } else if (key == "future_id_codes") {
            future_id_codes  = parse_int_list(line);
        } else if (key == "future_cat_codes") {
            future_cat_codes = parse_int_list(line);
        }
    }

    if (mode != "ordinal" && mode != "target") {
        fprintf(stderr, "Error: mode must be 'ordinal' or 'target' (got '%s')\n", mode.c_str());
        return 1;
    }
    if (n_items <= 0 || n_real < 0 || n_past < 0 || n_future < 0) {
        fprintf(stderr, "Error: n_items, n_real, n_past, n_future must be specified (non-negative)\n");
        return 1;
    }
    if ((int)past_id_codes.size()  != n_past) {
        fprintf(stderr, "Error: past_id_codes length %d != n_past %d\n",
                (int)past_id_codes.size(), n_past);
        return 1;
    }
    if ((int)past_cat_codes.size() != n_past) {
        fprintf(stderr, "Error: past_cat_codes length %d != n_past %d\n",
                (int)past_cat_codes.size(), n_past);
        return 1;
    }
    if (mode == "target") {
        if ((int)past_target.size() != n_past) {
            fprintf(stderr, "Error: past_target length %d != n_past %d\n",
                    (int)past_target.size(), n_past);
            return 1;
        }
    }
    if (n_future > 0) {
        if ((int)future_id_codes.size()  != n_future) {
            fprintf(stderr, "Error: future_id_codes length %d != n_future %d\n",
                    (int)future_id_codes.size(), n_future);
            return 1;
        }
        if ((int)future_cat_codes.size() != n_future) {
            fprintf(stderr, "Error: future_cat_codes length %d != n_future %d\n",
                    (int)future_cat_codes.size(), n_future);
            return 1;
        }
    }

    std::vector<float> out_past(n_past);
    std::vector<float> out_future(n_future);

    const int * fid  = n_future > 0 ? future_id_codes.data()  : nullptr;
    const int * fcc  = n_future > 0 ? future_cat_codes.data() : nullptr;
    float     * fout = n_future > 0 ? out_future.data()       : nullptr;

    if (mode == "ordinal") {
        chronos_cat_encode_ordinal(
            past_cat_codes.data(),  n_past,
            fcc,                    n_future,
            n_real,
            out_past.data(),
            fout);
    } else {
        const int    n_categories = n_real + 1;
        const double smooth       = 1.0;
        chronos_cat_encode_target(
            past_id_codes.data(),
            past_cat_codes.data(),
            past_target.data(),
            n_past,
            n_items,
            n_categories,
            smooth,
            fid,
            n_future,
            fcc,
            out_past.data(),
            fout);
    }

    write_float_row("encoded_past", out_past.data(), n_past);
    if (n_future > 0) {
        write_float_row("encoded_future", out_future.data(), n_future);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Run derive / derive_ordinal / derive_target modes
// ---------------------------------------------------------------------------
static int run_derive_modes(std::istream & in, const std::string & initial_mode) {
    std::string mode = initial_mode;

    // Scalar parameters with defaults
    int n_items  = 1;
    int n_future = 0;

    // Optional arrays (for derive_target)
    std::vector<int>   past_id_codes;
    std::vector<int>   future_id_codes;
    std::vector<float> past_target;

    // String-value blocks (filled when we encounter the block headers)
    std::vector<std::optional<std::string>> past_strings;
    std::vector<std::optional<std::string>> future_strings;
    int n_past = -1;

    std::string line;
    try {
        while (std::getline(in, line)) {
            if (line.empty() || line[0] == '#') { continue; }
            // Strip trailing \r
            if (!line.empty() && line.back() == '\r') { line.pop_back(); }

            std::string key;
            {
                std::istringstream ss(line);
                ss >> key;
            }

            if (key == "mode") {
                std::istringstream ss(line); ss >> key >> mode;
            } else if (key == "n_items") {
                std::istringstream ss(line); ss >> key >> n_items;
            } else if (key == "n_future") {
                std::istringstream ss(line); ss >> key >> n_future;
            } else if (key == "past_id_codes") {
                past_id_codes = parse_int_list(line);
            } else if (key == "future_id_codes") {
                future_id_codes = parse_int_list(line);
            } else if (key == "past_target") {
                past_target = parse_float_list(line);
            } else if (key.rfind("past_values_begin", 0) == 0) {
                // "past_values_begin <N>"
                int cnt = 0;
                std::istringstream ss(line); ss >> key >> cnt;
                n_past = cnt;
                past_strings = parse_string_block(in, cnt, "past_values_end");
            } else if (key.rfind("future_values_begin", 0) == 0) {
                // "future_values_begin <N>"
                int cnt = 0;
                std::istringstream ss(line); ss >> key >> cnt;
                future_strings = parse_string_block(in, cnt, "future_values_end");
                if (n_future == 0 && cnt > 0) { n_future = cnt; }
            }
            // unknown keys silently ignored
        }
    } catch (const std::exception & e) {
        fprintf(stderr, "Error parsing derive input: %s\n", e.what());
        return 1;
    }

    // Validate
    if (mode != "derive" && mode != "derive_ordinal" && mode != "derive_target") {
        fprintf(stderr, "Error: unrecognised derive mode '%s'\n", mode.c_str());
        return 1;
    }
    if (n_past < 0 || past_strings.empty()) {
        fprintf(stderr, "Error: past_values_begin block is required\n");
        return 1;
    }
    if ((int)past_strings.size() != n_past) {
        fprintf(stderr, "Error: past block size mismatch (%d vs n_past=%d)\n",
                (int)past_strings.size(), n_past);
        return 1;
    }
    if ((int)future_strings.size() != n_future) {
        fprintf(stderr, "Error: future block size %d != n_future %d\n",
                (int)future_strings.size(), n_future);
        return 1;
    }

    // For derive_target, validate id codes and target
    if (mode == "derive_target") {
        // Default id codes: all zeros (single item)
        if (past_id_codes.empty()) {
            past_id_codes.assign(n_past, 0);
        }
        if ((int)past_id_codes.size() != n_past) {
            fprintf(stderr, "Error: past_id_codes length %d != n_past %d\n",
                    (int)past_id_codes.size(), n_past);
            return 1;
        }
        if (n_future > 0 && future_id_codes.empty()) {
            future_id_codes.assign(n_future, 0);
        }
        if (n_future > 0 && (int)future_id_codes.size() != n_future) {
            fprintf(stderr, "Error: future_id_codes length %d != n_future %d\n",
                    (int)future_id_codes.size(), n_future);
            return 1;
        }
        if (past_target.empty()) {
            // Default: all zeros (valid but uninformative)
            past_target.assign(n_past, 0.0f);
        }
        if ((int)past_target.size() != n_past) {
            fprintf(stderr, "Error: past_target length %d != n_past %d\n",
                    (int)past_target.size(), n_past);
            return 1;
        }
    }

    // Build const char* arrays for derive_codes
    std::vector<const char *> past_ptrs(n_past);
    for (int i = 0; i < n_past; i++) {
        past_ptrs[i] = past_strings[i].has_value() ? past_strings[i]->c_str() : nullptr;
    }
    std::vector<const char *> future_ptrs(n_future);
    for (int i = 0; i < n_future; i++) {
        future_ptrs[i] = future_strings[i].has_value() ? future_strings[i]->c_str() : nullptr;
    }

    // Derive codes
    std::vector<int> past_codes(n_past);
    std::vector<int> future_codes(n_future);

    const int n_real = chronos_cat_derive_codes(
        past_ptrs.data(),   n_past,
        n_future > 0 ? future_ptrs.data() : nullptr, n_future,
        past_codes.data(),
        n_future > 0 ? future_codes.data() : nullptr);

    // Always emit n_real + codes
    printf("n_real %d\n", n_real);
    write_int_row("past_codes", past_codes.data(), n_past);
    if (n_future > 0) {
        write_int_row("future_codes", future_codes.data(), n_future);
    }

    if (mode == "derive") {
        return 0;
    }

    // derive_ordinal or derive_target: also run the encoder
    std::vector<float> out_past(n_past);
    std::vector<float> out_future(n_future);

    const int * fcc  = n_future > 0 ? future_codes.data() : nullptr;
    float     * fout = n_future > 0 ? out_future.data()   : nullptr;

    if (mode == "derive_ordinal") {
        chronos_cat_encode_ordinal(
            past_codes.data(),  n_past,
            fcc,                n_future,
            n_real,
            out_past.data(),
            fout);
    } else {
        // derive_target
        const int    n_categories = n_real + 1;
        const double smooth       = 1.0;
        const int *  fid          = n_future > 0 ? future_id_codes.data() : nullptr;
        chronos_cat_encode_target(
            past_id_codes.data(),
            past_codes.data(),
            past_target.data(),
            n_past,
            n_items,
            n_categories,
            smooth,
            fid,
            n_future,
            fcc,
            out_past.data(),
            fout);
    }

    write_float_row("encoded_past", out_past.data(), n_past);
    if (n_future > 0) {
        write_float_row("encoded_future", out_future.data(), n_future);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
    if (argc > 2) {
        print_usage(argv[0]);
        return 1;
    }

    std::istream * in_ptr = &std::cin;
    std::ifstream  file_stream;
    if (argc == 2) {
        if (std::strcmp(argv[1], "-h") == 0 || std::strcmp(argv[1], "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        }
        file_stream.open(argv[1]);
        if (!file_stream.is_open()) {
            fprintf(stderr, "Error: cannot open file '%s'\n", argv[1]);
            return 1;
        }
        in_ptr = &file_stream;
    }

    // Peek at the first non-blank, non-comment line to determine mode family.
    // We buffer the whole input so we can re-route easily.
    std::vector<std::string> all_lines;
    {
        std::string line;
        while (std::getline(*in_ptr, line)) {
            all_lines.push_back(line);
        }
    }

    // Find the mode value from the first "mode <xxx>" line.
    std::string detected_mode;
    for (const auto & l : all_lines) {
        std::string trimmed = l;
        if (!trimmed.empty() && trimmed.back() == '\r') { trimmed.pop_back(); }
        if (trimmed.empty() || trimmed[0] == '#') { continue; }
        std::string key;
        std::istringstream ss(trimmed);
        ss >> key;
        if (key == "mode") {
            ss >> detected_mode;
            break;
        }
    }

    // Build a stringstream from buffered lines and route to the right handler.
    std::string all_content;
    for (const auto & l : all_lines) {
        all_content += l;
        all_content += '\n';
    }
    std::istringstream buf(all_content);

    if (detected_mode == "derive"
     || detected_mode == "derive_ordinal"
     || detected_mode == "derive_target") {
        return run_derive_modes(buf, detected_mode);
    } else {
        return run_existing_modes(buf, detected_mode);
    }
}
