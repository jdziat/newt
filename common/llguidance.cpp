#include "sampling.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

bool     common_llg_can_compile(const llama_vocab * vocab, const char * grammar_kind,
                                const char * grammar_data, bool * out_cache_hit);
void     common_llg_cache_clear();
bool     common_llg_last_init_cache_hit();
uint64_t common_llg_cache_hits();
uint64_t common_llg_cache_misses();

bool common_llg_jump_forward_enabled() {
    const char * env = std::getenv("LLAMA_LLG_JUMP_FORWARD");
    if (!env || !*env) {
        return true;
    }
    return !(std::strcmp(env, "0") == 0 ||
             std::strcmp(env, "false") == 0 ||
             std::strcmp(env, "FALSE") == 0 ||
             std::strcmp(env, "off") == 0 ||
             std::strcmp(env, "OFF") == 0);
}

// =============================================================================
// Cache telemetry (exported with external linkage for server-context & tests)
// =============================================================================

namespace {

thread_local bool         g_tl_last_init_cache_hit = false;
std::atomic<uint64_t>     g_llg_cache_hits{0};
std::atomic<uint64_t>     g_llg_cache_misses{0};

constexpr size_t kLlgGrammarCacheCapacity = 64;
constexpr size_t kPdaMaxArrayDepth        = 8;

inline bool is_json_ws(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline uint64_t fnv1a_hash_str(const std::string & a, const std::string & b) {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : a) {
        h ^= c;
        h *= 1099511628211ull;
    }
    h ^= 0xffu;
    h *= 1099511628211ull;
    for (unsigned char c : b) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

struct llg_cache_key {
    const llama_vocab * vocab = nullptr;
    std::string         kind;
    std::string         data;
    uint64_t            hash = 0;

    bool operator==(const llg_cache_key & o) const {
        return vocab == o.vocab && hash == o.hash && kind == o.kind && data == o.data;
    }
};

struct llg_cache_key_hash {
    size_t operator()(const llg_cache_key & k) const noexcept {
        uint64_t h = k.hash ^ (reinterpret_cast<uintptr_t>(k.vocab) * 0x9e3779b97f4a7c15ull);
        h ^= h >> 33;
        return static_cast<size_t>(h);
    }
};

// =============================================================================
// Self-Contained Deterministic JSON-Schema / Structured-Output PDA Engine
//
// Provides deterministic Jump-Forward (`compute_ff_tokens`) and O(1) exact
// speculative `rollback(n)` regardless of whether the external Rust `llguidance`
// static library (`LLAMA_USE_LLGUIDANCE`) is linked.
// Supports objects, nested objects, arrays (`items`, `minItems`, `maxItems`,
// `prefixItems`), strings, integers, numbers, booleans, null, nullable types,
// const, enum, local `$ref`/`$defs`/`definitions`, and optional JSON whitespace.
// =============================================================================

enum pda_op_kind {
    PDA_OP_LITERAL = 0,
    PDA_OP_STRING_BODY, // consumes JSON string contents up to and including closing '"'
    PDA_OP_INTEGER,     // -?(0|[1-9][0-9]*)
    PDA_OP_NUMBER,      // -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
    PDA_OP_BOOLEAN,     // true | false
    PDA_OP_ENUM,        // finite set of JSON-encoded alternatives (up to 64)
    PDA_OP_ARRAY_START, // '[' then optional item loop up to end_op
    PDA_OP_ARRAY_END,   // ',' loop back to start_op + 1, or ']' exit array
    PDA_OP_NULLABLE,    // either "null" (jump to end_op) or fall through to inner op
    PDA_OP_DONE,        // accepting state (EOS/EOG)
};

struct pda_op {
    pda_op_kind              kind      = PDA_OP_DONE;
    std::string              lit;
    std::vector<std::string> choices;
    int32_t                  jump_op   = -1; // matching ARRAY_END / ARRAY_START / NULLABLE end
    uint32_t                 min_items = 0;
    uint32_t                 max_items = 0;  // 0 = unbounded
};

struct pda_arr_frame {
    int32_t  start_op   = 0;
    uint32_t item_count = 0;

    bool operator==(const pda_arr_frame & o) const {
        return start_op == o.start_op && item_count == o.item_count;
    }
};

struct pda_state {
    int32_t  op_idx      = 0;
    uint32_t sub_pos     = 0;
    uint64_t active_mask = ~UINT64_C(0);
    uint8_t  arr_depth   = 0;
    bool     dead        = false;
    std::array<pda_arr_frame, kPdaMaxArrayDepth> arr_stack{};

    bool operator==(const pda_state & o) const {
        if (op_idx != o.op_idx || sub_pos != o.sub_pos ||
            active_mask != o.active_mask || arr_depth != o.arr_depth || dead != o.dead) {
            return false;
        }
        for (uint8_t i = 0; i < arr_depth; ++i) {
            if (!(arr_stack[i] == o.arr_stack[i])) {
                return false;
            }
        }
        return true;
    }
};

// Check whether `lit[0..sub_pos)` is currently inside a JSON string literal (odd unescaped quotes).
// When false, we are at a structural JSON boundary where RFC 8259 optional whitespace is valid.
static bool literal_pos_inside_quotes(const std::string & lit, uint32_t sub_pos) {
    bool in_q = false;
    bool esc  = false;
    const size_t lim = std::min<size_t>(sub_pos, lit.size());
    for (size_t i = 0; i < lim; ++i) {
        const char ch = lit[i];
        if (esc) {
            esc = false;
            continue;
        }
        if (in_q && ch == '\\') {
            esc = true;
            continue;
        }
        if (ch == '"') {
            in_q = !in_q;
        }
    }
    return in_q;
}

static void append_literal_op(std::vector<pda_op> & ops, const std::string & s) {
    if (s.empty()) {
        return;
    }
    if (!ops.empty() && ops.back().kind == PDA_OP_LITERAL) {
        ops.back().lit += s;
    } else {
        pda_op op;
        op.kind = PDA_OP_LITERAL;
        op.lit  = s;
        ops.push_back(std::move(op));
    }
}

static std::string json_escape_str(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    for (unsigned char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:   out.push_back(static_cast<char>(c)); break;
        }
    }
    out.push_back('"');
    return out;
}

static const nlohmann::ordered_json * resolve_local_ref(
        const nlohmann::ordered_json & root,
        const std::string            & ref) {
    if (ref.size() < 2 || ref[0] != '#' || ref[1] != '/') {
        return nullptr;
    }
    const nlohmann::ordered_json * cur = &root;
    size_t pos = 2;
    while (pos <= ref.size()) {
        size_t slash = ref.find('/', pos);
        std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
        // RFC 6901 unescape ~1 -> '/', ~0 -> '~'
        for (size_t i = 0; i + 1 < seg.size(); ++i) {
            if (seg[i] == '~') {
                if (seg[i + 1] == '1') {
                    seg.replace(i, 2, "/");
                } else if (seg[i + 1] == '0') {
                    seg.replace(i, 2, "~");
                }
            }
        }
        if (!cur->is_object() || !cur->contains(seg)) {
            return nullptr;
        }
        cur = &cur->at(seg);
        if (slash == std::string::npos) {
            break;
        }
        pos = slash + 1;
    }
    return cur;
}

static bool compile_json_schema_node(
        const nlohmann::ordered_json & root,
        const nlohmann::ordered_json & schema,
        std::vector<pda_op>          & ops,
        int                            depth) {
    if (!schema.is_object() || depth > 16) {
        return false;
    }

    if (schema.contains("$ref") && schema.at("$ref").is_string()) {
        const auto * target = resolve_local_ref(root, schema.at("$ref").get<std::string>());
        if (!target) {
            return false;
        }
        return compile_json_schema_node(root, *target, ops, depth + 1);
    }

    if (schema.contains("const")) {
        append_literal_op(ops, schema.at("const").dump());
        return true;
    }

    if (schema.contains("enum") && schema.at("enum").is_array() && !schema.at("enum").empty()) {
        const auto & arr = schema.at("enum");
        if (arr.size() == 1) {
            append_literal_op(ops, arr[0].dump());
            return true;
        }
        if (arr.size() <= 64) {
            pda_op op;
            op.kind = PDA_OP_ENUM;
            op.choices.reserve(arr.size());
            for (const auto & item : arr) {
                op.choices.push_back(item.dump());
            }
            ops.push_back(std::move(op));
            return true;
        }
    }

    // Handle `anyOf` / `oneOf` for (a) nullable single branch `[T, {"type": "null"}]` or (b) all-const/enum literals.
    for (const char * comb_key : { "anyOf", "oneOf" }) {
        if (schema.contains(comb_key) && schema.at(comb_key).is_array() && !schema.at(comb_key).empty()) {
            const auto & branches = schema.at(comb_key);
            if (branches.size() == 2) {
                int null_idx = -1;
                for (size_t bi = 0; bi < 2; ++bi) {
                    if (branches[bi].is_object() && branches[bi].value("type", std::string()) == "null") {
                        null_idx = static_cast<int>(bi);
                        break;
                    }
                }
                if (null_idx >= 0) {
                    const size_t other_idx = (null_idx == 0) ? 1u : 0u;
                    const size_t null_op_idx = ops.size();
                    pda_op nop;
                    nop.kind = PDA_OP_NULLABLE;
                    ops.push_back(std::move(nop));
                    if (!compile_json_schema_node(root, branches[other_idx], ops, depth + 1)) {
                        return false;
                    }
                    ops[null_op_idx].jump_op = static_cast<int32_t>(ops.size());
                    return true;
                }
            }
            std::vector<std::string> choices;
            bool all_lit = true;
            for (const auto & br : branches) {
                if (!br.is_object()) {
                    all_lit = false;
                    break;
                }
                if (br.contains("const")) {
                    choices.push_back(br.at("const").dump());
                } else if (br.contains("enum") && br.at("enum").is_array()) {
                    for (const auto & item : br.at("enum")) {
                        choices.push_back(item.dump());
                    }
                } else {
                    all_lit = false;
                    break;
                }
            }
            if (all_lit && !choices.empty() && choices.size() <= 64) {
                if (choices.size() == 1) {
                    append_literal_op(ops, choices[0]);
                } else {
                    pda_op op;
                    op.kind    = PDA_OP_ENUM;
                    op.choices = std::move(choices);
                    ops.push_back(std::move(op));
                }
                return true;
            }
            return false;
        }
    }

    // Handle nullable type array e.g. `"type": ["string", "null"]`
    if (schema.contains("type") && schema.at("type").is_array()) {
        const auto & tarr = schema.at("type");
        bool has_null = false;
        std::vector<std::string> non_null;
        for (const auto & t : tarr) {
            if (!t.is_string()) {
                return false;
            }
            const std::string ts = t.get<std::string>();
            if (ts == "null") {
                has_null = true;
            } else {
                non_null.push_back(ts);
            }
        }
        if (has_null && non_null.size() == 1) {
            nlohmann::ordered_json sub = schema;
            sub["type"] = non_null[0];
            const size_t null_op_idx = ops.size();
            pda_op nop;
            nop.kind = PDA_OP_NULLABLE;
            ops.push_back(std::move(nop));
            if (!compile_json_schema_node(root, sub, ops, depth + 1)) {
                return false;
            }
            ops[null_op_idx].jump_op = static_cast<int32_t>(ops.size());
            return true;
        }
        return false;
    }

    const std::string type = schema.value("type", std::string());

    if (type == "object" || (type.empty() && schema.contains("properties"))) {
        if (!schema.contains("properties") || !schema.at("properties").is_object()) {
            // Free-form object (`{"type": "object"}` with no properties) is non-deterministic -> let GBNF handle it
            if (!schema.contains("properties")) {
                return false;
            }
        }

        std::unordered_set<std::string> req_set;
        std::vector<std::string> req_list;
        const bool has_required = schema.contains("required") && schema.at("required").is_array();
        if (has_required) {
            for (const auto & r : schema.at("required")) {
                if (r.is_string()) {
                    const std::string rs = r.get<std::string>();
                    if (req_set.insert(rs).second) {
                        req_list.push_back(rs);
                    }
                }
            }
        }

        // Match `json_schema_to_grammar` property order: required properties in `properties` iteration order first.
        std::vector<std::string> keys;
        const auto & props = schema.at("properties");
        size_t n_optional = 0;
        for (const auto & kv : props.items()) {
            if (!has_required || req_set.count(kv.key()) > 0) {
                keys.push_back(kv.key());
            } else {
                ++n_optional;
            }
        }
        for (const auto & r : req_list) {
            if (std::find(keys.begin(), keys.end(), r) == keys.end()) {
                keys.push_back(r);
            }
        }

        // If the schema has optional properties or allows additionalProperties != false, defer to GBNF
        // unless all properties are required (strict OpenAI schemas always require all properties).
        if (n_optional > 0) {
            return false;
        }
        if (schema.contains("additionalProperties") && schema.at("additionalProperties").is_boolean() &&
            schema.at("additionalProperties").get<bool>()) {
            return false;
        }
        if (schema.contains("additionalProperties") && schema.at("additionalProperties").is_object()) {
            return false;
        }

        append_literal_op(ops, "{");

        for (size_t i = 0; i < keys.size(); ++i) {
            if (i > 0) {
                append_literal_op(ops, ",");
            }
            append_literal_op(ops, json_escape_str(keys[i]) + ":");
            if (props.contains(keys[i]) && props.at(keys[i]).is_object()) {
                if (!compile_json_schema_node(root, props.at(keys[i]), ops, depth + 1)) {
                    return false;
                }
            } else {
                append_literal_op(ops, "\"");
                pda_op op;
                op.kind = PDA_OP_STRING_BODY;
                ops.push_back(std::move(op));
            }
        }

        append_literal_op(ops, "}");
        return true;
    }

    if (type == "array") {
        // Fixed-tuple `prefixItems`
        if (schema.contains("prefixItems") && schema.at("prefixItems").is_array()) {
            const auto & pitems = schema.at("prefixItems");
            append_literal_op(ops, "[");
            for (size_t i = 0; i < pitems.size(); ++i) {
                if (i > 0) {
                    append_literal_op(ops, ",");
                }
                if (!compile_json_schema_node(root, pitems[i], ops, depth + 1)) {
                    return false;
                }
            }
            append_literal_op(ops, "]");
            return true;
        }

        if (!schema.contains("items") || !schema.at("items").is_object()) {
            return false;
        }

        const uint32_t min_items = schema.contains("minItems") && schema.at("minItems").is_number_unsigned()
                ? schema.at("minItems").get<uint32_t>()
                : 0u;
        const uint32_t max_items = schema.contains("maxItems") && schema.at("maxItems").is_number_unsigned()
                ? schema.at("maxItems").get<uint32_t>()
                : 0u;
        if (max_items > 0u && min_items > max_items) {
            return false;
        }

        const size_t start_idx = ops.size();
        pda_op start_op;
        start_op.kind      = PDA_OP_ARRAY_START;
        start_op.min_items = min_items;
        start_op.max_items = max_items;
        ops.push_back(std::move(start_op));

        if (!compile_json_schema_node(root, schema.at("items"), ops, depth + 1)) {
            return false;
        }

        const size_t end_idx = ops.size();
        pda_op end_op;
        end_op.kind      = PDA_OP_ARRAY_END;
        end_op.jump_op   = static_cast<int32_t>(start_idx);
        end_op.min_items = min_items;
        end_op.max_items = max_items;
        ops.push_back(std::move(end_op));

        ops[start_idx].jump_op = static_cast<int32_t>(end_idx);
        return true;
    }

    if (type == "string") {
        // String with regex `pattern` or exact format constraints should be handled by full llguidance/GBNF
        if (schema.contains("pattern") || schema.contains("minLength") || schema.contains("maxLength")) {
            return false;
        }
        append_literal_op(ops, "\"");
        pda_op op;
        op.kind = PDA_OP_STRING_BODY;
        ops.push_back(std::move(op));
        return true;
    }

    if (type == "integer") {
        pda_op op;
        op.kind = PDA_OP_INTEGER;
        ops.push_back(std::move(op));
        return true;
    }

    if (type == "number") {
        pda_op op;
        op.kind = PDA_OP_NUMBER;
        ops.push_back(std::move(op));
        return true;
    }

    if (type == "boolean") {
        pda_op op;
        op.kind = PDA_OP_BOOLEAN;
        ops.push_back(std::move(op));
        return true;
    }

    if (type == "null") {
        append_literal_op(ops, "null");
        return true;
    }

    return false;
}

static bool extract_json_schema_payload(const std::string & grammar_kind, const std::string & grammar_data, std::string & out_json) {
    if (grammar_data.empty()) {
        return false;
    }
    if (grammar_kind == "json_schema" || grammar_kind == "json") {
        out_json = grammar_data;
        return true;
    }
    // Support "%llguidance {}\nstart: %json {...}" wrapper format
    const size_t pos = grammar_data.find("%json");
    if (pos != std::string::npos) {
        const size_t brace = grammar_data.find('{', pos + 5);
        if (brace != std::string::npos) {
            out_json = grammar_data.substr(brace);
            return true;
        }
    }
    // Direct JSON object passed without explicit kind
    size_t first = grammar_data.find_first_not_of(" \t\r\n");
    if (first != std::string::npos && grammar_data[first] == '{') {
        out_json = grammar_data.substr(first);
        return true;
    }
    return false;
}

struct pda_program {
    std::vector<pda_op> ops;
    bool                valid = false;

    bool compile(const std::string & grammar_kind, const std::string & grammar_data) {
        ops.clear();
        valid = false;
        std::string payload;
        if (!extract_json_schema_payload(grammar_kind, grammar_data, payload)) {
            return false;
        }
        try {
            const auto parsed = nlohmann::ordered_json::parse(payload);
            if (!compile_json_schema_node(parsed, parsed, ops, 0)) {
                ops.clear();
                return false;
            }
            pda_op done;
            done.kind = PDA_OP_DONE;
            ops.push_back(std::move(done));
            valid = true;
            return true;
        } catch (...) {
            ops.clear();
            return false;
        }
    }

    void init_op_state(pda_state & st, int32_t next_idx) const {
        st.op_idx  = next_idx;
        st.sub_pos = 0;
        if (st.op_idx >= 0 && st.op_idx < static_cast<int32_t>(ops.size()) &&
            ops[static_cast<size_t>(st.op_idx)].kind == PDA_OP_ENUM) {
            const size_t nc = ops[static_cast<size_t>(st.op_idx)].choices.size();
            st.active_mask = (nc >= 64) ? ~UINT64_C(0) : ((UINT64_C(1) << nc) - 1u);
        } else {
            st.active_mask = ~UINT64_C(0);
        }
    }

    pda_state initial_state() const {
        pda_state st{};
        st.arr_depth = 0;
        st.dead      = !valid;
        if (valid) {
            init_op_state(st, 0);
        }
        return st;
    }

    void advance_op(pda_state & st) const {
        init_op_state(st, st.op_idx + 1);
    }

    bool is_accepting(const pda_state & st) const {
        if (st.dead || !valid || st.arr_depth != 0 ||
            st.op_idx < 0 || st.op_idx >= static_cast<int32_t>(ops.size())) {
            return false;
        }
        const auto & op = ops[static_cast<size_t>(st.op_idx)];
        if (op.kind == PDA_OP_DONE) {
            return true;
        }
        // A terminal integer/number at the end of root can accept EOS directly
        if ((op.kind == PDA_OP_INTEGER && (st.sub_pos == 2 || st.sub_pos == 3)) ||
            (op.kind == PDA_OP_NUMBER  && (st.sub_pos == 2 || st.sub_pos == 3 || st.sub_pos == 5 || st.sub_pos == 8))) {
            return (st.op_idx + 1 < static_cast<int32_t>(ops.size()) &&
                    ops[static_cast<size_t>(st.op_idx + 1)].kind == PDA_OP_DONE);
        }
        return false;
    }

    bool step_byte(pda_state & st, unsigned char c) const {
        if (st.dead || !valid || st.op_idx < 0 || st.op_idx >= static_cast<int32_t>(ops.size())) {
            st.dead = true;
            return false;
        }

        const auto & op = ops[static_cast<size_t>(st.op_idx)];
        switch (op.kind) {
            case PDA_OP_LITERAL: {
                if (st.sub_pos < op.lit.size() && static_cast<unsigned char>(op.lit[st.sub_pos]) == c) {
                    st.sub_pos++;
                    if (st.sub_pos == op.lit.size()) {
                        advance_op(st);
                    }
                    return true;
                }
                // Optional RFC 8259 whitespace outside quoted keys/constants and not splitting unquoted literals (e.g. true/false/null/numbers)
                if (is_json_ws(c) && !literal_pos_inside_quotes(op.lit, st.sub_pos)) {
                    const bool mid_unquoted_token =
                        st.sub_pos > 0 && st.sub_pos < op.lit.size() &&
                        (std::isalnum(static_cast<unsigned char>(op.lit[st.sub_pos - 1])) ||
                         op.lit[st.sub_pos - 1] == '-' || op.lit[st.sub_pos - 1] == '.') &&
                        (std::isalnum(static_cast<unsigned char>(op.lit[st.sub_pos])) ||
                         op.lit[st.sub_pos] == '.');
                    if (!mid_unquoted_token) {
                        return true;
                    }
                }
                st.dead = true;
                return false;
            }

            case PDA_OP_STRING_BODY: {
                if (st.sub_pos == 0) {
                    if (c == '"') {
                        advance_op(st);
                        return true;
                    }
                    if (c == '\\') {
                        st.sub_pos = 1;
                        return true;
                    }
                    if (c >= 0x20) {
                        return true;
                    }
                    st.dead = true;
                    return false;
                } else {
                    if (c == '"' || c == '\\' || c == '/' || c == 'b' ||
                        c == 'f' || c == 'n'  || c == 'r' || c == 't' || c == 'u') {
                        st.sub_pos = 0;
                        return true;
                    }
                    st.dead = true;
                    return false;
                }
            }

            case PDA_OP_INTEGER: {
                if (st.sub_pos == 0) {
                    if (is_json_ws(c))          { return true; }
                    if (c == '-')               { st.sub_pos = 1; return true; }
                    if (c == '0')               { st.sub_pos = 3; return true; }
                    if (c >= '1' && c <= '9')   { st.sub_pos = 2; return true; }
                    st.dead = true;
                    return false;
                }
                if (st.sub_pos == 1) {
                    if (c == '0')               { st.sub_pos = 3; return true; }
                    if (c >= '1' && c <= '9')   { st.sub_pos = 2; return true; }
                    st.dead = true;
                    return false;
                }
                if (st.sub_pos == 2 && c >= '0' && c <= '9') {
                    return true;
                }
                // Transition to next op (e.g. ',', '}', ']', or trailing whitespace)
                pda_state nxt = st;
                advance_op(nxt);
                if (step_byte(nxt, c)) {
                    st = nxt;
                    return true;
                }
                st.dead = true;
                return false;
            }

            case PDA_OP_NUMBER: {
                if (st.sub_pos == 0) {
                    if (is_json_ws(c))          { return true; }
                    if (c == '-')               { st.sub_pos = 1; return true; }
                    if (c == '0')               { st.sub_pos = 3; return true; }
                    if (c >= '1' && c <= '9')   { st.sub_pos = 2; return true; }
                    st.dead = true;
                    return false;
                }
                if (st.sub_pos == 1) {
                    if (c == '0')               { st.sub_pos = 3; return true; }
                    if (c >= '1' && c <= '9')   { st.sub_pos = 2; return true; }
                    st.dead = true;
                    return false;
                }
                if (st.sub_pos == 2) {
                    if (c >= '0' && c <= '9')   { return true; }
                    if (c == '.')               { st.sub_pos = 4; return true; }
                    if (c == 'e' || c == 'E')   { st.sub_pos = 6; return true; }
                } else if (st.sub_pos == 3) {
                    if (c == '.')               { st.sub_pos = 4; return true; }
                    if (c == 'e' || c == 'E')   { st.sub_pos = 6; return true; }
                } else if (st.sub_pos == 4) {
                    if (c >= '0' && c <= '9')   { st.sub_pos = 5; return true; }
                    st.dead = true;
                    return false;
                } else if (st.sub_pos == 5) {
                    if (c >= '0' && c <= '9')   { return true; }
                    if (c == 'e' || c == 'E')   { st.sub_pos = 6; return true; }
                } else if (st.sub_pos == 6) {
                    if (c == '+' || c == '-')   { st.sub_pos = 7; return true; }
                    if (c >= '0' && c <= '9')   { st.sub_pos = 8; return true; }
                    st.dead = true;
                    return false;
                } else if (st.sub_pos == 7) {
                    if (c >= '0' && c <= '9')   { st.sub_pos = 8; return true; }
                    st.dead = true;
                    return false;
                } else if (st.sub_pos == 8) {
                    if (c >= '0' && c <= '9')   { return true; }
                }
                pda_state nxt = st;
                advance_op(nxt);
                if (step_byte(nxt, c)) {
                    st = nxt;
                    return true;
                }
                st.dead = true;
                return false;
            }

            case PDA_OP_BOOLEAN: {
                static constexpr const char * kTrue  = "true";
                static constexpr const char * kFalse = "false";
                if (st.sub_pos == 0) {
                    if (is_json_ws(c)) { return true; }
                    if (c == 't') { st.sub_pos = 1;  return true; }
                    if (c == 'f') { st.sub_pos = 11; return true; }
                    st.dead = true;
                    return false;
                }
                if (st.sub_pos >= 1 && st.sub_pos < 4) {
                    if (c == static_cast<unsigned char>(kTrue[st.sub_pos])) {
                        st.sub_pos++;
                        if (st.sub_pos == 4) {
                            advance_op(st);
                        }
                        return true;
                    }
                    st.dead = true;
                    return false;
                }
                if (st.sub_pos >= 11 && st.sub_pos < 15) {
                    const uint32_t off = st.sub_pos - 10;
                    if (c == static_cast<unsigned char>(kFalse[off])) {
                        st.sub_pos++;
                        if (st.sub_pos == 15) {
                            advance_op(st);
                        }
                        return true;
                    }
                    st.dead = true;
                    return false;
                }
                st.dead = true;
                return false;
            }

            case PDA_OP_ENUM: {
                if (st.sub_pos == 0 && is_json_ws(c)) {
                    return true;
                }
                uint64_t next_mask = 0;
                int32_t  exact_done = -1;
                const size_t nc = op.choices.size();
                for (size_t i = 0; i < nc; ++i) {
                    if (((st.active_mask >> i) & 1u) == 0) {
                        continue;
                    }
                    const auto & ch = op.choices[i];
                    if (st.sub_pos < ch.size() && static_cast<unsigned char>(ch[st.sub_pos]) == c) {
                        next_mask |= (UINT64_C(1) << i);
                        if (st.sub_pos + 1 == ch.size()) {
                            exact_done = static_cast<int32_t>(i);
                        }
                    }
                }
                if (next_mask != 0) {
                    st.active_mask = next_mask;
                    st.sub_pos++;
                    if ((next_mask & (next_mask - 1u)) == 0 && exact_done >= 0 &&
                        st.sub_pos == op.choices[static_cast<size_t>(exact_done)].size()) {
                        advance_op(st);
                    }
                    return true;
                }
                bool any_done = false;
                for (size_t i = 0; i < nc; ++i) {
                    if (((st.active_mask >> i) & 1u) != 0 && st.sub_pos == op.choices[i].size()) {
                        any_done = true;
                        break;
                    }
                }
                if (any_done) {
                    pda_state nxt = st;
                    advance_op(nxt);
                    if (step_byte(nxt, c)) {
                        st = nxt;
                        return true;
                    }
                }
                st.dead = true;
                return false;
            }

            case PDA_OP_ARRAY_START: {
                if (st.sub_pos == 0) {
                    if (is_json_ws(c)) {
                        return true;
                    }
                    if (c == '[') {
                        st.sub_pos = 1;
                        return true;
                    }
                    st.dead = true;
                    return false;
                }
                // sub_pos == 1: after '['
                if (is_json_ws(c)) {
                    return true;
                }
                if (c == ']') {
                    if (op.min_items == 0u) {
                        init_op_state(st, op.jump_op + 1);
                        return true;
                    }
                    st.dead = true;
                    return false;
                }
                if (st.arr_depth >= kPdaMaxArrayDepth) {
                    st.dead = true;
                    return false;
                }
                // Enter item 1
                pda_state nxt = st;
                nxt.arr_stack[nxt.arr_depth++] = { st.op_idx, 1u };
                init_op_state(nxt, st.op_idx + 1);
                if (step_byte(nxt, c)) {
                    st = nxt;
                    return true;
                }
                st.dead = true;
                return false;
            }

            case PDA_OP_ARRAY_END: {
                if (st.arr_depth == 0) {
                    st.dead = true;
                    return false;
                }
                if (is_json_ws(c)) {
                    return true;
                }
                auto & frame = st.arr_stack[st.arr_depth - 1];
                if (c == ',') {
                    if (op.max_items == 0u || frame.item_count < op.max_items) {
                        frame.item_count += 1u;
                        init_op_state(st, op.jump_op + 1);
                        return true;
                    }
                    st.dead = true;
                    return false;
                }
                if (c == ']') {
                    if (frame.item_count >= op.min_items) {
                        st.arr_depth -= 1;
                        advance_op(st);
                        return true;
                    }
                    st.dead = true;
                    return false;
                }
                st.dead = true;
                return false;
            }

            case PDA_OP_NULLABLE: {
                static constexpr const char * kNull = "null";
                if (st.sub_pos == 0) {
                    if (is_json_ws(c)) {
                        return true;
                    }
                    if (c == 'n') {
                        st.sub_pos = 1;
                        return true;
                    }
                    // Otherwise try the non-null inner op
                    pda_state nxt = st;
                    advance_op(nxt);
                    if (step_byte(nxt, c)) {
                        st = nxt;
                        return true;
                    }
                    st.dead = true;
                    return false;
                }
                if (st.sub_pos >= 1 && st.sub_pos < 4) {
                    if (c == static_cast<unsigned char>(kNull[st.sub_pos])) {
                        st.sub_pos++;
                        if (st.sub_pos == 4) {
                            init_op_state(st, op.jump_op);
                        }
                        return true;
                    }
                }
                st.dead = true;
                return false;
            }

            case PDA_OP_DONE:
                // Root JSON value is complete (stack empty after '}' / ']' / scalar):
                // transition directly to EOG-only acceptance and disallow trailing
                // whitespace padding (e.g. repeated '\t' or ' ' tokens until max_tokens).
                st.dead = true;
                return false;

            default:
                st.dead = true;
                return false;
        }
    }

    // Extract the maximal deterministically forced byte prefix from `st` (without mutating caller state).
    std::string forced_bytes_from(pda_state st, size_t max_bytes = 512) const {
        std::string out;
        if (st.dead || !valid) {
            return out;
        }
        while (out.size() < max_bytes && st.op_idx >= 0 && st.op_idx < static_cast<int32_t>(ops.size())) {
            const auto & op = ops[static_cast<size_t>(st.op_idx)];
            if (op.kind == PDA_OP_LITERAL) {
                while (st.sub_pos < op.lit.size() && out.size() < max_bytes) {
                    out.push_back(op.lit[st.sub_pos++]);
                }
                if (st.sub_pos == op.lit.size()) {
                    advance_op(st);
                } else {
                    break;
                }
            } else if (op.kind == PDA_OP_ARRAY_START) {
                if (st.sub_pos == 0) {
                    out.push_back('[');
                    st.sub_pos = 1;
                }
                if (op.min_items >= 1u && st.arr_depth < kPdaMaxArrayDepth) {
                    st.arr_stack[st.arr_depth++] = { st.op_idx, 1u };
                    init_op_state(st, st.op_idx + 1);
                    continue;
                }
                break;
            } else if (op.kind == PDA_OP_ARRAY_END) {
                if (st.arr_depth == 0) {
                    break;
                }
                auto & frame = st.arr_stack[st.arr_depth - 1];
                if (frame.item_count < op.min_items) {
                    out.push_back(',');
                    frame.item_count += 1u;
                    init_op_state(st, op.jump_op + 1);
                    continue;
                }
                if (op.max_items > 0u && frame.item_count >= op.max_items) {
                    out.push_back(']');
                    st.arr_depth -= 1;
                    advance_op(st);
                    continue;
                }
                break;
            } else if (op.kind == PDA_OP_NULLABLE) {
                if (st.sub_pos >= 1 && st.sub_pos < 4) {
                    static constexpr const char * kNull = "null";
                    while (st.sub_pos < 4 && out.size() < max_bytes) {
                        out.push_back(kNull[st.sub_pos++]);
                    }
                    if (st.sub_pos == 4) {
                        init_op_state(st, op.jump_op);
                        continue;
                    }
                }
                break;
            } else if (op.kind == PDA_OP_BOOLEAN) {
                if (st.sub_pos >= 1 && st.sub_pos < 4) {
                    static constexpr const char * kTrue = "true";
                    while (st.sub_pos < 4 && out.size() < max_bytes) {
                        out.push_back(kTrue[st.sub_pos++]);
                    }
                    if (st.sub_pos == 4) {
                        advance_op(st);
                    } else {
                        break;
                    }
                } else if (st.sub_pos >= 11 && st.sub_pos < 15) {
                    static constexpr const char * kFalse = "false";
                    while (st.sub_pos < 15 && out.size() < max_bytes) {
                        out.push_back(kFalse[st.sub_pos - 10]);
                        st.sub_pos++;
                    }
                    if (st.sub_pos == 15) {
                        advance_op(st);
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            } else if (op.kind == PDA_OP_ENUM) {
                const size_t nc = op.choices.size();
                int first_i = -1;
                int count   = 0;
                for (size_t i = 0; i < nc; ++i) {
                    if (((st.active_mask >> i) & 1u) != 0) {
                        if (first_i < 0) first_i = static_cast<int>(i);
                        count++;
                    }
                }
                if (count == 0) {
                    break;
                }
                bool advanced_any = false;
                while (out.size() < max_bytes) {
                    const auto & ref = op.choices[static_cast<size_t>(first_i)];
                    if (st.sub_pos >= ref.size()) {
                        break;
                    }
                    const char ch = ref[st.sub_pos];
                    bool all_same = true;
                    for (size_t i = static_cast<size_t>(first_i) + 1; i < nc; ++i) {
                        if (((st.active_mask >> i) & 1u) != 0) {
                            if (st.sub_pos >= op.choices[i].size() || op.choices[i][st.sub_pos] != ch) {
                                all_same = false;
                                break;
                            }
                        }
                    }
                    if (!all_same) {
                        break;
                    }
                    out.push_back(ch);
                    st.sub_pos++;
                    advanced_any = true;
                }
                if (count == 1 && st.sub_pos == op.choices[static_cast<size_t>(first_i)].size()) {
                    advance_op(st);
                    continue;
                }
                if (!advanced_any) {
                    break;
                }
                break;
            } else {
                break;
            }
        }
        return out;
    }
};

// Shared immutable vocab piece index (built ONCE per llama_vocab and reused in O(1) across requests).
struct pda_vocab_index {
    const llama_vocab *                      vocab = nullptr;
    int32_t                                  n_vocab = 0;
    llama_token                              eos_token = LLAMA_TOKEN_NULL;
    std::vector<std::string>                 vocab_pieces;
    std::array<std::vector<llama_token>, 256> by_first_byte;

    void finalize_buckets() {
        for (auto & bucket : by_first_byte) {
            bucket.clear();
        }
        for (size_t tid = 0; tid < vocab_pieces.size(); ++tid) {
            const auto & p = vocab_pieces[tid];
            if (!p.empty() && static_cast<llama_token>(tid) != eos_token) {
                by_first_byte[static_cast<unsigned char>(p[0])].push_back(static_cast<llama_token>(tid));
            }
        }
        for (auto & bucket : by_first_byte) {
            std::sort(bucket.begin(), bucket.end(), [this](llama_token a, llama_token b) {
                const size_t la = vocab_pieces[static_cast<size_t>(a)].size();
                const size_t lb = vocab_pieces[static_cast<size_t>(b)].size();
                if (la != lb) {
                    return la > lb; // longest piece first for maximal fast-forward compression
                }
                return a < b;
            });
        }
    }
};

// Thread-safe caches for built-in PDA vocab indices and compiled PDA programs.
struct pda_cache_store {
    std::mutex mu;

    // Vocab index cache keyed by llama_vocab pointer (validated with n_vocab & eos)
    struct vocab_entry {
        const llama_vocab *              vocab = nullptr;
        int32_t                          n_vocab = 0;
        llama_token                      eos = LLAMA_TOKEN_NULL;
        std::shared_ptr<pda_vocab_index> index;
    };
    std::vector<vocab_entry> vocab_entries;

    // 64-entry LRU cache of compiled pda_program keyed by (nullptr, kind, data)
    using lru_list_t = std::list<std::pair<llg_cache_key, std::shared_ptr<const pda_program>>>;
    lru_list_t lru_list;
    std::unordered_map<llg_cache_key, lru_list_t::iterator, llg_cache_key_hash> lru_map;

    std::shared_ptr<const pda_vocab_index> get_or_build_vocab(const llama_vocab * vocab) {
        if (!vocab) {
            return nullptr;
        }
        const int32_t n_vocab = llama_vocab_n_tokens(vocab);
        llama_token eos = llama_vocab_eot(vocab);
        if (eos == LLAMA_TOKEN_NULL) {
            eos = llama_vocab_eos(vocab);
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            for (const auto & e : vocab_entries) {
                if (e.vocab == vocab && e.n_vocab == n_vocab && e.eos == eos) {
                    return e.index;
                }
            }
        }

        // Build outside mutex so concurrent requests aren't stalled
        auto idx = std::make_shared<pda_vocab_index>();
        idx->vocab     = vocab;
        idx->n_vocab   = n_vocab;
        idx->eos_token = eos;
        idx->vocab_pieces.resize(static_cast<size_t>(n_vocab));
        for (llama_token tid = 0; tid < n_vocab; ++tid) {
            if (llama_vocab_is_eog(vocab, tid)) {
                continue;
            }
            idx->vocab_pieces[static_cast<size_t>(tid)] = common_token_to_piece(vocab, tid, /*special=*/ false);
        }
        idx->finalize_buckets();

        std::lock_guard<std::mutex> lk(mu);
        for (const auto & e : vocab_entries) {
            if (e.vocab == vocab && e.n_vocab == n_vocab && e.eos == eos) {
                return e.index;
            }
        }
        if (vocab_entries.size() >= 8) {
            vocab_entries.erase(vocab_entries.begin());
        }
        vocab_entries.push_back({ vocab, n_vocab, eos, idx });
        return idx;
    }

    std::shared_ptr<const pda_program> get_or_compile_program(
            const std::string & kind,
            const std::string & data,
            bool              & out_hit) {
        llg_cache_key key{ nullptr, kind, data, fnv1a_hash_str(kind, data) };
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = lru_map.find(key);
            if (it != lru_map.end()) {
                lru_list.splice(lru_list.begin(), lru_list, it->second);
                out_hit = true;
                g_llg_cache_hits.fetch_add(1, std::memory_order_relaxed);
                return it->second->second;
            }
        }

        out_hit = false;
        g_llg_cache_misses.fetch_add(1, std::memory_order_relaxed);

        auto prog = std::make_shared<pda_program>();
        prog->compile(kind, data);

        std::lock_guard<std::mutex> lk(mu);
        auto it = lru_map.find(key);
        if (it != lru_map.end()) {
            lru_list.splice(lru_list.begin(), lru_list, it->second);
            return it->second->second;
        }
        if (lru_list.size() >= kLlgGrammarCacheCapacity) {
            lru_map.erase(lru_list.back().first);
            lru_list.pop_back();
        }
        lru_list.emplace_front(std::move(key), prog);
        lru_map[lru_list.front().first] = lru_list.begin();
        return prog;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu);
        lru_map.clear();
        lru_list.clear();
        vocab_entries.clear();
    }
};

static pda_cache_store & get_pda_cache() {
    static pda_cache_store store;
    return store;
}

struct llama_sampler_llg_pda {
    std::shared_ptr<const pda_vocab_index> vidx;
    std::shared_ptr<const pda_program>     prog;
    std::string                            grammar_kind;
    std::string                            grammar_data;

    pda_state                              cur_state;
    std::vector<pda_state>                 history; // O(1) rollback stack

    bool is_eog_token(llama_token tok) const {
        if (!vidx) {
            return false;
        }
        if (vidx->vocab != nullptr) {
            return llama_vocab_is_eog(vidx->vocab, tok);
        }
        return tok == vidx->eos_token;
    }

    bool token_allowed(const pda_state & st, llama_token tok, pda_state * out_next = nullptr) const {
        if (st.dead || !prog || !prog->valid || !vidx) {
            return false;
        }
        if (is_eog_token(tok)) {
            if (prog->is_accepting(st)) {
                if (out_next) {
                    *out_next = st;
                }
                return true;
            }
            return false;
        }
        if (tok < 0 || static_cast<size_t>(tok) >= vidx->vocab_pieces.size()) {
            return false;
        }
        const std::string & piece = vidx->vocab_pieces[static_cast<size_t>(tok)];
        if (piece.empty()) {
            return false;
        }
        pda_state tmp = st;
        for (unsigned char c : piece) {
            if (!prog->step_byte(tmp, c)) {
                return false;
            }
        }
        if (out_next) {
            *out_next = tmp;
        }
        return true;
    }

    std::vector<llama_token> compute_ff(size_t max_tokens) const {
        std::vector<llama_token> result;
        if (!prog || !prog->valid || !vidx || cur_state.dead || max_tokens == 0) {
            return result;
        }
        const std::string forced = prog->forced_bytes_from(cur_state, 512);
        if (forced.empty()) {
            return result;
        }

        // First try vocab's canonical tokenizer when real llama_vocab is available;
        // verify every token stays strictly within `forced` bytes and advances `tmp`.
        if (vidx->vocab != nullptr) {
            std::vector<llama_token> cand = common_tokenize(vidx->vocab, forced, /*add_special=*/ false, /*parse_special=*/ false);
            if (!cand.empty()) {
                pda_state tmp = cur_state;
                size_t consumed = 0;
                bool all_ok = true;
                for (llama_token tok : cand) {
                    if (result.size() >= max_tokens) {
                        break;
                    }
                    if (tok < 0 || static_cast<size_t>(tok) >= vidx->vocab_pieces.size()) {
                        all_ok = false;
                        break;
                    }
                    const std::string & piece = vidx->vocab_pieces[static_cast<size_t>(tok)];
                    if (piece.empty() || consumed + piece.size() > forced.size() ||
                        forced.compare(consumed, piece.size(), piece) != 0) {
                        all_ok = false;
                        break;
                    }
                    pda_state nxt;
                    if (!token_allowed(tmp, tok, &nxt)) {
                        all_ok = false;
                        break;
                    }
                    tmp = nxt;
                    consumed += piece.size();
                    result.push_back(tok);
                }
                if (all_ok && !result.empty()) {
                    return result;
                }
                result.clear();
            }
        }

        // Longest-match greedy tokenization over `by_first_byte` (works for both real vocabs and synthetic test vocabs).
        pda_state tmp = cur_state;
        size_t pos = 0;
        while (pos < forced.size() && result.size() < max_tokens) {
            const auto & bucket = vidx->by_first_byte[static_cast<unsigned char>(forced[pos])];
            llama_token best_tok = LLAMA_TOKEN_NULL;
            pda_state   best_nxt{};
            size_t      best_len = 0;

            for (llama_token tok : bucket) {
                const std::string & piece = vidx->vocab_pieces[static_cast<size_t>(tok)];
                if (piece.size() <= forced.size() - pos &&
                    forced.compare(pos, piece.size(), piece) == 0) {
                    pda_state nxt;
                    if (token_allowed(tmp, tok, &nxt)) {
                        best_tok = tok;
                        best_nxt = nxt;
                        best_len = piece.size();
                        break; // bucket is sorted longest-first
                    }
                }
            }

            if (best_tok == LLAMA_TOKEN_NULL || best_len == 0) {
                break;
            }
            result.push_back(best_tok);
            tmp = best_nxt;
            pos += best_len;
        }
        return result;
    }

    bool rollback(size_t num_tokens) {
        if (num_tokens == 0) {
            return true;
        }
        if (num_tokens > history.size()) {
            return false;
        }
        const size_t target_sz = history.size() - num_tokens;
        cur_state = history[target_sz];
        history.resize(target_sz);
        return true;
    }
};

static const char * llama_sampler_llg_pda_name(const llama_sampler * /*smpl*/) {
    return "llguidance-pda";
}

static void llama_sampler_llg_pda_accept(llama_sampler * smpl, llama_token token) {
    auto * ctx = static_cast<llama_sampler_llg_pda *>(smpl->ctx);
    if (!ctx || !ctx->prog || !ctx->prog->valid) {
        return;
    }
    ctx->history.push_back(ctx->cur_state);
    pda_state nxt;
    if (ctx->token_allowed(ctx->cur_state, token, &nxt)) {
        ctx->cur_state = nxt;
    } else {
        ctx->cur_state.dead = true;
    }
}

static void llama_sampler_llg_pda_apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = static_cast<llama_sampler_llg_pda *>(smpl->ctx);
    if (!ctx || !ctx->prog || !ctx->prog->valid || !cur_p) {
        return;
    }
    for (size_t i = 0; i < cur_p->size; ++i) {
        if (!ctx->token_allowed(ctx->cur_state, cur_p->data[i].id)) {
            cur_p->data[i].logit = -INFINITY;
        }
    }
    cur_p->sorted = false;
}

static void llama_sampler_llg_pda_reset(llama_sampler * smpl) {
    auto * ctx = static_cast<llama_sampler_llg_pda *>(smpl->ctx);
    if (!ctx || !ctx->prog) {
        return;
    }
    ctx->cur_state = ctx->prog->initial_state();
    ctx->history.clear();
}

static llama_sampler * llama_sampler_llg_pda_clone(const llama_sampler * smpl) {
    const auto * ctx = static_cast<const llama_sampler_llg_pda *>(smpl->ctx);
    auto * copy = new llama_sampler_llg_pda(*ctx);
    return llama_sampler_init(smpl->iface, copy);
}

static void llama_sampler_llg_pda_copy_state(const llama_sampler * src, llama_sampler * dst) {
    const auto * s = static_cast<const llama_sampler_llg_pda *>(src->ctx);
    auto *       d = static_cast<llama_sampler_llg_pda *>(dst->ctx);
    if (s && d) {
        d->cur_state = s->cur_state;
        d->history   = s->history;
    }
}

static void llama_sampler_llg_pda_free(llama_sampler * smpl) {
    delete static_cast<llama_sampler_llg_pda *>(smpl->ctx);
}

static llama_sampler_i llama_sampler_llg_pda_i = {
    /* .name              = */ llama_sampler_llg_pda_name,
    /* .accept            = */ llama_sampler_llg_pda_accept,
    /* .apply             = */ llama_sampler_llg_pda_apply,
    /* .reset             = */ llama_sampler_llg_pda_reset,
    /* .clone             = */ llama_sampler_llg_pda_clone,
    /* .free              = */ llama_sampler_llg_pda_free,
    /* .backend_init      = */ nullptr,
    /* .backend_accept    = */ nullptr,
    /* .backend_apply     = */ nullptr,
    /* .backend_set_input = */ nullptr,
    /* .backend_reset     = */ nullptr,
    /* .copy_state        = */ llama_sampler_llg_pda_copy_state,
};

} // namespace

llama_sampler * llama_sampler_init_llg_from_pieces(
        const std::vector<std::string> & vocab_pieces,
        llama_token                      eos_token,
        const char                     * grammar_kind,
        const char                     * grammar_data) {
    const std::string kind = grammar_kind ? grammar_kind : "";
    const std::string data = grammar_data ? grammar_data : "";

    bool hit = false;
    auto prog = get_pda_cache().get_or_compile_program(kind, data, hit);
    g_tl_last_init_cache_hit = hit;
    if (!prog || !prog->valid) {
        return nullptr;
    }

    auto vidx = std::make_shared<pda_vocab_index>();
    vidx->vocab        = nullptr;
    vidx->n_vocab      = static_cast<int32_t>(vocab_pieces.size());
    vidx->eos_token    = eos_token;
    vidx->vocab_pieces = vocab_pieces;
    vidx->finalize_buckets();

    auto * ctx = new llama_sampler_llg_pda();
    ctx->vidx         = std::move(vidx);
    ctx->prog         = std::move(prog);
    ctx->grammar_kind = kind;
    ctx->grammar_data = data;
    ctx->cur_state    = ctx->prog->initial_state();
    return llama_sampler_init(&llama_sampler_llg_pda_i, ctx);
}

#ifdef LLAMA_USE_LLGUIDANCE

#    include "llguidance.h"

struct llama_sampler_llg {
    const llama_vocab * vocab;
    std::string         grammar_kind;
    std::string         grammar_data;
    LlgTokenizer *      tokenizer;
    LlgMatcher *        grammar;
};

static LlgMatcher * llama_sampler_llg_new(LlgTokenizer * tokenizer, const char * grammar_kind,
                                          const char * grammar_data) {
    LlgConstraintInit cinit;
    llg_constraint_init_set_defaults(&cinit, tokenizer);
    const char * log_level = getenv("LLGUIDANCE_LOG_LEVEL");
    if (log_level && *log_level) {
        cinit.log_stderr_level = atoi(log_level);
    }
    auto c = llg_new_matcher(&cinit, grammar_kind, grammar_data);
    if (llg_matcher_get_error(c)) {
        LOG_ERR("llg error: %s\n", llg_matcher_get_error(c));
        llg_free_matcher(c);
        return nullptr;
    }

    return c;
}

static const char * llama_sampler_llg_name(const llama_sampler * /*smpl*/) {
    return "llguidance";
}

static void llama_sampler_llg_accept_impl(llama_sampler * smpl, llama_token token) {
    auto * ctx = (llama_sampler_llg *) smpl->ctx;
    if (ctx->grammar) {
        llg_matcher_consume_token(ctx->grammar, token);
    }
}

static void llama_sampler_llg_apply(llama_sampler * smpl, llama_token_data_array * cur_p) {
    auto * ctx = (llama_sampler_llg *) smpl->ctx;
    if (ctx->grammar) {
        const uint32_t * mask = llg_matcher_get_mask(ctx->grammar);
        if (mask == nullptr) {
            if (llg_matcher_compute_mask(ctx->grammar) == 0) {
                mask = llg_matcher_get_mask(ctx->grammar);
            } else {
                LOG_ERR("llg error: %s\n", llg_matcher_get_error(ctx->grammar));
                llg_free_matcher(ctx->grammar);
                ctx->grammar = nullptr;
                return;
            }
        }

        for (size_t i = 0; i < cur_p->size; ++i) {
            auto token = cur_p->data[i].id;
            if ((mask[token / 32] & (1 << (token % 32))) == 0) {
                cur_p->data[i].logit = -INFINITY;
            }
        }
    }
}

static void llama_sampler_llg_reset(llama_sampler * smpl) {
    auto * ctx = (llama_sampler_llg *) smpl->ctx;
    if (ctx->grammar) {
        llg_matcher_reset(ctx->grammar);
    }
}

static llama_sampler * llama_sampler_llg_clone(const llama_sampler * smpl) {
    const auto * ctx = (const llama_sampler_llg *) smpl->ctx;

    auto * result = llama_sampler_init_llg(ctx->vocab, nullptr, nullptr);

    // copy the state
    {
        auto * result_ctx = (llama_sampler_llg *) result->ctx;

        if (ctx->grammar) {
            result_ctx->grammar_kind = ctx->grammar_kind;
            result_ctx->grammar_data = ctx->grammar_data;
            result_ctx->grammar      = llg_clone_matcher(ctx->grammar);
            result_ctx->tokenizer    = llg_clone_tokenizer(ctx->tokenizer);
        }
    }

    return result;
}

static void llama_sampler_llg_copy_state(const llama_sampler * src, llama_sampler * dst) {
    const auto * s = (const llama_sampler_llg *) src->ctx;
    auto *       d = (llama_sampler_llg *) dst->ctx;
    if (!s || !d) {
        return;
    }
    if (d->grammar) {
        llg_free_matcher(d->grammar);
        d->grammar = nullptr;
    }
    if (d->tokenizer) {
        llg_free_tokenizer(d->tokenizer);
        d->tokenizer = nullptr;
    }
    d->grammar_kind = s->grammar_kind;
    d->grammar_data = s->grammar_data;
    if (s->grammar) {
        d->grammar   = llg_clone_matcher(s->grammar);
        d->tokenizer = llg_clone_tokenizer(s->tokenizer);
    }
}

static void llama_sampler_llg_free(llama_sampler * smpl) {
    const auto * ctx = (const llama_sampler_llg *) smpl->ctx;

    if (ctx->grammar) {
        llg_free_matcher(ctx->grammar);
        llg_free_tokenizer(ctx->tokenizer);
    }

    delete ctx;
}

static llama_sampler_i llama_sampler_llg_i = {
    /* .name              = */ llama_sampler_llg_name,
    /* .accept            = */ llama_sampler_llg_accept_impl,
    /* .apply             = */ llama_sampler_llg_apply,
    /* .reset             = */ llama_sampler_llg_reset,
    /* .clone             = */ llama_sampler_llg_clone,
    /* .free              = */ llama_sampler_llg_free,
    /* .backend_init      = */ NULL,
    /* .backend_accept    = */ NULL,
    /* .backend_apply     = */ NULL,
    /* .backend_set_input = */ NULL,
    /* .backend_reset     = */ NULL,
    /* .copy_state        = */ llama_sampler_llg_copy_state,
};

static size_t llama_sampler_llg_tokenize_fn(const void * user_data, const uint8_t * bytes, size_t bytes_len,
                                            uint32_t * output_tokens, size_t output_tokens_len) {
    const llama_vocab * vocab = (const llama_vocab *) user_data;
    int                 r     = 0;
    try {
        r = llama_tokenize(vocab, (const char *) bytes, bytes_len, (int32_t *) output_tokens, output_tokens_len, false,
                           true);
    } catch (const std::exception & e) {
        GGML_ABORT("llama_tokenize failed: %s\n", e.what());
    }
    if (r < 0) {
        return -r;
    }
    return r;
}

static LlgTokenizer * llama_sampler_llg_new_tokenizer(const llama_vocab * vocab) {
    static std::mutex          tok_mu;
    static const llama_vocab * vocab_cache     = nullptr;
    static LlgTokenizer *      tokenizer_cache = nullptr;

    {
        std::lock_guard<std::mutex> lk(tok_mu);
        if (vocab_cache == vocab && tokenizer_cache != nullptr) {
            return llg_clone_tokenizer(tokenizer_cache);
        }
    }

    auto tok_eos = llama_vocab_eot(vocab);
    if (tok_eos == LLAMA_TOKEN_NULL) {
        tok_eos = llama_vocab_eos(vocab);
    }

    size_t vocab_size = llama_vocab_n_tokens(vocab);

    auto token_lens       = new uint32_t[vocab_size];
    auto token_bytes_size = vocab_size * 16 + 1024 * 1024;
    auto token_bytes      = new uint8_t[token_bytes_size];

    size_t offset = 0;
    for (size_t i = 0; i < vocab_size; i++) {
        size_t max_token = 1024;
        if (token_bytes_size - offset < max_token) {
            GGML_ABORT("token_bytes buffer too small\n");
        }

        llama_token token = i;
        auto        dp    = (char *) token_bytes + offset;
        auto        size  = llama_detokenize(vocab, &token, 1, dp, max_token, false, false);
        if (size < 0) {
            GGML_ABORT("llama_detokenize failed\n");
        }
        if (size == 0) {
            size = llama_detokenize(vocab, &token, 1, dp + 1, max_token - 1, false, true);
            if (size < 0) {
                GGML_ABORT("llama_detokenize failed\n");
            }
            if (size != 0) {
                *dp = '\xff';  // special token prefix marker
                size += 1;
            }
        }

        token_lens[i] = size;
        offset += size;
    }

    LlgTokenizerInit tinit = {
        /* .vocab_size                         = */ (uint32_t) vocab_size,
        /* .tok_eos                            = */ (uint32_t) tok_eos,
        /* .token_lens                         = */ token_lens,
        /* .token_bytes                        = */ token_bytes,
        /* .tokenizer_json                     = */ nullptr,
        /* .tokenize_assumes_string            = */ true,
        /* .tokenize_fn                        = */ llama_sampler_llg_tokenize_fn,
        /* .use_approximate_greedy_tokenize_fn = */ false,
        /* .tokenize_user_data                 = */ vocab,
        /* .slices                             = */ nullptr,
    };

    char           error_buffer[1024];
    LlgTokenizer * tokenizer = llg_new_tokenizer(&tinit, error_buffer, sizeof(error_buffer));

    delete[] token_bytes;
    delete[] token_lens;

    if (tokenizer == nullptr) {
        LOG_ERR("llg tokenizer error: %s\n", error_buffer);
        return tokenizer;
    }

    std::lock_guard<std::mutex> lk(tok_mu);
    if (tokenizer_cache) {
        llg_free_tokenizer(tokenizer_cache);
    }
    vocab_cache     = vocab;
    tokenizer_cache = tokenizer;

    return llg_clone_tokenizer(tokenizer_cache);
}

// Thread-safe 64-entry LRU cache of compiled Rust `LlgMatcher` prototypes.
// Cloning a compiled `LlgMatcher` via `llg_clone_matcher()` takes < 0.1 ms instead of 120-600 ms.
struct rust_llg_matcher_cache {
    struct entry {
        LlgTokenizer * tokenizer = nullptr;
        LlgMatcher *   matcher   = nullptr;
    };

    std::mutex mu;
    using list_t = std::list<std::pair<llg_cache_key, entry>>;
    list_t lru_list;
    std::unordered_map<llg_cache_key, list_t::iterator, llg_cache_key_hash> lru_map;

    ~rust_llg_matcher_cache() {
        clear();
    }

    bool get_or_compile(
            const llama_vocab * vocab,
            const std::string & kind,
            const std::string & data,
            LlgTokenizer     ** out_tok,
            LlgMatcher       ** out_matcher,
            bool              & out_hit) {
        llg_cache_key key{ vocab, kind, data, fnv1a_hash_str(kind, data) };
        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = lru_map.find(key);
            if (it != lru_map.end()) {
                lru_list.splice(lru_list.begin(), lru_list, it->second);
                out_hit = true;
                g_llg_cache_hits.fetch_add(1, std::memory_order_relaxed);
                if (it->second->second.matcher != nullptr) {
                    *out_tok     = llg_clone_tokenizer(it->second->second.tokenizer);
                    *out_matcher = llg_clone_matcher(it->second->second.matcher);
                    return true;
                }
                *out_tok     = nullptr;
                *out_matcher = nullptr;
                return false;
            }
        }

        out_hit = false;
        g_llg_cache_misses.fetch_add(1, std::memory_order_relaxed);

        LlgTokenizer * tok = llama_sampler_llg_new_tokenizer(vocab);
        LlgMatcher   * mat = tok ? llama_sampler_llg_new(tok, kind.c_str(), data.c_str()) : nullptr;
        if (!mat) {
            if (tok) {
                llg_free_tokenizer(tok);
            }
            *out_tok     = nullptr;
            *out_matcher = nullptr;
            return false;
        }

        LlgTokenizer * ret_tok = llg_clone_tokenizer(tok);
        LlgMatcher   * ret_mat = llg_clone_matcher(mat);

        {
            std::lock_guard<std::mutex> lk(mu);
            auto it = lru_map.find(key);
            if (it != lru_map.end()) {
                llg_free_matcher(mat);
                llg_free_tokenizer(tok);
                lru_list.splice(lru_list.begin(), lru_list, it->second);
            } else {
                if (lru_list.size() >= kLlgGrammarCacheCapacity) {
                    auto & ev = lru_list.back().second;
                    if (ev.matcher)   llg_free_matcher(ev.matcher);
                    if (ev.tokenizer) llg_free_tokenizer(ev.tokenizer);
                    lru_map.erase(lru_list.back().first);
                    lru_list.pop_back();
                }
                lru_list.emplace_front(std::move(key), entry{ tok, mat });
                lru_map[lru_list.front().first] = lru_list.begin();
            }
        }

        *out_tok     = ret_tok;
        *out_matcher = ret_mat;
        return true;
    }

    void clear() {
        std::lock_guard<std::mutex> lk(mu);
        for (auto & kv : lru_list) {
            if (kv.second.matcher)   llg_free_matcher(kv.second.matcher);
            if (kv.second.tokenizer) llg_free_tokenizer(kv.second.tokenizer);
        }
        lru_map.clear();
        lru_list.clear();
    }
};

static rust_llg_matcher_cache & get_rust_llg_cache() {
    static rust_llg_matcher_cache cache;
    return cache;
}

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab, const char * grammar_kind,
                                       const char * grammar_data) {
    auto * ctx = new llama_sampler_llg;

    if (grammar_kind != nullptr && grammar_kind[0] != '\0') {
        LlgTokenizer * tokenizer = nullptr;
        LlgMatcher   * grammar   = nullptr;
        bool           hit       = false;
        get_rust_llg_cache().get_or_compile(vocab, grammar_kind, grammar_data ? grammar_data : "",
                                            &tokenizer, &grammar, hit);
        g_tl_last_init_cache_hit = hit;
        *ctx = {
            /* .vocab        = */ vocab,
            /* .grammar_kind = */ grammar_kind,
            /* .grammar_data = */ grammar_data ? grammar_data : "",
            /* .tokenizer    = */ tokenizer,
            /* .grammar      = */ grammar,
        };
        if (ctx->grammar) {
            GGML_ASSERT(((size_t) llama_vocab_n_tokens(vocab) + 31) / 32 * 4 ==
                        llg_matcher_get_mask_byte_size(ctx->grammar));
        }
    } else {
        g_tl_last_init_cache_hit = false;
        *ctx = {
            /* .vocab        = */ vocab,
            /* .grammar_kind = */ {},
            /* .grammar_data = */ {},
            /* .tokenizer    = */ nullptr,
            /* .grammar      = */ nullptr,
        };
    }

    return llama_sampler_init(
        /* .iface = */ &llama_sampler_llg_i,
        /* .ctx   = */ ctx);
}

bool llama_sampler_is_llg(const llama_sampler * smpl) {
    return smpl != nullptr &&
           (smpl->iface == &llama_sampler_llg_i || smpl->iface == &llama_sampler_llg_pda_i);
}

std::vector<llama_token> llama_sampler_llg_compute_ff_tokens(llama_sampler * smpl, size_t max_tokens) {
    std::vector<llama_token> out;
    if (!smpl || max_tokens == 0) {
        return out;
    }
    if (smpl->iface == &llama_sampler_llg_pda_i) {
        return static_cast<llama_sampler_llg_pda *>(smpl->ctx)->compute_ff(max_tokens);
    }
    if (smpl->iface == &llama_sampler_llg_i) {
        auto * ctx = static_cast<llama_sampler_llg *>(smpl->ctx);
        if (!ctx || !ctx->grammar) {
            return out;
        }
        std::vector<uint32_t> buf(max_tokens);
        const int32_t n = llg_matcher_compute_ff_tokens(ctx->grammar, buf.data(), buf.size());
        if (n > 0) {
            const size_t count = std::min<size_t>(static_cast<size_t>(n), max_tokens);
            out.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                out.push_back(static_cast<llama_token>(buf[i]));
            }
        }
    }
    return out;
}

bool llama_sampler_llg_rollback(llama_sampler * smpl, size_t num_tokens) {
    if (!smpl) {
        return false;
    }
    if (smpl->iface == &llama_sampler_llg_pda_i) {
        return static_cast<llama_sampler_llg_pda *>(smpl->ctx)->rollback(num_tokens);
    }
    if (smpl->iface == &llama_sampler_llg_i) {
        auto * ctx = static_cast<llama_sampler_llg *>(smpl->ctx);
        if (!ctx || !ctx->grammar) {
            return false;
        }
        if (num_tokens == 0) {
            return true;
        }
        return llg_matcher_rollback(ctx->grammar, num_tokens) == 0;
    }
    return false;
}

bool common_llg_can_compile(const llama_vocab * vocab, const char * grammar_kind,
                            const char * grammar_data, bool * out_cache_hit) {
    if (!vocab || !grammar_kind || !grammar_data || grammar_data[0] == '\0') {
        if (out_cache_hit) *out_cache_hit = false;
        return false;
    }
    LlgTokenizer * tok = nullptr;
    LlgMatcher   * mat = nullptr;
    bool           hit = false;
    const bool ok = get_rust_llg_cache().get_or_compile(vocab, grammar_kind, grammar_data, &tok, &mat, hit);
    g_tl_last_init_cache_hit = hit;
    if (out_cache_hit) *out_cache_hit = hit;
    if (mat) llg_free_matcher(mat);
    if (tok) llg_free_tokenizer(tok);
    return ok;
}

void common_llg_cache_clear() {
    get_pda_cache().clear();
    get_rust_llg_cache().clear();
    g_llg_cache_hits.store(0, std::memory_order_relaxed);
    g_llg_cache_misses.store(0, std::memory_order_relaxed);
    g_tl_last_init_cache_hit = false;
}

#else

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab, const char * grammar_kind,
                                       const char * grammar_data) {
    if (!vocab || !grammar_data || grammar_data[0] == '\0') {
        g_tl_last_init_cache_hit = false;
        return nullptr;
    }
    const std::string kind = grammar_kind ? grammar_kind : "json_schema";
    const std::string data = grammar_data;

    bool hit = false;
    auto prog = get_pda_cache().get_or_compile_program(kind, data, hit);
    g_tl_last_init_cache_hit = hit;
    if (!prog || !prog->valid) {
        LOG_WRN("llguidance (cmake -DLLAMA_LLGUIDANCE=ON) is not enabled and fallback PDA could not compile grammar\n");
        return nullptr;
    }

    auto vidx = get_pda_cache().get_or_build_vocab(vocab);
    if (!vidx) {
        return nullptr;
    }

    auto * ctx = new llama_sampler_llg_pda();
    ctx->vidx         = std::move(vidx);
    ctx->prog         = std::move(prog);
    ctx->grammar_kind = kind;
    ctx->grammar_data = data;
    ctx->cur_state    = ctx->prog->initial_state();
    return llama_sampler_init(&llama_sampler_llg_pda_i, ctx);
}

bool llama_sampler_is_llg(const llama_sampler * smpl) {
    return smpl != nullptr && smpl->iface == &llama_sampler_llg_pda_i;
}

std::vector<llama_token> llama_sampler_llg_compute_ff_tokens(llama_sampler * smpl, size_t max_tokens) {
    if (!smpl || max_tokens == 0 || smpl->iface != &llama_sampler_llg_pda_i) {
        return {};
    }
    return static_cast<llama_sampler_llg_pda *>(smpl->ctx)->compute_ff(max_tokens);
}

bool llama_sampler_llg_rollback(llama_sampler * smpl, size_t num_tokens) {
    if (!smpl || smpl->iface != &llama_sampler_llg_pda_i) {
        return false;
    }
    return static_cast<llama_sampler_llg_pda *>(smpl->ctx)->rollback(num_tokens);
}

bool common_llg_can_compile(const llama_vocab * vocab, const char * grammar_kind,
                            const char * grammar_data, bool * out_cache_hit) {
    if (!vocab || !grammar_data || grammar_data[0] == '\0') {
        if (out_cache_hit) *out_cache_hit = false;
        return false;
    }
    const std::string kind = grammar_kind ? grammar_kind : "json_schema";
    const std::string data = grammar_data;
    bool hit = false;
    auto prog = get_pda_cache().get_or_compile_program(kind, data, hit);
    g_tl_last_init_cache_hit = hit;
    if (out_cache_hit) *out_cache_hit = hit;
    return prog != nullptr && prog->valid;
}

void common_llg_cache_clear() {
    get_pda_cache().clear();
    g_llg_cache_hits.store(0, std::memory_order_relaxed);
    g_llg_cache_misses.store(0, std::memory_order_relaxed);
    g_tl_last_init_cache_hit = false;
}

#endif  // LLAMA_USE_LLGUIDANCE

bool common_llg_last_init_cache_hit() {
    return g_tl_last_init_cache_hit;
}

uint64_t common_llg_cache_hits() {
    return g_llg_cache_hits.load(std::memory_order_relaxed);
}

uint64_t common_llg_cache_misses() {
    return g_llg_cache_misses.load(std::memory_order_relaxed);
}
