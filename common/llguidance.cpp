#include "sampling.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
// Self-Contained Deterministic JSON-Schema / Structured-Output PDA Engine
//
// Provides deterministic Jump-Forward (`compute_ff_tokens`) and O(1) exact
// speculative `rollback(n)` regardless of whether the external Rust `llguidance`
// static library (`LLAMA_USE_LLGUIDANCE`) is linked.
// =============================================================================

namespace {

enum pda_op_kind {
    PDA_OP_LITERAL = 0,
    PDA_OP_STRING_BODY, // consumes JSON string contents up to and including closing '"'
    PDA_OP_INTEGER,     // -?(0|[1-9][0-9]*)
    PDA_OP_NUMBER,      // -?(0|[1-9][0-9]*)(\.[0-9]+)?
    PDA_OP_BOOLEAN,     // true | false
    PDA_OP_ENUM,        // finite set of JSON-encoded alternatives (up to 64)
    PDA_OP_DONE,        // accepting state (EOS/EOG)
};

struct pda_op {
    pda_op_kind              kind = PDA_OP_DONE;
    std::string              lit;
    std::vector<std::string> choices;
};

struct pda_state {
    int32_t  op_idx      = 0;
    uint32_t sub_pos     = 0;
    uint64_t active_mask = ~UINT64_C(0);
    bool     dead        = false;

    bool operator==(const pda_state & o) const {
        return op_idx == o.op_idx && sub_pos == o.sub_pos &&
               active_mask == o.active_mask && dead == o.dead;
    }
};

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

static bool compile_json_schema_node(const nlohmann::ordered_json & schema, std::vector<pda_op> & ops) {
    if (!schema.is_object()) {
        return false;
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

    const std::string type = schema.value("type", std::string());

    if (type == "object" || (type.empty() && schema.contains("properties"))) {
        append_literal_op(ops, "{");

        std::vector<std::string> keys;
        if (schema.contains("required") && schema.at("required").is_array()) {
            for (const auto & r : schema.at("required")) {
                if (r.is_string()) {
                    keys.push_back(r.get<std::string>());
                }
            }
        }
        if (schema.contains("properties") && schema.at("properties").is_object()) {
            for (const auto & kv : schema.at("properties").items()) {
                if (std::find(keys.begin(), keys.end(), kv.key()) == keys.end()) {
                    keys.push_back(kv.key());
                }
            }
        }

        const auto props = schema.contains("properties") && schema.at("properties").is_object()
                ? schema.at("properties")
                : nlohmann::ordered_json::object();

        for (size_t i = 0; i < keys.size(); ++i) {
            if (i > 0) {
                append_literal_op(ops, ",");
            }
            append_literal_op(ops, json_escape_str(keys[i]) + ":");
            if (props.contains(keys[i]) && props.at(keys[i]).is_object()) {
                if (!compile_json_schema_node(props.at(keys[i]), ops)) {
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

    if (type == "string") {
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
            if (!compile_json_schema_node(parsed, ops)) {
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

    pda_state initial_state() const {
        pda_state st{};
        st.op_idx      = 0;
        st.sub_pos     = 0;
        st.active_mask = ~UINT64_C(0);
        st.dead        = !valid;
        if (valid && !ops.empty() && ops[0].kind == PDA_OP_ENUM) {
            const size_t nc = ops[0].choices.size();
            st.active_mask = (nc >= 64) ? ~UINT64_C(0) : ((UINT64_C(1) << nc) - 1u);
        }
        return st;
    }

    void advance_op(pda_state & st) const {
        st.op_idx += 1;
        st.sub_pos = 0;
        if (st.op_idx < static_cast<int32_t>(ops.size()) && ops[static_cast<size_t>(st.op_idx)].kind == PDA_OP_ENUM) {
            const size_t nc = ops[static_cast<size_t>(st.op_idx)].choices.size();
            st.active_mask = (nc >= 64) ? ~UINT64_C(0) : ((UINT64_C(1) << nc) - 1u);
        } else {
            st.active_mask = ~UINT64_C(0);
        }
    }

    bool is_accepting(const pda_state & st) const {
        if (st.dead || !valid || st.op_idx < 0 || st.op_idx >= static_cast<int32_t>(ops.size())) {
            return false;
        }
        const auto & op = ops[static_cast<size_t>(st.op_idx)];
        if (op.kind == PDA_OP_DONE) {
            return true;
        }
        // A terminal integer/number at the end of root can accept EOS directly
        if ((op.kind == PDA_OP_INTEGER && (st.sub_pos == 2 || st.sub_pos == 3)) ||
            (op.kind == PDA_OP_NUMBER  && (st.sub_pos == 2 || st.sub_pos == 3 || st.sub_pos == 5))) {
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
                // Transition to next op (e.g. ',' or '}')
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
                } else if (st.sub_pos == 3) {
                    if (c == '.')               { st.sub_pos = 4; return true; }
                } else if (st.sub_pos == 4) {
                    if (c >= '0' && c <= '9')   { st.sub_pos = 5; return true; }
                    st.dead = true;
                    return false;
                } else if (st.sub_pos == 5) {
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
                    // If the unique remaining match completed, advance to next op
                    if ((next_mask & (next_mask - 1u)) == 0 && exact_done >= 0 &&
                        st.sub_pos == op.choices[static_cast<size_t>(exact_done)].size()) {
                        advance_op(st);
                    }
                    return true;
                }
                // Check if an already-complete choice can transition to next op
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

            case PDA_OP_DONE:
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
                // Find longest common prefix across all active enum choices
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

struct llama_sampler_llg_pda {
    const llama_vocab *      vocab = nullptr;
    std::vector<std::string> vocab_pieces;
    llama_token              eos_token = LLAMA_TOKEN_NULL;
    std::string              grammar_kind;
    std::string              grammar_data;

    pda_program              prog;
    pda_state                cur_state;
    std::vector<pda_state>   history; // O(1) rollback stack (previous states before each accepted token)

    // Fast first-byte bucket index for greedy longest-token matching in compute_ff_tokens
    std::array<std::vector<llama_token>, 256> by_first_byte;

    void build_vocab_index() {
        for (auto & bucket : by_first_byte) {
            bucket.clear();
        }
        if (vocab != nullptr) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            vocab_pieces.resize(static_cast<size_t>(n_vocab));
            eos_token = llama_vocab_eot(vocab);
            if (eos_token == LLAMA_TOKEN_NULL) {
                eos_token = llama_vocab_eos(vocab);
            }
            for (llama_token tid = 0; tid < n_vocab; ++tid) {
                if (llama_vocab_is_eog(vocab, tid)) {
                    vocab_pieces[static_cast<size_t>(tid)].clear();
                    continue;
                }
                vocab_pieces[static_cast<size_t>(tid)] = common_token_to_piece(vocab, tid, /*special=*/ false);
            }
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

    bool is_eog_token(llama_token tok) const {
        if (vocab != nullptr) {
            return llama_vocab_is_eog(vocab, tok);
        }
        return tok == eos_token;
    }

    bool token_allowed(const pda_state & st, llama_token tok, pda_state * out_next = nullptr) const {
        if (st.dead || !prog.valid) {
            return false;
        }
        if (is_eog_token(tok)) {
            if (prog.is_accepting(st)) {
                if (out_next) {
                    *out_next = st;
                }
                return true;
            }
            return false;
        }
        if (tok < 0 || static_cast<size_t>(tok) >= vocab_pieces.size()) {
            return false;
        }
        const std::string & piece = vocab_pieces[static_cast<size_t>(tok)];
        if (piece.empty()) {
            return false;
        }
        pda_state tmp = st;
        for (unsigned char c : piece) {
            if (!prog.step_byte(tmp, c)) {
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
        if (!prog.valid || cur_state.dead || max_tokens == 0) {
            return result;
        }
        const std::string forced = prog.forced_bytes_from(cur_state, 512);
        if (forced.empty()) {
            return result;
        }

        // First try vocab's canonical tokenizer when real llama_vocab is available;
        // verify every token stays strictly within `forced` bytes and advances `tmp`.
        if (vocab != nullptr) {
            std::vector<llama_token> cand = common_tokenize(vocab, forced, /*add_special=*/ false, /*parse_special=*/ false);
            if (!cand.empty()) {
                pda_state tmp = cur_state;
                size_t consumed = 0;
                bool all_ok = true;
                for (llama_token tok : cand) {
                    if (result.size() >= max_tokens) {
                        break;
                    }
                    if (tok < 0 || static_cast<size_t>(tok) >= vocab_pieces.size()) {
                        all_ok = false;
                        break;
                    }
                    const std::string & piece = vocab_pieces[static_cast<size_t>(tok)];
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
            const auto & bucket = by_first_byte[static_cast<unsigned char>(forced[pos])];
            llama_token best_tok = LLAMA_TOKEN_NULL;
            pda_state   best_nxt{};
            size_t      best_len = 0;

            for (llama_token tok : bucket) {
                const std::string & piece = vocab_pieces[static_cast<size_t>(tok)];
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
    if (!ctx || !ctx->prog.valid) {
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
    if (!ctx || !ctx->prog.valid || !cur_p) {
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
    if (!ctx) {
        return;
    }
    ctx->cur_state = ctx->prog.initial_state();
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
    auto * ctx = new llama_sampler_llg_pda();
    ctx->vocab        = nullptr;
    ctx->vocab_pieces = vocab_pieces;
    ctx->eos_token    = eos_token;
    ctx->grammar_kind = grammar_kind ? grammar_kind : "";
    ctx->grammar_data = grammar_data ? grammar_data : "";

    if (!ctx->prog.compile(ctx->grammar_kind, ctx->grammar_data)) {
        delete ctx;
        return nullptr;
    }
    ctx->cur_state = ctx->prog.initial_state();
    ctx->build_vocab_index();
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
    // TODO store the tokenizer in the vocab somehow
    static const llama_vocab * vocab_cache;
    static LlgTokenizer *      tokenizer_cache;

    if (vocab_cache == vocab) {
        return llg_clone_tokenizer(tokenizer_cache);
    }

    auto tok_eos = llama_vocab_eot(vocab);
    if (tok_eos == LLAMA_TOKEN_NULL) {
        tok_eos = llama_vocab_eos(vocab);
    }

    size_t vocab_size = llama_vocab_n_tokens(vocab);

    auto token_lens       = new uint32_t[vocab_size];
    // we typically have ~7 bytes per token; let's go on the safe side here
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

    if (tokenizer_cache) {
        llg_free_tokenizer(tokenizer_cache);
    }
    vocab_cache     = vocab;
    tokenizer_cache = tokenizer;

    return llg_clone_tokenizer(tokenizer_cache);
}

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab, const char * grammar_kind,
                                       const char * grammar_data) {
    auto * ctx = new llama_sampler_llg;

    if (grammar_kind != nullptr && grammar_kind[0] != '\0') {
        auto tokenizer = llama_sampler_llg_new_tokenizer(vocab);
        *ctx           = {
            /* .vocab        = */ vocab,
            /* .grammar_kind = */ grammar_kind,
            /* .grammar_data = */ grammar_data,
            /* .tokenizer    = */ tokenizer,
            /* .grammar      = */ llama_sampler_llg_new(tokenizer, grammar_kind, grammar_data),
        };
        if (ctx->grammar) {
            GGML_ASSERT(((size_t) llama_vocab_n_tokens(vocab) + 31) / 32 * 4 ==
                        llg_matcher_get_mask_byte_size(ctx->grammar));
        }
    } else {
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

#else

llama_sampler * llama_sampler_init_llg(const llama_vocab * vocab, const char * grammar_kind,
                                       const char * grammar_data) {
    if (!vocab || !grammar_data || grammar_data[0] == '\0') {
        return nullptr;
    }
    auto * ctx = new llama_sampler_llg_pda();
    ctx->vocab        = vocab;
    ctx->grammar_kind = grammar_kind ? grammar_kind : "json_schema";
    ctx->grammar_data = grammar_data;
    if (!ctx->prog.compile(ctx->grammar_kind, ctx->grammar_data)) {
        delete ctx;
        LOG_WRN("llguidance (cmake -DLLAMA_LLGUIDANCE=ON) is not enabled and fallback PDA could not compile grammar\n");
        return nullptr;
    }
    ctx->cur_state = ctx->prog.initial_state();
    ctx->build_vocab_index();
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

#endif  // LLAMA_USE_LLGUIDANCE
