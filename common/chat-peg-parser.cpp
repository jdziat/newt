#include "chat-peg-parser.h"

#include <nlohmann/json.hpp>

#include <cctype>
#include <string_view>

using json = nlohmann::json;

static std::string_view trim_trailing_space(std::string_view sv, int max = -1) {
    int count = 0;
    while (!sv.empty() && std::isspace(static_cast<unsigned char>(sv.back()))) {
        if (max != -1 && count <= max) {
            break;
        }
        sv.remove_suffix(1);
        count++;
    }
    return sv;
}

void common_chat_peg_mapper::from_ast(const common_peg_ast_arena & arena, const common_peg_parse_result & result) {
    arena.visit(result, [this](const common_peg_ast_node & node) {
        map(node);
    });
}

void common_chat_peg_mapper::map(const common_peg_ast_node & node) {
    bool is_reasoning = node.tag == common_chat_peg_builder::REASONING;
    bool is_content = node.tag == common_chat_peg_builder::CONTENT;

    if (is_reasoning) {
        result.reasoning_content = std::string(trim_trailing_space(node.text));
    }

    if (is_content) {
        result.content = std::string(trim_trailing_space(node.text));
    }
}

void common_chat_peg_native_mapper::map(const common_peg_ast_node & node) {
    common_chat_peg_mapper::map(node);

    bool is_tool_open = node.tag == common_chat_peg_native_builder::TOOL_OPEN;
    bool is_tool_name = node.tag == common_chat_peg_native_builder::TOOL_NAME;
    bool is_tool_id = node.tag == common_chat_peg_native_builder::TOOL_ID;
    bool is_tool_args = node.tag == common_chat_peg_native_builder::TOOL_ARGS;

    if (is_tool_open) {
        result.tool_calls.emplace_back();
        current_tool = &result.tool_calls.back();
    }

    if (is_tool_id && current_tool) {
        current_tool->id = std::string(trim_trailing_space(node.text));
    }

    if (is_tool_name && current_tool) {
        current_tool->name = std::string(trim_trailing_space(node.text));
    }

    if (is_tool_args && current_tool) {
        current_tool->arguments = std::string(trim_trailing_space(node.text));
    }
}

void common_chat_peg_constructed_mapper::map(const common_peg_ast_node & node) {
    common_chat_peg_mapper::map(node);

    bool is_tool_open = node.tag == common_chat_peg_constructed_builder::TOOL_OPEN;
    bool is_tool_name = node.tag == common_chat_peg_constructed_builder::TOOL_NAME;
    bool is_tool_close = node.tag == common_chat_peg_constructed_builder::TOOL_CLOSE;
    bool is_arg_open = node.tag == common_chat_peg_constructed_builder::TOOL_ARG_OPEN;
    bool is_arg_close = node.tag == common_chat_peg_constructed_builder::TOOL_ARG_CLOSE;
    bool is_arg_name = node.tag == common_chat_peg_constructed_builder::TOOL_ARG_NAME;
    bool is_arg_string = node.tag == common_chat_peg_constructed_builder::TOOL_ARG_STRING_VALUE;
    bool is_arg_json = node.tag == common_chat_peg_constructed_builder::TOOL_ARG_JSON_VALUE;

    if (is_tool_open) {
        result.tool_calls.emplace_back();
        current_tool = &result.tool_calls.back();
        arg_count = 0;
    }

    if (is_tool_name) {
        current_tool->name = std::string(node.text);
        current_tool->arguments = "{";
    }

    if (is_arg_open) {
        needs_closing_quote = false;
    }

    if (is_arg_name && current_tool) {
        if (arg_count > 0) {
            current_tool->arguments += ",";
        }
        current_tool->arguments += json(trim_trailing_space(node.text)).dump() + ":";
        ++arg_count;
    }

    if (is_arg_string && current_tool) {
        // Serialize to JSON, but exclude the end quote
        std::string dumped = json(trim_trailing_space(node.text)).dump();
        current_tool->arguments += dumped.substr(0, dumped.size() - 1);
        needs_closing_quote = true;
    }

    if (is_arg_close && current_tool) {
        if (needs_closing_quote) {
            current_tool->arguments += "\"";
            needs_closing_quote = false;
        }
    }

    if (is_arg_json && current_tool) {
        current_tool->arguments += std::string(trim_trailing_space(node.text));
    }

    if (is_tool_close && current_tool) {
        if (needs_closing_quote) {
            current_tool->arguments += "\"";
            needs_closing_quote = false;
        }
        current_tool->arguments += "}";
    }
}

// -----------------------------------------------------------------------------
// Gemma-4 argument dialect -> JSON conversion
//
// Gemma-4 emits tool-call arguments in its own delimited dialect rather than
// JSON. The body captured by the TOOL_ARGS node is the *interior* of the outer
// {...} (the handler's '{' and '}<tool_call|>' literals sit outside tool_args).
// String values are wrapped in the <|"|> delimiter on both sides; numbers and
// booleans are bare; nested objects use <|"|>-escaped keys; arrays hold dialect
// values. Example body:
//   loc:<|"|>NYC<|"|>,opts:{<|"|>unit<|"|>:<|"|>C<|"|>},tags:[<|"|>a<|"|>,<|"|>b<|"|>]
// which must become:
//   {"loc":"NYC","opts":{"unit":"C"},tags:["a","b"]}
//
// The conversion is a single deterministic recursive-descent pass. String
// bodies are consumed until the *closing* <|"|> delimiter and never
// brace-balanced, so '{'/'}' inside a string stay literal (upstream #21384),
// and inner text is JSON-escaped via nlohmann json(...).dump().
namespace {

constexpr std::string_view GEMMA4_STR_DELIM = "<|\"|>";

struct gemma4_args_converter {
    std::string_view s;
    size_t pos = 0;
    std::string out;
    // Set to false if the body is structurally incomplete (e.g. an unterminated
    // <|"|> string). This happens when `until("}<tool_call|>")` stops early on a
    // partial delimiter match while streaming. Callers defer emitting incomplete
    // results to keep the streaming diff monotonic.
    bool complete = true;

    explicit gemma4_args_converter(std::string_view body) : s(body) {}

    bool eof() const { return pos >= s.size(); }

    void skip_ws() {
        while (pos < s.size() && std::isspace(static_cast<unsigned char>(s[pos]))) {
            pos++;
        }
    }

    bool starts_with(std::string_view lit) const {
        return s.size() - pos >= lit.size() && s.compare(pos, lit.size(), lit) == 0;
    }

    // Consume a <|"|> ... <|"|> string body and return the raw (unescaped) inner text.
    std::string read_string_raw() {
        // caller guarantees we start at the opening delimiter
        pos += GEMMA4_STR_DELIM.size();
        size_t start = pos;
        while (pos < s.size() && !starts_with(GEMMA4_STR_DELIM)) {
            pos++;
        }
        std::string raw(s.substr(start, pos - start));
        if (starts_with(GEMMA4_STR_DELIM)) {
            pos += GEMMA4_STR_DELIM.size();
        } else {
            // Reached end of body without the closing delimiter -> incomplete.
            complete = false;
        }
        return raw;
    }

    std::string read_json_string_raw() {
        pos++;
        std::string raw;
        bool escaped = false;
        while (pos < s.size()) {
            char c = s[pos++];
            if (escaped) { raw.push_back(c); escaped = false; continue; }
            if (c == '\\') { raw.push_back(c); escaped = true; continue; }
            if (c == '"') return raw;
            raw.push_back(c);
        }
        complete = false;
        return raw;
    }

    void emit_string() {
        std::string raw = read_string_raw();
        out += json(raw).dump();
    }

    // A bare run: number, bool, null, or (defensively) an unquoted string,
    // terminated by a structural character.
    void emit_bare() {
        size_t start = pos;
        while (pos < s.size() && s[pos] != ',' && s[pos] != '}' && s[pos] != ']') {
            pos++;
        }
        std::string_view tok = s.substr(start, pos - start);
        // trim surrounding whitespace
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.front()))) {
            tok.remove_prefix(1);
        }
        while (!tok.empty() && std::isspace(static_cast<unsigned char>(tok.back()))) {
            tok.remove_suffix(1);
        }
        if (tok == "true" || tok == "false" || tok == "null") {
            out += std::string(tok);
            return;
        }
        // Emit as a JSON number only if the token is a *valid* JSON number;
        // otherwise emit it as a JSON string. This keeps the output valid JSON for
        // Gemma-dialect bare tokens that look numeric but are not valid JSON
        // (e.g. ".5", "007", "1.2.3") -- without dropping the whole tool call.
        auto as_number = json::parse(std::string(tok), /* cb = */ nullptr, /* allow_exceptions = */ false);
        if (!as_number.is_discarded() && as_number.is_number()) {
            out += std::string(tok);
        } else {
            out += json(std::string(tok)).dump();
        }
    }

    void emit_array() {
        pos++;  // consume '['
        out += '[';
        skip_ws();
        bool first = true;
        while (!eof() && s[pos] != ']') {
            if (!first) {
                out += ',';
            }
            first = false;
            emit_value();
            skip_ws();
            if (!eof() && s[pos] == ',') {
                pos++;
                skip_ws();
            }
        }
        if (!eof() && s[pos] == ']') {
            pos++;
        }
        out += ']';
    }

    // Read a member key: either a <|"|>-wrapped string (nested objects) or a
    // bare run up to ':' (top-level keys). Emits a JSON-quoted key.
    void emit_key() {
        skip_ws();
        if (starts_with(GEMMA4_STR_DELIM)) {
            std::string raw = read_string_raw();
            out += json(raw).dump();
            return;
        }
        if (!eof() && s[pos] == '"') {
            out += json(read_json_string_raw()).dump();
            return;
        }
        size_t start = pos;
        while (pos < s.size() && s[pos] != ':' && s[pos] != ',' && s[pos] != '}') {
            pos++;
        }
        std::string_view key = s.substr(start, pos - start);
        while (!key.empty() && std::isspace(static_cast<unsigned char>(key.front()))) {
            key.remove_prefix(1);
        }
        while (!key.empty() && std::isspace(static_cast<unsigned char>(key.back()))) {
            key.remove_suffix(1);
        }
        out += json(std::string(key)).dump();
    }

    // Emit a comma-separated list of members (no surrounding braces). Stops at
    // end of input or at a closing '}'.
    void emit_members() {
        skip_ws();
        bool first = true;
        while (!eof() && s[pos] != '}') {
            if (!first) {
                out += ',';
            }
            first = false;
            emit_key();
            skip_ws();
            if (!eof() && s[pos] == ':') {
                pos++;
            }
            out += ':';
            emit_value();
            skip_ws();
            if (!eof() && s[pos] == ',') {
                pos++;
                skip_ws();
            }
        }
    }

    void emit_object() {
        pos++;  // consume '{'
        out += '{';
        emit_members();
        if (!eof() && s[pos] == '}') {
            pos++;
        }
        out += '}';
    }

    void emit_value() {
        skip_ws();
        if (starts_with(GEMMA4_STR_DELIM)) {
            emit_string();
        } else if (!eof() && s[pos] == '"') {
            out += json(read_json_string_raw()).dump();
        } else if (!eof() && s[pos] == '{') {
            emit_object();
        } else if (!eof() && s[pos] == '[') {
            emit_array();
        } else {
            emit_bare();
        }
    }
};

}  // namespace

// Converts a Gemma-4 argument-dialect body to a JSON object string. Sets
// `out_complete` to false if the body was structurally incomplete (e.g. an
// unterminated <|"|> string), in which case the caller should defer emitting.
static std::string gemma4_args_to_json(std::string_view body, bool & out_complete) {
    out_complete = true;
    // Some Gemma4 tool-loop completions include the object braces in the
    // captured argument body, while the native grammar normally captures only
    // the members between them. Normalize that form before parsing.
    size_t first = body.find_first_not_of(" \t\r\n");
    size_t last  = body.find_last_not_of(" \t\r\n");
    if (first != std::string_view::npos && body[first] == '{' && body[last] == '}') {
        body = body.substr(first + 1, last - first - 1);
    }
    // Empty (or whitespace-only) body -> empty object.
    bool only_ws = true;
    for (char c : body) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            only_ws = false;
            break;
        }
    }
    if (only_ws) {
        return "{}";
    }
    try {
        gemma4_args_converter conv(body);
        conv.out = "{";
        conv.emit_members();
        conv.out += "}";
        out_complete = conv.complete;
        // Validate the result is well-formed JSON before handing it downstream;
        // fall back to an empty object if anything went wrong. Use ordered_json
        // so the validation round-trip preserves the model's key order (the
        // default nlohmann::json sorts keys alphabetically, which would reorder
        // arguments and break the streaming-diff expectations).
        return nlohmann::ordered_json::parse(conv.out).dump();
    } catch (const std::exception &) {
        // Always hand the client valid JSON.
        out_complete = false;
        return "{}";
    }
}

void common_chat_peg_gemma4_mapper::map(const common_peg_ast_node & node) {
    // Base mapper handles REASONING / CONTENT tags (p.reasoning() / p.content()).
    common_chat_peg_mapper::map(node);

    bool is_tool_open = node.tag == common_chat_peg_native_builder::TOOL_OPEN;
    bool is_tool_name = node.tag == common_chat_peg_native_builder::TOOL_NAME;
    bool is_tool_args = node.tag == common_chat_peg_native_builder::TOOL_ARGS;

    if (is_tool_open) {
        result.tool_calls.emplace_back();
        current_tool = &result.tool_calls.back();
    }

    if (is_tool_name && current_tool) {
        current_tool->name = std::string(trim_trailing_space(node.text));
    }

    if (is_tool_args && current_tool) {
        // Defer conversion while the argument body is incomplete. The dialect ->
        // JSON transform is not prefix-monotonic across partial states, which
        // would break the streaming diff. A body is incomplete when:
        //   - the TOOL_ARGS node itself is still partial, or
        //   - `until("}<tool_call|>")` stopped early on a partial delimiter
        //     match (an inner '}'), leaving an unterminated <|"|> string --
        //     detected by `out_complete` from the converter.
        // Note: per-node completeness (not the message-level is_partial) lets a
        // fully-typed earlier call in a parallel sequence emit its args even
        // while a later call is still streaming.
        //
        // Do NOT blanket-trim node.text: a string value may legitimately end in
        // spaces; the converter skips whitespace only between structural tokens.
        if (node.is_partial) {
            current_tool->arguments = "";
        } else {
            bool body_complete = true;
            std::string args = gemma4_args_to_json(node.text, body_complete);
            // On a structurally-incomplete body: while the message is still
            // streaming, defer with "" so the diff stays monotonic; on a FINAL
            // parse a malformed body (which the grammar normally prevents) becomes
            // "{}" so every downstream serializer -- including the raw OpenAI
            // passthrough -- always sees valid JSON, never "".
            current_tool->arguments = body_complete ? args
                                      : (message_is_partial ? std::string() : std::string("{}"));
        }
    }
}
