// Qwen4-35B-A3B tool calls: common_chat_parse (format QWEN4_XML, argument types from the tool schemas) against what the reference parser,
// qwen4_detector.py shipped with the model, returns for the same text. The 24 cases are tests/fixtures/qwen4-toolcall/cases.json, written by
// tests/qwen4exp/gen_qwen4_toolcall_golden.py from the reference's own functions. Each case is parsed
//   - whole (is_partial = false): reasoning, content, call names and typed arguments equal the golden (parameter text compared byte for byte);
//   - prefix by prefix (is_partial = true, what streaming does): no prefix throws, the argument text of every call only ever grows (an OpenAI
//     delta is an append), and the stream of deltas merges to the same message as the whole parse.
// Run from the repository root (the test's WORKING_DIRECTORY).
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

#include <nlohmann/json.hpp>

#include "chat.h"

using json = nlohmann::ordered_json;

static std::string slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        throw std::runtime_error("cannot open " + path);
    }
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static common_chat_parser_params make_params(const json & tools) {
    common_chat_parser_params p;
    p.format               = COMMON_CHAT_FORMAT_QWEN4_XML;
    p.reasoning_format     = COMMON_REASONING_FORMAT_AUTO;
    p.thinking_forced_open = true;   // the Qwen4 generation prompt ends in an open <think>
    p.arg_types            = common_chat_arg_types_from_tools(tools);
    return p;
}

// the message as the golden shows it: {reasoning, content, calls: [{name, arguments}]}
static json as_json(const common_chat_msg & m) {
    json calls = json::array();
    for (const auto & c : m.tool_calls) {
        calls.push_back({ { "name", c.name }, { "arguments", c.arguments.empty() ? json::object() : json::parse(c.arguments) } });
    }
    return { { "reasoning", m.reasoning_content }, { "content", m.content }, { "calls", calls } };
}

static std::string strip(const std::string & s) {
    const auto b = s.find_first_not_of(" \t\r\n");
    if (b == std::string::npos) {
        return "";
    }
    return s.substr(b, s.find_last_not_of(" \t\r\n") - b + 1);
}

int main() {
    const json cases = json::parse(slurp("tests/fixtures/qwen4-toolcall/cases.json"));
    int failures = 0;
    for (const auto & c : cases) {
        const std::string name = c["name"];
        const std::string text = c["text"];
        const auto params = make_params(c["tools"]);
        std::string why;
        try {
            const json want = c["expect"];
            const auto whole = common_chat_parse(text, /* is_partial= */ false, params);
            json got = as_json(whole);
            if (strip(got["reasoning"]) != strip(want["reasoning"])) {
                why = "reasoning: got " + got["reasoning"].dump() + " want " + want["reasoning"].dump();
            } else if (strip(got["content"]) != strip(want["content"])) {
                why = "content: got " + got["content"].dump() + " want " + want["content"].dump();
            } else if (got["calls"] != want["calls"]) {
                why = "calls: got " + got["calls"].dump() + "\n         want " + want["calls"].dump();
            }
            // streaming: every prefix parses, argument text only grows, the deltas merge to the whole message
            if (why.empty()) {
                common_chat_msg last;
                last.role = "assistant";
                common_chat_msg merged;
                merged.role = "assistant";
                for (size_t i = 1; i <= text.size() && why.empty(); i++) {
                    // never cut inside a UTF-8 sequence: a stream arrives in whole tokens
                    if (i < text.size() && ((unsigned char) text[i] & 0xC0) == 0x80) {
                        continue;
                    }
                    common_chat_msg cur;
                    try {
                        cur = common_chat_parse(text.substr(0, i), /* is_partial= */ true, params);
                    } catch (const std::exception & e) {
                        why = "prefix " + std::to_string(i) + " threw: " + e.what();
                        break;
                    }
                    for (const auto & d : common_chat_msg_diff::compute_diffs(last, cur)) {
                        merged.content           += d.content_delta;
                        merged.reasoning_content += d.reasoning_content_delta;
                        if (d.tool_call_index != std::string::npos) {
                            if (!d.tool_call_delta.name.empty()) {
                                merged.tool_calls.push_back({ d.tool_call_delta.name, "", "" });
                            }
                            if (!d.tool_call_delta.arguments.empty()) {
                                merged.tool_calls.back().arguments += d.tool_call_delta.arguments;
                            }
                        }
                    }
                    last = cur;
                }
                if (why.empty()) {
                    json m = as_json(merged);
                    if (m["calls"] != want["calls"]) {
                        why = "streamed calls: got " + m["calls"].dump() + "\n         want " + want["calls"].dump();
                    } else if (strip(m["content"]) != strip(want["content"]) || strip(m["reasoning"]) != strip(want["reasoning"])) {
                        why = "streamed text: content " + m["content"].dump() + " reasoning " + m["reasoning"].dump();
                    }
                }
            }
        } catch (const std::exception & e) {
            why = std::string("threw: ") + e.what();
        }
        if (why.empty()) {
            std::cout << "ok   " << name << "\n";
        } else {
            std::cout << "FAIL " << name << ": " << why << "\n";
            failures++;
        }
    }
    std::cout << (failures ? "FAILED" : "PASSED") << ": " << cases.size() - failures << "/" << cases.size() << "\n";
    return failures ? 1 : 0;
}
