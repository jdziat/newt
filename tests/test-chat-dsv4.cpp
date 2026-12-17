// DeepSeek V4 DSML tool calling: the chat template (models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja) against golden prompts produced by DeepSeek's own
// reference encoder (tests/deepseek4/data/dsml/golden.json, made by tests/deepseek4/gen_dsml_goldens.py), and the DSML output parser (common_chat_parse_deepseek_v4)
// on well-formed, streamed, malformed and edge-case model output. No model needed.
//
//   build/bin/test-chat-dsv4        (run from the repo root or build/; the files are found relative to either)
#include "chat.h"
#include "common.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

#define CHECK(cond)                                                                                              \
    do {                                                                                                         \
        if (!(cond)) {                                                                                           \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond << std::endl;                    \
            throw std::runtime_error("test failed");                                                             \
        }                                                                                                        \
    } while (0)

template <class A, class B> static void check_eq(const A & expected, const B & actual, const std::string & what) {
    if (!(expected == actual)) {
        std::cerr << "MISMATCH in " << what << "\n--- expected ---\n" << expected << "\n--- actual ---\n" << actual << "\n--- end ---" << std::endl;
        throw std::runtime_error("test failed: " + what);
    }
}

static std::string read_file(const std::string & path) {
    for (const std::string & prefix : { std::string(""), std::string("../"), std::string("../../") }) {
        std::ifstream fs(prefix + path, std::ios_base::binary);
        if (fs.is_open()) {
            return std::string((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
        }
    }
    throw std::runtime_error("cannot open " + path);
}

static const char * TEMPLATE_PATH = "models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja";

static common_chat_templates_ptr load_templates() {
    return common_chat_templates_ptr(common_chat_templates_init(/* model= */ nullptr, read_file(TEMPLATE_PATH), "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"));
}

// the string the server sees: chat_template_kwargs carries enable_thinking / reasoning_effort (tools/server/server-common.cpp)
static common_chat_params apply_case(const common_chat_templates * tmpls, const json & c) {
    common_chat_templates_inputs inputs;
    inputs.messages              = common_chat_msgs_parse_oaicompat(c.at("messages"));
    inputs.tools                 = common_chat_tools_parse_oaicompat(c.at("tools"));
    inputs.add_generation_prompt = c.at("add_generation_prompt").get<bool>();
    inputs.enable_thinking       = c.at("enable_thinking").get<bool>();
    inputs.reasoning_format      = COMMON_REASONING_FORMAT_DEEPSEEK;
    inputs.use_jinja             = true;
    inputs.chat_template_kwargs["enable_thinking"] = inputs.enable_thinking ? "true" : "false";
    if (c.contains("reasoning_effort") && c.at("reasoning_effort").is_string()) {
        inputs.chat_template_kwargs["reasoning_effort"] = c.at("reasoning_effort").dump();
    }
    return common_chat_templates_apply(tmpls, inputs);
}

static void test_goldens() {
    auto tmpls = load_templates();
    const auto cases = json::parse(read_file("tests/deepseek4/data/dsml/golden.json"));
    CHECK(cases.size() >= 15);
    for (const auto & c : cases) {
        const std::string name = c.at("name");
        const auto params = apply_case(tmpls.get(), c);
        // the server tokenizes with BOS added by the tokenizer for most models; this template writes it itself, so the prompt starts with it
        check_eq(c.at("prompt").get<std::string>(), params.prompt, "golden " + name);
        CHECK(params.format == COMMON_CHAT_FORMAT_DEEPSEEK_V4);
        const bool open_think = c.at("enable_thinking").get<bool>() && c.at("add_generation_prompt").get<bool>() &&
                                (c.at("messages").back().at("role") == "user" || c.at("messages").back().at("role") == "tool");
        CHECK(params.thinking_forced_open == open_think);
        std::cerr << "  [PASS] golden " << name << std::endl;
    }
}

// ---------------------------------------------------------------------------------------------------------------------- parser

static const std::string D = "｜DSML｜";

static std::string invoke(const std::string & name, const std::string & params) {
    return "<" + D + "invoke name=\"" + name + "\">\n" + params + (params.empty() ? "" : "\n") + "</" + D + "invoke>";
}
static std::string param(const std::string & k, bool is_string, const std::string & v) {
    return "<" + D + "parameter name=\"" + k + "\" string=\"" + (is_string ? "true" : "false") + "\">" + v + "</" + D + "parameter>";
}
static std::string block(const std::vector<std::string> & invokes) {
    std::string out = "<" + D + "tool_calls>\n";
    for (size_t i = 0; i < invokes.size(); ++i) {
        out += (i ? "\n" : "") + invokes[i];
    }
    return out + "\n</" + D + "tool_calls>";
}

static common_chat_msg parse(const std::string & text, bool partial, bool thinking_forced_open, bool tools = true,
                             common_reasoning_format rf = COMMON_REASONING_FORMAT_DEEPSEEK) {
    common_chat_parser_params p;
    p.format               = COMMON_CHAT_FORMAT_DEEPSEEK_V4;
    p.reasoning_format     = rf;
    p.thinking_forced_open = thinking_forced_open;
    p.parse_tool_calls     = tools;
    return common_chat_parse(text, partial, p);
}

static json args_of(const common_chat_msg & m, size_t i) {
    return json::parse(m.tool_calls.at(i).arguments);
}

// every prefix of `text` parses; contents / reasoning / arguments only ever grow; the deltas add up to the final message
static void check_streaming(const std::string & text, bool forced_open, const std::string & what) {
    common_chat_msg merged;
    common_chat_msg prev;
    for (size_t n = 0; n <= text.size(); ++n) {
        std::string cut = text.substr(0, n);
        // do not cut inside a UTF-8 sequence (the server only ever feeds whole code points)
        size_t safe = cut.size();
        while (safe > 0 && (static_cast<unsigned char>(cut[safe - 1]) & 0xC0) == 0x80) {
            --safe;
        }
        if (safe > 0 && (static_cast<unsigned char>(cut[safe - 1]) & 0x80) && (static_cast<unsigned char>(cut[safe - 1]) & 0x40)) {
            --safe;   // lead byte without its continuation bytes
        }
        cut.resize(safe);
        const auto cur = parse(cut, /* partial= */ true, forced_open);
        CHECK(prev.tool_calls.size() <= cur.tool_calls.size());
        for (const auto & d : common_chat_msg_diff::compute_diffs(prev, cur)) {
            merged.reasoning_content += d.reasoning_content_delta;
            merged.content           += d.content_delta;
            if (d.tool_call_index != std::string::npos) {
                if (!d.tool_call_delta.name.empty()) {
                    merged.tool_calls.push_back({ d.tool_call_delta.name, "", d.tool_call_delta.id });
                }
                merged.tool_calls.back().arguments += d.tool_call_delta.arguments;
            }
        }
        check_eq(cur.content, merged.content, what + " streamed content @" + std::to_string(n));
        check_eq(cur.reasoning_content, merged.reasoning_content, what + " streamed reasoning @" + std::to_string(n));
        CHECK(cur.tool_calls.size() == merged.tool_calls.size());
        for (size_t i = 0; i < cur.tool_calls.size(); ++i) {
            check_eq(cur.tool_calls[i].arguments, merged.tool_calls[i].arguments, what + " streamed arguments @" + std::to_string(n));
        }
        prev = cur;
    }
    const auto full = parse(text, /* partial= */ false, forced_open);
    check_eq(full.content, merged.content, what + " final content");
    check_eq(full.reasoning_content, merged.reasoning_content, what + " final reasoning");
    CHECK(full.tool_calls.size() == merged.tool_calls.size());
    for (size_t i = 0; i < full.tool_calls.size(); ++i) {
        check_eq(json::parse(full.tool_calls[i].arguments).dump(), json::parse(merged.tool_calls[i].arguments).dump(), what + " final arguments");
        check_eq(full.tool_calls[i].arguments, merged.tool_calls[i].arguments, what + " final arguments text");
    }
}

static void test_parser_basic() {
    // plain content, chat mode and thinking mode
    {
        const auto m = parse("Hello, world!", false, false);
        check_eq(std::string("Hello, world!"), m.content, "plain content");
        CHECK(m.tool_calls.empty() && m.reasoning_content.empty());
    }
    {
        const auto m = parse("I should greet.</think>Hello!", false, true);
        check_eq(std::string("I should greet."), m.reasoning_content, "reasoning");
        check_eq(std::string("Hello!"), m.content, "content after reasoning");
    }
    // one call, string and non string parameters, in the order written
    {
        const std::string text = "\n\n" + block({ invoke("get_weather", param("location", true, "Beijing") + "\n" + param("days", false, "3") + "\n" +
                                                         param("opts", false, "{\"a\": [1, 2.5, true, null]}") + "\n" + param("flag", false, "false")) });
        const auto m = parse(text, false, false);
        check_eq(std::string(""), m.content, "no content before call");
        CHECK(m.tool_calls.size() == 1);
        check_eq(std::string("get_weather"), m.tool_calls[0].name, "name");
        check_eq(std::string("{\"location\": \"Beijing\", \"days\": 3, \"opts\": {\"a\": [1, 2.5, true, null]}, \"flag\": false}"), m.tool_calls[0].arguments, "arguments");
    }
    // content + reasoning + several calls
    {
        const std::string text = "need two lookups</think>Let me check.\n\n" + block({ invoke("a", param("x", true, "1")), invoke("b", ""), invoke("c", param("y", false, "[1, 2]")) });
        const auto m = parse(text, false, true);
        check_eq(std::string("need two lookups"), m.reasoning_content, "reasoning with calls");
        check_eq(std::string("Let me check."), m.content, "content before calls (blank line stripped)");
        CHECK(m.tool_calls.size() == 3);
        check_eq(std::string("{\"x\": \"1\"}"), m.tool_calls[0].arguments, "call 0");
        check_eq(std::string("{}"), m.tool_calls[1].arguments, "call 1 (no parameters)");
        check_eq(std::string("{\"y\": [1, 2]}"), m.tool_calls[2].arguments, "call 2");
    }
    // string values: escapes, unicode, newlines, markup that is not ours stay verbatim
    {
        const std::string value = "line1\nline2 \"quoted\" \\ back <b>&amp;</b> é 日本 \t tab";
        const auto m = parse("\n\n" + block({ invoke("echo", param("text", true, value) + "\n" + param("empty", true, "")) }), false, false);
        CHECK(m.tool_calls.size() == 1);
        const auto j = args_of(m, 0);
        check_eq(value, j.at("text").get<std::string>(), "string value roundtrip");
        check_eq(std::string(""), j.at("empty").get<std::string>(), "empty string value");
    }
    // a string parameter that is itself a number or JSON stays a string
    {
        const auto m = parse("\n\n" + block({ invoke("f", param("zip", true, "01234") + "\n" + param("j", true, "{\"a\":1}")) }), false, false);
        const auto j = args_of(m, 0);
        CHECK(j.at("zip").is_string() && j.at("j").is_string());
    }
    // parse_tool_calls off (tool_choice none / no tools): the block is plain content
    {
        const std::string text = "x\n\n" + block({ invoke("f", param("a", true, "b")) });
        const auto m = parse(text, false, false, /* tools= */ false);
        CHECK(m.tool_calls.empty());
        check_eq(text, m.content, "tools off keeps the block as content");
    }
    // reasoning_format none: nothing is split off
    {
        const auto m = parse("a</think>b", false, true, true, COMMON_REASONING_FORMAT_NONE);
        CHECK(m.reasoning_content.empty());
        check_eq(std::string("a</think>b"), m.content, "reasoning_format none");
    }
    // text after the block and a second block are kept
    {
        const std::string text = block({ invoke("a", "") }) + "\n\n" + block({ invoke("b", "") }) + "\ntrailing";
        const auto m = parse(text, false, false);
        CHECK(m.tool_calls.size() == 2);
        check_eq(std::string("trailing"), m.content, "text after the blocks");
    }
    // thinking forced open but the model never closed it (complete message): the text is the reply and holds the calls
    {
        const auto m = parse("no tags here\n\n" + block({ invoke("a", param("k", true, "v")) }), false, true);
        CHECK(m.tool_calls.size() == 1);
        check_eq(std::string("no tags here"), m.content, "unclosed reasoning, complete message");
    }
    std::cerr << "  [PASS] parser basic" << std::endl;
}

static void test_parser_malformed() {
    const std::string good = invoke("f", param("k", true, "v"));
    const std::vector<std::pair<std::string, std::string>> bad = {
        { "missing tool_calls close",   "\n\n<" + D + "tool_calls>\n" + good + "\n" },
        { "missing invoke close",       "\n\n<" + D + "tool_calls>\n<" + D + "invoke name=\"f\">\n" + param("k", true, "v") + "\n</" + D + "tool_calls>" },
        { "missing parameter close",    "\n\n<" + D + "tool_calls>\n<" + D + "invoke name=\"f\">\n<" + D + "parameter name=\"k\" string=\"true\">v\n</" + D + "invoke>\n</" + D + "tool_calls>" },
        { "unterminated name",          "\n\n<" + D + "tool_calls>\n<" + D + "invoke name=\"f" },
        { "empty tool name",            "\n\n<" + D + "tool_calls>\n<" + D + "invoke name=\"\">\n</" + D + "invoke>\n</" + D + "tool_calls>" },
        { "unknown element",            "\n\n<" + D + "tool_calls>\n<" + D + "bogus>\n</" + D + "tool_calls>" },
        { "bad string attribute",       "\n\n<" + D + "tool_calls>\n<" + D + "invoke name=\"f\">\n<" + D + "parameter name=\"k\" string=\"maybe\">v</" + D + "parameter>\n</" + D + "invoke>\n</" + D + "tool_calls>" },
        { "duplicate parameter",        "\n\n" + block({ invoke("f", param("k", true, "1") + "\n" + param("k", true, "2")) }) },
        { "text between invokes",       "\n\n<" + D + "tool_calls>\n" + good + "\nlost words\n" + good + "\n</" + D + "tool_calls>" },
        { "second call truncated",      "\n\n<" + D + "tool_calls>\n" + good + "\n<" + D + "invoke name=\"g\">\n<" + D + "parameter name=\"k\" string=\"tr" },
    };
    for (const auto & [what, text] : bad) {
        // a complete message that is malformed becomes plain content: no tool call is half executed
        const auto m = parse("because</think>" + text, false, true);
        check_eq(std::string("because"), m.reasoning_content, "malformed (" + what + "): reasoning kept once");
        CHECK(m.tool_calls.empty());
        // (the blank line after </think> is dropped by the reasoning split, the block itself is intact)
        check_eq(text.compare(0, 2, "\n\n") == 0 ? text.substr(2) : text, m.content, "malformed (" + what + "): content is the raw text");
        // a stream cut anywhere never throws
        (void) parse("because</think>" + text, true, true);
    }
    // string="false" holding something that is not JSON is read as the string it plainly is
    {
        const auto m = parse("\n\n" + block({ invoke("f", param("city", false, "Paris") + "\n" + param("n", false, "7")) }), false, false);
        const auto j = args_of(m, 0);
        check_eq(std::string("Paris"), j.at("city").get<std::string>(), "non JSON under string=false");
        CHECK(j.at("n").is_number());
    }
    // the model forgot the string attribute: a string
    {
        const std::string text = "\n\n<" + D + "tool_calls>\n<" + D + "invoke name=\"f\">\n<" + D + "parameter name=\"k\">v</" + D + "parameter>\n</" + D + "invoke>\n</" + D + "tool_calls>";
        const auto m = parse(text, false, false);
        CHECK(m.tool_calls.size() == 1);
        check_eq(std::string("v"), args_of(m, 0).at("k").get<std::string>(), "missing string attribute");
    }
    // invalid UTF-8 in a value must not throw
    {
        const auto m = parse("\n\n" + block({ invoke("f", param("k", true, std::string("a\xff" "b"))) }), false, false);
        CHECK(m.tool_calls.size() == 1);
    }
    std::cerr << "  [PASS] parser malformed" << std::endl;
}

static void test_parser_streaming() {
    check_streaming("plain answer, no tools", false, "plain");
    check_streaming("thinking about it</think>answer", true, "reasoning");
    check_streaming("Let me check.\n\n" + block({ invoke("get_weather", param("location", true, "Beijing") + "\n" + param("n", false, "[1, 2, 3]")) }), false, "one call");
    check_streaming("hmm</think>x\n\n" + block({ invoke("a", param("t", true, "multi\nline \"q\" é日本")), invoke("b", ""), invoke("c", param("o", false, "{\"k\": {\"z\": [true, null]}}")) }), true, "three calls");
    check_streaming("\n\n" + block({ invoke("f", param("s", true, "ends with a partial close tag </" + D + "para but is value")) }), false, "partial close lookalike");
    std::cerr << "  [PASS] parser streaming" << std::endl;

    // what a stream shows before a call is complete: the name once whole, arguments only ever by appending
    {
        const std::string text = "\n\n<" + D + "tool_calls>\n<" + D + "invoke name=\"get_weather\">\n<" + D + "parameter name=\"location\" string=\"true\">Bei";
        const auto m = parse(text, true, false);
        CHECK(m.tool_calls.size() == 1);
        check_eq(std::string("get_weather"), m.tool_calls[0].name, "partial call name");
        check_eq(std::string("{\"location\": \"Bei"), m.tool_calls[0].arguments, "partial string argument");
        const auto before_name = parse("\n\n<" + D + "tool_calls>\n<" + D + "invoke name=\"get_wea", true, false);
        CHECK(before_name.tool_calls.empty());
        const auto no_block = parse("text\n\n<" + D + "tool", true, false);
        check_eq(std::string("text"), no_block.content, "partial opener is not content");
    }
}

// ---------------------------------------------------------------------------------------------------------------------- template behaviours not in the goldens

static common_chat_templates_inputs base_inputs() {
    common_chat_templates_inputs in;
    in.use_jinja        = true;
    in.reasoning_format = COMMON_REASONING_FORMAT_DEEPSEEK;
    in.chat_template_kwargs["enable_thinking"] = "false";
    in.enable_thinking  = false;
    return in;
}

static common_chat_msg msg(const std::string & role, const std::string & content) {
    common_chat_msg m;
    m.role    = role;
    m.content = content;
    return m;
}

static void test_template_extras() {
    auto tmpls = load_templates();
    const std::string bos = "<｜begin▁of▁sentence｜>";
    // arguments that are not a JSON object: the reference's {"arguments": raw}; empty / null: no parameters
    {
        auto in = base_inputs();
        in.messages = { msg("user", "q"), msg("assistant", "") };
        in.messages.back().tool_calls.push_back({ "f", "not json at all", "c1" });
        in.messages.back().tool_calls.push_back({ "g", "", "c2" });
        in.messages.back().tool_calls.push_back({ "h", "[1, 2]", "c3" });
        in.messages.push_back(msg("user", "next"));
        const auto p = common_chat_templates_apply(tmpls.get(), in).prompt;
        CHECK(p.find("<｜DSML｜invoke name=\"f\">\n<｜DSML｜parameter name=\"arguments\" string=\"true\">not json at all</｜DSML｜parameter>\n</｜DSML｜invoke>") != std::string::npos);
        CHECK(p.find("<｜DSML｜invoke name=\"g\">\n\n</｜DSML｜invoke>") != std::string::npos);
        CHECK(p.find("<｜DSML｜parameter name=\"arguments\" string=\"true\">[1, 2]</｜DSML｜parameter>") != std::string::npos);
    }
    // an unsupported feature raises instead of rendering a wrong prompt
    for (const char * role : { "developer", "latest_reminder", "function" }) {
        auto in = base_inputs();
        in.messages = { msg("user", "q"), msg(role, "x") };
        bool threw = false;
        try { common_chat_templates_apply(tmpls.get(), in); } catch (const std::exception &) { threw = true; }
        CHECK(threw);
    }
    {
        auto in = base_inputs();
        in.messages = { msg("user", "q") };
        in.chat_template_kwargs["reasoning_effort"] = "\"medium\"";
        bool threw = false;
        try { common_chat_templates_apply(tmpls.get(), in); } catch (const std::exception &) { threw = true; }
        CHECK(threw);
    }
    // tool_choice none still renders the tool prompt (the request still lists the tools); no tools -> no tool prompt at all
    {
        auto in = base_inputs();
        in.messages = { msg("user", "q") };
        const auto p = common_chat_templates_apply(tmpls.get(), in).prompt;
        check_eq(bos + "<｜User｜>q<｜Assistant｜></think>", p, "no tools, chat mode");
    }
    // typed content (list of text parts) is flattened to a string by the template caps, so OpenAI clients that send parts work
    {
        auto in = base_inputs();
        common_chat_msg u;
        u.role = "user";
        u.content_parts.push_back({ "text", "Hey" });
        u.content_parts.push_back({ "text", "there" });
        in.messages = { u };
        const auto p = common_chat_templates_apply(tmpls.get(), in).prompt;
        CHECK(p.find("<｜User｜>Hey") != std::string::npos);
    }
    std::cerr << "  [PASS] template extras" << std::endl;
}

// the old simple template (already converted GGUFs) must keep its old behaviour: content-only format, tools raise
static void test_legacy_template_untouched() {
    const std::string legacy =
        "{{- bos_token -}}{%- if tools is defined and tools -%}{{- raise_exception('deepseek4 chat template: tools are not supported yet (DSML tool prompt not implemented)') -}}{%- endif -%}"
        "{%- for m in messages -%}{%- if m['role'] == 'user' -%}{{- '<｜User｜>' + m['content'] -}}{%- endif -%}{%- endfor -%}"
        "{%- if add_generation_prompt -%}{{- '<｜Assistant｜>' + ('<think>' if enable_thinking else '</think>') -}}{%- endif -%}";
    auto tmpls = common_chat_templates_ptr(common_chat_templates_init(nullptr, legacy, "<s>", "</s>"));
    auto in = base_inputs();
    in.messages = { msg("user", "q") };
    const auto params = common_chat_templates_apply(tmpls.get(), in);
    CHECK(params.format == COMMON_CHAT_FORMAT_CONTENT_ONLY);
    CHECK(common_chat_templates_source(tmpls.get()).find("<｜DSML｜tool_calls>") == std::string::npos);
    std::cerr << "  [PASS] legacy template untouched" << std::endl;
}

static void test_v41_dsml_and_template() {
    auto inv41 = [&](const std::string & name, const std::string & params) {
        return "<" + D + " invoke name=\"" + name + "\">\n" + params + (params.empty() ? "" : "\n") + "</" + D + " invoke>";
    };
    auto par41 = [&](const std::string & k, bool is_string, const std::string & v) {
        return "<" + D + " parameter name=\"" + k + "\" string=\"" + (is_string ? "true" : "false") + "\">" + v + "</" + D + " parameter>";
    };
    auto blk41 = [&](const std::vector<std::string> & invokes) {
        std::string out = "<" + D + " calls>\n";
        for (size_t i = 0; i < invokes.size(); ++i) {
            out += (i ? "\n" : "") + invokes[i];
        }
        return out + "\n</" + D + " calls>";
    };

    // basic V4.1 DSML tool call parsing
    {
        const std::string text = "plan</think>Calling now.\n\n" + blk41({
            inv41("get_weather", par41("city", true, "Tokyo") + "\n" + par41("days", false, "5")),
            inv41("ping", ""),
        });
        const auto m = parse(text, false, true);
        check_eq(std::string("plan"), m.reasoning_content, "v41 reasoning");
        check_eq(std::string("Calling now."), m.content, "v41 content");
        CHECK(m.tool_calls.size() == 2);
        check_eq(std::string("get_weather"), m.tool_calls[0].name, "v41 call 0 name");
        check_eq(std::string("{\"city\": \"Tokyo\", \"days\": 5}"), m.tool_calls[0].arguments, "v41 call 0 args");
        check_eq(std::string("ping"), m.tool_calls[1].name, "v41 call 1 name");
        check_eq(std::string("{}"), m.tool_calls[1].arguments, "v41 call 1 args");
        check_streaming(text, true, "v41 streaming");
    }

    // V4.1 Jinja template detection & rendering
    {
        auto tmpls41 = common_chat_templates_ptr(common_chat_templates_init(
            nullptr, read_file("models/templates/deepseek-ai-DeepSeek-V4.1-Flash.jinja"),
            "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>"));
        auto in = base_inputs();
        in.messages = { msg("system", "Be concise."), msg("user", "Hi") };
        in.tools = common_chat_tools_parse_oaicompat(json::parse(R"([
            {"type":"function","function":{"name":"echo","description":"Echo text","parameters":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}}}
        ])"));
        const auto params = common_chat_templates_apply(tmpls41.get(), in);
        CHECK(params.format == COMMON_CHAT_FORMAT_DEEPSEEK_V4);
        CHECK(params.prompt.find("<｜System｜>") != std::string::npos);
        CHECK(params.prompt.find("<｜DSML｜ calls>") != std::string::npos);
    }
    std::cerr << "  [PASS] v41 dsml and template" << std::endl;
}

int main() {
    common_log_set_verbosity_thold(-1);
    test_goldens();
    test_parser_basic();
    test_parser_malformed();
    test_parser_streaming();
    test_template_extras();
    test_legacy_template_untouched();
    test_v41_dsml_and_template();
    std::cout << "\n[chat-dsv4] All tests passed!" << std::endl;
    return 0;
}
