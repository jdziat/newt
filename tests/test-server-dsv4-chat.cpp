// Server request path for DeepSeek V4 tool calling (tools/server/server-common.cpp): with the DSML chat template in the GGUF the arch policy lets tool requests
// through to the template; with the old simple template (files converted before DSML support) it keeps refusing them with a 400; forcing a tool call
// ("required" / a named function) is refused because no grammar can enforce the DSML format. No model, no server socket.
//
//   build/bin/test-server-dsv4-chat     (from the repo root)
#include "server-common.h"

#include "chat.h"
#include "common.h"
#include "log.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

#define CHECK(cond)                                                                                  \
    do {                                                                                             \
        if (!(cond)) {                                                                               \
            std::cerr << __FILE__ << ":" << __LINE__ << ": CHECK failed: " #cond << std::endl;        \
            throw std::runtime_error("test failed");                                                 \
        }                                                                                            \
    } while (0)

static std::string read_file(const std::string & path) {
    for (const std::string & prefix : { std::string(""), std::string("../"), std::string("../../") }) {
        std::ifstream fs(prefix + path, std::ios_base::binary);
        if (fs.is_open()) {
            return std::string((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
        }
    }
    throw std::runtime_error("cannot open " + path);
}

static const char * LEGACY_TEMPLATE =
    "{{- bos_token -}}{%- if tools is defined and tools -%}{{- raise_exception('deepseek4 chat template: tools are not supported yet (DSML tool prompt not implemented)') -}}{%- endif -%}"
    "{%- for m in messages -%}{%- if m['role'] == 'user' -%}{{- '<｜User｜>' + m['content'] -}}{%- endif -%}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<｜Assistant｜>' + ('<think>' if enable_thinking else '</think>') -}}{%- endif -%}";

static server_chat_params make_params(const std::string & tmpl_src, const std::string & arch) {
    server_chat_params p {
        /* use_jinja             */ true,
        /* prefill_assistant     */ true,
        /* reasoning_format      */ COMMON_REASONING_FORMAT_DEEPSEEK,
        /* chat_template_kwargs  */ {},
        /* tmpls                 */ common_chat_templates_ptr(common_chat_templates_init(nullptr, tmpl_src, "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>")),
        /* allow_image           */ false,
        /* allow_audio           */ false,
        /* enable_thinking       */ false,
        /* media_path            */ "",
    };
    server_arch_chat_policy(arch, p);
    return p;
}

static json tool_body() {
    return json::parse(R"({
        "model": "m",
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Weather in Paris?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"location\": \"Paris\", \"days\": 2}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
            {"role": "user", "content": "And Rome?"}
        ],
        "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get the weather", "parameters": {"type": "object", "properties": {"location": {"type": "string"}, "days": {"type": "integer"}}, "required": ["location"]}}}]
    })");
}

static bool throws_invalid_argument(const server_chat_params & p, json body, std::string * what = nullptr) {
    std::vector<raw_buffer> files;
    try {
        oaicompat_chat_params_parse(body, p, files);
    } catch (const std::invalid_argument & e) {
        if (what) { *what = e.what(); }
        return true;
    }
    return false;
}

int main() {
    common_log_set_verbosity_thold(-1);
    const std::string dsml = read_file("models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja");

    // DSML template: tools accepted
    {
        const auto p = make_params(dsml, "deepseek4");
        CHECK(!p.refuse_tools);
        CHECK(p.refuse_forced_tool_choice);
        CHECK(p.explicit_enable_thinking);

        std::vector<raw_buffer> files;
        auto body = tool_body();
        body["chat_template_kwargs"] = json{{"enable_thinking", true}};
        const auto out = oaicompat_chat_params_parse(body, p, files);
        const std::string prompt = out.at("prompt");
        CHECK(prompt.rfind("<｜begin▁of▁sentence｜>You are helpful.\n\n## Tools\n", 0) == 0);
        CHECK(prompt.find("{\"name\": \"get_weather\", \"description\": \"Get the weather\", \"parameters\": {\"type\": \"object\"") != std::string::npos);
        CHECK(prompt.find("<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" string=\"false\">2</｜DSML｜parameter>\n</｜DSML｜invoke>") != std::string::npos);
        CHECK(prompt.find("<｜User｜><tool_result>sunny</tool_result>\n\nAnd Rome?<｜Assistant｜><think>") != std::string::npos);
        CHECK(out.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_DEEPSEEK_V4);
        CHECK(out.at("parse_tool_calls").get<bool>());
        CHECK(out.at("thinking_forced_open").get<bool>());

        // thinking off (the server default for deepseek4): the prompt closes the reasoning
        json body2 = tool_body();
        const auto out2 = oaicompat_chat_params_parse(body2, p, files);
        const std::string prompt2 = out2.at("prompt");
        CHECK(prompt2.size() > 12 && prompt2.compare(prompt2.size() - 12, 12, "<think></think>") != 0);
        CHECK(prompt2.substr(prompt2.size() - 8) == "</think>");
        CHECK(!out2.at("thinking_forced_open").get<bool>());

        // tool_choice auto / none / null still fine; required / named is refused
        for (const char * tc : { "\"auto\"", "\"none\"", "null" }) {
            json b = tool_body();
            b["tool_choice"] = json::parse(tc);
            CHECK(!throws_invalid_argument(p, b));
        }
        for (const char * tc : { "\"required\"", "{\"type\":\"function\",\"function\":{\"name\":\"get_weather\"}}" }) {
            json b = tool_body();
            b["tool_choice"] = json::parse(tc);
            std::string what;
            CHECK(throws_invalid_argument(p, b, &what));
            CHECK(what.find("tool_choice") != std::string::npos);
        }

        // tool_choice none: tool calls are not parsed from the reply
        json b = tool_body();
        b["tool_choice"] = "none";
        const auto out3 = oaicompat_chat_params_parse(b, p, files);
        CHECK(!out3.contains("parse_tool_calls") || !out3.at("parse_tool_calls").get<bool>());

        // tool-free requests are unchanged by the DSML template
        json plain = json::parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}]})");
        const auto out4 = oaicompat_chat_params_parse(plain, p, files);
        CHECK(std::string(out4.at("prompt")) == "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>");
    }

    // legacy simple template in an already converted GGUF: tools still refused up front, nothing else changes
    {
        const auto p = make_params(LEGACY_TEMPLATE, "deepseek4");
        CHECK(p.refuse_tools);
        CHECK(!p.refuse_forced_tool_choice);
        std::string what;
        CHECK(throws_invalid_argument(p, tool_body(), &what));
        CHECK(what.find("tool calling is not supported by this model yet") != std::string::npos);
        std::vector<raw_buffer> files;
        json plain = json::parse(R"({"model":"m","messages":[{"role":"user","content":"hi"}],"tool_choice":null})");
        const auto out = oaicompat_chat_params_parse(plain, p, files);
        CHECK(std::string(out.at("prompt")) == "<｜begin▁of▁sentence｜><｜User｜>hi<｜Assistant｜></think>");
    }

    // other architectures are left exactly as they were
    {
        const auto p = make_params(dsml, "llama");
        CHECK(!p.refuse_tools && !p.refuse_forced_tool_choice && !p.explicit_enable_thinking);
    }

    std::cout << "[server-dsv4-chat] All tests passed!" << std::endl;
    return 0;
}
