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

    // OpenAI named-function tool_choice object + ZAYA XML grammar (with and without thinking)
    {
        const std::string zaya_tmpl =
            "{%- if tools %}<tools>{{ tools | tojson }}</tools>{%- endif %}"
            "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}"
            "{%- if m.tool_calls %}<zyphra_tool_call><function=x><parameter=y>z</parameter></function></zyphra_tool_call>{%- endif %}"
            "<|im_end|>\n{%- endfor %}"
            "{%- if add_generation_prompt %}<|im_start|>assistant\n"
            "{%- if enable_thinking %}<think>\n{%- else %}<think></think>\n\n{%- endif %}{%- endif %}";
        auto p = make_params(zaya_tmpl, "zaya");
        p.enable_thinking = true;

        json multi_tool_body = json::parse(R"({
            "model": "zephra",
            "messages": [{"role": "user", "content": "grade comments"}],
            "tools": [
                {"type": "function", "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
                {"type": "function", "function": {"name": "submit_grades", "description": "Submit grades", "parameters": {"type": "object", "properties": {"grades": {"type": "array", "items": {"type": "object"}}}, "required": ["grades"]}}}
            ],
            "tool_choice": {"type": "function", "function": {"name": "submit_grades"}}
        })");

        // Named-function object forces only submit_grades and allows </think> prefix when thinking is open
        std::vector<raw_buffer> files;
        const auto out = oaicompat_chat_params_parse(multi_tool_body, p, files);
        CHECK(out.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_ZAYA_XML);
        CHECK(out.at("parse_tool_calls").get<bool>());
        CHECK(out.at("thinking_forced_open").get<bool>());
        CHECK(!out.at("grammar_lazy").get<bool>());
        const std::string gram = out.at("grammar").get<std::string>();
        CHECK(gram.find("submit_grades") != std::string::npos);
        CHECK(gram.find("read_file") == std::string::npos);
        CHECK(gram.find("think-body") != std::string::npos);
        CHECK(gram.find("\"</think>\"") != std::string::npos);

        // With thinking disabled, grammar starts directly with forced tool call (no think-body prefix)
        json no_think_body = multi_tool_body;
        no_think_body["chat_template_kwargs"] = json{{"enable_thinking", false}};
        const auto out_nt = oaicompat_chat_params_parse(no_think_body, p, files);
        CHECK(!out_nt.at("thinking_forced_open").get<bool>());
        CHECK(!out_nt.at("grammar_lazy").get<bool>());
        const std::string gram_nt = out_nt.at("grammar").get<std::string>();
        CHECK(gram_nt.find("submit_grades") != std::string::npos);
        CHECK(gram_nt.find("read_file") == std::string::npos);
        CHECK(gram_nt.find("think-body") == std::string::npos);

        // Unknown function name in tool_choice object is rejected cleanly
        json bad_name = multi_tool_body;
        bad_name["tool_choice"] = json::parse(R"({"type":"function","function":{"name":"nonexistent"}})");
        std::string what;
        CHECK(throws_invalid_argument(p, bad_name, &what));
        CHECK(what.find("nonexistent") != std::string::npos);

        // Malformed tool_choice object is rejected cleanly
        json bad_obj = multi_tool_body;
        bad_obj["tool_choice"] = json::parse(R"({"type":"other"})");
        CHECK(throws_invalid_argument(p, bad_obj, &what));
        CHECK(what.find("tool_choice") != std::string::npos);
    }

    // Inkling-2 native channel format: tool calling (auto/required/named/none),
    // non-thinking prefill gating, multi-turn string tool arguments, and json_schema
    {
        const std::string inkling2_tmpl = R"jinja(
{%- set effort_map = {"none": 0.0, "minimal": 0.1, "low": 0.2, "medium": 0.7, "high": 0.9, "xhigh": 0.99, "max": 0.99} -%}
{%- set role_token = {"user": "<|message_user|>", "assistant": "<|message_model|>", "system": "<|message_system|>", "tool": "<|message_tool|>"} -%}
{%- macro emit_thinking_effort() -%}
{%- set eff = reasoning_effort if reasoning_effort is defined and reasoning_effort is not none else 0.9 -%}
{%- set num = effort_map[eff | trim] if eff is string else (eff | float) -%}
{{- "<|message_system|><|content_text|>Thinking effort level: " ~ (0 if num == 0.0 else num) ~ "<|end_message|>" -}}
{%- endmacro -%}
{%- if tools -%}
{{- "<|message_system|>tool_declare<|content_xml|>" ~ (tools | tojson(sort_keys=true, separators=(",", ":"))) ~ "<|end_message|>" -}}
{%- endif -%}
{%- set state = namespace(effort_emitted=false) -%}
{%- for message in messages -%}
{%- if not state.effort_emitted and message.role != "system" -%}{{- emit_thinking_effort() -}}{%- set state.effort_emitted = true -%}{%- endif -%}
{%- set header = namespace(text=role_token[message.role]) -%}
{%- if message.role == "tool" and message.tool_call_id is defined -%}
{%- for prev in messages -%}{%- if prev.role == "assistant" and prev.tool_calls -%}{%- for tc in prev.tool_calls -%}{%- if tc.id == message.tool_call_id -%}{%- set header.text = header.text ~ tc.function.name -%}{%- endif -%}{%- endfor -%}{%- endif -%}{%- endfor -%}
{%- endif -%}
{%- if message.role == "assistant" and message.reasoning_content is defined and message.reasoning_content -%}
{{- header.text ~ "<|content_thinking|>" ~ message.reasoning_content ~ "<|end_message|>" -}}
{%- endif -%}
{%- if message.content is string and (message.content or not (message.role == "assistant" and (message.tool_calls or message.reasoning_content))) -%}
{{- header.text ~ "<|content_text|>" ~ message.content ~ "<|end_message|>" -}}
{%- endif -%}
{%- if message.role == "assistant" and message.tool_calls -%}
{%- for tc in message.tool_calls -%}
{%- set fn = tc.function -%}
{%- set args = fn.arguments if fn.arguments is defined and fn.arguments else {} -%}
{%- if args is string -%}{{- raise_exception("tool call arguments must be a parsed object, not a JSON string") -}}{%- endif -%}
{{- "<|message_model|>" ~ fn.name ~ "<|content_invoke_tool_json|>{\"name\":" ~ (fn.name | tojson(sort_keys=true, separators=(",", ":"))) ~ ",\"args\":" ~ (args | tojson(sort_keys=true, separators=(",", ":"))) ~ "}<|end_message|>" -}}
{%- endfor -%}
{%- endif -%}
{%- if message.role == "assistant" -%}{{- "<|content_model_end_sampling|>" -}}{%- endif -%}
{%- endfor -%}
{%- if not state.effort_emitted -%}{{- emit_thinking_effort() -}}{%- endif -%}
)jinja";
        auto p = make_params(inkling2_tmpl, "inkling2_loop");
        p.enable_thinking = true;
        std::vector<raw_buffer> files;

        const json ink_tools = json::parse(R"([
            {"type": "function", "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "submit_grades", "description": "Submit grades", "parameters": {"type": "object", "properties": {"grades": {"type": "array", "items": {"type": "object"}}}, "required": ["grades"]}}}
        ])");

        // 1. Non-thinking without tools prefills <|message_model|><|content_text|>
        {
            json req = {
                {"model", "inkling2"},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                {"reasoning_effort", "none"},
            };
            const auto out = oaicompat_chat_params_parse(req, p, files);
            CHECK(out.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_INKLING2);
            const std::string prompt = out.at("prompt").get<std::string>();
            CHECK(prompt.find("Thinking effort level: 0") != std::string::npos);
            CHECK(string_ends_with(prompt, "<|message_model|><|content_text|>"));
        }

        // 2. Non-thinking with tools + tool_choice="none" still prefills <|message_model|><|content_text|>
        {
            json req = {
                {"model", "inkling2"},
                {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                {"tools", ink_tools},
                {"tool_choice", "none"},
                {"reasoning_effort", "none"},
            };
            const auto out = oaicompat_chat_params_parse(req, p, files);
            CHECK(string_ends_with(out.at("prompt").get<std::string>(), "<|message_model|><|content_text|>"));
            CHECK(!out.contains("grammar") || out.at("grammar").get<std::string>().empty());
        }

        // 3. Non-thinking with tools + tool_choice="auto" does NOT prefill <|content_text|> and installs lazy grammar
        {
            json req = {
                {"model", "inkling2"},
                {"messages", json::array({{{"role", "user"}, {"content", "read main.go"}}})},
                {"tools", ink_tools},
                {"tool_choice", "auto"},
                {"reasoning_effort", "none"},
            };
            const auto out = oaicompat_chat_params_parse(req, p, files);
            const std::string prompt = out.at("prompt").get<std::string>();
            CHECK(prompt.find("Thinking effort level: 0") != std::string::npos);
            CHECK(!string_ends_with(prompt, "<|content_text|>"));
            CHECK(out.at("parse_tool_calls").get<bool>());
            CHECK(out.at("grammar_lazy").get<bool>());
            const std::string gram = out.at("grammar").get<std::string>();
            CHECK(gram.find("<|content_invoke_tool_json|>") != std::string::npos);
            CHECK(gram.find("read_file") != std::string::npos);
            CHECK(gram.find("submit_grades") != std::string::npos);
            CHECK(out.at("grammar_triggers").size() == 1);
            CHECK(out.at("grammar_triggers")[0].at("value").get<std::string>() == "<|content_invoke_tool_json|>");
        }

        // 4. Named-function tool_choice with thinking enabled forces submit_grades with optional think-block
        {
            json req = {
                {"model", "inkling2"},
                {"messages", json::array({{{"role", "user"}, {"content", "grade these"}}})},
                {"tools", ink_tools},
                {"tool_choice", json{{"type", "function"}, {"function", {{"name", "submit_grades"}}}}},
                {"reasoning_effort", "low"},
            };
            const auto out = oaicompat_chat_params_parse(req, p, files);
            CHECK(out.at("parse_tool_calls").get<bool>());
            CHECK(!out.at("grammar_lazy").get<bool>());
            const std::string gram = out.at("grammar").get<std::string>();
            CHECK(gram.find("submit_grades") != std::string::npos);
            CHECK(gram.find("read_file") == std::string::npos);
            CHECK(gram.find("think-block") != std::string::npos);
            CHECK(gram.find("<|content_thinking|>") != std::string::npos);
        }

        // 5. Named-function tool_choice with thinking disabled omits think-block and does NOT prefill <|content_text|>
        {
            json req = {
                {"model", "inkling2"},
                {"messages", json::array({{{"role", "user"}, {"content", "grade these"}}})},
                {"tools", ink_tools},
                {"tool_choice", json{{"type", "function"}, {"function", {{"name", "submit_grades"}}}}},
                {"chat_template_kwargs", json{{"enable_thinking", false}}},
            };
            const auto out = oaicompat_chat_params_parse(req, p, files);
            CHECK(!string_ends_with(out.at("prompt").get<std::string>(), "<|content_text|>"));
            CHECK(!out.at("grammar_lazy").get<bool>());
            const std::string gram = out.at("grammar").get<std::string>();
            CHECK(gram.find("submit_grades") != std::string::npos);
            CHECK(gram.find("read_file") == std::string::npos);
            CHECK(gram.find("think-block") == std::string::npos);
        }

        // 6. Multi-turn history with JSON-string tool_calls[].function.arguments canonicalizes cleanly
        {
            json req = {
                {"model", "inkling2"},
                {"messages", json::array({
                    {{"role", "user"}, {"content", "read main.go"}},
                    {
                        {"role", "assistant"},
                        {"content", ""},
                        {"tool_calls", json::array({
                            {
                                {"id", "call_1"},
                                {"type", "function"},
                                {"function", {{"name", "read_file"}, {"arguments", "{\"path\":\"main.go\"}"}}}
                            }
                        })}
                    },
                    {{"role", "tool"}, {"tool_call_id", "call_1"}, {"content", "package main"}},
                })},
                {"tools", ink_tools},
                {"reasoning_effort", "low"},
            };
            const auto out = oaicompat_chat_params_parse(req, p, files);
            const std::string prompt = out.at("prompt").get<std::string>();
            CHECK(prompt.find("<|message_model|>read_file<|content_invoke_tool_json|>") != std::string::npos);
            CHECK(prompt.find("\"path\":\"main.go\"") != std::string::npos);
            CHECK(prompt.find("<|message_tool|>read_file<|content_text|>package main<|end_message|>") != std::string::npos);
        }

        // 7. response_format json_schema wraps with optional think-block when thinking enabled, raw schema when disabled
        {
            json req = {
                {"model", "inkling2"},
                {"messages", json::array({{{"role", "user"}, {"content", "return findings"}}})},
                {"response_format", {
                    {"type", "json_schema"},
                    {"json_schema", {
                        {"name", "review"},
                        {"schema", {
                            {"type", "object"},
                            {"properties", {{"ok", {{"type", "boolean"}}}}},
                            {"required", json::array({"ok"})}
                        }}
                    }}
                }},
                {"reasoning_effort", "low"},
            };
            const auto out_t = oaicompat_chat_params_parse(req, p, files);
            const std::string gram_t = out_t.at("grammar").get<std::string>();
            CHECK(!out_t.at("grammar_lazy").get<bool>());
            CHECK(gram_t.find("think-block") != std::string::npos);
            CHECK(gram_t.find("<|message_model|><|content_text|>") != std::string::npos);

            req["reasoning_effort"] = "none";
            const auto out_nt = oaicompat_chat_params_parse(req, p, files);
            const std::string gram_nt = out_nt.at("grammar").get<std::string>();
            CHECK(string_ends_with(out_nt.at("prompt").get<std::string>(), "<|message_model|><|content_text|>"));
            CHECK(gram_nt.find("think-block") == std::string::npos);
            CHECK(gram_nt.find("<|message_model|><|content_text|>") == std::string::npos);
        }
    }

    // Qwen4 XML: OpenAI reasoning_effort alias normalization (medium/none/minimal/max), thinking.type=disabled, and named tool_choice
    {
        const std::string qwen4_tmpl =
            "{%- set enable_thinking = enable_thinking | default(none) -%}"
            "{%- set reasoning_effort = reasoning_effort | default(none) -%}"
            "{%- if reasoning_effort is not none and reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}"
            "{{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort ~ '. Supported efforts are xhigh, high, low and off.') -}}"
            "{%- endif -%}"
            "{%- if enable_thinking is none -%}{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
            "{%- elif enable_thinking -%}{%- if reasoning_effort == 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}{%- set effort = reasoning_effort if reasoning_effort is not none else 'high' -%}"
            "{%- else -%}{%- if reasoning_effort is not none and reasoning_effort != 'off' -%}{{- raise_exception('conflict') -}}{%- endif -%}{%- set effort = 'off' -%}{%- endif -%}"
            "{{- '<|im_start|>system\nReasoning effort is set to ' + effort + '.' -}}"
            "{%- if tools -%}<tools>{{ tools | tojson }}</tools><tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>{%- endif -%}"
            "{{- '<|im_end|>\n' -}}"
            "{%- for m in messages -%}"
            "{%- if m.role == 'tool' -%}<|im_start|>tool\n{{ m.content }}\n<|im_end|>\n"
            "{%- else -%}<|im_start|>{{ m.role }}\n{{ m.content }}"
            "{%- if m.tool_calls -%}{%- for tc in m.tool_calls -%}<tool_call>\n<function={{ tc.function.name }}>\n</function>\n</tool_call>{%- endfor -%}{%- endif -%}"
            "<|im_end|>\n{%- endif -%}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>{%- if effort == 'off' -%}</think>{%- endif -%}{%- endif -%}";
        auto p = make_params(qwen4_tmpl, "qwen4exp");
        p.enable_thinking = true;

        json base_body = json::parse(R"({
            "model": "qwen4-35b-a3b-modelE-v3",
            "messages": [{"role": "user", "content": "grade comments"}],
            "tools": [
                {"type": "function", "function": {"name": "read_file", "description": "Read file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
                {"type": "function", "function": {"name": "submit_grades", "description": "Submit grades", "parameters": {"type": "object", "properties": {"grades": {"type": "array", "items": {"type": "object"}}}, "required": ["grades"]}}}
            ],
            "tool_choice": {"type": "function", "function": {"name": "submit_grades"}}
        })");

        std::vector<raw_buffer> files;

        // reasoning_effort="medium" (nitpick deep-review default) maps to "low" without crashing and includes </think> prefix
        json med_body = base_body;
        med_body["reasoning_effort"] = "medium";
        const auto out_med = oaicompat_chat_params_parse(med_body, p, files);
        CHECK(out_med.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_QWEN4_XML);
        CHECK(out_med.at("thinking_forced_open").get<bool>());
        CHECK(out_med.at("prompt").get<std::string>().find("Reasoning effort is set to low.") != std::string::npos);
        CHECK(out_med.at("grammar").get<std::string>().find("submit_grades") != std::string::npos);
        CHECK(out_med.at("grammar").get<std::string>().find("read_file") == std::string::npos);
        CHECK(out_med.at("grammar").get<std::string>().find("think-body") != std::string::npos);
        // OpenAI default parallel_tool_calls=true permits batched XML tool_call blocks when omitted
        CHECK(out_med.at("grammar").get<std::string>().find("root-scope") != std::string::npos);
        CHECK(out_med.at("grammar").get<std::string>().find("root-tool-call-more") != std::string::npos);

        // Explicit parallel_tool_calls=false restricts XML grammar strictly to a single tool call
        json serial_body = med_body;
        serial_body["parallel_tool_calls"] = false;
        const auto out_serial = oaicompat_chat_params_parse(serial_body, p, files);
        CHECK(out_serial.at("grammar").get<std::string>().find("root-scope") == std::string::npos);
        CHECK(out_serial.at("grammar").get<std::string>().find("root-tool-call-more") == std::string::npos);
        CHECK(out_serial.at("grammar").get<std::string>().find("root-tool-call-with-end") != std::string::npos);

        // reasoning_effort="none" maps to "off" and disables thinking
        json none_body = base_body;
        none_body["reasoning_effort"] = "none";
        const auto out_none = oaicompat_chat_params_parse(none_body, p, files);
        CHECK(!out_none.at("thinking_forced_open").get<bool>());
        CHECK(out_none.at("prompt").get<std::string>().find("Reasoning effort is set to off.") != std::string::npos);
        CHECK(out_none.at("grammar").get<std::string>().find("think-body") == std::string::npos);

        // thinking: {"type": "disabled"} (llm-go-sdk config.ReasoningOff) disables thinking cleanly even if effort was passed
        json off_body = base_body;
        off_body["thinking"] = json{{"type", "disabled"}};
        const auto out_off = oaicompat_chat_params_parse(off_body, p, files);
        CHECK(!out_off.at("thinking_forced_open").get<bool>());
        CHECK(out_off.at("prompt").get<std::string>().find("Reasoning effort is set to off.") != std::string::npos);
        CHECK(out_off.at("grammar").get<std::string>().find("submit_grades") != std::string::npos);
        CHECK(out_off.at("grammar").get<std::string>().find("think-body") == std::string::npos);

        // minimal -> low, max -> xhigh
        json min_body = base_body;
        min_body["reasoning_effort"] = "minimal";
        const auto out_min = oaicompat_chat_params_parse(min_body, p, files);
        CHECK(out_min.at("prompt").get<std::string>().find("Reasoning effort is set to low.") != std::string::npos);

        json max_body = base_body;
        max_body["reasoning_effort"] = "max";
        const auto out_max = oaicompat_chat_params_parse(max_body, p, files);
        CHECK(out_max.at("prompt").get<std::string>().find("Reasoning effort is set to xhigh.") != std::string::npos);

        // Even when the template cap probe misses Qwen4's macro tool_calls loop (supports_parallel_tool_calls == false),
        // Qwen4 XML preserves parallel_tool_calls=true by default while still honoring explicit parallel_tool_calls=false.
        const std::string qwen4_macro_tmpl =
            "{%- macro render_tcs(tcs) -%}{%- for tc in tcs -%}<tool_call>\n<function={{ tc.function.name }}>\n</function>\n</tool_call>{%- endfor -%}{%- endmacro -%}"
            "{{- '<|im_start|>system\nReasoning effort is set to high.' -}}"
            "{%- if tools -%}<tools>{{ tools | tojson }}</tools><tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>{%- endif -%}"
            "{{- '<|im_end|>\n' -}}"
            "{%- for m in messages -%}"
            "{%- if m.role == 'tool' -%}<|im_start|>tool\n{{ m.content }}\n<|im_end|>\n"
            "{%- else -%}<|im_start|>{{ m.role }}\n{{ m.content }}{%- if m.tool_calls and false -%}{{ render_tcs(m.tool_calls) }}{%- endif -%}<|im_end|>\n{%- endif -%}"
            "{%- endfor -%}"
            "{%- if add_generation_prompt -%}<|im_start|>assistant\n<think>{%- endif -%}";
        auto p_macro = make_params(qwen4_macro_tmpl, "qwen4exp");
        p_macro.enable_thinking = true;
        const auto out_macro_par = oaicompat_chat_params_parse(base_body, p_macro, files);
        CHECK(out_macro_par.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_QWEN4_XML);
        CHECK(out_macro_par.at("grammar").get<std::string>().find("root-scope") != std::string::npos);
        CHECK(out_macro_par.at("grammar").get<std::string>().find("root-tool-call-more") != std::string::npos);

        json macro_ser = base_body;
        macro_ser["parallel_tool_calls"] = false;
        const auto out_macro_ser = oaicompat_chat_params_parse(macro_ser, p_macro, files);
        CHECK(out_macro_ser.at("grammar").get<std::string>().find("root-scope") == std::string::npos);
        CHECK(out_macro_ser.at("grammar").get<std::string>().find("root-tool-call-with-end") != std::string::npos);
    }

    // Parallel tool call grammar coverage across XML formats (MiniMax-M2, Kimi-K2, Apriel-1.5, Xiaomi-MiMo, GLM-4.5),
    // Granite, Seed-OSS, and DeepSeek R1/V3.1: default true enables multi-call, explicit false restricts to 1 call.
    {
        const json two_tools = json::parse(R"([
            {"type": "function", "function": {"name": "read_file", "description": "Read", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "write_file", "description": "Write", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}
        ])");
        const std::string tc_loop =
            "{%- for m in messages -%}{{ m.role }}:{{ m.content }}"
            "{%- if m.tool_calls -%}{%- for tc in m.tool_calls -%}{{ tc.function.name }}{%- endfor -%}{%- endif -%}\n"
            "{%- endfor -%}";

        auto run_req = [&](const std::string & tmpl_str, const char * arch, std::optional<bool> parallel) {
            auto p = make_params(tmpl_str, arch);
            std::vector<raw_buffer> files;
            json body = {
                {"model", arch},
                {"messages", json::array({{{"role", "user"}, {"content", "run both"}}})},
                {"tools", two_tools},
                {"tool_choice", "required"},
            };
            if (parallel.has_value()) {
                body["parallel_tool_calls"] = *parallel;
            }
            return oaicompat_chat_params_parse(body, p, files);
        };

        // 1. XML formats that previously omitted parallel_tool_calls (scoped + unscoped)
        struct xml_case {
            const char * name;
            common_chat_format fmt;
            std::string marker;
            bool has_scope;
        };
        const std::vector<xml_case> xml_cases = {
            {"minimax_m2",  COMMON_CHAT_FORMAT_MINIMAX_M2,  "]~!b[]~b]", true},
            {"kimi_k2",     COMMON_CHAT_FORMAT_KIMI_K2,     "<|im_system|>tool_declare<|im_middle|><|tool_calls_section_begin|>## Return of", true},
            {"apriel_1_5",  COMMON_CHAT_FORMAT_APRIEL_1_5,  "<thinking></thinking><available_tools><|assistant|><|tool_result|><tool_calls>[]</tool_calls>", true},
            {"xiaomi_mimo", COMMON_CHAT_FORMAT_XIAOMI_MIMO, "<tools># Tools</tools><tool_calls></tool_calls><tool_response>", false},
            {"glm_4_5",     COMMON_CHAT_FORMAT_GLM_4_5,     "[gMASK]<sop><arg_key><arg_value>", false},
        };
        for (const auto & c : xml_cases) {
            const std::string tmpl_str = c.marker + "{%- if tools -%}{{ tools | tojson }}{%- endif -%}" + tc_loop;
            const auto out_par = run_req(tmpl_str, c.name, std::nullopt);
            const auto out_ser = run_req(tmpl_str, c.name, false);
            CHECK(out_par.at("chat_format").get<int>() == (int) c.fmt);
            CHECK(out_ser.at("chat_format").get<int>() == (int) c.fmt);
            const std::string g_par = out_par.at("grammar").get<std::string>();
            const std::string g_ser = out_ser.at("grammar").get<std::string>();
            CHECK(g_par.find("root-tool-call-more") != std::string::npos);
            CHECK(g_par.find("space root-tool-call-once") != std::string::npos);
            if (c.has_scope) {
                CHECK(g_par.find("root-scope") != std::string::npos);
            }
            CHECK(g_ser.find("root-tool-call-more") == std::string::npos);
            CHECK(g_ser.find("root-scope") == std::string::npos);
            CHECK(g_ser.find("root-tool-call-with-end") != std::string::npos);
        }

        // 2. Granite: tool_list honors parallel_tool_calls
        {
            const std::string granite_tmpl =
                "{%- if false -%}x{%- elif thinking -%}t{%- endif -%}<|tool_call|>"
                "{%- if tools -%}{{ tools | tojson }}{%- endif -%}" + tc_loop;
            const auto out_par = run_req(granite_tmpl, "granite", std::nullopt);
            const auto out_ser = run_req(granite_tmpl, "granite", false);
            CHECK(out_par.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_GRANITE);
            CHECK(out_par.at("grammar").get<std::string>().find("(\",\" space tool-call)*") != std::string::npos);
            CHECK(out_ser.at("grammar").get<std::string>().find("(\",\" space tool-call)*") == std::string::npos);
        }

        // 3. Seed-OSS: allows multiple <seed:tool_call> blocks when parallel_tool_calls=true
        {
            const std::string seed_tmpl =
                "<seed:think></seed:think>"
                "{%- if tools -%}{{ tools | tojson }}{%- endif -%}" + tc_loop;
            const auto out_par = run_req(seed_tmpl, "seed_oss", std::nullopt);
            const auto out_ser = run_req(seed_tmpl, "seed_oss", false);
            CHECK(out_par.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_SEED_OSS);
            CHECK(out_par.at("grammar").get<std::string>().find("(tool-call space)+") != std::string::npos);
            CHECK(out_ser.at("grammar").get<std::string>().find("(tool-call space)+") == std::string::npos);
        }

        // 4. DeepSeek R1 & V3.1: require >=1 call (+) when parallel_tool_calls=true, not 0+ (*)
        {
            const std::string dsr1_tmpl =
                "<｜tool▁calls▁begin｜>"
                "{%- if tools -%}{{ tools | tojson }}{%- endif -%}" + tc_loop;
            const auto out_par = run_req(dsr1_tmpl, "deepseek_r1", std::nullopt);
            const auto out_ser = run_req(dsr1_tmpl, "deepseek_r1", false);
            CHECK(out_par.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_DEEPSEEK_R1);
            CHECK(out_par.at("grammar").get<std::string>().find("read-file-call | write-file-call)+") != std::string::npos);
            CHECK(out_par.at("grammar").get<std::string>().find("read-file-call | write-file-call)*") == std::string::npos);
            CHECK(out_ser.at("grammar").get<std::string>().find("read-file-call | write-file-call)+") == std::string::npos);

            const std::string dsv31_tmpl =
                "{%- set message = {'prefix': false} -%}{%- set thinking = false -%}"
                "{%- if message['prefix'] is defined and message['prefix'] and thinking -%}{%- endif -%}"
                "{%- if tools -%}{{ tools | tojson }}{%- endif -%}" + tc_loop;
            const auto out_v31_par = run_req(dsv31_tmpl, "deepseek_v3_1", std::nullopt);
            const auto out_v31_ser = run_req(dsv31_tmpl, "deepseek_v3_1", false);
            CHECK(out_v31_par.at("chat_format").get<int>() == (int) COMMON_CHAT_FORMAT_DEEPSEEK_V3_1);
            CHECK(out_v31_par.at("grammar").get<std::string>().find("read-file-call | write-file-call)+") != std::string::npos);
            CHECK(out_v31_par.at("grammar").get<std::string>().find("read-file-call | write-file-call)*") == std::string::npos);
            CHECK(out_v31_ser.at("grammar").get<std::string>().find("read-file-call | write-file-call)+") == std::string::npos);
        }
    }

    std::cout << "[server-dsv4-chat] All tests passed!" << std::endl;
    return 0;
}
