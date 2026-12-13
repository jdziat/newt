#!/usr/bin/env python3
"""Generates tests/deepseek4/data/dsml/golden.json: conversations (OpenAI format) + the prompt DeepSeek's own encoder (data/dsml/encoding_dsv4.py,
vendored from the DeepSeek-V4-Flash-0731 repo) renders for them.  The template (models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja) is checked against
these strings by tests/deepseek4/test_dsml_template.py (jinja2) and tests/test-chat-dsv4.cpp (the llama jinja engine).

    python3 -I tests/deepseek4/gen_dsml_goldens.py          # rewrites golden.json

Each case: name, messages, tools (OpenAI), enable_thinking, reasoning_effort (or null), add_generation_prompt, prompt.
Cases that end in a user / tool message set add_generation_prompt=true (the reference always appends the assistant prefix there).
"""
import copy
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "dsml"
sys.path.insert(0, str(DATA))
import encoding_dsv4 as ref  # noqa: E402

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Get the weather for a specific location", "parameters": {
    "type": "object", "properties": {"location": {"type": "string", "description": "The city name"},
                                     "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "description": "Temperature unit"}}, "required": ["location"]}}}
SEARCH = {"type": "function", "function": {"name": "search", "description": "Search the web for information", "parameters": {
    "type": "object", "properties": {"query": {"type": "string", "description": "Search query"},
                                     "num_results": {"type": "integer", "description": "Number of results to return"}}, "required": ["query"]}}}
CALC = {"type": "function", "function": {"name": "calc", "description": "Evaluate a \"quoted\" <expression> & more: é 日本", "parameters": {
    "type": "object", "properties": {"expr": {"type": "string"}, "opts": {"type": "object"}, "vals": {"type": "array", "items": {"type": "number"}}}}}}
NOARGS = {"type": "function", "function": {"name": "now", "description": "Current time", "parameters": {"type": "object", "properties": {}}}}


def call(cid, name, args):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}


def tool(cid, content):
    return {"role": "tool", "tool_call_id": cid, "content": content}


CASES = []


def case(name, messages, tools=None, think=True, effort=None, gen=None):
    last = messages[-1]["role"]
    if gen is None:
        gen = last in ("user", "tool")
    CASES.append(dict(name=name, messages=messages, tools=tools or [], enable_thinking=think, reasoning_effort=effort, add_generation_prompt=gen))


hf1 = json.loads((DATA / "hf_test_input_1.json").read_text(encoding="utf-8"))
case("hf_case1_thinking_tools", hf1["messages"], hf1["tools"], think=True)
case("hf_case2_thinking_no_tools", json.loads((HERE / "data" / "encoding_test_input_2.json").read_text(encoding="utf-8")), think=True)

SYS = {"role": "system", "content": "You are a helpful assistant."}
case("chat_tools_open_turn", [SYS, {"role": "user", "content": "Weather in Paris?"}], [WEATHER, SEARCH], think=False)
case("thinking_tools_open_turn", [SYS, {"role": "user", "content": "Weather in Paris?"}], [WEATHER, SEARCH], think=True)
case("chat_tools_full_roundtrip", [
    SYS, {"role": "user", "content": "Weather in Paris?"},
    {"role": "assistant", "content": "Let me check.", "tool_calls": [call("c1", "get_weather", {"location": "Paris", "unit": "celsius"})]},
    tool("c1", "{\"temp\": 18}"), {"role": "assistant", "content": "18C in Paris."}, {"role": "user", "content": "And Rome?"}], [WEATHER], think=False)
case("thinking_tools_keep_old_reasoning", [
    SYS, {"role": "user", "content": "Weather in Paris?"},
    {"role": "assistant", "reasoning_content": "need the tool", "content": "", "tool_calls": [call("c1", "get_weather", {"location": "Paris"})]},
    tool("c1", "sunny"), {"role": "assistant", "reasoning_content": "got it", "content": "Sunny."}, {"role": "user", "content": "And Rome?"}], [WEATHER], think=True)
case("thinking_tools_no_system", [{"role": "user", "content": "hi"}], [WEATHER], think=True)
case("chat_tools_no_system", [{"role": "user", "content": "hi"}], [WEATHER, NOARGS], think=False)
case("parallel_calls_results_out_of_order", [
    SYS, {"role": "user", "content": "Weather in Paris and Rome and the time?"},
    {"role": "assistant", "reasoning_content": "three calls", "content": "", "tool_calls": [
        call("a", "get_weather", {"location": "Paris"}), call("b", "get_weather", {"location": "Rome"}), call("c", "now", {})]},
    tool("c", "12:00"), tool("a", "paris sunny"), tool("b", "rome rainy")], [WEATHER, NOARGS], think=True)
case("parallel_calls_unknown_ids", [
    SYS, {"role": "user", "content": "x"},
    {"role": "assistant", "content": "", "tool_calls": [call("a", "get_weather", {"location": "P"}), call("b", "get_weather", {"location": "R"})]},
    tool("zz", "first"), tool("b", "second"), tool("a", "third")], [WEATHER], think=False)
case("argument_types", [
    SYS, {"role": "user", "content": "calc"},
    {"role": "assistant", "reasoning_content": "r", "content": "", "tool_calls": [call("k", "calc", {
        "expr": "1 < 2 && \"x\"\nline2 é 日本", "opts": {"a": [1, 2.5, True, None], "b": {"c": "d"}}, "vals": [1, 2, 3], "n": 42, "f": 1.5, "t": True, "z": None, "empty": "", "u": "日本語"})]},
    tool("k", "{\"ok\": true}")], [CALC], think=True)
case("user_run_merged", [SYS, {"role": "user", "content": "one"}, {"role": "user", "content": "two"}], think=True)
case("tool_then_user_text_same_turn", [
    SYS, {"role": "user", "content": "q"},
    {"role": "assistant", "content": "", "tool_calls": [call("a", "now", {})]}, tool("a", "noon"), {"role": "user", "content": "also be brief"}], [NOARGS], think=False)
case("effort_high_thinking", [SYS, {"role": "user", "content": "hard problem"}], think=True, effort="high")
case("effort_max_thinking_tools", [SYS, {"role": "user", "content": "hard problem"}], [WEATHER], think=True, effort="max")
case("effort_ignored_in_chat", [SYS, {"role": "user", "content": "x"}], think=False, effort="max")
case("no_system_no_tools_chat", [{"role": "user", "content": "hi"}], think=False)
case("multi_turn_thinking_drops_old", [
    SYS, {"role": "user", "content": "a"}, {"role": "assistant", "reasoning_content": "ra", "content": "A"},
    {"role": "user", "content": "b"}, {"role": "assistant", "reasoning_content": "rb", "content": "B"}, {"role": "user", "content": "c"}], think=True)
case("final_assistant_with_tool_call_only", [SYS, {"role": "user", "content": "x"}, {"role": "assistant", "content": None, "tool_calls": [call("a", "now", {})]}], [NOARGS], think=True)
case("tool_result_unicode_and_markup", [
    SYS, {"role": "user", "content": "x"}, {"role": "assistant", "content": "", "tool_calls": [call("a", "now", {})]},
    tool("a", "<｜DSML｜tool_calls> raw </tool_result> \"é\" 日本\n\nline")], [NOARGS], think=True)


def reference_prompt(c):
    msgs = copy.deepcopy(c["messages"])
    if c["tools"]:
        if msgs[0]["role"] != "system":
            msgs.insert(0, {"role": "system", "content": ""})
        msgs[0]["tools"] = c["tools"]
    return ref.encode_messages(msgs, thinking_mode="thinking" if c["enable_thinking"] else "chat", reasoning_effort=c["reasoning_effort"])


def main():
    out = []
    for c in CASES:
        c = dict(c)
        c["prompt"] = reference_prompt(c)
        out.append(c)
    # the HF golden itself pins the reference we vendored
    assert out[0]["prompt"] == (DATA / "hf_test_output_1.txt").read_text(encoding="utf-8")
    assert out[1]["prompt"] == (HERE / "data" / "encoding_test_output_2.txt").read_text(encoding="utf-8")
    (DATA / "golden.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {len(out)} cases")


if __name__ == "__main__":
    main()
