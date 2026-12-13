"""Write tests/fixtures/qwen4-toolcall/cases.json: what the Qwen4-35B-A3B reference tool-call parser returns for fixed model outputs.

The reference is `qwen4_detector.py` shipped with Qwen/Qwen4-35B-A3B (revision 849378c8, sha256 prefix c2d6667e): `_CALL_RE`, `_ARG_RE`, `_schema_type`,
`_decode_value`, `_properties` and `_decode_call` are copied below WITHOUT CHANGE (only the sglang base class, which they do not use, is left out).
test-qwen4-toolcall.cpp checks that common_chat_parse (format QWEN4_XML) returns the same name and the same typed arguments, in one call and
prefix by prefix (streaming). tests/test_qwen4_toolcall_golden.py checks the file is what this script writes now.

Usage: gen_qwen4_toolcall_golden.py [--check]
"""
import json
import pathlib
import re
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "tests" / "fixtures" / "qwen4-toolcall" / "cases.json"

# ---- copied from qwen4_detector.py (unchanged) -------------------------------------------------------------------------------------------
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
_CALL_RE = re.compile(
    rf"{re.escape(TOOL_OPEN)}\r?\n<function=(?P<name>.*?)>\r?\n"
    rf"(?P<body>.*?)</function>\r?\n{re.escape(TOOL_CLOSE)}",
    re.DOTALL,
)
_ARG_RE = re.compile(
    r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n"
    r"(?P<value>.*?)\r?\n</parameter>",
    re.DOTALL,
)


def _get(value: Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, dict) else getattr(value, key, default)


def _schema_type(schema: Any) -> str | None:
    """Small JSON-Schema type inference; enough for OpenAI tool parameters."""
    if not isinstance(schema, dict):
        return None
    direct = schema.get("type")
    if isinstance(direct, str):
        return direct.lower()
    if isinstance(direct, list):
        return next((str(item).lower() for item in direct if item != "null"), "null")
    for union_key in ("anyOf", "oneOf"):
        choices = schema.get(union_key)
        if isinstance(choices, list):
            types = [_schema_type(choice) for choice in choices]
            return next((item for item in types if item and item != "null"), None)
    if "properties" in schema:
        return "object"
    if "items" in schema:
        return "array"
    if isinstance(schema.get("enum"), list):
        values = [item for item in schema["enum"] if item is not None]
        if not values:
            return "null"
        if all(isinstance(item, str) for item in values):
            return "string"
        if all(isinstance(item, bool) for item in values):
            return "boolean"
        if all(isinstance(item, int) and not isinstance(item, bool) for item in values):
            return "integer"
        if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in values):
            return "number"
    return None


def _decode_value(raw: str, schema: Any = None) -> Any:
    kind = _schema_type(schema)
    if kind == "string":
        return raw
    try:
        value = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return raw
    if kind == "integer":
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        if isinstance(value, float) and value.is_integer():
            return int(value)
        return raw
    if kind == "number":
        return value if isinstance(value, (int, float)) and not isinstance(value, bool) else raw
    if kind == "boolean":
        return value if isinstance(value, bool) else raw
    if kind == "object":
        return value if isinstance(value, dict) else raw
    if kind == "array":
        return value if isinstance(value, list) else raw
    if kind == "null":
        return None if value is None else raw
    return value


def _properties(function_name: str, tools: list[Any] | None) -> dict[str, Any]:
    for tool in tools or []:
        if _get(tool, "type") != "function":
            continue
        function = _get(tool, "function")
        if _get(function, "name") != function_name:
            continue
        parameters = _get(function, "parameters", {}) or {}
        properties = _get(parameters, "properties", {}) or {}
        return properties if isinstance(properties, dict) else {}
    return {}


def _decode_call(name: str, body: str, tools: list[Any]) -> dict[str, Any] | None:
    body = body.replace("\r\n", "\n")
    name = name.strip()
    if not name:
        return None
    schemas = _properties(name, tools)
    arguments = {
        match.group("key"): _decode_value(
            match.group("value"), schemas.get(match.group("key"))
        )
        for match in _ARG_RE.finditer(body)
    }
    return {"name": name, "arguments": arguments}


def _calls(text: str, tools: list[Any]) -> list[dict[str, Any]]:
    return [
        call
        for match in _CALL_RE.finditer(text)
        if (call := _decode_call(match.group("name"), match.group("body"), tools))
        is not None
    ]
# ---- end of the copied reference ----------------------------------------------------------------------------------------------------------


def fn(name, **props):
    """an OpenAI tool whose parameters are the given JSON-schema property dicts"""
    return {"type": "function", "function": {"name": name, "description": name,
                                              "parameters": {"type": "object", "properties": props}}}


def call(name, *params):
    """the text of one call exactly as the Qwen4 template writes it: params are (key, raw value) pairs"""
    body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


STR, INT, NUM, BOOL = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}
ARR, OBJ = {"type": "array", "items": {"type": "string"}}, {"type": "object"}

# (name, tools, reasoning, content before the calls, call texts)
CASES = [
    ("01_plain_answer", [], "ok", "It is 21 degrees.", []),
    ("02_one_string_arg", [fn("get_weather", city=STR)], "need weather", "", [call("get_weather", ("city", "Paris"))]),
    ("03_string_typed_keeps_digits", [fn("lookup", zip=STR)], "", "", [call("lookup", ("zip", "75001"))]),
    ("04_integer_typed_digits_become_int", [fn("lookup", zip=INT)], "", "", [call("lookup", ("zip", "75001"))]),
    ("05_untyped_digits_json_decode", [], "", "", [call("lookup", ("zip", "75001"))]),
    ("06_string_typed_json_looking_values", [fn("t", a=STR, b=STR, c=STR, d=STR)], "", "",
     [call("t", ("a", "true"), ("b", "null"), ("c", "[1, 2]"), ("d", '{"x": 1}'))]),
    ("07_scalar_types", [fn("t", n=NUM, i=INT, b=BOOL, s=STR)], "", "",
     [call("t", ("n", "1.50"), ("i", "7"), ("b", "false"), ("s", "hello world"))]),
    ("08_failed_conversions_keep_raw", [fn("t", i=INT, n=NUM, b=BOOL, a=ARR, o=OBJ)], "", "",
     [call("t", ("i", "abc"), ("n", "ten"), ("b", "yes"), ("a", "[oops"), ("o", "[1]"))]),
    ("09_integer_typed_float_forms", [fn("t", a=INT, b=INT, c=INT)], "", "",
     [call("t", ("a", "3.0"), ("b", "1.5"), ("c", "true"))]),
    ("10_array_and_object", [fn("t", a=ARR, o=OBJ)], "", "",
     [call("t", ("a", '["x", "y z"]'), ("o", '{"k": {"n": [1, 2, 3]}, "s": "a\\nb"}'))]),
    ("11_untyped_json_fallbacks", [], "", "",
     [call("t", ("a", '"quoted"'), ("b", "plain text"), ("c", "12abc"), ("d", "3.25"), ("e", "[1, 2]"), ("f", "null"))]),
    ("12_multiline_whitespace_exact", [fn("write_file", path=STR, content=STR)], "", "",
     [call("write_file", ("path", "a.py"), ("content", "def f():\n    return 1\n\n    # indented\n"))]),
    ("13_leading_indent_and_trailing_blank", [fn("write_file", content=STR)], "", "",
     [call("write_file", ("content", "  two spaces first\ntab\there  \n\n"))]),
    ("14_empty_value", [fn("t", a=STR, b=STR)], "", "", [call("t", ("a", ""), ("b", "x"))]),
    ("15_no_parameters", [fn("ping")], "", "", [call("ping")]),
    ("16_parallel_calls", [fn("get_weather", city=STR), fn("get_time", tz=STR, hour=INT)], "two things", "", [
        call("get_weather", ("city", "Paris")), call("get_time", ("tz", "UTC"), ("hour", "12")), call("get_weather", ("city", "Rome"))]),
    ("17_content_before_call", [fn("get_weather", city=STR)], "think", "Let me check.", [call("get_weather", ("city", "Oslo"))]),
    ("18_enum_and_union_types", [fn("t", e=STR | {"enum": ["a", "b"]}, u={"anyOf": [{"type": "null"}, {"type": "integer"}]},
                                     ei={"enum": [1, 2, 3]})], "", "",
     [call("t", ("e", "a"), ("u", "5"), ("ei", "2"))]),
    ("19_unicode_and_markup_in_value", [fn("t", s=STR)], "", "",
     [call("t", ("s", "café → <b>bold</b> & \"quotes\" \\ back"))]),
    ("20_unknown_function_untyped", [fn("other", a=STR)], "", "", [call("mystery", ("a", "42"), ("b", "x"))]),
    ("21_value_with_param_like_text", [fn("t", s=STR)], "", "",
     [call("t", ("s", "see <parameter=x> and </function> inside"))]),
    ("22_nested_json_text_in_string", [fn("t", payload=STR)], "", "",
     [call("t", ("payload", '{"a": [1, 2, {"b": "c"}], "d": null}'))]),
    ("23_number_forms", [fn("t", a=NUM, b=NUM, c=NUM)], "", "", [call("t", ("a", "1e3"), ("b", "-0.5"), ("c", "007"))]),
    ("24_think_only_then_call", [fn("get_weather", city=STR)], "a long reasoning\nwith lines", "", [call("get_weather", ("city", "X"))]),
]


def build():
    out = []
    for name, tools, reasoning, content, call_texts in CASES:
        text = reasoning + "</think>" + content + "".join(call_texts)
        # the reference parses the part after the reasoning (parse_assistant_response_ids splits the think block by control token, then
        # the detector sees the rest): tool calls and the content before the first call
        rest = content + "".join(call_texts)
        open_pos = rest.find(TOOL_OPEN)
        normal = rest if open_pos < 0 else rest[:open_pos]
        calls = _calls(rest, tools)
        out.append({"name": name, "tools": tools, "text": text, "expect": {"reasoning": reasoning, "content": normal, "calls": calls}})
    return json.dumps(out, indent=1, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    new = build()
    if "--check" in sys.argv:
        old = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        sys.exit(0 if old == new else 1)
    OUT.write_text(new, encoding="utf-8")
    print(f"wrote {OUT} ({len(CASES)} cases)")
