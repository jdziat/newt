"""DSML chat template (models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja) rendered with jinja2 (the engine HF tooling and the converter's own tests
use) against golden prompts from DeepSeek's reference encoder (data/dsml/golden.json, made by gen_dsml_goldens.py from the vendored encoding_dsv4.py).
The llama jinja engine renders the same goldens in tests/test-chat-dsv4.cpp.

Run: /tmp/dsv4venv/bin/python -I -m pytest tests/deepseek4/test_dsml_template.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import jinja2
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMPLATE = ROOT / "models" / "templates" / "deepseek-ai-DeepSeek-V4-Flash.jinja"
GOLDEN = HERE / "data" / "dsml" / "golden.json"
BOS = "<｜begin▁of▁sentence｜>"
EOS = "<｜end▁of▁sentence｜>"

sys.path.insert(0, str(HERE / "data" / "dsml"))
import encoding_dsv4 as ref  # noqa: E402


def _env() -> jinja2.Environment:
    def raise_exception(m):
        raise jinja2.TemplateError(m)

    env = jinja2.Environment()
    env.globals["raise_exception"] = raise_exception
    # jinja2's own tojson is HTML-safe and sorts keys; the llama engine (and the reference encoder) write plain json.dumps(ensure_ascii=False)
    env.filters["tojson"] = lambda v, **kw: json.dumps(v, ensure_ascii=False)
    return env


def render(messages, tools=None, enable_thinking=None, reasoning_effort=None, add_generation_prompt=True, template: str | None = None) -> str:
    """What common/chat.cpp hands the template: tool-call arguments already parsed to objects (a non-JSON string stays a string)."""
    msgs = json.loads(json.dumps(messages))
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            a = tc["function"]["arguments"]
            if isinstance(a, str):
                if not a.strip():
                    tc["function"]["arguments"] = {}
                else:
                    try:
                        v = json.loads(a)
                    except ValueError:
                        continue
                    if isinstance(v, dict):
                        tc["function"]["arguments"] = v
    kw = {}
    if enable_thinking is not None:
        kw["enable_thinking"] = enable_thinking
    if reasoning_effort is not None:
        kw["reasoning_effort"] = reasoning_effort
    if tools:
        kw["tools"] = tools
    src = template if template is not None else TEMPLATE.read_text(encoding="utf-8")
    return _env().from_string(src).render(messages=msgs, bos_token=BOS, eos_token=EOS, add_generation_prompt=add_generation_prompt, **kw)


CASES = json.loads(GOLDEN.read_text(encoding="utf-8"))


@pytest.mark.parametrize("c", CASES, ids=[c["name"] for c in CASES])
def test_template_matches_reference_encoder(c):
    got = render(c["messages"], c["tools"], c["enable_thinking"], c["reasoning_effort"], c["add_generation_prompt"])
    assert got == c["prompt"]


def test_goldens_are_what_the_vendored_encoder_says_now():
    """The golden file is not stale: regenerate with gen_dsml_goldens.py and nothing changes."""
    import copy
    for c in CASES:
        msgs = copy.deepcopy(c["messages"])
        if c["tools"]:
            if msgs[0]["role"] != "system":
                msgs.insert(0, {"role": "system", "content": ""})
            msgs[0]["tools"] = c["tools"]
        assert ref.encode_messages(msgs, thinking_mode="thinking" if c["enable_thinking"] else "chat", reasoning_effort=c["reasoning_effort"]) == c["prompt"], c["name"]


def test_hf_golden_files_are_pinned():
    """tests/deepseek4/data/dsml/hf_test_{input,output}_1 are DeepSeek's own tool-calling vector (thinking + tools)."""
    d = json.loads((HERE / "data" / "dsml" / "hf_test_input_1.json").read_text(encoding="utf-8"))
    want = (HERE / "data" / "dsml" / "hf_test_output_1.txt").read_text(encoding="utf-8")
    assert render(d["messages"], d["tools"], True, add_generation_prompt=False) == want


# ------------------------------------------------------------------------------------------------ behaviours outside the goldens

def test_unsupported_input_raises_instead_of_guessing():
    base = [{"role": "user", "content": "x"}]
    for bad in ({"role": "developer", "content": "x"}, {"role": "latest_reminder", "content": "x"}, {"role": "function", "content": "x"}):
        with pytest.raises(jinja2.TemplateError):
            render(base + [bad], enable_thinking=False)
    with pytest.raises(jinja2.TemplateError, match="reasoning_effort"):
        render(base, enable_thinking=True, reasoning_effort="medium")
    with pytest.raises(jinja2.TemplateError, match="text"):
        render([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], enable_thinking=False)


def test_content_parts_are_joined_and_tool_parts_use_a_blank_line():
    out = render([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}], enable_thinking=False)
    assert out == BOS + "<｜User｜>a\nb<｜Assistant｜></think>"
    out = render([{"role": "user", "content": "q"},
                  {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "function": {"name": "f", "arguments": "{}"}}]},
                  {"role": "tool", "tool_call_id": "1", "content": [{"type": "text", "text": "x"}, {"type": "text", "text": "y"}]}], enable_thinking=False)
    assert "<tool_result>x\n\ny</tool_result>" in out   # the reference joins text parts of a tool result with a blank line


def test_non_json_and_empty_arguments():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "function": {"name": "f", "arguments": "raw words"}},
        {"id": "2", "function": {"name": "g", "arguments": ""}},
        {"id": "3", "function": {"name": "h", "arguments": "[1, 2]"}}]}, {"role": "user", "content": "n"}]
    out = render(msgs, enable_thinking=False)
    d = "｜DSML｜"
    assert f'<{d}invoke name="f">\n<{d}parameter name="arguments" string="true">raw words</{d}parameter>\n</{d}invoke>' in out
    assert f'<{d}invoke name="g">\n\n</{d}invoke>' in out          # empty arguments: no parameters (the reference would send {"arguments": ""})
    assert f'<{d}parameter name="arguments" string="true">[1, 2]</{d}parameter>' in out


def test_enable_thinking_undefined_renders_chat_mode():
    assert render([{"role": "user", "content": "x"}]).endswith("<｜Assistant｜></think>")


def test_generation_prompt_only_when_asked():
    user = [{"role": "user", "content": "x"}]
    assert render(user, add_generation_prompt=False, enable_thinking=True) == BOS + "<｜User｜>x"
    assert render(user, add_generation_prompt=True, enable_thinking=True) == BOS + "<｜User｜>x<｜Assistant｜><think>"
    # a list that ends in an assistant turn (the server pops a prefilled one first): a fresh turn starts when asked, none otherwise
    done = user + [{"role": "assistant", "content": "y"}]
    assert render(done, add_generation_prompt=False, enable_thinking=False).endswith("y" + EOS)
    assert render(done, add_generation_prompt=True, enable_thinking=False).endswith("y" + EOS + "<｜Assistant｜></think>")
    assert render(done, add_generation_prompt=True, enable_thinking=True).endswith("y" + EOS + "<｜Assistant｜><think>")


def test_converter_embeds_exactly_this_template():
    src = (ROOT / "convert_hf_to_gguf.py").read_text(encoding="utf-8")
    assert 'deepseek-ai-DeepSeek-V4-Flash.jinja' in src and "_CHAT_TEMPLATE_FILE.read_text" in src
    assert "<｜DSML｜tool_calls>" in TEMPLATE.read_text(encoding="utf-8")
