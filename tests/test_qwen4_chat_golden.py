"""The goldens tests/fixtures/qwen4-chat/*.txt that test-qwen4-chat-template (the repo's C++ jinja engine) is compared with are what the
python jinja2 library renders now, and they show the Qwen4 specifics (system line always emitted, tool role, generation prompt ending in
`<think>` with no newline). Needs jinja2."""
import json
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("jinja2")
ROOT = pathlib.Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures" / "qwen4-chat"
CASES = json.loads((FIX / "cases.json").read_text(encoding="utf-8"))


def test_twenty_fixed_conversations():
    assert [c["name"][:2] for c in CASES] == ["%02d" % i for i in range(1, 21)]


def test_goldens_equal_a_fresh_jinja2_render():
    r = subprocess.run([sys.executable, str(ROOT / "tests" / "qwen4exp" / "gen_qwen4_chat_golden.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def golden(name):
    return (FIX / f"{name}.txt").read_text(encoding="utf-8")


def test_golden_content_has_the_qwen4_specifics():
    for c in CASES:
        g = golden(c["name"])
        assert g.startswith("<|im_start|>system\nReasoning effort is set to "), c["name"]       # system block always emitted, even with no system message
    assert golden("01_user_only").endswith("<|im_start|>assistant\n<think>")                       # no newline after <think>
    g2 = golden("02_system_multi_turn_thinking_off")
    assert g2.endswith("<|im_start|>assistant\n<think></think>")                                   # thinking off closes the block in the prompt
    assert g2.startswith("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>system\nYou are terse.")
    g4 = golden("04_tool_call_and_tool_role")
    assert "<|im_start|>tool\n{\"temp\": 21}\n<|im_end|>\n" in g4                                  # tool role, not <tool_response> in a user turn
    assert "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>" in g4      # Qwen3-Coder XML, not Hermes JSON
    assert "<tool_response>" not in g4
    g5 = golden("05_parallel_calls_out_of_order_results")                                          # results re-sorted into call order a, b, c
    assert g5.index("sunny") < g5.index("rain") < g5.index("headlines")
    g6 = golden("06_effort_low_preserve_false_media")
    assert "old reasoning" not in g6 and "recent reasoning" in g6                                  # preserve_thinking=false drops reasoning before the last user turn
    assert "<|vision_start|><|image_pad|><|vision_end|>" in g6
