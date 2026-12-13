"""tests/fixtures/qwen4-toolcall/cases.json (what test-qwen4-toolcall compares common_chat_parse with) is what the reference parser functions in
tests/qwen4exp/gen_qwen4_toolcall_golden.py return now, and it covers the behaviours that matter: typed values, exact whitespace, failed conversions."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
CASES = {c["name"]: c for c in json.loads((ROOT / "tests" / "fixtures" / "qwen4-toolcall" / "cases.json").read_text(encoding="utf-8"))}


def args(name):
    return CASES[name]["expect"]["calls"][0]["arguments"]


def test_goldens_are_what_the_reference_functions_return_now():
    r = subprocess.run([sys.executable, "-I", str(ROOT / "tests" / "qwen4exp" / "gen_qwen4_toolcall_golden.py"), "--check"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


def test_golden_shows_the_typing_rules():
    assert args("03_string_typed_keeps_digits") == {"zip": "75001"}
    assert args("04_integer_typed_digits_become_int") == {"zip": 75001}
    assert args("08_failed_conversions_keep_raw")["i"] == "abc"
    assert args("09_integer_typed_float_forms") == {"a": 3, "b": "1.5", "c": "true"}
    assert args("12_multiline_whitespace_exact")["content"] == "def f():\n    return 1\n\n    # indented\n"
    assert args("13_leading_indent_and_trailing_blank")["content"].startswith("  two spaces") and args("13_leading_indent_and_trailing_blank")["content"].endswith("\n\n")
    assert len(CASES["16_parallel_calls"]["expect"]["calls"]) == 3
