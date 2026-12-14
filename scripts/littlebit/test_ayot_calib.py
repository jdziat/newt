"""Pytest suite for multi-architecture AYOT Self-Authored CoT Calibration (`ayot_calib.py`)."""
from __future__ import annotations

import json
import os
import sys
from unittest.mock import MagicMock, patch

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ayot_calib import (
    BUILTIN_AYOT_PROMPTS,
    build_arg_parser,
    build_ayot_seed_prompts,
    filter_ayot_trace,
    format_ayot_prompt,
    format_qwen4_tool_trace,
    generate_ayot_traces_local,
    generate_ayot_traces_server,
    pack_ayot_sequences,
)


# ---------------------------------------------------------------------------
# 1. Native ChatML / Thinking Prompt Formatting across qwen4, glm53, inkling2_loop
# ---------------------------------------------------------------------------

def test_qwen4_prompt_formatting_efforts_and_empty_think():
    p_high = format_ayot_prompt("Solve 2 + 2.", arch="qwen4", effort="high")
    assert p_high.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
    assert "<|im_start|>user\nSolve 2 + 2.<|im_end|>\n" in p_high
    assert p_high.endswith("<|im_start|>assistant\n<think>\n")

    p_low = format_ayot_prompt("Solve 2 + 2.", arch="qwen4", effort="low")
    assert "Reasoning effort is set to low." in p_low
    assert p_low.endswith("<|im_start|>assistant\n<think>\n")

    # Effort=off MUST emit exact `<think></think>` with zero inner newlines
    p_off = format_ayot_prompt("Solve 2 + 2.", arch="qwen4", effort="off")
    assert "Reasoning effort is set to off." in p_off
    assert p_off.endswith("<|im_start|>assistant\n<think></think>")
    assert "<think>\n</think>" not in p_off

    # Numeric effort aliases
    assert "Reasoning effort is set to off." in format_ayot_prompt("Hi", arch="qwen4", effort=0.0)
    assert "Reasoning effort is set to low." in format_ayot_prompt("Hi", arch="qwen4", effort=0.5)
    assert "Reasoning effort is set to high." in format_ayot_prompt("Hi", arch="qwen4", effort=0.9)


def test_qwen4_native_tool_trace_formatting():
    weather_tool = {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get forecast",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}},
        },
    }
    trace = format_qwen4_tool_trace(
        "Weather in Paris for 3 days?",
        tool_calls=[{"function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 3}}}],
        tool_results=[{"temp": 21, "unit": "C"}],
        thinking="Need to fetch the 3-day Paris weather forecast.",
        final_thinking="Got 21C from tool output.",
        final_answer="It is 21C in Paris.",
        effort="high",
        tools=[weather_tool],
    )
    assert trace.startswith("<|im_start|>system\nReasoning effort is set to high.")
    assert "<tools>\n" in trace and "</tools>" in trace
    assert (
        "<tool_call>\n<function=get_weather>\n"
        "<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>\n"
    ) in trace
    assert '<|im_start|>tool\n{"temp": 21, "unit": "C"}\n<|im_end|>\n' in trace
    assert "<tool_response>" not in trace
    assert "<|im_start|>assistant\n<think>Got 21C from tool output.</think>It is 21C in Paris.<|im_end|>\n" in trace

    # Open generation prompt when final_answer omitted
    open_trace = format_qwen4_tool_trace(
        "Weather?",
        tool_calls=[{"name": "get_weather", "arguments": {"city": "Paris"}}],
        tool_results=['{"temp": 21}'],
        effort="off",
    )
    assert "<|im_start|>assistant\n<think></think><tool_call>" in open_trace
    assert open_trace.endswith("<|im_start|>assistant\n<think></think>")


def test_inkling_and_glm53_prompt_formatting():
    p_ink = format_ayot_prompt("Compute 7 * 8.", arch="inkling2_loop", effort=0.5)
    assert p_ink == (
        "<|message_system|><|content_text|>Thinking effort level: 0.5<|end_message|>"
        "<|message_user|><|content_text|>Compute 7 * 8.<|end_message|>"
    )

    p_ink_zero = format_ayot_prompt("Compute 7 * 8.", arch="inkling2_loop", effort=0.0)
    assert "Thinking effort level: 0" in p_ink_zero

    p_glm = format_ayot_prompt("Compute 7 * 8.", arch="glm53", effort="high", system_extra="Be concise.")
    assert p_glm == "<|system|>\nBe concise.\n<|user|>\nCompute 7 * 8.\n<|assistant|><think>\n"

    p_glm_off = format_ayot_prompt("Compute 7 * 8.", arch="glm53", effort="off")
    assert p_glm_off.endswith("<|assistant|><think></think>")

    with pytest.raises(ValueError, match="Unsupported arch"):
        format_ayot_prompt("Hi", arch="unknown_arch")


# ---------------------------------------------------------------------------
# 2. Thinking / Answer / Repetition-Loop Filtering
# ---------------------------------------------------------------------------

def test_filter_ayot_trace_across_architectures_and_failure_modes():
    # Qwen4 / GLM-5.3 completion (prompt already opened `<think>\n`, so completion closes `</think>`)
    good_qwen4 = (
        "Let us solve x = 3 mod 7, x = 4 mod 11, x = 5 mod 13 step by step.\n"
        "Testing candidates yields x = 213.\n</think>\nThe smallest positive integer is 213.<|im_end|>"
    )
    ok, reason = filter_ayot_trace(good_qwen4, arch="qwen4")
    assert ok is True and reason == "ok"
    ok_glm, _ = filter_ayot_trace(good_qwen4, arch="glm53")
    assert ok_glm is True

    # Full `<think>...</think>` inside completion also passes
    ok_full, _ = filter_ayot_trace(
        "<think>Carefully deriving the recurrence a_n = a_{n-1} + a_{n-2} + a_{n-3}.</think>\nFinal answer: 927.",
        arch="qwen4",
    )
    assert ok_full is True

    # Inkling native thinking + content_text tokens
    good_ink = (
        "<|message_model|><|content_thinking|>First check modulo 7, then modulo 11, then modulo 13."
        "<|content_text|>The answer is 213.<|content_model_end_sampling|>"
    )
    ok_ink, r_ink = filter_ayot_trace(good_ink, arch="inkling2_loop")
    assert ok_ink is True and r_ink == "ok"

    # Rejects missing / short thinking
    bad_think, r_bt = filter_ayot_trace("Short.</think>Answer is definitely long enough.", arch="qwen4", min_think_chars=20)
    assert bad_think is False and r_bt.startswith("short_or_missing_thinking")

    # Rejects unclosed `<think>` (empty answer)
    unclosed, r_uc = filter_ayot_trace("<think>This reasoning is long enough to pass think check but never closes", arch="qwen4")
    assert unclosed is False and r_uc.startswith("short_or_missing_answer")

    # Rejects 4-gram repetition loop
    loop_think = ("wait let me check again " * 12) + "</think>\nThe final answer is 42."
    bad_loop, r_lp = filter_ayot_trace(loop_think, arch="qwen4", max_repeat_ratio=0.45)
    assert bad_loop is False and r_lp.startswith("repetitive_thinking")

    # Rejects verbatim repeated lines
    rep_lines = (
        "Checking step one carefully.\n"
        + ("This exact reasoning line repeats verbatim.\n" * 6)
        + "</think>\nFinal answer is 42."
    )
    bad_line, r_ln = filter_ayot_trace(rep_lines, arch="qwen4", max_repeat_ratio=0.95)
    assert bad_line is False and r_ln.startswith("repeated_line_thinking")

    # Non-thinking mode passes when require_thinking=False
    ok_nothink, _ = filter_ayot_trace("The final computed answer is 42.<|im_end|>", arch="qwen4", require_thinking=False)
    assert ok_nothink is True


# ---------------------------------------------------------------------------
# 3. Sequence Packing (`drop_short_frac=0.5`)
# ---------------------------------------------------------------------------

def test_pack_ayot_sequences_and_drop_short_frac():
    # Total tokens with EOS(99): [1,2,3,4,99] (5) + [5,6,7,8,99] (5) + [9,10,99] (3) = 13
    # With seq_len=8: 1 full chunk (8) + remainder of 5 tokens >= ceil(8 * 0.5)=4 -> kept & padded!
    traces = [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10]]
    packed_keep = pack_ayot_sequences(traces, seq_len=8, eos_token_id=99, pad_token_id=0, drop_short_frac=0.5)
    assert packed_keep.dtype == torch.int64
    assert packed_keep.shape == (2, 8)
    assert packed_keep[0].tolist() == [1, 2, 3, 4, 99, 5, 6, 7]
    assert packed_keep[1].tolist() == [8, 99, 9, 10, 99, 0, 0, 0]

    # With remainder of 2 tokens < ceil(10 * 0.5)=5 -> dropped when at least 1 full seq exists!
    traces_drop = [[1, 2, 3, 4, 99], [5, 6, 7, 8, 99], [9]]
    packed_drop = pack_ayot_sequences(traces_drop, seq_len=10, eos_token_id=99, pad_token_id=0, drop_short_frac=0.5)
    assert packed_drop.shape == (1, 10)
    assert packed_drop[0].tolist() == [1, 2, 3, 4, 99, 5, 6, 7, 8, 99]

    # Single short trace is still kept (never returns empty if input non-empty)
    packed_single = pack_ayot_sequences([[11, 12]], seq_len=8, eos_token_id=99, pad_token_id=0, drop_short_frac=0.5)
    assert packed_single.shape == (1, 8)
    assert packed_single[0].tolist() == [11, 12, 99, 0, 0, 0, 0, 0]

    # Empty input returns [0, seq_len]
    packed_empty = pack_ayot_sequences([], seq_len=8)
    assert packed_empty.shape == (0, 8)


# ---------------------------------------------------------------------------
# 4. Mock HTTP `llama-server` & Local Trace Generation + CLI
# ---------------------------------------------------------------------------

def test_generate_ayot_traces_server_mock_and_local_and_cli(tmp_path):
    captured_payloads: list[dict] = []

    responses = [
        {
            "content": (
                "First let us break the problem down and check each modulo congruence carefully.\n"
                "</think>\nThe smallest positive integer is 213.<|im_end|>"
            ),
            "prompt_tokens": [10, 11, 12],
            "tokens": [20, 21, 22, 23, 24],
        },
        {
            "content": "too short",
            "prompt_tokens": [10, 11],
            "tokens": [30, 31],
        },
    ]
    call_idx = {"i": 0}

    def _fake_urlopen(req, timeout=300.0):
        captured_payloads.append(json.loads(req.data.decode("utf-8")))
        body = json.dumps(responses[call_idx["i"]]).encode("utf-8")
        call_idx["i"] += 1
        m = MagicMock()
        m.read.return_value = body
        m.__enter__.return_value = m
        m.__exit__.return_value = False
        return m

    with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
        traces = generate_ayot_traces_server(
            BUILTIN_AYOT_PROMPTS[:2],
            "http://127.0.0.1:8081",
            arch="qwen4",
            effort="high",
            max_new_tokens=128,
            temperature=0.6,
            seed_base=100,
        )

    assert len(traces) == 2
    assert captured_payloads[0]["prompt"].startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
    assert captured_payloads[0]["prompt"].endswith("<|im_start|>assistant\n<think>\n")
    assert captured_payloads[0]["stop"] == ["<|im_end|>", "<|endoftext|>"]
    assert captured_payloads[0]["seed"] == 100
    assert captured_payloads[1]["seed"] == 101

    assert traces[0]["valid"] is True
    assert traces[0]["token_ids"] == [10, 11, 12, 20, 21, 22, 23, 24]
    assert traces[0]["completion_token_ids"] == [20, 21, 22, 23, 24]
    assert traces[1]["valid"] is False

    # Test local generation with tiny dummy tokenizer + model
    class _DummyTok:
        eos_token_id = 2
        pad_token_id = 0
        unk_token_id = None

        def convert_tokens_to_ids(self, tok_str: str) -> int:
            return 2 if tok_str == "<|im_end|>" else -1

        def __call__(self, text: str, add_special_tokens: bool = False, return_tensors: str = "pt"):
            return {"input_ids": torch.tensor([[1, 3, 4]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens: bool = False) -> str:
            return "Step-by-step reasoning across all constraints.</think>\nFinal answer: 42.<|im_end|>"

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def generate(self, input_ids, **kwargs):
            return torch.cat([input_ids, torch.tensor([[5, 6, 7, 2]], dtype=torch.long)], dim=1)

    local_traces = generate_ayot_traces_local(
        _DummyModel(), _DummyTok(), ["What is 6*7?"], arch="qwen4", effort="low", max_new_tokens=16,
    )
    assert len(local_traces) == 1
    assert local_traces[0]["valid"] is True
    assert local_traces[0]["token_ids"] == [1, 3, 4, 5, 6, 7, 2]

    # Seed prompt builder + CLI argument parsing
    custom_jsonl = tmp_path / "extra.jsonl"
    custom_jsonl.write_text(json.dumps({"id": "c1", "prompt": "Custom prompt?"}) + "\n", encoding="utf-8")
    seed_prompts = build_ayot_seed_prompts(prompts_jsonl=custom_jsonl, include_builtins=False)
    assert len(seed_prompts) == 1 and seed_prompts[0]["id"] == "c1"

    ap = build_arg_parser()
    args = ap.parse_args([
        "--arch", "qwen4",
        "--server-url", "http://127.0.0.1:8081",
        "--out-pt", str(tmp_path / "ayot.pt"),
        "--effort", "low",
        "--seq", "1024",
        "--drop-short-frac", "0.5",
    ])
    assert args.arch == "qwen4"
    assert args.server_url == "http://127.0.0.1:8081"
    assert args.effort == "low"
    assert args.seq == 1024
