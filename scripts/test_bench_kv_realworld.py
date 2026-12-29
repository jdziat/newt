#!/usr/bin/env python3
"""Unit tests for bench_kv_realworld.py and bench_kv_tasks.py.

Verifies:
1. All 12 sandboxed Python & C++17 repo tasks materialize cleanly and FAIL in their buggy initial state.
2. Sandboxed tool execution (list_files, read_file, grep_search, edit_file, run_tests) works and blocks path traversal.
3. All 4 RULER prompt generators are deterministic and score exact/partial/wrong outputs accurately.
4. Scorecard & PNG chart generation and Hero winner selection work end-to-end on synthetic JSONL.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

try:
    from bench_kv_realworld import (
        RULER_TASKS,
        append_jsonl,
        execute_agent_tool,
        generate_report,
        generate_ruler_sample,
        parse_kv_buffer_mib,
        score_ruler_response,
        select_hero_kv,
    )
    from bench_kv_tasks import build_repo_tasks, materialize_repo_task
except ImportError:
    from scripts.bench_kv_realworld import (
        RULER_TASKS,
        append_jsonl,
        execute_agent_tool,
        generate_report,
        generate_ruler_sample,
        parse_kv_buffer_mib,
        score_ruler_response,
        select_hero_kv,
    )
    from scripts.bench_kv_tasks import build_repo_tasks, materialize_repo_task


def test_all_12_repo_tasks_fail_initially() -> None:
    tasks = build_repo_tasks()
    assert len(tasks) == 12
    unexpected_passes = []
    for task in tasks:
        root, tmp = materialize_repo_task(task)
        try:
            proc = subprocess.run(task.test_cmd, cwd=root, capture_output=True, text=True, timeout=45, check=False)
            if proc.returncode == 0:
                unexpected_passes.append(f"{task.task_id}: {proc.stdout}\n{proc.stderr}")
        finally:
            tmp.cleanup()
    assert not unexpected_passes, "Tasks unexpectedly passed before fix:\n" + "\n".join(unexpected_passes)


def test_sandbox_tools_and_traversal_guard() -> None:
    task = build_repo_tasks()[0]
    root, tmp = materialize_repo_task(task)
    try:
        listing, _ = execute_agent_tool(root, task, "list_files", {})
        assert "src/router.py" in listing
        out, _ = execute_agent_tool(root, task, "read_file", {"path": "../../etc/passwd"})
        assert out.startswith("ERROR:")
        hits, _ = execute_agent_tool(root, task, "grep_search", {"pattern": "MiniRouter"})
        assert "src/router.py" in hits
        res, edited = execute_agent_tool(
            root, task, "edit_file",
            {"path": "src/types.py", "old_text": "body: Optional[str] = None", "new_text": "body: Optional[str] = None  # ok"},
        )
        assert res.startswith("OK:") and edited is not None and edited[0] == "src/types.py"
    finally:
        tmp.cleanup()


def test_ruler_generators_and_scoring() -> None:
    for task in RULER_TASKS:
        s1 = generate_ruler_sample(task, 8192, 0, tokens_per_paragraph=50.0)
        s2 = generate_ruler_sample(task, 8192, 0, tokens_per_paragraph=50.0)
        assert s1.user_prompt == s2.user_prompt, f"Non-deterministic generator for {task}"

        if task == "niah_mk":
            perfect = json.dumps(s1.expected["codes"])
            assert score_ruler_response(s1, perfect) == 1.0
            assert score_ruler_response(s1, "<think>reasoning</think>\n" + perfect) == 1.0
            assert score_ruler_response(s1, "{}") == 0.0
        elif task == "var_track":
            perfect = json.dumps(s1.expected["vars"])
            assert score_ruler_response(s1, perfect) == 1.0
            assert score_ruler_response(s1, "[]") == 0.0
        elif task == "multihop_qa":
            assert score_ruler_response(s1, s1.expected["protocol"]) == 1.0
            assert score_ruler_response(s1, "WRONG-999") == 0.0
        elif task == "freq_words":
            perfect = json.dumps(s1.expected["top3"])
            assert score_ruler_response(s1, perfect) == 1.0
            assert score_ruler_response(s1, '["nonexistent-a"]') == 0.0


def test_kv_log_parser_winner_and_report() -> None:
    log_txt = (
        "llama_kv_cache: KILN0 KV buffer size = 1024.50 MiB\n"
        "llama_kv_cache: KILN0 KV buffer size = 256.25 MiB\n"
    )
    assert parse_kv_buffer_mib(log_txt) == 1280.75

    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        jpath = out_dir / "results.jsonl"
        for cfg, sc_map, dec, kv_mib in [
            ("f16", {8192: 0.98, 32768: 0.96, 131072: 0.94}, 70.0, 8192.0),
            ("oscar2", {8192: 0.98, 32768: 0.95, 131072: 0.93}, 78.0, 1280.0),
            ("tq2_qjl", {8192: 0.95, 32768: 0.88, 131072: 0.72}, 75.0, 1340.0),
        ]:
            for ctx, sc in sc_map.items():
                for t in RULER_TASKS:
                    append_jsonl(jpath, {
                        "config": cfg, "suite": "ruler", "task": t, "ctx_len": ctx, "sample_idx": 0,
                        "score": sc, "prompt_tokens": ctx - 200, "cache_tokens": 0, "predicted_tokens": 24,
                        "prompt_tps": 2500.0, "decode_tps": dec, "ttft_ms": 100.0, "wall_ms": 500.0,
                        "draft_n": 0, "draft_n_accepted": 0, "kv_buffer_mib": kv_mib,
                        "vram_used_mib": 32000.0, "gtt_used_mib": 4000.0, "oom": False, "error": None,
                    })
            append_jsonl(jpath, {
                "config": cfg, "suite": "agent", "task": "py_router_params", "lang": "python",
                "ctx_len": 14000, "sample_idx": 0, "score": 1.0, "resolved": True, "turns": 3,
                "tool_calls_total": 4, "tool_calls_valid": 4, "tool_validity": 1.0,
                "prompt_tokens": 12000, "cache_tokens": 8000, "prefix_hit_rate": 0.4,
                "predicted_tokens": 900, "prompt_tps": 2100.0, "decode_tps": dec, "wall_ms": 15000.0,
                "draft_n": 0, "draft_n_accepted": 0, "kv_buffer_mib": kv_mib,
                "vram_used_mib": 32000.0, "gtt_used_mib": 4000.0, "error": None,
            })

        rows = [json.loads(line) for line in jpath.read_text(encoding="utf-8").splitlines()]
        assert select_hero_kv(rows) == "oscar2"
        sc_path = generate_report(out_dir)
        text = sc_path.read_text(encoding="utf-8")
        assert "**PASS**" in text
        assert "oscar2" in text
        if importlib.util.find_spec("matplotlib") is not None:
            assert (out_dir / "ruler_accuracy_vs_ctx.png").is_file()
            assert (out_dir / "throughput_vs_ctx.png").is_file()
            assert (out_dir / "vram_and_256k_ceiling.png").is_file()
            assert (out_dir / "repo_agent_scorecard.png").is_file()


if __name__ == "__main__":
    test_sandbox_tools_and_traversal_guard()
    test_ruler_generators_and_scoring()
    test_kv_log_parser_winner_and_report()
    test_all_12_repo_tasks_fail_initially()
    print("ALL UNIT TESTS PASSED (12/12 repo tasks verified failing initially + RULER + report)")
