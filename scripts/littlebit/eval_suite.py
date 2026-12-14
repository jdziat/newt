#!/usr/bin/env python3
"""Unified post-export LittleBit evaluation & acceptance gate suite.

Wraps the three release gates into a single command against a LittleBit GGUF:
  1. Parity gate:     native `llama-perplexity` under Track 1 A16 vs `GGML_CUDA_LITTLEBIT_MXINT=moe`
                      (verifies `|ppl_mxint - ppl_a16| <= max_mxint_delta`, default 0.001, plus optional
                      PyTorch reference PPL check).
  2. Speed gate:      `llama-bench` (`pp512`, `pp2048`, `tg128`) under A16 and `MXINT=moe`.
  3. Capability gate: `eval_coding_suite.py` (6 automated multi-turn Python coding tasks + structured
                      tool-call JSON validation) against a running `llama-server` (or auto-spawned).

Usage:
  python3 scripts/littlebit/eval_suite.py \
    --model student-lb.gguf \
    --bin-dir build/bin \
    --eval-text eval_wikitext.txt \
    --base-url http://127.0.0.1:8080 \
    --out-json eval_gate_report.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_coding_suite as ecs  # noqa: E402

_PPL_RE = re.compile(r"Final estimate:\s*PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.I)
_PPL_FALLBACK_RE = re.compile(r"PPL\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.I)


def parse_perplexity_output(text: str) -> Optional[float]:
    """Extract final perplexity from `llama-perplexity` stdout/stderr."""
    m = _PPL_RE.search(text)
    if m:
        return float(m.group(1))
    ms = _PPL_FALLBACK_RE.findall(text)
    return float(ms[-1]) if ms else None


def parse_bench_json(text: str) -> Dict[str, float]:
    """Parse `llama-bench -o json` output into `{pp512|pp2048|tg128: avg_ts}`."""
    text = text.strip()
    if not text:
        return {}
    # Find JSON array in stdout (skipping any backend init logs)
    start = text.find("[")
    if start < 0:
        return {}
    rows = json.loads(text[start:])
    out: Dict[str, float] = {}
    for row in rows:
        np_ = int(row.get("n_prompt", 0))
        ng_ = int(row.get("n_gen", 0))
        ts = float(row.get("avg_ts", 0.0))
        if np_ > 0 and ng_ == 0:
            out[f"pp{np_}"] = ts
        elif ng_ > 0 and np_ == 0:
            out[f"tg{ng_}"] = ts
    return out


def run_perplexity_gate(
    model: str,
    eval_text: str,
    bin_dir: str,
    *,
    ctx_size: int = 2048,
    chunks: int = 16,
    ngl: int = 999,
    max_mxint_delta: float = 0.001,
    ref_ppl: Optional[float] = None,
    max_ref_delta: float = 0.05,
    extra_args: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run `llama-perplexity` under A16 and `GGML_CUDA_LITTLEBIT_MXINT=moe` and compare."""
    ppl_bin = os.path.join(bin_dir, "llama-perplexity")
    base_cmd = [
        ppl_bin, "-m", model, "-f", eval_text,
        "-c", str(ctx_size), "--chunks", str(chunks), "-ngl", str(ngl),
    ]
    if extra_args:
        base_cmd.extend(extra_args)

    res: Dict[str, Any] = {"gate": "parity", "passed": True, "modes": {}}
    for mode, env_val in (("a16", ""), ("mxint_moe", "moe")):
        env = dict(os.environ)
        if env_val:
            env["GGML_CUDA_LITTLEBIT_MXINT"] = env_val
        else:
            env.pop("GGML_CUDA_LITTLEBIT_MXINT", None)
        proc = subprocess.run(base_cmd, env=env, capture_output=True, text=True, check=True)
        ppl = parse_perplexity_output(proc.stdout + "\n" + proc.stderr)
        if ppl is None:
            raise RuntimeError(f"eval_suite: could not parse PPL for mode={mode}")
        res["modes"][mode] = {"ppl": ppl}

    ppl_a16 = res["modes"]["a16"]["ppl"]
    ppl_mx = res["modes"]["mxint_moe"]["ppl"]
    delta_mx = abs(ppl_mx - ppl_a16)
    res["mxint_delta"] = delta_mx
    res["mxint_passed"] = delta_mx <= max_mxint_delta
    res["passed"] = res["passed"] and res["mxint_passed"]

    if ref_ppl is not None:
        delta_ref = abs(ppl_a16 - ref_ppl)
        res["ref_ppl"] = ref_ppl
        res["ref_delta"] = delta_ref
        res["ref_passed"] = delta_ref <= max_ref_delta
        res["passed"] = res["passed"] and res["ref_passed"]
    return res


def run_speed_gate(
    model: str,
    bin_dir: str,
    *,
    prompts: str = "512,2048",
    gens: str = "128",
    ngl: int = 999,
    repetitions: int = 3,
    min_tg_tps: float = 0.0,
) -> Dict[str, Any]:
    """Run `llama-bench -o json` under A16 and `GGML_CUDA_LITTLEBIT_MXINT=moe`."""
    bench_bin = os.path.join(bin_dir, "llama-bench")
    base_cmd = [
        bench_bin, "-m", model, "-p", prompts, "-n", gens,
        "-ngl", str(ngl), "-r", str(repetitions), "-o", "json",
    ]
    res: Dict[str, Any] = {"gate": "speed", "passed": True, "modes": {}}
    for mode, env_val in (("a16", ""), ("mxint_moe", "moe")):
        env = dict(os.environ)
        if env_val:
            env["GGML_CUDA_LITTLEBIT_MXINT"] = env_val
        else:
            env.pop("GGML_CUDA_LITTLEBIT_MXINT", None)
        proc = subprocess.run(base_cmd, env=env, capture_output=True, text=True, check=True)
        res["modes"][mode] = parse_bench_json(proc.stdout)

    if min_tg_tps > 0.0:
        tg_key = f"tg{gens.split(',')[0]}"
        best_tg = max(
            res["modes"].get("a16", {}).get(tg_key, 0.0),
            res["modes"].get("mxint_moe", {}).get(tg_key, 0.0),
        )
        res["passed"] = best_tg >= min_tg_tps
    return res


def run_capability_gate(
    base_url: str,
    *,
    max_turns: int = 3,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    no_think: bool = False,
    min_pass1: int = 0,
    min_passk: int = 0,
    min_tool_json: int = 0,
) -> Dict[str, Any]:
    """Run execution-based coding + tool-call JSON eval against an OpenAI-compatible server."""
    summary = ecs.evaluate_endpoint(
        base_url,
        max_turns=max_turns,
        max_tokens=max_tokens,
        temperature=temperature,
        no_think=no_think,
    )
    passed = (
        summary["pass1"] >= min_pass1
        and summary["pass_k"] >= min_passk
        and summary["tool_json_pass"] >= min_tool_json
    )
    return {"gate": "capability", "passed": passed, **summary}


def evaluate_gates(
    *,
    parity: Optional[Dict[str, Any]] = None,
    speed: Optional[Dict[str, Any]] = None,
    capability: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Aggregate executed gate results into a single acceptance verdict."""
    gates = {}
    all_passed = True
    for name, g in (("parity", parity), ("speed", speed), ("capability", capability)):
        if g is not None:
            gates[name] = g
            all_passed = all_passed and bool(g.get("passed", False))
    return {"passed": all_passed, "gates": gates}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="Exported LittleBit GGUF model path")
    ap.add_argument("--bin-dir", default="build/bin", help="Directory containing llama-perplexity and llama-bench")
    ap.add_argument("--eval-text", default="", help="Held-out text file for parity gate (skipped if omitted)")
    ap.add_argument("--ctx-size", type=int, default=2048)
    ap.add_argument("--chunks", type=int, default=16)
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--max-mxint-delta", type=float, default=0.001)
    ap.add_argument("--ref-ppl", type=float, default=None, help="Optional PyTorch packed reference PPL to cross-check")
    ap.add_argument("--max-ref-delta", type=float, default=0.05)
    ap.add_argument("--skip-speed", action="store_true", help="Skip llama-bench speed gate")
    ap.add_argument("--bench-prompts", default="512,2048")
    ap.add_argument("--bench-gens", default="128")
    ap.add_argument("--min-tg-tps", type=float, default=0.0)
    ap.add_argument("--base-url", default="", help="Running llama-server URL for coding/tool capability gate")
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--min-pass1", type=int, default=0)
    ap.add_argument("--min-passk", type=int, default=0)
    ap.add_argument("--min-tool-json", type=int, default=0)
    ap.add_argument("--out-json", default="eval_gate_report.json")
    a = ap.parse_args(argv)

    parity = None
    if a.eval_text:
        parity = run_perplexity_gate(
            a.model, a.eval_text, a.bin_dir,
            ctx_size=a.ctx_size, chunks=a.chunks, ngl=a.ngl,
            max_mxint_delta=a.max_mxint_delta, ref_ppl=a.ref_ppl, max_ref_delta=a.max_ref_delta,
        )
    speed = None
    if not a.skip_speed:
        speed = run_speed_gate(
            a.model, a.bin_dir,
            prompts=a.bench_prompts, gens=a.bench_gens, ngl=a.ngl, min_tg_tps=a.min_tg_tps,
        )
    capability = None
    if a.base_url:
        capability = run_capability_gate(
            a.base_url,
            max_turns=a.max_turns, max_tokens=a.max_tokens, temperature=a.temperature,
            no_think=a.no_think, min_pass1=a.min_pass1, min_passk=a.min_passk, min_tool_json=a.min_tool_json,
        )

    report = evaluate_gates(parity=parity, speed=speed, capability=capability)
    report["model"] = str(Path(a.model))
    with open(a.out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
