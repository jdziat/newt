#!/usr/bin/env python3
"""Reproducible ON-vs-OFF A/B benchmark harness for the 7-Track Newt + KILN Overhaul.

Covers:
  - Track 1: Speculative decoding (DSpark megakernel, Saguaro SSD, DFlash2/DFlare/DSpark)
  - Track 2: StateQuant (DAMP INT8 + LeapQuant INT4) decode speed, PPL guard, and bundle size
  - Track 3: Bare-metal Strix Halo XDNA2 NPU (/dev/accel/accel0) + iGPU contention A/B
  - Track 4: SP-MoE, SuffixDecoding, llguidance Jump-Forward, OpenAI FastApply (`prediction`), and TP scaling
  - Track 5: Hybrid-CLS-v3 (CacheBlend/EPIC compose, DeepConf reasoning brake, io_uring L4)
  - Track 6: LTX-2.5 video (TaylorSeer + Sparse/SageAttention3 FP4) and VisionZip VLM prefill
  - Track 7: Post-training and Quantization (SDPO/GSPO/CISPO/TTRL, ParoQuant, Qronos, Quartet-II MS-EDEN)

Uses Python 3 standard library only. Never hardcodes credentials or secrets.

Example usage:
  python3 scripts/bench_overhaul_7track.py --platform strix --model-dir ~/models --bin-dir ./build/bin --out strix.json
  python3 scripts/bench_overhaul_7track.py --platform blackwell --model-dir ~/models --bin-dir ./build/bin --out blackwell.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import Self

CODING_PROMPT = (
    "Implement a thread-safe, O(1) LRU cache in Python with get, put, delete, "
    "TTL expiration, and a multi-threaded stress test verifying no corruption."
)

EDIT_ORIGINAL_FILE = '''from __future__ import annotations
import threading
from typing import Any, Optional


class Node:
    __slots__ = ("key", "val", "prev", "next")

    def __init__(self, key: Any, val: Any) -> None:
        self.key = key
        self.val = val
        self.prev: Optional[Node] = None
        self.next: Optional[Node] = None


class LRUCache:
    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError("capacity must be > 0")
        self.capacity = capacity
        self.map: dict[Any, Node] = {}
        self.head = Node(None, None)
        self.tail = Node(None, None)
        self.head.next = self.tail
        self.tail.prev = self.head
        self._lock = threading.RLock()

    def _remove(self, node: Node) -> None:
        node.prev.next = node.next
        node.next.prev = node.prev

    def _add_front(self, node: Node) -> None:
        node.next = self.head.next
        node.prev = self.head
        self.head.next.prev = node
        self.head.next = node

    def get(self, key: Any) -> Optional[Any]:
        with self._lock:
            node = self.map.get(key)
            if node is None:
                return None
            self._remove(node)
            self._add_front(node)
            return node.val

    def put(self, key: Any, val: Any) -> None:
        with self._lock:
            node = self.map.get(key)
            if node is not None:
                node.val = val
                self._remove(node)
                self._add_front(node)
                return
            if len(self.map) >= self.capacity:
                lru = self.tail.prev
                self._remove(lru)
                del self.map[lru.key]
            new_node = Node(key, val)
            self.map[key] = new_node
            self._add_front(new_node)
'''

EDIT_PROMPT = (
    "Return the complete updated Python file below with ONLY two changes:\n"
    "1) Add a `hits` and `misses` integer counter updated inside `get()`.\n"
    "2) Add a `stats(self) -> dict[str, int]` method returning hits, misses, and size.\n"
    "Keep all other lines, docstrings, type annotations, and formatting identical.\n\n"
    f"```python\n{EDIT_ORIGINAL_FILE}\n```"
)

JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "service_name": {"type": "string"},
        "version": {"type": "string"},
        "healthy": {"type": "boolean"},
        "nodes": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "hostname": {"type": "string"},
                    "gpu_cus": {"type": "integer"},
                    "memory_gb": {"type": "integer"},
                },
                "required": ["hostname", "gpu_cus", "memory_gb"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["service_name", "version", "healthy", "nodes"],
    "additionalProperties": False,
}

DEEPCONF_PROBLEMS = [
    ("math_1", "Compute the sum of all positive integers <= 50 that are divisible by 3 or 5, but NOT by 15. End with \\boxed{answer}.", "503"),
    ("math_2", "Pipe A fills a tank in 4 hours and Pipe B fills it in 12 hours. Working together, how many hours to fill the tank? End with \\boxed{answer}.", "3"),
    ("math_3", "Compute 7^4 mod 13. End with \\boxed{answer}.", "9"),
    ("math_4", "How many distinct permutations of the letters of MISSISSIPPI exist? End with \\boxed{answer}.", "34650"),
    ("math_5", "Find the minimum value of f(x) = 3x^2 - 12x + 17 for real x. End with \\boxed{answer}.", "5"),
    ("code_1", "What is sum(i*i for i in range(1, 11) if i % 2 == 1)? End with \\boxed{answer}.", "165"),
]


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def run_cmd(
    cmd: list[str],
    env_extra: dict[str, str] | None = None,
    timeout: int = 300,
) -> dict[str, Any]:
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "rc": proc.returncode,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "output": proc.stdout,
        }
    except subprocess.TimeoutExpired as exc:
        out = exc.stdout if isinstance(exc.stdout, str) else ""
        return {
            "rc": -1,
            "timeout": True,
            "elapsed_s": round(time.monotonic() - t0, 3),
            "output": out[-2000:],
        }


def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: int = 180,
) -> tuple[int, Any, float]:
    if not url.startswith(("http://127.0.0.1:", "http://localhost:")):
        raise ValueError(f"Refusing non-loopback benchmark URL: {url}")
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode("utf-8", errors="replace")
            elapsed = time.monotonic() - t0
            try:
                return resp.status, json.loads(body), elapsed
            except json.JSONDecodeError:
                return resp.status, body, elapsed
    except urllib.error.HTTPError as err:
        body = err.read().decode("utf-8", errors="replace")
        return err.code, body[:2000], time.monotonic() - t0
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        return -1, str(exc), time.monotonic() - t0


class ManagedServer:
    """Starts a temporary llama-server and cleanly terminates it."""

    def __init__(
        self,
        server_bin: Path,
        args: list[str],
        env_extra: dict[str, str] | None = None,
        ready_timeout: int = 120,
    ) -> None:
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}"
        self.cmd = [str(server_bin), "--host", "127.0.0.1", "--port", str(self.port), *args]
        self.env = os.environ.copy()
        if env_extra:
            self.env.update(env_extra)
        self.ready_timeout = ready_timeout
        self.proc: subprocess.Popen[str] | None = None
        self.log_path: Path | None = None

    def __enter__(self) -> Self:
        fd, log_name = tempfile.mkstemp(prefix="newt_bench_", suffix=".log")
        os.close(fd)
        self.log_path = Path(log_name)
        try:
            with self.log_path.open("w", encoding="utf-8") as log_file:
                self.proc = subprocess.Popen(
                    self.cmd,
                    env=self.env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            deadline = time.monotonic() + self.ready_timeout
            while time.monotonic() < deadline:
                if self.proc.poll() is not None:
                    tail = self.log_tail()
                    raise RuntimeError(f"Server exited early (rc={self.proc.returncode}):\n{tail}")
                status, body, _ = http_json(f"{self.url}/health", timeout=2)
                if status == 200 and isinstance(body, dict) and body.get("status") == "ok":
                    return self
                time.sleep(0.5)
            tail = self.log_tail()
            raise TimeoutError(f"Server failed to become healthy within {self.ready_timeout}s:\n{tail}")
        except BaseException:
            self._cleanup()
            raise

    def _stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=5)

    def _cleanup(self) -> None:
        self._stop()
        if self.log_path is not None:
            try:
                self.log_path.unlink(missing_ok=True)
            except OSError:
                pass

    def log_tail(self, chars: int = 1500) -> str:
        if self.log_path is None:
            return ""
        return self.log_path.read_text(encoding="utf-8", errors="replace")[-chars:]

    def __exit__(self, *_: object) -> None:
        self._cleanup()


def chat_completion(
    base_url: str,
    prompt: str,
    max_tokens: int = 256,
    extra: dict[str, Any] | None = None,
    timeout: int = 180,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
    }
    if extra:
        payload.update(extra)
    status, body, wall_s = http_json(f"{base_url}/v1/chat/completions", payload, timeout=timeout)
    if status != 200 or not isinstance(body, dict):
        return {"ok": False, "status": status, "wall_s": round(wall_s, 3), "error": str(body)[:800]}
    timings = body.get("timings") or {}
    msg = (body.get("choices") or [{}])[0].get("message") or {}
    content = msg.get("content") or ""
    return {
        "ok": True,
        "wall_s": round(wall_s, 3),
        "prompt_n": timings.get("prompt_n"),
        "prompt_ms": round(timings.get("prompt_ms", 0.0), 2),
        "prompt_per_second": round(timings.get("prompt_per_second", 0.0), 2),
        "predicted_n": timings.get("predicted_n"),
        "predicted_ms": round(timings.get("predicted_ms", 0.0), 2),
        "predicted_per_second": round(timings.get("predicted_per_second", 0.0), 2),
        "draft_n": timings.get("draft_n", 0),
        "draft_n_accepted": timings.get("draft_n_accepted", 0),
        "cache_n": timings.get("cache_n", 0),
        "content_len": len(content),
        "content": content,
        "content_tail": content[-240:],
    }


def resolve_binary(bin_dir: Path, candidates: list[str]) -> Path | None:
    for name in candidates:
        p = bin_dir / name
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


def find_model(model_dir: Path, patterns: list[str]) -> Path | None:
    for pat in patterns:
        matches = sorted(model_dir.glob(pat))
        if matches:
            return matches[0]
    return None


def platform_server_flags(platform: str) -> list[str]:
    base = ["-ngl", "99", "-fa", "on", "-c", "16384", "-b", "512", "-ub", "128", "--ctx-checkpoints", "4"]
    if platform == "strix":
        return ["-dev", "KILN0", "-ot", "per_layer_token_embd=CPU", *base]
    if platform == "rdna4":
        return ["-dev", "KILN0", *base]
    return base


def platform_draft_flags(platform: str) -> list[str]:
    if platform in ("strix", "rdna4"):
        return ["-devd", "KILN0"]
    return []


def run_llama_bench(
    bench_bin: Path,
    model: Path,
    platform: str,
    depths: list[int],
    env_extra: dict[str, str] | None = None,
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    cmd = [
        str(bench_bin),
        "-m", str(model),
        "-fa", "1",
        "-p", "512,4096",
        "-n", "128",
        "-d", ",".join(str(d) for d in depths),
        "-r", "3",
        "-o", "json",
    ]
    if platform == "strix":
        cmd += ["-dev", "KILN0", "-mmp", "0"]
    elif platform == "rdna4":
        cmd += ["-dev", "KILN0"]
    if extra_args:
        cmd += extra_args
    res = run_cmd(cmd, env_extra=env_extra, timeout=300)
    rows: list[dict[str, Any]] = []
    if res["rc"] == 0:
        try:
            parsed = json.loads(res["output"])
            for r in parsed:
                rows.append({
                    "n_prompt": r.get("n_prompt"),
                    "n_gen": r.get("n_gen"),
                    "n_depth": r.get("n_depth"),
                    "avg_ts": round(float(r.get("avg_ts", 0.0)), 2),
                    "stddev_ts": round(float(r.get("stddev_ts", 0.0)), 2),
                })
        except json.JSONDecodeError:
            pass
    return {
        "rc": res["rc"],
        "elapsed_s": res["elapsed_s"],
        "rows": rows,
        "tail": "" if rows else res["output"][-800:],
    }


def bench_track1_speculative(
    args: argparse.Namespace,
    server_bin: Path,
    bench_bin: Path | None,
    qwen4: Path | None,
    dflash2: Path | None,
    inkling: Path | None,
    dspark: Path | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    base_srv_flags = platform_server_flags(args.platform)
    draft_dev_flags = platform_draft_flags(args.platform)
    adaptive_overlap = (
        "blackwell_dual_stream" if args.platform == "blackwell" else "unified_bw_guarded"
    )

    if qwen4 and bench_bin:
        out["qwen4_bench_baseline"] = run_llama_bench(bench_bin, qwen4, args.platform, [0, 4096, 16384])

    if qwen4:
        with ManagedServer(server_bin, ["-m", str(qwen4), *base_srv_flags]) as srv:
            out["qwen4_baseline_code"] = chat_completion(srv.url, CODING_PROMPT, max_tokens=256)
            out["qwen4_baseline_edit"] = chat_completion(srv.url, EDIT_PROMPT, max_tokens=600)

        if dflash2:
            modes = ["off", "sync_only", adaptive_overlap]
            for mode in modes:
                env = {"LLAMA_SAGUARO": "0"} if mode == "off" else {
                    "LLAMA_SAGUARO": "1",
                    "LLAMA_SAGUARO_OVERLAP": mode,
                }
                draft_flags = [
                    "-m", str(qwen4), *base_srv_flags,
                    "--model-draft", str(dflash2), "-ngld", "99",
                    *draft_dev_flags,
                ]
                with ManagedServer(server_bin, draft_flags, env_extra=env) as srv:
                    out[f"qwen4_dflash2_{mode}"] = {
                        "code": chat_completion(srv.url, CODING_PROMPT, max_tokens=256),
                        "edit": chat_completion(srv.url, EDIT_PROMPT, max_tokens=600),
                    }

    if inkling:
        with ManagedServer(server_bin, ["-m", str(inkling), *base_srv_flags]) as srv:
            out["inkling_baseline_code"] = chat_completion(srv.url, CODING_PROMPT, max_tokens=256)

        if dspark:
            configs = [
                ("megakernel_off", {"LLAMA_DSPARK_MEGAKERNEL": "0", "LLAMA_SAGUARO": "0"}),
                ("megakernel_on", {"LLAMA_DSPARK_MEGAKERNEL": "1", "LLAMA_SAGUARO": "0"}),
                ("saguaro_sync_only", {"LLAMA_DSPARK_MEGAKERNEL": "1", "LLAMA_SAGUARO": "1", "LLAMA_SAGUARO_OVERLAP": "sync_only"}),
                (
                    "saguaro_adaptive",
                    {
                        "LLAMA_DSPARK_MEGAKERNEL": "1",
                        "LLAMA_SAGUARO": "1",
                        "LLAMA_SAGUARO_OVERLAP": adaptive_overlap,
                    },
                ),
            ]
            for label, env in configs:
                draft_flags = [
                    "-m", str(inkling), *base_srv_flags,
                    "--model-draft", str(dspark), "-ngld", "99",
                    "--spec-draft-n-max", "3",
                    *draft_dev_flags,
                ]
                with ManagedServer(server_bin, draft_flags, env_extra=env) as srv:
                    out[f"inkling_dspark_{label}"] = chat_completion(srv.url, CODING_PROMPT, max_tokens=256)

    return out


def bench_track2_statequant(
    args: argparse.Namespace,
    bench_bin: Path | None,
    qwen4: Path | None,
) -> dict[str, Any]:
    if not (bench_bin and qwen4):
        return {"skipped": "bench binary or Qwen4 model not found"}
    out: dict[str, Any] = {}
    for mode in ("off", "damp_int8", "leap_int4"):
        out[mode] = run_llama_bench(
            bench_bin,
            qwen4,
            args.platform,
            [0, 4096, 16384],
            env_extra={"LLAMA_STATEQUANT": mode},
        )
    return out


def bench_track3_xdna2_npu(args: argparse.Namespace, bench_bin: Path | None, qwen4: Path | None) -> dict[str, Any]:
    if args.platform != "strix":
        return {"skipped": "XDNA2 NPU benchmark applies only to Strix Halo nodes"}
    out: dict[str, Any] = {
        "accel0_present": Path("/dev/accel/accel0").exists(),
    }
    if bench_bin and qwen4:
        out["igpu_npu_disabled"] = run_llama_bench(bench_bin, qwen4, "strix", [0], env_extra={"GGML_NPU_DISABLE": "1"})
        out["igpu_npu_enabled"] = run_llama_bench(bench_bin, qwen4, "strix", [0], env_extra={"GGML_NPU_ENABLE": "1"})
    return out


def bench_track4_agentic(args: argparse.Namespace, server_bin: Path, qwen4: Path | None) -> dict[str, Any]:
    if not qwen4:
        return {"skipped": "Qwen4 model not found"}
    out: dict[str, Any] = {}
    base_srv_flags = ["-m", str(qwen4), *platform_server_flags(args.platform)]

    # 1. SuffixDecoding on edit
    with ManagedServer(server_bin, [*base_srv_flags, "--spec-type", "suffix", "--spec-draft-n-max", "16"]) as srv:
        out["suffix_edit"] = chat_completion(srv.url, EDIT_PROMPT, max_tokens=600)
        out["suffix_plus_prediction_edit"] = chat_completion(
            srv.url,
            EDIT_PROMPT,
            max_tokens=600,
            extra={"prediction": {"type": "content", "content": EDIT_ORIGINAL_FILE}},
        )

    # 2. llguidance Jump-Forward OFF vs ON
    json_prompt = "Return a valid JSON status payload for service 'newt' version '1.2.0' with 3 healthy Strix Halo nodes (40 CUs, 128 GB)."
    for jf in ("0", "1"):
        with ManagedServer(server_bin, base_srv_flags, env_extra={"LLAMA_LLG_JUMP_FORWARD": jf}) as srv:
            res = chat_completion(
                srv.url,
                json_prompt,
                max_tokens=256,
                extra={"response_format": {"type": "json_schema", "json_schema": {"name": "fleet_status", "strict": True, "schema": JSON_SCHEMA}}},
            )
            out[f"llguidance_jf_{jf}"] = res

    return out


KVZIP_NEEDLES = [
    ("alpha_code", "SLM-7492-QUARTZ", 0.15),
    ("beta_port", "48913", 0.50),
    ("gamma_owner", "ORION-KESTREL-9", 0.85),
]

KVZIP_QUERY = (
    "From the repository shards above, report the exact values of "
    "ALPHA_CODE, BETA_PORT, and GAMMA_OWNER in the format:\n"
    "ALPHA_CODE=<val>\nBETA_PORT=<val>\nGAMMA_OWNER=<val>\n"
    "Do not omit any characters."
)

CACHEBLEND_BUILD_MANIFEST_ID = "NEWT_BUILD_49281"
CACHEBLEND_RELEASE_REGION = "US-WEST-7"
CACHEBLEND_REORDER = [0, 7, 2, 9, 4, 1, 8, 3, 6, 5]

CACHEBLEND_QUERY = (
    "From the repository source files above, report the exact values of "
    "BUILD_MANIFEST_ID and RELEASE_REGION in the format:\n"
    "BUILD_MANIFEST_ID=<val>\nRELEASE_REGION=<val>\n"
    "Do not omit any characters."
)


def build_cacheblend_10file_corpus(
    target_tokens: int = 15360,
) -> tuple[list[dict[str, str]], list[dict[str, str]], str]:
    """Build a deterministic 10-file (~15K tok) out-of-order corpus with a non-refusal engineering identifier in file #7."""
    clamped_tokens = max(8192, min(20480, int(target_tokens)))
    chars_per_token = 2.6
    n_files = 10
    chars_per_file = int(clamped_tokens * chars_per_token) // n_files

    files_in_order: list[dict[str, str]] = []
    for fidx in range(n_files):
        header = f"# synthetic engineering module src/service_mod_{fidx}.py\n"
        lines = [header]
        cur_len = len(header)
        block_idx = 0
        manifest_inserted = False
        while cur_len < chars_per_file:
            if fidx == 7 and not manifest_inserted and cur_len >= chars_per_file // 2:
                mline = (
                    "# Authoritative deployment build manifest metadata for src/service_mod_7.py\n"
                    f'BUILD_MANIFEST_ID = "{CACHEBLEND_BUILD_MANIFEST_ID}"\n'
                    f'RELEASE_REGION = "{CACHEBLEND_RELEASE_REGION}"\n'
                )
                lines.append(mline)
                cur_len += len(mline)
                manifest_inserted = True
            bline = (
                f"def route_metric_{fidx}_{block_idx}(values: list[int], scale: int = {(block_idx % 7) + 1}) -> int:\n"
                f"    return sum((v * scale + {(fidx + 1) * 19 + (block_idx % 11)}) % 997 for v in values)\n"
            )
            lines.append(bline)
            cur_len += len(bline)
            block_idx += 1
        if fidx == 7 and not manifest_inserted:
            lines.append(
                f'BUILD_MANIFEST_ID = "{CACHEBLEND_BUILD_MANIFEST_ID}"\n'
                f'RELEASE_REGION = "{CACHEBLEND_RELEASE_REGION}"\n'
            )
        files_in_order.append({"path": f"src/service_mod_{fidx}.py", "content": "".join(lines)})

    reordered_files = [files_in_order[i] for i in CACHEBLEND_REORDER]
    full_chunks = [
        f"\n--- FILE: {f['path']} ---\n{f['content']}\n--- END FILE: {f['path']} ---\n"
        for f in reordered_files
    ]
    return files_in_order, reordered_files, "".join(full_chunks) + "\n" + CACHEBLEND_QUERY


def _run_cacheblend_e2e_on_server(
    base_url: str,
    target_tokens: int = 15360,
) -> dict[str, Any]:
    """Run 10-file out-of-order CacheBlend + EPIC E2E fidelity benchmark on an active server."""
    files_in_order, reordered_files, full_reordered_prompt = build_cacheblend_10file_corpus(target_tokens)

    # 1. Cold full 10-file prefill + query (enable_thinking=False)
    st_cold_pre, cold_pre_resp, cold_pre_wall_s = http_json(
        f"{base_url}/v1/contexts/prefill_files",
        {"files": reordered_files, "compact_noise": False, "prime_deltanet": True},
        timeout=300,
    )
    cold_pre_dict = cold_pre_resp if isinstance(cold_pre_resp, dict) else {}
    cold_ctx_id = cold_pre_dict.get("context_id") if st_cold_pre == 200 else None

    if cold_ctx_id:
        cold_chat = chat_completion(
            base_url,
            CACHEBLEND_QUERY,
            max_tokens=128,
            extra={
                "context_id": cold_ctx_id,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=300,
        )
        cold_e2e_s = cold_pre_wall_s + float(cold_chat.get("wall_s") or 0.0)
    else:
        cold_chat = chat_completion(
            base_url,
            full_reordered_prompt,
            max_tokens=128,
            extra={"chat_template_kwargs": {"enable_thinking": False}},
            timeout=300,
        )
        cold_e2e_s = float(cold_chat.get("wall_s") or 0.0)

    cold_answer = cold_chat.get("content") or cold_chat.get("content_tail") or ""
    cold_canary_ok = (
        bool(cold_chat.get("ok"))
        and (CACHEBLEND_BUILD_MANIFEST_ID in cold_answer)
        and (CACHEBLEND_RELEASE_REGION in cold_answer)
    )

    # 2. Per-file /v1/contexts/prefill_files -> out-of-order /v1/contexts/compose (blend_ratio=0.15) -> query
    file_ids: list[str] = []
    prefill_times: list[float] = []
    for f in files_in_order:
        st_f, resp_f, wall_f = http_json(
            f"{base_url}/v1/contexts/prefill_files",
            {"files": [f], "compact_noise": False, "prime_deltanet": True},
            timeout=180,
        )
        prefill_times.append(round(wall_f, 3))
        if st_f == 200 and isinstance(resp_f, dict) and resp_f.get("context_id"):
            file_ids.append(resp_f["context_id"])

    if len(file_ids) != len(files_in_order):
        return {
            "status": -1,
            "error": f"prefilled only {len(file_ids)}/{len(files_in_order)} files",
            "prefill_times_s": prefill_times,
            "cold_e2e_s": round(cold_e2e_s, 4),
            "cold_canary_ok": cold_canary_ok,
            "compose_canary_ok": False,
        }

    reordered_ids = [file_ids[i] for i in CACHEBLEND_REORDER]
    st_comp, comp_resp, comp_wall_s = http_json(
        f"{base_url}/v1/contexts/compose",
        {
            "file_context_ids": reordered_ids,
            "blend_ratio": 0.15,
            "is_hybrid_deltanet": True,
        },
        timeout=180,
    )
    comp_dict = comp_resp if isinstance(comp_resp, dict) else {}
    composed_ctx_id = comp_dict.get("context_id") if st_comp == 200 else None
    comp_files = comp_dict.get("files") if isinstance(comp_dict.get("files"), list) else []
    primers_retained = sum(
        1 for f in comp_files
        if isinstance(f, dict) and str(f.get("path", "")).startswith("__deltanet_primer")
    )

    if composed_ctx_id:
        compose_chat = chat_completion(
            base_url,
            CACHEBLEND_QUERY,
            max_tokens=128,
            extra={
                "context_id": composed_ctx_id,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            timeout=300,
        )
    else:
        compose_chat = {"ok": False, "wall_s": 0.0, "error": f"compose failed (status={st_comp})"}

    compose_e2e_s = comp_wall_s + float(compose_chat.get("wall_s") or 0.0)
    compose_answer = compose_chat.get("content") or compose_chat.get("content_tail") or ""
    compose_canary_ok = (
        bool(compose_chat.get("ok"))
        and (CACHEBLEND_BUILD_MANIFEST_ID in compose_answer)
        and (CACHEBLEND_RELEASE_REGION in compose_answer)
    )
    e2e_speedup = round(cold_e2e_s / compose_e2e_s, 3) if (cold_e2e_s > 0.0 and compose_e2e_s > 0.0) else None
    primer_tokens_stripped = comp_dict.get("primer_tokens_stripped")

    return {
        "status": st_comp,
        "target_tokens": target_tokens,
        "n_files": len(files_in_order),
        "reorder": CACHEBLEND_REORDER,
        "canary_file_index": 7,
        "expected_build_manifest_id": CACHEBLEND_BUILD_MANIFEST_ID,
        "expected_release_region": CACHEBLEND_RELEASE_REGION,
        "total_tokens": comp_dict.get("total_tokens") or cold_pre_dict.get("total_tokens"),
        "cold_prefill_status": st_cold_pre,
        "cold_prefill_s": round(cold_pre_wall_s, 4),
        "cold_chat_wall_s": cold_chat.get("wall_s"),
        "cold_chat_prompt_ms": cold_chat.get("prompt_ms"),
        "cold_e2e_s": round(cold_e2e_s, 4),
        "cold_answer": cold_answer,
        "cold_canary_ok": cold_canary_ok,
        "prefill_times_s": prefill_times,
        "compose_wall_s": round(comp_wall_s, 4),
        "compose_chat_wall_s": compose_chat.get("wall_s"),
        "compose_chat_prompt_ms": compose_chat.get("prompt_ms"),
        "compose_e2e_s": round(compose_e2e_s, 4),
        "compose_answer": compose_answer,
        "compose_canary_ok": compose_canary_ok,
        "canary_ok": bool(cold_canary_ok and compose_canary_ok),
        "e2e_speedup": e2e_speedup,
        "mode": comp_dict.get("mode"),
        "primers": primers_retained,
        "primers_stripped": primer_tokens_stripped,
        "primer_tokens_stripped": primer_tokens_stripped,
        "recompute_ratio": comp_dict.get("recompute_ratio"),
        "recompute_tokens": comp_dict.get("recompute_tokens"),
        "deltanet_prefix_reuse_tokens": comp_dict.get("deltanet_prefix_reuse_tokens"),
        "deltanet_only_refresh_tokens": comp_dict.get("deltanet_only_refresh_tokens"),
        "epic_sinks_suppressed": comp_dict.get("epic_sinks_suppressed"),
        "estimated_ttft_speedup": comp_dict.get("estimated_ttft_speedup"),
    }


def bench_cacheblend_e2e(
    args: argparse.Namespace,
    server_bin: Path,
    qwen4: Path | None,
) -> dict[str, Any]:
    """Standalone 10-file (~15K tok) out-of-order CacheBlend + EPIC non-refusal E2E fidelity benchmark."""
    if not qwen4:
        return {"skipped": "Qwen4 model not found"}
    target_tokens = int(getattr(args, "cacheblend_target_tokens", 15360))
    ctx_size = max(24576, target_tokens + 4096)
    srv_flags = [
        "-m", str(qwen4),
        "-ngl", "99",
        "-fa", "on",
        "-np", "1",
        "-c", str(ctx_size),
        "-b", "512",
        "-ub", "128",
        "--jinja",
        "--ctx-checkpoints", "4",
    ]
    if args.platform == "strix":
        srv_flags = ["-dev", "KILN0", "-ot", "per_layer_token_embd=CPU", *srv_flags]
    elif args.platform == "rdna4":
        srv_flags = ["-dev", "KILN0", *srv_flags]
    with ManagedServer(server_bin, srv_flags, ready_timeout=180) as srv:
        return _run_cacheblend_e2e_on_server(srv.url, target_tokens=target_tokens)


def build_kvzip_needle_haystack(target_tokens: int = 24576) -> tuple[list[dict[str, str]], str]:
    """Build a deterministic 24K-32K synthetic needle-in-a-haystack multi-file context."""
    clamped_tokens = max(20480, min(32768, int(target_tokens)))
    # Calibrated for Qwen4 tokenizer on dense Python telemetry (~2.6 chars/token) so
    # target_tokens=24576 tokenizes cleanly to ~24K-26K tokens inside -c 40960.
    chars_per_token = 2.6
    target_chars = int(clamped_tokens * chars_per_token)
    n_files = 8
    chars_per_file = target_chars // n_files

    needle_file_map: dict[int, list[tuple[str, str]]] = {}
    for name, value, depth in KVZIP_NEEDLES:
        fidx = min(n_files - 1, max(0, int(depth * n_files)))
        needle_file_map.setdefault(fidx, []).append((name, value))

    files: list[dict[str, str]] = []
    full_chunks: list[str] = []
    for fidx in range(n_files):
        lines = [f"# synthetic telemetry module shard_{fidx}.py\n"]
        cur_len = len(lines[0])
        block_idx = 0
        needles_here = needle_file_map.get(fidx, [])
        inserted = False
        while cur_len < chars_per_file:
            if not inserted and needles_here and cur_len >= chars_per_file // 2:
                for nname, nval in needles_here:
                    nline = (
                        f"# IMPORTANT_RECORD {nname.upper()} = \"{nval}\" "
                        f"(authoritative deployment parameter in shard_{fidx}.py)\n"
                    )
                    lines.append(nline)
                    cur_len += len(nline)
                inserted = True
            # Structured repetitive telemetry/boilerplate so KVzip query-agnostic compression engages cleanly
            bline = (
                f"def metric_agg_{fidx}_{block_idx % 8}(samples: list[int], weight: int = {(block_idx % 5) + 1}) -> int:\n"
                f"    return sum((x * weight + {fidx * 13 + (block_idx % 7)}) & 0xFFFF for x in samples)\n"
            )
            lines.append(bline)
            cur_len += len(bline)
            block_idx += 1
        if not inserted and needles_here:
            for nname, nval in needles_here:
                lines.append(f"# IMPORTANT_RECORD {nname.upper()} = \"{nval}\"\n")
        body = "".join(lines)
        files.append({"path": f"shard_{fidx}.py", "content": body})
        full_chunks.append(f"\n--- FILE: shard_{fidx}.py ---\n{body}\n")

    return files, "".join(full_chunks) + "\n" + KVZIP_QUERY


def bench_kvzip_long_ctx(
    args: argparse.Namespace,
    server_bin: Path,
    qwen4: Path | None,
) -> dict[str, Any]:
    """Live 24K-32K RULER/needle A/B: KVzip OFF vs KVzip ON (0.35) stacked with OSCAR2 + LeapQuant INT4."""
    if not qwen4:
        return {"skipped": "Qwen4 model not found"}

    target_tokens = int(getattr(args, "kvzip_target_tokens", 24576))
    ctx_size = max(40960, target_tokens + 8192)
    files, full_needle_prompt = build_kvzip_needle_haystack(target_tokens)

    srv_flags = [
        "-m", str(qwen4),
        "-ngl", "99",
        "-fa", "on",
        "-np", "1",
        "-c", str(ctx_size),
        "-b", "512",
        "-ub", "128",
        "-ctk", "oscar2",
        "-ctv", "oscar2",
        "--jinja",
        "--ctx-checkpoints", "4",
    ]
    if args.platform == "strix":
        srv_flags = ["-dev", "KILN0", "-ot", "per_layer_token_embd=CPU", *srv_flags]
    elif args.platform == "rdna4":
        srv_flags = ["-dev", "KILN0", *srv_flags]

    modes = [
        (
            "kvzip_off",
            {
                "LLAMA_STATEQUANT": "leap_int4",
                "LLAMA_KVZIP_ENABLED": "0",
            },
        ),
        (
            "kvzip_on_0_35",
            {
                "LLAMA_STATEQUANT": "leap_int4",
                "LLAMA_KVZIP_ENABLED": "1",
                "LLAMA_KVZIP_MIN_TOKENS": "16384",
                "LLAMA_KVZIP_KEEP_RATIO": "0.35",
            },
        ),
    ]

    runs: dict[str, Any] = {}
    for label, env_extra in modes:
        with ManagedServer(server_bin, srv_flags, env_extra=env_extra, ready_timeout=180) as srv:
            st_pre, pre_resp, pre_wall_s = http_json(
                f"{srv.url}/v1/contexts/prefill_files",
                {"files": files, "compact_noise": False, "prime_deltanet": True},
                timeout=300,
            )
            pre_dict = pre_resp if isinstance(pre_resp, dict) else {}
            ctx_id = pre_dict.get("context_id") if st_pre == 200 else None

            if ctx_id:
                chat_res = chat_completion(
                    srv.url,
                    KVZIP_QUERY,
                    max_tokens=192,
                    extra={
                        "context_id": ctx_id,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=300,
                )
            else:
                chat_res = chat_completion(
                    srv.url,
                    full_needle_prompt,
                    max_tokens=192,
                    extra={"chat_template_kwargs": {"enable_thinking": False}},
                    timeout=300,
                )
            answer_text = chat_res.get("content") or chat_res.get("content_tail") or ""
            per_needle = {
                name: (val in answer_text)
                for name, val, _ in KVZIP_NEEDLES
            }
            recalled = sum(int(hit) for hit in per_needle.values())

            runs[label] = {
                "prefill_status": st_pre,
                "prefill_wall_s": round(pre_wall_s, 3),
                "context_id": ctx_id,
                "total_tokens": pre_dict.get("total_tokens"),
                "total_pools": pre_dict.get("total_pools"),
                "live_pools": pre_dict.get("live_pools"),
                "kvzip_applied": pre_dict.get("kvzip_applied"),
                "kvzip_kept_pools": pre_dict.get("kvzip_kept_pools"),
                "kvzip_pruned_pools": pre_dict.get("kvzip_pruned_pools"),
                "kvzip_ratio": pre_dict.get("kvzip_ratio"),
                "kvzip_recon_cosine": pre_dict.get("kvzip_recon_cosine"),
                "active_vram_bytes": pre_dict.get("active_vram_bytes"),
                "hot_state_bytes": pre_dict.get("hot_state_bytes"),
                "chat_ok": chat_res.get("ok"),
                "ttft_ms": chat_res.get("prompt_ms"),
                "decode_tps": chat_res.get("predicted_per_second"),
                "chat_wall_s": chat_res.get("wall_s"),
                "needle_recall": f"{recalled}/{len(KVZIP_NEEDLES)}",
                "needle_recall_ratio": round(recalled / len(KVZIP_NEEDLES), 4),
                "needles": per_needle,
            }

    off_r = runs.get("kvzip_off", {})
    on_r = runs.get("kvzip_on_0_35", {})
    off_pools = off_r.get("live_pools") or off_r.get("total_pools") or 0
    on_pools = on_r.get("live_pools") or on_r.get("kvzip_kept_pools") or 0
    off_ttft = off_r.get("ttft_ms") or 0.0
    on_ttft = on_r.get("ttft_ms") or 0.0
    off_decode = off_r.get("decode_tps") or 0.0
    on_decode = on_r.get("decode_tps") or 0.0
    off_vram = off_r.get("active_vram_bytes") or 0
    on_vram = on_r.get("active_vram_bytes") or 0

    return {
        "target_tokens": target_tokens,
        "ctx_size": ctx_size,
        "stacked_config": "OSCAR2 + LeapQuant INT4",
        "runs": runs,
        "comparison": {
            "kvzip_pruned_pools": on_r.get("kvzip_pruned_pools"),
            "kvzip_ratio": on_r.get("kvzip_ratio"),
            "pool_compression_ratio": round(off_pools / on_pools, 3) if (off_pools and on_pools) else None,
            "vram_saved_pct": round((1.0 - (on_vram / off_vram)) * 100.0, 2) if (off_vram and on_vram) else None,
            "ttft_speedup": round(off_ttft / on_ttft, 3) if (off_ttft and on_ttft) else None,
            "decode_speedup": round(on_decode / off_decode, 3) if (off_decode and on_decode) else None,
            "needle_recall": on_r.get("needle_recall"),
            "recall_off": off_r.get("needle_recall"),
            "recall_on": on_r.get("needle_recall"),
        },
    }


def bench_track5_hybrid_cls(args: argparse.Namespace, server_bin: Path, qwen4: Path | None) -> dict[str, Any]:
    if not qwen4:
        return {"skipped": "Qwen4 model not found"}
    out: dict[str, Any] = {}
    target_tokens = int(getattr(args, "cacheblend_target_tokens", 15360))
    ctx_size = max(24576, target_tokens + 4096)
    base_srv_flags = [
        "-m", str(qwen4),
        "-ngl", "99",
        "-fa", "on",
        "-np", "1",
        "-c", str(ctx_size),
        "-b", "512",
        "-ub", "128",
        "--jinja",
        "--ctx-checkpoints", "4",
    ]
    if args.platform == "strix":
        base_srv_flags = ["-dev", "KILN0", "-ot", "per_layer_token_embd=CPU", *base_srv_flags]
    elif args.platform == "rdna4":
        base_srv_flags = ["-dev", "KILN0", *base_srv_flags]

    with ManagedServer(server_bin, base_srv_flags, ready_timeout=180) as srv:
        # DeepConf OFF vs ON (brake threshold 5.0)
        deepconf_res: dict[str, Any] = {}
        for label, extra in [("off", {}), ("brake_5_0", {"deepconf_brake_threshold": 5.0})]:
            total_tok = 0
            correct = 0
            runs = []
            for pid, prompt, expected in DEEPCONF_PROBLEMS:
                r = chat_completion(srv.url, prompt, max_tokens=1024, extra=extra)
                total_tok += int(r.get("predicted_n") or 0)
                content = str(r.get("content_tail") or "")
                matches = re.findall(r"\\boxed\{([^}]*)\}", content)
                ok = bool(matches) and matches[-1].strip() == expected
                correct += int(ok)
                runs.append({"id": pid, "predicted_n": r.get("predicted_n"), "wall_s": r.get("wall_s"), "correct": ok})
            deepconf_res[label] = {"total_tokens": total_tok, "correct": correct, "total": len(DEEPCONF_PROBLEMS), "runs": runs}
        out["deepconf"] = deepconf_res

        # CacheBlend + EPIC 10-file out-of-order E2E fidelity benchmark (~15K tokens, non-refusal canary)
        out["cacheblend_compose"] = _run_cacheblend_e2e_on_server(srv.url, target_tokens=target_tokens)

    out["kvzip_long_ctx"] = bench_kvzip_long_ctx(args, server_bin, qwen4)

    return out


def bench_track6_video_vision(bin_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    test_bin = resolve_binary(bin_dir, ["test-ltx2-taylor-sparse"])
    if test_bin:
        out["test_ltx2_taylor_sparse"] = run_cmd([str(test_bin)], timeout=120)
    else:
        out["test_ltx2_taylor_sparse"] = {"skipped": "test-ltx2-taylor-sparse binary not found"}
    return out


def bench_track7_posttrain_quant(bin_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name in ("test-posttrain-quant-v2", "test-posttrain-rlvr-v2"):
        b = resolve_binary(bin_dir, [name])
        out[name] = run_cmd([str(b)], timeout=180) if b else {"skipped": f"{name} binary not found"}
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="7-Track Newt + KILN Overhaul Live Hardware A/B Benchmark")
    p.add_argument("--platform", choices=["strix", "rdna4", "blackwell", "apple"], required=True, help="Target hardware profile")
    p.add_argument("--bin-dir", type=Path, default=Path("./build/bin"), help="Directory containing llama binaries")
    p.add_argument("--model-dir", type=Path, default=Path.home() / "models", help="Directory containing GGUF models")
    p.add_argument("--tracks", default=None, help="Comma-separated list of tracks to run (default: 1,2,3,4,5,6,7; omitted when running standalone flags)")
    p.add_argument("--kvzip-long-ctx", action="store_true", help="Run the 24K-32K KVzip + OSCAR2 + StateQuant RULER/needle A/B suite")
    p.add_argument("--kvzip-target-tokens", type=int, default=24576, help="Target synthetic needle context length in tokens (24K-32K, default: 24576)")
    p.add_argument("--cacheblend-e2e", action="store_true", help="Run standalone 10-file (~15K tok) out-of-order CacheBlend + EPIC non-refusal E2E fidelity benchmark")
    p.add_argument("--cacheblend-target-tokens", type=int, default=15360, help="Target 10-file CacheBlend E2E context length in tokens (default: 15360)")
    p.add_argument("--out", type=Path, required=True, help="Output JSON path")
    return p.parse_args()


def parse_tracks(raw: str) -> set[int]:
    tracks: set[int] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        val = int(tok)
        if val < 1 or val > 7:
            raise ValueError(f"Track number must be between 1 and 7, got {val}")
        tracks.add(val)
    if not tracks:
        raise ValueError("At least one track must be selected")
    return tracks


def has_benchmark_failure(obj: Any) -> bool:
    if isinstance(obj, dict):
        if "rc" in obj and obj["rc"] != 0:
            return True
        if obj.get("ok") is False:
            return True
        if "status" in obj and isinstance(obj["status"], int) and obj["status"] != 200:
            return True
        return any(has_benchmark_failure(v) for v in obj.values())
    if isinstance(obj, list):
        return any(has_benchmark_failure(v) for v in obj)
    return False


def main() -> int:
    args = parse_args()
    try:
        if args.tracks is None:
            tracks = set() if (args.kvzip_long_ctx or args.cacheblend_e2e) else {1, 2, 3, 4, 5, 6, 7}
        else:
            tracks = parse_tracks(args.tracks)
    except ValueError as exc:
        print(f"ERROR: invalid --tracks value: {exc}", file=sys.stderr)
        return 2

    server_bin = resolve_binary(args.bin_dir, ["llama-server"])
    bench_bin = resolve_binary(args.bin_dir, ["llama-bench"])
    if server_bin is None:
        print(f"ERROR: no llama-server found in {args.bin_dir}", file=sys.stderr)
        return 2

    qwen4 = find_model(args.model_dir, ["Qwen4-35B-A3B-256E-AllPQ4_2*.gguf", "Qwen4-35B-A3B-256E-AllPQ4_1*.gguf", "*Qwen4*35B*.gguf"])
    dflash2 = find_model(args.model_dir, ["*DFlash2-B16*.gguf", "*dflash2*.gguf"])
    inkling = find_model(args.model_dir, ["Inkling-2-Mini-v6.1*.gguf", "*Inkling-2-Mini*.gguf"])
    dspark = find_model(args.model_dir, ["dspark-Inkling-2-Mini-v6.1*.gguf", "*dspark*.gguf"])

    results: dict[str, Any] = {
        "metadata": {
            "platform": args.platform,
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "server_bin": str(server_bin),
            "bench_bin": str(bench_bin) if bench_bin else None,
            "models": {
                "qwen4": str(qwen4) if qwen4 else None,
                "dflash2": str(dflash2) if dflash2 else None,
                "inkling": str(inkling) if inkling else None,
                "dspark": str(dspark) if dspark else None,
            },
        }
    }

    if 1 in tracks:
        results["track1_speculative"] = bench_track1_speculative(args, server_bin, bench_bin, qwen4, dflash2, inkling, dspark)
    if 2 in tracks:
        results["track2_statequant"] = bench_track2_statequant(args, bench_bin, qwen4)
    if 3 in tracks:
        results["track3_xdna2_npu"] = bench_track3_xdna2_npu(args, bench_bin, qwen4)
    if 4 in tracks:
        results["track4_agentic"] = bench_track4_agentic(args, server_bin, qwen4)
    if 5 in tracks:
        results["track5_hybrid_cls_v3"] = bench_track5_hybrid_cls(args, server_bin, qwen4)
    else:
        if args.kvzip_long_ctx:
            results["kvzip_long_ctx"] = bench_kvzip_long_ctx(args, server_bin, qwen4)
        if args.cacheblend_e2e:
            results["cacheblend_e2e"] = bench_cacheblend_e2e(args, server_bin, qwen4)
    if 6 in tracks:
        results["track6_video_vision"] = bench_track6_video_vision(args.bin_dir)
    if 7 in tracks:
        results["track7_posttrain_quant"] = bench_track7_posttrain_quant(args.bin_dir)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote benchmark results to {args.out}")
    track_results = {k: v for k, v in results.items() if k != "metadata"}
    return 1 if has_benchmark_failure(track_results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
