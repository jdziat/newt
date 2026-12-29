#!/usr/bin/env python3
"""Real-world long-context (RULER 8K-256K) & multi-turn repo-agent KV-cache benchmark for llama-server.

Evaluates compressed KV-cache modes (oscar2, tq2_qjl, tq3_qjl) against f16 control
and the full production Hero stack (winning KV + HKV_L4 + QSA_ADAPTIVE_TOPK + CLS-v2
+ DFlash2-B16 / lookahead) on a single GPU (KILN0) or any OpenAI-compatible
llama-server endpoint.

Usage:
    # Full managed matrix on Strix Halo (resumable via JSONL):
    python3 scripts/bench_kv_realworld.py run \
        --server-bin build/bin/llama-server \
        --model /path/to/Qwen4-35B-A3B-256E-AllPQ4_2-RLVR.gguf \
        --draft-model /path/to/Qwen4-35B-A3B-DFlash2-B16.gguf \
        --lookahead-file /path/to/Qwen4-35B-A3B-lookahead.slkp \
        --fast-cache-dir /path/to/fast-cache \
        --out-dir docs/benchmarks/qwen4-kv-realworld \
        --configs f16,oscar2,tq2_qjl,tq3_qjl,hero

    # Generate SCORECARD.md + PNG charts from existing results.jsonl:
    python3 scripts/bench_kv_realworld.py report --out-dir docs/benchmarks/qwen4-kv-realworld
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import random
import re
import signal
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    from bench_kv_tasks import RepoTask, build_repo_tasks, materialize_repo_task
except ImportError:
    from scripts.bench_kv_tasks import RepoTask, build_repo_tasks, materialize_repo_task

# ---------------------------------------------------------------------------
# Strict Promotion Gate Constants (vs f16 control)
# ---------------------------------------------------------------------------
GATE_MAX_RULER_DROP_PTS = 2.0        # <= 2.0 percentage points drop on RULER <= 128K avg
GATE_MAX_AGENT_TASK_DROP = 1         # <= 1 resolved task drop on 12-task Repo-Agent
GATE_MIN_TOOL_VALIDITY = 0.98        # >= 98% valid tool calls
GATE_MIN_KV_COMPRESSION = 3.0        # >= 3.0x KV buffer VRAM reduction vs f16
GATE_MIN_DECODE_RATIO_16K = 1.00     # >= 1.00x f16 decode tok/s at >= 32K context

DEFAULT_RULER_LENGTHS = [8192, 32768, 65536, 131072]
CEILING_CTX_LEN = 262144
RULER_TASKS = ["niah_mk", "var_track", "multihop_qa", "freq_words"]

# ---------------------------------------------------------------------------
# Procedural Non-Repetitive Technical Haystack Corpus
# ---------------------------------------------------------------------------
_TOPICS = [
    "kernel scheduling", "ring-buffer telemetry", "memory-mapped I/O", "checksum framing",
    "lock-free queues", "NUMA page migration", "RDMA verb batching", "shader register pressure",
    "cache-line alignment", "prefix-tree indexing", "raft log compaction", "adaptive batching",
    "quantized matmul tiling", "wavefront occupancy", "page-table TLB walks", "branch prediction",
    "socket backpressure", "checkpoint serialization", "watchdog heartbeats", "sparse routing",
]
_VERBS = [
    "observes", "stabilizes", "recomputes", "throttles", "partitions", "coalesces",
    "normalizes", "validates", "rebalances", "serializes", "prefetches", "audits",
]
_METRICS = [
    "p99 tail latency", "L2 cache hit ratio", "memory bandwidth utilization", "queue depth",
    "dispatch jitter", "DRAM row conflict rate", "descriptor ring headroom", "context switch rate",
]
_CITIES = [
    "Zurich", "Osaka", "Reykjavik", "Tallinn", "Graz", "Bergen", "Porto", "Sendai",
    "Dresden", "Aarhus", "Ljubljana", "Galway", "Nantes", "Uppsala", "Brno", "Kanazawa",
]
_PEOPLE = [
    "Elena Rostova", "Kenji Takahashi", "Soren Lindqvist", "Amara Okafor", "Mateo Alvarez",
    "Freja Lindholm", "Tariq Mansour", "Nadia Kowalski", "Liam MacLeod", "Yuki Sato",
    "Petra Novak", "Hector Morales", "Anika Verma", "Bram Peeters", "Chloe Laurent", "Dario Conti",
]
_PROJECTS = [
    "Helios", "Cinder", "Kestrel", "Vesper", "Trellis", "Cobalt", "Aegis", "Solstice",
    "Meridian", "Basalt", "Quarry", "Stratos", "Beacon", "Vortex", "Cairn", "Pylon",
]
_PROTOCOLS = [
    "ZETA-4", "QUORUM-9", "PULSE-7", "DELTA-3", "ORION-2", "SIGMA-8", "KRYPTON-5", "ARC-11",
    "PRISM-6", "VECTOR-12", "FLINT-1", "NOMAD-10", "AEON-14", "NEXUS-15", "VALVE-13", "SHARD-16",
]
_CODENAME_PREFIXES = [
    "amber", "basalt", "cedar", "delta", "ember", "flint", "grove", "haven",
    "ivory", "jasper", "kelp", "lumen", "maple", "nacre", "ochre", "pearl",
    "quartz", "ridge", "slate", "topaz", "umber", "veldt", "wren", "xenon",
]
_CODENAME_SUFFIXES = [
    "arch", "bolt", "coil", "disk", "edge", "flux", "grid", "hull",
    "isle", "jade", "knot", "link", "mesh", "node", "orb", "peak",
    "quay", "reef", "spar", "tier", "unit", "vale", "wave", "zone",
]


def _make_filler_paragraph(rng: random.Random, idx: int) -> str:
    t1, t2 = rng.sample(_TOPICS, 2)
    verb = rng.choice(_VERBS)
    metric = rng.choice(_METRICS)
    node_id = rng.randint(10, 999)
    ms = rng.randint(12, 980)
    bw = rng.randint(40, 480)
    return (
        f"[Log #{idx:05d} | node-{node_id}] Subsystem {t1} {verb} {t2} across active worker lanes; "
        f"measured {metric} at {ms}.{rng.randint(0, 9)} ms with sustained throughput {bw}.{rng.randint(0, 9)} GB/s. "
        f"Secondary verification confirmed zero descriptor stalls across epoch {rng.randint(1000, 9999)} "
        f"after applying hysteresis window {rng.randint(4, 64)} and parity seed 0x{rng.randint(0x1000, 0xFFFF):04x}."
    )


def _assemble_haystack(
    rng: random.Random,
    n_paragraphs: int,
    insertions: list[tuple[float, str]],
) -> str:
    """Build n_paragraphs of filler with needles injected at fractional depths [0.0..1.0]."""
    paras = [_make_filler_paragraph(rng, i) for i in range(n_paragraphs)]
    # Sort insertions from back to front so earlier indices don't shift
    positioned = []
    for frac, text in insertions:
        pos = max(0, min(len(paras), round(frac * len(paras))))
        positioned.append((pos, text))
    for pos, text in sorted(positioned, key=lambda x: x[0], reverse=True):
        paras.insert(pos, text)
    return "\n".join(paras)


@dataclass
class RulerSample:
    task: str
    ctx_len: int
    sample_idx: int
    system_prompt: str
    user_prompt: str
    expected: dict[str, Any]


def generate_ruler_sample(
    task: str,
    ctx_len: int,
    sample_idx: int,
    tokens_per_paragraph: float = 52.0,
) -> RulerSample:
    """Deterministically generate one RULER long-context stress prompt."""
    task_idx = RULER_TASKS.index(task)
    seed = (ctx_len * 1009) + (task_idx * 10007) + sample_idx
    rng = random.Random(seed)

    # Reserve ~640 tokens for framing, needles, chat template, and 192-token answer headroom.
    # For insertion-heavy tasks (freq_words has ~215 TAG_EVENT lines, ~14 tok each), subtract
    # insertion overhead so all 4 tasks hit the exact target context length without overflowing!
    extra_insertion_tokens = 0
    if task == "freq_words":
        extra_insertion_tokens = 3100
    elif task == "multihop_qa":
        extra_insertion_tokens = 380
    elif task == "var_track":
        extra_insertion_tokens = 240
    target_filler_tokens = max(512, ctx_len - 640 - extra_insertion_tokens)
    n_paragraphs = max(12, int(target_filler_tokens / max(tokens_per_paragraph, 16.0)))

    sys_prompt = (
        "You are a precise long-context information retrieval assistant. "
        "Follow the output format exactly with no extra commentary."
    )

    if task == "niah_mk":
        n_needles = 6
        depths = [0.05 + i * (0.90 / (n_needles - 1)) for i in range(n_needles)]
        tags = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT"]
        expected_map: dict[str, str] = {}
        insertions: list[tuple[float, str]] = []
        for depth, tag in zip(depths, tags):
            code = f"{rng.randint(100000, 999999)}"
            expected_map[tag] = code
            insertions.append((
                depth,
                f"=== CLASSIFIED RECORD === The secret verification code for vault {tag} is {code}. === END RECORD ===",
            ))
        body = _assemble_haystack(rng, n_paragraphs, insertions)
        user_prompt = (
            f"Below is a long operational log containing 6 classified vault verification codes.\n\n"
            f"{body}\n\n"
            f"Extract all 6 secret verification codes for vaults ALPHA, BRAVO, CHARLIE, DELTA, ECHO, and FOXTROT.\n"
            f"Respond ONLY with a single valid JSON object mapping each vault name to its 6-digit string code."
        )
        return RulerSample(task, ctx_len, sample_idx, sys_prompt, user_prompt, {"codes": expected_map})

    if task == "var_track":
        # 3 independent 5-hop variable assignment chains scattered uniformly across context
        n_chains = 3
        hops = 5
        values = rng.sample(range(10000, 99999), n_chains)
        target_chain_idx = rng.randrange(n_chains)
        target_value = values[target_chain_idx]
        all_names: list[str] = []
        used_names: set[str] = set()
        chains: list[list[str]] = []
        for c in range(n_chains):
            chain_vars: list[str] = []
            for h in range(hops):
                while True:
                    nm = f"v_{chr(97 + rng.randrange(26))}{chr(97 + rng.randrange(26))}_{rng.randint(10, 99)}"
                    if nm not in used_names:
                        used_names.add(nm)
                        chain_vars.append(nm)
                        all_names.append(nm)
                        break
            chains.append(chain_vars)

        # Interleave steps across depth [0.04 .. 0.96] strictly preserving hop order within each chain
        events: list[tuple[float, str]] = []
        total_steps = n_chains * hops
        slot = 0
        for h in range(hops):
            order = list(range(n_chains))
            rng.shuffle(order)
            for c in order:
                frac = 0.04 + (slot / max(1, total_steps - 1)) * 0.92
                slot += 1
                var_name = chains[c][h]
                if h == 0:
                    stmt = f"ASSIGNMENT: VAR {var_name} = {values[c]}."
                else:
                    stmt = f"ASSIGNMENT: VAR {var_name} = {chains[c][h - 1]}."
                events.append((frac, stmt))

        body = _assemble_haystack(rng, n_paragraphs, events)
        user_prompt = (
            f"Track all variable assignments in the following log. Every `ASSIGNMENT: VAR X = Y.` copies Y's value into X.\n\n"
            f"{body}\n\n"
            f"List EVERY variable name that holds the integer value {target_value}.\n"
            f"Respond ONLY with a JSON array of the exact variable name strings (e.g. [\"v_ab_12\", ...])."
        )
        return RulerSample(
            task, ctx_len, sample_idx, sys_prompt, user_prompt,
            {"target_value": target_value, "vars": sorted(chains[target_chain_idx])},
        )

    if task == "multihop_qa":
        # 1 target 3-hop chain + 6 distractor chains scattered across context
        k_chains = 7
        projs = rng.sample(_PROJECTS, k_chains)
        peop = rng.sample(_PEOPLE, k_chains)
        cities = rng.sample(_CITIES, k_chains)
        protos = rng.sample(_PROTOCOLS, k_chains)
        target_i = rng.randrange(k_chains)

        insertions = []
        for idx_c in range(k_chains):
            # Target chain spans distant regions (~12%, ~50%, ~88%)
            if idx_c == target_i:
                d1, d2, d3 = 0.12 + rng.uniform(-0.04, 0.04), 0.50 + rng.uniform(-0.05, 0.05), 0.88 + rng.uniform(-0.04, 0.04)
            else:
                d1, d2, d3 = rng.uniform(0.03, 0.97), rng.uniform(0.03, 0.97), rng.uniform(0.03, 0.97)
            insertions.append((d1, f"FACT: Project {projs[idx_c]} is directed by {peop[idx_c]}."))
            insertions.append((d2, f"FACT: {peop[idx_c]} is stationed at the research hub in {cities[idx_c]}."))
            insertions.append((d3, f"FACT: The research hub in {cities[idx_c]} mandates communications protocol {protos[idx_c]}."))

        body = _assemble_haystack(rng, n_paragraphs, insertions)
        user_prompt = (
            f"Read the operational logs and embedded FACT entries carefully.\n\n"
            f"{body}\n\n"
            f"Question: Which communications protocol is mandated by the research hub where the director of Project {projs[target_i]} is stationed?\n"
            f"Respond ONLY with the exact protocol identifier (e.g. ZETA-4)."
        )
        return RulerSample(
            task, ctx_len, sample_idx, sys_prompt, user_prompt,
            {"protocol": protos[target_i], "project": projs[target_i]},
        )

    if task == "freq_words":
        # Generate unique codenames; 3 targets occur 11x, 9x, 7x uniformly across all depths;
        # distractors occur 1x-2x so recency-only or heavy-hitter eviction fails!
        pool = [f"{p}-{s}" for p in _CODENAME_PREFIXES for s in _CODENAME_SUFFIXES]
        rng.shuffle(pool)
        targets = pool[:3]
        distractors = pool[3:143]

        insertions = []
        counts = [11, 9, 7]
        for word, cnt in zip(targets, counts):
            for k in range(cnt):
                frac = (k + 0.5) / cnt + rng.uniform(-0.02, 0.02)
                frac = max(0.01, min(0.99, frac))
                insertions.append((frac, f"TAG_EVENT: codename={word} status=ok"))
        for dw in distractors:
            c_d = rng.choice([1, 1, 2])
            for _ in range(c_d):
                insertions.append((rng.uniform(0.01, 0.99), f"TAG_EVENT: codename={dw} status=ok"))

        body = _assemble_haystack(rng, n_paragraphs, insertions)
        user_prompt = (
            f"Count all `TAG_EVENT: codename=<name>` entries across the entire log below.\n\n"
            f"{body}\n\n"
            f"Identify the 3 MOST FREQUENT codenames across the entire log.\n"
            f"Respond ONLY with a JSON array of the 3 codename strings (e.g. [\"amber-bolt\", \"cedar-node\", \"flint-grid\"])."
        )
        return RulerSample(
            task, ctx_len, sample_idx, sys_prompt, user_prompt,
            {"top3": sorted(targets)},
        )

    raise ValueError(f"Unknown RULER task: {task}")


def _strip_thinking(text: str) -> str:
    """Remove any <think>...</think> blocks if present."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    return cleaned.strip()


def score_ruler_response(sample: RulerSample, response_text: str) -> float:
    """Deterministic [0.0, 1.0] score for each RULER task."""
    text = _strip_thinking(response_text)

    if sample.task == "niah_mk":
        expected: dict[str, str] = sample.expected["codes"]
        # Try JSON parse first; fall back to exact tag+code regex match
        parsed: dict[str, str] = {}
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                if isinstance(obj, dict):
                    parsed = {str(k).upper(): str(v).strip() for k, v in obj.items()}
            except json.JSONDecodeError:
                pass
        hits = 0
        for tag, code in expected.items():
            if parsed.get(tag) == code or re.search(rf"\b{re.escape(tag)}\b[^\n\r0-9]{{0,24}}{re.escape(code)}\b", text, flags=re.IGNORECASE):
                hits += 1
        return hits / len(expected)

    if sample.task == "var_track":
        expected_vars = set(sample.expected["vars"])
        found_vars = set(re.findall(r"\bv_[a-z]{2}_\d{2}\b", text))
        if not expected_vars:
            return 0.0
        # F1-style or exact precision*recall guard so dumping every variable in log doesn't cheat!
        tp = len(expected_vars & found_vars)
        fp = len(found_vars - expected_vars)
        if tp == 0:
            return 0.0
        prec = tp / (tp + fp)
        rec = tp / len(expected_vars)
        return (2.0 * prec * rec) / (prec + rec)

    if sample.task == "multihop_qa":
        proto = sample.expected["protocol"]
        return 1.0 if re.search(rf"\b{re.escape(proto)}\b", text) else 0.0

    if sample.task == "freq_words":
        expected_top3 = set(sample.expected["top3"])
        found: list[str] = []
        m = re.search(r"\[.*?\]", text, flags=re.DOTALL)
        if m:
            try:
                arr = json.loads(m.group(0))
                if isinstance(arr, list):
                    found = [str(x).strip().lower() for x in arr[:3]]
            except json.JSONDecodeError:
                pass
        if not found:
            found = [x.lower() for x in re.findall(r"\b[a-z]+-[a-z]+\b", text)][:3]
        return len(expected_top3 & set(found)) / 3.0

    raise ValueError(f"Unknown RULER task: {sample.task}")


# ---------------------------------------------------------------------------
# HTTP Client & Hardware Telemetry Helpers
# ---------------------------------------------------------------------------
def http_json(
    url: str,
    payload: dict[str, Any] | None = None,
    timeout: float = 600.0,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {"raw_error": raw[:500]}
        return e.code, body


def read_amd_gpu_mem_mib() -> tuple[float | None, float | None]:
    """Read AMD Strix Halo DRM VRAM and GTT usage in MiB (returns (None, None) if unavailable)."""
    vram_paths = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used"))
    gtt_paths = sorted(glob.glob("/sys/class/drm/card*/device/mem_info_gtt_used"))
    vram_mib = None
    gtt_mib = None
    for p in vram_paths:
        with contextlib.suppress(OSError, ValueError):
            val = int(Path(p).read_text(encoding="utf-8").strip())
            if vram_mib is None or val > vram_mib * 1024 * 1024:
                vram_mib = val / (1024.0 * 1024.0)
    for p in gtt_paths:
        with contextlib.suppress(OSError, ValueError):
            val = int(Path(p).read_text(encoding="utf-8").strip())
            if gtt_mib is None or val > gtt_mib * 1024 * 1024:
                gtt_mib = val / (1024.0 * 1024.0)
    return vram_mib, gtt_mib


def parse_kv_buffer_mib(log_text: str) -> float | None:
    """Sum all KV buffer size lines reported by llama-server on startup."""
    matches = re.findall(r"KV buffer size\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*MiB", log_text)
    if not matches:
        return None
    return sum(float(x) for x in matches)


def calibrate_tokens_per_paragraph(base_url: str) -> float:
    """Measure exact Qwen4 tokens per filler paragraph via POST /tokenize."""
    rng = random.Random(777)
    sample_text = "\n".join(_make_filler_paragraph(rng, i) for i in range(20))
    with contextlib.suppress(urllib.error.URLError, OSError, json.JSONDecodeError, ValueError):
        status, data = http_json(f"{base_url}/tokenize", {"content": sample_text, "parse_special": False}, timeout=30.0)
        if status == 200 and isinstance(data.get("tokens"), list) and len(data["tokens"]) > 0:
            return len(data["tokens"]) / 20.0
    return len(sample_text) / (20.0 * 3.8)


# ---------------------------------------------------------------------------
# Managed Server Lifecycle
# ---------------------------------------------------------------------------
@dataclass
class KVConfigSpec:
    name: str
    ctk: str
    ctv: str
    hkv_l4: bool = False
    qsa_adaptive: bool = False
    cls_v2: bool = False
    spec_mode: str = "none"  # "none" | "dflash2" | "lookahead"


class ManagedServer:
    def __init__(
        self,
        server_bin: str,
        model: str,
        port: int,
        device: str,
        ctx_size: int,
        cfg: KVConfigSpec,
        log_path: Path,
        draft_model: str | None = None,
        lookahead_file: str | None = None,
        fast_cache_dir: str | None = None,
    ) -> None:
        self.server_bin = server_bin
        self.model = model
        self.port = port
        self.device = device
        self.ctx_size = ctx_size
        self.cfg = cfg
        self.log_path = log_path
        self.draft_model = draft_model
        self.lookahead_file = lookahead_file
        self.fast_cache_dir = fast_cache_dir
        self.proc: subprocess.Popen | None = None
        self._log_file: Any = None
        self.kv_buffer_mib: float | None = None
        self.startup_error: str | None = None

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def build_cmd_and_env(self) -> tuple[list[str], dict[str, str]]:
        cmd = [
            self.server_bin,
            "-m", self.model,
            "-dev", self.device,
            "-ngl", "99",
            "-fa", "on",
            "-ctk", self.cfg.ctk,
            "-ctv", self.cfg.ctv,
            "-c", str(self.ctx_size),
            "-b", "2048",
            "-ub", "2048",
            "-np", "1",
            "--jinja",
            "--host", "127.0.0.1",
            "--port", str(self.port),
            "--metrics",
            "-lv", "4",
        ]
        if self.fast_cache_dir:
            cmd.extend(["--fast-cache-dir", self.fast_cache_dir])
        if self.cfg.spec_mode == "dflash2" and self.draft_model:
            cmd.extend(["--spec-type", "draft-dflash2", "-md", self.draft_model])
        elif self.cfg.spec_mode == "lookahead" and self.lookahead_file:
            cmd.extend(["--spec-type", "ngram-cache", "-lcs", self.lookahead_file])

        env = os.environ.copy()
        env["LLAMA_HKV_L4"] = "1" if self.cfg.hkv_l4 else "0"
        if self.cfg.qsa_adaptive:
            env["LLAMA_QSA_ADAPTIVE_TOPK"] = "1"
        else:
            env.pop("LLAMA_QSA_ADAPTIVE_TOPK", None)
        return cmd, env

    def start(self, startup_timeout: float = 180.0) -> bool:
        cmd, env = self.build_cmd_and_env()
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log_file = self.log_path.open("w", encoding="utf-8")
        self.proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=self._log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + startup_timeout
        while time.time() < deadline:
            if self.proc.poll() is not None:
                self._log_file.flush()
                log_txt = self.log_path.read_text(encoding="utf-8", errors="replace")
                self.startup_error = f"Server exited with code {self.proc.returncode}: {log_txt[-600:]}"
                return False
            with contextlib.suppress(urllib.error.URLError, OSError, json.JSONDecodeError, ValueError):
                status, data = http_json(f"{self.base_url}/health", timeout=2.0)
                if status == 200 and data.get("status") == "ok":
                    self._log_file.flush()
                    log_txt = self.log_path.read_text(encoding="utf-8", errors="replace")
                    self.kv_buffer_mib = parse_kv_buffer_mib(log_txt)
                    return True
            time.sleep(1.0)
        self.startup_error = f"Server health timeout after {startup_timeout}s"
        self.stop()
        return False

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                os.killpg(os.getpgid(self.proc.pid), signal.SIGTERM)
                self.proc.wait(timeout=15.0)
            except (OSError, subprocess.SubprocessError):
                with contextlib.suppress(OSError, subprocess.SubprocessError):
                    os.killpg(os.getpgid(self.proc.pid), signal.SIGKILL)
                    self.proc.wait(timeout=5.0)
        if hasattr(self, "_log_file") and self._log_file:
            with contextlib.suppress(OSError):
                self._log_file.close()
        self.proc = None


# ---------------------------------------------------------------------------
# Sandboxed Repo-Agent Tool Execution
# ---------------------------------------------------------------------------
AGENT_TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the repository relative to the project root.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full contents of a repository file by relative path.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative path from repo root"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "grep_search",
            "description": "Search for a regex or literal pattern across all repository files.",
            "parameters": {
                "type": "object",
                "properties": {"pattern": {"type": "string", "description": "Pattern to search for"}},
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique substring in a repository file, or overwrite the file if old_text is empty.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path to edit"},
                    "old_text": {"type": "string", "description": "Exact existing text to replace (empty string overwrites whole file)"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute the repository's deterministic test suite and return exit code + output.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
]


def _safe_repo_path(root: Path, rel_path: str) -> Path:
    resolved = (root / rel_path).resolve()
    root_resolved = root.resolve()
    resolved.relative_to(root_resolved)  # raises ValueError on traversal escape
    return resolved


def execute_agent_tool(
    root: Path,
    task: RepoTask,
    name: str,
    args: dict[str, Any],
) -> tuple[str, tuple[str, str] | None]:
    """Execute one sandboxed tool call. Returns (tool_output, optional (edited_path, new_content))."""
    if name == "list_files":
        rels = sorted(
            str(p.relative_to(root))
            for p in root.rglob("*")
            if p.is_file() and ".git" not in p.parts
        )
        return "\n".join(rels), None

    if name == "read_file":
        rel = str(args.get("path", ""))
        try:
            p = _safe_repo_path(root, rel)
            if not p.is_file():
                return f"ERROR: file not found: {rel}", None
            return p.read_text(encoding="utf-8", errors="replace"), None
        except (OSError, ValueError) as e:
            return f"ERROR: {e}", None

    if name == "grep_search":
        pat = str(args.get("pattern", ""))
        hits = []
        try:
            rx = re.compile(pat)
        except re.error:
            rx = re.compile(re.escape(pat))
        for p in sorted(root.rglob("*")):
            if not p.is_file() or ".git" in p.parts:
                continue
            rel = str(p.relative_to(root))
            for lineno, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                if rx.search(line):
                    hits.append(f"{rel}:{lineno}: {line}")
                    if len(hits) >= 80:
                        return "\n".join(hits) + "\n...(truncated)", None
        return "\n".join(hits) if hits else "NO_MATCHES", None

    if name == "edit_file":
        rel = str(args.get("path", ""))
        old_text = str(args.get("old_text", ""))
        new_text = str(args.get("new_text", ""))
        try:
            p = _safe_repo_path(root, rel)
            if old_text == "":
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(new_text, encoding="utf-8")
                return f"OK: overwrote {rel} ({len(new_text)} bytes)", (rel, new_text)
            if not p.is_file():
                return f"ERROR: file not found: {rel}", None
            cur = p.read_text(encoding="utf-8")
            count = cur.count(old_text)
            if count == 0:
                return f"ERROR: old_text not found in {rel}", None
            if count > 1:
                return f"ERROR: old_text matched {count} times in {rel}; provide more context", None
            updated = cur.replace(old_text, new_text, 1)
            p.write_text(updated, encoding="utf-8")
            return f"OK: updated {rel}", (rel, updated)
        except (OSError, ValueError) as e:
            return f"ERROR: {e}", None

    if name == "run_tests":
        try:
            proc = subprocess.run(
                task.test_cmd,
                cwd=root,
                capture_output=True,
                text=True,
                timeout=45,
                check=False,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            if len(out) > 4000:
                out = out[:2000] + "\n...\n" + out[-1800:]
            return f"EXIT_CODE={proc.returncode}\n{out}", None
        except subprocess.TimeoutExpired:
            return "EXIT_CODE=124\nERROR: test suite timed out after 45s (possible infinite loop)", None

    return f"ERROR: unknown tool {name}", None


def run_repo_agent_task(
    base_url: str,
    task: RepoTask,
    cfg: KVConfigSpec,
    max_turns: int = 10,
    max_tokens: int = 4096,
    kv_buffer_mib: float | None = None,
) -> dict[str, Any]:
    """Run one multi-turn sandboxed repo-agent task against llama-server."""
    root, tmp = materialize_repo_task(task)
    cls_ctx_id: str | None = None
    cls_prefill_ms = 0.0
    cls_diff_ms_total = 0.0
    cls_diff_calls = 0
    cls_tombstoned_pools = 0

    try:
        # Optional CLS-v2 context prefill on Hero stack
        if cfg.cls_v2:
            t0 = time.perf_counter()
            files_payload = [{"path": k, "content": v} for k, v in sorted(task.files.items())]
            st, data = http_json(
                f"{base_url}/v1/contexts/prefill_files",
                {"files": files_payload, "compact_noise": False, "prime_deltanet": True},
                timeout=120.0,
            )
            cls_prefill_ms = (time.perf_counter() - t0) * 1000.0
            if st == 200 and data.get("context_id"):
                cls_ctx_id = str(data["context_id"])

        # Seed initial prompt with full architecture doc + file tree so KV starts realistic (6K-12K tok)
        file_list = "\n".join(f"- {p}" for p in sorted(task.files.keys()))
        arch_doc = task.files.get("docs/ARCHITECTURE.md", "")
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are an expert systems software engineer fixing bugs in a local repository. "
                    "Use the provided tools (`read_file`, `grep_search`, `edit_file`, `run_tests`) to inspect code, "
                    "apply exact fixes, and verify all tests pass. Stop as soon as `run_tests` exits with EXIT_CODE=0."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Task: {task.title}\n\n{task.prompt}\n\n"
                    f"Repository files:\n{file_list}\n\n"
                    f"Architecture & Incident Notes (`docs/ARCHITECTURE.md`):\n{arch_doc}"
                ),
            },
        ]

        turns = 0
        tool_calls_total = 0
        tool_calls_valid = 0
        prompt_tokens_total = 0
        cache_tokens_total = 0
        predicted_tokens_total = 0
        prompt_ms_total = 0.0
        predicted_ms_total = 0.0
        draft_n_total = 0
        draft_acc_total = 0
        peak_ctx_tokens = 0
        error_msg: str | None = None
        wall_t0 = time.perf_counter()

        for turn in range(1, max_turns + 1):
            turns = turn
            payload: dict[str, Any] = {
                "model": "qwen4",
                "messages": messages,
                "tools": AGENT_TOOLS_SCHEMA,
                "tool_choice": "auto",
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": True},
            }
            status, resp = http_json(f"{base_url}/v1/chat/completions", payload, timeout=600.0)
            if status != 200:
                error_msg = f"HTTP {status}: {str(resp)[:300]}"
                break

            timings = resp.get("timings") or {}
            p_n = int(timings.get("prompt_n") or 0)
            c_n = int(timings.get("cache_n") or 0)
            g_n = int(timings.get("predicted_n") or 0)
            prompt_tokens_total += p_n
            cache_tokens_total += c_n
            predicted_tokens_total += g_n
            prompt_ms_total += float(timings.get("prompt_ms") or 0.0)
            predicted_ms_total += float(timings.get("predicted_ms") or 0.0)
            draft_n_total += int(timings.get("draft_n") or 0)
            draft_acc_total += int(timings.get("draft_n_accepted") or 0)
            peak_ctx_tokens = max(peak_ctx_tokens, p_n + c_n + g_n)

            choices = resp.get("choices") or []
            if not choices:
                error_msg = "Empty choices"
                break
            msg = choices[0].get("message") or {}
            assistant_entry: dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
            tcs = msg.get("tool_calls") or []
            if tcs:
                assistant_entry["tool_calls"] = tcs
            messages.append(assistant_entry)

            if not tcs:
                break

            tests_passed_this_turn = False
            for tc in tcs:
                tool_calls_total += 1
                tc_id = tc.get("id") or f"call_{turn}_{tool_calls_total}"
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                    if not isinstance(parsed_args, dict):
                        raise TypeError("arguments must be JSON object")
                    valid_name = fn_name in {"list_files", "read_file", "grep_search", "edit_file", "run_tests"}
                    if valid_name:
                        tool_calls_valid += 1
                    tool_out, edited = execute_agent_tool(root, task, fn_name, parsed_args)
                    if fn_name == "run_tests" and tool_out.startswith("EXIT_CODE=0"):
                        tests_passed_this_turn = True
                    if edited and cfg.cls_v2 and cls_ctx_id:
                        t_d = time.perf_counter()
                        d_st, d_res = http_json(
                            f"{base_url}/v1/contexts/update_diff",
                            {"parent_context_id": cls_ctx_id, "files": [{"path": edited[0], "content": edited[1]}]},
                            timeout=60.0,
                        )
                        cls_diff_ms_total += (time.perf_counter() - t_d) * 1000.0
                        cls_diff_calls += 1
                        if d_st == 200 and d_res.get("context_id"):
                            cls_ctx_id = str(d_res["context_id"])
                            cls_tombstoned_pools = max(cls_tombstoned_pools, int(d_res.get("tombstoned_pools") or 0))
                except (json.JSONDecodeError, TypeError, ValueError, OSError, urllib.error.URLError, subprocess.SubprocessError) as e:
                    tool_out = f"ERROR: invalid tool arguments: {e}"
                messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_out})

            if tests_passed_this_turn:
                break

        # Independent ground-truth grading (cannot be spoofed!)
        try:
            grade_proc = subprocess.run(task.test_cmd, cwd=root, capture_output=True, text=True, timeout=45, check=False)
            resolved = grade_proc.returncode == 0
        except subprocess.TimeoutExpired:
            resolved = False
            error_msg = error_msg or "grading_timeout"
        wall_ms = (time.perf_counter() - wall_t0) * 1000.0
        vram_mib, gtt_mib = read_amd_gpu_mem_mib()

        denom_ctx = prompt_tokens_total + cache_tokens_total
        prefix_hit = (cache_tokens_total / denom_ctx) if denom_ctx > 0 else 0.0
        decode_tps = (predicted_tokens_total / (predicted_ms_total / 1000.0)) if predicted_ms_total > 0 else 0.0
        prompt_tps = (prompt_tokens_total / (prompt_ms_total / 1000.0)) if prompt_ms_total > 0 else 0.0
        tool_validity = (tool_calls_valid / tool_calls_total) if tool_calls_total > 0 else 1.0

        return {
            "config": cfg.name,
            "suite": "agent",
            "task": task.task_id,
            "lang": task.lang,
            "ctx_len": peak_ctx_tokens,
            "sample_idx": 0,
            "score": 1.0 if resolved else 0.0,
            "resolved": resolved,
            "turns": turns,
            "tool_calls_total": tool_calls_total,
            "tool_calls_valid": tool_calls_valid,
            "tool_validity": round(tool_validity, 4),
            "prompt_tokens": prompt_tokens_total,
            "cache_tokens": cache_tokens_total,
            "prefix_hit_rate": round(prefix_hit, 4),
            "predicted_tokens": predicted_tokens_total,
            "prompt_tps": round(prompt_tps, 2),
            "decode_tps": round(decode_tps, 2),
            "wall_ms": round(wall_ms, 1),
            "draft_n": draft_n_total,
            "draft_n_accepted": draft_acc_total,
            "kv_buffer_mib": round(kv_buffer_mib, 2) if kv_buffer_mib is not None else None,
            "vram_used_mib": round(vram_mib, 1) if vram_mib is not None else None,
            "gtt_used_mib": round(gtt_mib, 1) if gtt_mib is not None else None,
            "cls_prefill_ms": round(cls_prefill_ms, 1) if cfg.cls_v2 else None,
            "cls_diff_ms_total": round(cls_diff_ms_total, 1) if cfg.cls_v2 else None,
            "cls_diff_calls": cls_diff_calls if cfg.cls_v2 else 0,
            "cls_tombstoned_pools": cls_tombstoned_pools if cfg.cls_v2 else 0,
            "error": error_msg,
        }
    finally:
        if cfg.cls_v2 and cls_ctx_id:
            with contextlib.suppress(urllib.error.URLError, OSError, json.JSONDecodeError, ValueError):
                http_json(f"{base_url}/v1/contexts/{cls_ctx_id}/evict", {}, timeout=15.0)
        tmp.cleanup()


# ---------------------------------------------------------------------------
# RULER Runner
# ---------------------------------------------------------------------------
def run_ruler_sample(
    base_url: str,
    sample: RulerSample,
    cfg: KVConfigSpec,
    kv_buffer_mib: float | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    payload = {
        "model": "qwen4",
        "messages": [
            {"role": "system", "content": sample.system_prompt},
            {"role": "user", "content": sample.user_prompt},
        ],
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": 192,
        "cache_prompt": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    status, resp = http_json(f"{base_url}/v1/chat/completions", payload, timeout=1800.0)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    vram_mib, gtt_mib = read_amd_gpu_mem_mib()

    if status != 200:
        err_txt = str(resp)[:400]
        is_oom = any(k in err_txt.lower() for k in ("oom", "out of memory", "failed to allocate"))
        return {
            "config": cfg.name,
            "suite": "ruler",
            "task": sample.task,
            "ctx_len": sample.ctx_len,
            "sample_idx": sample.sample_idx,
            "score": 0.0,
            "prompt_tokens": 0,
            "cache_tokens": 0,
            "predicted_tokens": 0,
            "prompt_tps": 0.0,
            "decode_tps": 0.0,
            "ttft_ms": 0.0,
            "wall_ms": round(wall_ms, 1),
            "draft_n": 0,
            "draft_n_accepted": 0,
            "kv_buffer_mib": round(kv_buffer_mib, 2) if kv_buffer_mib is not None else None,
            "vram_used_mib": round(vram_mib, 1) if vram_mib is not None else None,
            "gtt_used_mib": round(gtt_mib, 1) if gtt_mib is not None else None,
            "oom": is_oom,
            "error": f"HTTP {status}: {err_txt}",
        }

    content = ((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
    score = score_ruler_response(sample, content)
    timings = resp.get("timings") or {}
    p_n = int(timings.get("prompt_n") or 0)
    c_n = int(timings.get("cache_n") or 0)
    g_n = int(timings.get("predicted_n") or 0)
    p_ms = float(timings.get("prompt_ms") or 0.0)
    g_ms = float(timings.get("predicted_ms") or 0.0)
    p_tps = float(timings.get("prompt_per_second") or ((p_n / (p_ms / 1000.0)) if p_ms > 0 else 0.0))
    g_tps = float(timings.get("predicted_per_second") or ((g_n / (g_ms / 1000.0)) if g_ms > 0 else 0.0))

    return {
        "config": cfg.name,
        "suite": "ruler",
        "task": sample.task,
        "ctx_len": sample.ctx_len,
        "sample_idx": sample.sample_idx,
        "score": round(score, 4),
        "prompt_tokens": p_n,
        "cache_tokens": c_n,
        "predicted_tokens": g_n,
        "prompt_tps": round(p_tps, 2),
        "decode_tps": round(g_tps, 2),
        "ttft_ms": round(p_ms, 1),
        "wall_ms": round(wall_ms, 1),
        "draft_n": int(timings.get("draft_n") or 0),
        "draft_n_accepted": int(timings.get("draft_n_accepted") or 0),
        "kv_buffer_mib": round(kv_buffer_mib, 2) if kv_buffer_mib is not None else None,
        "vram_used_mib": round(vram_mib, 1) if vram_mib is not None else None,
        "gtt_used_mib": round(gtt_mib, 1) if gtt_mib is not None else None,
        "oom": False,
        "error": None,
    }


# ---------------------------------------------------------------------------
# Checkpoint JSONL Persistence
# ---------------------------------------------------------------------------
def record_key(rec: dict[str, Any]) -> tuple[str, str, str, int, int]:
    return (
        str(rec["config"]),
        str(rec["suite"]),
        str(rec["task"]),
        int(rec.get("ctx_len", 0) if rec["suite"] == "ruler" else 0),
        int(rec.get("sample_idx", 0)),
    )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, rec: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()


# ---------------------------------------------------------------------------
# Config Resolution & Winner Selection
# ---------------------------------------------------------------------------
def make_core_config(name: str) -> KVConfigSpec:
    if name in ("f16", "oscar2", "tq2_qjl", "tq3_qjl"):
        return KVConfigSpec(name=name, ctk=name, ctv=name)
    if name == "oscar2_hkv":
        return KVConfigSpec(name="oscar2_hkv", ctk="oscar2", ctv="oscar2", hkv_l4=True, qsa_adaptive=True)
    if name == "tq3_qjl_hkv":
        return KVConfigSpec(name="tq3_qjl_hkv", ctk="tq3_qjl", ctv="tq3_qjl", hkv_l4=True, qsa_adaptive=True)
    raise ValueError(f"Unsupported core KV config: {name}")


def select_hero_kv(rows: list[dict[str, Any]]) -> str:
    """Pick the winning compressed KV type from Core 4 results for the Hero row."""
    f16_ruler = [r["score"] for r in rows if r["config"] == "f16" and r["suite"] == "ruler" and r["ctx_len"] <= 131072 and not r.get("error")]
    f16_avg = (statistics.mean(f16_ruler) * 100.0) if f16_ruler else 0.0
    candidates = []
    for name in ("oscar2", "tq3_qjl", "tq2_qjl"):
        r_scores = [r["score"] for r in rows if r["config"] == name and r["suite"] == "ruler" and r["ctx_len"] <= 131072 and not r.get("error")]
        r_dec = [r["decode_tps"] for r in rows if r["config"] == name and r["suite"] == "ruler" and r["ctx_len"] >= 32768 and r.get("decode_tps", 0) > 0]
        if not r_scores:
            continue
        avg_pts = statistics.mean(r_scores) * 100.0
        drop = f16_avg - avg_pts
        dec = statistics.mean(r_dec) if r_dec else 0.0
        passes = drop <= GATE_MAX_RULER_DROP_PTS
        candidates.append((passes, dec, avg_pts, name))
    if not candidates:
        return "oscar2"
    passing = [(dec, avg_pts, name) for passes, dec, avg_pts, name in candidates if passes]
    if passing:
        passing.sort(reverse=True)
        return passing[0][2]
    failing = [(avg_pts, dec, name) for passes, dec, avg_pts, name in candidates if not passes]
    failing.sort(reverse=True)
    return failing[0][2]


# ---------------------------------------------------------------------------
# Scorecard & PNG Chart Report Generator
# ---------------------------------------------------------------------------
def _mean_or_none(vals: Iterable[float]) -> float | None:
    lst = list(vals)
    return statistics.mean(lst) if lst else None


def generate_report(out_dir: Path) -> Path:
    jsonl_path = out_dir / "results.jsonl"
    rows = load_jsonl(jsonl_path)
    if not rows:
        raise FileNotFoundError(f"No records found in {jsonl_path}")

    configs_order = []
    for r in rows:
        if r["config"] not in configs_order:
            configs_order.append(r["config"])

    # Aggregate RULER metrics per (config, ctx_len)
    ruler_rows = [r for r in rows if r["suite"] == "ruler"]
    agent_rows = [r for r in rows if r["suite"] == "agent"]
    ctx_lengths = sorted({int(r["ctx_len"]) for r in ruler_rows})

    def ruler_cell(cfg: str, ctx: int) -> tuple[float | None, float | None, float | None, int, int]:
        sub = [r for r in ruler_rows if r["config"] == cfg and int(r["ctx_len"]) == ctx]
        if not sub:
            return None, None, None, 0, 0
        ooms = sum(1 for r in sub if r.get("oom"))
        valid = [r for r in sub if not r.get("error")]
        acc = (statistics.mean(r["score"] for r in valid) * 100.0) if valid else (0.0 if ooms else None)
        dec = _mean_or_none(r["decode_tps"] for r in valid if r.get("decode_tps", 0) > 0)
        pref = _mean_or_none(r["prompt_tps"] for r in valid if r.get("prompt_tps", 0) > 0)
        return acc, pref, dec, len(valid), ooms

    def ruler_avg_le128(cfg: str) -> float | None:
        valid = [r["score"] for r in ruler_rows if r["config"] == cfg and int(r["ctx_len"]) <= 131072 and not r.get("error")]
        return (statistics.mean(valid) * 100.0) if valid else None

    def kv_mib_at(cfg: str, ctx: int) -> float | None:
        vals = [r["kv_buffer_mib"] for r in ruler_rows if r["config"] == cfg and int(r["ctx_len"]) == ctx and r.get("kv_buffer_mib") is not None]
        return statistics.mean(vals) if vals else None

    f16_r128 = ruler_avg_le128("f16")
    f16_kv128 = kv_mib_at("f16", 131072) or kv_mib_at("f16", max([c for c in ctx_lengths if c <= 131072], default=8192))
    f16_dec32 = _mean_or_none(
        r["decode_tps"] for r in ruler_rows
        if r["config"] == "f16" and int(r["ctx_len"]) >= 32768 and int(r["ctx_len"]) <= 131072 and r.get("decode_tps", 0) > 0
    )
    f16_agent_resolved = sum(1 for r in agent_rows if r["config"] == "f16" and r.get("resolved"))

    lines: list[str] = [
        "# Qwen4-35B-A3B (`AllPQ4_2-Full-RLVR`) Real-World KV-Cache Benchmark Scorecard",
        "",
        "Generated by `scripts/bench_kv_realworld.py`.",
        "",
        "## 1. Strict Production Promotion Gate Verdict (vs `f16` Control)",
        "",
        (
            f"Gate criteria: RULER `<=128K` drop `<= {GATE_MAX_RULER_DROP_PTS:.1f} pts`, "
            f"Repo-Agent drop `<= {GATE_MAX_AGENT_TASK_DROP}` task, Tool Validity `>= {GATE_MIN_TOOL_VALIDITY * 100:.0f}%`, "
            f"KV VRAM compression `>= {GATE_MIN_KV_COMPRESSION:.1f}x`, Decode speed `>= {GATE_MIN_DECODE_RATIO_16K:.2f}x f16` at `>=32K`."
        ),
        "",
        "| Config | RULER `<=128K` (%) | Delta vs `f16` | Repo-Agent Resolved | Tool Valid (%) | KV @ 128K (MiB) | KV Ratio | Decode `>=32K` (t/s) | Gate Verdict |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]

    for cfg in configs_order:
        r128 = ruler_avg_le128(cfg)
        delta_str = f"{(r128 - f16_r128):+.2f}" if (r128 is not None and f16_r128 is not None) else "-"
        a_sub = [r for r in agent_rows if r["config"] == cfg]
        a_res = sum(1 for r in a_sub if r.get("resolved"))
        a_tot = len(a_sub)
        a_tv = _mean_or_none(r["tool_validity"] for r in a_sub)
        kv128 = kv_mib_at(cfg, 131072) or kv_mib_at(cfg, max([c for c in ctx_lengths if c <= 131072], default=8192))
        kv_ratio = (f16_kv128 / kv128) if (f16_kv128 and kv128 and kv128 > 0) else None
        dec32 = _mean_or_none(
            r["decode_tps"] for r in ruler_rows
            if r["config"] == cfg and int(r["ctx_len"]) >= 32768 and int(r["ctx_len"]) <= 131072 and r.get("decode_tps", 0) > 0
        )

        if cfg == "f16":
            verdict = "CONTROL"
        else:
            checks = []
            if r128 is not None and f16_r128 is not None:
                checks.append((f16_r128 - r128) <= GATE_MAX_RULER_DROP_PTS)
            if a_tot > 0 and any(r["config"] == "f16" for r in agent_rows):
                checks.append((f16_agent_resolved - a_res) <= GATE_MAX_AGENT_TASK_DROP)
            if a_tv is not None:
                checks.append(a_tv >= GATE_MIN_TOOL_VALIDITY)
            if kv_ratio is not None:
                checks.append(kv_ratio >= GATE_MIN_KV_COMPRESSION)
            if dec32 is not None and f16_dec32:
                checks.append((dec32 / f16_dec32) >= GATE_MIN_DECODE_RATIO_16K)
            verdict = "**PASS**" if (checks and all(checks)) else "FAIL"

        lines.append(
            f"| `{cfg}` | {f'{r128:.2f}' if r128 is not None else '-'} | {delta_str} | "
            f"{f'{a_res}/{a_tot}' if a_tot else '-'} | {f'{a_tv * 100:.1f}%' if a_tv is not None else '-'} | "
            f"{f'{kv128:.1f}' if kv128 is not None else '-'} | {f'{kv_ratio:.2f}x' if kv_ratio is not None else '-'} | "
            f"{f'{dec32:.2f}' if dec32 is not None else '-'} | {verdict} |"
        )

    # Section 2: RULER Accuracy & Cliff-Edge Matrix
    lines.extend(["", "## 2. RULER Long-Context Stress Grid (Accuracy % by Context Length)", ""])
    hdr = "| Config | " + " | ".join(f"{c // 1024}K" for c in ctx_lengths) + " | Cliff Edge (>5pt drop vs 8K) |"
    sep = "|---|" + "|".join("---:" for _ in ctx_lengths) + "|---|"
    lines.extend([hdr, sep])
    for cfg in configs_order:
        cells = []
        base_8k = None
        cliff = "None"
        for c in ctx_lengths:
            acc, _, _, n_ok, ooms = ruler_cell(cfg, c)
            if c == 8192 and acc is not None:
                base_8k = acc
            if ooms > 0 and n_ok == 0:
                cells.append("OOM")
                if cliff == "None":
                    cliff = f"OOM @ {c // 1024}K"
            elif acc is not None:
                cells.append(f"{acc:.1f}%")
                if base_8k is not None and (base_8k - acc) > 5.0 and cliff == "None":
                    cliff = f"{c // 1024}K ({acc - base_8k:+.1f} pts)"
            else:
                cells.append("-")
        lines.append(f"| `{cfg}` | " + " | ".join(cells) + f" | {cliff} |")

    lines.extend(["", "### Per-Task RULER Accuracy (`<=128K` Average)", ""])
    lines.append("| Config | Multi-Needle (`niah_mk`) | Variable Tracking (`var_track`) | Multi-Hop QA (`multihop_qa`) | Frequent Words (`freq_words`) |")
    lines.append("|---|---:|---:|---:|---:|")
    for cfg in configs_order:
        tvals = []
        for t in RULER_TASKS:
            sub = [r["score"] for r in ruler_rows if r["config"] == cfg and r["task"] == t and int(r["ctx_len"]) <= 131072 and not r.get("error")]
            tvals.append(f"{statistics.mean(sub) * 100:.1f}%" if sub else "-")
        lines.append(f"| `{cfg}` | " + " | ".join(tvals) + " |")

    lines.extend(["", "## 3. Throughput & KV Memory Scaling (Prefill / Decode tok/s)", ""])
    lines.append("| Config | " + " | ".join(f"{c // 1024}K (pp / tg)" for c in ctx_lengths) + " | Peak VRAM+GTT (GiB) |")
    lines.append("|---|" + "|".join("---:" for _ in ctx_lengths) + "|---:|")
    for cfg in configs_order:
        tcells = []
        for c in ctx_lengths:
            _, pref, dec, n_ok, ooms = ruler_cell(cfg, c)
            if ooms > 0 and n_ok == 0:
                tcells.append("OOM")
            elif pref is not None and dec is not None:
                tcells.append(f"{pref:.0f} / {dec:.1f}")
            else:
                tcells.append("-")
        peaks = [
            ((r.get("vram_used_mib") or 0.0) + (r.get("gtt_used_mib") or 0.0)) / 1024.0
            for r in rows if r["config"] == cfg and (r.get("vram_used_mib") is not None or r.get("gtt_used_mib") is not None)
        ]
        peak_str = f"{max(peaks):.2f}" if peaks else "-"
        lines.append(f"| `{cfg}` | " + " | ".join(tcells) + f" | {peak_str} |")

    # Section 4: Multi-Turn Repo-Agent Scorecard
    if agent_rows:
        lines.extend(["", "## 4. Multi-Turn Sandboxed Repo-Agent Scorecard (12 Python & C++17 Tasks)", ""])
        lines.append("| Config | Resolved | Tool Valid | Mean Turns | Prefix Hit | Decode (t/s) | Draft Accept | CLS-v2 Prefill/Diff (ms) | Mean Wall (s) |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for cfg in configs_order:
            sub = [r for r in agent_rows if r["config"] == cfg]
            if not sub:
                continue
            res = sum(1 for r in sub if r.get("resolved"))
            tv = statistics.mean(r["tool_validity"] for r in sub) * 100.0
            mt = statistics.mean(r["turns"] for r in sub)
            ph = statistics.mean(r["prefix_hit_rate"] for r in sub) * 100.0
            dec = statistics.mean(r["decode_tps"] for r in sub)
            dn = sum(r.get("draft_n", 0) for r in sub)
            da = sum(r.get("draft_n_accepted", 0) for r in sub)
            acc_str = f"{(da / dn) * 100:.1f}%" if dn > 0 else "-"
            cp = _mean_or_none(r["cls_prefill_ms"] for r in sub if r.get("cls_prefill_ms") is not None)
            cd = _mean_or_none(r["cls_diff_ms_total"] for r in sub if r.get("cls_diff_ms_total") is not None)
            cls_str = f"{cp:.0f} / {cd:.0f}" if cp is not None else "-"
            wall_s = statistics.mean(r["wall_ms"] for r in sub) / 1000.0
            lines.append(
                f"| `{cfg}` | {res}/{len(sub)} ({res / len(sub) * 100:.0f}%) | {tv:.1f}% | {mt:.2f} | "
                f"{ph:.1f}% | {dec:.2f} | {acc_str} | {cls_str} | {wall_s:.1f}s |"
            )

    scorecard_path = out_dir / "SCORECARD.md"
    scorecard_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Optional matplotlib PNG charts
    try:
        _render_charts(out_dir, configs_order, ctx_lengths, ruler_rows, agent_rows)
    except ImportError:
        pass
    return scorecard_path


def _render_charts(
    out_dir: Path,
    configs: list[str],
    ctx_lengths: list[int],
    ruler_rows: list[dict[str, Any]],
    agent_rows: list[dict[str, Any]],
) -> None:
    import matplotlib  # pylint: disable=import-error
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pylint: disable=import-error

    palette = {
        "f16": "#94a3b8",
        "oscar2": "#10b981",
        "tq2_qjl": "#f59e0b",
        "tq3_qjl": "#3b82f6",
        "hero": "#ec4899",
        "hero_lookahead": "#a855f7",
    }
    x_labels = [f"{c // 1024}K" for c in ctx_lengths]
    x_pos = list(range(len(ctx_lengths)))

    # 1. RULER Accuracy vs Context Length
    if ctx_lengths:
        fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
        for cfg in configs:
            ys = []
            for c in ctx_lengths:
                sub = [r["score"] for r in ruler_rows if r["config"] == cfg and int(r["ctx_len"]) == c and not r.get("error")]
                ys.append((statistics.mean(sub) * 100.0) if sub else float("nan"))
            ls = "--" if cfg == "f16" else "-"
            lw = 2.8 if cfg == "f16" else 2.2
            zo = 10 if cfg == "f16" else 5
            ax.plot(x_pos, ys, marker="o", linestyle=ls, linewidth=lw, zorder=zo, label=cfg, color=palette.get(cfg))
        ax.set_xticks(x_pos)
        ax.set_xticklabels(x_labels)
        ax.set_ylim(0, 105)
        ax.set_ylabel("RULER Accuracy (%)")
        ax.set_xlabel("Context Length")
        ax.set_title("Qwen4-35B-A3B AllPQ4_2-Full-RLVR: RULER Accuracy vs Context Length")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "ruler_accuracy_vs_ctx.png")
        plt.close(fig)

        # 2. Decode & Prefill Throughput vs Context Length
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=150)
        for cfg in configs:
            decs, prefs = [], []
            for c in ctx_lengths:
                sub = [r for r in ruler_rows if r["config"] == cfg and int(r["ctx_len"]) == c and not r.get("error")]
                decs.append(statistics.mean(r["decode_tps"] for r in sub) if sub else float("nan"))
                prefs.append(statistics.mean(r["prompt_tps"] for r in sub) if sub else float("nan"))
            ax1.plot(x_pos, decs, marker="o", linewidth=2.2, label=cfg, color=palette.get(cfg))
            ax2.plot(x_pos, prefs, marker="s", linewidth=2.2, label=cfg, color=palette.get(cfg))
        for ax, title, yl in [(ax1, "Decode Throughput (tok/s)", "Decode tok/s"), (ax2, "Prefill Throughput (tok/s)", "Prefill tok/s")]:
            ax.set_xticks(x_pos)
            ax.set_xticklabels(x_labels)
            ax.set_title(title)
            ax.set_ylabel(yl)
            ax.set_xlabel("Context Length")
            ax.grid(True, alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "throughput_vs_ctx.png")
        plt.close(fig)

        # 3. KV Buffer Size at Max Context
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
        ref_ctx = 131072 if 131072 in ctx_lengths else max(ctx_lengths)
        kv_vals = []
        for cfg in configs:
            vals = [r["kv_buffer_mib"] for r in ruler_rows if r["config"] == cfg and int(r["ctx_len"]) == ref_ctx and r.get("kv_buffer_mib") is not None]
            kv_vals.append(statistics.mean(vals) if vals else 0.0)
        bars = ax.bar(configs, kv_vals, color=[palette.get(c, "#64748b") for c in configs])
        for bar, v in zip(bars, kv_vals):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + max(kv_vals) * 0.02, f"{v:.0f} MiB", ha="center", fontsize=9)
        ax.set_ylabel("KV Cache Buffer Size (MiB)")
        ax.set_title(f"KV Cache Buffer Footprint at {ref_ctx // 1024}K Context")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "vram_and_256k_ceiling.png")
        plt.close(fig)

    # 4. Repo-Agent Scorecard
    if agent_rows:
        ag_cfgs = [c for c in configs if any(r["config"] == c for r in agent_rows)]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)
        res_pcts = [
            (sum(1 for r in agent_rows if r["config"] == c and r.get("resolved")) /
             max(1, sum(1 for r in agent_rows if r["config"] == c))) * 100.0
            for c in ag_cfgs
        ]
        dec_vals = [
            statistics.mean(r["decode_tps"] for r in agent_rows if r["config"] == c)
            for c in ag_cfgs
        ]
        colors = [palette.get(c, "#64748b") for c in ag_cfgs]
        bars1 = ax1.bar(ag_cfgs, res_pcts, color=colors)
        for b, v in zip(bars1, res_pcts):
            ax1.text(b.get_x() + b.get_width() / 2, v + 2.0, f"{v:.0f}%", ha="center", fontsize=9)
        ax1.set_ylim(0, 114)
        ax1.set_ylabel("Tasks Resolved (%)")
        ax1.set_title("Multi-Turn Repo-Agent Resolve Rate")
        ax1.grid(True, axis="y", alpha=0.3)

        bars2 = ax2.bar(ag_cfgs, dec_vals, color=colors)
        for b, v in zip(bars2, dec_vals):
            ax2.text(b.get_x() + b.get_width() / 2, v + max(dec_vals) * 0.02, f"{v:.1f}", ha="center", fontsize=9)
        ax2.set_ylim(0, max(dec_vals) * 1.15)
        ax2.set_ylabel("Effective Decode (tok/s)")
        ax2.set_title("Multi-Turn Repo-Agent Decode Speed")
        ax2.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(out_dir / "repo_agent_scorecard.png")
        plt.close(fig)


# ---------------------------------------------------------------------------
# Main Orchestrator
# ---------------------------------------------------------------------------
def run_matrix(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "results.jsonl"
    done_keys = {record_key(r) for r in load_jsonl(jsonl_path)} if args.resume else set()

    requested_configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    ruler_tasks = [t.strip() for t in getattr(args, "ruler_tasks", ",".join(RULER_TASKS)).split(",") if t.strip()]
    ruler_lengths = [int(x) for x in args.ruler_lengths.split(",") if x.strip()]
    samples_by_len: dict[int, int] = {ctx: args.ruler_samples for ctx in ruler_lengths}
    if getattr(args, "ruler_samples_by_len", ""):
        for pair in args.ruler_samples_by_len.split(","):
            pair = pair.strip()
            if ":" in pair:
                k_s, v_s = pair.split(":", 1)
                samples_by_len[int(k_s.strip())] = int(v_s.strip())
    ceiling_len = int(args.ceiling_ctx)
    repo_tasks = build_repo_tasks()[: args.agent_tasks]

    def execute_config(cfg: KVConfigSpec) -> None:
        print(f"\n=== Running KV config: {cfg.name} (ctk={cfg.ctk}, ctv={cfg.ctv}, hkv={cfg.hkv_l4}, qsa={cfg.qsa_adaptive}, cls={cfg.cls_v2}, spec={cfg.spec_mode}) ===", flush=True)

        # Phase A: RULER <= 128K + Multi-Turn Repo-Agent (server started at max(ruler_lengths) + 4096)
        main_ctx = max(ruler_lengths + [65536]) + 4096
        need_main = False
        if args.suite in ("ruler", "both"):
            for ctx in ruler_lengths:
                for task in ruler_tasks:
                    for sidx in range(samples_by_len[ctx]):
                        if (cfg.name, "ruler", task, ctx, sidx) not in done_keys:
                            need_main = True
        if args.suite in ("agent", "both"):
            for t in repo_tasks:
                if (cfg.name, "agent", t.task_id, 0, 0) not in done_keys:
                    need_main = True

        if need_main:
            srv = None
            base_url = args.url
            kv_mib = None
            if not base_url:
                srv = ManagedServer(
                    server_bin=args.server_bin,
                    model=args.model,
                    port=args.port,
                    device=args.device,
                    ctx_size=main_ctx,
                    cfg=cfg,
                    log_path=out_dir / "logs" / f"{cfg.name}_main.log",
                    draft_model=args.draft_model,
                    lookahead_file=args.lookahead_file,
                    fast_cache_dir=args.fast_cache_dir,
                )
                if not srv.start():
                    print(f"[ERROR] {cfg.name} main server failed to start: {srv.startup_error}", flush=True)
                    return
                base_url = srv.base_url
                kv_mib = srv.kv_buffer_mib
                print(f"[INFO] {cfg.name} server ready at {base_url} (c={main_ctx}, KV={kv_mib} MiB)", flush=True)

            try:
                tok_per_para = calibrate_tokens_per_paragraph(base_url)
                print(f"[INFO] Calibrated tokens/paragraph = {tok_per_para:.2f}", flush=True)

                if args.suite in ("ruler", "both"):
                    for ctx in ruler_lengths:
                        for task in ruler_tasks:
                            for sidx in range(samples_by_len[ctx]):
                                key = (cfg.name, "ruler", task, ctx, sidx)
                                if key in done_keys:
                                    continue
                                sample = generate_ruler_sample(task, ctx, sidx, tok_per_para)
                                rec = run_ruler_sample(base_url, sample, cfg, kv_buffer_mib=kv_mib)
                                if rec.get("error") and "503" in str(rec["error"]):
                                    print("  [RULER] Interrupted by server shutdown (503); stopping cleanly without corrupting checkpoint.", flush=True)
                                    return
                                append_jsonl(jsonl_path, rec)
                                done_keys.add(key)
                                print(
                                    f"  [RULER] {cfg.name} {ctx // 1024}K {task} #{sidx:02d}: "
                                    f"score={rec['score']:.2f} pp={rec['prompt_tps']:.0f} tg={rec['decode_tps']:.1f} "
                                    f"p={rec['prompt_tokens']} err={rec['error']}",
                                    flush=True,
                                )

                if args.suite in ("agent", "both"):
                    for task in repo_tasks:
                        key = (cfg.name, "agent", task.task_id, 0, 0)
                        if key in done_keys:
                            continue
                        rec = run_repo_agent_task(
                            base_url,
                            task,
                            cfg,
                            max_turns=args.agent_max_turns,
                            max_tokens=args.agent_max_tokens,
                            kv_buffer_mib=kv_mib,
                        )
                        append_jsonl(jsonl_path, rec)
                        done_keys.add(key)
                        print(
                            f"  [AGENT] {cfg.name} {task.task_id}: resolved={rec['resolved']} "
                            f"turns={rec['turns']} tv={rec['tool_validity']:.2f} hit={rec['prefix_hit_rate']:.2f} "
                            f"tg={rec['decode_tps']:.1f} ctx_peak={rec['ctx_len']}",
                            flush=True,
                        )
            finally:
                if srv is not None:
                    srv.stop()

        # Phase B: 256K Capacity / OOM Ceiling Probe
        if args.suite in ("ruler", "both") and ceiling_len > 0 and args.ceiling_samples > 0:
            need_ceil = any(
                (cfg.name, "ruler", task, ceiling_len, sidx) not in done_keys
                for task in ruler_tasks
                for sidx in range(args.ceiling_samples)
            )
            if need_ceil:
                srv_c = None
                base_url_c = args.url
                kv_mib_c = None
                if not base_url_c:
                    srv_c = ManagedServer(
                        server_bin=args.server_bin,
                        model=args.model,
                        port=args.port,
                        device=args.device,
                        ctx_size=ceiling_len + 8192,
                        cfg=cfg,
                        log_path=out_dir / "logs" / f"{cfg.name}_256k.log",
                        draft_model=args.draft_model,
                        lookahead_file=args.lookahead_file,
                        fast_cache_dir=args.fast_cache_dir,
                    )
                    if not srv_c.start():
                        print(f"[INFO] {cfg.name} 256K server startup OOM/fail: {srv_c.startup_error}", flush=True)
                        for task in ruler_tasks:
                            for sidx in range(args.ceiling_samples):
                                key = (cfg.name, "ruler", task, ceiling_len, sidx)
                                if key not in done_keys:
                                    append_jsonl(jsonl_path, {
                                        "config": cfg.name, "suite": "ruler", "task": task,
                                        "ctx_len": ceiling_len, "sample_idx": sidx, "score": 0.0,
                                        "prompt_tokens": 0, "cache_tokens": 0, "predicted_tokens": 0,
                                        "prompt_tps": 0.0, "decode_tps": 0.0, "ttft_ms": 0.0, "wall_ms": 0.0,
                                        "draft_n": 0, "draft_n_accepted": 0, "kv_buffer_mib": None,
                                        "vram_used_mib": None, "gtt_used_mib": None,
                                        "oom": True, "error": srv_c.startup_error,
                                    })
                                    done_keys.add(key)
                        return
                    base_url_c = srv_c.base_url
                    kv_mib_c = srv_c.kv_buffer_mib
                    print(f"[INFO] {cfg.name} 256K server ready (KV={kv_mib_c} MiB)", flush=True)
                try:
                    tok_per_para = calibrate_tokens_per_paragraph(base_url_c)
                    for task in ruler_tasks:
                        for sidx in range(args.ceiling_samples):
                            key = (cfg.name, "ruler", task, ceiling_len, sidx)
                            if key in done_keys:
                                continue
                            sample = generate_ruler_sample(task, ceiling_len, sidx, tok_per_para)
                            rec = run_ruler_sample(base_url_c, sample, cfg, kv_buffer_mib=kv_mib_c)
                            append_jsonl(jsonl_path, rec)
                            done_keys.add(key)
                            print(
                                f"  [256K] {cfg.name} {task} #{sidx:02d}: score={rec['score']:.2f} "
                                f"pp={rec['prompt_tps']:.0f} tg={rec['decode_tps']:.1f} oom={rec['oom']}",
                                flush=True,
                            )
                finally:
                    if srv_c is not None:
                        srv_c.stop()

    for cname in requested_configs:
        if cname == "hero":
            rows_now = load_jsonl(jsonl_path)
            win_kv = args.hero_kv or select_hero_kv(rows_now)
            print(f"[INFO] Selected winning KV for Hero stack: {win_kv}", flush=True)
            hero_cfg = KVConfigSpec(
                name="hero",
                ctk=win_kv,
                ctv=win_kv,
                hkv_l4=True,
                qsa_adaptive=True,
                cls_v2=True,
                spec_mode="dflash2" if args.draft_model else "lookahead",
            )
            execute_config(hero_cfg)
            # Automatic fallback row if DFlash2 acceptance degrades under compressed KV
            if hero_cfg.spec_mode == "dflash2" and args.lookahead_file:
                rows_after = load_jsonl(jsonl_path)
                h_rows = [r for r in rows_after if r["config"] == "hero"]
                dn = sum(r.get("draft_n", 0) for r in h_rows)
                da = sum(r.get("draft_n_accepted", 0) for r in h_rows)
                acc_rate = (da / dn) if dn > 0 else 0.0
                if dn == 0 or acc_rate < 0.25:
                    print(f"[INFO] Hero DFlash2 draft acceptance={acc_rate:.2%} (<25%); running automatic hero_lookahead fallback", flush=True)
                    execute_config(KVConfigSpec(
                        name="hero_lookahead",
                        ctk=win_kv,
                        ctv=win_kv,
                        hkv_l4=True,
                        qsa_adaptive=True,
                        cls_v2=True,
                        spec_mode="lookahead",
                    ))
        else:
            execute_config(make_core_config(cname))

    sc = generate_report(out_dir)
    print(f"\n[DONE] Scorecard written to {sc}", flush=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Qwen4 Real-World KV-Cache Benchmark Harness (RULER + Repo-Agent)")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run KV-cache benchmark matrix")
    r.add_argument("--url", default="", help="Optional already-running llama-server base URL (skips managed server lifecycle)")
    r.add_argument("--server-bin", default="build/bin/llama-server")
    r.add_argument("--model", default="")
    r.add_argument("--draft-model", default="")
    r.add_argument("--lookahead-file", default="")
    r.add_argument("--fast-cache-dir", default="")
    r.add_argument("--device", default="KILN0")
    r.add_argument("--port", type=int, default=8091)
    r.add_argument("--suite", choices=["ruler", "agent", "both"], default="both")
    r.add_argument("--configs", default="f16,oscar2,tq2_qjl,tq3_qjl,hero")
    r.add_argument("--hero-kv", default="", help="Optional override for Hero KV type (default: auto-select winner from Core 4)")
    r.add_argument("--ruler-lengths", default="8192,32768,65536,131072")
    r.add_argument("--ruler-tasks", default=",".join(RULER_TASKS))
    r.add_argument("--ruler-samples", type=int, default=16)
    r.add_argument("--ruler-samples-by-len", default="", help="Optional per-length sample count override, e.g. 8192:16,32768:16,65536:8,131072:4")
    r.add_argument("--ceiling-ctx", type=int, default=CEILING_CTX_LEN)
    r.add_argument("--ceiling-samples", type=int, default=4)
    r.add_argument("--agent-tasks", type=int, default=12)
    r.add_argument("--agent-max-turns", type=int, default=10)
    r.add_argument("--agent-max-tokens", type=int, default=4096)
    r.add_argument("--out-dir", default="docs/benchmarks/qwen4-kv-realworld")
    r.add_argument("--resume", action="store_true", default=True)
    r.add_argument("--no-resume", dest="resume", action="store_false")

    rep = sub.add_parser("report", help="Generate SCORECARD.md and PNG charts from results.jsonl")
    rep.add_argument("--out-dir", required=True)
    return p


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()
    if args.cmd == "run":
        run_matrix(args)
    elif args.cmd == "report":
        sc = generate_report(Path(args.out_dir))
        print(f"Generated {sc}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
