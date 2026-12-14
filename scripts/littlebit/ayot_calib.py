#!/usr/bin/env python3
"""Multi-Architecture AYOT ('Attend to Your Own Thoughts') Self-Authored CoT Calibration.

Generates self-authored reasoning traces across coding, math, tool-use, SQL, debugging, and
long-horizon prompts for MoE architectures supported by Llama:
  - `qwen4`         : Native `qwen4exp` ChatML (`Reasoning effort is set to {off|low|high|xhigh}.`,
                      `<think>\\n` / `<think></think>`, `<tool_call><function=...><parameter=...>` +
                      `<|im_start|>tool` turns)
  - `glm53`         : Standard GLM-5.3 chat format (`<|system|>...<|user|>...<|assistant|><think>\\n`)
  - `inkling2_loop` : Native Inkling-2-Loop tokens (`<|message_system|><|content_text|>Thinking effort level: ...`
                      `<|end_message|>...<|content_thinking|>...<|content_text|>...`)

Filters out short, missing-thinking, unclosed-think, or repetitive-loop traces, and packs valid
tokenized traces into a fixed-length `[N, seq_len]` int64 calibration tensor (`ayot_calib.pt`)
ready for Stage-1 `--train-pt` and Stage-2 `cache-teacher`.

Supports both:
  1. Live `llama-server` HTTP generation (`--server-url http://127.0.0.1:8080`, 0 local GPU VRAM)
  2. Local PyTorch HuggingFace generation (`--model /path/to/teacher`)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)


SUPPORTED_ARCHES = ("qwen4", "glm53", "inkling2_loop")


BUILTIN_AYOT_PROMPTS: list[dict[str, str]] = [
    {
        "id": "ayot_math_modular",
        "domain": "math",
        "prompt": (
            "Find the smallest positive integer x such that x ≡ 3 (mod 7), x ≡ 4 (mod 11), and x ≡ 5 (mod 13). "
            "Show your step-by-step reasoning and verify all three congruences."
        ),
    },
    {
        "id": "ayot_math_prob",
        "domain": "math",
        "prompt": (
            "A server cluster has 3 independent replicas. Each replica has a 4% chance of failing in a given hour. "
            "If at least 2 replicas must remain online for quorum, compute the exact probability that the cluster "
            "maintains quorum over an entire 5-hour window (assuming independent hours)."
        ),
    },
    {
        "id": "ayot_math_dp",
        "domain": "math",
        "prompt": (
            "How many binary strings of length 12 contain no three consecutive 1s? "
            "Derive the recurrence relation, compute each term carefully, and state the final integer."
        ),
    },
    {
        "id": "ayot_code_trie",
        "domain": "coding",
        "prompt": (
            "Implement a Python class `PrefixIndex` supporting `insert(word: str, weight: int)` and "
            "`top_k(prefix: str, k: int) -> list[str]` returning up to `k` words starting with `prefix` "
            "sorted by descending weight (ties broken lexicographically). Output clean Python code."
        ),
    },
    {
        "id": "ayot_code_async_pool",
        "domain": "coding",
        "prompt": (
            "Write a Python function `bounded_retry_map(items, fn, max_retries=3)` that applies `fn(item)` "
            "with exponential backoff tracking (pure deterministic clock parameter) and collects both "
            "succeeded results and failed `(item, last_exc)` pairs without raising."
        ),
    },
    {
        "id": "ayot_code_bitpack",
        "domain": "coding",
        "prompt": (
            "Write Python functions `pack_2bit(vals: list[int]) -> bytes` and `unpack_2bit(buf: bytes, n: int) -> list[int]` "
            "packing integers in `{0, 1, 2, 3}` four per byte in little-endian bit order. Validate inputs."
        ),
    },
    {
        "id": "ayot_sql_window",
        "domain": "sql",
        "prompt": (
            "Given SQLite table `events(user_id INT, ts INT, action TEXT)`, write a single SQL query using window "
            "functions to compute each user's longest consecutive streak of days with at least one `'commit'` event."
        ),
    },
    {
        "id": "ayot_tool_multi",
        "domain": "tool_use",
        "prompt": (
            "You have tools `query_metrics(service: str, window_m: int)`, `get_deploy_log(service: str, limit: int)`, "
            "and `rollback_release(service: str, revision: str)`. Latency on `billing-api` spiked 8x ten minutes ago. "
            "Produce a JSON list of ordered tool calls with arguments to diagnose and safely mitigate the incident."
        ),
    },
    {
        "id": "ayot_debug_deadlock",
        "domain": "debugging",
        "prompt": (
            "Two threads acquire `lock_a` and `lock_b` in opposite orders while updating a shared account ledger. "
            "Explain why a deadlock occurs, demonstrate the minimal interleaving, and write a deadlock-free Python "
            "`transfer(src, dst, amount)` implementation using deterministic lock ordering."
        ),
    },
    {
        "id": "ayot_lh_plan",
        "domain": "long_horizon",
        "prompt": (
            "Design a zero-downtime migration plan for moving a 400 GB PostgreSQL primary database from `us-east-1` "
            "to `eu-west-1` with < 5 seconds of write pause. Specify pre-checks, logical replication cutover steps, "
            "verification invariants, and rollback triggers as a structured checklist."
        ),
    },
]


def _normalize_qwen4_effort(effort: str | float | int | bool | None) -> str:
    """Normalize reasoning effort to Qwen4 native values (`off` | `low` | `high` | `xhigh`)."""
    if effort is None:
        return "high"
    if isinstance(effort, bool):
        return "high" if effort else "off"
    if isinstance(effort, (int, float)):
        val = float(effort)
        if val <= 0.0:
            return "off"
        if val <= 0.5:
            return "low"
        return "high"
    s = str(effort).strip().lower()
    if s in ("off", "none", "false", "0", "0.0"):
        return "off"
    if s in ("low",):
        return "low"
    if s in ("high", "medium", "true"):
        return "high"
    if s in ("xhigh",):
        return "xhigh"
    try:
        val = float(s)
        return _normalize_qwen4_effort(val)
    except ValueError as exc:
        raise ValueError(
            f"Unsupported Qwen4 reasoning effort {effort!r}; expected 'off', 'low', 'high', 'xhigh', or float"
        ) from exc


def _is_effort_off(arch: str, effort: str | float | int | bool | None) -> bool:
    if arch == "qwen4":
        return _normalize_qwen4_effort(effort) == "off"
    if effort is None:
        return False
    if isinstance(effort, bool):
        return not effort
    if isinstance(effort, (int, float)):
        return float(effort) <= 0.0
    s = str(effort).strip().lower()
    if s in ("off", "none", "false", "0", "0.0"):
        return True
    try:
        return float(s) <= 0.0
    except ValueError:
        return False


def _render_qwen4_tools_block(tools: Sequence[dict[str, Any]]) -> str:
    lines = [
        "# Tools",
        "",
        "You may call one or more functions to assist with the user query.",
        "",
        "You are provided with function signatures within <tools></tools> XML tags:",
        "<tools>",
    ]
    for tool in tools:
        if tool.get("type") == "function" and "function" in tool:
            spec = tool
        elif "function" in tool:
            spec = {"type": "function", "function": tool["function"]}
        else:
            spec = {"type": "function", "function": tool}
        lines.append(json.dumps(spec, ensure_ascii=False))
    lines.append("</tools>")
    lines.append("")
    lines.append("If you choose to call a function, use exactly this format:")
    lines.append(
        "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
        "{parameter-value}\n</parameter>\n</function>\n</tool_call>"
    )
    return "\n".join(lines)


def _render_qwen4_tool_calls(tool_calls: Sequence[dict[str, Any]]) -> str:
    parts: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
        name = str(fn.get("name", ""))
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            raw_args = json.loads(raw_args) if raw_args.strip() else {}
        if raw_args is None:
            raw_args = {}
        if not isinstance(raw_args, dict):
            raise TypeError(f"Qwen4 tool_call arguments must be a dict, got {type(raw_args).__name__}")
        buf = [f"<tool_call>\n<function={name}>\n"]
        for k, v in raw_args.items():
            k_str = k if isinstance(k, str) else json.dumps(k, ensure_ascii=False)
            v_str = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
            buf.append(f"<parameter={k_str}>\n{v_str}\n</parameter>\n")
        buf.append("</function>\n</tool_call>")
        parts.append("".join(buf))
    return "".join(parts)


def format_ayot_prompt(
    prompt: str,
    *,
    arch: str = "qwen4",
    effort: str | float | int | bool = "high",
    system_extra: str = "",
    tools: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Format a user prompt in the native chat/thinking template of `qwen4`, `glm53`, or `inkling2_loop`."""
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch {arch!r}; choose from {SUPPORTED_ARCHES}")

    clean_prompt = prompt.strip()
    extra = system_extra.strip()

    if arch == "qwen4":
        eff = _normalize_qwen4_effort(effort)
        sys_body = f"Reasoning effort is set to {eff}."
        if extra:
            sys_body = f"{sys_body}\n{extra}"
        if tools:
            sys_body = f"{sys_body}\n\n{_render_qwen4_tools_block(tools)}"
        if eff == "off":
            asst_prefix = "<|im_start|>assistant\n<think></think>"
        else:
            asst_prefix = "<|im_start|>assistant\n<think>\n"
        return (
            f"<|im_start|>system\n{sys_body}<|im_end|>\n"
            f"<|im_start|>user\n{clean_prompt}<|im_end|>\n"
            f"{asst_prefix}"
        )

    if arch == "inkling2_loop":
        if isinstance(effort, str):
            eff_low = effort.strip().lower()
            if eff_low in ("off", "none", "false", "0", "0.0"):
                eff_str = "0"
            elif eff_low == "low":
                eff_str = "0.25"
            elif eff_low == "high":
                eff_str = "0.75"
            elif eff_low == "xhigh":
                eff_str = "1.0"
            else:
                eff_str = effort.strip()
        elif isinstance(effort, bool):
            eff_str = "0.5" if effort else "0"
        else:
            eff_str = "0" if float(effort) == 0.0 else str(effort)
        sys_body = f"Thinking effort level: {eff_str}"
        if extra:
            sys_body = f"{sys_body}\n{extra}"
        return (
            f"<|message_system|><|content_text|>{sys_body}<|end_message|>"
            f"<|message_user|><|content_text|>{clean_prompt}<|end_message|>"
        )

    # glm53
    sys_body = extra if extra else "You are a helpful assistant."
    if _is_effort_off("glm53", effort):
        asst_prefix = "<|assistant|><think></think>"
    else:
        asst_prefix = "<|assistant|><think>\n"
    return f"<|system|>\n{sys_body}\n<|user|>\n{clean_prompt}\n{asst_prefix}"


def format_qwen4_tool_trace(
    user_prompt: str,
    tool_calls: Sequence[dict[str, Any]],
    tool_results: Sequence[str | dict[str, Any]],
    *,
    thinking: str = "",
    content: str = "",
    final_thinking: str = "",
    final_answer: str = "",
    effort: str | float | int | bool = "high",
    system_extra: str = "",
    tools: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Format a native Qwen4 (`qwen4exp`) multi-turn tool-call + `<|im_start|>tool` calibration trace.

    Matches `models/templates/Qwen-Qwen4-35B-A3B.jinja` and `llama-server`:
      - System turn with `Reasoning effort is set to {off|low|high|xhigh}.` (+ optional `<tools>` block)
      - Assistant tool call block `<tool_call>\\n<function=name>\\n<parameter=k>\\nv\\n</parameter>\\n</function>\\n</tool_call><|im_end|>`
      - Tool result turn(s) `<|im_start|>tool\\n{result}\\n<|im_end|>\\n` (never `<tool_response>`)
      - Final assistant turn (completed if `final_answer`/`final_thinking` provided, else generation prefix).
    """
    eff = _normalize_qwen4_effort(effort)
    sys_body = f"Reasoning effort is set to {eff}."
    if system_extra.strip():
        sys_body = f"{sys_body}\n{system_extra.strip()}"
    if tools:
        sys_body = f"{sys_body}\n\n{_render_qwen4_tools_block(tools)}"

    parts: list[str] = [
        f"<|im_start|>system\n{sys_body}<|im_end|>\n",
        f"<|im_start|>user\n{user_prompt.strip()}<|im_end|>\n",
    ]

    think_clean = thinking.strip()
    content_clean = content.strip()
    if eff == "off" and not think_clean:
        think_block = "<think></think>"
    else:
        think_block = f"<think>{think_clean}</think>"
    calls_str = _render_qwen4_tool_calls(tool_calls)
    parts.append(f"<|im_start|>assistant\n{think_block}{content_clean}{calls_str}<|im_end|>\n")

    for res in tool_results:
        res_str = res if isinstance(res, str) else json.dumps(res, ensure_ascii=False)
        parts.append(f"<|im_start|>tool\n{res_str}\n<|im_end|>\n")

    if final_answer or final_thinking:
        ft = final_thinking.strip()
        fa = final_answer.strip()
        if eff == "off" and not ft:
            f_think = "<think></think>"
        else:
            f_think = f"<think>{ft}</think>"
        parts.append(f"<|im_start|>assistant\n{f_think}{fa}<|im_end|>\n")
    else:
        if eff == "off":
            parts.append("<|im_start|>assistant\n<think></think>")
        else:
            parts.append("<|im_start|>assistant\n<think>\n")

    return "".join(parts)


_STOP_TOKENS_RE = re.compile(
    r"(?:<\|im_end\|>|<\|endoftext\|>|<\|end_of_text\|>|<\|user\|>|<\|observation\|>|"
    r"<\|content_model_end_sampling\|>|<\|end_message\|>|<\|message_model\|>)"
)


def _strip_special_tokens(text: str) -> str:
    return re.sub(r"<\|[^|]+\|>", "", text).strip()


def _extract_sections(completion: str, *, arch: str = "qwen4") -> tuple[str, str]:
    """Split a model completion into `(thinking_text, answer_text)` for `qwen4`, `glm53`, or `inkling2_loop`."""
    if arch == "inkling2_loop":
        thinking = ""
        answer = completion
        if "<|content_thinking|>" in completion:
            after_think = completion.split("<|content_thinking|>", 1)[1]
            if "<|content_text|>" in after_think:
                think_raw, ans_raw = after_think.split("<|content_text|>", 1)
                thinking = _strip_special_tokens(think_raw)
                answer = _strip_special_tokens(ans_raw)
            elif "<|end_message|>" in after_think:
                think_raw, rest = after_think.split("<|end_message|>", 1)
                thinking = _strip_special_tokens(think_raw)
                answer = _strip_special_tokens(rest)
            else:
                thinking = _strip_special_tokens(after_think)
                answer = ""
        elif "<|content_text|>" in completion:
            ans_raw = completion.split("<|content_text|>")[-1]
            answer = _strip_special_tokens(ans_raw)
        else:
            answer = _strip_special_tokens(completion)
        return thinking, answer

    # qwen4 / glm53: prompt may already open `<think>\n`, so completion may contain only `...</think>answer`
    # or full `<think>...</think>answer`.
    if "<think>" in completion and "</think>" in completion:
        after_open = completion.split("<think>", 1)[1]
        think_raw, ans_raw = after_open.split("</think>", 1)
        return _STOP_TOKENS_RE.sub("", think_raw).strip(), _STOP_TOKENS_RE.sub("", ans_raw).strip()
    if "</think>" in completion:
        think_raw, ans_raw = completion.split("</think>", 1)
        return _STOP_TOKENS_RE.sub("", think_raw).strip(), _STOP_TOKENS_RE.sub("", ans_raw).strip()
    if "<think>" in completion:
        # Unclosed think block -> no final answer
        think_raw = completion.split("<think>", 1)[1]
        return _STOP_TOKENS_RE.sub("", think_raw).strip(), ""
    return "", _STOP_TOKENS_RE.sub("", completion).strip()


def _ngram_repeat_ratio(text: str, n: int = 4) -> float:
    """Fraction of n-grams that are duplicates (high values indicate degenerate repetition loops)."""
    words = re.findall(r"\S+", text.lower())
    if len(words) < n * 2:
        return 0.0
    grams = [tuple(words[i : i + n]) for i in range(len(words) - n + 1)]
    total = len(grams)
    unique = len(set(grams))
    return float(total - unique) / float(total)


def filter_ayot_trace(
    completion: str,
    *,
    arch: str = "qwen4",
    min_think_chars: int = 20,
    min_answer_chars: int = 8,
    max_repeat_ratio: float = 0.45,
    require_thinking: bool = True,
) -> tuple[bool, str]:
    """Validate an AYOT self-thought completion: checks reasoning, non-empty answer, and rejects loops."""
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch {arch!r}; choose from {SUPPORTED_ARCHES}")
    if not completion or not completion.strip():
        return False, "empty_trace"

    thinking, answer = _extract_sections(completion, arch=arch)
    if require_thinking and len(thinking) < min_think_chars:
        return False, f"short_or_missing_thinking({len(thinking)}<{min_think_chars})"
    if len(answer) < min_answer_chars:
        return False, f"short_or_missing_answer({len(answer)}<{min_answer_chars})"

    for label, seg in (("thinking", thinking), ("answer", answer)):
        if not seg:
            continue
        rep = _ngram_repeat_ratio(seg, n=4)
        if rep > max_repeat_ratio:
            return False, f"repetitive_{label}({rep:.2f}>{max_repeat_ratio:.2f})"
        lines = [ln.strip() for ln in seg.splitlines() if len(ln.strip()) >= 12]
        if lines:
            top_cnt = collections.Counter(lines).most_common(1)[0][1]
            if top_cnt >= 5:
                return False, f"repeated_line_{label}(count={top_cnt})"

    return True, "ok"


def pack_ayot_sequences(
    tokenized_traces: Sequence[Sequence[int]],
    seq_len: int,
    *,
    eos_token_id: int | None = None,
    pad_token_id: int = 0,
    drop_short_frac: float = 0.5,
) -> torch.Tensor:
    """Pack variable-length tokenized AYOT traces into a fixed `[N, seq_len]` int64 tensor."""
    if seq_len < 1:
        raise ValueError(f"seq_len must be >= 1, got {seq_len}")
    flat: list[int] = []
    for ids in tokenized_traces:
        if not ids:
            continue
        flat.extend(int(t) for t in ids)
        if eos_token_id is not None and int(ids[-1]) != int(eos_token_id):
            flat.append(int(eos_token_id))

    if not flat:
        return torch.empty((0, seq_len), dtype=torch.int64)

    seqs: list[list[int]] = []
    n_full = len(flat) // seq_len
    for i in range(n_full):
        seqs.append(flat[i * seq_len : (i + 1) * seq_len])

    rem = flat[n_full * seq_len :]
    min_rem = max(1, int(math.ceil(seq_len * float(drop_short_frac)))) if rem else seq_len + 1
    if rem and (len(rem) >= min_rem or not seqs):
        padded = rem + [int(pad_token_id)] * (seq_len - len(rem))
        seqs.append(padded)

    return torch.tensor(seqs, dtype=torch.int64)


def build_ayot_seed_prompts(
    *,
    prompts_jsonl: str | Path | None = None,
    include_builtins: bool = True,
    limit: int = 0,
) -> list[dict[str, str]]:
    """Build multi-domain AYOT seed prompts from built-ins and optional custom JSONL."""
    prompts: list[dict[str, str]] = []
    if include_builtins:
        prompts.extend(dict(p) for p in BUILTIN_AYOT_PROMPTS)

    if prompts_jsonl:
        p_path = Path(prompts_jsonl)
        if p_path.exists():
            with p_path.open("r", encoding="utf-8") as fh:
                for idx, line in enumerate(fh):
                    line = line.strip()
                    if not line:
                        continue
                    obj = json.loads(line)
                    text = obj.get("prompt") or obj.get("question") or obj.get("text") or ""
                    if str(text).strip():
                        prompts.append({
                            "id": str(obj.get("id", f"jsonl_{idx}")),
                            "domain": str(obj.get("domain", "custom")),
                            "prompt": str(text).strip(),
                        })

    if limit > 0:
        prompts = prompts[:limit]
    return prompts


def _default_stop_strings(arch: str) -> list[str]:
    if arch == "qwen4":
        return ["<|im_end|>", "<|endoftext|>"]
    if arch == "inkling2_loop":
        return ["<|content_model_end_sampling|>", "<|end_message|>"]
    return ["<|endoftext|>", "<|user|>", "<|observation|>"]


def _post_json(url: str, payload: dict[str, Any], *, api_key: str = "", timeout_s: float = 300.0) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def generate_ayot_traces_server(
    prompts: Sequence[str | dict[str, Any]],
    server_url: str,
    *,
    arch: str = "qwen4",
    effort: str | float | int | bool = "high",
    system_extra: str = "",
    max_new_tokens: int = 1024,
    temperature: float = 0.6,
    top_p: float = 0.95,
    stop: Sequence[str] | None = None,
    tokenizer: Any = None,
    api_key: str = "",
    timeout_s: float = 300.0,
    seed_base: int | None = None,
    min_think_chars: int = 20,
    min_answer_chars: int = 8,
    max_repeat_ratio: float = 0.45,
    require_thinking: bool | None = None,
) -> list[dict[str, Any]]:
    """Generate and filter self-authored AYOT CoT traces from a live `llama-server` via `/completion`."""
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch {arch!r}; choose from {SUPPORTED_ARCHES}")

    base_url = server_url.rstrip("/")
    stop_list = list(stop) if stop is not None else _default_stop_strings(arch)
    req_think = (not _is_effort_off(arch, effort)) if require_thinking is None else bool(require_thinking)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts):
        if isinstance(item, dict):
            pid = str(item.get("id", f"p{idx}"))
            domain = str(item.get("domain", "general"))
            raw_prompt = str(item["prompt"])
            tools = item.get("tools")
        else:
            pid = f"p{idx}"
            domain = "general"
            raw_prompt = str(item)
            tools = None

        formatted = format_ayot_prompt(
            raw_prompt, arch=arch, effort=effort, system_extra=system_extra, tools=tools,
        )
        payload: dict[str, Any] = {
            "prompt": formatted,
            "n_predict": int(max_new_tokens),
            "temperature": float(temperature),
            "top_p": float(top_p),
            "stop": stop_list,
            "stream": False,
            "return_tokens": True,
        }
        if seed_base is not None:
            payload["seed"] = int(seed_base + idx)

        t0 = time.time()
        data = _post_json(f"{base_url}/completion", payload, api_key=api_key, timeout_s=timeout_s)
        dt = time.time() - t0

        completion = str(data.get("content", ""))
        full_text = formatted + completion

        comp_ids: list[int] = []
        token_ids: list[int] = []
        if tokenizer is not None and hasattr(tokenizer, "encode"):
            token_ids = [int(t) for t in tokenizer.encode(full_text, add_special_tokens=False)]
            comp_ids = [int(t) for t in tokenizer.encode(completion, add_special_tokens=False)]
        else:
            raw_toks = data.get("tokens")
            if isinstance(raw_toks, list) and all(isinstance(t, int) for t in raw_toks):
                comp_ids = [int(t) for t in raw_toks]
            else:
                for entry in data.get("completion_probabilities") or []:
                    if "id" in entry:
                        comp_ids.append(int(entry["id"]))
            raw_ptoks = data.get("prompt_tokens")
            if isinstance(raw_ptoks, list) and all(isinstance(t, int) for t in raw_ptoks):
                token_ids = [int(t) for t in raw_ptoks] + comp_ids
            else:
                token_ids = list(comp_ids)

        valid, reason = filter_ayot_trace(
            completion,
            arch=arch,
            min_think_chars=min_think_chars,
            min_answer_chars=min_answer_chars,
            max_repeat_ratio=max_repeat_ratio,
            require_thinking=req_think,
        )
        results.append({
            "id": pid,
            "arch": arch,
            "domain": domain,
            "prompt": raw_prompt,
            "formatted_prompt": formatted,
            "completion": completion,
            "full_text": full_text,
            "token_ids": token_ids,
            "completion_token_ids": comp_ids,
            "new_tokens": len(comp_ids),
            "elapsed_s": round(dt, 3),
            "valid": bool(valid),
            "reason": reason,
        })
    return results


@torch.no_grad()
def generate_ayot_traces_local(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str | dict[str, Any]],
    *,
    arch: str = "qwen4",
    device: torch.device | None = None,
    max_new_tokens: int = 512,
    effort: str | float | int | bool = "high",
    system_extra: str = "",
    temperature: float = 0.0,
    top_p: float = 0.95,
    min_think_chars: int = 20,
    min_answer_chars: int = 8,
    max_repeat_ratio: float = 0.45,
    require_thinking: bool | None = None,
) -> list[dict[str, Any]]:
    """Generate and filter self-authored AYOT CoT traces from a local PyTorch teacher `model`."""
    if arch not in SUPPORTED_ARCHES:
        raise ValueError(f"Unsupported arch {arch!r}; choose from {SUPPORTED_ARCHES}")

    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    stop_ids: list[int] = []
    if hasattr(tokenizer, "convert_tokens_to_ids"):
        for s_tok in _default_stop_strings(arch):
            cid = tokenizer.convert_tokens_to_ids(s_tok)
            if isinstance(cid, int) and cid >= 0 and cid not in stop_ids:
                unk_id = getattr(tokenizer, "unk_token_id", None)
                if unk_id is None or cid != unk_id:
                    stop_ids.append(cid)
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_id, int) and eos_id >= 0 and eos_id not in stop_ids:
        stop_ids.append(eos_id)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if not isinstance(pad_id, int) or pad_id < 0:
        pad_id = eos_id if isinstance(eos_id, int) and eos_id >= 0 else 0

    req_think = (not _is_effort_off(arch, effort)) if require_thinking is None else bool(require_thinking)

    results: list[dict[str, Any]] = []
    for idx, item in enumerate(prompts):
        if isinstance(item, dict):
            pid = str(item.get("id", f"p{idx}"))
            domain = str(item.get("domain", "general"))
            raw_prompt = str(item["prompt"])
            tools = item.get("tools")
        else:
            pid = f"p{idx}"
            domain = "general"
            raw_prompt = str(item)
            tools = None

        formatted = format_ayot_prompt(
            raw_prompt, arch=arch, effort=effort, system_extra=system_extra, tools=tools,
        )
        enc = tokenizer(formatted, add_special_tokens=False, return_tensors="pt")
        input_ids = enc["input_ids"].to(device)

        gen_kwargs: dict[str, Any] = {
            "input_ids": input_ids,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": temperature > 0.0,
            "use_cache": True,
            "pad_token_id": pad_id,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)
        if stop_ids:
            gen_kwargs["eos_token_id"] = stop_ids

        t0 = time.time()
        out_ids = model.generate(**gen_kwargs)
        dt = time.time() - t0

        new_ids = out_ids[0, input_ids.shape[1] :]
        completion = tokenizer.decode(new_ids, skip_special_tokens=False)
        full_text = formatted + completion
        valid, reason = filter_ayot_trace(
            completion,
            arch=arch,
            min_think_chars=min_think_chars,
            min_answer_chars=min_answer_chars,
            max_repeat_ratio=max_repeat_ratio,
            require_thinking=req_think,
        )
        results.append({
            "id": pid,
            "arch": arch,
            "domain": domain,
            "prompt": raw_prompt,
            "formatted_prompt": formatted,
            "completion": completion,
            "full_text": full_text,
            "token_ids": out_ids[0].detach().cpu().tolist(),
            "completion_token_ids": new_ids.detach().cpu().tolist(),
            "new_tokens": int(new_ids.numel()),
            "elapsed_s": round(dt, 3),
            "valid": bool(valid),
            "reason": reason,
        })
    return results


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Multi-Architecture AYOT Self-Authored CoT Calibration Generator")
    ap.add_argument("--arch", default="qwen4", choices=list(SUPPORTED_ARCHES), help="Target MoE chat/thinking template")
    ap.add_argument("--server-url", default="", help="Live llama-server URL for zero-VRAM teacher rollouts")
    ap.add_argument("--model", default="", help="Local HuggingFace teacher model path (when --server-url is unset)")
    ap.add_argument("--tokenizer", default="", help="Optional tokenizer path for tokenizing --server-url traces")
    ap.add_argument("--api-key", default="", help="Optional Bearer token for --server-url")
    ap.add_argument("--out-pt", required=True, help="Output packed calibration tensor path (e.g. ayot_calib.pt)")
    ap.add_argument("--out-jsonl", default="", help="Optional path to save raw generated AYOT traces")
    ap.add_argument("--prompts-jsonl", default="", help="Optional extra JSONL prompts file")
    ap.add_argument("--no-builtin-prompts", action="store_true", help="Do not include built-in multi-domain seed prompts")
    ap.add_argument("--num-prompts", type=int, default=0, help="Limit total prompts (0=all)")
    ap.add_argument("--seq", type=int, default=2048, help="Target packed sequence length")
    ap.add_argument("--drop-short-frac", type=float, default=0.5, help="Drop trailing remainder shorter than frac * seq")
    ap.add_argument("--max-new-tokens", type=int, default=1024, help="Max generated tokens per trace")
    ap.add_argument("--effort", default="high", help="Reasoning effort ('off'|'low'|'high'|'xhigh' or float for Inkling)")
    ap.add_argument("--system-extra", default="", help="Optional extra system prompt instructions")
    ap.add_argument("--temperature", type=float, default=0.6, help="Sampling temperature (0=greedy)")
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--min-think-chars", type=int, default=20)
    ap.add_argument("--min-answer-chars", type=int, default=8)
    ap.add_argument("--max-repeat-ratio", type=float, default=0.45)
    ap.add_argument("--no-require-thinking", action="store_true")
    ap.add_argument("--timeout", type=float, default=300.0, help="HTTP request timeout in seconds for --server-url")
    ap.add_argument("--seed", type=int, default=1337)
    return ap


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if not args.server_url and not args.model:
        raise ValueError("Provide either --server-url (live llama-server) or --model (local HF checkpoint)")

    prompts = build_ayot_seed_prompts(
        prompts_jsonl=args.prompts_jsonl or None,
        include_builtins=not bool(args.no_builtin_prompts),
        limit=int(args.num_prompts),
    )
    if not prompts:
        raise RuntimeError("No prompts available to generate AYOT calibration traces")

    req_think = False if args.no_require_thinking else (not _is_effort_off(args.arch, args.effort))
    tok = None

    if args.server_url:
        tok_path = args.tokenizer or args.model
        if tok_path:
            from transformers import AutoTokenizer

            tok = AutoTokenizer.from_pretrained(tok_path)
        print(
            f"[AYOT:{args.arch}] Generating {len(prompts)} traces via server {args.server_url} (effort={args.effort})...",
            flush=True,
        )
        traces = generate_ayot_traces_server(
            prompts,
            args.server_url,
            arch=args.arch,
            effort=args.effort,
            system_extra=args.system_extra,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            tokenizer=tok,
            api_key=args.api_key,
            timeout_s=args.timeout,
            seed_base=args.seed,
            min_think_chars=args.min_think_chars,
            min_answer_chars=args.min_answer_chars,
            max_repeat_ratio=args.max_repeat_ratio,
            require_thinking=req_think,
        )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        tok = AutoTokenizer.from_pretrained(args.tokenizer or args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype).to(device)
        model.eval()
        print(
            f"[AYOT:{args.arch}] Generating {len(prompts)} traces locally from {args.model} (effort={args.effort})...",
            flush=True,
        )
        traces = generate_ayot_traces_local(
            model,
            tok,
            prompts,
            arch=args.arch,
            device=device,
            max_new_tokens=args.max_new_tokens,
            effort=args.effort,
            system_extra=args.system_extra,
            temperature=args.temperature,
            top_p=args.top_p,
            min_think_chars=args.min_think_chars,
            min_answer_chars=args.min_answer_chars,
            max_repeat_ratio=args.max_repeat_ratio,
            require_thinking=req_think,
        )

    valid_traces = [t for t in traces if t["valid"]]
    print(
        f"[AYOT:{args.arch}] Kept {len(valid_traces)}/{len(traces)} valid CoT traces "
        f"(rejected={len(traces) - len(valid_traces)})",
        flush=True,
    )

    if args.out_jsonl:
        out_j = Path(args.out_jsonl)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        with out_j.open("w", encoding="utf-8") as fh:
            for t in traces:
                row = {k: v for k, v in t.items() if k != "token_ids"}
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    tok_seqs = [t["token_ids"] for t in valid_traces if t.get("token_ids")]
    eos_id = getattr(tok, "eos_token_id", None) if tok is not None else None
    pad_id = getattr(tok, "pad_token_id", None) if tok is not None else None
    if not isinstance(pad_id, int) or pad_id < 0:
        pad_id = eos_id if isinstance(eos_id, int) and eos_id >= 0 else 0
    packed = pack_ayot_sequences(
        tok_seqs,
        args.seq,
        eos_token_id=eos_id if isinstance(eos_id, int) and eos_id >= 0 else None,
        pad_token_id=pad_id,
        drop_short_frac=args.drop_short_frac,
    )

    out_pt = Path(args.out_pt)
    out_pt.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_pt.with_suffix(".pt.tmp")
    torch.save(packed, tmp)
    os.replace(tmp, out_pt)
    print(f"[AYOT:{args.arch}] Saved packed calibration tensor {tuple(packed.shape)} -> {out_pt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
