#!/usr/bin/env python3
"""Automated Execution-Based Coding & Tool-Call Benchmark for LittleBit GGUF models via llama-server.

Ported from littlebit-biteme/scripts/eval_coding_suite.py + GLM-5.3 structured tool-call verification.
Why: PPL alone hides compressed-MoE regressions (e.g. Qwen4 2.5 bpw hit 1.17x teacher code PPL yet scored
0/6 on multi-turn coding due to small syntax bugs and weak stop-token behavior). This suite evaluates
Pass@1, Agentic Pass@K (multi-turn self-correction), structured JSON tool calling, and tok/s directly
against a running `llama-server` OpenAI-compatible endpoint.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import textwrap
import time
import urllib.request
from dataclasses import dataclass
from typing import List, Optional


@dataclass
class TaskSpec:
    id: str
    title: str
    category: str
    prompt: str
    tests: str
    kind: str = "python"  # "python" | "json_tool"


MINI_ROUTER_BUGGY = textwrap.dedent('''\
    from dataclasses import dataclass, field
    from typing import Any, Callable, Dict, List, Optional, Tuple

    @dataclass
    class Request:
        method: str
        path: str
        headers: Dict[str, str] = field(default_factory=dict)
        body: Optional[str] = None
        params: Dict[str, str] = field(default_factory=dict)
        query: Dict[str, str] = field(default_factory=dict)

    @dataclass
    class Response:
        status: int
        body: Any
        headers: Dict[str, str] = field(default_factory=dict)

    class MiniRouter:
        def __init__(self):
            self._routes: List[Tuple[str, List[str], Callable]] = []
            self._middlewares: List[Callable] = []

        def use(self, mw: Callable) -> None:
            self._middlewares.append(mw)

        def add_route(self, method: str, pattern: str, handler: Callable) -> None:
            parts = [p for p in pattern.strip("/").split("/") if p]
            self._routes.append((method, parts, handler))

        def _parse_path_and_query(self, raw_path: str) -> Tuple[List[str], Dict[str, str]]:
            query: Dict[str, str] = {}
            if "?" in raw_path:
                path_only, qs = raw_path.split("?", 1)
                for pair in qs.split("&"):
                    if "=" in pair:
                        k, v = pair.split("=", 1)
                        query[k] = v
            else:
                path_only = raw_path
            parts = [p for p in path_only.strip("/").split("/") if p]
            return parts, query

        def _match(self, route_parts: List[str], req_parts: List[str]) -> Optional[Dict[str, str]]:
            if len(route_parts) != len(req_parts):
                return None
            params: Dict[str, str] = {}
            for rp, p in zip(route_parts, req_parts):
                if rp.startswith(":"):
                    params[rp[1:]] = p
                elif rp != p:
                    return None
            return params

        def dispatch(self, req: Request) -> Response:
            req_parts, query = self._parse_path_and_query(req.path)
            req.query = query
            matched_handler = None
            matched_params: Dict[str, str] = {}
            path_matched_other_method = False
            for method, rparts, handler in self._routes:
                params = self._match(rparts, req_parts)
                if params is not None:
                    if method == req.method:
                        matched_handler = handler
                        matched_params = params
                        break
                    else:
                        path_matched_other_method = True
            if matched_handler is None:
                if path_matched_other_method:
                    return Response(405, "Method Not Allowed")
                return Response(404, "Not Found")
            req.params = matched_params
            call = matched_handler
            for mw in self._middlewares:
                prev = call
                call = lambda r, _mw=mw, _nxt=prev: _mw(r, _nxt)
            return call(req)
''')


TASKS: List[TaskSpec] = [
    TaskSpec(
        id="lru_ttl_cache",
        title="O(1) LRU Cache with TTL Expiration",
        category="algorithms",
        prompt=textwrap.dedent("""\
            Write a self-contained Python module implementing `TTLLRUCache`:
            - `__init__(self, capacity: int, clock=None)`: `capacity >= 1`, `clock` returns float seconds (default `time.monotonic`).
            - `put(self, key, value, ttl: float | None = None) -> None`: inserts/updates `key` with optional `ttl`; if `ttl <= 0`, key is immediately expired and not stored; before evicting LRU at capacity, purge expired keys first.
            - `get(self, key, default=None)`: returns value if present and unexpired (refreshing recency), else removes if expired and returns `default`.
            - `delete(self, key) -> bool`: removes key if present and unexpired.
            - `__len__(self) -> int`: count of currently unexpired keys.
            Return ONLY a single ```python code block.
        """),
        tests=textwrap.dedent("""\
            now = [100.0]
            c = TTLLRUCache(2, clock=lambda: now[0])
            c.put("a", 1, ttl=10.0); c.put("b", 2, ttl=20.0)
            assert len(c) == 2 and c.get("a") == 1
            c.put("c", 3)
            assert c.get("b") is None and c.get("a") == 1 and c.get("c") == 3
            now[0] = 111.0
            assert c.get("a", "MISS") == "MISS" and len(c) == 1
            c.put("d", 4, ttl=5.0); now[0] = 117.0; c.put("e", 5)
            assert c.get("c") == 3 and c.get("e") == 5
            assert c.delete("c") is True and c.delete("c") is False
            c.put("z", 9, ttl=0.0); assert c.get("z") is None
            print("ALL_TESTS_PASSED")
        """),
    ),
    TaskSpec(
        id="expr_evaluator",
        title="Recursive-Descent Expression & Assignment Evaluator",
        category="parsing",
        prompt=textwrap.dedent("""\
            Write a self-contained Python module implementing `Evaluator` (no built-in `eval`, `exec`, or `ast.parse`):
            - `eval(self, expr: str) -> float` supporting floats/ints, identifiers, right-associative `ident = expr`,
              binary `+`, `-`, `*`, `/`, right-associative `^`, unary `+`/`-` (`-2^2 == -4`, `2^-3 == 0.125`), and `(...)`.
            - Raise `ValueError` on syntax errors, unknown variables, or division by zero.
            Return ONLY a single ```python code block.
        """),
        tests=textwrap.dedent("""\
            import math
            ev = Evaluator()
            assert math.isclose(ev.eval("2 + 3 * 4"), 14.0)
            assert math.isclose(ev.eval("2 ^ 3 ^ 2"), 512.0)
            assert math.isclose(ev.eval("-2 ^ 2"), -4.0)
            assert math.isclose(ev.eval("2 ^ -3"), 0.125)
            assert math.isclose(ev.eval("a = b = 3 + 1"), 4.0)
            assert math.isclose(ev.eval("a + b"), 8.0)
            for bad in ["1 / 0", "unknown + 1", "2 + * 3", "(1 + 2", "1 2"]:
                try:
                    ev.eval(bad); raise AssertionError(bad)
                except ValueError:
                    pass
            print("ALL_TESTS_PASSED")
        """),
    ),
    TaskSpec(
        id="dag_scheduler",
        title="DAG Task Scheduler with Critical Path & Cycle Detection",
        category="algorithms",
        prompt=textwrap.dedent("""\
            Write a self-contained Python module implementing `schedule_tasks(tasks)`:
            - Each task dict has `"id"`, `"duration"` (>= 0), `"deps"` (list[str]).
            - Raise `ValueError` on unknown deps or cycles.
            - Return dict with `"order"` (lexicographically smallest topological order), `"earliest_start"`,
              `"earliest_finish"`, `"makespan"`, `"critical_path"`.
            Return ONLY a single ```python code block.
        """),
        tests=textwrap.dedent("""\
            res = schedule_tasks([
                {"id": "build", "duration": 4, "deps": ["fetch"]},
                {"id": "fetch", "duration": 2, "deps": []},
                {"id": "lint",  "duration": 3, "deps": ["fetch"]},
                {"id": "test",  "duration": 5, "deps": ["build", "lint"]},
                {"id": "docs",  "duration": 1, "deps": []},
            ])
            assert res["order"] == ["docs", "fetch", "build", "lint", "test"]
            assert res["makespan"] == 11 and res["critical_path"] == ["fetch", "build", "test"]
            assert schedule_tasks([])["makespan"] == 0
            try:
                schedule_tasks([{"id": "a", "duration": 1, "deps": ["b"]}, {"id": "b", "duration": 1, "deps": ["a"]}])
                raise AssertionError("cycle")
            except ValueError:
                pass
            print("ALL_TESTS_PASSED")
        """),
    ),
    TaskSpec(
        id="transactional_kv",
        title="Nested Transactional Key-Value Store",
        category="systems",
        prompt=textwrap.dedent("""\
            Write a self-contained Python module implementing `TransactionalKV` with `set`, `get`, `delete`,
            `count(value)`, `begin`, `rollback`, `commit` supporting arbitrarily nested transactions.
            Return ONLY a single ```python code block.
        """),
        tests=textwrap.dedent("""\
            kv = TransactionalKV()
            kv.set("a", 10); kv.set("b", 10)
            assert kv.count(10) == 2 and kv.rollback() is False and kv.commit() is False
            kv.begin(); kv.set("a", 20); kv.begin(); assert kv.delete("b") is True and kv.count(10) == 0
            assert kv.rollback() is True and kv.get("b") == 10 and kv.count(10) == 1
            kv.begin(); kv.delete("b"); assert kv.commit() is True and kv.rollback() is True
            assert kv.get("a") == 10 and kv.get("b") == 10 and kv.count(10) == 2
            print("ALL_TESTS_PASSED")
        """),
    ),
    TaskSpec(
        id="long_context_router_fix",
        title="Long-Context Bugfix & Feature Extension (MiniRouter)",
        category="long_context_refactor",
        prompt=textwrap.dedent(f"""\
            Fix 3 bugs and add wildcard `*name` support in `MiniRouter`:
            ```python
            {MINI_ROUTER_BUGGY}
            ```
            1. Normalize HTTP methods to uppercase in `add_route` and `dispatch`.
            2. Prefer more static segments over `:param`, and support trailing `*name` wildcard (lowest specificity).
            3. Execute middlewares FIFO on the way in, LIFO on the way out.
            4. Reset `Request.params` and `Request.query` on every dispatch.
            Return ONLY a single ```python code block.
        """),
        tests=textwrap.dedent("""\
            r = MiniRouter(); trace = []
            def mw1(req, nxt): trace.append("1_in"); resp = nxt(req); trace.append("1_out"); return resp
            def mw2(req, nxt): trace.append("2_in"); resp = nxt(req); trace.append("2_out"); return resp
            r.use(mw1); r.use(mw2)
            r.add_route("get", "/users/:id", lambda req: Response(200, f"id={req.params['id']}"))
            r.add_route("GET", "/users/me", lambda req: Response(200, "me"))
            r.add_route("GET", "/files/*filepath", lambda req: Response(200, f"file={req.params['filepath']}"))
            assert r.dispatch(Request("get", "/users/me")).body == "me"
            assert trace == ["1_in", "2_in", "2_out", "1_out"]
            assert r.dispatch(Request("GET", "/files/a/b.txt")).body == "file=a/b.txt"
            print("ALL_TESTS_PASSED")
        """),
    ),
    TaskSpec(
        id="retry_job_queue",
        title="Dependency-Aware Job Queue with Retries & Dead-Letter Queue",
        category="systems",
        prompt=textwrap.dedent("""\
            Write a self-contained Python module implementing `JobQueue` with `__init__(clock=None)`,
            `submit(job_id, fn, deps=None, max_retries=0, retry_delay=0.0)`, `step() -> list[str]`
            (single wave per call in FIFO order), `status(job_id)`, `result(job_id)`, `dead_letters()`.
            Return ONLY a single ```python code block.
        """),
        tests=textwrap.dedent("""\
            now = [0.0]; q = JobQueue(clock=lambda: now[0]); tries = {"a": 0}
            def ja():
                tries["a"] += 1
                if tries["a"] < 2: raise RuntimeError("transient")
                return 42
            q.submit("a", ja, max_retries=2, retry_delay=5.0)
            q.submit("b", lambda: q.result("a") + 8, deps=["a"])
            q.submit("c", lambda: (_ for _ in ()).throw(ValueError("bad")), max_retries=0)
            assert q.step() == ["a", "c"] and q.status("c") == "dead" and q.dead_letters() == ["c"]
            now[0] = 5.0
            assert q.step() == ["a"] and q.step() == ["b"] and q.result("b") == 50
            print("ALL_TESTS_PASSED")
        """),
    ),
    TaskSpec(
        id="tool_call_json",
        title="Structured JSON Tool Call Emission",
        category="tool_use",
        kind="json_tool",
        prompt=textwrap.dedent("""\
            Emit ONLY a single valid JSON object (no prose) calling the tool `search_files` with
            arguments `{"pattern": "*.py", "path": "scripts", "max_results": 25}` in the schema:
            `{"name": "...", "arguments": {...}}`.
        """),
        tests="",
    ),
]


def extract_python_code(text: str) -> str:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", cleaned, flags=re.DOTALL)
    if blocks:
        return max(blocks, key=len).strip()
    return cleaned


def validate_tool_json(text: str) -> tuple[bool, str]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    m = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not m:
        return False, "No JSON object found"
    try:
        obj = json.loads(m.group(0))
    except Exception as e:
        return False, f"Invalid JSON: {e}"
    args = obj.get("arguments", {})
    ok = (
        obj.get("name") == "search_files"
        and isinstance(args, dict)
        and args.get("pattern") == "*.py"
        and args.get("path") == "scripts"
        and args.get("max_results") == 25
    )
    return ok, json.dumps(obj)


def run_code_with_tests(code: str, tests: str, timeout: float = 10.0) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as f:
        f.write(code + "\n\n# === TESTS ===\n" + tests + "\n")
        path = f.name
    try:
        proc = subprocess.run([sys.executable, path], capture_output=True, text=True, timeout=timeout)
        ok = proc.returncode == 0 and "ALL_TESTS_PASSED" in proc.stdout
        return ok, (proc.stdout + "\n" + proc.stderr).strip()[-1500:]
    except subprocess.TimeoutExpired:
        return False, "TIMEOUT"
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def chat_complete(base_url: str, messages: list, max_tokens: int, temperature: float, no_think: bool = False) -> tuple[str, dict]:
    payload = {"model": "local", "messages": messages, "max_tokens": max_tokens, "temperature": temperature, "top_p": 0.95}
    if no_think:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg_obj = body["choices"][0]["message"]
    msg = msg_obj.get("content") or msg_obj.get("reasoning_content") or ""
    usage = body.get("usage", {})
    usage["wall_s"] = round(dt, 3)
    comp = usage.get("completion_tokens", 0)
    usage["tok_per_s"] = round(comp / dt, 2) if dt > 0 and comp > 0 else 0.0
    return msg, usage


def evaluate_endpoint(
    base_url: str,
    *,
    max_turns: int = 3,
    max_tokens: int = 2048,
    temperature: float = 0.2,
    no_think: bool = False,
    log=print,
) -> dict:
    """Run all TASKS against an OpenAI-compatible chat endpoint and return a summary dict."""
    sys_prompt = (
        "You are an expert software engineer. Write clean, bug-free, self-contained Python 3 code "
        "or exact JSON matching every requirement."
    )
    if no_think:
        sys_prompt += " /no_think"

    results, pass1, passk, tool_pass, total_tok, total_s = [], 0, 0, 0, 0, 0.0
    for task in TASKS:
        if log:
            log(f"\n=== [{task.id}] {task.title} ===", flush=True)
        messages = [{"role": "system", "content": sys_prompt}, {"role": "user", "content": task.prompt}]
        passed_turn: Optional[int] = None
        last_err, turn_logs = "", []
        for turn in range(1, max_turns + 1):
            reply, usage = chat_complete(base_url, messages, max_tokens, temperature, no_think)
            if task.kind == "json_tool":
                ok, out = validate_tool_json(reply)
            else:
                ok, out = run_code_with_tests(extract_python_code(reply), task.tests)
            total_tok += usage.get("completion_tokens", 0)
            total_s += usage.get("wall_s", 0.0)
            turn_logs.append({"turn": turn, "passed": ok, "usage": usage, "output_tail": out[-400:]})
            if log:
                log(f"  turn {turn}: {'PASS' if ok else 'FAIL'} ({usage.get('completion_tokens', 0)} tok, {usage.get('tok_per_s', 0)} tok/s)", flush=True)
            if ok:
                passed_turn = turn
                break
            last_err = out
            messages.append({"role": "assistant", "content": reply})
            messages.append({"role": "user", "content": f"Failed verification:\n```\n{out[-1000:]}\n```\nFix and return the corrected solution."})
        if passed_turn == 1:
            pass1 += 1
        if passed_turn is not None:
            passk += 1
            if task.kind == "json_tool":
                tool_pass += 1
        results.append({"id": task.id, "title": task.title, "category": task.category,
                        "passed_turn": passed_turn, "turns": turn_logs, "last_error": "" if passed_turn else last_err[-500:]})

    return {
        "total_tasks": len(TASKS),
        "pass1": pass1,
        "pass_k": passk,
        "pass_at_1": pass1,
        "pass_at_k": passk,
        "tool_json_pass": tool_pass,
        "max_turns": max_turns,
        "pass_at_1_rate": round(pass1 / len(TASKS), 4),
        "pass_at_k_rate": round(passk / len(TASKS), 4),
        "avg_tok_per_s": round(total_tok / total_s, 2) if total_s > 0 else 0.0,
        "tasks": results,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:8080")
    ap.add_argument("--max-turns", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--no-think", action="store_true")
    ap.add_argument("--out-json", default="coding_eval_results.json")
    args = ap.parse_args(argv)

    summary = evaluate_endpoint(
        args.base_url,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        no_think=args.no_think,
    )
    with open(args.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSUMMARY: Pass@1 = {summary['pass_at_1']}/{len(TASKS)}, Pass@{args.max_turns} = {summary['pass_at_k']}/{len(TASKS)}, avg = {summary['avg_tok_per_s']:.1f} tok/s", flush=True)


if __name__ == "__main__":
    main()
