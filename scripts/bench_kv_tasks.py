#!/usr/bin/env python3
"""Sandboxed multi-file Python & C++17 repository tasks for bench_kv_realworld.py.

Each task builds an isolated temporary git repository with realistic multi-file
codebase context (target source files, sibling reference modules, docs, and a
deterministic test suite). Every task is guaranteed to FAIL on the buggy initial
checkout and PASS once fixed.
"""
from __future__ import annotations

import subprocess
import tempfile
import textwrap
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RepoTask:
    task_id: str
    lang: str  # "python" | "cpp"
    title: str
    prompt: str
    files: dict[str, str]
    test_cmd: list[str]
    target_files: list[str]


def _make_sibling_docs(domain: str, modules: list[str], count: int = 4) -> dict[str, str]:
    """Generate realistic multi-file codebase context so KV grows organically (8K-32K+)."""
    docs: dict[str, str] = {}
    arch_lines = [
        f"# {domain} Architecture & Operational Notes",
        "",
        "## Module Inventory",
    ]
    for idx, mod in enumerate(modules):
        arch_lines.append(f"- `{mod}`: Component {idx + 1} responsible for deterministic state transitions.")
    arch_lines.extend([
        "",
        "## Invariants & Error Handling Policy",
        "1. All public interfaces must remain backwards-compatible with existing test callers.",
        "2. Boundary conditions (empty inputs, exact capacity, wrap-around indices, stale entries) must be explicit.",
        "3. Never swallow validation errors silently; raise documented exceptions or return error codes.",
        "",
        "## Historical Incident Notes",
    ])
    for i in range(1, 28):
        arch_lines.append(
            f"### INC-{2024 + (i % 3)}-{i:03d}: Edge-case regression in {modules[i % len(modules)]}\n"
            f"- Observed under sustained load after {i * 137} operations when input length hit {64 * (i % 7 + 1)}.\n"
            f"- Root cause was an off-by-one boundary check coupled with stale cached metadata.\n"
            f"- Remediation: added regression assertions verifying exact ordering, idempotency, and cleanup.\n"
        )
    docs["docs/ARCHITECTURE.md"] = "\n".join(arch_lines) + "\n"

    for c in range(count):
        mod_name = f"src/support_{c:02d}.py" if domain.endswith("(Python)") else f"src/support_{c:02d}.hpp"
        lines = [f"# Support module {c} for {domain}" if mod_name.endswith(".py") else f"// Support header {c} for {domain}"]
        if mod_name.endswith(".py"):
            lines.append("from typing import Dict, List, Tuple\n")
            for k in range(18):
                lines.append(
                    f"def helper_{c}_{k}(items: List[int], offset: int = {k + 1}) -> Dict[str, int]:\n"
                    f"    \"\"\"Deterministic diagnostic summary helper {c}.{k} for telemetry pipelines.\"\"\"\n"
                    f"    total = sum(v + offset for v in items)\n"
                    f"    peak = max(items) if items else 0\n"
                    f"    return {{'count': len(items), 'total': total, 'peak': peak, 'tag': {c * 100 + k}}}\n"
                )
        else:
            lines.append("#pragma once\n#include <cstdint>\n#include <vector>\n")
            lines.append(f"namespace support_{c} {{")
            for k in range(18):
                lines.append(
                    f"inline uint64_t diag_checksum_{c}_{k}(const std::vector<uint32_t>& data) {{\n"
                    f"    uint64_t acc = {0x9e3779b97f4a7c15 ^ (c * 997 + k)};\n"
                    f"    for (uint32_t x : data) acc = (acc * 1315423911ULL) ^ (x + {k + 1});\n"
                    f"    return acc;\n"
                    f"}}"
                )
            lines.append(f"}} // namespace support_{c}")
        docs[mod_name] = "\n".join(lines) + "\n"
    return docs


def build_repo_tasks() -> list[RepoTask]:
    tasks: list[RepoTask] = []

    # 1. Python: HTTP Mini-Router (path params + middleware short-circuit + query decode)
    t1_files = {
        "src/__init__.py": "",
        "src/types.py": textwrap.dedent("""\
            from dataclasses import dataclass, field
            from typing import Any, Dict, Optional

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
        """),
        "src/router.py": textwrap.dedent("""\
            from typing import Callable, List, Tuple
            from urllib.parse import unquote_plus
            from src.types import Request, Response

            class MiniRouter:
                def __init__(self) -> None:
                    self._routes: List[Tuple[str, List[str], Callable[[Request], Response]]] = []
                    self._middlewares: List[Callable[[Request, Callable[[Request], Response]], Response]] = []

                def use(self, mw: Callable[[Request, Callable[[Request], Response]], Response]) -> None:
                    self._middlewares.append(mw)

                def add_route(self, method: str, pattern: str, handler: Callable[[Request], Response]) -> None:
                    parts = [p for p in pattern.strip("/").split("/") if p]
                    self._routes.append((method.upper(), parts, handler))

                def _parse_query(self, raw_path: str) -> Tuple[str, dict]:
                    if "?" not in raw_path:
                        return raw_path, {}
                    path, qs = raw_path.split("?", 1)
                    query = {}
                    for pair in qs.split("&"):
                        if not pair:
                            continue
                        if "=" in pair:
                            k, v = pair.split("=", 1)
                            # BUG: forgot to URL-decode keys/values
                            query[k] = v
                        else:
                            query[pair] = ""
                    return path, query

                def _match(self, method: str, path: str):
                    req_parts = [p for p in path.strip("/").split("/") if p]
                    for r_method, r_parts, handler in self._routes:
                        if r_method != method.upper() or len(r_parts) != len(req_parts):
                            continue
                        params = {}
                        matched = True
                        for rp, qp in zip(r_parts, req_parts):
                            if rp.startswith(":"):
                                # BUG: strips ':' incorrectly and forgets unquote
                                params[rp] = qp
                            elif rp != qp:
                                matched = False
                                break
                        if matched:
                            return handler, params
                    return None, {}

                def dispatch(self, req: Request) -> Response:
                    clean_path, query = self._parse_query(req.path)
                    req.query = query
                    handler, params = self._match(req.method, clean_path)
                    req.params = params

                    def final_handler(r: Request) -> Response:
                        if handler is None:
                            return Response(404, {"error": "not found"})
                        return handler(r)

                    # BUG: runs middlewares in reverse registration order
                    chain = final_handler
                    for mw in self._middlewares:
                        prev = chain
                        chain = lambda r, m=mw, nxt=prev: m(r, nxt)
                    return chain(req)
        """),
        "tests/test_router.py": textwrap.dedent("""\
            import unittest
            from src.router import MiniRouter
            from src.types import Request, Response

            class TestRouter(unittest.TestCase):
                def test_path_params_and_query_decode(self):
                    r = MiniRouter()
                    r.add_route("GET", "/users/:user_id/files/:name", lambda req: Response(200, {"params": req.params, "query": req.query}))
                    resp = r.dispatch(Request("GET", "/users/42/files/my%20doc.txt?q=hello+world&flag"))
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.body["params"], {"user_id": "42", "name": "my doc.txt"})
                    self.assertEqual(resp.body["query"], {"q": "hello world", "flag": ""})

                def test_middleware_order_and_short_circuit(self):
                    r = MiniRouter()
                    trace = []
                    def mw1(req, nxt):
                        trace.append("mw1_before")
                        if req.headers.get("X-Block") == "1":
                            return Response(403, "blocked")
                        res = nxt(req)
                        trace.append("mw1_after")
                        return res
                    def mw2(req, nxt):
                        trace.append("mw2_before")
                        res = nxt(req)
                        trace.append("mw2_after")
                        return res
                    r.use(mw1)
                    r.use(mw2)
                    r.add_route("GET", "/ping", lambda req: Response(200, "pong"))
                    resp = r.dispatch(Request("GET", "/ping"))
                    self.assertEqual(resp.status, 200)
                    self.assertEqual(resp.body, "pong")
                    self.assertEqual(trace, ["mw1_before", "mw2_before", "mw2_after", "mw1_after"])
                    trace.clear()
                    blocked = r.dispatch(Request("GET", "/ping", headers={"X-Block": "1"}))
                    self.assertEqual(blocked.status, 403)
                    self.assertEqual(trace, ["mw1_before"])
        """),
    }
    t1_files.update(_make_sibling_docs("HTTP MiniRouter (Python)", ["src/types.py", "src/router.py"]))
    tasks.append(RepoTask(
        task_id="py_router_params",
        lang="python",
        title="Fix MiniRouter path param extraction, URL decoding, and middleware ordering",
        prompt="The unit tests in `tests/test_router.py` are failing. Inspect the codebase, fix all bugs in `src/router.py`, and verify with `run_tests`.",
        files=t1_files,
        test_cmd=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        target_files=["src/router.py"],
    ))

    # 2. Python: LRU Cache with per-key TTL
    t2_files = {
        "src/__init__.py": "",
        "src/cache.py": textwrap.dedent("""\
            from collections import OrderedDict
            from typing import Any, Callable, Optional, Tuple

            class TTLLRUCache:
                def __init__(self, capacity: int, clock: Callable[[], float]) -> None:
                    if capacity <= 0:
                        raise ValueError("capacity must be positive")
                    self.capacity = capacity
                    self._clock = clock
                    self._data: OrderedDict[str, Tuple[Any, Optional[float]]] = OrderedDict()

                def _purge_expired(self) -> None:
                    now = self._clock()
                    expired = [k for k, (_, exp) in self._data.items() if exp is not None and now > exp]
                    for k in expired:
                        del self._data[k]

                def get(self, key: str, default: Any = None) -> Any:
                    if key not in self._data:
                        return default
                    val, exp = self._data[key]
                    now = self._clock()
                    if exp is not None and now >= exp:
                        del self._data[key]
                        return default
                    # BUG: forgets move_to_end(key) on hit
                    return val

                def put(self, key: str, value: Any, ttl: Optional[float] = None) -> None:
                    # BUG: does not purge expired entries before checking capacity
                    exp = (self._clock() + ttl) if ttl is not None else None
                    if key in self._data:
                        self._data[key] = (value, exp)
                        self._data.move_to_end(key)
                        return
                    if len(self._data) >= self.capacity:
                        self._data.popitem(last=False)
                    self._data[key] = (value, exp)

                def __len__(self) -> int:
                    # BUG: counts expired keys because _purge_expired uses strict '>' instead of '>=' and isn't called
                    return len(self._data)
        """),
        "tests/test_cache.py": textwrap.dedent("""\
            import unittest
            from src.cache import TTLLRUCache

            class TestCache(unittest.TestCase):
                def test_lru_touch_on_get(self):
                    t = [100.0]
                    c = TTLLRUCache(2, clock=lambda: t[0])
                    c.put("a", 1)
                    c.put("b", 2)
                    self.assertEqual(c.get("a"), 1)
                    c.put("c", 3)
                    self.assertEqual(c.get("a"), 1)
                    self.assertIsNone(c.get("b"))
                    self.assertEqual(c.get("c"), 3)

                def test_ttl_boundary_and_eviction_reuse(self):
                    t = [10.0]
                    c = TTLLRUCache(2, clock=lambda: t[0])
                    c.put("short", 10, ttl=5.0)
                    c.put("long", 20, ttl=50.0)
                    t[0] = 15.0
                    self.assertEqual(len(c), 1)
                    self.assertIsNone(c.get("short"))
                    c.put("fresh", 30)
                    self.assertEqual(c.get("long"), 20)
                    self.assertEqual(c.get("fresh"), 30)
                    self.assertEqual(len(c), 2)
        """),
    }
    t2_files.update(_make_sibling_docs("TTLLRUCache (Python)", ["src/cache.py"]))
    tasks.append(RepoTask(
        task_id="py_lru_ttl",
        lang="python",
        title="Fix TTLLRUCache recency update and TTL expiration boundary",
        prompt="The tests in `tests/test_cache.py` are failing. Inspect `src/cache.py`, fix all LRU/TTL bugs, and verify tests pass.",
        files=t2_files,
        test_cmd=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        target_files=["src/cache.py"],
    ))

    # 3. Python: DAG Task Scheduler
    t3_files = {
        "src/__init__.py": "",
        "src/scheduler.py": textwrap.dedent("""\
            import heapq
            from typing import Dict, Iterable, List, Set

            class CycleError(ValueError):
                pass

            class DAGScheduler:
                def __init__(self) -> None:
                    self._deps: Dict[str, Set[str]] = {}
                    self._priority: Dict[str, int] = {}

                def add_task(self, name: str, deps: Iterable[str] = (), priority: int = 0) -> None:
                    self._deps.setdefault(name, set()).update(deps)
                    self._priority[name] = priority
                    for d in deps:
                        self._deps.setdefault(d, set())
                        self._priority.setdefault(d, 0)

                def plan(self) -> List[str]:
                    indeg = {n: len(ds) for n, ds in self._deps.items()}
                    rev: Dict[str, List[str]] = {n: [] for n in self._deps}
                    for n, ds in self._deps.items():
                        for d in ds:
                            rev[d].append(n)
                    # BUG: uses min-heap on priority instead of higher-priority-first, and doesn't tie-break lexicographically
                    heap = [(self._priority[n], n) for n, deg in indeg.items() if deg == 0]
                    heapq.heapify(heap)
                    order: List[str] = []
                    while heap:
                        _, cur = heapq.heappop(heap)
                        order.append(cur)
                        for nxt in rev[cur]:
                            indeg[nxt] -= 1
                            if indeg[nxt] == 0:
                                heapq.heappush(heap, (self._priority[nxt], nxt))
                    # BUG: silently returns partial list on cycle instead of raising CycleError
                    return order
        """),
        "tests/test_scheduler.py": textwrap.dedent("""\
            import unittest
            from src.scheduler import CycleError, DAGScheduler

            class TestScheduler(unittest.TestCase):
                def test_diamond_and_priority_ordering(self):
                    s = DAGScheduler()
                    s.add_task("build", deps=["compile_a", "compile_b"], priority=1)
                    s.add_task("compile_a", deps=["fetch"], priority=5)
                    s.add_task("compile_b", deps=["fetch"], priority=10)
                    s.add_task("fetch", deps=[], priority=1)
                    s.add_task("lint", deps=["fetch"], priority=10)
                    self.assertEqual(s.plan(), ["fetch", "compile_b", "lint", "compile_a", "build"])

                def test_cycle_raises(self):
                    s = DAGScheduler()
                    s.add_task("a", deps=["b"])
                    s.add_task("b", deps=["c"])
                    s.add_task("c", deps=["a"])
                    with self.assertRaises(CycleError):
                        s.plan()
        """),
    }
    t3_files.update(_make_sibling_docs("DAGScheduler (Python)", ["src/scheduler.py"]))
    tasks.append(RepoTask(
        task_id="py_dag_sched",
        lang="python",
        title="Fix DAGScheduler priority ordering and cycle detection",
        prompt="Fix `src/scheduler.py` so `tests/test_scheduler.py` passes completely.",
        files=t3_files,
        test_cmd=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        target_files=["src/scheduler.py"],
    ))

    # 4. Python: Write-Ahead Log KV Store with CRC32 recovery & compaction
    t4_files = {
        "src/__init__.py": "",
        "src/wal.py": textwrap.dedent("""\
            import struct
            import zlib
            from pathlib import Path
            from typing import Dict, Optional

            OP_PUT = 1
            OP_DEL = 2
            HDR_FMT = "<IBII"  # crc32, op, key_len, val_len
            HDR_SIZE = struct.calcsize(HDR_FMT)

            class WALStore:
                def __init__(self, path: str) -> None:
                    self.path = Path(path)
                    self._kv: Dict[str, bytes] = {}
                    if self.path.exists():
                        self._recover()

                def _encode(self, op: int, key: bytes, val: bytes) -> bytes:
                    body = struct.pack("<BII", op, len(key), len(val)) + key + val
                    crc = zlib.crc32(body) & 0xFFFFFFFF
                    return struct.pack("<I", crc) + body

                def _recover(self) -> None:
                    raw = self.path.read_bytes()
                    pos = 0
                    while pos + HDR_SIZE <= len(raw):
                        crc, op, klen, vlen = struct.unpack_from(HDR_FMT, raw, pos)
                        end = pos + HDR_SIZE + klen + vlen
                        if end > len(raw):
                            break
                        body = raw[pos + 4 : end]
                        if (zlib.crc32(body) & 0xFFFFFFFF) != crc:
                            # BUG: skips corrupted tail instead of stopping & truncating corrupt suffix
                            pos = end
                            continue
                        key = raw[pos + HDR_SIZE : pos + HDR_SIZE + klen].decode("utf-8")
                        val = raw[pos + HDR_SIZE + klen : end]
                        if op == OP_PUT:
                            self._kv[key] = val
                        elif op == OP_DEL:
                            # BUG: doesn't remove deleted key on replay
                            pass
                        pos = end

                def put(self, key: str, value: bytes) -> None:
                    rec = self._encode(OP_PUT, key.encode("utf-8"), value)
                    with self.path.open("ab") as f:
                        f.write(rec)
                    self._kv[key] = value

                def delete(self, key: str) -> None:
                    rec = self._encode(OP_DEL, key.encode("utf-8"), b"")
                    with self.path.open("ab") as f:
                        f.write(rec)
                    self._kv.pop(key, None)

                def get(self, key: str) -> Optional[bytes]:
                    return self._kv.get(key)

                def compact(self) -> None:
                    # BUG: rewrites file directly without preserving all live keys / atomic replace
                    tmp = self.path.with_suffix(".tmp")
                    with tmp.open("wb") as f:
                        for k, v in sorted(self._kv.items()):
                            f.write(self._encode(OP_DEL, k.encode("utf-8"), v))
                    tmp.replace(self.path)
        """),
        "tests/test_wal.py": textwrap.dedent("""\
            import tempfile
            import unittest
            from pathlib import Path
            from src.wal import WALStore

            class TestWAL(unittest.TestCase):
                def test_replay_deletes_and_truncates_corrupt_tail(self):
                    with tempfile.TemporaryDirectory() as td:
                        wal_path = Path(td) / "store.wal"
                        s = WALStore(str(wal_path))
                        s.put("a", b"alpha")
                        s.put("b", b"beta")
                        s.delete("a")
                        s.put("c", b"gamma")
                        with wal_path.open("ab") as f:
                            f.write(b"\\xff\\x00CORRUPT_TAIL")
                        s2 = WALStore(str(wal_path))
                        self.assertIsNone(s2.get("a"))
                        self.assertEqual(s2.get("b"), b"beta")
                        self.assertEqual(s2.get("c"), b"gamma")
                        s2.put("d", b"delta")
                        s3 = WALStore(str(wal_path))
                        self.assertEqual(s3.get("d"), b"delta")
                        self.assertIsNone(s3.get("a"))

                def test_compaction_preserves_live_state_and_shrinks_log(self):
                    with tempfile.TemporaryDirectory() as td:
                        wal_path = Path(td) / "compact.wal"
                        s = WALStore(str(wal_path))
                        for i in range(50):
                            s.put("hot", f"val-{i}".encode())
                        s.put("dead", b"bye")
                        s.delete("dead")
                        before = wal_path.stat().st_size
                        s.compact()
                        after = wal_path.stat().st_size
                        self.assertLess(after, before // 5)
                        s2 = WALStore(str(wal_path))
                        self.assertEqual(s2.get("hot"), b"val-49")
                        self.assertIsNone(s2.get("dead"))
        """),
    }
    t4_files.update(_make_sibling_docs("WALStore (Python)", ["src/wal.py"]))
    tasks.append(RepoTask(
        task_id="py_wal_kv",
        lang="python",
        title="Fix WALStore replay tombstones, corrupt-tail truncation, and compaction",
        prompt="Fix all recovery and compaction bugs in `src/wal.py` so `tests/test_wal.py` passes.",
        files=t4_files,
        test_cmd=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        target_files=["src/wal.py"],
    ))

    # 5. Python: Recursive-Descent Expression Evaluator
    t5_files = {
        "src/__init__.py": "",
        "src/expr.py": textwrap.dedent("""\
            import re
            from typing import Dict, List, Tuple

            TOKEN_RE = re.compile(r"\\s*(?:(\\d+(?:\\.\\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(==|!=|<=|>=|&&|\\|\\||[+\\-*/()!<>]))")

            def tokenize(src: str) -> List[str]:
                tokens: List[str] = []
                pos = 0
                while pos < len(src):
                    if src[pos].isspace():
                        pos += 1
                        continue
                    m = TOKEN_RE.match(src, pos)
                    if not m:
                        raise SyntaxError(f"Unexpected char at {pos}: {src[pos]!r}")
                    tok = next(g for g in m.groups() if g is not None)
                    tokens.append(tok)
                    pos = m.end()
                return tokens

            class Parser:
                def __init__(self, tokens: List[str], env: Dict[str, float]) -> None:
                    self.tokens = tokens
                    self.pos = 0
                    self.env = env

                def peek(self):
                    return self.tokens[self.pos] if self.pos < len(self.tokens) else None

                def consume(self, expected=None):
                    tok = self.peek()
                    if expected is not None and tok != expected:
                        raise SyntaxError(f"Expected {expected}, got {tok}")
                    self.pos += 1
                    return tok

                def parse(self) -> float:
                    val = self.parse_add()
                    if self.peek() is not None:
                        raise SyntaxError(f"Trailing token: {self.peek()}")
                    return val

                def parse_add(self) -> float:
                    # BUG: parses '+'/'-' right-associatively instead of left-associatively!
                    left = self.parse_mul()
                    if self.peek() in ("+", "-"):
                        op = self.consume()
                        right = self.parse_add()
                        return left + right if op == "+" else left - right
                    return left

                def parse_mul(self) -> float:
                    left = self.parse_primary()
                    while self.peek() in ("*", "/"):
                        op = self.consume()
                        right = self.parse_primary()
                        left = left * right if op == "*" else left / right
                    return left

                def parse_primary(self) -> float:
                    tok = self.peek()
                    if tok is None:
                        raise SyntaxError("Unexpected EOF")
                    # BUG: does not handle unary '-' or unary '+'
                    if tok == "(":
                        self.consume("(")
                        val = self.parse_add()
                        self.consume(")")
                        return val
                    if tok[0].isdigit():
                        self.consume()
                        return float(tok)
                    if tok[0].isalpha() or tok[0] == "_":
                        self.consume()
                        if tok not in self.env:
                            raise KeyError(tok)
                        return float(self.env[tok])
                    raise SyntaxError(f"Unexpected token {tok}")

            def evaluate(expr: str, env: Dict[str, float] | None = None) -> float:
                return Parser(tokenize(expr), env or {}).parse()
        """),
        "tests/test_expr.py": textwrap.dedent("""\
            import unittest
            from src.expr import evaluate

            class TestExpr(unittest.TestCase):
                def test_left_associativity_sub_and_div(self):
                    self.assertEqual(evaluate("10 - 3 - 2"), 5.0)
                    self.assertEqual(evaluate("100 / 10 / 2"), 5.0)
                    self.assertEqual(evaluate("2 + 3 * 4 - 5"), 9.0)

                def test_unary_operators_and_vars(self):
                    self.assertEqual(evaluate("-5 + 3"), -2.0)
                    self.assertEqual(evaluate("10 * -2"), -20.0)
                    self.assertEqual(evaluate("--x + -(y - 2)", {"x": 4, "y": 7}), -1.0)
                    with self.assertRaises(SyntaxError):
                        evaluate("1 + 2 )")
        """),
    }
    t5_files.update(_make_sibling_docs("ExprEvaluator (Python)", ["src/expr.py"]))
    tasks.append(RepoTask(
        task_id="py_expr_eval",
        lang="python",
        title="Fix Parser left-associativity and unary operator handling",
        prompt="Fix the expression parser in `src/expr.py` so `tests/test_expr.py` passes.",
        files=t5_files,
        test_cmd=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        target_files=["src/expr.py"],
    ))

    # 6. Python: Token-Bucket Rate Limiter
    t6_files = {
        "src/__init__.py": "",
        "src/limiter.py": textwrap.dedent("""\
            from typing import Callable, Dict, Tuple

            class TokenBucketLimiter:
                def __init__(self, rate_per_sec: float, capacity: float, clock: Callable[[], float]) -> None:
                    self.rate = float(rate_per_sec)
                    self.capacity = float(capacity)
                    self._clock = clock
                    self._buckets: Dict[str, Tuple[float, float]] = {}

                def allow(self, key: str, cost: float = 1.0) -> bool:
                    now = self._clock()
                    tokens, last = self._buckets.get(key, (self.capacity, now))
                    elapsed = now - last
                    # BUG 1: does not guard against slight negative clock skew
                    # BUG 2: forgets to cap refilled tokens at self.capacity
                    tokens = tokens + elapsed * self.rate
                    if tokens >= cost:
                        self._buckets[key] = (tokens - cost, now)
                        return True
                    # BUG 3: updates last timestamp only on allow, losing refill state? Wait: on deny it discards accumulated tokens if not stored
                    return False

                def remaining(self, key: str) -> float:
                    now = self._clock()
                    if key not in self._buckets:
                        return self.capacity
                    tokens, last = self._buckets[key]
                    return tokens + (now - last) * self.rate
        """),
        "tests/test_limiter.py": textwrap.dedent("""\
            import unittest
            from src.limiter import TokenBucketLimiter

            class TestLimiter(unittest.TestCase):
                def test_capacity_cap_and_refill(self):
                    t = [0.0]
                    lim = TokenBucketLimiter(rate_per_sec=2.0, capacity=5.0, clock=lambda: t[0])
                    self.assertTrue(lim.allow("u1", 5.0))
                    self.assertFalse(lim.allow("u1", 1.0))
                    t[0] = 100.0
                    self.assertEqual(lim.remaining("u1"), 5.0)
                    self.assertFalse(lim.allow("u1", 6.0))
                    self.assertTrue(lim.allow("u1", 5.0))
                    self.assertEqual(lim.remaining("u1"), 0.0)

                def test_clock_skew_monotonicity(self):
                    t = [10.0]
                    lim = TokenBucketLimiter(rate_per_sec=1.0, capacity=3.0, clock=lambda: t[0])
                    self.assertTrue(lim.allow("u2", 2.0))
                    t[0] = 8.0
                    self.assertEqual(lim.remaining("u2"), 1.0)
                    self.assertTrue(lim.allow("u2", 1.0))
        """),
    }
    t6_files.update(_make_sibling_docs("TokenBucketLimiter (Python)", ["src/limiter.py"]))
    tasks.append(RepoTask(
        task_id="py_rate_limiter",
        lang="python",
        title="Fix TokenBucketLimiter capacity capping and backward clock skew",
        prompt="Fix `src/limiter.py` so `tests/test_limiter.py` passes cleanly.",
        files=t6_files,
        test_cmd=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        target_files=["src/limiter.py"],
    ))

    # 7. Python: Unified Diff Applier (multi-hunk offset drift)
    t7_files = {
        "src/__init__.py": "",
        "src/patcher.py": textwrap.dedent("""\
            import re
            from typing import List

            HUNK_RE = re.compile(r"^@@ -(\\d+)(?:,(\\d+))? \\+(\\d+)(?:,(\\d+))? @@")

            def apply_unified_diff(original: str, diff_text: str) -> str:
                lines = original.splitlines(keepends=False)
                diff_lines = diff_text.splitlines(keepends=False)
                i = 0
                # BUG: forgets to track cumulative line delta across multiple hunks!
                while i < len(diff_lines):
                    m = HUNK_RE.match(diff_lines[i])
                    if not m:
                        i += 1
                        continue
                    old_start = int(m.group(1)) - 1
                    i += 1
                    hunk_body: List[str] = []
                    while i < len(diff_lines) and not diff_lines[i].startswith("@@ "):
                        if diff_lines[i].startswith(("--- ", "+++ ")):
                            break
                        hunk_body.append(diff_lines[i])
                        i += 1
                    idx = old_start
                    new_chunk: List[str] = []
                    consumed = 0
                    for hline in hunk_body:
                        if not hline:
                            continue
                        tag, text = hline[0], hline[1:]
                        if tag == " ":
                            if idx + consumed >= len(lines) or lines[idx + consumed] != text:
                                raise ValueError(f"Context mismatch at line {idx + consumed + 1}")
                            new_chunk.append(text)
                            consumed += 1
                        elif tag == "-":
                            if idx + consumed >= len(lines) or lines[idx + consumed] != text:
                                raise ValueError(f"Delete mismatch at line {idx + consumed + 1}")
                            consumed += 1
                        elif tag == "+":
                            new_chunk.append(text)
                    lines[idx : idx + consumed] = new_chunk
                return "\\n".join(lines) + ("\\n" if original.endswith("\\n") else "")
        """),
        "tests/test_patcher.py": textwrap.dedent("""\
            import unittest
            from src.patcher import apply_unified_diff

            class TestPatcher(unittest.TestCase):
                def test_multi_hunk_offset_drift(self):
                    orig = "\\n".join([f"line_{i}" for i in range(1, 13)]) + "\\n"
                    diff = (
                        "--- a/f.txt\\n+++ b/f.txt\\n"
                        "@@ -2,3 +2,5 @@\\n"
                        " line_2\\n"
                        "+inserted_a\\n"
                        "+inserted_b\\n"
                        "-line_3\\n"
                        "+line_3_mod\\n"
                        " line_4\\n"
                        "@@ -9,3 +11,2 @@\\n"
                        " line_9\\n"
                        "-line_10\\n"
                        " line_11\\n"
                    )
                    out = apply_unified_diff(orig, diff)
                    expected = "\\n".join([
                        "line_1", "line_2", "inserted_a", "inserted_b", "line_3_mod",
                        "line_4", "line_5", "line_6", "line_7", "line_8",
                        "line_9", "line_11", "line_12",
                    ]) + "\\n"
                    self.assertEqual(out, expected)
        """),
    }
    t7_files.update(_make_sibling_docs("UnifiedDiffPatcher (Python)", ["src/patcher.py"]))
    tasks.append(RepoTask(
        task_id="py_diff_patch",
        lang="python",
        title="Fix multi-hunk cumulative line-offset tracking in apply_unified_diff",
        prompt="Fix `src/patcher.py` so multi-hunk diffs apply accurately and `tests/test_patcher.py` passes.",
        files=t7_files,
        test_cmd=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        target_files=["src/patcher.py"],
    ))

    # 8. Python: SemVer Constraint Solver with Backtracking
    t8_files = {
        "src/__init__.py": "",
        "src/resolver.py": textwrap.dedent("""\
            from typing import Dict, List, Optional, Tuple

            Version = Tuple[int, int, int]

            def parse_ver(s: str) -> Version:
                parts = s.strip().split(".")
                return (int(parts[0]), int(parts[1]), int(parts[2]))

            def matches(ver: Version, spec: str) -> bool:
                for clause in [c.strip() for c in spec.split(",") if c.strip()]:
                    if clause.startswith("^"):
                        maj, min_, pat = parse_ver(clause[1:])
                        # BUG: doesn't handle 0.x caret semantics (^0.2.3 means >=0.2.3, <0.3.0)
                        upper = (maj + 1, 0, 0)
                        if not ((maj, min_, pat) <= ver < upper):
                            return False
                    elif clause.startswith(">="):
                        if ver < parse_ver(clause[2:]):
                            return False
                    elif clause.startswith("<"):
                        if ver >= parse_ver(clause[1:]):
                            return False
                    else:
                        if ver != parse_ver(clause):
                            return False
                return True

            def resolve(
                registry: Dict[str, Dict[str, Dict[str, str]]],
                root_deps: Dict[str, str],
            ) -> Optional[Dict[str, str]]:
                # BUG: greedy pick highest version without backtracking when a transitive dep conflicts!
                chosen: Dict[str, str] = {}
                queue = list(root_deps.items())
                while queue:
                    pkg, spec = queue.pop(0)
                    if pkg in chosen:
                        if not matches(parse_ver(chosen[pkg]), spec):
                            return None
                        continue
                    cands = sorted(registry.get(pkg, {}).keys(), key=parse_ver, reverse=True)
                    picked = None
                    for v in cands:
                        if matches(parse_ver(v), spec):
                            picked = v
                            break
                    if picked is None:
                        return None
                    chosen[pkg] = picked
                    for dep, dspec in registry[pkg][picked].items():
                        queue.append((dep, dspec))
                return chosen
        """),
        "tests/test_resolver.py": textwrap.dedent("""\
            import unittest
            from src.resolver import matches, parse_ver, resolve

            class TestResolver(unittest.TestCase):
                def test_caret_zero_major(self):
                    self.assertTrue(matches(parse_ver("0.2.5"), "^0.2.3"))
                    self.assertFalse(matches(parse_ver("0.3.0"), "^0.2.3"))
                    self.assertTrue(matches(parse_ver("1.9.0"), "^1.2.0"))
                    self.assertFalse(matches(parse_ver("2.0.0"), "^1.2.0"))

                def test_backtracking_resolution(self):
                    registry = {
                        "app": {"1.0.0": {"libA": "^1.0.0", "libB": "^1.0.0"}},
                        "libA": {
                            "1.2.0": {"core": "^2.0.0"},
                            "1.1.0": {"core": "^1.0.0"},
                        },
                        "libB": {"1.0.0": {"core": "^1.0.0"}},
                        "core": {"2.0.0": {}, "1.4.0": {}},
                    }
                    res = resolve(registry, {"app": "1.0.0"})
                    self.assertEqual(res, {"app": "1.0.0", "libA": "1.1.0", "libB": "1.0.0", "core": "1.4.0"})
        """),
    }
    t8_files.update(_make_sibling_docs("SemVerResolver (Python)", ["src/resolver.py"]))
    tasks.append(RepoTask(
        task_id="py_semver_resolver",
        lang="python",
        title="Fix SemVer ^0.x matching and backtracking dependency resolution",
        prompt="Fix `src/resolver.py` so `tests/test_resolver.py` passes.",
        files=t8_files,
        test_cmd=["python3", "-m", "unittest", "discover", "-s", "tests", "-v"],
        target_files=["src/resolver.py"],
    ))

    # 9. C++17: Wrap-around Ring Buffer
    t9_files = {
        "src/ring_buffer.hpp": textwrap.dedent("""\
            #pragma once
            #include <algorithm>
            #include <cstddef>
            #include <cstdint>
            #include <vector>

            class RingBuffer {
            public:
                explicit RingBuffer(size_t capacity) : buf_(capacity), cap_(capacity) {}

                size_t capacity() const { return cap_; }
                size_t size() const { return count_; }
                size_t free_space() const { return cap_ - count_; }

                size_t write(const uint8_t* data, size_t n) {
                    size_t to_write = std::min(n, free_space());
                    // BUG: fails to wrap across end of buffer when head_ + to_write > cap_!
                    std::copy_n(data, to_write, buf_.data() + head_);
                    head_ = (head_ + to_write) % cap_;
                    count_ += to_write;
                    return to_write;
                }

                size_t read(uint8_t* out, size_t n) {
                    size_t to_read = std::min(n, count_);
                    // BUG: fails to wrap across end of buffer when tail_ + to_read > cap_!
                    std::copy_n(buf_.data() + tail_, to_read, out);
                    tail_ = (tail_ + to_read) % cap_;
                    count_ -= to_read;
                    return to_read;
                }

            private:
                std::vector<uint8_t> buf_;
                size_t cap_ = 0;
                size_t head_ = 0;
                size_t tail_ = 0;
                size_t count_ = 0;
            };
        """),
        "tests/test_ring_buffer.cpp": textwrap.dedent("""\
            #include "src/ring_buffer.hpp"
            #include <cassert>
            #include <iostream>
            #include <vector>

            int main() {
                RingBuffer rb(8);
                std::vector<uint8_t> in1 = {1, 2, 3, 4, 5, 6};
                assert(rb.write(in1.data(), in1.size()) == 6);
                std::vector<uint8_t> out1(4);
                assert(rb.read(out1.data(), 4) == 4);
                assert((out1 == std::vector<uint8_t>{1, 2, 3, 4}));

                // Now tail_=4, head_=6, count_=2. Write 6 bytes -> wraps around index 8 -> 0..3!
                std::vector<uint8_t> in2 = {10, 11, 12, 13, 14, 15};
                assert(rb.write(in2.data(), in2.size()) == 6);
                assert(rb.size() == 8);
                assert(rb.free_space() == 0);

                std::vector<uint8_t> out2(8);
                assert(rb.read(out2.data(), 8) == 8);
                assert((out2 == std::vector<uint8_t>{5, 6, 10, 11, 12, 13, 14, 15}));
                assert(rb.size() == 0);
                std::cout << "PASS ring_buffer\\n";
                return 0;
            }
        """),
    }
    t9_files.update(_make_sibling_docs("RingBuffer (C++17)", ["src/ring_buffer.hpp"]))
    tasks.append(RepoTask(
        task_id="cpp_ring_buffer",
        lang="cpp",
        title="Fix wrap-around split copy in C++17 RingBuffer",
        prompt="Fix `src/ring_buffer.hpp` so compiling and running `tests/test_ring_buffer.cpp` passes without out-of-bounds access.",
        files=t9_files,
        test_cmd=["bash", "-lc", "trap 'rm -f /tmp/test_rb_$$' EXIT; g++ -std=c++17 -O2 -fsanitize=address,undefined -I. tests/test_ring_buffer.cpp -o /tmp/test_rb_$$ && /tmp/test_rb_$$"],
        target_files=["src/ring_buffer.hpp"],
    ))

    # 10. C++17: JSON String Unescaper
    t10_files = {
        "src/json_unescape.hpp": textwrap.dedent("""\
            #pragma once
            #include <cstdint>
            #include <stdexcept>
            #include <string>

            inline std::string unescape_json_string(const std::string& s) {
                std::string out;
                out.reserve(s.size());
                for (size_t i = 0; i < s.size(); ++i) {
                    if (s[i] != '\\\\') {
                        out.push_back(s[i]);
                        continue;
                    }
                    if (i + 1 >= s.size()) {
                        throw std::runtime_error("dangling backslash");
                    }
                    char esc = s[++i];
                    switch (esc) {
                        case '"':  out.push_back('"'); break;
                        case '\\\\': out.push_back('\\\\'); break;
                        case '/':  out.push_back('/'); break;
                        case 'b':  out.push_back('\\b'); break;
                        case 'f':  out.push_back('\\f'); break;
                        case 'n':  out.push_back('\\n'); break;
                        case 'r':  out.push_back('\\r'); break;
                        case 't':  out.push_back('\\t'); break;
                        case 'u': {
                            // BUG: ignores \\uXXXX unicode escapes and drops the 4 hex digits!
                            if (i + 4 >= s.size()) throw std::runtime_error("short unicode escape");
                            i += 4;
                            out.push_back('?');
                            break;
                        }
                        default:
                            throw std::runtime_error("invalid escape");
                    }
                }
                return out;
            }
        """),
        "tests/test_json_unescape.cpp": textwrap.dedent("""\
            #include "src/json_unescape.hpp"
            #include <cassert>
            #include <iostream>

            int main() {
                assert(unescape_json_string("hello\\\\nworld\\\\t!") == "hello\\nworld\\t!");
                assert(unescape_json_string("\\\\u0041\\\\u0042") == "AB");
                // 2-byte UTF-8: U+00E9 (e-acute) = 0xC3 0xA9
                assert(unescape_json_string("caf\\\\u00e9") == "caf\\xC3\\xA9");
                // 3-byte UTF-8: U+20AC (EUR) = 0xE2 0x82 0xAC
                assert(unescape_json_string("\\\\u20AC10") == "\\xE2\\x82\\xAC" "10");
                bool threw = false;
                try { (void)unescape_json_string("bad\\\\u12zz"); } catch (...) { threw = true; }
                assert(threw);
                std::cout << "PASS json_unescape\\n";
                return 0;
            }
        """),
    }
    t10_files.update(_make_sibling_docs("JSONUnescape (C++17)", ["src/json_unescape.hpp"]))
    tasks.append(RepoTask(
        task_id="cpp_json_scanner",
        lang="cpp",
        title="Implement UTF-8 \\uXXXX decoding and hex validation in C++17 json_unescape",
        prompt="Fix `src/json_unescape.hpp` to properly decode BMP `\\uXXXX` escapes into UTF-8 and reject invalid hex digits, then verify with `run_tests`.",
        files=t10_files,
        test_cmd=["bash", "-lc", "trap 'rm -f /tmp/test_ju_$$' EXIT; g++ -std=c++17 -O2 -I. tests/test_json_unescape.cpp -o /tmp/test_ju_$$ && /tmp/test_ju_$$"],
        target_files=["src/json_unescape.hpp"],
    ))

    # 11. C++17: Interval Set (merge adjacent + subtract/split)
    t11_files = {
        "src/interval_set.hpp": textwrap.dedent("""\
            #pragma once
            #include <algorithm>
            #include <cstdint>
            #include <utility>
            #include <vector>

            // Half-open integer intervals [lo, hi)
            class IntervalSet {
            public:
                void add(int64_t lo, int64_t hi) {
                    if (lo >= hi) return;
                    intervals_.push_back({lo, hi});
                    std::sort(intervals_.begin(), intervals_.end());
                    std::vector<std::pair<int64_t, int64_t>> merged;
                    for (auto [a, b] : intervals_) {
                        // BUG: uses strict '<' instead of '<=' so adjacent [1,3) and [3,5) fail to coalesce
                        if (merged.empty() || merged.back().second < a) {
                            merged.push_back({a, b});
                        } else {
                            merged.back().second = std::max(merged.back().second, b);
                        }
                    }
                    intervals_.swap(merged);
                }

                void remove(int64_t lo, int64_t hi) {
                    if (lo >= hi) return;
                    std::vector<std::pair<int64_t, int64_t>> next;
                    for (auto [a, b] : intervals_) {
                        if (b <= lo || a >= hi) {
                            next.push_back({a, b});
                        } else {
                            // BUG: forgets to preserve right remainder [hi, b) when splitting an interval!
                            if (a < lo) next.push_back({a, lo});
                        }
                    }
                    intervals_.swap(next);
                }

                const std::vector<std::pair<int64_t, int64_t>>& intervals() const { return intervals_; }

            private:
                std::vector<std::pair<int64_t, int64_t>> intervals_;
            };
        """),
        "tests/test_interval_set.cpp": textwrap.dedent("""\
            #include "src/interval_set.hpp"
            #include <cassert>
            #include <iostream>

            int main() {
                IntervalSet s;
                s.add(1, 5);
                s.add(5, 10);
                s.add(12, 20);
                assert((s.intervals() == std::vector<std::pair<int64_t, int64_t>>{{1, 10}, {12, 20}}));
                s.remove(3, 7);
                assert((s.intervals() == std::vector<std::pair<int64_t, int64_t>>{{1, 3}, {7, 10}, {12, 20}}));
                s.remove(9, 15);
                assert((s.intervals() == std::vector<std::pair<int64_t, int64_t>>{{1, 3}, {7, 9}, {15, 20}}));
                std::cout << "PASS interval_set\\n";
                return 0;
            }
        """),
    }
    t11_files.update(_make_sibling_docs("IntervalSet (C++17)", ["src/interval_set.hpp"]))
    tasks.append(RepoTask(
        task_id="cpp_interval_merge",
        lang="cpp",
        title="Fix adjacent interval coalescing and split-removal in C++17 IntervalSet",
        prompt="Fix `src/interval_set.hpp` so adjacent intervals coalesce and `remove()` splits intervals properly; verify with `run_tests`.",
        files=t11_files,
        test_cmd=["bash", "-lc", "trap 'rm -f /tmp/test_is_$$' EXIT; g++ -std=c++17 -O2 -I. tests/test_interval_set.cpp -o /tmp/test_is_$$ && /tmp/test_is_$$"],
        target_files=["src/interval_set.hpp"],
    ))

    # 12. C++17: 4-bit Symmetric Block Quantizer (pack/unpack sign-extension + scale)
    t12_files = {
        "src/q4_block.hpp": textwrap.dedent("""\
            #pragma once
            #include <algorithm>
            #include <cmath>
            #include <cstdint>
            #include <cstring>

            struct BlockQ4 {
                float scale;
                uint8_t qs[16]; // 32 signed 4-bit values in [-8, 7], stored with +8 bias in [0, 15]
            };

            inline BlockQ4 quantize_q4_32(const float in[32]) {
                BlockQ4 out{};
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    amax = std::max(amax, std::fabs(in[i]));
                }
                // BUG 1: divides by 8.0f instead of 7.0f, clipping +7 scale or distorting positive max
                // Actually: symmetric range [-7, 7] uses scale = amax / 7.0f
                out.scale = amax / 8.0f;
                float inv = (out.scale > 0.0f) ? (1.0f / out.scale) : 0.0f;
                std::memset(out.qs, 0, sizeof(out.qs));
                for (int i = 0; i < 16; ++i) {
                    int q0 = std::clamp(static_cast<int>(std::lround(in[2 * i] * inv)), -8, 7) + 8;
                    int q1 = std::clamp(static_cast<int>(std::lround(in[2 * i + 1] * inv)), -8, 7) + 8;
                    out.qs[i] = static_cast<uint8_t>((q0 & 0xF) | ((q1 & 0xF) << 4));
                }
                return out;
            }

            inline void dequantize_q4_32(const BlockQ4& blk, float out[32]) {
                for (int i = 0; i < 16; ++i) {
                    uint8_t b = blk.qs[i];
                    // BUG 2: forgets to subtract bias 8 from upper nibble!
                    int q0 = static_cast<int>(b & 0xF) - 8;
                    int q1 = static_cast<int>((b >> 4) & 0xF);
                    out[2 * i]     = q0 * blk.scale;
                    out[2 * i + 1] = q1 * blk.scale;
                }
            }
        """),
        "tests/test_q4_block.cpp": textwrap.dedent("""\
            #include "src/q4_block.hpp"
            #include <cassert>
            #include <cmath>
            #include <iostream>

            int main() {
                float src[32], dst[32];
                for (int i = 0; i < 32; ++i) {
                    src[i] = (i - 16) * 0.25f; // [-4.0, +3.75]
                }
                BlockQ4 blk = quantize_q4_32(src);
                dequantize_q4_32(blk, dst);
                float max_err = 0.0f;
                for (int i = 0; i < 32; ++i) {
                    max_err = std::max(max_err, std::fabs(src[i] - dst[i]));
                }
                assert(max_err < 0.35f);
                // All zeros must round-trip cleanly without NaN
                float zeros[32] = {}, zout[32] = {};
                dequantize_q4_32(quantize_q4_32(zeros), zout);
                for (int i = 0; i < 32; ++i) assert(zout[i] == 0.0f);
                std::cout << "PASS q4_block max_err=" << max_err << "\\n";
                return 0;
            }
        """),
    }
    t12_files.update(_make_sibling_docs("BlockQ4 (C++17)", ["src/q4_block.hpp"]))
    tasks.append(RepoTask(
        task_id="cpp_kv_quant_pack",
        lang="cpp",
        title="Fix BlockQ4 symmetric scale and upper-nibble bias subtraction",
        prompt="Fix `src/q4_block.hpp` so `quantize_q4_32` and `dequantize_q4_32` pass `tests/test_q4_block.cpp`.",
        files=t12_files,
        test_cmd=["bash", "-lc", "trap 'rm -f /tmp/test_q4_$$' EXIT; g++ -std=c++17 -O2 -I. tests/test_q4_block.cpp -o /tmp/test_q4_$$ && /tmp/test_q4_$$"],
        target_files=["src/q4_block.hpp"],
    ))

    return tasks


def materialize_repo_task(task: RepoTask) -> tuple[Path, tempfile.TemporaryDirectory]:
    """Create an isolated temporary git repository for a RepoTask."""
    tmp = tempfile.TemporaryDirectory(prefix=f"kv_agent_{task.task_id}_")
    root = Path(tmp.name)
    for rel, content in task.files.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    subprocess.run(
        ["git", "init", "-q"],
        cwd=root,
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return root, tmp
