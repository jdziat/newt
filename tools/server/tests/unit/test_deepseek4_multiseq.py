#!/usr/bin/env python
"""deepseek4 with several slots under tensor parallelism.

A real TP group on loopback: llama-server (rank 0) + two llama-tp-worker processes, all CPU, on the tiny deepseek4 GGUF of tests/deepseek4/make_tiny_gguf.py.
LLAMA_TP_PARALLEL=1 keeps --parallel under TP (deepseek4 only); without it the slots stay forced to 1 (the old behaviour, also checked here).

  * two concurrent requests both complete, each equal to its solo greedy output, and the second no longer queues behind the first;
  * a long prompt arriving while another slot generates is prefilled in chunks of at most LLAMA_DSV4_PREFILL_CHUNK tokens (its own decode call after the
    generating slots' rows), so the generating slot keeps producing tokens during that prefill;
  * DSpark is turned off with a clear log line when the server has several slots.

Environment: DSV4_TINY_GGUF (dsv4-tiny-f32.gguf), LLAMA_SERVER_BIN_PATH, LLAMA_TP_WORKER_BIN (default: next to the server). Skipped without them.
"""
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(path))

from utils import *  # noqa: E402,F403

TINY = os.environ.get("DSV4_TINY_GGUF", "")
pytestmark = pytest.mark.skipif(not TINY or not Path(TINY).exists(), reason="DSV4_TINY_GGUF (tiny deepseek4 GGUF) not set")


@pytest.fixture(scope="module", autouse=True)
def do_something():
    # overrides conftest.py's preload of the stock test models (servers on :8080, downloads): nothing here needs them
    yield


def _server_bin() -> str:
    return os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")


def _worker_bin() -> str:
    return os.environ.get("LLAMA_TP_WORKER_BIN", os.path.join(os.path.dirname(_server_bin()), "llama-tp-worker"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Group:
    """rank 0 (the server) + 2 workers (tp=True), or a single-process server (tp=False); ServerProcess only for its HTTP helpers"""

    def __init__(self, extra: list[str], env: dict, tp: bool = True, n_ctx: int = 512, model: str = ""):
        self.model = model or TINY
        self.server = ServerProcess()
        self.server.server_port = _free_port()
        self.hub_port = _free_port()
        self.log_path = tempfile.NamedTemporaryFile(prefix="dsv4-ms-", suffix=".log", delete=False).name
        self.procs: list[subprocess.Popen] = []
        self.extra, self.env, self.tp, self.n_ctx = extra, env, tp, n_ctx

    def start(self, timeout: int = 240) -> None:
        srv, wrk = _server_bin(), _worker_bin()
        for b in ([srv, wrk] if self.tp else [srv]):
            if not os.path.exists(b):
                pytest.skip(f"{b} not built")
        env = {**os.environ, "LLAMA_CACHE": "tmp", **self.env}
        common = ["-ngl", "0", "-t", "2", "--no-warmup"]
        tp = ["--tp", "3", "--tp-timeout-ms", "120000"] if self.tp else []
        cmd = [srv, "--host", "127.0.0.1", "--port", str(self.server.server_port), "-m", self.model, "-c", str(self.n_ctx), "-b", "64", "-ub", "64", "--no-webui",
               "--temp", "0", "--seed", "1", *common, *tp, *self.extra]
        if self.tp:
            cmd += ["--tp-rank", "0", "--tp-listen-port", str(self.hub_port)]
        self.log = open(self.log_path, "w")
        self.procs.append(subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env))
        if self.tp:
            for rank in (1, 2):
                wlog = open(self.log_path + f".w{rank}", "w")
                self.procs.append(subprocess.Popen([wrk, "--tp-rank", str(rank), "--tp-hub", f"127.0.0.1:{self.hub_port}", *common, *tp], stdout=wlog,
                                                   stderr=subprocess.STDOUT, env=env))
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.server.make_request("GET", "/health").status_code == 200:
                    return
            except Exception:
                pass
            if self.procs[0].poll() is not None:
                raise RuntimeError(f"rank 0 died (code {self.procs[0].returncode}):\n{self.text()[-6000:]}")
            time.sleep(0.5)
        raise TimeoutError(f"the server did not come up in {timeout} s:\n{self.text()[-6000:]}")

    def text(self) -> str:
        self.log.flush()
        return open(self.log_path, errors="replace").read()

    def stop(self) -> None:
        for p in self.procs:
            if p.poll() is None:
                p.terminate()
        for p in self.procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        self.log.close()


def toks(n, seed):
    import random
    r = random.Random(seed)
    return [r.randrange(10, 90) for _ in range(n)]


def complete(g: Group, prompt, n_predict, cache=False):
    res = g.server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": cache,
                                                           "return_tokens": True, "seed": 1, "ignore_eos": True}, timeout=600)
    assert res.status_code == 200, res.body
    return res.body["tokens"]


def concurrent(g: Group, jobs):
    """jobs: (prompt, n_predict, start delay s); returns [(tokens, t_done)] in job order (t_done relative to the first start)"""
    out = [None] * len(jobs)
    t0 = time.time()

    def run(i, prompt, n, delay):
        time.sleep(delay)
        out[i] = (complete(g, prompt, n), time.time() - t0)

    th = [threading.Thread(target=run, args=(i, *j)) for i, j in enumerate(jobs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out


@pytest.fixture
def tp2(request):
    g = Group(["--parallel", "2", "--metrics"], {"LLAMA_TP_PARALLEL": "1", "LLAMA_DSV4_PREFILL_CHUNK": "16"})
    g.start()
    yield g
    g.stop()


def test_tp_two_concurrent_requests_complete_equal_solo_and_do_not_queue(tp2):
    g = tp2
    pa, pb = toks(40, 1), toks(30, 2)
    # the slots are really there (the guard did not force --parallel 1)
    assert "parallel slots: --parallel forced to 1" not in g.text()
    assert re.search(r"deepseek4 multi-sequence: 2 slots", g.text()), g.text()[-3000:]
    # A generates 60 tokens; B (8 tokens) starts while A runs: with 2 slots B is served next to A and finishes first. One slot: B waits for all of A.
    (ta, done_a), (tb, done_b) = concurrent(g, [(pa, 60, 0.0), (pb, 8, 0.5)])
    assert len(ta) == 60 and len(tb) == 8
    assert done_b < done_a, f"B finished at {done_b:.2f} s, after A at {done_a:.2f} s: it queued behind A"
    # each equals its solo greedy run (one request at a time on the same server): the batched rows differ from a solo row by float noise only
    sa = complete(g, pa, 60)
    sb = complete(g, pb, 8)
    assert ta == sa, "A next to B differs from A alone"
    assert tb == sb, "B next to A differs from B alone"


def n_decode_calls(g: Group) -> int:
    res = g.server.make_request("GET", "/metrics")
    assert res.status_code == 200
    m = re.search(r"n_decode_total\s+(\d+)", res.body if isinstance(res.body, str) else str(res.body))
    assert m, res.body
    return int(m.group(1))


def test_tp_long_prompt_is_chunked_while_another_slot_generates(tp2):
    g = tp2
    pa, pb = toks(20, 3), toks(200, 4)
    n0 = n_decode_calls(g)
    (ta, done_a), (tb, done_b) = concurrent(g, [(pa, 80, 0.0), (pb, 4, 0.5)])
    calls = n_decode_calls(g) - n0
    assert len(ta) == 80 and len(tb) == 4
    log = g.text()
    # while A generated, B's prompt went in chunks of at most 16 tokens next to A's one decode row (batch.n_tokens counts both); before the change the first chunk
    # of B was a whole n_batch (64)
    chunks = [int(m.group(1)) for m in re.finditer(r"prompt processing progress, n_tokens = \d+, batch.n_tokens = (\d+)", log)]
    assert chunks, log[-3000:]
    big = [c for c in chunks if c > 16 + 1]
    # A's own prompt (20 tokens, nothing generating yet) is the only chunk allowed above the cap
    assert len(big) <= 1, f"prompt chunks above the cap while a slot generated: {chunks}"
    # the generating slot's row and B's prompt chunk are two decode calls per step (never one mixed ubatch): A's 80 steps plus B's 200 / 16 chunk calls
    n_b_chunks = sum(1 for c in chunks if c <= 16 + 1)
    assert n_b_chunks >= 12, chunks
    assert calls >= 80 + n_b_chunks, f"{calls} decode calls for 80 generated tokens of A and {n_b_chunks} prompt chunks of B: rows were mixed into one call"
    assert ta == complete(g, pa, 80), "A changed while B was prefilled next to it"


def test_tp_parallel_without_the_flag_stays_one_slot():
    g = Group(["--parallel", "2"], {})
    g.start()
    try:
        assert "parallel slots: --parallel forced to 1" in g.text()
        (ta, done_a), (tb, done_b) = concurrent(g, [(toks(20, 5), 40, 0.0), (toks(20, 6), 4, 0.5)])
        assert done_b > done_a, "with one slot the second request queues behind the first"
    finally:
        g.stop()


def test_speculation_pauses_while_several_slots_generate():
    # single process (TP serves only --spec-type mtp / dspark): the n-gram drafter drafts while one slot generates, is paused while two do, and the greedy output of
    # both requests equals their solo runs
    g = Group(["--parallel", "2", "--spec-type", "ngram-simple", "--draft-max", "4", "--draft-min", "1"], {}, tp=False)
    g.start()
    try:
        pa, pb = toks(30, 9) * 2, toks(30, 10)
        (ta, _), (tb, _) = concurrent(g, [(pa, 180, 0.0), (pb, 150, 0.0)])   # long enough to overlap on a fast CPU
        log = g.text()
        assert "speculative drafting paused (2 slots generating, limit 1)" in log, log[-3000:]
        assert ta == complete(g, pa, 180) and tb == complete(g, pb, 150)
    finally:
        g.stop()


def test_dspark_is_disabled_with_several_slots():
    # single process (the guard is not TP specific): the DSpark type is dropped before the model loads, with a log line naming the reason
    g = Group(["--parallel", "2", "--spec-type", "dspark"], {}, tp=False)
    g.start()
    try:
        assert "DSpark speculative decoding is disabled: --parallel 2" in g.text(), g.text()[-3000:]
        (ta, _), (tb, _) = concurrent(g, [(toks(20, 7), 8, 0.0), (toks(20, 8), 8, 0.0)])
        assert len(ta) == 8 and len(tb) == 8
    finally:
        g.stop()


def test_tp_decode_rounds_between_prompt_chunks():
    # LLAMA_DSV4_DECODE_PER_CHUNK=4 (Task 27): while a slot generates, a waiting prompt gets ONE chunk per 4 decode steps, so the generating slot is not stalled
    # by a chunk every step. B's 200-token prompt in chunks of 16 is >= 12 chunks; A (120 tokens) must have taken >= 4 decode steps per chunk while B prefilled.
    g = Group(["--parallel", "2", "--metrics"], {"LLAMA_TP_PARALLEL": "1", "LLAMA_DSV4_PREFILL_CHUNK": "16", "LLAMA_DSV4_DECODE_PER_CHUNK": "4"})
    g.start()
    try:
        assert "4 decode round(s) per prompt chunk" in g.text(), g.text()[-3000:]
        pa, pb = toks(20, 3), toks(200, 4)
        n_a_when_b_done = {}

        def stream_a():
            import http.client
            import json
            c = http.client.HTTPConnection("127.0.0.1", g.server.server_port, timeout=600)
            c.request("POST", "/completion", json.dumps({"prompt": pa, "n_predict": 120, "temperature": 0.0, "cache_prompt": False, "stream": True, "seed": 1,
                                                          "ignore_eos": True, "return_tokens": True}), {"Content-Type": "application/json"})
            r = c.getresponse()
            n = 0
            for line in r:
                if line.startswith(b"data:") and b'"stop":false' in line.replace(b" ", b""):
                    n += 1
                    n_a_when_b_done["n"] = n
            n_a_when_b_done["total"] = n

        th = threading.Thread(target=stream_a)
        th.start()
        time.sleep(0.5)
        tb = complete(g, pb, 4)
        n_at_b = n_a_when_b_done.get("n", 0)
        th.join()
        chunks = [int(m.group(1)) for m in re.finditer(r"prompt processing progress, n_tokens = \d+, batch.n_tokens = (\d+)", g.text())]
        n_b_chunks = sum(1 for c in chunks if c <= 16 + 1)
        assert len(tb) == 4 and n_b_chunks >= 12, chunks
        # one chunk per 4 decode steps: B (>= 12 chunks) is done after >= 4 x 11 steps of A. With a chunk every step (the default) A would be at ~15 tokens.
        assert n_at_b >= 40, f"A had streamed {n_at_b} tokens when B finished: the prompt chunks were not spread over 4 decode steps each"
        assert n_a_when_b_done["total"] == 120
    finally:
        g.stop()



# ---- Task 28: prefill order (shortest remaining prompt first) and the shared-prefix pool ----------------------------------------------------------------------------

SLOT_LINE = re.compile(r"slot\s+\S+: id\s+(\d+) \| task (-?\d+) \| (.*)")


def slot_events(log: str):
    """(slot id, message) for every slot log line, in log order"""
    out = []
    for line in log.splitlines():
        m = SLOT_LINE.search(line)
        if m:
            out.append((int(m.group(1)), m.group(3)))
    return out


def complete_timed(g: Group, prompt, n_predict, out: dict, key: str, cache=True):
    """out[key] = (tokens, seconds, prompt tokens the server processed for this request (timings.prompt_n))"""
    t0 = time.time()
    res = g.server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": cache,
                                                           "return_tokens": True, "seed": 1, "ignore_eos": True}, timeout=600)
    assert res.status_code == 200, res.body
    out[key] = (res.body["tokens"], time.time() - t0, res.body["timings"]["prompt_n"])


def wait_for_log(g: Group, pattern: str, timeout: float = 120.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if re.search(pattern, g.text()):
            return
        time.sleep(0.005)
    raise TimeoutError(f"no log line matching {pattern!r}:\n{g.text()[-3000:]}")


def long_then_short(order: str, env_extra: dict | None = None):
    """A (1000-token prompt) starts; B (12 tokens) is sent as soon as A's first prompt chunk is in the log. Returns (A tokens, B tokens, A chunks decoded after B's
    task reached its slot and before B's prompt was done, A chunks left when B arrived, B's latency in s)"""
    g = Group(["--parallel", "2", "-c", "2048"], {"LLAMA_TP_PARALLEL": "1", "LLAMA_DSV4_PREFILL_ORDER": order, **(env_extra or {})})
    g.start()
    try:
        assert f"deepseek4 prefill order: {order}" in g.text(), g.text()[-3000:]
        pa, pb = toks(1000, 31), toks(12, 32)
        res = {}
        ta = threading.Thread(target=complete_timed, args=(g, pa, 4, res, "a", False))
        ta.start()
        wait_for_log(g, r"prompt processing progress, n_tokens = \d+, batch.n_tokens = 64")
        complete_timed(g, pb, 4, res, "b", False)
        ta.join()
        log = g.text()
    finally:
        g.stop()
    ev = slot_events(log)
    # which slot is which: the slot whose prompt reached 1000 tokens is A's
    a_slot = next(s for s, msg in ev if "prompt done, n_tokens = 1000" in msg)
    b_slot = 1 - a_slot
    i_b = max(i for i, (s, msg) in enumerate(ev) if s == b_slot and msg.startswith("processing task"))
    i_b_done = next(i for i, (s, msg) in enumerate(ev) if i > i_b and s == b_slot and msg.startswith("prompt done"))
    i_a_done = next(i for i, (s, msg) in enumerate(ev) if s == a_slot and msg.startswith("prompt done"))
    a_chunks_between = sum(1 for s, msg in ev[i_b:i_b_done] if s == a_slot and msg.startswith("prompt processing progress"))
    a_chunks_left = sum(1 for s, msg in ev[i_b:i_a_done] if s == a_slot and msg.startswith("prompt processing progress"))
    return res["a"][0], res["b"][0], a_chunks_between, a_chunks_left, res["b"][1]


def test_tp_short_prompt_is_prefilled_before_a_long_one():
    # SRPT (the default): a short prompt that arrives while a long one is being prefilled waits for at most the chunk in flight (one decode call), then its own prefill.
    # FIFO (arrival order): it waits for the whole long prefill. The greedy outputs are the same under both orders.
    a_s, b_s, between_s, left_s, lat_s = long_then_short("srpt")
    a_f, b_f, between_f, left_f, lat_f = long_then_short("fifo")
    print(f"srpt: A chunks after B arrived and before B's prompt was done {between_s} (A had {left_s} left), B latency {lat_s:.2f} s; "
          f"fifo: {between_f} (of {left_f} left), B latency {lat_f:.2f} s")
    # the test is only valid when B arrived with several of A's chunks still to go (else both orders look alike)
    assert left_s >= 4 and left_f >= 4, (left_s, left_f)
    assert between_s <= 1, f"srpt: B waited for {between_s} of A's chunks"
    assert between_f >= left_f - 1, f"fifo: B was served before A's prefill finished ({between_f} of {left_f})"
    assert a_s == a_f and b_s == b_f, "the prefill order changed a greedy output"
    # the aging term: at 1e6 tokens of rank per second waited, A (which waited longer) outranks B at once: B waits for A as under fifo (no starvation of a long prompt)
    _, _, between_a, left_a, _ = long_then_short("srpt", {"LLAMA_DSV4_PREFILL_AGING": "1000000"})
    assert left_a >= 4 and between_a >= left_a - 1, f"aging: B was served before the long-waiting A ({between_a} of {left_a})"


def test_tp_prefix_pool_restores_a_shared_prefix():
    # three slots, two pool sequences (ids 3, 4). A runs; B shares 150 tokens with A's prompt, so B's prefill stops at 128 (the largest multiple of 128 inside the shared
    # part) and that state is copied into a pool sequence; C (another slot, never used) starts from the pool entry and prefills only its last 62 tokens. C's greedy output
    # equals C cold (cache_prompt false: no pool). Under TP the copy is one MEM_SEQ_CP_PREFIX command (every rank copies locally).
    g = Group(["--parallel", "3", "-c", "768", "-sps", "0"],
              {"LLAMA_TP_PARALLEL": "1", "LLAMA_DSV4_PREFILL_CHUNK": "16", "LLAMA_DSV4_PREFIX_POOL": "2", "LLAMA_DSV4_PREFIX_MIN": "64"})
    g.start()
    try:
        assert re.search(r"deepseek4 prefix pool: 2 pool sequences \(ids 3 \.\. 4, 256 positions each\)", g.text()), g.text()[-3000:]
        S = toks(150, 21)
        pa, pb, pc = S + toks(40, 22), S + toks(40, 23), S + toks(40, 24)
        res = {}
        ta = threading.Thread(target=complete_timed, args=(g, pa, 60, res, "a"))
        ta.start()
        time.sleep(0.3)
        complete_timed(g, pb, 4, res, "b")
        log = g.text()
        assert re.search(r"deepseek4 prefix pool: 150 tokens shared with another prompt, the state at 128 will be captured", log), log[-4000:]
        assert re.search(r"deepseek4 prefix pool: captured 128 tokens into pool sequence [34]", log), log[-4000:]
        complete_timed(g, pc, 8, res, "c")
        ta.join()
        log = g.text()
        assert re.search(r"deepseek4 prefix pool: restored 128 tokens from pool sequence [34] \(prefill 62 of 190", log), log[-4000:]
        # the server processed only C's last 62 prompt tokens (A and B processed all of theirs: nothing was pooled before them)
        assert res["c"][2] == 62 and res["a"][2] == 190 and res["b"][2] == 190, (res["a"][2], res["b"][2], res["c"][2])
        cold = complete(g, pc, 8, cache=False)
        assert res["c"][0] == cold, "C from the pool differs from C cold"
        # B's own output equals B cold too (its prefill stopped for one step at the capture point)
        assert res["b"][0] == complete(g, pb, 4, cache=False)
    finally:
        g.stop()


def test_prefix_pool_off_and_single_slot():
    # LLAMA_DSV4_PREFIX_POOL=0: no pool sequences (the memory has exactly the slots); a single slot never has a pool
    g = Group(["--parallel", "2", "-c", "512"], {"LLAMA_TP_PARALLEL": "1", "LLAMA_DSV4_PREFIX_POOL": "0"})
    g.start()
    try:
        assert "deepseek4 prefix pool" not in g.text()
        assert re.search(r"deepseek4 multi-sequence: 2 slots \(256 positions each\)", g.text()), g.text()[-3000:]
    finally:
        g.stop()
    g = Group(["-c", "512"], {})
    g.start()
    try:
        assert "deepseek4 prefix pool" not in g.text()
    finally:
        g.stop()
