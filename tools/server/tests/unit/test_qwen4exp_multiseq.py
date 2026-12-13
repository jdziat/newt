#!/usr/bin/env python
"""qwen4exp (Qwen3.8-Flash-Next) with several slots: single process and under tensor parallelism.

A real TP group on loopback: llama-server (rank 0) + two llama-tp-worker processes, all CPU, on the tiny TP-geometry qwen4exp GGUF of
tests/qwen4exp/make_fixtures.py DIR --geometry tp. LLAMA_TP_PARALLEL=1 keeps --parallel under TP; the server accepts several slots for
deepseek4 and qwen4exp only.

  * concurrent requests of different lengths all complete, each equal to its solo greedy output, and the short one does not queue behind the long one;
  * n_cmpl = 2 (the server copies the parent's state into the child slot: MEM_SEQ_CP_PREFIX under TP) gives two copies of the solo output;
  * a single-process server with --parallel and kv_unified on logs that qwen4exp turned it off, and is still exact per slot.

Environment: QWEN4EXP_TINY_GGUF (qwen4exp-tiny-f32.gguf of the --geometry tp fixtures), LLAMA_SERVER_BIN_PATH, LLAMA_TP_WORKER_BIN (default: next to
the server). Skipped without them.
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

TINY = os.environ.get("QWEN4EXP_TINY_GGUF", "")
pytestmark = pytest.mark.skipif(not TINY or not Path(TINY).exists(), reason="QWEN4EXP_TINY_GGUF (tiny qwen4exp GGUF) not set")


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

    def __init__(self, extra: list[str], env: dict, tp: bool = True, n_ctx: int = 1024, exact: bool = os.environ.get("Q4X_MS_DEFAULTS") is None):
        self.server = ServerProcess()
        self.server.server_port = _free_port()
        self.hub_port = _free_port()
        self.log_path = tempfile.NamedTemporaryFile(prefix="q4x-ms-", suffix=".log", delete=False).name
        self.procs: list[subprocess.Popen] = []
        # exact: f32 KV cache and no flash attention. The server defaults (f16 KV, flash attention) add ~1e-3 of rounding that differs between a batch and a
        # solo run, and this random tiny model has top-2 logit gaps down to 0.01, so greedy tokens could flip: equality is asserted on the exact context only
        self.extra, self.env, self.tp, self.n_ctx = extra + (["-ctk", "f32", "-ctv", "f32", "-fa", "off"] if exact else []), env, tp, n_ctx

    def start(self, timeout: int = 240) -> None:
        srv, wrk = _server_bin(), _worker_bin()
        for b in ([srv, wrk] if self.tp else [srv]):
            if not os.path.exists(b):
                pytest.skip(f"{b} not built")
        env = {**os.environ, "LLAMA_CACHE": "tmp", **self.env}
        common = ["-ngl", "0", "-t", "2", "--no-warmup"]
        tp = ["--tp", "3", "--tp-timeout-ms", "120000"] if self.tp else []
        cmd = [srv, "--host", "127.0.0.1", "--port", str(self.server.server_port), "-m", TINY, "-c", str(self.n_ctx), "-b", "64", "-ub", "64", "--no-webui",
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
    return [r.randrange(1, 500) for _ in range(n)]


def request(g: Group, prompt, n_predict, **kw):
    res = g.server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": False,
                                                           "return_tokens": True, "seed": 1, "ignore_eos": True, **kw}, timeout=600)
    assert res.status_code == 200, res.body
    return res.body


def complete(g: Group, prompt, n_predict):
    return request(g, prompt, n_predict)["tokens"]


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


JOBS = [(toks(70, 1), 150, 0.0), (toks(9, 2), 60, 0.01), (toks(33, 3), 120, 0.02), (toks(100, 4), 90, 0.03)]


def _decode_counters(g: Group):
    """(decode calls, busy slots summed over the calls) from /metrics"""
    res = g.server.make_request("GET", "/metrics")
    assert res.status_code == 200
    text = res.body if isinstance(res.body, str) else str(res.body)
    n = float(re.search(r"n_decode_total\s+([0-9.e+]+)", text).group(1))
    r = float(re.search(r"n_busy_slots_per_decode\s+([0-9.e+]+)", text).group(1))
    return n, r * n


def _check_concurrent(g: Group):
    solo = [complete(g, p, n) for p, n, _ in JOBS]
    n0, b0 = _decode_counters(g)
    got = concurrent(g, JOBS)
    n1, b1 = _decode_counters(g)
    for i, ((t, _), s) in enumerate(zip(got, solo)):
        assert len(t) == JOBS[i][1]
        assert t == s, f"request {i} next to the others differs from its solo run"
    # the requests really shared decode calls (the tiny model is too fast for wall-clock ordering): 420 generated tokens, mostly 2-4 slots per call
    per_call = (b1 - b0) / max(n1 - n0, 1)
    assert per_call > 1.5, f"{per_call:.2f} busy slots per decode call over {n1 - n0:.0f} calls: the requests ran one after the other"
    return solo


def test_tp_qwen4exp_several_slots():
    g = Group(["--parallel", "4", "--metrics"], {"LLAMA_TP_PARALLEL": "1"})
    g.start()
    try:
        assert "parallel slots: --parallel forced to 1" not in g.text()
        assert re.search(r"qwen4exp under tensor parallelism: 4 slots \(256 positions each\)", g.text()), g.text()[-3000:]
        solo = _check_concurrent(g)
        # n_cmpl = 2: the child slot gets the parent's state by MEM_SEQ_CP_PREFIX (seq_cp is refused under TP)
        body = request(g, JOBS[2][0], JOBS[2][1], n_cmpl=2)
        outs = body if isinstance(body, list) else body.get("results", [body])
        assert len(outs) == 2, body
        for o in outs:
            assert o["tokens"] == solo[2], "an n_cmpl copy differs from the solo output"
        assert "could not be copied" not in g.text()
    finally:
        g.stop()


def test_tp_qwen4exp_without_the_flag_stays_one_slot():
    g = Group(["--parallel", "4"], {})
    g.start()
    try:
        assert "parallel slots: --parallel forced to 1" in g.text()
    finally:
        g.stop()


def test_single_process_qwen4exp_several_slots_kv_unified_off():
    g = Group(["--parallel", "4", "-kvu", "--metrics"], {}, tp=False)
    g.start()
    try:
        assert "qwen4exp: kv_unified turned off for 4 sequences" in g.text(), g.text()[-3000:]
        _check_concurrent(g)
    finally:
        g.stop()
