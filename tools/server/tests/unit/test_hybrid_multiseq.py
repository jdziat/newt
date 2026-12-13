#!/usr/bin/env python
"""Hybrid / recurrent models with several slots in the generic slot loop: a slot starting a new prompt must reset ITS sequence only.

The hybrid start of a prompt used to clear the whole memory, which wiped the other slots' KV cells and recurrent state mid-generation (first found on
qwen4exp, test_qwen4exp_multiseq.py; the same server code runs every hybrid and recurrent arch). Single-process CPU servers on the tiny random GGUFs of
tests/hybrid/make_tiny_hybrid.py (qwen3next: a hybrid memory; mamba: a pure recurrent memory):

  * the reference is a --parallel 1 server (one slot, the full clear at every prompt);
  * a --parallel 4 server: sequential requests (a freed recurrent cell is taken again: rs_z zeroing), concurrent requests of different lengths, and
    a staggered wave (prompts start while the other slots generate) all equal the reference, and the requests really shared decode calls;
  * n_cmpl = 2 (seq_cp of the hybrid / recurrent memory into the child slot) gives two copies of the reference;
  * the same with -kvu (one unified KV stream).

Environment: HYBRID_TINY_DIR (the output directory of make_tiny_hybrid.py), LLAMA_SERVER_BIN_PATH. Skipped without them.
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

DIR = os.environ.get("HYBRID_TINY_DIR", "")
pytestmark = pytest.mark.skipif(not DIR or not Path(DIR).is_dir(), reason="HYBRID_TINY_DIR (tests/hybrid/make_tiny_hybrid.py output) not set")
ARCHS = ["qwen3next", "mamba"]


@pytest.fixture(scope="module", autouse=True)
def do_something():
    # overrides conftest.py's preload of the stock test models (servers on :8080, downloads): nothing here needs them
    yield


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, arch: str, extra: list[str]):
        self.http = ServerProcess()
        self.http.server_port = _free_port()
        self.model = str(Path(DIR) / f"{arch}-tiny-f32.gguf")
        self.extra = extra
        self.log_path = tempfile.NamedTemporaryFile(prefix=f"hyb-ms-{arch}-", suffix=".log", delete=False).name

    def __enter__(self):
        srv = os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")
        if not os.path.exists(srv):
            pytest.skip(f"{srv} not built")
        if not os.path.exists(self.model):
            pytest.skip(f"{self.model} missing")
        # f32 KV, no flash attention: a batch and a solo run must give bit-comparable logits (random tiny models have small top-2 gaps)
        cmd = [srv, "--host", "127.0.0.1", "--port", str(self.http.server_port), "-m", self.model, "-c", "2048", "-b", "64", "-ub", "64", "--no-webui",
               "--temp", "0", "--seed", "1", "-ngl", "0", "-t", "2", "--no-warmup", "--metrics", "-ctk", "f32", "-ctv", "f32", "-fa", "off", *self.extra]
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, "LLAMA_CACHE": "tmp"})
        t0 = time.time()
        while time.time() - t0 < 120:
            try:
                if self.http.make_request("GET", "/health").status_code == 200:
                    return self
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"server died ({self.proc.returncode}):\n{open(self.log_path).read()[-4000:]}")
            time.sleep(0.3)
        raise TimeoutError(open(self.log_path).read()[-4000:])

    def __exit__(self, *a):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()

    def request(self, prompt, n_predict, **kw):
        res = self.http.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": False,
                                                                  "return_tokens": True, "seed": 1, "ignore_eos": True, **kw}, timeout=300)
        assert res.status_code == 200, res.body
        return res.body

    def complete(self, prompt, n_predict):
        return self.request(prompt, n_predict)["tokens"]

    def counters(self):
        text = self.http.make_request("GET", "/metrics").body
        text = text if isinstance(text, str) else str(text)
        n = float(re.search(r"n_decode_total\s+([0-9.e+]+)", text).group(1))
        r = float(re.search(r"n_busy_slots_per_decode\s+([0-9.e+]+)", text).group(1))
        return n, r * n


def toks(n, seed):
    import random
    r = random.Random(seed)
    return [r.randrange(10, 500) for _ in range(n)]


# (prompt, n_predict, start delay s). WAVE starts prompts while the earlier slots generate, so a prompt start meets slots mid-generation
JOBS = [(toks(70, 1), 120, 0.0), (toks(9, 2), 50, 0.0), (toks(33, 3), 100, 0.0), (toks(100, 4), 80, 0.0)]
WAVE = [(toks(40, 5), 160, 0.0), (toks(12, 6), 40, 0.15), (toks(55, 7), 60, 0.3), (toks(20, 8), 30, 0.45)]


def concurrent(s: Server, jobs):
    out = [None] * len(jobs)

    def run(i, prompt, n, delay):
        time.sleep(delay)
        out[i] = s.complete(prompt, n)

    th = [threading.Thread(target=run, args=(i, *j)) for i, j in enumerate(jobs)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return out


def reference(arch):
    with Server(arch, ["--parallel", "1"]) as s:
        return [s.complete(p, n) for p, n, _ in JOBS + WAVE]


@pytest.mark.parametrize("kvu", [False, True], ids=["kv-split", "kvu"])
@pytest.mark.parametrize("arch", ARCHS)
def test_several_slots_equal_one_slot(arch, kvu):
    ref = reference(arch)
    # the random model's output depends on its context (otherwise a wiped state could not be seen)
    assert len({tuple(r[:20]) for r in ref}) == len(ref), "the tiny model gives the same continuation for different prompts"
    with Server(arch, ["--parallel", "4"] + (["-kvu"] if kvu else [])) as s:
        seq = [s.complete(p, n) for p, n, _ in JOBS + WAVE]
        for i, (a, b) in enumerate(zip(seq, ref)):
            assert a == b, f"{arch}: sequential request {i} on a re-used slot differs from the 1-slot server"
        n0, b0 = s.counters()
        got = concurrent(s, JOBS)
        n1, b1 = s.counters()
        for i, (a, b) in enumerate(zip(got, ref)):
            assert a == b, f"{arch}: concurrent request {i} differs from its solo run (another slot's prompt start wiped its state?)"
        per_call = (b1 - b0) / max(n1 - n0, 1)
        assert per_call > 1.5, f"{per_call:.2f} busy slots per decode call: the requests ran one after the other"
        got = concurrent(s, WAVE)
        for i, (a, b) in enumerate(zip(got, ref[len(JOBS):])):
            assert a == b, f"{arch}: staggered request {i} differs from its solo run"
        # n_cmpl = 2: the child slot gets the parent's whole state (seq_cp of the hybrid / recurrent memory)
        body = s.request(JOBS[2][0], JOBS[2][1], n_cmpl=2)
        outs = body if isinstance(body, list) else body.get("results", [body])
        assert len(outs) == 2, body
        for o in outs:
            assert o["tokens"] == ref[2], f"{arch}: an n_cmpl copy differs from the solo output"
