#!/usr/bin/env python
"""qwen4exp (Qwen3.8-Flash-Next) speculative decoding with the NextN / MTP head (--spec-type mtp --model-draft HEAD.gguf), single process, CPU.

Speculative decoding must be output-identical to plain greedy decoding at temperature 0. The tiny random head of tests/qwen4exp/make_mtp_head.py accepts
almost nothing, which would make equality trivially true; so the oracle hook of the driver (LLAMA_MTP_TEST_ORACLE: the plain run's own continuation,
every 4th draft replaced by a wrong token) feeds the server a stream of drafts that are partly right and partly wrong: both the acceptance path and the
checkpoint rollback of the hybrid memory (GDN state, PLE history, KV cells, QSA block maps) are exercised, and any state the rollback leaves wrong shows as
a different token.

  * plain greedy == mtp with the head's own drafts (nothing or little accepted) == mtp with oracle drafts (accepted > 0 AND rejected > 0 in the log);
  * several slots (--parallel 3, concurrent requests): each equal to its plain solo output with oracle drafts per slot;
  * the head file given with the wrong spec type, or a trunk file as --model-draft, is refused.

RED (LLAMA_MTP_TEST_RED_ROLLBACK=1 is the server's "skip the recurrent-state restore" hook): the same oracle run must DIFFER from plain.

Environment: QWEN4EXP_TINY_GGUF (qwen4exp-tiny-f32.gguf), QWEN4EXP_TINY_MTP_GGUF (qwen4exp-tiny-mtp-f32.gguf), LLAMA_SERVER_BIN_PATH.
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
HEAD = os.environ.get("QWEN4EXP_TINY_MTP_GGUF", "")
pytestmark = pytest.mark.skipif(not TINY or not HEAD or not Path(TINY).exists() or not Path(HEAD).exists(),
                                reason="QWEN4EXP_TINY_GGUF / QWEN4EXP_TINY_MTP_GGUF not set")


@pytest.fixture(scope="module", autouse=True)
def do_something():
    yield


def _server_bin() -> str:
    return os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Srv:
    def __init__(self, extra, env=None, parallel=1):
        self.server = ServerProcess()
        self.server.server_port = _free_port()
        self.log_path = tempfile.NamedTemporaryFile(prefix="q4x-mtp-", suffix=".log", delete=False).name
        self.extra, self.env, self.parallel = extra, env or {}, parallel
        self.proc = None

    def start(self, timeout=240):
        b = _server_bin()
        if not os.path.exists(b):
            pytest.skip(f"{b} not built")
        cmd = [b, "--host", "127.0.0.1", "--port", str(self.server.server_port), "-m", TINY, "-c", str(512 * self.parallel), "-b", "64", "-ub", "64",
               "--no-webui", "--temp", "0", "--seed", "1", "-ngl", "0", "-t", "2", "--no-warmup", "--parallel", str(self.parallel),
               "-ctk", "f32", "-ctv", "f32", "-fa", "off", "--metrics", *self.extra]
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, "LLAMA_CACHE": "tmp", **self.env})
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.server.make_request("GET", "/health").status_code == 200:
                    return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"server died (code {self.proc.returncode}):\n{self.text()[-6000:]}")
            time.sleep(0.5)
        raise TimeoutError(self.text()[-6000:])

    def text(self):
        self.log.flush()
        return open(self.log_path, errors="replace").read()

    def stop(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.log.close()


def toks(n, seed):
    import random
    r = random.Random(seed)
    return [r.randrange(1, 500) for _ in range(n)]


def request(s: Srv, prompt, n):
    res = s.server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n, "temperature": 0.0, "cache_prompt": False,
                                                           "return_tokens": True, "seed": 1, "ignore_eos": True}, timeout=600)
    assert res.status_code == 200, res.body
    return res.body


def complete(s: Srv, prompt, n):
    return request(s, prompt, n)["tokens"]


SPEC = ["--spec-type", "mtp", "--model-draft", HEAD, "--draft-max", "3"]
JOBS = [(toks(40, 11), 120), (toks(9, 12), 80), (toks(65, 13), 100)]


def _plain(jobs):
    s = Srv([])
    s.start()
    try:
        return [complete(s, p, n) for p, n in jobs]
    finally:
        s.stop()


def _oracle(prompt, plain):
    return ",".join(str(t) for t in prompt + plain)


def test_mtp_head_own_drafts_equal_plain_greedy():
    plain = _plain(JOBS[:2])
    s = Srv(SPEC, {"LLAMA_SERVER_SLOTS_DEBUG": "0"})
    s.start()
    try:
        for (p, n), want in zip(JOBS[:2], plain):
            assert complete(s, p, n) == want, "speculative output (the head's own drafts) differs from plain greedy"
        assert "speculative decoding with snapshot rollback" in s.text(), s.text()[-3000:]
    finally:
        s.stop()


def test_mtp_oracle_drafts_accept_and_reject_and_equal_plain_greedy():
    p, n = JOBS[0]
    (plain,) = _plain([JOBS[0]])
    s = Srv(SPEC, {"LLAMA_MTP_TEST_ORACLE": _oracle(p, plain), "LLAMA_MTP_TEST_FLIP": "4"})
    s.start()
    try:
        body = request(s, p, n)
        got = body["tokens"]
        n_drafted = body["timings"].get("draft_n", 0)
        n_accepted = body["timings"].get("draft_n_accepted", 0)
        assert n_drafted > 20, f"too few drafts ({n_drafted}): the oracle never fed the server"
        assert n_accepted > 10, f"accepted {n_accepted}/{n_drafted}: the acceptance path was not exercised"
        assert n_accepted < n_drafted, f"accepted {n_accepted}/{n_drafted}: no draft was rejected, the rollback was not exercised"
        assert got == plain, "speculative output with half-right drafts differs from plain greedy"
    finally:
        s.stop()


def test_red_a_rollback_that_does_not_restore_the_state_changes_the_output():
    """RED half: the equality above must be able to fail. With the recurrent-state rollback skipped (a server test hook: attention rolled back, snapshot redirect not taken) the GDN state keeps the rejected
    draft tokens, and the half-right oracle run no longer equals plain greedy."""
    p, n = JOBS[0]
    (plain,) = _plain([JOBS[0]])
    s = Srv(SPEC, {"LLAMA_MTP_TEST_ORACLE": _oracle(p, plain), "LLAMA_MTP_TEST_FLIP": "4", "LLAMA_SERVER_TEST_SKIP_SPEC_RESTORE": "1"})
    s.start()
    try:
        assert complete(s, p, n) != plain, "the output stayed equal without restoring the state: the equality test cannot see a wrong rollback"
    finally:
        s.stop()


def test_mtp_oracle_several_slots_equal_plain_greedy():
    plain = _plain(JOBS)
    # one oracle only matches one prompt (the hook checks the position / token), so the three slots run with the oracle of the FIRST job: that slot gets
    # half-right drafts (accepted AND rejected, with its neighbours decoding next to it and rolling back at other times), the other two get the head's own
    # drafts. Every slot must equal its plain solo output.
    s = Srv(SPEC, {"LLAMA_MTP_TEST_ORACLE": _oracle(*[JOBS[0][0], plain[0]]), "LLAMA_MTP_TEST_FLIP": "3"}, parallel=3)
    s.start()
    try:
        out = [None] * len(JOBS)

        def run(i, p, n):
            out[i] = complete(s, p, n)

        th = [threading.Thread(target=run, args=(i, p, n)) for i, (p, n) in enumerate(JOBS)]
        [t.start() for t in th]
        [t.join() for t in th]
        for i, want in enumerate(plain):
            assert out[i] == want, f"slot request {i} with speculation differs from its plain greedy output"
    finally:
        s.stop()


def test_mtp_trunk_file_as_draft_is_refused_and_serving_continues_plain():
    (plain,) = _plain([JOBS[1]])
    s = Srv(["--spec-type", "mtp", "--model-draft", TINY, "--draft-max", "3"])
    s.start()
    try:
        assert "expected an MTP-only GGUF" in s.text(), s.text()[-2000:]
        assert "speculative decoding context not initialized" in s.text()
        assert complete(s, *JOBS[1]) == plain
    finally:
        s.stop()


# ---------------------------------------------------------------------------------------------------------------------------------------------
# tensor parallelism: rank 0 + 2 workers on loopback (CPU), the tiny TP-geometry GGUF; the head and its context live on rank 0 only, the verify batch is
# the ordinary lockstep DECODE of 1 + k rows, the rollback is MEM_SEQ_RM on every rank (the snapshot rows are per rank slices)
TP_TINY = os.environ.get("QWEN4EXP_TP_TINY_GGUF", "")
TP_HEAD = os.environ.get("QWEN4EXP_TP_TINY_MTP_GGUF", "")
tp_only = pytest.mark.skipif(not TP_TINY or not TP_HEAD or not Path(TP_TINY).exists() or not Path(TP_HEAD).exists(),
                             reason="QWEN4EXP_TP_TINY_GGUF / QWEN4EXP_TP_TINY_MTP_GGUF (the --geometry tp fixtures) not set")


def _tp_group(extra, env, wire="f16"):
    """the multiseq helper's Group, with the ranks on --tp-wire `wire` (rank 0 through extra, the workers through a wrapper script of the worker binary)"""
    import test_qwen4exp_multiseq as ms
    ms.TINY = TP_TINY      # the group helper reads the module global
    wrapper = tempfile.NamedTemporaryFile("w", prefix="q4x-worker-", suffix=".sh", delete=False)
    wrapper.write(f'#!/bin/sh\nexec "{ms._worker_bin()}" "$@" --tp-wire {wire}\n')
    wrapper.close()
    os.chmod(wrapper.name, 0o755)
    os.environ["LLAMA_TP_WORKER_BIN"] = wrapper.name   # the helper reads the worker path from the process environment
    g = ms.Group(extra + ["--tp-wire", wire], env, tp=True, n_ctx=1024)
    return g


def _tp_complete(g, p, n):
    return g.server.make_request("POST", "/completion", data={"prompt": p, "n_predict": n, "temperature": 0.0, "cache_prompt": False, "return_tokens": True,
                                                              "seed": 1, "ignore_eos": True}, timeout=600).body


@tp_only
def test_tp_mtp_oracle_drafts_equal_plain_greedy():
    p, n = toks(40, 21), 100
    g = _tp_group([], {})
    g.start()
    try:
        plain = _tp_complete(g, p, n)["tokens"]
    finally:
        g.stop()
    g = _tp_group(["--spec-type", "mtp", "--model-draft", TP_HEAD, "--draft-max", "3"],
                  {"LLAMA_MTP_TEST_ORACLE": _oracle(p, plain), "LLAMA_MTP_TEST_FLIP": "4"})
    g.start()
    try:
        body = _tp_complete(g, p, n)
        t = body["timings"]
        assert t.get("draft_n", 0) > 20 and 10 < t.get("draft_n_accepted", 0) < t["draft_n"], t
        assert body["tokens"] == plain, "speculative decoding under tensor parallelism differs from plain greedy"
        assert "snapshot rollback" in g.text(), g.text()[-3000:]
    finally:
        g.stop()
