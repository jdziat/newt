"""Tensor parallelism (glm-dsa): the server on rank 0 of a TP group.

A real group on loopback: llama-server (rank 0) + two llama-tp-worker processes, all CPU, on the tiny synthetic glm-dsa GGUF
(`test-tp-lockstep --write-tiny PATH`, or GLM_DSA_TINY_GGUF=/path/to.gguf). The tests are skipped when the binaries are missing.

Environment:
  LLAMA_SERVER_BIN_PATH      llama-server (as the other server tests)
  LLAMA_TP_WORKER_BIN   llama-tp-worker (default: next to the server binary)
  GLM_DSA_TINY_GGUF          the tiny model (default: generated with TP_LOCKSTEP_BIN --write-tiny)
  TP_LOCKSTEP_BIN            build/bin/test-tp-lockstep
"""
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time

import pytest
from utils import *


def _server_bin() -> str:
    return os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")


def _worker_bin() -> str:
    if "LLAMA_TP_WORKER_BIN" in os.environ:
        return os.environ["LLAMA_TP_WORKER_BIN"]
    return os.path.join(os.path.dirname(_server_bin()), "llama-tp-worker")


def _tiny_model(tmp_path_factory) -> str:
    if "GLM_DSA_TINY_GGUF" in os.environ:
        return os.environ["GLM_DSA_TINY_GGUF"]
    gen = os.environ.get("TP_LOCKSTEP_BIN")
    if not gen or not os.path.exists(gen):
        pytest.skip("no tiny glm-dsa GGUF: set GLM_DSA_TINY_GGUF or TP_LOCKSTEP_BIN (build/bin/test-tp-lockstep)")
    out = str(tmp_path_factory.mktemp("tp") / "glm-dsa-tiny.gguf")
    subprocess.run([gen, "--write-tiny", out], check=True)
    return out


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class TpGroup:
    """rank 0 (the server) + 2 workers; ServerProcess is only used for its HTTP helpers"""

    def __init__(self, model: str, server_extra: list[str], extra_env: dict | None = None, worker_extra: list[str] | None = None):
        self.model = model
        self.extra_env = extra_env or {}
        self.server = ServerProcess()
        self.server.server_port = _free_port()
        self.hub_port = _free_port()
        self.log_path = tempfile.NamedTemporaryFile(prefix="tp-server-", suffix=".log", delete=False).name
        self.procs: list[subprocess.Popen] = []
        self.server_extra = server_extra
        self.worker_extra = worker_extra or []  # e.g. --tp-wire f16: every rank must use the same wire

    def start(self, timeout: int = 180) -> None:
        srv = _server_bin()
        wrk = _worker_bin()
        for b in (srv, wrk):
            if not os.path.exists(b):
                pytest.skip(f"{b} not built (needs the server and tools; see docs for the TP build)")
        common = ["--tp", "3", "--tp-timeout-ms", "120000", "-ngl", "0", "-t", "2", "--no-warmup"]
        # pin the feature on so an exported =0 (or a changed default) cannot change what these tests exercise; a fixture's own extra_env
        # comes last and may still set LLAMA_TP_CKPT explicitly (e.g. "0" to exercise the checkpoint-off path)
        env = {**os.environ, "LLAMA_CACHE": "tmp", "LLAMA_TP_CKPT": "1", **self.extra_env}
        worker_env = {k: v for k, v in env.items() if k != "LLAMA_TP_CKPT"}  # workers never consult it: rank 0 decides
        server_cmd = [srv, "--host", "127.0.0.1", "--port", str(self.server.server_port), "-m", self.model, "--tp-rank", "0",
                      "--tp-listen-port", str(self.hub_port), "-c", "512", "-b", "64", "-ub", "32", "--no-webui",
                      *common, *self.server_extra]
        self.log = open(self.log_path, "w")
        self.procs.append(subprocess.Popen(server_cmd, stdout=self.log, stderr=subprocess.STDOUT, env=env))
        for rank in (1, 2):
            wlog = open(self.log_path + f".w{rank}", "w")
            self.procs.append(subprocess.Popen([wrk, "--tp-rank", str(rank), "--tp-hub", f"127.0.0.1:{self.hub_port}", *common, *self.worker_extra],
                                               stdout=wlog, stderr=subprocess.STDOUT, env=worker_env))
        t0 = time.time()
        while time.time() - t0 < timeout:
            try:
                if self.server.make_request("GET", "/health").status_code == 200:
                    return
            except Exception:
                pass
            if self.procs[0].poll() is not None:
                raise RuntimeError(f"rank 0 died (code {self.procs[0].returncode}):\n{self.text()}")
            time.sleep(0.5)
        raise TimeoutError(f"TP group did not come up in {timeout} s:\n{self.text()}")

    def text(self) -> str:
        self.log.flush()
        return open(self.log_path).read()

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


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    return _tiny_model(tmp_path_factory)


_HOSTILE_ARGS = ["--cache-ram", "4096", "--parallel", "4", "--context-shift", "--cache-reuse", "64",
                 "--ctx-checkpoints", "8", "--slots"]


@pytest.fixture
def group(tiny_model):
    # a hostile configuration: everything the guards must switch off is switched ON
    g = TpGroup(tiny_model, [*_HOSTILE_ARGS, "--slot-save-path", tempfile.mkdtemp(prefix="tp-slots-")])
    g.start()
    yield g
    g.stop()


@pytest.fixture
def group_gather_fails(tiny_model):
    # every rank's state gather fails (test hook in llama-tp-cmd.cpp): an equal failure, the group stays alive
    g = TpGroup(tiny_model, [*_HOSTILE_ARGS, "--slot-save-path", tempfile.mkdtemp(prefix="tp-slots-")],
                extra_env={"LLAMA_TP_TEST_FAIL_GATHER": "1"})
    g.start()
    yield g
    g.stop()


def _complete(g: TpGroup, tokens, n_predict=4, **kw):
    body = {"prompt": tokens, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": True, **kw}
    return g.server.make_request("POST", "/completion", data=body, timeout=120)


def test_server_guards_under_tp(group):
    log = group.text()
    # every guard says so, in words (prompt reuse and context checkpoints are NOT among them: Task 19 gathers the recurrent shards to rank 0)
    for what in ("the prompt cache", "context shift", "KV cache reuse", "parallel slots: --parallel forced to 1"):
        assert re.search(re.escape(what) + r"[^\n]*is disabled under tensor parallelism", log), f"no guard log for {what}"
    assert not re.search(r"context checkpoints[^\n]*is disabled under tensor parallelism", log)
    assert not re.search(r"prompt reuse[^\n]*is disabled under tensor parallelism", log)
    props = group.server.make_request("GET", "/props")
    assert props.status_code == 200
    assert props.body["total_slots"] == 1
    # a short prompt (below the 64-position checkpoint floor) is simply re-processed: same output twice
    prompt = [3, 5, 7, 11, 13, 17, 19, 23]
    first = _complete(group, prompt)
    assert first.status_code == 200, first.body
    second = _complete(group, prompt)
    assert second.status_code == 200, second.body
    assert first.body["content"] == second.body["content"]  # greedy: same tokens


def _long_prompt(n: int, seed: int) -> list[int]:
    # deterministic token ids inside the tiny vocabulary (32); never the same run of 4 twice in a row
    return [(seed * 7 + i * 5 + (i // 3) * 11) % 32 for i in range(n)]


def _cold(g: TpGroup, tokens, n_predict=6):
    res = _complete(g, tokens, n_predict=n_predict, cache_prompt=False)
    assert res.status_code == 200, res.body
    return res.body["content"]


def test_prefix_reuse_follow_up_prefills_only_the_suffix(group):
    # Task 19: the follow-up shares a long prefix with the previous request; the checkpoint taken near the end of that prompt (KDA state,
    # gathered from all three ranks) is restored and only the suffix is prefilled. Output equals a cold run of the same prompt.
    base = _long_prompt(200, 1)
    first = _complete(group, base, n_predict=6)
    assert first.status_code == 200, first.body
    assert "created context checkpoint" in group.text()
    follow = base + _long_prompt(40, 2)
    res = _complete(group, follow, n_predict=6)
    assert res.status_code == 200, res.body
    cached = res.body["timings"]["cache_n"]
    assert cached >= 100, f"the follow-up reused only {cached} tokens of a {len(base)}-token shared prefix"
    assert "restored context checkpoint" in group.text()
    assert res.body["content"] == _cold(group, follow)
    # a further follow-up of the follow-up: the checkpoint chain keeps working
    third = follow + _long_prompt(25, 3)
    res3 = _complete(group, third, n_predict=6)
    assert res3.status_code == 200, res3.body
    assert res3.body["timings"]["cache_n"] >= 100
    assert res3.body["content"] == _cold(group, third)
    for p in group.procs:
        assert p.poll() is None, "a TP process died"


def test_unrelated_prompt_after_a_checkpoint_starts_clean(group):
    base = _long_prompt(200, 1)
    assert _complete(group, base).status_code == 200
    # a different prompt: nothing reused, same output as a cold run
    other = _long_prompt(210, 9)
    res = _complete(group, other, n_predict=6)
    assert res.status_code == 200, res.body
    assert res.body["timings"]["cache_n"] == 0  # always reported (result_timings::to_json)
    assert res.body["content"] == _cold(group, other)
    # shares only a short head with the cached prompt, then diverges: the stale recurrent state must not leak in
    cached_prompt = _long_prompt(200, 4)
    assert _complete(group, cached_prompt).status_code == 200
    diverge = cached_prompt[:5] + _long_prompt(190, 6)
    res = _complete(group, diverge, n_predict=6)
    assert res.status_code == 200, res.body
    assert res.body["content"] == _cold(group, diverge)
    # the same prompt again (state is ahead of the prompt, the newest checkpoint is restored or the prompt starts clean): same output
    res = _complete(group, diverge, n_predict=6)
    assert res.status_code == 200, res.body
    assert res.body["content"] == _cold(group, diverge)
    for p in group.procs:
        assert p.poll() is None, "a TP process died"


def test_requests_needing_unsupported_calls_fail_cleanly(group):
    # slot save / restore need the state API, which is refused under TP: a clean error, never a crash
    res = group.server.make_request("POST", "/slots/0?action=save", data={"filename": "x.bin"})
    assert res.status_code >= 400
    res = group.server.make_request("POST", "/slots/0?action=restore", data={"filename": "x.bin"})
    assert res.status_code >= 400
    # the group is intact afterwards
    assert group.server.make_request("GET", "/health").status_code == 200
    ok = _complete(group, [3, 5, 7, 11])
    assert ok.status_code == 200, ok.body
    for p in group.procs:
        assert p.poll() is None, "a TP process died"


def test_rank0_only_features_are_refused_cleanly(group):
    # per-request backend sampling would attach sampler nodes to rank 0's graph only: a clean 400, and the group stays intact
    res = _complete(group, [3, 5, 7, 11], backend_sampling=True)
    assert res.status_code == 400, res.body
    assert "backend sampling is not supported under tensor parallelism" in json.dumps(res.body)
    # /lora-adapters POST, fine-tuning and expert profiling are refused with a clear error
    res = group.server.make_request("POST", "/lora-adapters", data=[{"id": 0, "scale": 0.5}])
    assert res.status_code >= 400 and "tensor parallelism" in json.dumps(res.body), res.body
    for path in ("/v1/fine-tuning/jobs", "/v1/fine-tuning/sweeps", "/v1/expert-profile"):
        res = group.server.make_request("POST", path, data={"model": "x"})
        assert res.status_code == 501 and "tensor parallelism" in json.dumps(res.body), (path, res.body)
    ok = _complete(group, [3, 5, 7, 11])
    assert ok.status_code == 200, ok.body
    for p in group.procs:
        assert p.poll() is None, "a TP process died"


def test_server_exits_when_the_group_dies(group):
    # kill a worker: rank 0 must notice (heartbeat or the next command), log the reason and exit nonzero so a supervisor restarts it
    group.procs[1].kill()
    deadline = time.time() + 60
    while time.time() < deadline and group.procs[0].poll() is None:
        try:
            _complete(group, [3, 5, 7], n_predict=2)
        except Exception:
            pass
        time.sleep(0.5)
    assert group.procs[0].poll() is not None, "rank 0 kept running after the group died"
    assert group.procs[0].returncode != 0
    assert "tensor-parallel group failed" in group.text()
    assert group.procs[2].wait(timeout=30) != 0  # the other worker left too


def test_failed_gather_stores_no_checkpoint_and_requests_still_answer(group_gather_fails):
    # Task 21: a failed gather used to store a 0-byte checkpoint that "restored" successfully and forced a full re-prefill every time.
    g = group_gather_fails
    base = _long_prompt(200, 1)
    first = _complete(g, base, n_predict=6)
    assert first.status_code == 200, first.body
    log = g.text()
    assert "failed to get the context checkpoint size" in log
    assert "created context checkpoint" not in log
    follow = base + _long_prompt(40, 2)
    res = _complete(g, follow, n_predict=6)
    assert res.status_code == 200, res.body
    log = g.text()
    assert "restored context checkpoint" not in log
    assert "size = 0.000 MiB" not in log
    # no checkpoint to restore: a clean start (or the live-state keep path), and the answer equals a cold run
    assert res.body["content"] == _cold(g, follow)
    for p in g.procs:
        assert p.poll() is None, "a TP process died"


def test_follow_up_of_prompt_plus_output_reuses_the_live_state(group):
    # Task 21: the common chat case. Request 2 = request 1's prompt + request 1's generated tokens + a new suffix. The recurrent state in memory is
    # the state after the previous prompt + output (minus the last sampled token, which was never decoded), so the server keeps it
    # (the "one token short" path) instead of restoring a checkpoint.
    base = _long_prompt(200, 1)
    n_predict = 6
    first = _complete(group, base, n_predict=n_predict, return_tokens=True)
    assert first.status_code == 200, first.body
    out = first.body["tokens"]
    assert len(out) == n_predict, first.body
    restores_before = group.text().count("restored context checkpoint")
    follow = base + out + _long_prompt(20, 5)
    res = _complete(group, follow, n_predict=6)
    assert res.status_code == 200, res.body
    cached = res.body["timings"]["cache_n"]
    assert cached >= len(base) + n_predict - 1, f"reused only {cached} of the {len(base) + n_predict} previous prompt + output tokens"
    assert group.text().count("restored context checkpoint") == restores_before, "a checkpoint was restored: the live state path did not run"
    assert res.body["content"] == _cold(group, follow)
    # chain it: the same shape again on the follow-up's own output
    out2 = _complete(group, follow, n_predict=n_predict, return_tokens=True).body["tokens"]
    third = follow + out2 + _long_prompt(10, 6)
    res3 = _complete(group, third, n_predict=6)
    assert res3.status_code == 200, res3.body
    assert res3.body["timings"]["cache_n"] >= len(follow) + n_predict - 1
    assert res3.body["content"] == _cold(group, third)
    # a different prompt afterwards starts clean
    other = _long_prompt(210, 9)
    res = _complete(group, other, n_predict=6)
    assert res.status_code == 200, res.body
    assert res.body["timings"]["cache_n"] == 0  # always reported (result_timings::to_json)
    assert res.body["content"] == _cold(group, other)
    for p in group.procs:
        assert p.poll() is None, "a TP process died"
