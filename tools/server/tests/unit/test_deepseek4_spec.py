#!/usr/bin/env python
# Speculative decoding of deepseek4 through the server (Task 16B): `--spec-type dspark` (the DSpark stages inside the main GGUF) and `--spec-type ngram-simple`.
# CPU-only server (-ngl 0) on an ephemeral port against the tiny GGUF that carries the DSpark stages (tests/deepseek4/make_tiny_gguf.py: dsv4-tiny-mtp-f32.gguf):
#   DSV4_TINY_MTP_GGUF=<dir>/dsv4-tiny-mtp-f32.gguf LLAMA_SERVER_BIN_PATH=<build>/bin/llama-server pytest -q unit/test_deepseek4_spec.py
# What is checked:
#   * greedy completions with and without speculation are IDENTICAL token for token (the verify is exact), for dspark and for the n-gram drafter, several prompts, 120 tokens
#   * the per-request metrics show drafted and accepted tokens (timings.draft_n / draft_n_accepted) and a tokens/s figure
#   * the gate has teeth: a sampled (temperature) request is served too and finishes; a model WITHOUT stages refuses --spec-type dspark and keeps serving plain
#   * single-sequence V4 constraints and the Task 12.5 serving rules are untouched (enable_thinking, tools refused) with speculation on
# Skipped (and reported as skipped) without the environment.
import json
import os
import socket
import subprocess
import time
from pathlib import Path

import pytest
import requests

STAGES = os.environ.get("DSV4_TINY_MTP_GGUF", "")
PLAIN = os.environ.get("DSV4_TINY_GGUF", "")
BIN = os.environ.get("LLAMA_SERVER_BIN_PATH", "")

pytestmark = pytest.mark.skipif(not STAGES or not Path(STAGES).exists() or not BIN or not Path(BIN).exists(),
                                reason="DSV4_TINY_MTP_GGUF / LLAMA_SERVER_BIN_PATH not set")


@pytest.fixture(scope="module", autouse=True)
def do_something():
    # overrides conftest.py's preload of the stock test models (ServerPreset.load_all: servers on :8080 and Hugging Face downloads): nothing here needs them
    yield


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Srv:
    def __init__(self, model, *extra, env=None):
        self.port = free_port()                      # ephemeral: never :8080 / :8091 / :8092
        self.log = open(f"/tmp/dsv4_spec_server_{self.port}.log", "w")
        self.proc = subprocess.Popen([BIN, "--host", "127.0.0.1", "--port", str(self.port), "--model", model, "-ngl", "0", "-c", "512", "-b", "64", "--parallel", "1",
                                      "--jinja", "--seed", "1", "--threads", "3", "--no-webui", *extra], stdout=self.log, stderr=subprocess.STDOUT,
                                     env={**os.environ, **(env or {})})
        self.base = f"http://127.0.0.1:{self.port}"
        t0 = time.time()
        while True:
            try:
                if requests.get(self.base + "/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            assert self.proc.poll() is None, "server exited: " + open(self.log.name, errors="replace").read()[-2000:]
            assert time.time() - t0 < 180, "server did not start"
            time.sleep(0.5)

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.proc.kill()

    def complete(self, prompt, n=120, **kw):
        body = {"prompt": prompt, "n_predict": n, "temperature": 0.0, "seed": 1, "cache_prompt": False, "return_tokens": True}
        body.update(kw)
        r = requests.post(self.base + "/completion", json=body, timeout=600)
        assert r.status_code == 200, r.text
        return r.json()

    def logtext(self):
        self.log.flush()
        return open(self.log.name, errors="replace").read()


PROMPTS = ["The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog. The quick",
           "a b c d e f g h a b c d e f g h a b c d",
           "Hello, world! 1 2 3 4 5 6 7 8 9 10 1 2 3 4"]


@pytest.fixture(scope="module")
def plain_server():
    s = Srv(STAGES)
    yield s
    s.stop()


@pytest.fixture(scope="module")
def reference(plain_server):
    return {p: plain_server.complete(p) for p in PROMPTS}


@pytest.mark.parametrize("spec", ["dspark", "ngram-simple"])
def test_greedy_identical_with_speculation(spec, reference):
    extra = ["--spec-type", spec, "--draft-max", "5", "--draft-min", "1"]
    if spec == "ngram-simple":
        extra += ["--spec-ngram-size-n", "2", "--spec-ngram-size-m", "4"]
    srv = Srv(STAGES, *extra)
    try:
        total_drafted = total_accepted = 0
        for p in PROMPTS:
            got = srv.complete(p)
            want = reference[p]
            assert got["tokens"] == want["tokens"], f"{spec}: greedy tokens differ for {p!r}"
            assert got["content"] == want["content"]
            t = got.get("timings", {})
            assert t.get("predicted_per_second", 0) > 0                       # a tokens/s figure is reported per request
            total_drafted += t.get("draft_n", 0)
            total_accepted += t.get("draft_n_accepted", 0)
        # the metrics must show speculation happened (drafted tokens) and that tokens were accepted (the tiny random model repeats itself, so the n-gram drafter hits)
        assert total_drafted > 0, f"{spec}: no drafted tokens in the metrics"
        if spec == "ngram-simple":
            assert total_accepted > 0, "ngram-simple: no accepted tokens on repetitive prompts"
        print(f"{spec}: drafted {total_drafted}, accepted {total_accepted}")
        log = srv.logtext()
        assert "speculative decoding context initialized" in log
        if spec == "dspark":
            assert "snapshot rollback (drafts <= 64)" in log or "drafts <= 64" in log
    finally:
        srv.stop()


def test_greedy_identical_with_suffix_hybrid(reference):
    # Task 18B: DSpark + suffix-decoding hybrid (LLAMA_DSPARK_SUFFIX=1), candidates up to 8 drafts: the output is exactly plain greedy for every source mix
    extra = ["--spec-type", "dspark", "--draft-max", "8", "--draft-min", "1"]
    srv = Srv(STAGES, *extra, env={"LLAMA_DSPARK_SUFFIX": "1", "LLAMA_SUFFIX_DEBUG": "1"})
    try:
        total_drafted = 0
        for p in PROMPTS:
            got = srv.complete(p)
            want = reference[p]
            assert got["tokens"] == want["tokens"], f"hybrid: greedy tokens differ for {p!r}"
            total_drafted += got.get("timings", {}).get("draft_n", 0)
        log = srv.logtext()
        assert "DSpark + suffix hybrid ON" in log
        assert "suffix-dbg" in log
        assert total_drafted > 0, "hybrid: nothing was drafted"
    finally:
        srv.stop()
    assert "DSpark + suffix hybrid:" in srv.logtext()     # the destructor statistics line (source mix) is printed on shutdown


def test_dspark_sampling_request_is_served():
    srv = Srv(STAGES, "--spec-type", "dspark", "--draft-max", "5", "--draft-min", "1")
    try:
        got = srv.complete(PROMPTS[0], n=40, temperature=1.0, top_k=8, seed=3)
        assert len(got["tokens"]) == 40
        again = srv.complete(PROMPTS[0], n=40, temperature=1.0, top_k=8, seed=3)
        assert again["tokens"] == got["tokens"]                                # same seed, same speculative stream
    finally:
        srv.stop()


def test_spec_with_thinking_rules_and_tools_refusal():
    srv = Srv(STAGES, "--spec-type", "dspark", "--draft-max", "5", "--chat-template-kwargs", json.dumps({"enable_thinking": True}))
    try:
        r = requests.post(srv.base + "/apply-template", json={"messages": [{"role": "user", "content": "U"}]}, timeout=30)
        assert r.status_code == 200 and r.json()["prompt"].endswith("<｜Assistant｜><think>"), r.text
        r = requests.post(srv.base + "/v1/chat/completions", json={"messages": [{"role": "user", "content": "U"}], "max_tokens": 4,
                                                                      "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}]}, timeout=60)
        assert r.status_code == 400, r.text
        r = requests.post(srv.base + "/v1/chat/completions", json={"messages": [{"role": "user", "content": "U"}], "max_tokens": 8, "temperature": 0}, timeout=120)
        assert r.status_code == 200, r.text
    finally:
        srv.stop()


@pytest.mark.skipif(not PLAIN or not Path(PLAIN).exists(), reason="DSV4_TINY_GGUF not set")
def test_model_without_stages_refuses_dspark_and_serves_plain():
    srv = Srv(PLAIN, "--spec-type", "dspark", "--draft-max", "5")
    try:
        log = srv.logtext()
        assert "--spec-type dspark needs the DSpark stages" in log
        got = srv.complete(PROMPTS[0], n=8)
        assert len(got["tokens"]) == 8 and got.get("timings", {}).get("draft_n", 0) == 0
    finally:
        srv.stop()
