#!/usr/bin/env python
# Serving glue for deepseek4 (Task 12.5 step 6): the server
#   * passes `enable_thinking` into the template explicitly (the request's / --chat-template-kwargs value, else the server default), and
#   * with the DSML chat template (models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja, what the converter writes) renders tools and tool messages and refuses a
#     forced tool_choice ("required" / a named function: no grammar can enforce the DSML format); with the older simple template of already converted GGUFs
#     it refuses every tool request (tools, tool_choice, tool / tool_calls messages) with a clear 400 instead of letting the template raise.
# Runs a CPU-only server (-ngl 0) on an ephemeral port against the tiny deepseek4 GGUF of tests/deepseek4/make_tiny_gguf.py:
#   DSV4_TINY_GGUF=<dir>/dsv4-tiny-f32.gguf LLAMA_SERVER_BIN_PATH=<build>/bin/llama-server pytest -q unit/test_deepseek4.py
# Skipped (and reported as skipped) without DSV4_TINY_GGUF.
import os
import socket
import sys
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(path))

from utils import *  # noqa: E402,F403

server: ServerProcess

TINY = os.environ.get("DSV4_TINY_GGUF", "")

THINK = "<｜Assistant｜><think>"       # `<｜Assistant｜><think>`
CHAT = "<｜Assistant｜></think>"       # `<｜Assistant｜></think>`

pytestmark = pytest.mark.skipif(not TINY or not Path(TINY).exists(), reason="DSV4_TINY_GGUF (tiny deepseek4 GGUF) not set")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def make_server(**kw) -> "ServerProcess":
    s = ServerProcess()
    s.model_file = TINY
    s.model_alias = "dsv4-tiny"
    s.server_host = "127.0.0.1"
    s.server_port = free_port()          # ephemeral: never :8080 / :8091
    s.n_gpu_layer = 0
    s.n_ctx = 256
    s.n_batch = 64
    s.n_slots = 1
    s.n_predict = 4
    s.jinja = True
    s.seed = 1
    for k, v in kw.items():
        setattr(s, k, v)
    return s


MSGS = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]


def apply_template(srv, **extra):
    body = {"messages": MSGS}
    body.update(extra)
    return srv.make_request("POST", "/apply-template", data=body)


@pytest.fixture(scope="module", autouse=True)
def do_something():
    # overrides conftest.py's preload of the stock test models (ServerPreset.load_all: servers on :8080 and Hugging Face downloads): nothing here needs them
    yield


def started(**kw) -> "ServerProcess":
    # conftest stops every server after each test, so each test starts its own (the tiny model loads in about 1 s)
    s = make_server(**kw)
    s.start(timeout_seconds=120)
    return s


def test_default_and_request_modes_are_explicit():
    srv = started()
    res = apply_template(srv)
    assert res.status_code == 200, res.body
    # the default is what the server resolved (generic template: its support probe sees no difference, so thinking is off) and it is PASSED to the template
    assert res.body["prompt"].endswith(CHAT), res.body["prompt"]
    assert res.body["prompt"].startswith("<\uff5cbegin\u2581of\u2581sentence\uff5c>S<\uff5cUser\uff5c>U")
    # a request kwarg selects either mode
    on = apply_template(srv, chat_template_kwargs={"enable_thinking": True})
    off = apply_template(srv, chat_template_kwargs={"enable_thinking": False})
    assert on.status_code == 200 and off.status_code == 200
    assert on.body["prompt"].endswith(THINK), on.body["prompt"]
    assert off.body["prompt"].endswith(CHAT), off.body["prompt"]
    assert on.body["prompt"] != off.body["prompt"]
    # a string is not a boolean: refused by the existing check, not rendered as chat mode
    bad = apply_template(srv, chat_template_kwargs={"enable_thinking": "yes"})
    assert bad.status_code == 400, bad.body


PROBE_TEMPLATE = "{% if enable_thinking is defined %}DEFINED:{{ enable_thinking }}{% else %}UNDEFINED{% endif %}"


def test_enable_thinking_is_a_defined_template_variable(tmp_path):
    # With the real V4 template the explicit value and an undefined variable render the same chat prompt, so the explicit pass is observed with a probe template
    # (loaded over the model's own): it prints whether `enable_thinking` reached the template at all, and with which value.
    probe = tmp_path / "probe.jinja"
    probe.write_text(PROBE_TEMPLATE)
    srv = started(chat_template_file=str(probe))
    res = apply_template(srv)
    assert res.status_code == 200, res.body
    assert res.body["prompt"] == "DEFINED:False", res.body["prompt"]            # the server default (false), passed explicitly
    res = apply_template(srv, chat_template_kwargs={"enable_thinking": True})
    assert res.status_code == 200 and res.body["prompt"] == "DEFINED:True", res.body


def test_chat_completion_still_works():
    srv = started()
    res = srv.make_request("POST", "/chat/completions", data={"messages": MSGS, "max_tokens": 3, "temperature": 0.0})
    assert res.status_code == 200, res.body
    assert res.body["usage"]["completion_tokens"] >= 1
    # tool_choice auto / none are what an OpenAI client sends by default: not a tool request
    for tc in ("auto", "none", None):   # null = absent (an OpenAI client library serialises an unset tool_choice as null)
        res = srv.make_request("POST", "/chat/completions", data={"messages": MSGS, "max_tokens": 2, "tool_choice": tc})
        assert res.status_code == 200, (tc, res.body)


TOOL = {"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}

TOOL_REQUESTS = [
    {"tools": [TOOL]},
    {"tools": [TOOL], "tool_choice": "none"},
    {"tool_choice": "required"},
    {"tool_choice": {"type": "function", "function": {"name": "get_weather"}}},
    {"messages": MSGS + [{"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]}]},
    {"messages": MSGS + [{"role": "tool", "tool_call_id": "1", "content": "sunny"}]},
]

# the simple template that GGUFs converted before DSML support carry: it raises on tools, so the server refuses tool requests up front
LEGACY_TEMPLATE = (
    "{{- bos_token -}}{%- if tools is defined and tools -%}{{- raise_exception('deepseek4 chat template: tools are not supported yet (DSML tool prompt not implemented)') -}}{%- endif -%}"
    "{%- for m in messages -%}{%- if m['role'] == 'system' -%}{{- m['content'] -}}{%- elif m['role'] == 'user' -%}{{- '<｜User｜>' + m['content'] -}}"
    "{%- elif m['role'] == 'assistant' -%}{{- '<｜Assistant｜>' + m['content'] + eos_token -}}{%- endif -%}{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<｜Assistant｜>' + ('<think>' if enable_thinking else '</think>') -}}{%- endif -%}"
)


def test_tool_requests_are_refused_clearly_with_the_legacy_template(tmp_path):
    legacy = tmp_path / "legacy.jinja"
    legacy.write_text(LEGACY_TEMPLATE, encoding="utf-8")
    srv = started(chat_template_file=str(legacy))
    for endpoint in ("/chat/completions", "/apply-template"):
        for extra in TOOL_REQUESTS:
            body = {"messages": MSGS, "max_tokens": 2}
            body.update(extra)
            res = srv.make_request("POST", endpoint, data=body)
            assert res.status_code == 400, (endpoint, list(extra), res.status_code, res.body)
            msg = res.body["error"]["message"]
            assert "tool calling is not supported by this model yet" in msg, msg
            assert "tools" in msg and "tool_choice" in msg
            assert res.body["error"]["type"] == "invalid_request_error"
    # and the server is still healthy after the refusals
    assert srv.make_request("GET", "/health").status_code == 200


def test_dsml_tool_requests_reach_the_template_and_forced_calls_are_refused():
    # the tiny GGUF carries the converter's template = the DSML one (models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja); its tool prompt alone is ~700 tokens
    srv = started(n_ctx=1536, n_batch=512)
    for endpoint in ("/chat/completions", "/apply-template"):
        for extra in TOOL_REQUESTS:
            body = {"messages": MSGS, "max_tokens": 2}
            body.update(extra)
            res = srv.make_request("POST", endpoint, data=body)
            forced = extra.get("tool_choice") not in (None, "auto", "none")
            if forced:
                assert res.status_code == 400, (endpoint, list(extra), res.status_code, res.body)
                assert "tool_choice" in res.body["error"]["message"] and res.body["error"]["type"] == "invalid_request_error"
            else:
                assert res.status_code == 200, (endpoint, list(extra), res.status_code, res.body)
    # the rendered prompt is the DSML one: tool schemas in the system prompt, the assistant's earlier call as DSML, the result as <tool_result>
    body = {"messages": MSGS + [{"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 3}"}}]},
                                 {"role": "tool", "tool_call_id": "1", "content": "sunny"}], "tools": [TOOL]}
    res = srv.make_request("POST", "/apply-template", data=body)
    assert res.status_code == 200, res.body
    p = res.body["prompt"]
    assert p.startswith("<｜begin▁of▁sentence｜>S\n\n## Tools\n"), p[:80]
    assert '{"name": "get_weather", "description": "weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}' in p
    assert '<｜DSML｜parameter name="city" string="true">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name="days" string="false">3</｜DSML｜parameter>' in p
    assert p.endswith("<tool_result>sunny</tool_result>" + CHAT), p[-120:]
    assert srv.make_request("GET", "/health").status_code == 200


def test_server_default_kwargs_are_respected():
    # --chat-template-kwargs '{"enable_thinking": true}' is the server-wide default and must win over the "server default false" fallback; a request still overrides it.
    # ServerProcess cannot add CLI arguments, so this one starts the binary itself (stopped through its handle).
    import json as _json
    import subprocess
    import time
    import requests

    binary = os.environ.get("LLAMA_SERVER_BIN_PATH")
    assert binary and Path(binary).exists(), "LLAMA_SERVER_BIN_PATH must point at llama-server"
    port = free_port()
    proc = subprocess.Popen([binary, "--host", "127.0.0.1", "--port", str(port), "--model", TINY, "-ngl", "0", "-c", "256", "-b", "64", "--parallel", "1", "--jinja",
                             "--seed", "1", "--chat-template-kwargs", _json.dumps({"enable_thinking": True})], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        base = f"http://127.0.0.1:{port}"
        t0 = time.time()
        while True:
            try:
                if requests.get(base + "/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            assert proc.poll() is None, "server exited"
            assert time.time() - t0 < 120, "server did not start"
            time.sleep(0.5)
        r = requests.post(base + "/apply-template", json={"messages": MSGS}, timeout=30)
        assert r.status_code == 200 and r.json()["prompt"].endswith(THINK), r.text
        r = requests.post(base + "/apply-template", json={"messages": MSGS, "chat_template_kwargs": {"enable_thinking": False}}, timeout=30)
        assert r.status_code == 200 and r.json()["prompt"].endswith(CHAT), r.text
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()


# ---------------------------------------------------------------------------------------------------------------------
# Prefix reuse (Task 14). The V4 memory rolls back only by its rollback capacity R (64), so the server resumes a request from
#   (a) the live state when the divergence is within R of what the memory holds, else
#   (b) the newest state checkpoint at or before the divergence (taken every LLAMA_DSV4_CKPT_STRIDE tokens of a prompt), else
#   (c) a full reprocess.
# Every case below must give TOKENS IDENTICAL to a cold run of the same prompt (cache_prompt false on the same server = a cleared memory),
# and the number of prompt tokens actually evaluated (timings.prompt_n) must drop to what the divergence leaves.
# ---------------------------------------------------------------------------------------------------------------------
import random


def toks(n, seed):
    r = random.Random(seed)
    return [r.randrange(10, 90) for _ in range(n)]


def complete(srv, prompt, cache=True, n_predict=12):
    res = srv.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": cache,
                                                        "return_tokens": True, "seed": 1})
    assert res.status_code == 200, res.body
    return res.body["tokens"], res.body["timings"]["prompt_n"], res.body["tokens_cached"]


def reuse_server(monkeypatch, reuse=True):
    monkeypatch.setenv("LLAMA_DSV4_CKPT_STRIDE", "64")
    if not reuse:
        monkeypatch.setenv("LLAMA_DSV4_PREFIX_REUSE", "0")
    return started(n_ctx=1024, n_batch=64, n_predict=12)


def check_followup(srv, first, second, max_processed):
    complete(srv, first)
    got, processed, _ = complete(srv, second)
    want, cold_processed, _ = complete(srv, second, cache=False)
    assert got == want, "warm tokens differ from the cold run"
    assert cold_processed == len(second)
    assert processed <= max_processed, f"processed {processed} prompt tokens, expected at most {max_processed} (cold {cold_processed})"
    return processed


@pytest.mark.parametrize("fork", [200, 201, 203, 130, 256])
def test_prefix_reuse_beyond_rollback_restores_a_checkpoint(monkeypatch, fork):
    # request 1 runs 150 tokens past the shared prefix: far beyond R = 64, so only a checkpoint (every 64 tokens) can bring the memory back to `fork`
    srv = reuse_server(monkeypatch)
    base = toks(fork, 1)
    first = base + toks(150, 2)
    second = base + toks(150, 3)
    processed = check_followup(srv, first, second, max_processed=(len(second) - (fork // 64) * 64) + 1)
    assert processed < len(second) - 100, "the checkpoint did not save any work"


def test_prefix_reuse_live_state_within_rollback(monkeypatch):
    # a chat-like continuation: the divergence is a few tokens before the end of what the memory holds -> no checkpoint needed, only the suffix is evaluated
    srv = reuse_server(monkeypatch)
    base = toks(300, 4)
    first = base + toks(20, 5)
    second = base + toks(30, 6)
    assert check_followup(srv, first, second, max_processed=40) <= 40


def test_prefix_reuse_divergence_early_falls_back_cleanly(monkeypatch):
    srv = reuse_server(monkeypatch)
    base = toks(40, 7)                      # below the first checkpoint (>= 64 tokens)
    first = base + toks(260, 8)
    second = base + toks(260, 9)
    assert check_followup(srv, first, second, max_processed=len(second)) == len(second)   # a full, clean reprocess


def test_prefix_reuse_two_prompts_alternating_do_not_contaminate(monkeypatch):
    srv = reuse_server(monkeypatch)
    pa = toks(300, 10) + toks(60, 11)
    pb = toks(300, 12) + toks(60, 13)
    cold_a, _, _ = complete(srv, pa, cache=False)
    cold_b, _, _ = complete(srv, pb, cache=False)
    for p, want in ((pa, cold_a), (pb, cold_b), (pa, cold_a), (pb, cold_b), (pa, cold_a)):
        got, _, _ = complete(srv, p)
        assert got == want


def test_prefix_reuse_same_prompt_twice_reuses_all_but_the_tail(monkeypatch):
    srv = reuse_server(monkeypatch)
    p = toks(300, 14)
    complete(srv, p)
    got, processed, _ = complete(srv, p)
    want, _, _ = complete(srv, p, cache=False)
    assert got == want
    assert processed <= 70


def test_prefix_reuse_kill_switch_is_the_old_behaviour(monkeypatch):
    # RED half: with LLAMA_DSV4_PREFIX_REUSE=0 the beyond-R divergence reprocesses everything (and still answers correctly)
    srv = reuse_server(monkeypatch, reuse=False)
    base = toks(200, 1)
    first = base + toks(150, 2)
    second = base + toks(150, 3)
    complete(srv, first)
    got, processed, _ = complete(srv, second)
    want, _, _ = complete(srv, second, cache=False)
    assert got == want
    assert processed == len(second)


def test_prefix_reuse_stale_checkpoints_of_an_unrelated_prompt_are_dropped(monkeypatch):
    # RED on the cluster (Task 14): after a long unrelated prompt A, request B (new timeline, n_past 0) kept A's checkpoints; the stale last one suppressed B's own
    # periodic checkpoints and request C (sharing B's first 200 tokens) then tried to restore A's checkpoint at 191: refused by the lineage check -> full reprocess
    srv = reuse_server(monkeypatch)
    a = toks(420, 21)
    complete(srv, a)
    base = toks(200, 22)
    first = base + toks(150, 23)
    second = base + toks(150, 24)
    processed = check_followup(srv, first, second, max_processed=(len(second) - 192) + 1)
    assert processed < len(second) - 100
