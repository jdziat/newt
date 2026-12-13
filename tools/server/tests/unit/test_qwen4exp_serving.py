#!/usr/bin/env python
"""qwen4exp (Qwen4-35B-A3B) serving, end to end through llama-server and llama-cli (work package W9).

Single-process CPU servers on the tiny Qwen4-geometry GGUF of tests/qwen4exp/make_fixtures.py DIR --geometry qwen4 --budget 8 (the Qwen4 chat template
and a small BPE are embedded; QSA keeps 8 blocks, so the indexer selects sparsely from position 11 on and its state matters from the first long
prompt). The weights are random: what is checked is the serving machinery, never the words.

  * chat template and thinking: the default request renders an OPEN <think> and the parser follows it (reasoning_content, not content);
    enable_thinking false (request, --chat-template-kwargs, --reasoning-budget 0), reasoning_effort, and the same through llama-cli;
  * tool calls: tool_choice "required" with thinking off makes the grammar write a valid Qwen3-Coder XML call from the random model; the call comes
    back typed by the tool schema, equal in one response and in a stream; a tool-result turn renders in the tool role;
  * prompt cache: a request that shares a prefix with an earlier one restores the recurrent (GDN + PLE) checkpoint and reuses the attention cells
    (QSA indexer keys ride in them); the output equals a cold run, and the prefix really is reused (timings.cache_n);
  * several slots: concurrent chat requests each equal their solo output; a prompt cache swap (A, B, A) restores a whole slot state;
  * long context: a prompt near the window gives the same first logprobs under different ubatch sizes; a prompt past the window is a 400 and the
    server keeps serving.

Environment: QWEN4EXP_TINY_GGUF (qwen4exp-tiny-f32.gguf of the --geometry qwen4 --budget 8 fixtures), LLAMA_SERVER_BIN_PATH, LLAMA_CLI_BIN_PATH
(default: next to the server). QWEN4EXP_REAL_GGUF + QWEN4EXP_REAL_NGL (optional): the same chat, tool-call and cache tests on the real Q8_0 weights.
Skipped without them.
"""
import json
import os
import random
import re
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

TINY = os.environ.get("QWEN4EXP_TINY_GGUF", "")
pytestmark = pytest.mark.skipif(not TINY or not Path(TINY).exists(), reason="QWEN4EXP_TINY_GGUF (tiny Qwen4-geometry qwen4exp GGUF) not set")


@pytest.fixture(scope="module", autouse=True)
def do_something():
    # overrides conftest.py's preload of the stock test models (servers on :8080, downloads): nothing here needs them
    yield


def _server_bin() -> str:
    return os.environ.get("LLAMA_SERVER_BIN_PATH", "../../../build/bin/llama-server")


def _cli_bin() -> str:
    return os.environ.get("LLAMA_CLI_BIN_PATH", os.path.join(os.path.dirname(_server_bin()), "llama-cli"))


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """a single-process server on `model`; exact = f32 KV and no flash attention, so a cold run and a resumed run agree to float32 rounding"""

    def __init__(self, extra, model=None, n_ctx=4096, batch=64, exact=True, threads=4, ngl=0):
        self.model = model or TINY
        self.port = _free_port()
        self.log_path = tempfile.NamedTemporaryFile(prefix="q4x-serve-", suffix=".log", delete=False).name
        self.cmd = [_server_bin(), "--host", "127.0.0.1", "--port", str(self.port), "-m", self.model, "--jinja", "-c", str(n_ctx), "-b", str(batch),
                    "-ub", str(batch), "--no-webui", "--temp", "0", "--seed", "1", "-ngl", str(ngl), "-t", str(threads), "--no-warmup", "--metrics",
                    *(["-ctk", "f32", "-ctv", "f32", "-fa", "off"] if exact else []), *extra]

    def __enter__(self):
        if not os.path.exists(self.cmd[0]):
            pytest.skip(f"{self.cmd[0]} not built")
        self.log = open(self.log_path, "w")
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, env={**os.environ, "LLAMA_CACHE": "tmp"})
        t0 = time.time()
        while time.time() - t0 < 600:
            try:
                if self.get("/health")[0] == 200:
                    return self
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"server died ({self.proc.returncode}):\n{self.text()[-4000:]}")
            time.sleep(0.3)
        raise TimeoutError(self.text()[-4000:])

    def __exit__(self, *a):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()

    def text(self) -> str:
        self.log.flush()
        with open(self.log_path, errors="replace") as f:
            return f.read()

    def get(self, path):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=60) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def post(self, path, body, timeout=900):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status, json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            raw = e.read().decode()
            try:
                return e.code, json.loads(raw or "{}")
            except ValueError:
                return e.code, {"raw": raw}

    def stream(self, path, body, timeout=900):
        """the data events of an SSE response, parsed"""
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data=json.dumps({**body, "stream": True}).encode(),
                                     headers={"Content-Type": "application/json"})
        out = []
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for line in r:
                line = line.decode().strip()
                if line.startswith("data:") and line != "data: [DONE]":
                    out.append(json.loads(line[5:]))
        return out

    # ---- helpers
    def chat(self, messages, **kw):
        st, body = self.post("/v1/chat/completions", {"messages": messages, "temperature": 0, "seed": 1, **kw})
        assert st == 200, body
        return body

    def completion(self, prompt, n_predict, **kw):
        st, body = self.post("/completion", {"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "return_tokens": True, "seed": 1,
                                             "ignore_eos": True, **kw})
        assert st == 200, body
        return body


def toks(n, seed):
    r = random.Random(seed)
    return [r.randrange(10, 500) for _ in range(n)]


USER = [{"role": "user", "content": "abc"}]
WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "weather", "parameters": {
    "type": "object", "properties": {"days": {"type": "integer"}, "hourly": {"type": "boolean"}, "ratio": {"type": "number"},
                                     "levels": {"type": "array", "items": {"type": "integer"}}},
    "required": ["days", "hourly", "ratio", "levels"]}}}


# ---------------------------------------------------------------------------------------------------------------------------------------
# chat template and thinking
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_default_request_renders_an_open_think_block_and_the_parser_follows():
    """the Qwen4 template writes '<think>' (open); the server's default used to be thinking OFF because the support probe saw equal prompts, so the
    reasoning of the open block came back as the reply (content) with reasoning_content empty"""
    with Server(["-np", "1"]) as s:
        assert "chat template, thinking = 1" in s.text()
        st, ap = s.post("/apply-template", {"messages": USER})
        assert st == 200 and ap["prompt"].endswith("<|im_start|>assistant\n<think>"), ap
        assert ap["prompt"].startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n")
        msg = s.chat(USER, max_tokens=8)["choices"][0]["message"]
        assert msg["content"] == "" and msg["reasoning_content"], msg          # the random model never closes the block: all of it is reasoning
        st, ap = s.post("/apply-template", {"messages": USER, "chat_template_kwargs": {"enable_thinking": False}})
        assert ap["prompt"].endswith("<|im_start|>assistant\n<think></think>") and "Reasoning effort is set to off." in ap["prompt"]
        msg = s.chat(USER, max_tokens=8, chat_template_kwargs={"enable_thinking": False})["choices"][0]["message"]
        assert msg["content"] and not msg.get("reasoning_content"), msg
        st, ap = s.post("/apply-template", {"messages": USER, "chat_template_kwargs": {"reasoning_effort": "low"}})
        assert "Reasoning effort is set to low." in ap["prompt"] and ap["prompt"].endswith("<think>"), ap
        msg = s.chat(USER, max_tokens=8, chat_template_kwargs={"reasoning_effort": "low"})["choices"][0]["message"]
        assert msg["reasoning_content"] and msg["content"] == "", msg


def test_reasoning_budget_zero_turns_thinking_off_for_every_request():
    with Server(["-np", "1", "--reasoning-budget", "0"]) as s:
        assert "chat template, thinking = 0" in s.text()
        st, ap = s.post("/apply-template", {"messages": USER})
        assert ap["prompt"].endswith("<|im_start|>assistant\n<think></think>"), ap
        msg = s.chat(USER, max_tokens=8)["choices"][0]["message"]
        assert msg["content"] and not msg.get("reasoning_content"), msg
        # a request can still switch it on
        msg = s.chat(USER, max_tokens=8, chat_template_kwargs={"enable_thinking": True})["choices"][0]["message"]
        assert msg["reasoning_content"] and msg["content"] == "", msg


def test_chat_template_kwargs_on_the_command_line():
    with Server(["-np", "1", "--chat-template-kwargs", '{"enable_thinking":false}']) as s:
        st, ap = s.post("/apply-template", {"messages": USER})
        assert ap["prompt"].endswith("<think></think>"), ap
        msg = s.chat(USER, max_tokens=8)["choices"][0]["message"]
        assert msg["content"] and not msg.get("reasoning_content"), msg


def _cli(extra, prompt):
    r = subprocess.run([_cli_bin(), "-m", TINY, "--jinja", "-st", "-p", prompt, "-n", "6", "--temp", "0", "-ngl", "0", "-t", "4", *extra],
                       capture_output=True, stdin=subprocess.DEVNULL, timeout=600)
    assert r.returncode == 0, r.stderr.decode(errors="replace")[-2000:]
    return r.stdout.decode(errors="replace")


@pytest.mark.skipif(not os.path.exists(_cli_bin()), reason="llama-cli not built")
def test_cli_honours_enable_thinking_false_from_chat_template_kwargs():
    """llama-cli used to drop --chat-template-kwargs: '{"enable_thinking":false}' still opened a thinking block. The model is random: pick a prompt
    whose default reply prints (some random token runs are all control bytes) and compare the other settings on it"""
    prompt = next((p for p in ("hi", "hello", "the dog", "a tiny model", "see the dog run") if "[Start thinking]" in _cli([], p)), None)
    assert prompt, "no prompt gave visible reasoning text under the default (thinking on)"
    assert "[Start thinking]" not in _cli(["--chat-template-kwargs", '{"enable_thinking":false}'], prompt)
    assert "[Start thinking]" not in _cli(["--chat-template-kwargs", '{"reasoning_effort":"off"}'], prompt)
    assert "[Start thinking]" not in _cli(["--reasoning-budget", "0"], prompt)
    assert "[Start thinking]" in _cli(["--reasoning-budget", "0", "--chat-template-kwargs", '{"enable_thinking":true}'], prompt)


# ---------------------------------------------------------------------------------------------------------------------------------------
# tool calls
# ---------------------------------------------------------------------------------------------------------------------------------------
def _tool_call_body(**kw):
    return {"messages": [{"role": "user", "content": "weather in Paris for 3 days"}], "tools": [WEATHER], "tool_choice": "required", "max_tokens": 700,
            "chat_template_kwargs": {"enable_thinking": False}, **kw}


def test_required_tool_call_is_typed_by_the_schema_and_equal_streamed_and_whole():
    with Server(["-np", "1"]) as s:
        whole = s.chat(**_tool_call_body())["choices"][0]
        assert whole["finish_reason"] == "tool_calls", whole
        calls = whole["message"]["tool_calls"]
        assert len(calls) == 1 and calls[0]["function"]["name"] == "get_weather", calls
        args = json.loads(calls[0]["function"]["arguments"])
        # the grammar writes every parameter as valid JSON text; the parser must hand each back as the type the schema declares
        assert set(args) == {"days", "hourly", "ratio", "levels"}, args
        assert isinstance(args["days"], int) and not isinstance(args["days"], bool), args
        assert isinstance(args["hourly"], bool) and isinstance(args["ratio"], (int, float)) and not isinstance(args["ratio"], bool), args
        assert isinstance(args["levels"], list) and all(isinstance(v, int) for v in args["levels"]), args
        # the same request streamed: the deltas merge to the same call
        events = s.stream("/v1/chat/completions", {"messages": _tool_call_body()["messages"], "tools": [WEATHER], "tool_choice": "required",
                                                    "max_tokens": 700, "temperature": 0, "seed": 1, "chat_template_kwargs": {"enable_thinking": False}})
        name, arguments, finish = "", "", None
        for ev in events:
            for ch in ev.get("choices", []):
                for tc in ch.get("delta", {}).get("tool_calls", []) or []:
                    name += tc.get("function", {}).get("name", "") or ""
                    arguments += tc.get("function", {}).get("arguments", "") or ""
                finish = ch.get("finish_reason") or finish
        assert finish == "tool_calls" and name == "get_weather", (name, finish)
        assert json.loads(arguments) == args, (arguments, args)


def test_tool_result_turn_uses_the_tool_role():
    with Server(["-np", "1"]) as s:
        msgs = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 3})}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "{\"temp\": 21}"}]
        st, ap = s.post("/apply-template", {"messages": msgs, "tools": [WEATHER]})
        assert st == 200, ap
        p = ap["prompt"]
        assert "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><|im_end|>" in p, p
        assert "<|im_start|>tool\n{\"temp\": 21}\n<|im_end|>\n<|im_start|>assistant\n<think>" in p, p
        assert "<tool_response>" not in p
        out = s.chat(msgs, tools=[WEATHER], max_tokens=6)
        assert out["choices"][0]["finish_reason"] in ("length", "stop")


# ---------------------------------------------------------------------------------------------------------------------------------------
# the prompt cache: GDN + PLE state checkpoints, attention cells with the QSA indexer keys
# ---------------------------------------------------------------------------------------------------------------------------------------
def _same(a, b):
    return a["tokens"] == b["tokens"]


def _first_logprobs(body):
    return [c["top_logprobs"][0]["logprob"] for c in body["completion_probabilities"]] if "completion_probabilities" in body else None


def test_prefix_reuse_equals_a_cold_run_and_really_reuses():
    base, ext = toks(700, 7), None
    ext = base + toks(120, 9)
    div = base[:650] + toks(150, 11)          # diverges after the checkpoint (taken 64 tokens before the end of base): restored, 14 tokens re-run
    early = base[:300] + toks(250, 12)        # diverges before every checkpoint: nothing to restore, a full re-run that must still equal the cold run
    with Server(["-np", "1"]) as s:
        cold_ext = s.completion(ext, 20, cache_prompt=False)
        cold_div = s.completion(div, 20, cache_prompt=False)
        cold_early = s.completion(early, 20, cache_prompt=False)
        cold_base = s.completion(base, 20, cache_prompt=False)
        # (1) the same prompt again, (2) the prompt extended, (3) a prompt that diverges inside the cached one, (4) the cached prompt again
        s.completion(base, 4, cache_prompt=True)
        again = s.completion(base, 20, cache_prompt=True)
        assert _same(again, cold_base), "same prompt twice"
        assert again["timings"]["cache_n"] > 0, "same prompt twice reused nothing: " + str(again["timings"])
        warm_ext = s.completion(ext, 20, cache_prompt=True)
        assert _same(warm_ext, cold_ext), "extended prompt"
        assert warm_ext["timings"]["cache_n"] > 0, "extension reused nothing: " + str(warm_ext["timings"])
        warm_div = s.completion(div, 20, cache_prompt=True)
        assert _same(warm_div, cold_div), "diverging prompt"
        assert warm_div["timings"]["cache_n"] > 0, "divergence reused nothing: " + str(warm_div["timings"])
        s.completion(base, 4, cache_prompt=True)
        warm_early = s.completion(early, 20, cache_prompt=True)
        assert _same(warm_early, cold_early), "divergence before every checkpoint"
        back = s.completion(base, 20, cache_prompt=True)
        assert _same(back, cold_base), "back to the first prompt"
        log = s.text()
        assert "restored context checkpoint" in log


def test_prefix_reuse_logits_match_a_cold_run_within_tolerance():
    """not only the greedy tokens: the logprobs of the first generated token agree to float32 rounding (batching differs between the runs)"""
    base = toks(600, 3)
    ext = base + toks(90, 4)
    with Server(["-np", "1"]) as s:
        cold = s.completion(ext, 3, cache_prompt=False, n_probs=3)
        s.completion(base, 2, cache_prompt=True)
        warm = s.completion(ext, 3, cache_prompt=True, n_probs=3)
        assert warm["timings"]["cache_n"] > 0
        a, b = cold["completion_probabilities"][0]["top_logprobs"], warm["completion_probabilities"][0]["top_logprobs"]
        assert [t["id"] for t in a] == [t["id"] for t in b]
        assert max(abs(x["logprob"] - y["logprob"]) for x, y in zip(a, b)) < 2e-3, (a, b)


def test_whole_slot_swap_through_the_prompt_cache():
    """A, B, A on one slot: B evicts A's state into the host prompt cache and A's request restores the whole state (attention cells with token ids and QSA
    keys, recurrent rows), not a checkpoint"""
    a, b = toks(500, 21), toks(450, 22)
    with Server(["-np", "1"]) as s:
        cold_a = s.completion(a + toks(30, 23), 16, cache_prompt=False)
        s.completion(a, 4, cache_prompt=True)
        s.completion(b, 4, cache_prompt=True)
        warm_a = s.completion(a + toks(30, 23), 16, cache_prompt=True)
        assert _same(warm_a, cold_a)


# ---------------------------------------------------------------------------------------------------------------------------------------
# several slots
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_concurrent_chat_requests_on_four_slots_equal_their_solo_outputs():
    prompts = [[{"role": "user", "content": " ".join(f"w{j}" for j in toks(n, n))}] for n in (60, 9, 150, 33)]
    with Server(["-np", "4"], n_ctx=8192) as s:
        solo = [s.chat(p, max_tokens=24, chat_template_kwargs={"enable_thinking": False})["choices"][0]["message"]["content"] for p in prompts]
        out = [None] * 4

        errors = []

        def run(i):
            try:
                out[i] = s.chat(prompts[i], max_tokens=24, chat_template_kwargs={"enable_thinking": False})["choices"][0]["message"]["content"]
            except Exception as e:  # reported by the main thread
                errors.append(repr(e))

        threads = [threading.Thread(target=run, args=(i,)) for i in range(4)]
        [t.start() for t in threads]
        [t.join() for t in threads]
        assert not errors, errors
        assert out == solo


def test_prefix_reuse_with_four_slots_picks_the_slot_holding_the_prefix():
    base = toks(500, 31)
    other = [toks(300, 40 + i) for i in range(3)]
    with Server(["-np", "4"], n_ctx=8192) as s:
        cold = s.completion(base + toks(40, 32), 16, cache_prompt=False)
        s.completion(base, 4, cache_prompt=True)
        for o in other:
            s.completion(o, 4, cache_prompt=True)
        warm = s.completion(base + toks(40, 32), 16, cache_prompt=True)
        assert _same(warm, cold)
        assert warm["timings"]["cache_n"] > 0, warm["timings"]


# ---------------------------------------------------------------------------------------------------------------------------------------
# long context
# ---------------------------------------------------------------------------------------------------------------------------------------
def test_long_prompt_is_chunk_size_invariant_and_overlong_is_a_clean_400():
    prompt = toks(3600, 5)
    res = []
    for batch in (64, 512):
        with Server(["-np", "1"], n_ctx=4096, batch=batch) as s:
            r = s.completion(prompt, 6, cache_prompt=False, n_probs=2)
            res.append(r)
            if batch == 64:
                st, body = s.post("/completion", {"prompt": toks(4200, 6), "n_predict": 4, "cache_prompt": False})
                assert st == 400 and "context" in json.dumps(body).lower(), (st, body)
                assert s.completion(toks(20, 1), 3)["tokens"], "the server stopped serving after the overlong prompt"
    a, b = res[0]["completion_probabilities"][0]["top_logprobs"], res[1]["completion_probabilities"][0]["top_logprobs"]
    assert [t["id"] for t in a] == [t["id"] for t in b]
    assert max(abs(x["logprob"] - y["logprob"]) for x, y in zip(a, b)) < 5e-3, (a, b)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the real Qwen4-35B-A3B weights (QWEN4EXP_REAL_GGUF = the text-only Q8_0 GGUF; QWEN4EXP_REAL_NGL = layers on the GPU, default 0 = CPU)
# ---------------------------------------------------------------------------------------------------------------------------------------
REAL = os.environ.get("QWEN4EXP_REAL_GGUF", "")
real = pytest.mark.skipif(not REAL or not Path(REAL).exists(), reason="QWEN4EXP_REAL_GGUF (real Qwen4 text GGUF) not set")


def _real_server(extra=(), **kw):
    return Server(["-np", "1", *extra], model=REAL, n_ctx=kw.pop("n_ctx", 3072), batch=kw.pop("batch", 128), threads=int(os.environ.get("QWEN4EXP_REAL_THREADS", "16")),
                  ngl=int(os.environ.get("QWEN4EXP_REAL_NGL", "0")), **kw)


@real
def test_real_weights_thinking_on_and_off():
    with _real_server() as s:
        q = [{"role": "user", "content": "What is 17 times 23? Think briefly and end with the number."}]
        on = s.chat(q, max_tokens=700)["choices"][0]
        assert on["message"].get("reasoning_content"), on          # the open <think> block: the reasoning is not the reply
        assert "391" in on["message"]["content"], on
        off = s.chat(q, max_tokens=300, chat_template_kwargs={"enable_thinking": False})["choices"][0]
        assert not off["message"].get("reasoning_content") and "391" in off["message"]["content"], off


@real
def test_real_weights_tool_calls_typed_whole_and_streamed():
    zip_tool = {"type": "function", "function": {"name": "lookup_zip", "description": "Look up a French postal code (keep it as text)", "parameters": {
        "type": "object", "properties": {"zip": {"type": "string", "description": "the postal code as text"}}, "required": ["zip"]}}}
    weather = {"type": "function", "function": {"name": "get_weather", "description": "Weather forecast", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city", "days"]}}}
    with _real_server() as s:
        for tools, ask, check in (
                ([weather], "What is the weather in Paris for the next 3 days? Use the tool.", lambda a: a["city"].lower() == "paris" and a["days"] == 3 and isinstance(a["days"], int)),
                ([zip_tool], "Look up the postal code 75001 with the tool.", lambda a: a["zip"] == "75001" and isinstance(a["zip"], str))):
            body = {"messages": [{"role": "user", "content": ask}], "tools": tools, "max_tokens": 500, "temperature": 0, "seed": 1,
                    "chat_template_kwargs": {"enable_thinking": False}}
            whole = s.chat(**body)["choices"][0]
            calls = whole["message"].get("tool_calls") or []
            assert whole["finish_reason"] == "tool_calls" and len(calls) == 1, whole
            args = json.loads(calls[0]["function"]["arguments"])
            assert check(args), args
            name, arguments = "", ""
            for ev in s.stream("/v1/chat/completions", {k: v for k, v in body.items()}):
                for ch in ev.get("choices", []):
                    for tc in ch.get("delta", {}).get("tool_calls", []) or []:
                        name += tc.get("function", {}).get("name", "") or ""
                        arguments += tc.get("function", {}).get("arguments", "") or ""
            assert name == calls[0]["function"]["name"] and json.loads(arguments) == args, (name, arguments, args)
        # the tool result goes back in the tool role and the model answers from it
        msgs = [{"role": "user", "content": "Weather in Paris for 3 days?"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": json.dumps({"city": "Paris", "days": 3})}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "Day 1: 21C sunny. Day 2: 19C rain. Day 3: 22C sunny."}]
        out = s.chat(msgs, tools=[weather], max_tokens=300, chat_template_kwargs={"enable_thinking": False})["choices"][0]
        assert out["finish_reason"] == "stop" and any(w in out["message"]["content"].lower() for w in ("sunny", "rain", "21", "19")), out


@real
def test_real_weights_prefix_reuse_matches_a_cold_run_within_tolerance():
    text = " ".join(["The quick brown fox jumps over the lazy dog while the weather in Paris stays mild."] * 40)
    q1 = [{"role": "user", "content": text + " Summarise in one word."}]
    q2 = q1 + [{"role": "assistant", "content": "Fox."}, {"role": "user", "content": "And now in two words?"}]
    kw = {"max_tokens": 10, "chat_template_kwargs": {"enable_thinking": False}, "logprobs": True, "top_logprobs": 3, "cache_prompt": True}
    with _real_server() as s:
        cold = s.chat(q2, **{**kw, "cache_prompt": False})["choices"][0]
        s.chat(q1, **kw)
        warm_body = s.chat(q2, **kw)
        warm = warm_body["choices"][0]
        assert warm_body["timings"]["cache_n"] > 0, warm_body["timings"]
        assert warm["message"]["content"] == cold["message"]["content"], (warm["message"], cold["message"])
        a, b = cold["logprobs"]["content"][0]["top_logprobs"], warm["logprobs"]["content"][0]["top_logprobs"]
        assert max(abs(x["logprob"] - y["logprob"]) for x, y in zip(a, b)) < 0.05, (a, b)


@pytest.mark.skipif(not os.environ.get("QWEN4EXP_LONG"), reason="QWEN4EXP_LONG=<tokens, > 65536> not set (minutes of CPU prefill)")
def test_prefix_reuse_across_the_2_16_position_boundary():
    """positions past 65536 (QSA block ids, checkpoint positions, the n-gram history) on the tiny model with a 70000-token window: a request that
    extends a 66000-token prompt restores the checkpoint taken near its end and equals the cold run"""
    n = int(os.environ["QWEN4EXP_LONG"])
    base = toks(n, 77)
    ext = base + toks(150, 78)
    with Server(["-np", "1"], n_ctx=n + 512, batch=512) as s:
        cold = s.completion(ext, 8, cache_prompt=False, n_probs=2)
        s.completion(base, 2, cache_prompt=True)
        warm = s.completion(ext, 8, cache_prompt=True, n_probs=2)
        assert warm["timings"]["cache_n"] > 60000, warm["timings"]
        assert warm["tokens"][:3] == cold["tokens"][:3]
        a, b = cold["completion_probabilities"][0]["top_logprobs"], warm["completion_probabilities"][0]["top_logprobs"]
        assert [t["id"] for t in a] == [t["id"] for t in b]
        assert max(abs(x["logprob"] - y["logprob"]) for x, y in zip(a, b)) < 5e-3, (a, b)
