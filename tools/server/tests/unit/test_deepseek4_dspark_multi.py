#!/usr/bin/env python
"""DSpark with several slots on one deepseek4 server (branch feat/dsv4-dspark-ga).

The target's hidden-row ring is keyed by (sequence, position) and every slot owns a draft state, so ONE server drafts while a single slot generates and decodes plain
batched rows while several do (the slot loop's dsv4_spec_off gate). Opt-in with LLAMA_DSV4_DSPARK_MULTI=1; without it DSpark is dropped for --parallel > 1.

  * exactness: at temperature 0 every output equals the plain greedy run of the same model, solo and overlapping, single process and TP loopback;
  * the drafts were really verified (draft_n > 0) in the solo phase;
  * per-sequence rows: a request on a slot whose positions coincide with another sequence's gets the same drafts/acceptance as on a one-slot server.

Environment: DSV4_TINY_MTP_GGUF (dsv4-tiny-mtp-f32.gguf: main model + DSpark stages), LLAMA_SERVER_BIN_PATH, DSV4_TINY_GGUF (for the helpers' import guard).
"""
import os
import re
import sys
import threading
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(path))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_deepseek4_multiseq import Group, complete, concurrent  # noqa: E402,F401

STAGES = os.environ.get("DSV4_TINY_MTP_GGUF", "")
pytestmark = pytest.mark.skipif(not STAGES or not Path(STAGES).exists() or not os.environ.get("DSV4_TINY_GGUF"),
                                reason="DSV4_TINY_MTP_GGUF / DSV4_TINY_GGUF not set")

PLAIN = os.environ.get("DSV4_TINY_GGUF", "")
# production layout: the main GGUF without stages + the stage-only draft GGUF on rank 0 (--model-draft); the stage-only file is the sibling of the mtp fixture
STAGE_ONLY = str(Path(STAGES).with_name("dsv4-tiny-stages-f32.gguf")) if STAGES else ""
SPEC = ["--spec-type", "dspark", "--draft-max", "5", "--draft-min", "1", "--model-draft", STAGE_ONLY, "-ngld", "0"]
REPEAT = [11, 12, 13, 14, 15, 16, 17, 18] * 4          # the tiny model repeats itself, so drafts are accepted


@pytest.fixture(scope="module", autouse=True)
def do_something():
    yield


def timings(g, prompt, n_predict):
    res = g.server.make_request("POST", "/completion", data={"prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "cache_prompt": False,
                                                           "return_tokens": True, "seed": 1, "ignore_eos": True}, timeout=600)
    assert res.status_code == 200, res.body
    return res.body["tokens"], res.body.get("timings", {})


def plain_reference(prompts, n):
    g = Group([], {}, tp=False, model=PLAIN)
    g.start()
    try:
        return [complete(g, p, n) for p in prompts]
    finally:
        g.stop()


def test_dspark_is_off_without_the_flag():
    g = Group(["--parallel", "2", *SPEC], {}, tp=False, model=PLAIN)
    g.start()
    try:
        assert "DSpark speculative decoding is disabled: --parallel 2" in g.text(), g.text()[-3000:]
    finally:
        g.stop()


@pytest.mark.parametrize("tp", [False, True], ids=["single-process", "tp-loopback"])
def test_multi_slot_dspark_equals_plain_greedy(tp):
    pa, pb = REPEAT, [21, 22, 23, 24] * 8
    ref = plain_reference([pa, pb], 120)
    env = {"LLAMA_DSV4_DSPARK_MULTI": "1"}
    if tp:
        env["LLAMA_TP_PARALLEL"] = "1"
    g = Group(["--parallel", "2", *SPEC], env, tp=tp, model=PLAIN)
    g.start()
    try:
        log = g.text()
        assert "LLAMA_DSV4_DSPARK_MULTI=1" in log and "DSpark speculative decoding is disabled" not in log, log[-3000:]
        ta, tma = timings(g, pa, 120)
        tb, tmb = timings(g, pb, 120)
        assert ta == ref[0] and tb == ref[1], "solo DSpark on a 2-slot server differs from plain greedy"
        assert tma.get("draft_n", 0) + tmb.get("draft_n", 0) > 0, "no drafts in the solo phase: DSpark did not run"
        (ca, _), (cb, _) = concurrent(g, [(pa, 120, 0.0), (pb, 120, 0.0)])
        assert ca == ref[0] and cb == ref[1], "overlapping requests under DSpark-multi differ from plain greedy"
    finally:
        g.stop()


DBG = re.compile(r"dspark-dbg P=(\d+) anchor=(\d+) known_lo=\d+ drafts (.*)")


def draft_lines(text):
    """{(P, anchor): drafts} of every DSpark debug line; the drafts string carries the token ids and the confidences"""
    return {(int(m.group(1)), int(m.group(2))): m.group(3).strip() for m in DBG.finditer(text)}


def test_hidden_rows_are_per_sequence():
    # Two slots generate at the SAME positions with drafting kept on for both (LLAMA_DSV4_SPEC_MAX_ACTIVE=2, adaptive gate off so every step drafts). A position-only
    # hidden ring would feed each draft the other sequence's rows; per-sequence rings give every step the draft (ids and confidences) it has alone on a one-slot server.
    # The tiny random model's drafts are never accepted, so the draft content itself (LLAMA_DSPARK_DEBUG) is the observable.
    pa, pb = REPEAT, [21, 22, 23, 24] * 8
    n = 60
    env = {"LLAMA_DSPARK_DEBUG": "1", "LLAMA_DSPARK_ADAPT": "0"}
    solo = {}
    for k, p in (("a", pa), ("b", pb)):
        single = Group(["--parallel", "1", *SPEC], env, tp=False, model=PLAIN)
        single.start()
        try:
            timings(single, p, n)
            solo[k] = draft_lines(single.text())
        finally:
            single.stop()
    assert solo["a"] and solo["b"], "no DSpark debug lines: the drafter did not run"
    g = Group(["--parallel", "2", *SPEC], {**env, "LLAMA_DSV4_DSPARK_MULTI": "1", "LLAMA_DSV4_SPEC_MAX_ACTIVE": "2"}, tp=False, model=PLAIN)
    g.start()
    try:
        out = {}
        th = [threading.Thread(target=lambda k=k, p=p: out.__setitem__(k, timings(g, p, n))) for k, p in (("a", pa), ("b", pb))]
        for t in th:
            t.start()
        for t in th:
            t.join()
        both = draft_lines(g.text())
    finally:
        g.stop()
    # every step of the concurrent run that also happened solo (same position and anchor) has the same draft; many steps overlap
    merged = {**solo["a"], **solo["b"]}
    common = [k for k in both if k in merged]
    assert len(common) >= 10, (len(common), len(both))
    wrong = [k for k in common if both[k] != merged[k]]
    assert not wrong, f"{len(wrong)} of {len(common)} drafts differ from the solo run, e.g. {wrong[:3]}"
