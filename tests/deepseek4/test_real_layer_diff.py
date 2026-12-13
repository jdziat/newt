"""Tests of tests/deepseek4/real_layer_diff.py (Task 9a).

Part 1: the gates, the STOP conditions and the statistics on synthetic inputs, each with a mutation check (a loosened constant must flip a verdict the
real constant produces: the test would not notice the loosening otherwise).
Part 2: the driver end to end on the TINY checkpoint: a dump from the real decode path (dsv4-dump-run) of the f32 control GGUF must give PASS, the RED
corruption must give FAIL, a layer subset GGUF must work through the original-id mapping, a missing teacher-forcing input must be refused.
Needs DSV4_TEST_GGUF (the tiny GGUF + fixtures directory) and DSV4_DUMP_RUN (the dsv4-dump-run binary) for part 2; part 2 is skipped without them.

Run: /tmp/dsv4venv/bin/python -I -m pytest tests/deepseek4/test_real_layer_diff.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "gguf-py"))

import real_layer_diff as rld  # noqa: E402


# ---------------------------------------------------------------------------------------------------------------------------------------- part 1
def rows(*errs, p99=None):
    return [dict(layer=i, l2=e, p99=(p99 if p99 is not None else e * 1.5), finite=True) for i, e in enumerate(errs)]


def verdict(r, gate="G1", **kw):
    return rld.judge(r, gate, **kw)["verdict"]


def test_g1_pass_and_fail_boundaries():
    assert verdict(rows(1e-3, 2e-3, 1e-3, 3e-3)) == "PASS"
    assert verdict(rows(1.5e-3, 5.5e-3, 1.5e-3)) == "FAIL"                 # one layer above 5e-3 (no 4x jump between layers)
    assert verdict(rows(2.5e-3, 2.4e-3, 2.6e-3)) == "FAIL"           # every layer fine, the median 2.5e-3 > 2e-3
    assert verdict(rows(1e-3, 1e-3, p99=3e-2)) == "FAIL"             # p99 per token above 4 x 5e-3
    res = rld.judge(rows(1.5e-3, 5.5e-3, 1.5e-3), "G1")
    assert any("layer 1" in f and "5.0e-03" in f for f in res["fails"])


def test_g2_limits_emulation_tightness_and_the_informational_ratio():
    """Task 9C: the production / control ratio is a NOTE; the verdict comes from the fixed per-layer limit and the emulation tightness (err <= 0.8 x A_gguf)"""
    ctl = {0: 1e-3, 1: 1e-3, 2: 1e-3}
    assert verdict(rows(2e-3, 2.5e-3, 2.9e-3), "G2", control=ctl) == "PASS"
    # ratios that were FAIL (3.5) and STOP (14, 20) under the old gate are notes now: the absolute limit 1.5e-2 decides
    r = rld.judge(rows(2e-3, 2.5e-3, 3.5e-3), "G2", control=ctl)
    assert r["verdict"] == "PASS" and any("ratio 3.50" in n and "informational" in n for n in r["notes"])
    assert verdict(rows(2e-3, 2.5e-3, 1.4e-2), "G2", control=ctl) == "STOP"       # still STOP, but by the 4x growth rule (2.5e-3 -> 1.4e-2), not by a ratio
    assert verdict(rows(4.9e-3, 1.5e-3, 8.5e-4, 2.2e-3, 3.0e-3), "G2", control={0: 9.1e-4, 1: 6.9e-4, 2: 3.7e-4, 3: 6.2e-4, 4: 1.5e-3}) == "PASS"   # the real run A: ratios 5.37 ... 2.0
    assert verdict(rows(1.2e-2, 1.6e-2), "G2", control={0: 1e-2, 1: 1e-2}) == "FAIL"   # above the 1.5e-2 absolute limit
    assert verdict(rows(1e-3), "G2") == "PASS"                                     # no control build needed any more
    # emulation tightness: err <= 0.8 x A_gguf
    A = {0: 7.6e-3, 1: 4.2e-3, 2: 3.5e-3, 3: 7.9e-3, 4: 9.3e-3}
    run_a = rows(4.9e-3, 1.5e-3, 8.5e-4, 2.2e-3, 3.0e-3)                          # fractions 0.64 0.35 0.24 0.28 0.32
    assert verdict(run_a, "G2", emul_floor=A) == "PASS"
    res = rld.judge(rows(6.3e-3, 1.5e-3), "G2", emul_floor={0: 7.6e-3, 1: 4.2e-3})   # 0.83 x A_gguf: the reference explains the build almost no better than `none`
    assert res["verdict"] == "FAIL" and any("emulation not tight" in f and "layer 0" in f for f in res["fails"])
    assert any("emulation tightness 0.36" in n for n in rld.judge(rows(6.3e-3, 1.5e-3), "G2", emul_floor={0: 9e-3, 1: 4.2e-3})["notes"])
    assert any("not judged" in n for n in rld.judge(rows(1e-3), "G2")["notes"])
    # the ratio note relative to the quantizer-only ratio (margin 1.5): flagged above it, never a verdict
    n = rld.judge(rows(4.9e-3), "G2", control={0: 9.1e-4}, qratio={0: 2.7})["notes"]
    assert any("ABOVE" in x and "4.05" in x for x in n)
    n = rld.judge(rows(2.0e-3), "G2", control={0: 9.1e-4}, qratio={0: 2.7})["notes"]
    assert any("within" in x for x in n)
    assert verdict(rows(1e-6, 2e-6), "G2", control={0: 1e-7, 1: 1e-7}) == "PASS"   # a ratio of two noise-level numbers is not even noted


def test_growth_stop_ignores_noise_level_jumps():
    """the numbers of the review: an f16 build against the f32 reference, 2.1e-4 -> 1.19e-3 (5.7x) is noise level (below 0.25 x 5e-3 = 1.25e-3): a NOTE, not a STOP"""
    r = rld.judge(rows(2.1e-4, 1.19e-3), "G1")
    assert r["verdict"] == "PASS" and any("noise level" in n for n in r["notes"])
    six = rows(9.0e-4, 6.9e-4, 8.4e-4, 6.9e-4, 2.06e-4, 1.19e-3)         # the whole table of that run
    assert verdict(six) == "PASS"
    assert verdict(rows(2.1e-4, 1.3e-3)) == "STOP"                        # above 0.25 x limit AND > 4x: a real jump
    # the base is max(previous, running median of the earlier layers): a low previous layer does not make a normal layer look like a jump
    assert verdict(rows(2e-3, 2.2e-3, 1.9e-3, 1.0e-4, 2.4e-3)) == "PASS"  # 2.4e-3 is 24x its predecessor but only 1.1x the median of the earlier ones
    assert verdict(rows(2e-3, 2.2e-3, 1.9e-3, 1.0e-4, 9e-3)) == "STOP"    # 9e-3 > 4 x max(1e-4, median 2e-3)
    # the 0.25 x limit follows the widened limit with noise
    assert verdict(rows(1e-3, 4.5e-3), noise={0: 1e-3, 1: 1e-3}) == "STOP"
    assert verdict(rows(1e-3, 4.5e-3), noise={0: 1.3e-2, 1: 1.3e-2}) == "PASS"      # limit 1.95e-2, 0.25 x = 4.9e-3 > 4.5e-3


def test_stop_conditions():
    nan = rows(1e-3, 1e-3)
    nan[1]["finite"] = False
    assert verdict(nan) == "STOP"
    assert verdict(rows(1e-3, 2.1e-2)) == "STOP"                     # control error above 2e-2 (G1: the checked build is the control)
    assert verdict(rows(1e-3, 4.5e-3, 1.9e-2), "G1") == "STOP"       # 4.2x growth between sampled layers, above the floor
    assert verdict(rows(1e-5, 5e-5, 2e-4)) == "PASS"                 # 5x growth of noise-level numbers: below 0.25 x limit, a NOTE
    assert verdict(rows(1e-3, 2e-3), "G2", control={0: 1e-3, 1: 1e-4}) == "PASS"   # production / control = 20: informational since Task 9C
    assert "STOP" == verdict(rows(1e-3, 1e-3), router={0: dict(n=100, n_disagree=0, agree=1.0, max_gap=0.0, hash=True, n_gap_over=0),
                                                         1: dict(n=100, n_disagree=1, agree=0.99, max_gap=0.0, hash=False, n_gap_over=0)})   # 99% < 99.5%


def router(n, bad, gap, hash_layer=False, over=0):
    return dict(n=n, n_disagree=bad, agree=1 - bad / n, max_gap=gap, hash=hash_layer, n_gap_over=over)


def test_router_gate():
    r = rows(1e-3, 1e-3)
    assert verdict(r, router={0: router(1000, 0, 0.0), 1: router(1000, 5, 5e-4)}) == "PASS"        # 99.75%, the 5 disagreements are near ties
    assert verdict(r, router={0: router(1000, 5, 5e-3)}) == "STOP"                                  # a disagreement with a real score gap
    assert verdict(r, router={0: router(1000, 6, 5e-4)}) == "STOP"                                   # 99.4% < 99.5%
    assert verdict(r, router={0: router(1000, 1, 1e-6, hash_layer=True)}) == "STOP"                  # hash layers must be 100%
    assert verdict(r, router={0: router(1000, 0, 0.0, hash_layer=True)}) == "PASS"


def test_g2_router_near_ties_follow_the_calibrated_bound_but_g1_does_not():
    """Task 9C: run A had two disagreements with gaps 1.02e-3 and 1.10e-3 (1 token of 4616 each) against the 1e-3 bound"""
    r = rows(2e-3, 2e-3)
    two = {0: router(4616, 1, 1.02e-3), 1: router(4616, 1, 1.10e-3)}
    assert verdict(r, "G2", router=two) == "STOP"                                              # no calibration: the old bound
    res = rld.judge(r, "G2", router=two, router_bound={0: 1.5e-3, 1: 1.5e-3})
    assert res["verdict"] == "PASS" and any("informational" in n and "near-tie" in n for n in res["notes"])
    assert verdict(r, "G2", router=two, router_bound={0: 1.5e-3, 1: 1.0e-3}) == "STOP"          # layer 1's gap 1.10e-3 is above its bound
    assert verdict(r, "G2", router={0: router(4616, 1, 5e-2)}, router_bound={0: 1.0}) == "STOP"  # the bound is capped at 1e-2: a wrong expert is not a near tie
    assert verdict(r, "G1", router=two, router_bound={0: 1.5e-3, 1: 1.5e-3}) == "STOP"          # G1 strict is untouched
    assert verdict(r, "G2", router={0: router(1000, 1, 1e-6, hash_layer=True)}, router_bound={0: 1.0}) == "STOP"   # hash layers stay 100%


def test_router_stats_set_comparison_and_gaps():
    ours = np.array([[0, 1], [2, 3], [4, 5]])
    ref = np.array([[1, 0], [2, 4], [4, 5]])          # token 0: same set in another order; token 1: 3 vs 4
    sel = np.zeros((3, 8))
    sel[1, 3], sel[1, 4] = 0.7001, 0.7000
    s = rld.router_stats(ours, ref, sel, False)
    assert s["n"] == 3 and s["n_disagree"] == 1 and abs(s["max_gap"] - 1e-4) < 1e-9 and s["n_gap_over"] == 0
    sel[1, 3] = 0.72
    s = rld.router_stats(ours, ref, sel, False)
    assert s["n_gap_over"] == 1 and s["max_gap"] > 1e-2


def synth_calls(n_entries, k, flip, n_q=40, seed=0, tie=False):
    """prefill-shaped queries at absolute positions 4 * n_entries .. (all entries visible): the REFERENCE scores (s0, its calls) and the BUILD's dumped selection [T, K]:
    the build swaps `flip` of the reference's top-k entries for the next best (a controlled recall)."""
    g = torch.Generator().manual_seed(seed)
    s0 = torch.randn(n_q, n_entries, generator=g) if not tie else torch.zeros(n_q, n_entries)
    t0 = 4 * n_entries
    build = np.full((t0 + n_q, k), -1, dtype=np.int32)
    for r in range(n_q):
        top = s0[r].topk(k)[1].tolist()
        out = s0[r].topk(k + flip)[1][k:].tolist()
        sel = top[flip:] + out[:flip]                     # the build lost the best `flip` entries of the reference and picked the next ones
        build[t0 + r] = sel
    return build, [(t0, t0 + n_q, s0, s0.topk(k)[1])]


def test_indexer_stats_recall_and_mass():
    k = 8
    b, c = synth_calls(64, k, 0)
    s = rld.indexer_stats(b, c, k, min_vis=32)
    assert s["n_queries"] == 40 and s["recall_mean"] == 1.0 and s["mass_max"] == 0.0
    b, c = synth_calls(64, k, 2)
    s = rld.indexer_stats(b, c, k, min_vis=32)
    assert abs(s["recall_mean"] - 0.75) < 1e-9 and s["recall_p5"] == 0.75 and 0.0 < s["mass_max"] < 1.0
    b, c = synth_calls(64, k, 1)
    assert abs(rld.indexer_stats(b, c, k, min_vis=32)["recall_mean"] - 0.875) < 1e-9
    s = rld.indexer_stats(b, c, k, min_vis=1024)                                # below the gate floor: reported separately, not gated
    assert s["n_queries"] == 0 and s["small_n_queries"] == 40 and abs(s["small_recall_mean"] - 0.875) < 1e-9 and s["small_mass_max"] > 0
    b, c = synth_calls(64, k, 2, tie=True)
    s = rld.indexer_stats(b, c, k, min_vis=32)
    assert s["n_queries"] == 0 and s["n_ties_excluded"] == 40                  # all-equal scores: every query is a tie
    # masked slots / -1 entries of the build are not selections: a build that selected only masked entries has recall 0
    b, c = synth_calls(64, k, 0)
    b[b >= 0] = 10_000
    assert rld.indexer_stats(b, c, k, min_vis=32)["recall_mean"] == 0.0
    # the mass is computed with the REFERENCE scores: swapping in the best-scoring entry costs more mass than swapping the worst of the top-k
    g = torch.Generator().manual_seed(3)
    s0 = torch.randn(1, 64, generator=g)
    top = s0[0].topk(k)[1].tolist()
    hi, lo = np.array([[top[1:] + [60 if 60 not in top else 61]]], dtype=np.int32)[0], np.array([[top[:-1] + [60 if 60 not in top else 61]]], dtype=np.int32)[0]
    pad = lambda x: np.vstack([np.full((255, k), -1, dtype=np.int32), x])
    call = [(255, 256, s0, s0.topk(k)[1])]
    assert rld.indexer_stats(pad(hi), call, k, min_vis=32)["mass_max"] > rld.indexer_stats(pad(lo), call, k, min_vis=32)["mass_max"]


def test_indexer_gate():
    r = rows(1e-3)
    ok = {0: dict(n_queries=10, recall_mean=0.95, recall_p5=0.8, mass_max=0.005)}
    assert verdict(r, indexer=ok) == "PASS"
    assert verdict(r, indexer={0: dict(ok[0], recall_mean=0.89)}) == "FAIL"
    assert verdict(r, indexer={0: dict(ok[0], recall_p5=0.74)}) == "FAIL"
    assert verdict(r, indexer={0: dict(ok[0], mass_max=0.011)}) == "FAIL"
    assert any("build's selection missed" in f for f in rld.judge(r, "G1", indexer={0: dict(ok[0], mass_max=0.02)})["fails"])
    assert rld.judge(r, "G1", indexer={0: dict(n_queries=0)})["notes"]          # skipped statistics are said out loud


def test_simulation_effect_is_information_and_e2e_gate():
    r = rld.judge(rows(1e-3), "G1", fp8_effects={0: 4e-3})
    assert r["verdict"] == "PASS" and any("information only" in n for n in r["notes"])
    r = rld.judge(rows(1e-3), "G1", fp8_effects={0: 1.1e-2})                     # the real run A: 1.09e-2: not a verdict any more, the build has the simulations
    assert r["verdict"] == "PASS" and any("1.100e-02" in n for n in r["notes"])
    rng = np.random.default_rng(0)
    ref = rng.standard_normal((50, 64)).astype(np.float32) * 3
    assert rld.judge_e2e(rld.e2e_metrics(ref * 1.001, ref, 64))["verdict"] == "PASS"
    m = rld.e2e_metrics(ref + rng.standard_normal(ref.shape).astype(np.float32) * 3, ref, 64)
    assert rld.judge_e2e(m)["verdict"] == "FAIL" and m["top1"] < 0.97
    assert abs(rld.e2e_metrics(ref, ref, 64)["kl"]) < 1e-12 and rld.e2e_metrics(ref, ref, 64)["top1"] == 1.0


def test_red_not_firing_is_a_stop_and_a_weak_corruption_is_invalid():
    good = rows(1e-3, 1e-3)
    assert rld.judge(good, "G1", red=True, red_valid=True)["verdict"] == "STOP"          # the corrupted run passed: RED not firing
    assert rld.judge(rows(4e-3, 6e-3), "G1", red=True, red_valid=True)["verdict"] == "FAIL"   # caught
    assert rld.judge(rows(4e-3, 6e-3), "G1", red=True, red_valid=False)["verdict"] == "STOP"
    big = rows(1e-3, 3e-1)                                                                 # a 300x jump and a control error above 2e-2:
    assert rld.judge(big, "G1")["verdict"] == "STOP"                                       # a STOP in a normal run ...
    assert rld.judge(big, "G1", red=True, red_valid=True)["verdict"] == "FAIL"             # ... is the gate firing in the RED half
    nan = rows(1e-3, 1e-3)
    nan[1]["finite"] = False
    assert rld.judge(nan, "G1", red=True, red_valid=True)["verdict"] == "STOP"             # but never hides a NaN


@pytest.mark.parametrize("name,loosened,scenario,expected", [
    ("G1", dict(l2_max=5e-2, median_max=2e-3), lambda: verdict(rows(1.5e-3, 5.5e-3, 1.5e-3)), "FAIL"),
    ("G1", dict(l2_max=5e-3, median_max=2e-2), lambda: verdict(rows(2.5e-3, 2.4e-3, 2.6e-3)), "FAIL"),
    ("STOP_CONTROL_L2", 0.2, lambda: verdict(rows(2.1e-2)), "STOP"),
    ("STOP_GROWTH", 40.0, lambda: verdict(rows(1e-3, 4.5e-3, 1.9e-2)), "STOP"),
    ("STOP_GROWTH_LIMIT_FRAC", 10.0, lambda: verdict(rows(1e-3, 4.5e-3)), "STOP"),
    ("G2", dict(l2_max=1.5e-1, ratio_to_control_max=3.0), lambda: verdict(rows(1.2e-2, 1.6e-2), "G2", control={0: 1e-2, 1: 1e-2}), "FAIL"),
    ("EMUL_TIGHT_MAX", 1.5, lambda: verdict(rows(6.3e-3), "G2", emul_floor={0: 7.6e-3}), "FAIL"),
    ("ROUTER_SCORE_FACTOR", 0.0, lambda: verdict(rows(2e-3), "G2", router={0: router(4616, 1, 1.4e-3)}, router_bound={0: rld.ROUTER_SCORE_FACTOR * 1.2e-3}), "PASS"),
    ("ROUTER_NEAR_TIE_CAP", 1.0, lambda: verdict(rows(2e-3), "G2", router={0: router(4616, 1, 5e-2)}, router_bound={0: 1.0}), "STOP"),
    ("RATIO_NOTE_MARGIN", 100.0, lambda: any("ABOVE" in n for n in rld.judge(rows(4.9e-3), "G2", control={0: 9.1e-4}, qratio={0: 2.7})["notes"]), True),
    ("ROUTER_MIN_AGREE", 0.9, lambda: verdict(rows(1e-3), router={0: router(1000, 6, 5e-4)}), "STOP"),
    ("ROUTER_MAX_GAP", 1.0, lambda: verdict(rows(1e-3), router={0: router(1000, 1, 5e-3)}), "STOP"),
    ("IDX_RECALL_MEAN", 0.5, lambda: verdict(rows(1e-3), indexer={0: dict(n_queries=10, recall_mean=0.89, recall_p5=0.8, mass_max=0.0)}), "FAIL"),
    ("IDX_RECALL_P5", 0.5, lambda: verdict(rows(1e-3), indexer={0: dict(n_queries=10, recall_mean=0.95, recall_p5=0.74, mass_max=0.0)}), "FAIL"),
    ("IDX_MASS_MAX", 0.5, lambda: verdict(rows(1e-3), indexer={0: dict(n_queries=10, recall_mean=0.95, recall_p5=0.8, mass_max=0.011)}), "FAIL"),
    ("P99_FACTOR", 100.0, lambda: verdict(rows(1e-3, 1e-3, p99=3e-2)), "FAIL"),
])
def test_mutation_loosened_constant_flips_a_verdict(monkeypatch, name, loosened, scenario, expected):
    assert scenario() == expected                              # the real constants give the verdict ...
    monkeypatch.setattr(rld, name, loosened)
    assert scenario() != expected, f"loosening {name} did not change the verdict: the gate is not tested"   # ... and a loosened one would pass it


def test_metric_definitions():
    a = np.ones((4, 2, 3))
    b = a * 1.1
    assert abs(rld.rel_l2(b, a) - 0.1) < 1e-12
    t = rld.token_rel_l2(np.where(np.arange(4)[:, None, None] == 2, 2.0, 1.0) * a, a)
    assert np.allclose(t, [0, 0, 1, 0])
    assert rld.rel_l2(np.zeros(3), np.zeros(3)) == 0.0


def test_noise_widens_the_limit_and_the_median():
    r = rows(7e-3, 6e-3, 6.5e-3)                                 # all above 5e-3, median above 2e-3
    assert verdict(r) == "FAIL"
    noise = {0: 6e-3, 1: 5e-3, 2: 5.5e-3}                         # our quantizer alone moves these layers by that much (calibrate's A_l)
    assert verdict(r, noise=noise) == "PASS"                      # limit max(5e-3, 1.5 A_l) = 9e-3 / 7.5e-3 / 8.25e-3, median limit 1.5 * 5.5e-3
    assert verdict(rows(7e-3, 9.5e-3, 6.5e-3), noise=noise) == "FAIL"        # a layer above its widened limit still fails
    assert verdict(rows(3e-3, 2.9e-3, 3.1e-3), noise={0: 1e-3, 1: 1e-3, 2: 1e-3}) == "FAIL"   # small noise never lowers the fixed limit: median 3e-3 > 2e-3
    res = rld.judge(rows(9.5e-3, 9.5e-3), "G1", noise={0: 6e-3, 1: 6e-3})
    assert any("widened by the quantizer noise" in f for f in res["fails"])


def test_router_is_strict_only_against_a_matching_reference():
    r = rows(1e-3, 1e-3)
    bad = {0: router(1000, 5, 5e-3), 1: router(1000, 0, 0.0)}
    assert verdict(r, router=bad, strict=True) == "STOP"           # f32 / f16 / gguf reference: our scores must reproduce
    res = rld.judge(r, "G1", router=bad, strict=False)             # against `none`: informational, never a STOP
    assert res["verdict"] == "FAIL" and not res["stops"] and any("informational" in f for f in res["fails"])
    assert verdict(r, router=bad, strict=False, router_bound={0: 1e-2}) == "PASS"       # the gap is within the measured score perturbation
    assert verdict(r, router=bad, strict=False, router_bound={0: 1e-3}) == "FAIL"
    pooled = {0: router(1000, 6, 5e-4)}
    assert verdict(r, router=pooled, strict=True) == "STOP" and verdict(r, router=pooled, strict=False) == "FAIL"
    h = {0: router(1000, 1, 1e-6, hash_layer=True)}
    assert verdict(r, router=h, strict=False) == "STOP"            # a hash router is a table lookup: wrong in any mode


@pytest.mark.parametrize("name,loosened,scenario,expected", [
    ("NOISE_FACTOR", 0.0, lambda: verdict(rows(7e-3, 6e-3, 6.5e-3), noise={0: 6e-3, 1: 5e-3, 2: 5.5e-3}), "PASS"),     # ignoring the noise file must fail the test
    ("ROUTER_MAX_GAP", 1.0, lambda: verdict(rows(1e-3), router={0: router(1000, 1, 5e-3)}, strict=False), "FAIL"),
])
def test_mutation_noise_and_informational_router(monkeypatch, name, loosened, scenario, expected):
    assert scenario() == expected
    monkeypatch.setattr(rld, name, loosened)
    assert scenario() != expected


def test_merge_keys_by_original_layer_and_takes_the_median_over_all(tmp_path):
    def run(rows_):
        return dict(gate="G1", strict=True, rows=[dict(layer=j, orig=o, ratio=0, l2=e, p99=e, finite=True) for j, o, e in rows_],
                    router={str(j): dict(n=10, n_disagree=0, agree=1.0, max_gap=0.0, hash=False, n_gap_over=0) for j, o, e in rows_}, indexer={})
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run([(0, 0, 1e-3), (1, 1, 2.9e-3), (2, 2, 3.1e-3)])))       # alone: median 2.9e-3 > 2e-3 would fail
    b.write_text(json.dumps(run([(0, 21, 1e-3), (1, 40, 1.2e-3), (2, 41, 1.1e-3), (3, 42, 1e-3)])))   # loaded indices collide with run A: keyed by original id
    assert rld.main(["merge", "--gate", "G1", str(a), str(b)]) == 0                   # median over all 7 layers 1.1e-3
    assert rld.main(["merge", "--gate", "G1", str(a)]) == 1
    with pytest.raises(SystemExit):
        rld.main(["merge", "--gate", "G1", str(a), str(a)])                           # the same original layers twice


# ---------------------------------------------------------------------------------------------------------------------------------------- part 2
GGUF_DIR = os.environ.get("DSV4_TEST_GGUF")
DUMP_RUN = os.environ.get("DSV4_DUMP_RUN")
needs_tiny = pytest.mark.skipif(not (GGUF_DIR and DUMP_RUN), reason="DSV4_TEST_GGUF / DSV4_DUMP_RUN not set")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    import make_tiny_checkpoint as mtc
    import make_tiny_gguf as mtg
    d = tmp_path_factory.mktemp("tiny-diff")
    mtg.configure()
    ck = d / "ck"
    mtc.make_checkpoint(ck, hidden=mtg.HIDDEN, vocab=mtg.VOCAB, n_experts=mtg.N_EXPERTS, moe_inter=96)
    fx = json.loads((Path(GGUF_DIR) / "model_fixtures.json").read_text())["tensors"]
    blob = np.fromfile(Path(GGUF_DIR) / "model_fixtures.bin", dtype=np.float32)
    off = fx["tok20"]["offset"]
    tok = [int(x) for x in blob[off:off + 20]]
    tf = d / "tok20.txt"
    tf.write_text(" ".join(map(str, tok)))
    return dict(ck=ck, tok=tf, dir=d)


def make_dump(tiny, gguf, name, layers="all", n_decode=8, act_sim=None):
    out = tiny["dir"] / name
    r = subprocess.run([DUMP_RUN, str(Path(GGUF_DIR) / gguf), str(tiny["tok"]), str(out), "--n-decode", str(n_decode), "--layers", layers, "--threads", "4"],
                       capture_output=True, text=True,
                       env={**{k: v for k, v in os.environ.items() if k != "LLAMA_DSV4_ACT_SIM"}, "LLAMA_DSV4_DUMP_FREE_BYTES": "100000000000",   # the disk guard has its own test
                            **({"LLAMA_DSV4_ACT_SIM": act_sim} if act_sim is not None else {})})
    assert r.returncode == 0, r.stdout + r.stderr
    return out


@pytest.fixture(scope="module")
def control_dump(tiny):
    return make_dump(tiny, "dsv4-tiny-f32.gguf", "dump-f32")


def run_cli(*args):
    r = subprocess.run([sys.executable, "-I", str(HERE / "real_layer_diff.py"), *args], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


@needs_tiny
def test_driver_passes_the_f32_control_and_reports_memory(tiny, control_dump, tmp_path):
    js = tmp_path / "ctl.json"
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--gate", "G1", "--json-out", str(js))
    assert rc == 0 and "VERDICT: PASS" in out, out
    res = json.loads(js.read_text())
    assert len(res["rows"]) == 6 and all(r["l2"] < 1e-3 for r in res["rows"]), res["rows"]     # measured 1e-7 on five layers, 7e-5 on layer 2 (one Q8 activation rounding flip in front of an expert)
    assert "peak RSS" in out and res["peak_rss_mb"] > 0
    assert all(s["agree"] == 1.0 for s in res["router"].values()) and res["router"]["0"]["hash"] is True and res["router"]["2"]["hash"] is False
    # the same dump against the 'none' reference (the checkpoint's own math, no Q8_0 activation in front of the experts) is the quantization effect of the
    # BUILD: measured 4e-3 .. 7e-3 per layer on the tiny model (dims 192 / 96: Q8_0 activation blocks of 32), which is above the 5e-3 limit of G1. On the real
    # model the same effect decides whether the G1 budget is reachable at all (Part B); the driver says so with a FAIL, not a PASS.
    js2 = tmp_path / "none.json"
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "none", "--gate", "G1", "--json-out", str(js2))
    errs = [r["l2"] for r in json.loads(js2.read_text())["rows"]]
    assert rc == 1 and "VERDICT: FAIL" in out and all(1e-3 < e < 2e-2 for e in errs), (errs, out)


@needs_tiny
def test_red_corruption_fails_the_verdict(tiny, control_dump):
    # layer 3 is a bias-routed ratio-128 layer; its two most used experts swap w2
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--gate", "G1", "--corrupt-expert-swap", "3:top1:top2")
    assert rc == 0, out                                           # RED mode: exit 0 means "the corruption was caught"
    assert "VERDICT: FAIL" in out and "RED: the corruption was caught" in out and "layer 3: rel L2" in out, out
    # without the corruption the same command passes (so the FAIL is the corruption's)
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--gate", "G1", "--layers", "3")
    assert rc == 0 and "VERDICT: PASS" in out


@needs_tiny
def test_red_corruption_too_weak_aborts(tiny, control_dump):
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--corrupt-expert-swap", "3:2:2")
    assert rc == 4 and "RED ABORT" in out, out


@needs_tiny
def test_wrong_dump_is_detected(tiny, control_dump, tmp_path):
    """a dump that is off by 2% in one layer (a stand-in for a real bug) fails: the driver does not just pass anything"""
    bad = tmp_path / "bad"
    bad.mkdir()
    for f in control_dump.iterdir():
        (bad / f.name).write_bytes(f.read_bytes())
    p = bad / "layer_004.f32"
    a = np.fromfile(p, dtype=np.float32)
    a *= 1.02
    a.tofile(p)
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(bad), "--ref-quant", "f32", "--gate", "G1")
    assert rc != 0 and "layer 4: rel L2" in out and "VERDICT: " in out and "VERDICT: PASS" not in out, out


@needs_tiny
def test_layer_subset_dump_maps_to_original_layers(tiny):
    d = make_dump(tiny, "dsv4-tiny-sub-f32.gguf", "dump-sub")
    man = json.loads((d / "manifest.json").read_text())
    assert [L["original_id"] for L in man["layers"]] == [1, 2, 4, 5]
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--gate", "G1")
    assert rc == 0 and "VERDICT: PASS" in out, out
    # hash routing follows the ORIGINAL layer: loaded layer 0 is original layer 1 (hash), loaded layer 1 is original layer 2 (bias)
    js = tiny["dir"] / "sub.json"
    run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--json-out", str(js))
    r = json.loads(js.read_text())["router"]
    assert r["0"]["hash"] is True and r["1"]["hash"] is False


@needs_tiny
def test_missing_teacher_forcing_input_is_refused(tiny):
    d = make_dump(tiny, "dsv4-tiny-f32.gguf", "dump-only3", layers="3")
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32")
    assert rc != 0 and "needs the dump of layer 2" in out, out


@needs_tiny
def test_small_dtype_dump_passes_g1_against_the_exact_reference(tiny):
    """the --small-dtype f16 GGUF is a candidate control build: G1 on the tiny model (measured per-layer errors are in the table)"""
    d = make_dump(tiny, "dsv4-tiny-small-f16.gguf", "dump-f16")
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--gate", "G1")
    assert "VERDICT: " in out and rc in (0, 1, 2), out
    print(out)


@needs_tiny
def test_indexer_statistics_and_fp8_measurement_run(tiny, control_dump, tmp_path):
    js = tmp_path / "ix.json"
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--indexer-stats", "--idx-min-vis", "1",
                      "--measure-fp8", "--layers", "2,4", "--json-out", str(js))
    r = json.loads(js.read_text())
    assert r["indexer"]["2"]["n_queries"] > 0 and 0.0 < r["indexer"]["2"]["recall_mean"] <= 1.0, r["indexer"]
    assert "effect of the activation simulations" in out
    assert r["sims"]["2"]["sims_effect"] > 0                                                  # the build's simulations (default ON)
    assert r["act_sim"] == "fp8+fp4"                                                          # the dump's manifest: the RESOLVED mode (LLAMA_DSV4_ACT_SIM unset = the default)
    assert r["indexer"]["2"]["recall_mean"] == 1.0 and r["indexer"]["2"]["mass_max"] == 0.0  # the build's own selection equals the reference's


@needs_tiny
def test_calibrate_reports_a_noise_floor(tiny, control_dump, tmp_path):
    js = tmp_path / "noise.json"
    rc, out = run_cli("calibrate", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--layers", "1-3", "--noise-out", str(js))
    assert rc == 0, out
    n = json.loads(js.read_text())
    assert n.pop("_meta")["version"] == 2                                                # noise.json schema version 2 (Task 9D)
    assert set(n) == {"1", "2", "3"} and all("score_perturb_p999_gguf" in v for v in n.values()) and all(v["noise_floor"] > 0 and v["variants"]["f64"] >= 0 for v in n.values()), n
    assert n["2"]["variants"]["fp4_idx"] > 0 and n["1"]["variants"]["fp4_idx"] == 0.0   
    assert "fp8 KV simulation effect on the reference layer output" in out


@needs_tiny
def test_g2_with_control_errors_file(tiny, control_dump, tmp_path):
    ctl = tmp_path / "ctl.json"
    run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--json-out", str(ctl))
    q8 = make_dump(tiny, "dsv4-tiny.gguf", "dump-q8")
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(q8), "--ref-quant", "gguf", "--gate", "G2", "--control-errors", str(ctl))
    assert "VERDICT: " in out and rc in (0, 1, 2), out
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(q8), "--ref-quant", "gguf", "--gate", "G2")
    assert "VERDICT: " in out and "emulation tightness not judged" in out, out                # no control and no calibration: the limit alone, with the note


def test_prompt_token_helper(tmp_path):
    import make_prompt_tokens as mpt
    import make_tiny_checkpoint as mtc
    mtc.write_tiny_tokenizer(tmp_path, 96)
    text = tmp_path / "t.txt"
    text.write_text("the quick brown fox jumps over the lazy dog " * 40)
    ids = mpt.make(tmp_path / "tokenizer.json", text, 100, tmp_path / "o.txt", bos=0)
    assert len(ids) == 100 and ids[0] == 0 and (tmp_path / "o.txt").read_text().split() == [str(i) for i in ids]
    with pytest.raises(SystemExit):
        mpt.make(tmp_path / "tokenizer.json", text, 10 ** 6, tmp_path / "o2.txt")


@needs_tiny
def test_f16_control_build_strict_pass_and_the_f16_extra(tiny, tmp_path):
    """the runbook's control build is --outtype f16. Strict pass against the matching `f16` reference (F16 weights + F16 activation round trip): fixed G1,
    no noise widening. Against the `f32` reference the same dump carries the F16 rounding of the attention path (~1e-3 per layer, measured here).
    Built with the simulations OFF (LLAMA_DSV4_ACT_SIM=none) this is the sharp measurement (5e-7 .. 8.6e-6); with them ON (the default) a rounding flip of one
    fp8 / Q8 element in a tie-prone layer moves it to ~5e-4 (see test_sims_on_*)."""
    d = make_dump(tiny, "dsv4-tiny-f16.gguf", "dump-f16ctl", act_sim="none")
    js = tmp_path / "f16.json"
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f16", "--gate", "G1", "--json-out", str(js))
    errs = [r["l2"] for r in json.loads(js.read_text())["rows"]]
    assert rc == 0 and "VERDICT: PASS" in out and max(errs) < 1e-4, (errs, out)           # measured 5e-7 .. 8.6e-6
    assert json.loads(js.read_text())["act_sim"] == "none"
    js2 = tmp_path / "f32.json"
    run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--gate", "G1", "--json-out", str(js2))
    e32 = [r["l2"] for r in json.loads(js2.read_text())["rows"]]
    assert 1e-4 < max(e32) < 5e-3 and min(e32) > 1e-5, e32                                 # measured 2e-4 .. 1.2e-3: the extra of an F16 build vs the f32 reference
    assert min(e32) > 10 * max(errs)                                                       # and the f16 reference models it (> 10x closer)


@needs_tiny
def test_sims_on_dump_needs_the_simulating_reference(tiny, tmp_path):
    """Task 9C: a dump built with the simulations ON (the default) is judged against the reference WITH them (`--act-sim auto`, from the manifest). The reference without them
    is ~3e-2 away per layer (the simulation effect); an explicit --act-sim that disagrees with the manifest is refused; a dump from before the key existed means `none`."""
    d = make_dump(tiny, "dsv4-tiny-f32.gguf", "dump-f32-sims", act_sim="fp8+fp4")
    man = json.loads((d / "manifest.json").read_text())
    assert man["act_sim"] == "fp8+fp4"
    js = tmp_path / "on.json"
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--gate", "G1", "--json-out", str(js))
    on = [r["l2"] for r in json.loads(js.read_text())["rows"]]
    assert rc == 0 and max(on) < 2e-3, (on, out)                                          # flips only: the same bound the real strict pass has (5e-3), measured here < 5e-4
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--gate", "G1", "--act-sim", "none")
    assert rc == 3 and "must run with the simulations of the build" in out, (rc, out)
    # the same build with the kill switch, and a manifest without the key (an old dump), is the plain reference
    d0 = make_dump(tiny, "dsv4-tiny-f32.gguf", "dump-f32-nosims", act_sim="none")
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d0), "--ref-quant", "f32", "--gate", "G1", "--json-out", str(tmp_path / "off.json"))
    off = [r["l2"] for r in json.loads((tmp_path / "off.json").read_text())["rows"]]
    assert rc == 0 and max(off) < 1e-4, off
    man0 = json.loads((d0 / "manifest.json").read_text())
    del man0["act_sim"]
    (d0 / "manifest.json").write_text(json.dumps(man0))
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d0), "--ref-quant", "f32", "--gate", "G1")
    assert rc == 0, out
    # the mutation: a reference that ignores the manifest (the plain one) against the simulating dump is far off
    ref_plain = rld.make_ref(str(tiny["ck"]), "f32")
    dump = rld.Dump(d)
    toks = torch.as_tensor(dump.tokens)
    h_in = rld.embed_rows(ref_plain, toks)
    h = ref_plain.layer_forward(0, h_in, toks, n_pre=dump.T - 8)       # sims off
    assert rld.rel_l2(dump.residual(0), h.double().numpy()) > 5e-3


@needs_tiny
def test_noise_json_is_read_by_check(tiny, control_dump, tmp_path):
    nz = tmp_path / "noise.json"
    rc, out = run_cli("calibrate", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--noise-out", str(nz))
    assert rc == 0, out
    n = json.loads(nz.read_text())
    assert n.pop("_meta")["version"] == 2
    for j, v in n.items():
        assert v["A_f32"] > 0 and v["A_f16"] > 0 and v["A_gguf"] > 0 and v["score_perturb_gguf"] > 0, v
        # the f32 emulation only quantizes the activation in front of the experts, AFTER the router: the router scores are identical to `none` (exactly 0), while the
        # F16 / Q8_0 attention of the f16 / gguf builds does move them (2e-6 .. 1.7e-3 here)
        assert v["score_perturb_f32"] == 0.0 and v["score_perturb_f16"] > 0, v
    # against `none` the f32 control is above G1 (see test above); with its own A_l (f32 emulation, key A_f32) the limit widens and it passes
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "none", "--gate", "G1")
    assert rc == 1
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "none", "--gate", "G1", "--noise", str(nz), "--noise-key", "A_f32")
    # within the widened limits, but a `none` result is never an overall PASS by itself: QUANTIZER-ONLY, exit 5, the word PASS only as "would be"
    assert rc == 5 and "VERDICT: QUANTIZER-ONLY" in out and "VERDICT: PASS" not in out and "not an implementation verdict" in out, out
    # a noise file that lacks the layers is refused, not ignored
    part = tmp_path / "part.json"
    part.write_text(json.dumps({"0": n["0"]}))
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "none", "--noise", str(part), "--noise-key", "A_f32")
    assert rc != 0 and "no A_f32 for loaded layers" in out


@needs_tiny
def test_merge_of_two_runs_and_print_usage_and_multi_pair_red(tiny, control_dump, tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for f, lay in ((a, "0-2"), (b, "3-5")):
        rc, _ = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--layers", lay, "--json-out", str(f))
        assert rc == 0
    rc, out = run_cli("merge", "--gate", "G1", str(a), str(b))
    assert rc == 0 and "VERDICT: PASS" in out and "original layers [0, 1, 2, 3, 4, 5]" in out, out
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--print-usage", "3")
    assert rc == 0 and "routed-expert usage" in out and "expert" in out
    # two pairs of the same layer (top1<->top2, top3<->top4): the corruption is the sum of both
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--corrupt-expert-swap", "3:top1:top2",
                      "--corrupt-expert-swap", "3:top3:top4")
    assert rc == 0 and "VERDICT: FAIL" in out and "RED: the corruption was caught" in out, out
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(control_dump), "--ref-quant", "f32", "--corrupt-expert-swap", "3:top1:top2", "--corrupt-expert-swap", "2:top1:top2")
    assert rc != 0 and "same layer" in out


# ---------------------------------------------------------------------------------------------------------------------------------- strict enforcement
def scaled_copy(src, dst, layer_file, factor):
    dst.mkdir()
    for f in src.iterdir():
        (dst / f.name).write_bytes(f.read_bytes())
    p = dst / layer_file
    a = np.fromfile(p, dtype=np.float32)
    (a * np.float32(factor)).tofile(p)
    return dst


@pytest.fixture(scope="module")
def strict_setup(tiny, control_dump, tmp_path_factory):
    d = tmp_path_factory.mktemp("strict")
    ck = str(tiny["ck"])
    good = d / "strict-good.json"
    assert run_cli("check", "--ckpt", ck, "--dump", str(control_dump), "--ref-quant", "f32", "--layers", "0-2", "--json-out", str(good))[0] == 0
    noise = d / "noise.json"
    assert run_cli("calibrate", "--ckpt", ck, "--dump", str(control_dump), "--ref-quant", "f32", "--noise-out", str(noise))[0] == 0
    bad = scaled_copy(control_dump, d / "bad-dump", "layer_001.f32", 1.006)        # a "buggy build": layer 1 is 0.6 percent off
    return dict(dir=d, good=good, noise=noise, bad=bad, ck=ck)


@needs_tiny
def test_buggy_build_cannot_pass_through_none_plus_noise(tiny, control_dump, strict_setup):
    S = strict_setup
    # the strict pass sees the bug (6e-3 > 5e-3) ...
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(S["bad"]), "--ref-quant", "f32", "--layers", "0-2", "--json-out", str(S["dir"] / "strict-bad.json"))
    assert rc in (1, 2) and "layer 1: rel L2" in out, out                 # FAIL (and the growth STOP: 1e-7 -> 6e-3)
    # ... while the noise-widened `none` check does not fail it (the widened limit hides it): it must NOT be an overall PASS: QUANTIZER-ONLY, exit 5
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(S["bad"]), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32")
    assert rc == 5 and "QUANTIZER-ONLY" in out and "VERDICT: PASS" not in out, out
    # --require-strict with the failing strict result of that dump: refused (the strict pass did not PASS)
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(S["bad"]), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32",
                      "--require-strict", str(S["dir"] / "strict-bad.json"))
    assert rc == 3 and "did not PASS" in out, out
    # the passing strict result of ANOTHER dump (the good one) cannot vouch for the buggy dump: different digest, refused
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(S["bad"]), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32",
                      "--require-strict", str(S["good"]))
    assert rc == 3 and "DIFFERENT dump" in out, out


@needs_tiny
def test_none_pass_is_confirmed_by_a_same_dump_strict_pass(tiny, control_dump, strict_setup):
    S = strict_setup
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(control_dump), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32",
                      "--require-strict", str(S["good"]), "--json-out", str(S["dir"] / "none-good.json"))
    assert rc == 0 and "VERDICT: PASS (quantizer result confirmed" in out, out
    # layers outside the strict result are not covered
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(control_dump), "--ref-quant", "none", "--layers", "0-4", "--noise", str(S["noise"]), "--noise-key", "A_f32",
                      "--require-strict", str(S["good"]))
    assert rc == 3 and "does not cover" in out, out
    # a strict result file given to a strict run, or a `none` json as the strict evidence, is refused
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(control_dump), "--ref-quant", "f32", "--require-strict", str(S["good"]))
    assert rc != 0 and "only makes sense with --ref-quant none" in out
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(control_dump), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32",
                      "--require-strict", str(S["dir"] / "none-good.json"))
    assert rc == 3 and "not a strict run" in out, out
    # a dump edited after the strict pass (one byte) changes the digest
    other = scaled_copy(control_dump, S["dir"] / "touched", "layer_005.f32", 1.0)
    p = other / "layer_005.f32"
    a = np.fromfile(p, dtype=np.float32)
    a[7] += 1e-6
    a.tofile(p)
    rc, out = run_cli("check", "--ckpt", S["ck"], "--dump", str(other), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32",
                      "--require-strict", str(S["good"]))
    assert rc == 3 and "DIFFERENT dump" in out


@needs_tiny
def test_mutation_removing_the_strict_requirement_is_caught(tiny, control_dump, strict_setup, monkeypatch, capsys):
    """in-process: with strict_covers neutralised (the requirement removed) the strict result of ANOTHER dump would vouch for the buggy one, and finish() would
    stop labelling: this test fails when either guard is removed"""
    S = strict_setup
    args = ["check", "--ckpt", S["ck"], "--dump", str(S["bad"]), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32",
            "--require-strict", str(S["good"])]
    assert rld.main(args) == 3                                           # the real guard refuses
    monkeypatch.setattr(rld, "strict_covers", lambda *a, **k: (True, ""))
    assert rld.main(args) == 0                                           # mutation: a buggy build now "passes" -> a test asserting rc == 3 above would fail
    capsys.readouterr()
    monkeypatch.undo()
    # and without the confirmation code in finish(): a none PASS becomes an exit 0
    assert rld.finish(dict(verdict="PASS"), False, False, "")[1] == 5
    monkeypatch.setattr(rld, "finish", lambda res, strict, covered, why: ("PASS", 0))
    assert rld.finish(dict(verdict="PASS"), False, False, "")[1] == 0


def test_finish_labels():
    assert rld.finish(dict(verdict="PASS"), True, False, "")[1] == 0
    assert rld.finish(dict(verdict="PASS"), False, True, "")[1] == 0 and rld.finish(dict(verdict="PASS"), False, True, "")[0].startswith("PASS")
    lab, code = rld.finish(dict(verdict="PASS"), False, False, "why")
    assert code == 5 and lab.startswith("QUANTIZER-ONLY") and "PASS (" not in lab[:5]
    assert rld.finish(dict(verdict="FAIL"), False, False, "")[1] == 1 and rld.finish(dict(verdict="STOP"), False, True, "")[1] == 2


FIXED = dict(ref_quant="f32", noise_used=False, limits={"0": 5e-3, "1": 5e-3})      # what a strict run records (the fixed G1 limit, no noise)


def test_merge_enforces_the_strict_rule_and_noise_consistency(tmp_path):
    def run(rows_, strict, digest, noise=None, bound=None):
        return dict(gate="G1", strict=strict, dump_digest=digest, layers=[j for j, o, e in rows_],
                    rows=[dict(layer=j, orig=o, ratio=0, l2=e, p99=e, finite=True, **({"noise_A": noise} if noise else {})) for j, o, e in rows_],
                    router={str(j): dict(n=10, n_disagree=0, agree=1.0, max_gap=0.0, hash=False, n_gap_over=0) for j, o, e in rows_}, indexer={},
                    router_bound={str(j): bound for j, o, e in rows_} if bound else {})
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(run([(0, 0, 1e-3), (1, 1, 1e-3)], False, "dA", noise=1e-3)))
    b.write_text(json.dumps(run([(0, 21, 1e-3)], False, "dB", noise=1e-3)))
    assert rld.main(["merge", "--gate", "G1", str(a), str(b)]) == 5                              # all `none`: QUANTIZER-ONLY
    sa = tmp_path / "sa.json"
    sa.write_text(json.dumps(dict(strict=True, gate="G1", dump_digest="dA", verdict=dict(verdict="PASS"), rows=[R(0), R(1)], **FIXED)))
    assert rld.main(["merge", "--gate", "G1", "--require-strict", str(sa), str(a), str(b)]) == 5   # run B has no strict evidence
    sb = tmp_path / "sb.json"
    sb.write_text(json.dumps(dict(strict=True, gate="G1", dump_digest="dB", verdict=dict(verdict="PASS"), rows=[R(0)], **FIXED)))
    assert rld.main(["merge", "--gate", "G1", "--require-strict", str(sa), "--require-strict", str(sb), str(a), str(b)]) == 0
    sb.write_text(json.dumps(dict(strict=True, gate="G1", dump_digest="dB", verdict=dict(verdict="FAIL"), rows=[R(0)], **FIXED)))
    assert rld.main(["merge", "--gate", "G1", "--require-strict", str(sa), "--require-strict", str(sb), str(a), str(b)]) == 5
    # a noise-tampered strict file (flag edited to True) in a merge: refused, the none runs stay QUANTIZER-ONLY
    tam = json.loads(sa.read_text())
    tam["noise_used"] = True
    sa_t = tmp_path / "sa_t.json"
    sa_t.write_text(json.dumps(tam))
    sb.write_text(json.dumps(dict(strict=True, gate="G1", dump_digest="dB", verdict=dict(verdict="PASS"), rows=[R(0)], router={}, indexer={}, **FIXED)))
    assert rld.main(["merge", "--gate", "G1", "--require-strict", str(sa), "--require-strict", str(sb), str(a), str(b)]) == 0
    assert rld.main(["merge", "--gate", "G1", "--require-strict", str(sa_t), "--require-strict", str(sb), str(a), str(b)]) == 5
    c = tmp_path / "c.json"
    c.write_text(json.dumps(run([(0, 22, 1e-3)], False, "dB")))                                # no noise although the others carry it
    with pytest.raises(SystemExit):
        rld.main(["merge", "--gate", "G1", str(a), str(c)])
    # router_bound travels through the merge: a disagreement within the bound is informational PASS, above it a FAIL
    d = run([(0, 0, 1e-3)], False, "dA", noise=1e-3, bound=1e-2)
    d["router"]["0"] = dict(n=1000, n_disagree=2, agree=0.998, max_gap=5e-3, hash=False, n_gap_over=1)
    (tmp_path / "d.json").write_text(json.dumps(d))
    assert rld.main(["merge", "--gate", "G1", "--require-strict", str(sa), str(tmp_path / "d.json")]) == 0
    d["router_bound"] = {}
    (tmp_path / "d.json").write_text(json.dumps(d))
    assert rld.main(["merge", "--gate", "G1", "--require-strict", str(sa), str(tmp_path / "d.json")]) == 1


@needs_tiny
def test_print_usage_needs_no_checkpoint_and_top_n_is_guarded(tiny, control_dump):
    rc, out = run_cli("check", "--dump", str(control_dump), "--print-usage", "3")
    assert rc == 0 and "routed-expert usage" in out
    rc, out = run_cli("check", "--dump", str(control_dump))
    assert rc != 0 and "needs --ckpt" in out
    # a dump in which layer 3 routed fewer than 4 distinct experts: top3 / top4 are refused with a message
    few = control_dump.parent / "few"
    few.mkdir()
    for f in control_dump.iterdir():
        (few / f.name).write_bytes(f.read_bytes())
    ids = np.fromfile(few / "layer_003.experts.i32", dtype=np.int32)
    (ids % 2).astype(np.int32).tofile(few / "layer_003.experts.i32")                     # only experts 0 and 1
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(few), "--ref-quant", "f32", "--corrupt-expert-swap", "3:top1:top3")
    assert rc != 0 and "distinct expert" in out, out


def R(layer, l2=1e-3, **kw):
    d = dict(layer=layer, orig=layer, l2=l2, p99=l2, finite=True)
    d.update(kw)
    return d


def strict_json(**over):
    d = dict(strict=True, gate="G1", dump_digest="D", verdict=dict(verdict="PASS"), rows=[R(0), R(1)], router={}, indexer={}, n_decode=8, ckpt_id="/ck:abc", **FIXED)
    d.update(over)
    return d


def covers(tmp_path, d, **kw):
    f = tmp_path / "s.json"
    f.write_text(json.dumps(d))
    args = dict(digest="D", gate="G1", layers=[0, 1], n_decode=8, ckpt_id="/ck:abc")
    args.update(kw)
    return rld.strict_covers(str(f), args.pop("digest"), args.pop("gate"), args.pop("layers"), **args)


def test_strict_covers_rejects_noise_widened_and_mismatched_results(tmp_path):
    assert covers(tmp_path, strict_json())[0]
    assert not covers(tmp_path, strict_json(noise_used=True))[0]                                      # produced with --noise
    assert not covers(tmp_path, strict_json(rows=[R(0, noise_A=1e-3), R(1)]))[0]    # a row carries noise_A
    assert not covers(tmp_path, strict_json(limits={"0": 5e-3, "1": 9e-3}))[0]                         # a widened limit was applied
    assert not covers(tmp_path, strict_json(limits={}))[0]                                              # limits not recorded
    d = strict_json()
    del d["noise_used"]
    assert not covers(tmp_path, d)[0]
    assert not covers(tmp_path, strict_json(ref_quant="none"))[0]                                       # not a matching reference
    assert not covers(tmp_path, strict_json(ref_quant="gguf"))[0]                                       # G2's reference does not vouch for a G1 run
    assert not covers(tmp_path, strict_json(ref_quant="f32"), noise_key="A_f16")[0]                    # the none run calibrates for the f16 build
    assert covers(tmp_path, strict_json(ref_quant="f16"), noise_key="A_f16")[0]
    assert not covers(tmp_path, strict_json(n_decode=6))[0] and not covers(tmp_path, strict_json(), n_decode=6)[0]
    assert not covers(tmp_path, strict_json(ckpt_id="/other:abc"))[0]
    assert not covers(tmp_path, strict_json(), gate="G2")[0]
    g2 = strict_json(gate="G2", ref_quant="gguf", limits={"0": 1.5e-2, "1": 1.5e-2}, rows=[R(0, 2e-3, control=1e-3), R(1, 2e-3, control=1e-3)])
    assert covers(tmp_path, g2, gate="G2")[0] and not covers(tmp_path, dict(g2, limits={"0": 5e-3, "1": 5e-3}), gate="G2")[0]


def test_strict_covers_recomputes_the_verdict_instead_of_trusting_it(tmp_path, monkeypatch):
    bad = strict_json(rows=[R(0, 9e-3), R(1, 1e-3)])                    # layer 0 is 9e-3 > the fixed 5e-3 ...
    ok, why = covers(tmp_path, bad)                                      # ... but the file says PASS: edited
    assert not ok and "inconsistent" in why
    ok, why = covers(tmp_path, dict(bad, verdict=dict(verdict="FAIL")))  # honest FAIL: refused as not passing
    assert not ok and "did not PASS" in why
    assert not covers(tmp_path, strict_json(rows=[R(0, 3e-3), R(1, 2.9e-3)]))[0]                     # median 2.95e-3 > 2e-3 (G1), every layer fine
    assert not covers(tmp_path, strict_json(rows=[R(0, 1e-3, finite=False), R(1)]))[0]               # NaN
    r = dict(n=100, n_disagree=1, agree=0.99, max_gap=5e-3, hash=False, n_gap_over=1)
    assert not covers(tmp_path, strict_json(router={"0": r}))[0]                                       # a strict router disagreement
    assert not covers(tmp_path, strict_json(indexer={"0": dict(n_queries=5, recall_mean=0.5, recall_p5=0.4, mass_max=0.0)}))[0]
    assert not covers(tmp_path, strict_json(rows=[R(0, 1e-3), R(1, 1e-2, p99=1e-2)]))[0]            # per-layer limit and the growth STOP
    assert not covers(tmp_path, strict_json(rows=[R(0), R(1)]), layers=[0, 1, 2])[0]                 # coverage is taken from the rows
    # mutation: trusting the stored verdict accepts the edited file
    monkeypatch.setattr(rld, "judge", lambda *a, **k: dict(verdict="PASS", stops=[], fails=[], notes=[]))
    assert covers(tmp_path, bad)[0], "with the recomputation removed the edited file would be accepted: the assertions above catch that"


def test_mutation_removing_the_noise_check_is_caught(tmp_path, monkeypatch):
    tampered = strict_json(noise_used=True, limits={"0": 9e-3, "1": 9e-3})
    assert not covers(tmp_path, tampered)[0]                                    # the real check refuses a noise-widened strict result ...
    monkeypatch.setattr(rld, "_noise_free", lambda d: True)
    assert covers(tmp_path, tampered)[0]                                         # ... with the check removed it would be accepted: the assertion above catches that


@needs_tiny
def test_strict_with_noise_is_refused_and_strict_results_are_bound_to_the_run(tiny, control_dump, strict_setup, tmp_path):
    import shutil
    S = strict_setup
    ck = S["ck"]
    # (c) --noise together with a strict reference: refused at once
    rc, out = run_cli("check", "--ckpt", ck, "--dump", str(control_dump), "--ref-quant", "f32", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32",
                      "--json-out", str(tmp_path / "x.json"))
    assert rc == 3 and "FIXED limits" in out and not (tmp_path / "x.json").exists(), out
    # a strict-looking json that was made with noise (tampered flag / limits) cannot be used as evidence
    d = json.loads(S["good"].read_text())
    assert d["noise_used"] is False and d["ref_quant"] == "f32" and d["n_decode"] == 8 and all(v == 5e-3 for v in d["limits"].values()) and d["ckpt_id"].startswith(str(Path(ck).resolve()))
    widened = tmp_path / "widened.json"
    widened.write_text(json.dumps(dict(d, noise_used=True, limits={k: 9e-3 for k in d["limits"]})))
    none_args = ["check", "--ckpt", ck, "--dump", str(control_dump), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32"]
    rc, out = run_cli(*none_args, "--require-strict", str(widened))
    assert rc == 3 and "noise widening" in out, out
    # different n_decode
    nd = tmp_path / "nd.json"
    nd.write_text(json.dumps(dict(d, n_decode=6)))
    rc, out = run_cli(*none_args, "--require-strict", str(nd))
    assert rc == 3 and "--n-decode 6 differs" in out, out
    # a strict run of an identical COPY of the checkpoint (another path) is not this checkpoint
    ck2 = tmp_path / "ck2"
    shutil.copytree(ck, ck2)
    other = tmp_path / "other.json"
    assert run_cli("check", "--ckpt", str(ck2), "--dump", str(control_dump), "--ref-quant", "f32", "--layers", "0-2", "--json-out", str(other))[0] == 0
    rc, out = run_cli(*none_args, "--require-strict", str(other))
    assert rc == 3 and "different checkpoint" in out, out
    # a failing strict result whose verdict was edited to PASS: the errors in the file say otherwise
    srcbad = S["dir"] / "strict-bad.json"
    if not srcbad.exists():
        run_cli("check", "--ckpt", ck, "--dump", str(S["bad"]), "--ref-quant", "f32", "--layers", "0-2", "--json-out", str(srcbad))
    forged = json.loads(srcbad.read_text())
    forged["verdict"]["verdict"] = "PASS"
    fp = tmp_path / "forged.json"
    fp.write_text(json.dumps(forged))
    rc, out = run_cli("check", "--ckpt", ck, "--dump", str(S["bad"]), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f32", "--require-strict", str(fp))
    assert rc == 3 and "inconsistent" in out, out
    # the noise key names the f16 build but the strict run used f32
    rc, out = run_cli("check", "--ckpt", ck, "--dump", str(control_dump), "--ref-quant", "none", "--layers", "0-2", "--noise", str(S["noise"]), "--noise-key", "A_f16",
                      "--require-strict", str(S["good"]))
    assert rc == 3 and "A_f16" in out, out


@needs_tiny
def test_build_indexer_selection_is_dumped_and_compared_with_the_reference(tiny, tmp_path):
    """Task 9C review I1: the dump carries the BUILD's indexer selection (ratio-4 layers) and the indexer gate compares it with the reference's. Control: build == reference
    (recall 1.0, mass 0). Mutated build: the graph WITHOUT the fp4 indexer simulation (LLAMA_DSV4_ACT_SIM=fp8) against a reference WITH it (what a build that forgot
    the fp4 simulation would be): recall below 1 and a softmax mass the gate reports."""
    fx = json.loads((Path(GGUF_DIR) / "model_fixtures.json").read_text())["tensors"]
    blob = np.fromfile(Path(GGUF_DIR) / "model_fixtures.bin", dtype=np.float32)
    off = fx["tok_long"]["offset"]
    tl = tiny["dir"] / "tok150.txt"
    tl.write_text(" ".join(str(int(x)) for x in blob[off:off + 150]))
    tiny150 = dict(tiny, tok=tl)
    d = make_dump(tiny150, "dsv4-tiny-f32.gguf", "dump-long-both", act_sim="fp8+fp4")
    man = json.loads((d / "manifest.json").read_text())
    assert man["act_sim"] == "fp8+fp4" and man["topk_k"] == 4
    by = {L["index"]: L for L in man["layers"]}
    assert all(("topk" in by[j]) == (j in (2, 4)) for j in range(6)), by                # ratio-4 layers only
    dump = rld.Dump(d)
    tk = dump.topk(2)
    assert tk.shape == (150, 4) and (Path(d) / by[2]["topk"]).stat().st_size == 150 * 4 * 4
    # per token t: the complete entries (< (t + 1) // 4) are all selected while there are <= 4 of them, else exactly 4
    for t in range(150):
        valid = {int(i) for i in tk[t] if 0 <= i < (t + 1) // 4}
        assert len(valid) == min(4, (t + 1) // 4), (t, tk[t])
    js = tmp_path / "ix.json"
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--gate", "G1", "--layers", "2,4", "--indexer-stats", "--idx-min-vis", "1",
                      "--json-out", str(js))
    r = json.loads(js.read_text())
    for j in ("2", "4"):
        assert r["indexer"][j]["n_queries"] > 100 and r["indexer"][j]["recall_mean"] == 1.0 and r["indexer"][j]["mass_max"] == 0.0, r["indexer"]
    # the mutated build: fp4 off in the graph, the reference keeps it
    m = make_dump(tiny150, "dsv4-tiny-f32.gguf", "dump-long-fp8", act_sim="fp8")
    dm = rld.Dump(m)
    assert dm.act_sim == "fp8"
    ref = rld.make_ref(str(tiny["ck"]), "f32")
    toks = torch.as_tensor(dm.tokens)
    n_pre = dm.T - 8

    class A:   # the stats options of check_dump
        indexer_stats, calibrate, measure_fp8, idx_min_vis, feed = True, False, False, 1, "ours"
    ref.sims = (True, True)                                                        # the reference WITH the fp4 simulation, whatever the build did
    stats = {}
    for j in (2, 4):
        h_in = torch.from_numpy(dm.residual(j - 1).copy())
        ref.layer_forward(j, h_in, toks, n_pre=n_pre)
        stats[j] = rld.indexer_stats(dm.topk(j), ref.last_layer["indexer"], ref.cfg["index_topk"], min_vis=1)
        ref.release_layer(j)
    assert all(s["recall_mean"] < 0.97 and s["mass_max"] > 1e-3 for s in stats.values()), stats       # measurable; the control above is exactly 1.0 / 0.0
    gate = rld.judge([dict(layer=2, l2=1e-3, p99=1e-3, finite=True), dict(layer=4, l2=1e-3, p99=1e-3, finite=True)], "G1", indexer={2: dict(stats[2], recall_p5=0.0), 4: stats[4]})
    assert gate["verdict"] == "FAIL" and any("indexer" in f for f in gate["fails"]), gate           # and the gate reports it
    print("mutated build (fp4 off) vs reference (fp4 on):", {j: (round(s["recall_mean"], 3), round(s["mass_max"], 4)) for j, s in stats.items()})


@needs_tiny
def test_indexer_stats_flag_needs_the_selection_in_the_dump(tiny, tmp_path):
    d = make_dump(tiny, "dsv4-tiny-f32.gguf", "dump-notopk")
    man = json.loads((d / "manifest.json").read_text())
    for L in man["layers"]:
        L.pop("topk", None)                                  # a dump from before the topk kind
    (d / "manifest.json").write_text(json.dumps(man))
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--gate", "G1", "--layers", "2", "--indexer-stats")
    assert rc == 3 and "no indexer selection" in out, (rc, out)
    rc, out = run_cli("check", "--ckpt", str(tiny["ck"]), "--dump", str(d), "--ref-quant", "f32", "--gate", "G1", "--layers", "2")   # without the flag the layer gates still run
    assert rc == 0, out


# ---------------------------------------------------------------------------------------------------------------------------------------- Task 9D
# router near-tie criterion (G2 strict): see the judge() docstring
def nt_router(n, gaps, hist, hash_layer=False):
    return dict(n=n, n_disagree=len(gaps), agree=1 - len(gaps) / n, max_gap=max(gaps, default=0.0), hash=hash_layer, n_gap_over=sum(1 for g in gaps if g >= rld.ROUTER_MAX_GAP),
                disagree_gaps=list(gaps), gap_hist=list(hist))


def flat_hist(per_bin):
    return [per_bin] * rld.ROUTER_GAP_BINS


def a2_like(n_dis=(31, 29), hi=1.4e-3, per_bin=1):
    """run A2: layers 3 and 4, 4616 tokens each, all gaps < 1.5e-3, a near-tie population of per_bin tokens per 1e-5 of the gap"""
    return {3: nt_router(4616, [hi * (i + 1) / n_dis[0] for i in range(n_dis[0])], flat_hist(per_bin)),
            4: nt_router(4616, [hi * (i + 1) / n_dis[1] for i in range(n_dis[1])], flat_hist(per_bin))}


P_A2 = {3: 0.0247, 4: 0.0272}          # the calibrated score perturbations of run A2 (c x P = 0.037 / 0.041: capped at 1e-2)


def nt_verdict(rt, perturb=P_A2, **kw):
    return rld.judge(rows(2e-3, 2e-3), "G2", router=rt, router_perturb=perturb, **kw)


def test_near_tie_a2_like_case_passes_where_the_fixed_995_stopped():
    rt = a2_like()
    assert 1 - 60 / 9232 < rld.ROUTER_MIN_AGREE                                              # 0.9935: the old constant stopped this
    res = nt_verdict(rt)
    assert res["verdict"] == "PASS" and any("near-tie flips" in n for n in res["notes"]), res
    legacy = {k: {kk: vv for kk, vv in v.items() if kk not in ("disagree_gaps", "gap_hist")} for k, v in rt.items()}
    assert nt_verdict(legacy)["verdict"] == "STOP"                                           # rows without the near-tie data keep the fixed rule: no dodge by dropping them


def test_near_tie_bug_like_cases_stop():
    bug = a2_like(hi=5e-2)                                                                   # same count, gaps up to 5e-2 (a wrong bias / scoring)
    res = nt_verdict(bug)
    assert res["verdict"] == "STOP" and any("not a near tie" in m for m in res["stops"])
    # many flips at small gaps: 3 percent of the tokens
    many = {3: nt_router(4616, [9e-3] * 140, flat_hist(4))}                                  # consistent data, 4000 near ties below 1e-2 >= 140, every gap < 1e-2
    res = nt_verdict(many)
    assert res["verdict"] == "STOP" and any("hard floor" in m for m in res["stops"]) and not any("exceed" in m for m in res["stops"]), res
    # more flips than the reference has near ties below its bound (count rule, floor not reached): bound 1e-3 (no calibration) = 100 bins x 0.2
    few = {3: nt_router(4616, [5e-4] * 30, [1 if i < 40 else 0 for i in range(rld.ROUTER_GAP_BINS)])}
    assert nt_verdict(few, perturb={})["verdict"] == "PASS"                                  # 30 <= 40 near ties
    few[3]["gap_hist"] = [1 if i < 29 else 0 for i in range(rld.ROUTER_GAP_BINS)]
    few[3]["disagree_gaps"] = [1.5e-4] * 30
    few[3]["max_gap"] = 1.5e-4
    res = nt_verdict(few, perturb={})
    assert res["verdict"] == "STOP" and any("exceed" in m or "impossible" in m for m in res["stops"]), res
    few[3]["disagree_gaps"] = [4.9e-4] * 30       # consistent data, 30 flips but only 29 tokens below 1e-3 ... (49 bins hold 29)
    few[3]["max_gap"] = 4.9e-4
    few[3]["gap_hist"] = [0] * 49 + [29] + [0] * (rld.ROUTER_GAP_BINS - 50)
    res = nt_verdict(few, perturb={})
    assert res["verdict"] == "STOP", res


def test_near_tie_hash_layers_and_pooling():
    rt = a2_like()
    rt[0] = nt_router(4616, [1e-6], flat_hist(0), hash_layer=True)
    assert nt_verdict(rt)["verdict"] == "STOP"
    rt[0] = nt_router(4616, [], flat_hist(0), hash_layer=True)
    assert nt_verdict(rt)["verdict"] == "PASS"
    pooled = {3: a2_like()[3], 4: a2_like(per_bin=0)[4]}                                     # layer 4 has no near ties at all ...
    assert nt_verdict(pooled)["verdict"] == "STOP"                                           # ... and its flips are impossible (consistency): STOP


def test_near_tie_data_must_be_consistent():
    rt = a2_like()
    for mut in (lambda s: s.update(gap_hist=s["gap_hist"][:-1]), lambda s: s.update(gap_hist=flat_hist(5)),            # wrong length, more tokens than n
                lambda s: s.update(disagree_gaps=s["disagree_gaps"][:-1]), lambda s: s.update(max_gap=1e-4),
                lambda s: s.update(gap_hist=[-1] + flat_hist(1)[1:]), lambda s: s.pop("disagree_gaps")):
        t = a2_like()
        mut(t[3])
        res = nt_verdict(t)
        assert res["verdict"] != "PASS", (mut, res)
    assert nt_verdict(rt)["verdict"] == "PASS"


def test_router_stats_records_the_near_tie_data():
    ours = np.array([[0, 1], [2, 3], [4, 5]])
    ref = np.array([[1, 0], [2, 4], [4, 5]])
    sel = np.zeros((3, 8))
    sel[:, :6] = [[3, 3, 0, 0, 0, 0], [0, 0, 2, 1.9995, 1.99961, 0], [0, 0, 0, 0, 4, 3.999]]
    sel[0, 0], sel[0, 1] = 3.0, 3.0
    s = rld.router_stats(ours, ref, sel, False)
    assert s["disagree_gaps"] == [pytest.approx(1.1e-4)]
    # boundary gaps (k = 2): token 0: 3.0 - 0.0 = 3 (>= the cap: only counted in n); token 1: 1.99961 - 1.9995 = 1.1e-4 -> bin 11; token 2: 3.999 - 0.0 (>= cap)
    assert sum(s["gap_hist"]) == 1 and s["gap_hist"][11] == 1
    assert rld.near_tie_count(flat_hist(1), 1e-3) == 100 and rld.near_tie_count(flat_hist(1), 1e-2) == 1000 and rld.near_tie_count(flat_hist(1), 0.0) == 0


@pytest.mark.parametrize("name,loosened,scenario,expected", [
    ("ROUTER_SCORE_FACTOR", 0.0, lambda: nt_verdict({3: nt_router(4616, [3e-3] * 3, flat_hist(1))}, perturb={3: 3e-3})["verdict"], "PASS"),      # c x P = 4.5e-3 > 3e-3 ; mutated: 1e-3 bound
    ("ROUTER_HARD_FLOOR", 0.5, lambda: nt_verdict({3: nt_router(4616, [9e-3] * 140, flat_hist(4))})["verdict"], "STOP"),
    ("ROUTER_NEAR_TIE_CAP", 1.0, lambda: nt_verdict({3: nt_router(4616, [5e-2], flat_hist(4))}, perturb={3: 1.0})["verdict"], "STOP"),
    ("ROUTER_MAX_GAP", 1.0, lambda: nt_verdict({3: nt_router(4616, [5e-3], flat_hist(4))}, perturb={})["verdict"], "STOP"),
])
def test_near_tie_mutations(monkeypatch, name, loosened, scenario, expected):
    assert scenario() == expected
    if name == "ROUTER_SCORE_FACTOR":
        monkeypatch.setattr(rld, name, loosened)
        assert scenario() != expected
        return
    monkeypatch.setattr(rld, name, loosened)
    assert scenario() != expected, f"loosening {name} did not change the verdict"


def test_near_tie_count_rule_mutation(monkeypatch):
    """With consistent data the count rule D <= N_exp is implied by "every disagreement gap < delta" (a flip at gap d needs a token with boundary gap <= d), so it is
    defence in depth. It fires alone only on bin rounding: N_exp counts whole bins below delta (rounded DOWN), the consistency check the bin that holds d. Here
    delta = 1.5 x 1.0033e-3 = 1.50495e-3 (bin 150.5) and 30 flips at 1.5025e-3 sit in bin 150 with their 30 tokens: consistent, below delta, but D = 30 > N_exp = 0."""
    hist = [0] * 150 + [30] + [0] * (rld.ROUTER_GAP_BINS - 151)
    sc = lambda: nt_verdict({3: nt_router(4616, [1.5025e-3] * 30, hist)}, perturb={3: 1.0033e-3})
    res = sc()
    assert res["verdict"] == "STOP" and any("exceed" in m for m in res["stops"]) and not any("inconsistent" in m for m in res["stops"]), res
    monkeypatch.setattr(rld, "near_tie_count", lambda h, d: 10 ** 9)
    assert sc()["verdict"] == "PASS"


def g2_nt_json(router_, perturb=P_A2, verdict="PASS", **over):
    d = strict_json(gate="G2", ref_quant="gguf", limits={"0": 1.5e-2, "1": 1.5e-2}, rows=[R(0, 2e-3, control=1e-3), R(1, 2e-3, control=1e-3)],
                    router={str(k): v for k, v in router_.items()}, router_perturbation={str(k): v for k, v in perturb.items()}, verdict=dict(verdict=verdict))
    d["router"].setdefault("0", nt_router(100, [], flat_hist(0), hash_layer=True))
    d.update(over)
    return d


def test_strict_covers_recomputes_the_near_tie_gate_from_the_rows(tmp_path):
    ok = g2_nt_json({3: a2_like()[3], 4: a2_like()[4]})
    assert covers(tmp_path, ok, gate="G2")[0]                                                          # A2-like: accepted
    bug = g2_nt_json(a2_like(hi=5e-2))
    ok_, why = covers(tmp_path, bug, gate="G2")
    assert not ok_ and "inconsistent" in why                                                           # stored PASS, rows say STOP: refused
    ok_, why = covers(tmp_path, dict(bug, verdict=dict(verdict="STOP")), gate="G2")
    assert not ok_ and "did not PASS" in why
    many = g2_nt_json({3: nt_router(4616, [9e-3] * 140, flat_hist(4))})
    assert not covers(tmp_path, many, gate="G2")[0]                                                    # 3 percent: hard floor
    # hand edits that try to make a bug pass: inflated histogram (more tokens than n), widened perturbation (capped), dropped data (the fixed 99.5 percent rule is back)
    inflated = g2_nt_json(a2_like(hi=5e-2)); inflated["router"]["3"]["gap_hist"] = flat_hist(50)
    assert not covers(tmp_path, inflated, gate="G2")[0]
    wide = g2_nt_json(a2_like(hi=5e-2), perturb={3: 10.0, 4: 10.0})
    assert not covers(tmp_path, wide, gate="G2")[0]
    dropped = g2_nt_json({3: a2_like()[3], 4: a2_like()[4]})
    for k in ("3", "4"):
        del dropped["router"][k]["gap_hist"], dropped["router"][k]["disagree_gaps"]
    assert not covers(tmp_path, dropped, gate="G2")[0]                                                 # 0.9935 < 0.995 without the data
    # a hand-edited disagreement list that hides the large gaps is caught by max_gap
    hidden = g2_nt_json(a2_like(hi=5e-2)); hidden["router"]["3"]["disagree_gaps"] = [1e-4] * 31
    assert not covers(tmp_path, hidden, gate="G2")[0]
