#!/usr/bin/env python3
"""Per-layer diff driver of the DeepSeek V4 Flash port (Task 9, CTO pass criteria of the M3-pre gate).

Compares the per-layer residual streams that the C++ decode path dumps (LLAMA_DSV4_DUMP_LAYERS, src/llama-dsv4-dump.h) with the independent
PyTorch reference (ref_layers.RefModel / ref_ops) run layer by layer on the checkpoint, and turns the CTO criteria into a PASS / FAIL / STOP verdict.

  real_layer_diff.py check     --ckpt CKPT_DIR --dump DUMP_DIR [--gate G1|G2] [--control-dump DIR | --control-errors JSON] [--layers 0,1,3]
                               [--ref-quant none|f32|gguf] [--n-decode 8] [--corrupt-expert-swap L:E1:E2] [--json-out F]
  real_layer_diff.py calibrate --ckpt CKPT_DIR --dump DUMP_DIR [--noise-out F]         (per-layer noise floor N_l and the fp8 / fp4 simulation effects)
  real_layer_diff.py merge     --gate G1|G2 RUN_A.json RUN_B.json ...                  (one verdict over the layers of several runs, keyed by original layer)
  real_layer_diff.py e2e       --ours LOGITS.f32 --ref LOGITS.f32 --vocab V            (end-to-end logits metrics and gate)

Teacher forcing. Layer j of the dump (a layer of the loaded model, original checkpoint layer o = manifest original_id) is checked as a function: the
reference runs layer o on OUR dumped residual of layer j-1 (the embedding for j = 0), so both sides see the identical input and the error is that of ONE
layer, not of the accumulated chain. (`--feed ref` instead feeds the reference's own previous output: the accumulated chain error, informational.) The dump
of layer j-1 is therefore required for every checked layer j; in a `convert --layers` subset the previous loaded layer is the previous KEPT layer.

Memory. The checkpoint is read lazily (LazyCkpt: safetensors headers only, tensors on access), one layer's weights are alive at a time (RefModel.release_layer),
the routed experts are dequantized one at a time (stream_experts), the reference attention runs in query chunks of 512; the peak RSS (resource.ru_maxrss) is
reported after every layer and in the summary.

Metrics. rel_l2 = ||ours - ref||_2 / ||ref||_2 over the whole [T, hc, n_embd] residual (float64 accumulation); p99 = the 99th percentile over tokens of the same
quantity per token over [hc, n_embd]. Router: per (layer, token) the SET of routed experts, ours (dump) vs the reference; a disagreement carries its score gap,
the largest |sel[a] - sel[b]| over the swapped pairs (a ours-only, b ref-only) of the selection scores (scores + bias). Indexer (ratio-4 layers, queries with
n_vis >= min_vis, ties excluded): the reference selection WITHOUT the fp4 simulation (what our graph computes) against the selection WITH it (the real model):
recall@k = |A n B| / k, mass = softmax mass (over the reference scores of B) of the entries of B the build missed. A = the BUILD's selection (the dump's
layer_NNN.topk.i32), B = the reference's selection computed with the same simulations ON on the dumped input.

Activation-quantization simulation (Task 9C). The real model quantizes the nope dims of the KV (act_quant fp8 e4m3, block 64) and the indexer q / keys (fp4 e2m1, block 32) IN
PLACE (model.py:378, 422, 512), and the C++ graph does the same by default (LLAMA_DSV4_ACT_SIM, unset = fp8 + fp4; the kill switch `none` turns it off). The dump manifest
records the value the build ran with (`act_sim`; a dump without the key is from a build without the simulation = none) and the reference runs with the SAME simulations
(`--act-sim auto`, the default; an explicit value that differs from the manifest is refused). The old "effect" gates (does the real model need the switch?) are information
lines now; the indexer statistics compare the build's own selection (dumped) with the reference's, both with the simulations on (see indexer_stats).

Two kinds of reference, and what a PASS means. The HF model quantizes the input of every fp8 / fp4 linear (act_quant, fp8 e4m3 block 128; model.py:114-124); ours
quantizes to Q8_0 (blocks of 32) in front of Q8_0 / MXFP4 weights and to F16 in front of F16 weights. That difference is irreducible. So:
  * STRICT (implementation-correctness) pass: `--ref-quant f32|f16|gguf`, the reference that EMULATES our quantizer (f32: exact dense weights, Q8 activation before
    the experts; f16: F16 weights + F16 activation round trip, the `--outtype f16` control; gguf: Q8_0 weights, the production build). Fixed limits, no noise
    widening, the router is checked strictly (a disagreement is a STOP). This pass is what detects bugs.
  * `--ref-quant none` (the checkpoint's own math) measures the error of our quantizer against the true model. A PASS there is a statement about OUR QUANTIZER, not
    about the implementation. `--noise noise.json` (from `calibrate`) widens the per-layer limit to max(fixed, 1.5 * A_l); the router against `none` is
    informational (FAIL, never STOP) with a gap bound scaled by the measured score perturbation.
Enforced in code, not by convention: a run against `none` can never end in an overall PASS by itself. Its verdict is labelled QUANTIZER-ONLY and exits 5 (informational)
unless `--require-strict STRICT.json` names the json-out of a PASSING strict run of the SAME dump (same dump digest = sha256 over the manifest and every layer / expert file,
same gate, covering every checked layer); only then is it a PASS (exit 0). `merge` applies the same rule to every run it merges.
Exit codes: 0 PASS (RED mode: the corruption was caught = verdict FAIL), 1 FAIL, 2 STOP, 3 usage / input error, 4 RED corruption too weak to be a valid test, 5 QUANTIZER-ONLY (would be PASS: no passing strict result for this dump).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "gguf-py"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ref_layers  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------------------------------
# Gates and STOP conditions (the Task 9 brief / CTO M3-pre ruling). Everything the verdict depends on is a constant here, unit-tested in
# test_real_layer_diff.py with synthetic inputs.
# ---------------------------------------------------------------------------------------------------------------------------------------------
G1 = dict(l2_max=5e-3, median_max=2e-3)                    # control build (attention F16, small modules F32, experts MXFP4)
G2 = dict(l2_max=1.5e-2, ratio_to_control_max=3.0)         # production build (Q8_0 attention): per-layer limit vs the `gguf` reference. ratio_to_control_max is only the threshold of an
                                                           # informational NOTE since Task 9C (the production / control ratio gate was mis-constructed, see judge())
P99_FACTOR = 4.0          # the p99 per-token error may be at most this many times the per-layer limit (our own bound; the brief names the metric, not a limit)
STOP_CONTROL_L2 = 2e-2    # STOP: control error above this on any layer
STOP_GROWTH = 4.0         # STOP: a layer error above this many times max(previous sampled layer, running median of the earlier sampled layers of the run) ...
STOP_GROWTH_LIMIT_FRAC = 0.25   # ... AND above this fraction of that layer's own limit (1.25e-3 for G1); a jump that stays below it is only a NOTE (noise-level numbers)
RATIO_FLOOR = 5e-4        # production / control ratios are not noted while the production error itself is below this (a ratio of two noise-level numbers)
STOP_RATIO = 5.0          # production / control error ratio above this: an informational NOTE (never a verdict) since Task 9C
RATIO_NOTE_MARGIN = 1.5   # the ratio NOTE with calibration data: flagged only above this many times the quantizer-only ratio A_gguf / A_f16 of the layer
EMUL_TIGHT_MAX = 0.8      # G2 emulation tightness: the production error against the `gguf` reference must be at most this fraction of A_gguf (what the quantizer does to the
                          # layer; the error against `none`): a reference that explains the build no better than not modelling its quantizer at all is not a reference.
                          # Measured on run A (layers 0-4, real weights): 0.64 0.35 0.24 0.28 0.32
ROUTER_MIN_AGREE = 0.995  # bias-routed layers, pooled over (layer, token): identical expert sets
ROUTER_MAX_GAP = 1e-3     # every disagreement must be a near tie of the selection scores below this
ROUTER_SCORE_FACTOR = 1.5 # G2 strict only (never G1): a disagreement with a gap below max(ROUTER_MAX_GAP, this x the calibrated score perturbation of the build) is a near tie: a NOTE
ROUTER_NEAR_TIE_CAP = 1e-2 # ... and that bound never exceeds this, whatever the calibration says (a wrong expert is not a near tie)
ROUTER_HARD_FLOOR = 0.98  # G2 strict (Task 9D): pooled agreement below this is ALWAYS a STOP, however wide the near-tie population (a catastrophic routing defect is never excused)
ROUTER_GAP_BINS = 1000    # G2 strict (Task 9D): the reference's boundary-gap histogram has this many equal bins on [0, ROUTER_NEAR_TIE_CAP)
IDX_MIN_VIS = 1024        # queries with at least this many visible compressed entries enter the indexer statistics
IDX_RECALL_MEAN = 0.90
IDX_RECALL_P5 = 0.75
IDX_MASS_MAX = 0.01
IDX_TIE_REL = 1e-6        # a query whose k-th / (k+1)-th scores differ by less than this (relative to the max) is a tie: excluded
FP8_KEEP_OFF_MAX = 0.3 * G2["l2_max"]   # 4.5e-3: the size at which the fp8 KV simulation was found to matter (information line only since Task 9C: the build has it)
E2E = dict(l2_max=3e-2, top1_min=0.97, kl_max=5e-3)
NOISE_FACTOR = 1.5        # with --noise: the per-layer limit is max(fixed limit, NOISE_FACTOR * A_l), A_l = what our own quantizer alone does to the layer (calibrate)
NOISE_META = dict(version=2, score_perturb="score_perturb_<emu> = max over (token, expert) of |selection score of the reference emulating <emu> - selection score of `none`| "
                  "(reference vs reference, same input); the router near-tie criterion uses ONLY this P (Task 9D), p999 variants are information")
RED_MIN_FACTOR = 10.0     # the RED corruption must move the layer error by at least this many times the per-layer limit

TORCH_DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16, "I32": torch.int32, "I64": torch.int64, "I8": torch.int8,
            "U8": torch.uint8, "F8_E4M3": torch.float8_e4m3fn, "F8_E8M0": torch.uint8}


# ---------------------------------------------------------------------------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------------------------------------------------------------------------
class LazyCkpt:
    """name -> (safetensors dtype, torch tensor), read from disk on access. Only the headers of the *.safetensors files present are indexed, so a partial
    download (the shards of a few layers) works; a tensor whose shard is missing is simply absent."""

    def __init__(self, ckpt_dir):
        self.dir = Path(ckpt_dir)
        self.where: dict[str, tuple[Path, dict, int]] = {}
        for p in sorted(self.dir.glob("*.safetensors")):
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(n))
            for k, v in header.items():
                if k != "__metadata__":
                    self.where[k] = (p, v, 8 + n)

    def __contains__(self, name):
        return name in self.where

    def __getitem__(self, name):
        p, v, base = self.where[name]
        a, b = v["data_offsets"]
        with open(p, "rb") as f:
            f.seek(base + a)
            buf = bytearray(f.read(b - a))
        dt = v["dtype"]
        t = torch.frombuffer(buf, dtype=TORCH_DT[dt]) if b > a else torch.empty(0, dtype=TORCH_DT[dt])
        return dt, t.reshape(v["shape"])

    def keys(self):
        return self.where.keys()


class Dump:
    """The directory written by LLAMA_DSV4_DUMP_LAYERS: manifest.json, layer_<orig>.f32 ([T][hc][n_embd]), layer_<orig>.experts.i32 ([T][k])."""

    def __init__(self, d):
        self.dir = Path(d)
        self.man = json.loads((self.dir / "manifest.json").read_text())
        if self.man.get("failed"):
            raise ValueError(f"{d}: the dump FAILED while it was written ({self.man['failed']}): its files are incomplete")
        if self.man.get("format") != "llama-dsv4-dump-1":
            raise ValueError(f"{d}: not a llama-dsv4-dump-1 directory")
        self.T, self.hc, self.E = self.man["n_tokens"], self.man["hc"], self.man["n_embd"]
        self.k = self.man["n_expert_used"]
        self.tokens = np.array(self.man["tokens"], dtype=np.int64)
        self.layers = {L["index"]: L for L in self.man["layers"]}
        self.act_sim = self.man.get("act_sim", "none")   # a dump from before Task 9C has no simulation

    def digest(self):
        """sha256 over manifest.json and the sha256 + size of every residual / expert file it lists: two results refer to the same dump iff these are equal"""
        import hashlib
        h = hashlib.sha256((self.dir / "manifest.json").read_bytes())
        for L in sorted(self.man["layers"], key=lambda x: x["index"]):
            for k in ("residual", "experts"):
                fh = hashlib.sha256()
                with open(self.dir / L[k], "rb") as f:
                    while chunk := f.read(1 << 22):
                        fh.update(chunk)
                h.update(f"{L[k]}:{(self.dir / L[k]).stat().st_size}:{fh.hexdigest()};".encode())
        return h.hexdigest()

    def residual(self, j):
        L = self.layers[j]
        return np.fromfile(self.dir / L["residual"], dtype=np.float32).reshape(self.T, self.hc, self.E)

    def experts(self, j):
        L = self.layers[j]
        return np.fromfile(self.dir / L["experts"], dtype=np.int32).reshape(self.T, self.k)

    def original_id(self, j):
        return self.layers[j]["original_id"]

    def has_topk(self, j):
        return bool(self.layers[j].get("topk"))

    def topk(self, j):
        """the BUILD's indexer selection [T, K] int32 (ratio-4 layers of a dump with the topk kind): entry indices, best first; an index >= (pos + 1) // 4 is a masked
        slot and -1 = no selection (ubatch without complete entries / row padding)"""
        L = self.layers[j]
        if not L.get("topk"):
            raise ValueError(f"{self.dir}: layer {j} has no indexer selection (a dump from a build before the topk kind, or a ratio-0 / ratio-128 layer)")
        return np.fromfile(self.dir / L["topk"], dtype=np.int32).reshape(self.T, self.man["topk_k"])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------------------------------------
def act_sim_flags(value):
    """LLAMA_DSV4_ACT_SIM value -> (fp8 KV simulation, fp4 indexer simulation); '' / unset / fp8+fp4 = both (the build default)"""
    v = (value or "").strip() if value is not None else ""
    table = {"": (True, True), "fp8+fp4": (True, True), "none": (False, False), "fp8": (True, False), "fp4": (False, True)}
    if v not in table:
        raise ValueError(f"act_sim {value!r}: expected none, fp8, fp4 or fp8+fp4")
    return table[v]


def resolve_sims(dump, requested):
    """the simulations the reference must run with: the ones the dump's build ran with. requested = `auto` or an explicit value that must agree with the manifest."""
    built = act_sim_flags(dump.act_sim)
    if requested not in (None, "auto") and act_sim_flags(requested) != built:
        raise ValueError(f"--act-sim {requested} but the dump was built with act_sim={dump.act_sim!r}: the reference must run with the simulations of the build")
    return built


def rel_l2(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    den = math.sqrt(float((b * b).sum()))
    return math.sqrt(float(((a - b) ** 2).sum())) / den if den > 0 else (0.0 if not np.any(a) else math.inf)


def token_rel_l2(a, b):
    """per token relative L2 over everything but the first axis"""
    a, b = np.asarray(a, dtype=np.float64).reshape(len(a), -1), np.asarray(b, dtype=np.float64).reshape(len(b), -1)
    den = np.sqrt((b * b).sum(1))
    num = np.sqrt(((a - b) ** 2).sum(1))
    return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.where(num > 0, np.inf, 0.0))


def router_stats(ours, ref_idx, ref_sel, hash_layer):
    """ours / ref_idx [T, k] int, ref_sel [T, n_expert] selection scores (bias included) of the reference. Sets compared per token.
    Task 9D: also the data the near-tie criterion of judge() needs, so that it can be recomputed from the stored stats alone:
    disagree_gaps: the score gap of EVERY disagreement; gap_hist: counts of the reference's boundary gaps g_t = score(k-th selected) - score((k+1)-th) of ALL tokens
    in ROUTER_GAP_BINS equal bins on [0, ROUTER_NEAR_TIE_CAP) (tokens with g_t >= the cap are not stored: only n is)."""
    ours, ref_idx = np.asarray(ours), np.asarray(ref_idx)
    ref_sel = np.asarray(ref_sel, dtype=np.float64)
    n = len(ours)
    n_bad, worst = 0, 0.0
    bad_rows = []
    for t in range(n):
        a, b = set(ours[t].tolist()), set(ref_idx[t].tolist())
        if a == b:
            continue
        n_bad += 1
        gap = max((abs(ref_sel[t, x] - ref_sel[t, y]) for x in a - b for y in b - a), default=0.0)
        worst = max(worst, gap)
        bad_rows.append((t, float(gap)))
    k = ref_idx.shape[1] if ref_idx.ndim == 2 else 0
    hist = [0] * ROUTER_GAP_BINS
    if n and 0 < k < ref_sel.shape[1]:
        srt = -np.sort(-ref_sel, axis=1)
        g = srt[:, k - 1] - srt[:, k]
        b = np.floor(g / ROUTER_NEAR_TIE_CAP * ROUTER_GAP_BINS).astype(np.int64)
        hist = np.bincount(b[(b >= 0) & (b < ROUTER_GAP_BINS)], minlength=ROUTER_GAP_BINS).astype(int).tolist()
    return dict(n=n, n_disagree=n_bad, agree=1.0 - n_bad / max(n, 1), max_gap=worst, hash=bool(hash_layer),
                n_gap_over=sum(1 for _, g in bad_rows if g >= ROUTER_MAX_GAP), disagree_gaps=[g for _, g in bad_rows], gap_hist=hist)


def near_tie_count(hist, delta):
    """N_exp(delta): tokens whose boundary gap is below delta, from the histogram. Only whole bins strictly below delta count (rounded DOWN: never more than the
    truth); delta is capped at ROUTER_NEAR_TIE_CAP by the caller."""
    w = ROUTER_NEAR_TIE_CAP / ROUTER_GAP_BINS
    return int(sum(hist[:min(len(hist), int(math.floor(delta / w + 1e-9)))]))


def router_hist_problem(s):
    """Why the stored near-tie data of one layer's stats is internally inconsistent (tampered / hand-edited), or None. Facts that must hold for any real run:
    the list of disagreement gaps has n_disagree entries whose maximum is max_gap; the histogram has ROUTER_GAP_BINS non-negative integer bins that sum to at most n;
    and every disagreement of gap d implies a token whose boundary gap is <= d (the swapped pair spans the boundary), so the histogram holds at least as many
    tokens below any delta as there are disagreements with a gap below delta."""
    gaps, hist = s.get("disagree_gaps"), s.get("gap_hist")
    if gaps is None and hist is None:
        return None
    if gaps is None or hist is None:
        return "disagree_gaps and gap_hist must both be present"
    if len(hist) != ROUTER_GAP_BINS or any((not isinstance(x, int)) or x < 0 for x in hist):
        return f"gap_hist must be {ROUTER_GAP_BINS} non-negative integers"
    if sum(hist) > s["n"]:
        return f"gap_hist counts {sum(hist)} tokens of {s['n']}"
    if len(gaps) != s["n_disagree"] or (gaps and abs(max(gaps) - s["max_gap"]) > 1e-12 * max(1.0, abs(s["max_gap"]))) or (not gaps and s["max_gap"] != 0.0):
        return "disagree_gaps does not match n_disagree / max_gap"
    w = ROUTER_NEAR_TIE_CAP / ROUTER_GAP_BINS
    for d in gaps:
        if d < ROUTER_NEAR_TIE_CAP and sum(1 for x in gaps if x <= d) > sum(hist[:min(ROUTER_GAP_BINS, int(math.floor(d / w)) + 1)]):
            return "gap_hist holds fewer near-tie tokens than the disagreements below the same gap (impossible)"
    return None


def indexer_stats(build_topk, calls_ref, topk, ratio=4, min_vis=IDX_MIN_VIS, tie_rel=IDX_TIE_REL):
    """The BUILD's indexer selection against the REFERENCE's (Task 9C review I1).
    build_topk: [T, K] int, the dump's selection per absolute position t (entry indices, best first; an index >= (t + 1) // ratio is a masked slot, -1 = none).
    calls_ref: [(a0, a1, scores [a1 - a0, n_entries], last_topk)] of RefModel.layer_forward(...)['indexer'] run on the dumped input WITH the simulations of the build
    (the scores are the reference's own). Per query (absolute position t = a0 + row) with n_vis = (t + 1) // ratio complete entries and k = min(topk, n_vis): A = the build's
    valid entries, B = the reference's top-k; recall@k = |A n B| / k; mass = the softmax mass, over the REFERENCE scores of B, of the entries of B the build missed.
    Queries whose k-th and (k+1)-th reference scores differ by less than tie_rel (relative to the max) are ties: excluded. The gated statistics are over the queries with
    n_vis >= min_vis; queries with fewer visible entries that still need a choice (n_vis > k) are reported separately (small_*), never gated."""
    recalls, masses, srecalls, smasses, n_tie = [], [], [], [], 0
    build_topk = np.asarray(build_topk)
    for (a0, a1, s0, _) in calls_ref:
        for r in range(a1 - a0):
            t = a0 + r
            n_vis = (t + 1) // ratio
            k = min(topk, n_vis)
            if n_vis <= 0 or t >= len(build_topk):
                continue
            p = s0[r, :n_vis].double()
            gated = n_vis >= min_vis
            if not gated and n_vis <= k:
                continue
            if k < n_vis:
                srt = p.sort(descending=True)[0]
                if float(srt[k - 1] - srt[k]) <= tie_rel * float(srt[0].abs().clamp(min=1e-30)):
                    n_tie += 1
                    continue
            A = {int(i) for i in build_topk[t].tolist() if 0 <= i < n_vis}
            B = p.topk(k)[1].tolist()
            rec = len(A & set(B)) / k
            sm = torch.softmax(p[B], 0)
            mass = float(sum(sm[i] for i, e in enumerate(B) if e not in A))
            (recalls if gated else srecalls).append(rec)
            (masses if gated else smasses).append(mass)
    out = dict(n_queries=len(recalls), n_ties_excluded=n_tie, small_n_queries=len(srecalls))
    if recalls:
        out.update(recall_mean=float(np.mean(recalls)), recall_p5=float(np.percentile(recalls, 5)), recall_min=float(np.min(recalls)),
                   mass_max=float(np.max(masses)), mass_mean=float(np.mean(masses)))
    if srecalls:
        out.update(small_recall_mean=float(np.mean(srecalls)), small_recall_min=float(np.min(srecalls)), small_mass_max=float(np.max(smasses)))
    return out


def e2e_metrics(ours, ref, vocab):
    """ours / ref: logits [n, vocab] (any shape that reshapes to it). rel L2 over everything, top-1 agreement, mean KL(ref || ours)."""
    a, b = np.asarray(ours, dtype=np.float64).reshape(-1, vocab), np.asarray(ref, dtype=np.float64).reshape(-1, vocab)

    def lsm(x):
        m = x.max(1, keepdims=True)
        return x - m - np.log(np.exp(x - m).sum(1, keepdims=True))
    la, lb = lsm(a), lsm(b)
    kl = (np.exp(lb) * (lb - la)).sum(1)
    return dict(n=len(a), l2=rel_l2(a, b), top1=float((a.argmax(1) == b.argmax(1)).mean()), kl=float(kl.mean()))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the verdict
# ---------------------------------------------------------------------------------------------------------------------------------------------
def judge(rows, gate="G1", control=None, router=None, indexer=None, fp8_effects=None, red=False, red_valid=True, strict=True, noise=None, router_bound=None,
          emul_floor=None, qratio=None, router_perturb=None):
    """rows: per checked layer, in order: dict(layer, l2, p99, finite). control: {layer: control l2} (G2). router: per layer router_stats dicts.
    indexer: per layer indexer_stats dicts (pooled below). fp8_effects: {layer: rel L2 effect of the fp8 KV simulation}.
    Returns dict(verdict in PASS / FAIL / STOP, stops, fails, notes). STOP outranks FAIL outranks PASS. red: the run is the RED half (a corrupted reference):
    a PASS there means the gates did not fire = STOP ("RED not firing"). strict: the reference emulates our quantizer (f32 / f16 / gguf); False for
    `none`, where the router can only be informational. noise: {layer: A_l} widens the per-layer limit to max(fixed, NOISE_FACTOR * A_l) and the median limit
    likewise. router_bound: {layer: allowed score gap} for the non-strict router check (default ROUTER_MAX_GAP); with G2 strict it is the near-tie bound (a NOTE below it).
    emul_floor: {layer: A_gguf} (G2): the emulation tightness gate err <= EMUL_TIGHT_MAX x A_gguf. qratio: {layer: A_gguf / A_f16}: the production / control ratio is an
    informational NOTE, flagged above RATIO_NOTE_MARGIN x qratio (without calibration data above STOP_RATIO).
    ROUTER, G2 strict (Task 9D; the fixed pooled 99.5% was a guess made before the activation simulations existed: the real model's bf16 router with fp8 / fp4 quantised
    activations is more rounding sensitive than an f32 emulation, so near-tie flips are expected and their number scales with the simulations). With the near-tie data
    of every bias layer (router_stats disagree_gaps + gap_hist, recomputable from the row alone) the gate is, per layer delta_l = min(max(ROUTER_MAX_GAP, c x P_l), cap)
    with c = ROUTER_SCORE_FACTOR and P_l = router_perturb[l] the CALIBRATED score perturbation (noise.json score_perturb_gguf: the max |score of the reference that
    emulates the build - score of `none`|, reference against reference; absent -> 0 -> delta 1e-3). On the real weights P is 0.014 - 0.021 (runs A1 / A2), so c x P >= 0.02
    and the ROUTER_NEAR_TIE_CAP binds: the effective gate is "every disagreement gap < min(max(1e-3, 1.5 P), 1e-2) = 1e-2, pooled agreement >= 0.98, hash layers 100%":
      (1) hash layers 100% (STOP); (2) every disagreement has a gap < delta_l (STOP); (3) pooled agreement >= ROUTER_HARD_FLOOR (STOP, never excused);
      (4) pooled disagreements D <= N_exp = sum_l #{tokens with boundary gap g_t < delta_l} of the REFERENCE's own scores (STOP): a flip needs a perturbation larger than
          the boundary gap, so noise alone cannot flip more tokens than are near ties; a wrong bias / scoring function / top-k flips tokens at gaps far above delta
          (fails 2) and far more of them (fails 3, 4);
      (5) the stored data must be consistent (see router_hist_problem). P comes ONLY from the calibration, never from the observed disagreements (a bug that makes
          large-gap flips would otherwise widen its own allowance). router_perturb is {layer: P}; a legacy json that stored only router_bound = c x P gives P = bound / c.
    Without the near-tie data (G1, `none`, legacy rows) the fixed ROUTER_MIN_AGREE pooled agreement applies."""
    stops, fails, notes = [], [], []
    noise = noise or {}
    num_stops = []   # the STOPs that are about the SIZE of the error (control above 2e-2, growth, ratio): in the RED half the corruption provokes exactly these
    g = G1 if gate == "G1" else G2
    for r in rows:
        if not r.get("finite", True):
            stops.append(f"layer {r['layer']}: NaN/Inf in the dump or the reference")
    errs = [r["l2"] for r in rows]
    lim = {r["layer"]: max(g["l2_max"], NOISE_FACTOR * noise.get(r["layer"], 0.0)) for r in rows}
    # control error above STOP_CONTROL_L2 on any layer (in G1 mode the checked build IS the control)
    ctl = {r["layer"]: r["l2"] for r in rows} if gate == "G1" else (control or {})
    for lay, e in ctl.items():
        if e > STOP_CONTROL_L2:
            num_stops.append(f"layer {lay}: control error {e:.3e} > {STOP_CONTROL_L2:.0e}")
    for i in range(1, len(rows)):
        cur, prev = rows[i], rows[i - 1]
        base = max(prev["l2"], float(np.median([r["l2"] for r in rows[:i]])))
        if cur["l2"] > STOP_GROWTH * base:
            msg = f"layer {cur['layer']}: error {cur['l2']:.3e} > {STOP_GROWTH:g}x max(previous sampled layer {prev['layer']}, running median of the earlier ones) = {base:.3e}"
            if cur["l2"] > STOP_GROWTH_LIMIT_FRAC * lim[cur["layer"]]:
                num_stops.append(msg)
            else:
                notes.append(msg + f", but below {STOP_GROWTH_LIMIT_FRAC:g} x its limit {lim[cur['layer']]:.1e}: noise level, not a STOP")
    # accuracy gates
    for r in rows:
        L = lim[r["layer"]]
        w = f" (widened by the quantizer noise A_l = {noise[r['layer']]:.2e})" if r["layer"] in noise and L > g["l2_max"] else ""
        if r["l2"] > L:
            fails.append(f"layer {r['layer']}: rel L2 {r['l2']:.3e} > {L:.1e} ({gate}){w}")
        if r.get("p99", 0.0) > P99_FACTOR * L:
            fails.append(f"layer {r['layer']}: p99 per-token rel L2 {r['p99']:.3e} > {P99_FACTOR:g} x {L:.1e}")
    if gate == "G1":
        med_lim = g["median_max"]
        if noise and rows:
            med_lim = max(med_lim, NOISE_FACTOR * float(np.median([noise.get(r["layer"], 0.0) for r in rows])))
        if errs and float(np.median(errs)) > med_lim:
            fails.append(f"median per-layer error {float(np.median(errs)):.3e} > {med_lim:.1e} (G1)")
    else:
        # G2 (Task 9C). The production error is judged against the TIGHT `gguf` reference with the fixed per-layer limit (above) and the emulation tightness below. The
        # production / control ratio gate (FAIL > 3x, STOP > 5x) is gone: on the real run A the quantizer-only ratio A_gguf / A_f16 of a CORRECT build is 2.5-3.5 per layer,
        # and layer 0's ratio of 5.37 was 4.9e-3 over a control error of 9.1e-4 (the f16 control sits almost exactly on its reference, so its error is no scale for anything).
        for r in rows:
            c = (control or {}).get(r["layer"])
            if c is None or r["l2"] <= RATIO_FLOOR:
                continue
            ratio = r["l2"] / c if c > 0 else math.inf
            q = (qratio or {}).get(r["layer"])
            bound = RATIO_NOTE_MARGIN * q if q else STOP_RATIO
            what = f"{RATIO_NOTE_MARGIN:g} x the quantizer-only ratio A_gguf/A_f16 = {bound:.2f}" if q else f"{STOP_RATIO:g}"
            notes.append(f"layer {r['layer']}: production/control ratio {ratio:.2f}" + (f" ABOVE {what} (informational)" if ratio > bound else f" (within {what}; informational)"))
        if emul_floor:
            for r in rows:
                A = emul_floor.get(r["layer"])
                if A is None or A <= 0:
                    continue
                frac = r["l2"] / A
                if frac > EMUL_TIGHT_MAX:
                    fails.append(f"layer {r['layer']}: emulation not tight: production differs from the gguf reference by {r['l2']:.3e} = {frac:.2f} x A_gguf ({A:.3e}) > {EMUL_TIGHT_MAX}")
                else:
                    notes.append(f"layer {r['layer']}: emulation tightness {frac:.2f} x A_gguf (limit {EMUL_TIGHT_MAX})")
        else:
            notes.append("emulation tightness not judged: no calibrated A_gguf (--emulation-floor noise.json from `calibrate`)")
    # router
    if router:
        pooled_n = sum(s["n"] for s in router.values() if not s["hash"])
        pooled_bad = sum(s["n_disagree"] for s in router.values() if not s["hash"])
        rsink = stops if strict else fails      # against `none` the reference scores come from a different attention output: informational, never a STOP
        tag = "" if strict else "(vs `none`, informational) "
        # Task 9D: G2 strict with the near-tie data of every bias layer (disagree_gaps + gap_hist) is judged by the reference's own near-tie population (below);
        # anything else keeps the fixed pooled agreement ROUTER_MIN_AGREE (G1, `none`, legacy rows without the data: a row cannot dodge the old rule by dropping them)
        bias = {lay: s for lay, s in router.items() if not s["hash"]}
        near_tie = bool(strict and gate == "G2" and bias and all(s.get("gap_hist") is not None and s.get("disagree_gaps") is not None for s in bias.values()))
        pert = {int(k): v for k, v in (router_perturb or {}).items()}
        legacy_bound = {} if pert else {int(k): v for k, v in (router_bound or {}).items()}      # legacy json: only c x P was stored: that product is the bound
        deltas = {}
        for lay, s in router.items():
            if s["hash"] and s["n_disagree"] > 0:
                stops.append(f"layer {lay}: hash router disagrees on {s['n_disagree']} of {s['n']} tokens (must be 100% identical)")   # tid2eid is a table lookup: exact in any mode
            bound = ROUTER_MAX_GAP if strict else max(ROUTER_MAX_GAP, (router_bound or {}).get(lay, 0.0))
            if strict and gate == "G2":
                # near ties of the production build: a disagreement whose gap is below delta = max(1e-3, c x the calibrated score perturbation P of the layer), capped, is a near tie
                bound = min(max(ROUTER_MAX_GAP, ROUTER_SCORE_FACTOR * pert[lay] if lay in pert else legacy_bound.get(lay, 0.0)), ROUTER_NEAR_TIE_CAP)
                deltas[lay] = bound
            if not s["hash"] and s["n_disagree"] > 0 and s["max_gap"] >= bound:
                rsink.append(f"layer {lay}: {tag}a router disagreement with a score gap {s['max_gap']:.3e} >= {bound:.3g}: not a near tie")
            elif not s["hash"] and s["n_disagree"] > 0 and s["max_gap"] >= ROUTER_MAX_GAP:
                notes.append(f"layer {lay}: {s['n_disagree']} router disagreement(s), gap {s['max_gap']:.3e} >= {ROUTER_MAX_GAP:g} but below the calibrated near-tie bound {bound:.3e}: informational")
        agree = 1.0 - pooled_bad / pooled_n if pooled_n else 1.0
        if near_tie:
            for lay, s in bias.items():
                why = router_hist_problem(s)
                if why:
                    stops.append(f"layer {lay}: router near-tie data inconsistent: {why}")
            n_exp = sum(near_tie_count(s["gap_hist"], deltas[lay]) for lay, s in bias.items())
            if agree < ROUTER_HARD_FLOOR:
                stops.append(f"router agreement {agree:.4f} < the hard floor {ROUTER_HARD_FLOOR} ({pooled_bad} of {pooled_n} layer-tokens differ): never excused by the near-tie population")
            elif pooled_bad > n_exp:
                stops.append(f"router: {pooled_bad} disagreement(s) exceed the {n_exp} near-tie token(s) of the reference below its per-layer bound (c = {ROUTER_SCORE_FACTOR:g} x calibrated score perturbation, "
                             f"capped at {ROUTER_NEAR_TIE_CAP:g}): more flips than the near ties can explain")
            elif pooled_bad:
                notes.append(f"router: {pooled_bad} of {pooled_n} layer-tokens differ (agreement {agree:.4f}), within the {n_exp} reference near-tie token(s) below the bound and above the {ROUTER_HARD_FLOOR} floor: near-tie flips, informational")
        elif pooled_n and agree < ROUTER_MIN_AGREE:
            rsink.append(f"{tag}router agreement {agree:.4f} < {ROUTER_MIN_AGREE} ({pooled_bad} of {pooled_n} layer-tokens differ)")
    # indexer (pooled recall over the queries of all layers: per-query lists are summarised by their layer statistics, so gate every layer)
    for lay, s in (indexer or {}).items():
        if not s.get("n_queries"):
            notes.append(f"layer {lay}: no indexer query with enough visible entries (statistics skipped)" + (f"; {s['small_n_queries']} query(ies) with fewer than {IDX_MIN_VIS} visible entries: recall mean {s['small_recall_mean']:.3f} min {s['small_recall_min']:.3f}, mass max {s['small_mass_max']:.3e} (not gated)" if s.get("small_n_queries") else ""))
            continue
        if s["recall_mean"] < IDX_RECALL_MEAN:
            fails.append(f"layer {lay}: indexer mean recall {s['recall_mean']:.3f} < {IDX_RECALL_MEAN}")
        if s["recall_p5"] < IDX_RECALL_P5:
            fails.append(f"layer {lay}: indexer p5 recall {s['recall_p5']:.3f} < {IDX_RECALL_P5}")
        if s["mass_max"] > IDX_MASS_MAX:
            fails.append(f"layer {lay}: indexer softmax mass of the entries the build's selection missed {s['mass_max']:.3e} > {IDX_MASS_MAX}")
    if fp8_effects:
        worst = max(fp8_effects.values())
        notes.append(f"effect of the activation simulations on the reference layer output (build default ON, information only): max {worst:.3e}"
                     + ("" if worst <= FP8_KEEP_OFF_MAX else f" (> {FP8_KEEP_OFF_MAX:.1e}: the build must have them, and it has: they are in both sides of this comparison)"))
    if red:
        fails.extend("RED (would be a STOP): " + m for m in num_stops)   # the corrupted reference is expected to blow the error up: that is the gate firing
    else:
        stops.extend(num_stops)
    verdict = "STOP" if stops else ("FAIL" if fails else "PASS")
    if red:
        if not red_valid:
            stops.append("RED: the corruption moved the layer error by less than the required factor")
        elif verdict == "PASS":
            stops.append("RED not firing: the corrupted reference passed every gate")
        verdict = "STOP" if stops else verdict
    return dict(verdict=verdict, stops=stops, fails=fails, notes=notes)


def judge_e2e(m):
    fails = []
    if not (m["l2"] <= E2E["l2_max"]):
        fails.append(f"end-to-end rel L2 {m['l2']:.3e} > {E2E['l2_max']:.0e}")
    if m["top1"] < E2E["top1_min"]:
        fails.append(f"top-1 agreement {m['top1']:.4f} < {E2E['top1_min']}")
    if not (m["kl"] <= E2E["kl_max"]):
        fails.append(f"mean KL {m['kl']:.3e} > {E2E['kl_max']:.0e}")
    return dict(verdict="FAIL" if fails else "PASS", stops=[], fails=fails, notes=[])


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the reference side
# ---------------------------------------------------------------------------------------------------------------------------------------------
def rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def parse_layers(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def make_ref(ckpt, quant, dtype=torch.float32, stream=True):
    ck = LazyCkpt(ckpt)
    return ref_layers.RefModel(ckpt, dtype, quant, ck=ck, stream_experts=stream)


def embed_rows(ref, tokens):
    """[T, hc, dim] stream after the embedding (all hc copies equal), rows of the embedding table only (the table is 129280 rows)."""
    dt, w = ref.ck["embed.weight"]
    rows = w[torch.as_tensor(tokens)].float()
    if ref.quant == "gguf":   # the GGUF stores the embedding Q8_0 (F16 when the row length is not a multiple of 32); rows are independent
        rows = ref_layers._q8_round(rows) if rows.shape[1] % 32 == 0 else rows.half().float()
    elif ref.quant == "f16":
        rows = rows.half().float()
    return rows.to(ref.dt).unsqueeze(1).repeat(1, ref.hc, 1)


def hash_layer(ref, orig):
    return f"layers.{orig}.ffn.gate.tid2eid" in ref.ck


def check_dump(ref, dump, layers, n_pre, args, prev_ref_out=None):
    """one pass over the selected loaded layers; returns rows, router, indexer, fp8 dicts and the per-layer reference outputs' errors"""
    toks = torch.as_tensor(dump.tokens)
    rows, router, indexer, fp8_eff, sims = [], {}, {}, {}, {}
    chain_prev = None
    for j in layers:
        orig = dump.original_id(j)
        ratio = ref.cfg["compress_ratios"][orig]
        if args.feed == "ref" and chain_prev is not None and chain_prev[0] == j - 1:
            h_in = chain_prev[1]
        elif j == 0:
            h_in = embed_rows(ref, toks)
        else:
            if j - 1 not in dump.layers:
                raise SystemExit(f"layer {j} needs the dump of layer {j - 1} as its (teacher-forced) input, which is not in {dump.dir}")
            h_in = torch.from_numpy(dump.residual(j - 1).copy()).to(ref.dt)
        t0 = time.time()
        ref.sims = resolve_sims(dump, getattr(args, "act_sim", "auto"))   # the reference runs with the simulations the build ran with
        h_ref = ref.layer_forward(orig, h_in, toks, n_pre=n_pre)
        info = ref.last_layer
        ours = dump.residual(j)
        finite = bool(np.isfinite(ours).all() and torch.isfinite(h_ref).all())
        ref_np = h_ref.double().numpy()
        row = dict(layer=j, orig=orig, ratio=ratio, l2=rel_l2(ours, ref_np), p99=float(np.percentile(token_rel_l2(ours, ref_np), 99)), finite=finite,
                   seconds=round(time.time() - t0, 2))
        rows.append(row)
        # router
        sel = info["sel"].double().numpy()
        router[j] = router_stats(dump.experts(j), info["idx"].numpy(), sel, hash_layer(ref, orig))
        # indexer (ratio 4): the build's selection (dump) against the reference's selection (same simulations, same input)
        if ratio == 4 and (args.indexer_stats or args.calibrate or dump.has_topk(j)):
            if dump.has_topk(j):
                indexer[j] = indexer_stats(dump.topk(j), info["indexer"], ref.cfg["index_topk"], min_vis=args.idx_min_vis)
            elif args.indexer_stats:
                raise ValueError(f"--indexer-stats: the dump has no indexer selection for layer {j} (dumped by a build without the topk kind): re-dump with the current dsv4-dump-run")
            else:
                indexer[j] = dict(n_queries=0)
        if args.calibrate or args.measure_fp8:
            # information only: what the build's simulations do to this layer (the reference with them vs the same reference with both off)
            h0 = ref.layer_forward(orig, h_in, toks, n_pre=n_pre, fp8_sim_kv=False, fp4=False)
            fp8_eff[j] = rel_l2(h0.double().numpy(), ref_np)
            sims.setdefault(j, {})["sims_effect"] = fp8_eff[j]
        chain_prev = (j, h_ref)
        row["peak_rss_mb"] = round(rss_mb())
        ref.release_layer(orig)
        ref.last_layer = None
        h_in = h_ref = None
    return rows, router, indexer, fp8_eff, sims


def red_corrupt(ref, dump, j, pairs, n_pre, gate):
    """RED half: corrupt the REFERENCE of layer j by swapping w2 of the expert pairs and verify that this moves the layer error by >= RED_MIN_FACTOR x the limit."""
    toks = torch.as_tensor(dump.tokens)
    orig = dump.original_id(j)
    ref.sims = resolve_sims(dump, "auto")
    h_in = embed_rows(ref, toks) if j == 0 else torch.from_numpy(dump.residual(j - 1).copy()).to(ref.dt)
    ours = dump.residual(j)
    clean = rel_l2(ours, ref.layer_forward(orig, h_in, toks, n_pre=n_pre).double().numpy())
    ref.release_layer(orig)
    ref.expert_swap = [(orig, a, b) for a, b in pairs]
    bad = rel_l2(ours, ref.layer_forward(orig, h_in, toks, n_pre=n_pre).double().numpy())
    ref.release_layer(orig)
    ref.expert_swap = None
    limit = (G1 if gate == "G1" else G2)["l2_max"]
    return clean, bad, (bad - clean) >= RED_MIN_FACTOR * limit


def top_experts(dump, j, n=2):
    e = dump.experts(j).reshape(-1)
    cnt = np.bincount(e, minlength=int(e.max()) + 1)
    order = [int(i) for i in np.argsort(-cnt, kind="stable") if cnt[i] > 0]
    if len(order) < n:
        raise SystemExit(f"loaded layer {j} routed only {len(order)} distinct expert(s): cannot pick top1..top{n}; use explicit expert numbers (--print-usage {j})")
    return order[:n]


STRICT_REFS = {"G1": ("f32", "f16"), "G2": ("gguf",)}          # references that emulate the build of each gate
NOISE_KEY_REF = {"A_f32": "f32", "A_f16": "f16", "A_gguf": "gguf"}


def ckpt_identity(ckpt):
    """what must be the same checkpoint in a strict and a quantizer-only run: its real path and the sha256 of its config.json"""
    import hashlib
    p = Path(ckpt).resolve()
    return f"{p}:{hashlib.sha256((p / 'config.json').read_bytes()).hexdigest()}"


def _noise_free(d):
    """the strict result was produced without noise widening: flag unset, no row carries noise_A, every applied limit is the fixed constant of the gate"""
    fixed = (G1 if d.get("gate") == "G1" else G2)["l2_max"]
    return (not d.get("noise_used", True) and not any("noise_A" in r for r in d.get("rows", []))
            and bool(d.get("limits")) and all(abs(v - fixed) <= 1e-15 for v in d["limits"].values()))


def strict_covers(path, digest, gate, layers, n_decode=None, ckpt_id=None, noise_key=None):
    """(ok, why): `path` is the json-out of a PASSING strict run of the dump with this digest: same gate, a reference that emulates the build (f32 / f16 for G1,
    gguf for G2; the one the --noise-key names, when the quantizer-only run used one), produced WITHOUT noise widening (fixed limits), the same --n-decode and the
    same checkpoint, covering every layer in `layers`"""
    try:
        d = json.loads(Path(path).read_text())
    except (OSError, ValueError) as e:
        return False, f"cannot read {path}: {e}"
    if not d.get("strict"):
        return False, f"{path} is not a strict run (its reference was `none`)"
    if d.get("gate") != gate:
        return False, f"{path} is a {d.get('gate')} run, this is {gate}"
    if d.get("dump_digest") != digest:
        return False, f"{path} refers to a DIFFERENT dump (digest {str(d.get('dump_digest'))[:12]}, this dump {digest[:12]})"
    if not _noise_free(d):
        return False, f"{path} was produced with noise widening (or without recording its limits): only a run with the FIXED limits is a strict pass"
    if d.get("ref_quant") not in STRICT_REFS.get(gate, ()):
        return False, f"{path}: reference {d.get('ref_quant')!r} is not a matching reference for {gate} (expected one of {STRICT_REFS.get(gate)})"
    if noise_key and NOISE_KEY_REF.get(noise_key) != d.get("ref_quant"):
        return False, f"{path}: the quantizer-only run uses {noise_key} but the strict run used the {d.get('ref_quant')} reference"
    if n_decode is not None and d.get("n_decode") != n_decode:
        return False, f"{path}: --n-decode {d.get('n_decode')} differs from this run's {n_decode}"
    if ckpt_id is not None and d.get("ckpt_id") != ckpt_id:
        return False, f"{path}: produced from a different checkpoint ({d.get('ckpt_id')}) than this run ({ckpt_id})"
    # never trust the stored verdict: recompute it from the per-layer numbers of the file against the FIXED constants of the strict gate (per-layer and median limits,
    # growth STOP, strict router, indexer, NaN) and refuse a file whose stored verdict disagrees (edited / inconsistent)
    rows = d.get("rows", [])
    try:
        ctl = {r["layer"]: r["control"] for r in rows if "control" in r} or None
        g2 = gate == "G2"
        redo = judge(rows, gate, ctl, {int(k): v for k, v in (d.get("router") or {}).items()}, {int(k): v for k, v in (d.get("indexer") or {}).items()},
                     strict=True, noise=None, router_bound=({int(k): v for k, v in (d.get("router_bound") or {}).items()} or None) if g2 else None,
                     emul_floor=({int(k): v for k, v in (d.get("emul_floor") or {}).items()} or None) if g2 else None,
                     qratio=({int(k): v for k, v in (d.get("qratio") or {}).items()} or None) if g2 else None,
                     router_perturb=({int(k): v for k, v in (d.get("router_perturbation") or {}).items()} or None) if g2 else None)["verdict"]
    except (KeyError, TypeError, ValueError) as e:
        return False, f"{path}: the per-layer numbers cannot be re-evaluated ({type(e).__name__}: {e})"
    stored = d.get("verdict", {}).get("verdict")
    if redo != stored:
        return False, f"{path}: inconsistent: it says {stored} but its own per-layer numbers give {redo} against the fixed {gate} limits (edited file?)"
    if redo != "PASS":
        return False, f"{path}: the strict pass did not PASS (re-evaluated verdict {redo})"
    missing = sorted(set(layers) - {r["layer"] for r in rows})
    if missing:
        return False, f"{path} does not cover loaded layers {missing}"
    return True, ""


def finish(res, strict, covered, why):
    """-> (label, exit code). Only a strict PASS, or a `none` PASS confirmed by a same-dump strict PASS, is an overall PASS."""
    v = res["verdict"]
    if v == "PASS" and not strict and not covered:
        return "QUANTIZER-ONLY (would be PASS; no passing strict result for this dump: not an implementation verdict" + (f"; {why}" if why else "") + ")", 5
    if v == "PASS" and not strict:
        return "PASS (quantizer result confirmed by a passing strict pass of the same dump)", 0
    return v + ("" if strict else " (QUANTIZER-ONLY reference)"), {"PASS": 0, "FAIL": 1, "STOP": 2}[v]


def print_table(rows, router, indexer, extra=""):
    print(f"{'layer':>5} {'orig':>4} {'ratio':>5} {'rel L2':>10} {'p99 tok':>10} {'router':>8} {'idx recall':>10} {'peak MB':>8}")
    for r in rows:
        s = router.get(r["layer"])
        ix = indexer.get(r["layer"], {})
        print(f"{r['layer']:>5} {r['orig']:>4} {r['ratio']:>5} {r['l2']:>10.3e} {r['p99']:>10.3e} "
              f"{(format(s['agree'], '.4f') if s else '-'):>8} {(format(ix['recall_mean'], '.3f') if ix.get('n_queries') else '-'):>10} {r.get('peak_rss_mb', 0):>8}")
    if extra:
        print(extra)


def cmd_check(args):
    dump = Dump(args.dump)
    if args.print_usage is not None:
        e = dump.experts(args.print_usage).reshape(-1)
        cnt = np.bincount(e, minlength=int(e.max()) + 1)
        print(f"loaded layer {args.print_usage} (original {dump.original_id(args.print_usage)}): routed-expert usage over {dump.T} tokens (slots {e.size})")
        for x in np.argsort(-cnt, kind="stable"):
            if cnt[x]:
                print(f"  expert {int(x):>4}: {int(cnt[x]):>6}")
        return 0
    layers = parse_layers(args.layers) if args.layers else sorted(dump.layers)
    n_pre = dump.T - args.n_decode
    if n_pre < 1:
        raise SystemExit(f"--n-decode {args.n_decode} leaves no prefill ({dump.T} tokens)")
    if not args.ckpt:
        raise SystemExit("check needs --ckpt (only --print-usage works without it)")
    if args.emulation_floor and not (args.gate == "G2" and args.ref_quant == "gguf"):
        print("refused: --emulation-floor is the G2 tightness / near-tie calibration of the production build: it needs --gate G2 --ref-quant gguf", file=sys.stderr)
        return 3
    if args.noise and args.ref_quant != "none":
        print("refused: --noise widens the limits and is only allowed with --ref-quant none; a strict pass (--ref-quant f32|f16|gguf) uses the FIXED limits", file=sys.stderr)
        return 3
    digest = dump.digest()
    cid = ckpt_identity(args.ckpt)
    covered, why = False, ""
    if args.require_strict:
        if args.ref_quant != "none":
            raise SystemExit("--require-strict only makes sense with --ref-quant none (a strict run is its own evidence)")
        covered, why = strict_covers(args.require_strict, digest, args.gate, layers, args.n_decode, cid, (args.noise_key or ("A_f16" if args.gate == "G1" else "A_gguf")) if args.noise else None)
        if not covered:
            print(f"refused: --require-strict: {why}", file=sys.stderr)
            return 3
    ref = make_ref(args.ckpt, args.ref_quant)
    red_info = None
    if args.corrupt_expert_swap:
        L, pairs = None, []
        top = None
        for spec in args.corrupt_expert_swap:
            l, e1, e2 = spec.split(":")
            l = int(l)
            if L is not None and l != L:
                raise SystemExit("all --corrupt-expert-swap pairs must be in the same layer")
            L = l
            if L not in layers:
                raise SystemExit(f"--corrupt-expert-swap layer {L} is not among the checked layers {layers}")
            need = max([int(x[3:]) for x in (e1, e2) if x.startswith("top")] + [0])
            if need and (top is None or len(top) < need):
                top = top_experts(dump, L, max(need, 2))
            pick = lambda e: top[int(e[3:]) - 1] if e.startswith("top") else int(e)
            pairs.append((pick(e1), pick(e2)))
        used = [x for p in pairs if p[0] != p[1] for x in p]
        if len(set(used)) != len(used):
            raise SystemExit("--corrupt-expert-swap pairs must not share an expert")
        clean, bad, valid = red_corrupt(ref, dump, L, pairs, n_pre, args.gate)
        print(f"RED: swapping w2 of expert pairs {pairs} in layer {L}: layer error {clean:.3e} -> {bad:.3e} "
              f"(needs a move of >= {RED_MIN_FACTOR:g} x {(G1 if args.gate == 'G1' else G2)['l2_max']:.1e})")
        if not valid:
            print("RED ABORT: the corruption does not move the layer error by the required factor; add pairs (repeat --corrupt-expert-swap) or pick experts "
                  "that carry more tokens (`check --print-usage L` lists the usage counts)")
            return 4
        ref.expert_swap = [(dump.original_id(L), a, b) for a, b in pairs]
        red_info = dict(layer=L, pairs=pairs, clean=clean, corrupted=bad)
    rows, router, indexer, fp8_eff, sims = check_dump(ref, dump, layers, n_pre, args)
    control = None
    if args.control_dump:
        cdump = Dump(args.control_dump)
        crows, _, _, _, _ = check_dump(ref, cdump, [j for j in layers if j in cdump.layers], cdump.T - args.n_decode, args)
        control = {r["layer"]: r["l2"] for r in crows}
    elif args.control_errors:
        control = {int(k): v for k, v in json.loads(Path(args.control_errors).read_text())["errors"].items()}
    strict = args.ref_quant != "none"
    for r in rows:
        if control and r["layer"] in control:
            r["control"] = control[r["layer"]]
    noise, rbound, key = None, None, None
    emul_floor, qratio, rperturb = None, None, None
    if args.emulation_floor:   # G2 strict: calibrated A_gguf (tightness), A_gguf / A_f16 (ratio note), score perturbation (router near ties); the LIMITS stay fixed
        nz = json.loads(Path(args.emulation_floor).read_text())
        missing = [j for j in layers if str(j) not in nz or "A_gguf" not in nz[str(j)] or "A_f16" not in nz[str(j)]]
        if missing:
            raise SystemExit(f"--emulation-floor {args.emulation_floor}: no A_gguf / A_f16 for loaded layers {missing} (run `calibrate` on the same layers)")
        emul_floor = {j: nz[str(j)]["A_gguf"] for j in layers}
        qratio = {j: (nz[str(j)]["A_gguf"] / nz[str(j)]["A_f16"] if nz[str(j)]["A_f16"] > 0 else math.inf) for j in layers}
        rperturb = {j: nz[str(j)].get("score_perturb_gguf", 0.0) for j in layers}      # P: the calibrated score perturbation (reference vs reference), never the observed gaps
        rbound = {j: ROUTER_SCORE_FACTOR * P for j, P in rperturb.items()}
    if args.noise:
        key = args.noise_key or ("A_f16" if args.gate == "G1" else "A_gguf")
        nz = json.loads(Path(args.noise).read_text())
        missing = [j for j in layers if str(j) not in nz or key not in nz[str(j)]]
        if missing:
            raise SystemExit(f"--noise {args.noise}: no {key} for loaded layers {missing} (run `calibrate` on the same layers)")
        noise = {j: nz[str(j)][key] for j in layers}
        pk = "score_perturb_" + key[2:]
        rbound = {j: NOISE_FACTOR * nz[str(j)].get(pk, 0.0) for j in layers}
        for r in rows:
            r["noise_A"] = noise[r["layer"]]
    res = judge(rows, args.gate, control, router, indexer, fp8_eff or None, red=bool(red_info), strict=strict, noise=noise, router_bound=rbound,
                emul_floor=emul_floor, qratio=qratio, router_perturb=rperturb)
    print_table(rows, router, indexer)
    if not strict:
        print("NOTE: reference is `none` (the checkpoint's own math): this measures the error of OUR QUANTIZER against the true model; a PASS here is not an "
              "implementation-correctness verdict (run the strict pass with --ref-quant f32|f16|gguf for that); the router is informational")
    print(f"peak RSS {rss_mb():.0f} MB; gate {args.gate}; layers {layers}; tokens {dump.T} (prefill {n_pre} + {args.n_decode} decode)")
    for m in res["notes"]:
        print("NOTE:", m)
    for m in res["fails"]:
        print("FAIL:", m)
    for m in res["stops"]:
        print("STOP:", m)
    label, code = finish(res, strict, covered, why)
    print(f"VERDICT: {label}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(dict(verdict=res, label=label, rows=rows, router=router, indexer=indexer, sims=sims, red=red_info, gate=args.gate, strict=strict,
                                                      dump_digest=digest, layers=[r["layer"] for r in rows], router_bound=rbound, router_perturbation=rperturb, emul_floor=emul_floor, qratio=qratio, act_sim=dump.act_sim, strict_confirmed=covered,
                                                      ref_quant=args.ref_quant, n_decode=args.n_decode, ckpt_id=cid, noise_used=bool(noise), noise_key=(key if noise else None),
                                                      limits={r["layer"]: max((G1 if args.gate == "G1" else G2)["l2_max"], NOISE_FACTOR * (noise or {}).get(r["layer"], 0.0)) for r in rows},
                                                      errors={r["layer"]: r["l2"] for r in rows}, peak_rss_mb=rss_mb()), indent=1, default=float))
    if red_info:
        if res["verdict"] == "FAIL":
            print("RED: the corruption was caught (verdict FAIL)")
            return 0
        print("RED: NOT caught")
        return 2
    return code


def cmd_calibrate(args):
    """Noise floor per layer (the numerics of the reference against ITSELF and of our quantizers against `none`, all with the activation simulations OFF: they do not
    depend on the simulations; `ours` is the dumped layer against the reference WITH the simulations of the dump's build): how far the reference itself moves under numerics that the real model runs with and ours does not.
    Variants (teacher-forced on our dumped input, vs the f32 reference with every simulation off): float64, fp8 KV simulation, fp4 indexer simulation, and
    bfloat16 where torch supports the whole layer (otherwise reported as unsupported)."""
    if not args.ckpt:
        raise SystemExit("calibrate needs --ckpt")
    dump = Dump(args.dump)
    layers = parse_layers(args.layers) if args.layers else sorted(dump.layers)
    n_pre = dump.T - args.n_decode
    toks = torch.as_tensor(dump.tokens)
    ref = make_ref(args.ckpt, args.ref_quant)
    ref64 = make_ref(args.ckpt, args.ref_quant, torch.float64)
    refbf = make_ref(args.ckpt, args.ref_quant, torch.bfloat16)
    ref_none = ref if args.ref_quant == "none" else make_ref(args.ckpt, "none")
    emus = {"A_f32": make_ref(args.ckpt, "f32"), "A_f16": make_ref(args.ckpt, "f16"), "A_gguf": make_ref(args.ckpt, "gguf")}
    out = {}
    print(f"{'layer':>5} {'orig':>4} {'ratio':>5} {'f64':>10} {'fp8 KV':>10} {'fp4 idx':>10} {'bf16':>10} {'N_l':>10} {'A_f32':>10} {'A_f16':>10} {'A_gguf':>10}")
    for j in layers:
        orig = dump.original_id(j)
        ratio = ref.cfg["compress_ratios"][orig]
        h_in = embed_rows(ref, toks) if j == 0 else torch.from_numpy(dump.residual(j - 1).copy()).float()
        base = ref.layer_forward(orig, h_in, toks, n_pre=n_pre, fp8_sim_kv=False, fp4=False)
        b = base.double().numpy()
        v = {}
        v["f64"] = rel_l2(ref64.layer_forward(orig, h_in.double(), toks, n_pre=n_pre).double().numpy(), b)
        v["fp8_kv"] = rel_l2(ref.layer_forward(orig, h_in, toks, n_pre=n_pre, fp8_sim_kv=True).double().numpy(), b)
        v["fp4_idx"] = rel_l2(ref.layer_forward(orig, h_in, toks, n_pre=n_pre, fp4=True).double().numpy(), b) if ratio == 4 else 0.0
        try:
            v["bf16"] = rel_l2(refbf.layer_forward(orig, h_in.bfloat16(), toks, n_pre=n_pre).double().numpy(), b)
        except Exception as e:   # not every op of the reference runs in bf16 on this torch
            v["bf16"] = None
            v["bf16_error"] = f"{type(e).__name__}: {str(e)[:80]}"
        ref.sims = resolve_sims(dump, getattr(args, "act_sim", "auto"))
        ours = rel_l2(dump.residual(j), ref.layer_forward(orig, h_in, toks, n_pre=n_pre).double().numpy())
        ref.sims = (False, False)
        nl = max(x for k, x in v.items() if k in ("f64", "bf16") and x is not None)   # the numerics-only floor; the simulations are reported separately
        # A_l: what OUR quantizer alone does to the layer, i.e. the gap between the reference that emulates our build and the checkpoint's own math ("none"),
        # on the same input; score_perturb: the largest change of a router selection score under it (bounds near-tie flips when checking against `none`)
        none_out = ref_none.layer_forward(orig, h_in, toks, n_pre=n_pre)
        none_sel = ref_none.last_layer["sel"].double()
        none_np = none_out.double().numpy()
        A = {}
        for key, emu in emus.items():
            emu_out = emu.layer_forward(orig, h_in, toks, n_pre=n_pre)
            A[key] = rel_l2(emu_out.double().numpy(), none_np)
            dsel = (emu.last_layer["sel"].double() - none_sel).abs()
            A["score_perturb_" + key[2:]] = float(dsel.max())                                  # P (Task 9D): max over (token, expert), reference vs reference
            A["score_perturb_p999_" + key[2:]] = float(np.percentile(dsel.numpy(), 99.9))      # information
            emu.release_layer(orig)
        out[j] = dict(orig=orig, ratio=ratio, variants=v, noise_floor=nl, ours=ours, **A)
        print(f"{j:>5} {orig:>4} {ratio:>5} {v['f64']:>10.3e} {v['fp8_kv']:>10.3e} {v['fp4_idx']:>10.3e} "
              f"{(format(v['bf16'], '.3e') if v['bf16'] is not None else 'n/a'):>10} {nl:>10.3e} {A['A_f32']:>10.3e} {A['A_f16']:>10.3e} {A['A_gguf']:>10.3e}")
        for r in (ref, ref64, refbf, ref_none):
            r.release_layer(orig)
    fp8_worst = max(o["variants"]["fp8_kv"] for o in out.values())
    print(f"fp8 KV simulation effect on the reference layer output: max {fp8_worst:.3e} (information: the build has the simulations, default ON)")
    print(f"peak RSS {rss_mb():.0f} MB")
    if args.noise_out:
        out["_meta"] = NOISE_META
        Path(args.noise_out).write_text(json.dumps(out, indent=1, default=float))
    return 0


def cmd_merge(args):
    """One verdict over the layers of several `check --json-out` runs (the sampled layers 0-4 and 21,40-42 come from two runs), keyed by ORIGINAL layer:
    the G1 median is taken over all of them. The strict-pass rule of `check` applies to every run: a `none` run counts as confirmed only when a passing strict
    json of the SAME dump is given (--require-strict, repeatable); otherwise the merged result can at best be QUANTIZER-ONLY (exit 5)."""
    rows, router, indexer, noise, rbound = [], {}, {}, {}, {}
    emul, qr, rp = {}, {}, {}
    stricts, with_noise, uncovered = set(), set(), []
    for f in args.files:
        d = json.loads(Path(f).read_text())
        if d["gate"] != args.gate:
            raise SystemExit(f"{f} was a {d['gate']} run, merging as {args.gate}")
        stricts.add(d.get("strict", True))
        with_noise.add(any("noise_A" in r for r in d["rows"]))
        if not d.get("strict", True):
            why = "no --require-strict file given"
            for sf in args.require_strict or []:
                ok, why = strict_covers(sf, d.get("dump_digest", ""), args.gate, d.get("layers", []), d.get("n_decode"), d.get("ckpt_id"), d.get("noise_key"))
                if ok:
                    break
            else:
                uncovered.append((f, why))
        for r in d["rows"]:
            r = dict(r, layer=r["orig"])
            if r["layer"] in {x["layer"] for x in rows}:
                raise SystemExit(f"original layer {r['layer']} appears in two runs")
            rows.append(r)
            if "noise_A" in r:
                noise[r["layer"]] = r["noise_A"]
        by_j = {r["layer"]: r["orig"] for r in d["rows"]}
        for j, s_ in d["router"].items():
            router[by_j[int(j)]] = s_
        for j, s_ in d["indexer"].items():
            indexer[by_j[int(j)]] = s_
        for j, b_ in (d.get("router_bound") or {}).items():
            rbound[by_j[int(j)]] = b_
        for j, b_ in (d.get("router_perturbation") or {}).items():
            rp[by_j[int(j)]] = b_
        for j, b_ in (d.get("emul_floor") or {}).items():
            emul[by_j[int(j)]] = b_
        for j, b_ in (d.get("qratio") or {}).items():
            qr[by_j[int(j)]] = b_
    if len(stricts) != 1:
        raise SystemExit("cannot merge strict and non-strict runs")
    if len(with_noise) != 1:
        raise SystemExit("some runs carry --noise and some do not: merge runs made with the same options")
    strict = stricts.pop()
    rows.sort(key=lambda r: r["layer"])
    res = judge(rows, args.gate, None if args.gate == "G1" else {r["layer"]: r["control"] for r in rows if "control" in r}, router, indexer,
                strict=strict, noise=noise or None, router_bound=rbound or None, emul_floor=emul or None, qratio=qr or None, router_perturb=rp or None)
    print_table(rows, {k: v for k, v in router.items()}, indexer)
    print(f"merged {len(args.files)} run(s): original layers {[r['layer'] for r in rows]}; median error {float(np.median([r['l2'] for r in rows])):.3e}")
    for k in ("notes", "fails", "stops"):
        for m in res[k]:
            print({"notes": "NOTE:", "fails": "FAIL:", "stops": "STOP:"}[k], m)
    label, code = finish(res, strict, not uncovered, "; ".join(f"{f}: {w}" for f, w in uncovered))
    print(f"VERDICT: {label}")
    return code


def cmd_e2e(args):
    a = np.fromfile(args.ours, dtype=np.float32)
    b = np.fromfile(args.ref, dtype=np.float32)
    if a.size != b.size or a.size % args.vocab:
        raise SystemExit(f"logit files differ in size or are not a multiple of the vocabulary: {a.size} vs {b.size}")
    m = e2e_metrics(a, b, args.vocab)
    res = judge_e2e(m)
    print(f"end to end: {m['n']} positions, rel L2 {m['l2']:.3e}, top-1 agreement {m['top1']:.4f}, mean KL {m['kl']:.3e}")
    for f in res["fails"]:
        print("FAIL:", f)
    print(f"VERDICT: {res['verdict']}")
    return 0 if res["verdict"] == "PASS" else 1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "calibrate"):
        p = sp.add_parser(name)
        p.add_argument("--ckpt", default=None, help="checkpoint directory (shards + config.json); optional only for `check --print-usage`")
        p.add_argument("--dump", required=True)
        p.add_argument("--layers", default=None, help="loaded layer indices to check (default: every dumped layer), e.g. 0-3,5")
        p.add_argument("--n-decode", type=int, default=8, help="the last N tokens are single decode steps, the rest is the prefill (default 8)")
        p.add_argument("--ref-quant", choices=["none", "f32", "f16", "gguf"], default="none",
                       help="none: the checkpoint's own math (measures OUR quantizer); f32 / f16 / gguf: the reference that emulates the --outtype f32 / f16 / q8_0 build (strict pass)")
        p.add_argument("--threads", type=int, default=min(8, os.cpu_count() or 1))
        p.add_argument("--idx-min-vis", type=int, default=IDX_MIN_VIS)
        p.add_argument("--indexer-stats", action="store_true", help="run the ratio-4 layers a second time with the fp4 indexer simulation and report recall / softmax mass")
        p.add_argument("--measure-fp8", action="store_true", help="also measure the effect of the fp8 KV simulation per layer")
        p.add_argument("--feed", choices=["ours", "ref"], default="ours")
        p.add_argument("--act-sim", default="auto", help="the activation simulations of the reference: auto (the ones the dump's build ran with, from its manifest; default) or none | fp8 | fp4 | fp8+fp4, "
                       "which must equal the manifest's")
        if name == "check":
            p.add_argument("--gate", choices=["G1", "G2"], default="G1")
            p.add_argument("--control-dump", default=None)
            p.add_argument("--control-errors", default=None, help="json-out of a G1 run: the control build's per-layer errors (for the G2 ratio)")
            p.add_argument("--corrupt-expert-swap", action="append", default=None, metavar="L:E1:E2",
                           help="RED half: swap w2 of experts E1 and E2 (or top1..top4 = most used) in the reference of loaded layer L; repeat for more pairs (same layer)")
            p.add_argument("--require-strict", default=None, metavar="STRICT.json",
                           help="with --ref-quant none: the json-out of a PASSING strict run of the SAME dump; without it a `none` result can only be QUANTIZER-ONLY (exit 5)")
            p.add_argument("--print-usage", type=int, default=None, metavar="L", help="print the routed-expert usage counts of loaded layer L of the dump and exit")
            p.add_argument("--noise", default=None, help="noise.json of `calibrate`: per-layer limit max(fixed, 1.5 * A_l); the router vs `none` gets a gap bound from it")
            p.add_argument("--noise-key", default=None, help="which A_l: A_f32 | A_f16 (default for G1: the --outtype f16 control build) | A_gguf (default for G2)")
            p.add_argument("--emulation-floor", default=None, metavar="NOISE.json",
                           help="G2 strict: noise.json of `calibrate`: the emulation tightness gate (error <= 0.8 x A_gguf), the ratio note relative to A_gguf / A_f16 and the router near-tie "
                                "bound (1.5 x score perturbation, capped at 1e-2). The per-layer LIMITS stay fixed (no widening)")
            p.add_argument("--json-out", default=None)
        else:
            p.add_argument("--noise-out", default=None)
    p = sp.add_parser("merge")
    p.add_argument("--gate", choices=["G1", "G2"], default="G1")
    p.add_argument("--require-strict", action="append", default=None, metavar="STRICT.json", help="passing strict json-out of the same dump of a `none` run (repeatable)")
    p.add_argument("files", nargs="+")
    p = sp.add_parser("e2e")
    p.add_argument("--ours", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--vocab", type=int, required=True)
    args = ap.parse_args(argv)
    if args.cmd in ("check", "calibrate"):
        torch.set_num_threads(args.threads)
        args.calibrate = args.cmd == "calibrate"
    try:
        return {"check": cmd_check, "calibrate": cmd_calibrate, "e2e": cmd_e2e, "merge": cmd_merge}[args.cmd](args)
    except (ValueError, FileNotFoundError, KeyError) as e:
        print(f"error: {type(e).__name__}: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
