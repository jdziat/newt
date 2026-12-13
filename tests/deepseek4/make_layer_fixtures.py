"""Fixtures for tests/test-deepseek4-layers.cpp: random mHC inputs and the expected outputs from tests/deepseek4/ref_ops.py.

Usage: python -I tests/deepseek4/make_layer_fixtures.py [out_dir]   (default /tmp/dsv4layerfix)
Writes <out_dir>/layer_fixtures.bin (flat little-endian float32) and layer_fixtures.json (name -> {offset, shape}, offsets in
floats) deterministically (fixed seed), and prints the directory: export DSV4_LAYER_FIXTURES=<that directory>.

Two cases: "mild" (comb logits std ~0.3: Sinkhorn rows converge to 1e-5 within 20 iterations) and "wild" (std ~3: only the
columns are tight, the reference ends on a column step). Tensors are stored in the torch row-major layout, which is the ggml
layout with the shape reversed (torch [T, hc, E] == ggml ne {E, hc, T}).
It also prints the float32 (ref_ops) vs float64 (local mirror below) gap per output: the numbers behind the test tolerance.
"""
import importlib.util
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # ref_layers imports ref_ops
import ref_layers  # noqa: E402
spec = importlib.util.spec_from_file_location("ref_ops", os.path.join(HERE, "ref_ops.py"))
ref_ops = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ref_ops)

T, HC, E, ITERS, EPS, NORM_EPS = 5, 4, 64, 20, 1e-6, 1e-6


def hc_pre_ref(x, fn, base, scale):
    """model.py:680-688 with ref_ops.hc_split_sinkhorn. x [T,hc,E] -> y [T,E], post [T,hc], comb [T,hc,hc], pre [T,hc]."""
    flat = x.flatten(1).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + NORM_EPS)
    mixes = F.linear(flat, fn) * rsqrt
    pre, post, comb = ref_ops.hc_split_sinkhorn(mixes, HC, ITERS, EPS, scale, base)
    y = torch.sum(pre.unsqueeze(-1) * x.view(x.shape), dim=1)
    return y, post, comb, pre


def hc_post_ref(sub, residual, post, comb):
    """model.py:690-693. sub [T,E], residual [T,hc,E] -> [T,hc,E]."""
    return post.unsqueeze(-1) * sub.unsqueeze(-2) + torch.sum(comb.unsqueeze(-1) * residual.unsqueeze(-2), dim=1)


def hc_head_ref(x, fn, base, scale):
    """model.py:709-716."""
    flat = x.flatten(1).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + NORM_EPS)
    mixes = F.linear(flat, fn) * rsqrt
    pre = torch.sigmoid(mixes * scale + base) + EPS
    return torch.sum(pre.unsqueeze(-1) * x, dim=1)




def hc_pre_f64(x, fn, base, scale):
    x, fn, base, scale = x.double(), fn.double(), base.double(), scale.double()
    flat = x.flatten(1)
    mixes = F.linear(flat, fn) * torch.rsqrt(flat.square().mean(-1, keepdim=True) + NORM_EPS)
    pre = torch.sigmoid(mixes[:, :HC] * scale[0] + base[:HC]) + EPS
    post = 2 * torch.sigmoid(mixes[:, HC:2 * HC] * scale[1] + base[HC:2 * HC])
    comb = (mixes[:, 2 * HC:].reshape(-1, HC, HC) * scale[2] + base[2 * HC:].view(HC, HC)).softmax(-1) + EPS
    comb = comb / (comb.sum(-2, keepdim=True) + EPS)
    for _ in range(ITERS - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + EPS)
        comb = comb / (comb.sum(-2, keepdim=True) + EPS)
    y = torch.sum(pre.unsqueeze(-1) * x, dim=1)
    return y, post, comb, pre


# Attention, ratio 0 (window only). Tiny dims, every size distinct so a swapped dim fails: n_head 6, o_groups 3 (2 heads per group),
# head_dim 136 (= 128 non-rope dims, two fp8 blocks of 64, + 8 rope dims), q_lora 24, o_lora 10, dim 40, window 16.
ATTN = dict(dim=40, n_head=6, head_dim=136, rope_dim=8, q_lora=24, o_groups=3, o_lora=10, window=16, eps=1e-6, rope_theta=10000.0)
ATTN_PRE_A, ATTN_DEC_A = 8, 12     # prefill 8 then 12 decodes: positions 8..19 cross the window of 16 (ring wraps during decode)
ATTN_PRE_B, ATTN_DEC_B = 200, 10   # prefill 200 (wraps ~12x), then 10 decodes


def attn_weights(g):
    c = ATTN
    r = lambda *s: torch.randn(*s, generator=g)
    hq = c["n_head"] * c["head_dim"]
    return {
        "wq_a": r(c["q_lora"], c["dim"]) / c["dim"] ** 0.5,
        "q_norm": 1.0 + 0.2 * r(c["q_lora"]),
        "wq_b": r(hq, c["q_lora"]) / c["q_lora"] ** 0.5,
        "wkv": r(c["head_dim"], c["dim"]) / c["dim"] ** 0.5,
        "kv_norm": 1.0 + 0.2 * r(c["head_dim"]),
        "attn_sink": 0.5 * r(c["n_head"]),
        "wo_a": r(c["o_groups"] * c["o_lora"], hq // c["o_groups"]) / (hq // c["o_groups"]) ** 0.5,
        "wo_b": r(c["dim"], c["o_groups"] * c["o_lora"]) / (c["o_groups"] * c["o_lora"]) ** 0.5,
    }


ATTN_EPS_BIG = 1e-2   # second config: eps large enough that an eps bug (0, or dropped) moves the output far above the tolerance


def attn_run(ref_fn, x, w, n_pre, n_dec, cfg=None, **kw):
    """prefill x[:n_pre] at start_pos 0, then one decode per remaining token; returns [n_pre + n_dec, dim] (float32 or float64)."""
    st, outs = {}, []
    outs.append(ref_fn(x[None, :n_pre], w, cfg or ATTN, 0, st, **kw)[0])
    for t in range(n_pre, n_pre + n_dec):
        outs.append(ref_fn(x[None, t:t + 1], w, cfg or ATTN, t, st, **kw)[0])
    return torch.cat(outs, 0)


def attn_fixtures(put, gaps, g, fixt):
    w = attn_weights(g)
    for k, v in w.items():
        put(f"attn.{k}", v)
    xs = torch.randn(ATTN_PRE_B + ATTN_DEC_B, ATTN["dim"], generator=g)
    put("attn.x", xs)
    w1 = dict(w)
    w1["attn_sink"] = w["attn_sink"] + 1.0
    # A: prefill 8 + 12 decodes; B: prefill 200 + 10 decodes (the C++ test also feeds B in ubatches of 8 / 200 / 1)
    for tag, n_pre, n_dec in (("a", ATTN_PRE_A, ATTN_DEC_A), ("b", ATTN_PRE_B, ATTN_DEC_B)):
        o = attn_run(ref_layers.ref_attn_ratio0, xs, w, n_pre, n_dec)
        put(f"attn.out_{tag}", o)
        o64 = attn_run(ref_layers.ref_attn_ratio0_f64, xs.double(), w, n_pre, n_dec)
        gaps[f"attn.out_{tag} (f32 vs f64)"] = float((o.double() - o64).abs().max() / o64.abs().max())
        put(f"attn.out_{tag}_sink1", attn_run(ref_layers.ref_attn_ratio0, xs, w1, n_pre, n_dec))
        put(f"attn.out_{tag}_eps", attn_run(ref_layers.ref_attn_ratio0, xs, w, n_pre, n_dec, cfg=dict(ATTN, eps=ATTN_EPS_BIG)))
        gaps[f"attn.out_{tag} eps 1e-2 vs 1e-6 (REL)"] = float((fixt(f"attn.out_{tag}_eps") - o).abs().max() / o.abs().max())
        for rs, nm in ((True, "ue8m0 round_scale"), (False, "non-rounded scale")):
            o8 = attn_run(ref_layers.ref_attn_ratio0, xs, w, n_pre, n_dec, fp8_sim_kv=True, fp8_round_scale=rs)
            gaps[f"attn.out_{tag} fp8_sim_kv {nm} vs none (max|d|/max|ref|)"] = float((o8 - o).abs().max() / o.abs().max())
            gaps[f"attn.out_{tag} fp8_sim_kv {nm} vs none (rms rel)"] = float((o8 - o).square().mean().sqrt() / o.square().mean().sqrt())
    # the activation-quantization simulation ON (Task 9C): the graph's fp8 KV simulation (nope dims, after RoPE, before the window cache / attention)
    for tag, n_pre, n_dec in (("a", ATTN_PRE_A, ATTN_DEC_A), ("b", ATTN_PRE_B, ATTN_DEC_B)):
        o8 = attn_run(ref_layers.ref_attn_ratio0, xs, w, n_pre, n_dec, fp8_sim_kv=True)
        put(f"sim.attn.out_{tag}_fp8", o8)
        o = fixt(f"attn.out_{tag}")
        gaps[f"sim.attn.out_{tag} fp8 effect (max|d|/max|ref|)"] = float((o8 - o).abs().max() / o.abs().max())
    # the reference's own decode ring vs one big prefill (the C++ test relies on prefill(N) == prefill(k) + decodes)
    full = ref_layers.ref_attn_ratio0(xs[None, :ATTN_PRE_A + ATTN_DEC_A], w, ATTN, 0, {})[0]
    gaps["attn ref self-consistency: prefill(20) vs prefill(8)+12 decodes"] = float(
        (full - attn_run(ref_layers.ref_attn_ratio0, xs, w, ATTN_PRE_A, ATTN_DEC_A)).abs().max() / full.abs().max())


# Compressed layers. Same attention dims as ATTN, compress_rope_theta + YaRN (tiny original_seq_len so the ramp is non-trivial over the 4 rope
# pairs), window 16 (the ring wraps), ratio 4 (overlap Compressor + Indexer) and ratio 128. Indexer: 5 heads x 32 dims (power of 2 for the
# Hadamard), top-k 4 (entries > top-k in the long streams, entries < top-k in the short ones). All sizes distinct from the attention dims.
CATTN = dict(ATTN, rope_theta=160000.0, yarn=dict(orig=256, factor=16.0, beta_fast=32.0, beta_slow=1.0), max_seq=512,
             idx_heads=5, idx_dim=32, idx_topk=4)
R4_STREAMS = [(200, 10), (3, 9), (4, 8), (5, 12), (7, 6), (202, 12)]       # (prefill, decodes); remainders 0, 3, 0, 1, 3, 2 mod 4
R128_STREAMS = [(300, 10), (3, 9), (127, 5), (129, 4), (130, 3), (256, 4)]  # block boundary 127 -> 128 crossed in decode, prefill, ...
K512_STREAM = (160, 6)                                                     # idx_topk 512 with 40 entries (Review Focus 3)


def comp_weights(g, ratio):
    c = CATTN
    r = lambda *s: torch.randn(*s, generator=g)
    w = attn_weights(g)
    hd, dim, coff = c["head_dim"], c["dim"], 2 if ratio == 4 else 1
    w["comp"] = {"wkv": r(coff * hd, dim) / dim ** 0.5, "wgate": 1.5 * r(coff * hd, dim) / dim ** 0.5, "ape": r(ratio, coff * hd),
                 "norm": 1.0 + 0.2 * r(hd)}
    if ratio == 4:
        ih, idm, ql = c["idx_heads"], c["idx_dim"], c["q_lora"]
        w["idx"] = {"wq_b": r(ih * idm, ql) / ql ** 0.5, "weights_proj": r(ih, dim) / dim ** 0.5,
                    "comp": {"wkv": r(2 * idm, dim) / dim ** 0.5, "wgate": 1.5 * r(2 * idm, dim) / dim ** 0.5, "ape": r(4, 2 * idm),
                             "norm": 1.0 + 0.2 * r(idm)}}
    return w


def put_weights(put, fam, w):
    for k, v in w.items():
        if k in ("comp", "idx"):
            continue
        put(f"{fam}.{k}", v)
    for k, v in w["comp"].items():
        put(f"{fam}.comp.{k}", v)
    if "idx" in w:
        for k in ("wq_b", "weights_proj"):
            put(f"{fam}.idx.{k}", w["idx"][k])
        for k, v in w["idx"]["comp"].items():
            put(f"{fam}.idx.comp.{k}", v)


def to64(w):
    return {k: (to64(v) if isinstance(v, dict) else v.double()) for k, v in w.items()}


def compressed_fixtures(put, gaps, g):
    c = CATTN
    for fam, ratio, streams in (("r4", 4, R4_STREAMS), ("r128", 128, R128_STREAMS)):
        cfg = dict(c, ratio=ratio)
        w = comp_weights(g, ratio)
        put_weights(put, fam, w)
        n_tot = max(a + b for a, b in streams)
        xs = torch.randn(n_tot, c["dim"], generator=g)
        put(f"{fam}.x", xs)
        for i, (n_pre, n_dec) in enumerate(streams):
            o, st = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xs, w, cfg, n_pre, n_dec)
            put(f"{fam}.s{i}.out", o)
            n_ent = (n_pre + n_dec) // ratio
            put(f"{fam}.s{i}.comp", st["comp"].kv_cache[0, :max(n_ent, 1)].clone())
            if ratio == 4:
                put(f"{fam}.s{i}.idxcomp", st["indexer"].comp.kv_cache[0, :max(n_ent, 1)].clone())
            if i == 0:
                o64, _ = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xs.double(), to64(w), cfg, n_pre, n_dec)
                gaps[f"{fam}.s0.out (f32 vs f64)"] = float((o.double() - o64).abs().max() / o64.abs().max())
        # prefill/decode self-consistency of the reference itself: one-shot prefill of 30 / 210 tokens vs prefill 5 + decodes
        n_self = 30 if ratio == 4 else 300
        full, _ = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xs, w, cfg, n_self, 0)
        dec, _ = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xs, w, cfg, 5, n_self - 5)
        gaps[f"{fam} ref self-consistency: prefill({n_self}) vs prefill(5)+decodes"] = float((full - dec).abs().max() / full.abs().max())
        # eps stress (1e-2 everywhere) on stream 0
        n_pre, n_dec = streams[0]
        oe, _ = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xs, w, dict(cfg, eps=ATTN_EPS_BIG), n_pre, n_dec)
        put(f"{fam}.s0.out_eps", oe)
        gaps[f"{fam}.s0 eps 1e-2 vs 1e-6 (REL)"] = float((oe - fixt_get(put, f"{fam}.s0.out")).abs().max() / fixt_get(put, f"{fam}.s0.out").abs().max())
        # the simulations ON (Task 9C), streams 0 and 3: fp8 (KV nope dims + compressed entries), fp4 (indexer q + keys; ratio 4 only), both.
        # Two weight families: the plain one (Gaussian) and "<fam>p", whose kv / compressor norm weights are 1 on the first 32 channels and 2^6 on the next 32
        # of every 64 (the two halves of an fp8 block differ by 64x, so a block of 32 or a block of 128 is a DIFFERENT function; on Gaussian data it is the same
        # function for all but ~7 percent of the blocks)
        modes = {"fp8": dict(fp8_sim_kv=True)} if ratio == 128 else {"fp8": dict(fp8_sim_kv=True), "fp4": dict(fp4=True), "both": dict(fp8_sim_kv=True, fp4=True)}
        wp = dict(w)
        pat = torch.where((torch.arange(c["head_dim"]) // 32) % 2 == 1, 64.0, 1.0)
        wp["kv_norm"] = w["kv_norm"] * pat
        wp["comp"] = dict(w["comp"], norm=w["comp"]["norm"] * pat)
        put_weights(put, f"{fam}p", wp)
        put(f"{fam}p.x", xs)
        for famk, wk in ((fam, w), (f"{fam}p", wp)):
            for si in (0, 3):
                n_pre_s, n_dec_s = streams[si]
                n_ent_s = (n_pre_s + n_dec_s) // ratio
                base_o = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xs, wk, cfg, n_pre_s, n_dec_s)[0]
                for tag, kw in modes.items():
                    os_, sts = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xs, wk, cfg, n_pre_s, n_dec_s, **kw)
                    put(f"sim.{famk}.{tag}.s{si}.out", os_)
                    put(f"sim.{famk}.{tag}.s{si}.comp", sts["comp"].kv_cache[0, :max(n_ent_s, 1)].clone())
                    if ratio == 4:
                        put(f"sim.{famk}.{tag}.s{si}.idxcomp", sts["indexer"].comp.kv_cache[0, :max(n_ent_s, 1)].clone())
                    put(f"sim.{famk}.{tag}.s{si}.base", base_o)
                    gaps[f"sim.{famk}.s{si} {tag} effect on the layer output (max|d|/max|ref|)"] = float((os_ - base_o).abs().max() / base_o.abs().max())
        # sink + 1
        w1 = dict(w)
        w1["attn_sink"] = w["attn_sink"] + 1.0
        put(f"{fam}.s0.out_sink1", ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xs, w1, cfg, n_pre, n_dec)[0])
        # window-only reduction of the first 3 tokens (Review Focus 1): the same layer with no compressed entry
        win3 = ref_layers.ref_attn_ratio0_yarn(xs[None, :3], w, cfg, 3)[0]
        put(f"{fam}.winonly3", win3)
        if ratio == 4:
            # one-shot prefill dumps: indexer scores and top-k for the unit tests (tie-free Gaussian data)
            for tag, topk, n_pre, n_dec in (("", c["idx_topk"], 210, 0), ("k512", 512, *K512_STREAM)):
                cfgk = dict(cfg, idx_topk=topk)
                xk = xs if tag == "" else torch.randn(K512_STREAM[0] + K512_STREAM[1], c["dim"], generator=g)
                if tag:
                    put(f"{fam}.{tag}.x", xk)
                ok, stk = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xk, w, cfgk, n_pre, n_dec)
                if tag:
                    put(f"{fam}.{tag}.out", ok)
                    put(f"{fam}.{tag}.comp", stk["comp"].kv_cache[0, :(n_pre + n_dec) // 4].clone())
                _, st1 = ref_layers.compressed_stream(ref_layers.ref_attn_compressed, xk, w, cfgk, n_pre, 0)
                sc = st1["indexer"].last_score[0]
                tk = st1["indexer"].last_topk[0].clone()
                valid = tk < (torch.arange(1, n_pre + 1).unsqueeze(1) // 4)
                pre_ = f"{fam}.{tag}" if tag else fam
                put(f"{pre_}.scores", sc)
                put(f"{pre_}.topk", torch.where(valid, tk, torch.full_like(tk, -1)).float())
    return


def topk_sets(idx, n_tok, ratio=4):
    """idx [n_tok, k] raw top-k indices -> list of sets of the VALID (complete) entries."""
    return [set(i for i in idx[t].tolist() if i < (t + 1) // ratio) for t in range(n_tok)]


def indexer_quant_effects(gaps):
    """Measured effect of the indexer's Hadamard rotation and fp4 simulation (model.py:419-422, 374-376) on the selected top-k set.
    The Hadamard is orthogonal: relu(q.k) is unchanged when BOTH q and k are rotated (float rounding only), so on its own it cannot move the
    top-k; it only changes what the fp4 simulation sees. fp4 simulation (per 32-block power-of-two scale, e2m1 grid) is the part that moves it."""
    g = torch.Generator().manual_seed(99)
    for tag, dim, ql, nh, dh, rd, ntok, topk in (("tiny (32-dim indexer, top-4)", 40, 24, 5, 32, 8, 210, 4),
                                                  ("model-like (128-dim, 8 heads, top-32 of 256)", 64, 48, 8, 128, 64, 1024, 32)):
        cfg = dict(rope_dim=rd, idx_heads=nh, idx_dim=dh, idx_topk=topk, eps=1e-6)
        r = lambda *s: torch.randn(*s, generator=g)
        w = {"wq_b": r(nh * dh, ql) / ql ** 0.5, "weights_proj": r(nh, dim) / dim ** 0.5,
             "comp": {"wkv": r(2 * dh, dim) / dim ** 0.5, "wgate": 1.5 * r(2 * dh, dim) / dim ** 0.5, "ape": r(4, 2 * dh), "norm": 1.0 + 0.2 * r(dh)}}
        x, qr = r(1, ntok, dim), r(1, ntok, ql)
        freqs = ref_layers.freqs_cis_table(rd, ntok, 160000.0, dict(orig=256, factor=16.0, beta_fast=32.0, beta_slow=1.0))
        res = {}
        for fp4 in (False, True):
            ix = ref_layers.RefIndexer(w, cfg, freqs, torch.float32, ntok // 4, fp4)
            ix.forward(x, qr, 0, 0)
            res[fp4] = (ix.last_topk[0].clone(), ix.last_score[0].clone())
        a, b = topk_sets(res[False][0], ntok), topk_sets(res[True][0], ntok)
        tot = sum(len(v) for v in a)
        lost = sum(len(u - v) for u, v in zip(a, b))
        full = [t for t in range(ntok) if (t + 1) // 4 > topk]
        lost_full = sum(len(a[t] - b[t]) for t in full)
        tot_full = sum(len(a[t]) for t in full)
        gaps[f"indexer fp4 sim, {tag}: top-k entries lost, all queries"] = lost / tot
        gaps[f"indexer fp4 sim, {tag}: top-k entries lost, queries with entries > top-k"] = lost_full / max(tot_full, 1)
        # Hadamard on both sides vs off both sides: score invariance (float rounding only)
        c_off = ref_layers.rotate_activation
        try:
            ref_layers.rotate_activation = lambda t: t
            ix0 = ref_layers.RefIndexer(w, cfg, freqs, torch.float32, ntok // 4, False)
            ix0.forward(x, qr, 0, 0)
        finally:
            ref_layers.rotate_activation = c_off
        sc_on, sc_off = res[False][1], ix0.last_score[0]
        fin = torch.isfinite(sc_on)
        gaps[f"indexer Hadamard on vs off (both q and k), {tag}: max score diff / max|score|"] = float((sc_on[fin] - sc_off[fin]).abs().max() / sc_on[fin].abs().max())
        gaps[f"indexer Hadamard on vs off, {tag}: selected sets equal"] = float(topk_sets(ix0.last_topk[0], ntok) == a)


def fixt_get(put, name):
    return torch.from_numpy(put.arrays[put.names.index(name)]).reshape(-1, ATTN["dim"])


def e4m3_values():
    """every finite non-negative e4m3fn value (0 .. 448, 127 codes), ascending"""
    v = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    v = v[torch.isfinite(v) & (v >= 0)]
    return torch.unique(v)


def actq_edge_cases(mode, block):
    """[n, block] float32 rows covering the corners of the fp8 (mode 0) / fp4 (mode 1) kernels: zeros, negative zero, amax at / below the floor, amax = max * 2^j
    (the float32 rounding of amax * (1/max) decides the rounded scale), exact rounding ties at scale 1, subnormals, huge values, NaN / Inf."""
    g = torch.Generator().manual_seed(77 + mode)
    mx = 448.0 if mode == 0 else 6.0
    floor = 1e-4 if mode == 0 else 6 * 2.0 ** -126
    codes = e4m3_values() if mode == 0 else torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    mids = (codes[1:] + codes[:-1]) / 2                         # exact ties between neighbouring codes (representable in float32)
    rows = []
    def row(vals):
        r = torch.zeros(block)
        vals = torch.as_tensor(vals, dtype=torch.float32).flatten()[:block]
        r[:len(vals)] = vals
        rows.append(r)
    row([])                                                      # zeros
    row([-0.0, 0.0, -0.0])                                       # signed zeros
    for chunk in torch.cat([mids, -mids]).split(block - 1):      # every tie at scale 1 (an element equal to max pins amax)
        row(torch.cat([torch.tensor([mx]), chunk]))
    for j in range(-24, 25):                                     # amax = max * 2^j: the scale is 2^j or 2^(j+1) depending on the float32 product
        r = torch.randn(block, generator=g) * mx * 2.0 ** j * 0.3
        r[0] = mx * 2.0 ** j
        rows.append(r)
    for a in (floor * 0.5, floor, floor * 1.0000001, floor * 3):  # amax around the floor
        r = torch.randn(block, generator=g)
        rows.append(r / r.abs().max() * a)
    row([1e-40, -3e-41, 1e-45, 0.0, 1e-38])                      # subnormal inputs (amax -> floor)
    row([3e38, -3e38, 1.0, 0.5])                                 # huge values
    row([float("nan"), 1.0, -2.0, float("inf"), 0.5, -float("inf")])   # non-finite elements pass through, the others use the finite amax
    row([float("nan")] * block)                                  # all NaN
    for _ in range(8):                                           # the two halves of a block differ by 2^12 in scale: a block of half the size is a different function
        r = torch.randn(block, generator=g)
        r[block // 2:] *= 4096.0
        rows.append(r)
    for sc in (1e-6, 1e-3, 1.0, 1e3, 1e6):                       # random blocks of ordinary scales
        for _ in range(4):
            rows.append(torch.randn(block, generator=g) * sc * torch.exp(torch.randn(block, generator=g)))
    return torch.stack(rows)


def actq_fixtures(put, gaps):
    for mode, block, name in ((0, 64, "fp8"), (1, 32, "fp4")):
        x = actq_edge_cases(mode, block)
        put(f"actq.{name}.in", x)
        if mode == 0:
            put("actq.fp8.out", ref_layers.act_quant_sim(x, block, True))
            put("actq.fp8.out_nors", ref_layers.act_quant_sim(x, block, False))
            gaps["actq fp8 rounded vs non-rounded scale differ in n elements"] = float((ref_layers.act_quant_sim(x, block, True) != ref_layers.act_quant_sim(x, block, False)).sum())
        else:
            put("actq.fp4.out", ref_layers.fp4_sim(x, block))


def q8emu_fixtures(put, gaps):
    """Task 9C (a): the activation / weight quantization the `gguf` reference emulates, against what ggml's CPU mul_mat does with the same bytes. Random (tie-free) data:
    y = q8_act(x) @ q8(W)^T (Q8_0 weight: quantize_row_q8_0 on the activation, scale stored as F16), F16 weight (activation rounded to F16), MXFP4 weight (activation
    quantized to Q8_0). x rows have very different scales so the F16 rounding of the block scale matters (it is ~2.4e-4 of the output when forgotten)."""
    g = torch.Generator().manual_seed(4711)
    T, K, N = 40, 192, 48
    x = torch.randn(T, K, generator=g) * torch.exp(2.0 * torch.randn(T, 1, generator=g))
    w = torch.randn(N, K, generator=g) / K ** 0.5
    wq = ref_layers._q8_round(w)
    put("q8emu.x", x)
    put("q8emu.w", w)
    put("q8emu.y", (ref_layers.q8_act(x).double() @ wq.double().T).float())
    # what a reference that forgot the F16 scale of the activation block would give (the mutation the test must see)
    sh = x.reshape(-1, K // 32, 32)
    d = sh.abs().amax(-1, keepdim=True) / 127
    nof16 = (torch.round(sh * torch.where(d != 0, 1 / d, torch.zeros_like(d))) * d).reshape(T, K)
    gaps["q8emu: y without the F16 scale of the activation block, vs y (max|d|/max|y|)"] = float(((nof16.double() @ wq.double().T) - (ref_layers.q8_act(x).double() @ wq.double().T)).abs().max() /
                                                                                                  (ref_layers.q8_act(x).double() @ wq.double().T).abs().max())
    gaps["q8emu: y without any activation quantization, vs y (max|d|/max|y|)"] = float(((x.double() @ wq.double().T) - (ref_layers.q8_act(x).double() @ wq.double().T)).abs().max() /
                                                                                       (ref_layers.q8_act(x).double() @ wq.double().T).abs().max())
    # F16 weight (row length not a multiple of 32: 144), F32 activation -> F16
    K2 = 144
    x2 = torch.randn(T, K2, generator=g) * torch.exp(torch.randn(T, 1, generator=g))
    w2 = torch.randn(N, K2, generator=g) / K2 ** 0.5
    put("q8emu.f16.x", x2)
    put("q8emu.f16.w", w2)
    put("q8emu.f16.y", (x2.half().float().double() @ w2.half().float().double().T).float())
    # MXFP4 weight: values exactly representable (e2m1 levels x 2^k per block of 32, every block pins its amax with a 6 * 2^k element), activation -> Q8_0
    lv = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    codes = torch.randint(0, 8, (N, K // 32, 32), generator=g)
    codes[..., 0] = 7
    sgn = torch.where(torch.rand(N, K // 32, 32, generator=g) < 0.5, -1.0, 1.0)
    ex = torch.randint(-4, 3, (N, K // 32, 1), generator=g).float()
    wm = (lv[codes] * sgn * torch.pow(2.0, ex)).reshape(N, K)
    put("q8emu.mx.w", wm)
    put("q8emu.mx.y", (ref_layers.q8_act(x).double() @ wm.double().T).float())


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/dsv4layerfix"
    os.makedirs(out_dir, exist_ok=True)
    g = torch.Generator().manual_seed(20261120)
    rnd = lambda *s: torch.randn(*s, generator=g)
    names, arrays = [], []

    def put(name, t):
        names.append(name)
        arrays.append(t.detach().contiguous().float().numpy().reshape(-1))
        index[name] = {"shape": list(t.shape)}

    index = {}
    mix_hc = (2 + HC) * HC
    K = HC * E
    gaps = {}
    for case, logit_std in (("mild", 0.3), ("wild", 3.0)):
        x = 2.0 * rnd(T, HC, E) + 0.3
        fn = rnd(mix_hc, K) * (logit_std / K ** 0.5)
        base = rnd(mix_hc) * logit_std
        scale = torch.tensor([0.9, 0.7, 1.1])
        sub = rnd(T, E)
        y, post, comb, pre = hc_pre_ref(x, fn, base, scale)
        out = hc_post_ref(sub, x, post, comb)
        for k, v in (("x", x), ("fn", fn), ("base", base), ("scale", scale), ("sub", sub),
                     ("y", y), ("post", post), ("comb", comb), ("pre", pre), ("out", out)):
            put(f"{case}.{k}", v)
        y64, post64, comb64, pre64 = hc_pre_f64(x, fn, base, scale)
        out64 = hc_post_ref(sub.double(), x.double(), post64, comb64)
        for k, a, b in (("y", y, y64), ("post", post, post64), ("comb", comb, comb64), ("pre", pre, pre64), ("out", out, out64)):
            gaps[f"{case}.{k}"] = float((a.double() - b).abs().max() / b.abs().max())
    # head: fn [hc, hc*E], base [hc], scale [1]
    xh = 2.0 * rnd(T, HC, E) + 0.3
    fnh = rnd(HC, K) * (1.0 / K ** 0.5)
    baseh = rnd(HC) * 0.5
    scaleh = torch.tensor([0.8])
    yh = hc_head_ref(xh, fnh, baseh, scaleh)
    for k, v in (("x", xh), ("fn", fnh), ("base", baseh), ("scale", scaleh), ("y", yh)):
        put(f"head.{k}", v)
    flat64 = xh.double().flatten(1)
    m64 = F.linear(flat64, fnh.double()) * torch.rsqrt(flat64.square().mean(-1, keepdim=True) + NORM_EPS)
    yh64 = torch.sum((torch.sigmoid(m64 * scaleh.double() + baseh.double()) + EPS).unsqueeze(-1) * xh.double(), dim=1)
    gaps["head.y"] = float((yh.double() - yh64).abs().max() / yh64.abs().max())

    put.arrays, put.names = arrays, names
    attn_fixtures(put, gaps, g, lambda n: torch.from_numpy(arrays[names.index(n)]).reshape(-1, ATTN["dim"]))

    compressed_fixtures(put, gaps, g)
    indexer_quant_effects(gaps)
    actq_fixtures(put, gaps)
    q8emu_fixtures(put, gaps)

    off = 0
    for n, a in zip(names, arrays):
        index[n]["offset"] = off
        off += a.size
    np.concatenate(arrays).astype("<f4").tofile(os.path.join(out_dir, "layer_fixtures.bin"))
    with open(os.path.join(out_dir, "layer_fixtures.json"), "w") as f:
        json.dump({"T": T, "hc": HC, "E": E, "iters": ITERS, "eps": EPS, "norm_eps": NORM_EPS, "attn": dict(ATTN, pre_a=ATTN_PRE_A, dec_a=ATTN_DEC_A, pre_b=ATTN_PRE_B, dec_b=ATTN_DEC_B),
                   "cattn": dict(CATTN, r4_streams=R4_STREAMS, r128_streams=R128_STREAMS, k512_stream=list(K512_STREAM)), "tensors": index}, f, indent=1)
    print("float32 (ref_ops) vs float64 gap, max|a-b|/max|b|:")
    for k, v in gaps.items():
        print(f"  {k:12s} {v:.3e}")
    print(out_dir)


if __name__ == "__main__":
    main()
