#!/usr/bin/env python3
"""DFlash train↔inference parity test.

Loads the EXACT inputs the C++ dflash-calibrate ran on (dumped via
DFLASH_DEBUG_DUMP=1) and runs a NumPy reproduction of the training forward
graph. Then compares the output logits with what C++ produced. If they
match, we have train↔inference parity. If they diverge, there is a bug.

Inputs (all in /tmp from a calibrate run with DFLASH_DEBUG_DUMP=1):
  - dflash_cpp_features.bin     [n_ctx, feat_dim] float32
  - dflash_cpp_positions.bin    [n_ctx] int32
  - dflash_cpp_block_tokens.bin [block_size] llama_token (int32)
  - dflash_cpp_logits.bin       [block_size, n_vocab] float32

Usage:
  python3 scripts/dflash-parity-test.py \
    --dflash-model /path/to/models/dflash-gemma4-l45-v2.e1s2000.gguf \
    --target-model /path/to/models/gemma4-31b/gemma-4-31B-it-Q8_0.gguf
"""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf  # noqa: E402


def _dequant_q8_0(raw_bytes, shape):
    block_size = 32
    bpb = 34
    n_elements = int(np.prod(shape))
    n_blocks = n_elements // block_size
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)[: n_blocks * bpb].reshape(n_blocks, bpb)
    scales = np.frombuffer(arr[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales[:, None]).reshape(shape).astype(np.float32)


def load_dflash(path):
    reader = gguf.GGUFReader(path)
    meta = {}
    for field in reader.fields.values():
        if field.name.startswith("dflash"):
            parts = field.parts
            if parts:
                v = parts[-1]
                if hasattr(v, "__len__") and len(v) == 1:
                    v = v[0]
                meta[field.name] = v
    weights = {}
    for t in reader.tensors:
        if t.tensor_type != 0:
            continue
        data = np.frombuffer(t.data, dtype=np.float32).copy()
        if len(t.shape) >= 2:
            # gguf ne order reversed -> numpy row-major shape
            # (mind the col-major reshape trap: see dflash-parity-validator.md)
            data = data.reshape(tuple(int(d) for d in t.shape)[::-1])
        weights[t.name] = data
    return meta, weights


def load_target(path):
    reader = gguf.GGUFReader(path)
    out = {}
    for t in reader.tensors:
        if t.name not in ("token_embd.weight", "output_norm.weight"):
            continue
        if t.tensor_type == 0:
            data = np.frombuffer(t.data, dtype=np.float32).copy()
        elif t.tensor_type == 1:
            data = np.frombuffer(t.data, dtype=np.float16).astype(np.float32)
        elif t.tensor_type == 8:
            data = _dequant_q8_0(t.data, list(t.shape)[::-1])
        else:
            continue
        if len(t.shape) == 2:
            data = data.reshape(t.shape[1], t.shape[0])
        out[t.name] = data
        print(f"  loaded target {t.name}: shape={data.shape}")
    return out


def rms_norm(x, weight, eps):
    """Last-axis RMSNorm."""
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * weight


def silu(x):
    return x / (1.0 + np.exp(-x))


def apply_rope(x, positions, theta):
    """RoPE on x of shape [n_heads, n_pos, head_dim] using ggml NORMAL mode.

    ggml_rope_ext mode=0 (NORMAL) rotates pairs (2k, 2k+1) for k in [0, head_dim/2).
    """
    n_heads, n_pos, head_dim = x.shape
    assert head_dim % 2 == 0
    out = x.copy()
    half = head_dim // 2
    idxs = np.arange(half)
    freqs = 1.0 / (theta ** (2.0 * idxs / head_dim))
    for p in range(n_pos):
        pos = positions[p]
        cos = np.cos(pos * freqs)
        sin = np.sin(pos * freqs)
        x0 = x[:, p, 0::2]
        x1 = x[:, p, 1::2]
        out[:, p, 0::2] = x0 * cos - x1 * sin
        out[:, p, 1::2] = x0 * sin + x1 * cos
    return out


def dflash2_conv(x, dynamic, base, side, kernel, group_size):
    """Causal depthwise dynamic conv (DFlash2, upstream b10f9ca58).

    x:       [n_embd, n_tokens]
    dynamic: [2*kernel*n_groups, n_tokens] (conv_proj @ normed input)
    base:    numpy (2, kernel, n_embd) — gguf ne [n_embd, kernel, 2] reversed
    out[c, t] = sum_tap (base[side, tap, c] + dynamic[g + n_groups*tap + n_groups*kernel*side, t])
                * x[c, t-tap]   (zero-padded at block start), g = c // group_size
    """
    n_embd, n_tokens = x.shape
    n_groups = n_embd // group_size
    out = np.zeros_like(x)
    for t in range(n_tokens):
        for tap in range(kernel):
            if t - tap < 0:
                continue
            g = np.arange(n_embd) // group_size
            w = base[side, tap, :] + dynamic[g + n_groups * tap + n_groups * kernel * side, t]
            out[:, t] += w * x[:, t - tap]
    return out


def dflash2_selector(logits_bs, hidden_bs, block_tokens, weights, top_k):
    """Selector lattice. logits_bs: [block, n_vocab]; hidden_bs: [block, n_embd].

    Returns (ids [block, top_k], scores [block, top_k, top_k]) with
    scores[pos, prev_slot, next_slot]; pos 0 rows are zeros/unused.
    Candidate order is canonical descending — the C++ ggml_top_k order may
    differ, so compare id SETS and walked token sequences, not raw rows.
    """
    prev_cb = weights["dflash.selector_predecessor.weight"]  # (n_vocab, rank)
    next_cb = weights["dflash.selector_successor.weight"]    # (n_vocab, rank)
    hid_prj = weights["dflash.selector_hidden.weight"]       # (rank, n_embd)

    block, n_vocab = logits_bs.shape
    ids = np.zeros((block, top_k), dtype=np.int64)
    scores = np.zeros((block, top_k, top_k), dtype=np.float32)

    gate = hidden_bs @ hid_prj.T  # [block, rank]

    for p in range(1, block):
        ids[p] = np.argsort(logits_bs[p])[::-1][:top_k]
    for p in range(1, block):
        prev_ids = np.full(top_k, block_tokens[0], dtype=np.int64) if p == 1 else ids[p - 1]
        for ps in range(top_k):
            cond = prev_cb[prev_ids[ps]] * gate[p]                     # [rank]
            scores[p, ps, :] = next_cb[ids[p]] @ cond + logits_bs[p, ids[p]]
    return ids, scores


def dflash2_walk(ids, scores, p_min, n_min):
    """Greedy lattice walk (mirror of llama_dflash2_walk_lattice)."""
    block = ids.shape[0]
    top_k = ids.shape[1]
    out = []
    pred = 0
    for i in range(1, block):
        s = scores[i, pred, :]
        pred = int(np.argmax(s))
        if p_min > 0.0:
            if 1.0 / np.exp(s - s[pred]).sum() < p_min:
                break
        out.append(int(ids[i, pred]))
    if len(out) < n_min:
        out = []
    return out


def cpp_lattice_to_ids_scores(lattice, n_embd, top_k, block):
    """Unpack the C++ packed lattice [block, n_embd] rows."""
    ids = np.zeros((block, top_k), dtype=np.int64)
    scores = np.zeros((block, top_k, top_k), dtype=np.float32)
    for p in range(1, block):
        row = lattice[p]
        ids[p] = row[:top_k].astype(np.int64)
        scores[p] = row[top_k:top_k + top_k * top_k].reshape(top_k, top_k)
    return ids, scores


def forward(features, positions_ctx, block_tokens, weights, meta, tok_embd, out_norm_lm):
    """Mirror tools/dflash-train/main.cpp build forward graph exactly."""
    n_embd = int(meta["dflash.hidden_size"])
    n_head = int(meta["dflash.n_head"])
    n_head_kv = int(meta["dflash.n_head_kv"])
    n_decoder = int(meta["dflash.n_decoder_layers"])
    n_feat_layers = int(meta["dflash.n_feature_layers"])
    block_size = int(meta["dflash.block_size"])
    head_dim = n_embd // n_head
    norm_eps = float(meta["dflash.norm_eps"])
    rope_theta = float(meta["dflash.rope_theta"])
    has_qk_norm = bool(meta.get("dflash.has_qk_norm", False))
    has_hidden_norm = bool(meta.get("dflash.has_hidden_norm", False))
    zero_future = bool(meta.get("dflash.zero_future_embs", False))
    mask_token = int(meta.get("dflash.mask_token_id", 0))

    # DFlash2 (selector) — gated exactly like the C++ loader
    is_dflash2 = "dflash.selector_hidden.weight" in weights
    conv_kernel = int(meta.get("dflash.conv_kernel_size", 0))
    conv_group = int(meta.get("dflash.conv_group_size", 0))
    logit_scale = float(meta.get("dflash.logit_scale", 0.0))
    softcap = float(meta.get("dflash.final_logit_softcapping", 0.0))
    if is_dflash2:
        print(f"  DFlash2: conv kernel={conv_kernel} group={conv_group} "
              f"logit_scale={logit_scale} softcap={softcap}")

    n_ctx = features.shape[0]
    feat_dim = n_feat_layers * n_embd
    assert features.shape == (n_ctx, feat_dim), f"got {features.shape}"

    print(f"\n[Python forward]")
    print(f"  n_ctx={n_ctx} block_size={block_size} n_decoder={n_decoder}")
    print(f"  n_head={n_head} n_head_kv={n_head_kv} head_dim={head_dim}")
    print(f"  has_qk_norm={has_qk_norm} has_hidden_norm={has_hidden_norm} zero_future_embs={zero_future}")
    print(f"  block_tokens={block_tokens.tolist()}")
    print(f"  ctx positions={positions_ctx.tolist()}")

    # ---- FC + hidden_norm ----
    fc_w = weights["dflash.fc.weight"]  # [n_embd, feat_dim]
    fused = fc_w @ features.T  # [n_embd, n_ctx]
    if has_hidden_norm:
        hn = weights["dflash.hidden_norm.weight"]
        fused = rms_norm(fused.T, hn, norm_eps).T
    print(f"  fused: shape={fused.shape} mean={fused.mean():.4f} std={fused.std():.4f}")
    print(f"  fused[:8, 0] = {fused[:8, 0]}")

    # ---- block embeddings + fused broadcast ----
    block_embs = np.zeros((n_embd, block_size), dtype=np.float32)
    if zero_future:
        block_embs[:, 0] = tok_embd[block_tokens[0]]
    else:
        for i in range(block_size):
            block_embs[:, i] = tok_embd[block_tokens[i]]

    # The training graph adds fused (broadcast across block) to block_embs.
    # With n_ctx > 1 we'd average — but training uses n_ctx=ctx_len so each
    # context token feeds its own KV slot; the block tokens get their own
    # embedding. Look at the training code: block_embs are NOT summed with
    # fused, they go through their own pre-norm. Re-check.
    #
    # Reading dflash-train: x = block_embs (no add of fused). Context is fed
    # in as its own KV via per-layer projection from `fused`. Block tokens
    # are queries that attend over context+block.
    x = block_embs  # [n_embd, block_size]

    kv_len = n_ctx + block_size
    pos_q = np.arange(n_ctx, n_ctx + block_size, dtype=np.int32)  # block at [ctx_len, ...)
    pos_kv = np.concatenate([positions_ctx, pos_q])  # [ctx_len positions then block positions]
    print(f"  pos_q={pos_q.tolist()}")
    print(f"  pos_kv={pos_kv.tolist()}")

    n_rep = n_head // n_head_kv
    scale_attn = 1.0 / np.sqrt(head_dim)

    for il in range(n_decoder):
        prefix = f"dflash.decoder.blk.{il}"
        attn_norm_w = weights[f"{prefix}.attn_norm.weight"]
        # Block pre-norm: [n_embd, block_size] → norm along n_embd
        x_norm = rms_norm(x.T, attn_norm_w, norm_eps).T

        # DFlash2: dynamic conv coefficients from the normed input BEFORE the
        # side-0 conv; the same coefficients drive side 1
        attn_dyn = None
        if is_dflash2:
            attn_conv_base = weights[f"{prefix}.attn_conv_base"]          # (2, kernel, n_embd)
            attn_conv_proj = weights[f"{prefix}.attn_conv_proj.weight"]   # (2*kernel*groups, n_embd)
            attn_dyn = attn_conv_proj @ x_norm                            # [2*kernel*groups, block]
            x_norm = dflash2_conv(x_norm, attn_dyn, attn_conv_base, 0, conv_kernel, conv_group)

        q_w = weights[f"{prefix}.attn_q.weight"]    # numpy: (n_head*head_dim, n_embd)
        k_w = weights[f"{prefix}.attn_k.weight"]    # numpy: (n_head_kv*head_dim, n_embd)
        v_w = weights[f"{prefix}.attn_v.weight"]    # numpy: (n_head_kv*head_dim, n_embd)

        # Block Q/K/V (rows are h-outer, d-inner: row m = h*head_dim + d)
        q = q_w @ x_norm        # (n_head*head_dim, block_size)
        k_blk = k_w @ x_norm    # (n_head_kv*head_dim, block_size)
        v_blk = v_w @ x_norm

        # Context K/V from fused (no per-layer attn_norm on fused)
        k_ctx = k_w @ fused
        v_ctx = v_w @ fused

        # Per-head view: reshape (h, d, t) and transpose to (h, t, d) so head_dim is last
        # for rms_norm along head_dim and consistent attention indexing.
        def per_head(z, n_h, n_t):
            return z.reshape(n_h, head_dim, n_t).transpose(0, 2, 1)  # (n_h, n_t, head_dim)

        q_h = per_head(q, n_head, block_size)         # (n_head, block_size, head_dim)
        kb_h = per_head(k_blk, n_head_kv, block_size) # (n_head_kv, block_size, head_dim)
        vb_h = per_head(v_blk, n_head_kv, block_size)
        kc_h = per_head(k_ctx, n_head_kv, n_ctx)
        vc_h = per_head(v_ctx, n_head_kv, n_ctx)

        if has_qk_norm:
            q_nm = weights[f"{prefix}.attn_q_norm.weight"]   # (head_dim,)
            k_nm = weights[f"{prefix}.attn_k_norm.weight"]
            q_h = rms_norm(q_h, q_nm, norm_eps)
            kb_h = rms_norm(kb_h, k_nm, norm_eps)
            kc_h = rms_norm(kc_h, k_nm, norm_eps)

        # Concat context + block along the position axis (axis=1 in (h, t, d))
        k_h = np.concatenate([kc_h, kb_h], axis=1)    # (n_head_kv, kv_len, head_dim)
        v_h = np.concatenate([vc_h, vb_h], axis=1)

        # Apply RoPE on Q (block positions) and K (kv positions).
        q_h = apply_rope(q_h, pos_q, rope_theta)
        k_h = apply_rope(k_h, pos_kv, rope_theta)

        # GQA expand: (n_head_kv, kv_len, head_dim) → (n_head, kv_len, head_dim)
        # ggml uses INTERLEAVED: h_q maps to h_kv = h_q // n_rep
        # Equivalent numpy: repeat axis=0 with each kv-head appearing n_rep consecutive times.
        k_exp = np.repeat(k_h, n_rep, axis=0)
        v_exp = np.repeat(v_h, n_rep, axis=0)

        # Attention: scores[h, q, kv] = (q_h[h, q, :] · k_exp[h, kv, :]) * scale
        scores = np.einsum("hqd,hkd->hqk", q_h, k_exp) * scale_attn  # (n_head, block_size, kv_len)
        s_max = scores.max(axis=-1, keepdims=True)
        attn = np.exp(scores - s_max)
        attn = attn / attn.sum(axis=-1, keepdims=True)
        out_h = np.einsum("hqk,hkd->hqd", attn, v_exp)  # (n_head, block_size, head_dim)

        # Pack back to 2D in ggml row order (h-outer, d-inner): row m = h*head_dim + d
        out2 = out_h.transpose(0, 2, 1).reshape(n_head * head_dim, block_size)

        o_w = weights[f"{prefix}.attn_output.weight"]
        attn_out = o_w @ out2
        if attn_dyn is not None:
            attn_out = dflash2_conv(attn_out, attn_dyn, attn_conv_base, 1, conv_kernel, conv_group)
        x = x + attn_out

        # FFN
        ffn_n = weights[f"{prefix}.ffn_norm.weight"]
        xf = rms_norm(x.T, ffn_n, norm_eps).T
        ffn_dyn = None
        if is_dflash2:
            ffn_conv_base = weights[f"{prefix}.ffn_conv_base"]
            ffn_conv_proj = weights[f"{prefix}.ffn_conv_proj.weight"]
            ffn_dyn = ffn_conv_proj @ xf
            xf = dflash2_conv(xf, ffn_dyn, ffn_conv_base, 0, conv_kernel, conv_group)
        gw = weights[f"{prefix}.ffn_gate.weight"]
        uw = weights[f"{prefix}.ffn_up.weight"]
        dw = weights[f"{prefix}.ffn_down.weight"]
        gate = silu(gw @ xf) * (uw @ xf)
        ffn_out = dw @ gate
        if ffn_dyn is not None:
            ffn_out = dflash2_conv(ffn_out, ffn_dyn, ffn_conv_base, 1, conv_kernel, conv_group)
        x = x + ffn_out

        if il == 0:
            print(f"  layer 0 x[:4, 0] = {x[:4, 0]}")

    # Output norm + LM head
    on = weights["dflash.output_norm.weight"]
    x_n = rms_norm(x.T, on, norm_eps).T  # [n_embd, block_size]
    lm = tok_embd  # [n_vocab, n_embd]
    logits = lm @ x_n  # [n_vocab, block_size]

    # DFlash2 output transforms (the selector consumes logits directly)
    if is_dflash2:
        if logit_scale != 0.0:
            logits = logits * logit_scale
        if softcap > 0.0:
            logits = softcap * np.tanh(logits / softcap)

    return logits.T, x_n.T  # [block_size, n_vocab], [block_size, n_embd]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dflash-model", required=True)
    p.add_argument("--target-model", required=True)
    p.add_argument("--dump-dir", default="/tmp", help="dir holding C++ dump bins")
    args = p.parse_args()

    print("Loading DFlash...")
    meta, weights = load_dflash(args.dflash_model)
    for k, v in meta.items():
        print(f"  {k} = {v}")

    print("\nLoading target tied embedding + output_norm (from target)...")
    target = load_target(args.target_model)

    n_embd = int(meta["dflash.hidden_size"])
    n_feat_layers = int(meta["dflash.n_feature_layers"])
    block_size = int(meta["dflash.block_size"])

    feat_dim = n_feat_layers * n_embd

    # ---- load C++ dumps ----
    feats = np.fromfile(f"{args.dump_dir}/dflash_cpp_features.bin", dtype=np.float32)
    n_ctx = feats.size // feat_dim
    feats = feats.reshape(n_ctx, feat_dim)
    positions = np.fromfile(f"{args.dump_dir}/dflash_cpp_positions.bin", dtype=np.int32)
    block_tokens = np.fromfile(f"{args.dump_dir}/dflash_cpp_block_tokens.bin", dtype=np.int32)
    cpp_logits = np.fromfile(f"{args.dump_dir}/dflash_cpp_logits.bin", dtype=np.float32)
    n_vocab = cpp_logits.size // block_size  # 262144 gemma-4, 151936 qwen3, ...
    cpp_logits = cpp_logits.reshape(block_size, n_vocab)

    print(f"\n[C++ dumps]")
    print(f"  features: {feats.shape}")
    print(f"  positions: {positions.tolist()}")
    print(f"  block_tokens: {block_tokens.tolist()}")
    print(f"  cpp_logits: {cpp_logits.shape} (mean={cpp_logits.mean():.4f}, std={cpp_logits.std():.4f})")

    py_logits, py_hidden = forward(feats, positions, block_tokens, weights, meta,
                                   tok_embd=target["token_embd.weight"],
                                   out_norm_lm=target["output_norm.weight"])

    print(f"\n[Compare]")
    print(f"  cpp_logits stats: mean={cpp_logits.mean():.4f} std={cpp_logits.std():.4f} max={cpp_logits.max():.4f}")
    print(f"  py_logits  stats: mean={py_logits.mean():.4f} std={py_logits.std():.4f} max={py_logits.max():.4f}")

    for pos in range(min(4, block_size)):
        diff = cpp_logits[pos] - py_logits[pos]
        cpp_top5 = np.argsort(cpp_logits[pos])[::-1][:5]
        py_top5 = np.argsort(py_logits[pos])[::-1][:5]
        max_abs_diff = np.abs(diff).max()
        rel_diff = max_abs_diff / max(abs(cpp_logits[pos]).max(), 1e-6)
        print(f"\n  pos {pos}:")
        print(f"    max |diff| = {max_abs_diff:.4f}  (rel {rel_diff:.4%})")
        print(f"    cpp top5: {cpp_top5.tolist()}  scores={cpp_logits[pos, cpp_top5]}")
        print(f"    py  top5: {py_top5.tolist()}  scores={py_logits[pos, py_top5]}")
        agree = np.sum(np.isin(cpp_top5, py_top5))
        print(f"    top5 overlap: {agree}/5")

    # ---- DFlash2 lattice + walk parity ----
    if "dflash.selector_hidden.weight" in weights:
        top_k = int(meta["dflash.selector_top_k"])
        py_ids, py_scores = dflash2_selector(py_logits, py_hidden, block_tokens, weights, top_k)

        cpp_lat = np.fromfile(f"{args.dump_dir}/dflash_cpp_lattice.bin",
                              dtype=np.float32).reshape(block_size, n_embd)
        cpp_ids, cpp_scores = cpp_lattice_to_ids_scores(cpp_lat, n_embd, top_k, block_size)

        print(f"\n[DFlash2 lattice] top_k={top_k}")
        assert np.all(cpp_lat[0] == 0.0), "C++ lattice row 0 not zero"

        n_id_mismatch = 0
        max_score_rel = 0.0
        for p in range(1, block_size):
            # candidate ORDER may differ (ggml_top_k is unordered) — compare sets,
            # then compare scores through an id-based alignment
            if set(py_ids[p]) != set(cpp_ids[p]):
                n_id_mismatch += 1
                print(f"  pos {p}: candidate id SET mismatch  py={sorted(py_ids[p])} cpp={sorted(cpp_ids[p])}")
                continue
            py_slot = {int(t): s for s, t in enumerate(py_ids[p])}
            prev_ids = [block_tokens[0]] * top_k if p == 1 else cpp_ids[p - 1]
            py_prev_slot = ({0: 0} if p == 1 else {int(t): s for s, t in enumerate(py_ids[p - 1])})
            for ps in range(top_k):
                pps = 0 if p == 1 else py_prev_slot[int(prev_ids[ps])]
                for ns in range(top_k):
                    pns = py_slot[int(cpp_ids[p][ns])]
                    a = cpp_scores[p, ps, ns]
                    b = py_scores[p, pps, pns]
                    rel = abs(a - b) / max(abs(b), 1e-6)
                    max_score_rel = max(max_score_rel, rel)
        print(f"  candidate sets: {block_size - 1 - n_id_mismatch}/{block_size - 1} match")
        print(f"  score max rel diff: {max_score_rel:.4%}  (gate: <= 0.5%)")

        cpp_walk = dflash2_walk(cpp_ids, cpp_scores, p_min=0.0, n_min=0)
        py_walk = dflash2_walk(py_ids, py_scores, p_min=0.0, n_min=0)
        print(f"  cpp walk: {cpp_walk}")
        print(f"  py  walk: {py_walk}")
        walk_ok = cpp_walk == py_walk
        print(f"  walked token sequence: {'IDENTICAL' if walk_ok else 'MISMATCH'}")
        if n_id_mismatch or max_score_rel > 0.005 or not walk_ok:
            print("\nDFLASH2 PARITY: FAIL")
            sys.exit(1)
        print("\nDFLASH2 PARITY: OK")


if __name__ == "__main__":
    main()
