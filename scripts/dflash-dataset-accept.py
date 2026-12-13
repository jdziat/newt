#!/usr/bin/env python3
"""Measure DFlash in-distribution accept rate on the actual training dataset.

For each sampled feature index, builds the EXACT input layout that
tools/dflash-train/main.cpp uses for that example, runs the same NumPy
forward we proved parity for, and compares the head's argmax to the
ground-truth next-token in the dataset.

Two modes:

  --mode teacher_forced    Block input = [tokens[idx+16+p] for p in 0..15].
                           Matches training teacher-forcing (params.noise_prob=0).
                           Reflects what the head was actually taught.

  --mode mask              Block input = [tokens[idx+16], MASK, MASK, ...].
                           Matches inference distribution.
                           Reflects what calibrate / spec-dec actually feeds.

If the teacher-forced rate is high but mask rate is low, the training is
fine but the head will only pay off if you use --noise-prob 0.7 in
training (or run iterative decoding at inference).

Usage:
  python3 scripts/dflash-dataset-accept.py \
    --dflash-model /path/to/dflash.gguf \
    --target-model /path/to/target.gguf \
    --features /path/to/features \
    --tokens /path/to/features.tokens \
    --n-samples 64 --mode teacher_forced
"""
import argparse
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf  # noqa: E402


# ---------------------------------------------------------------------------
def _dequant_q8_0(raw_bytes, shape):
    bs = 32; bpb = 34
    n_blocks = int(np.prod(shape)) // bs
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)[: n_blocks * bpb].reshape(n_blocks, bpb)
    scales = np.frombuffer(arr[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales[:, None]).reshape(shape).astype(np.float32)


def load_dflash(path):
    r = gguf.GGUFReader(path)
    meta = {}
    for f in r.fields.values():
        if f.name.startswith("dflash"):
            v = f.parts[-1]
            if hasattr(v, "__len__") and len(v) == 1:
                v = v[0]
            meta[f.name] = v
    weights = {}
    for t in r.tensors:
        if t.tensor_type != 0:
            continue
        data = np.frombuffer(t.data, dtype=np.float32).copy()
        if len(t.shape) == 2:
            data = data.reshape(t.shape[1], t.shape[0])
        weights[t.name] = data
    return meta, weights


def load_target(path):
    r = gguf.GGUFReader(path)
    out = {}
    for t in r.tensors:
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
    return out


def read_features_header(path):
    with open(path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        version = struct.unpack("<I", f.read(4))[0]
        n_embd = struct.unpack("<I", f.read(4))[0]
        n_layers = struct.unpack("<I", f.read(4))[0]
        layer_indices = [struct.unpack("<i", f.read(4))[0] for _ in range(n_layers)]
        n_tokens = struct.unpack("<Q", f.read(8))[0]
        header_size = 4 + 4 + 4 + 4 + n_layers * 4 + 8
    return n_embd, n_layers, layer_indices, n_tokens, header_size


def read_features(path, header_size, idx, ctx_len, feat_dim):
    """Read ctx_len consecutive feature vectors starting at idx."""
    with open(path, "rb") as f:
        f.seek(header_size + idx * feat_dim * 4)
        return np.frombuffer(f.read(ctx_len * feat_dim * 4), dtype=np.float32).copy().reshape(ctx_len, feat_dim)


def read_tokens(path, idx, n):
    with open(path, "rb") as f:
        f.seek(8 + idx * 4)
        return np.frombuffer(f.read(n * 4), dtype=np.int32).copy()


# ---------------------------------------------------------------------------
def rms_norm(x, w, eps):
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * w

def silu(x):
    return x / (1.0 + np.exp(-x))

def apply_rope(x, positions, theta):
    """RoPE NORMAL mode (pairs (2k, 2k+1)) on x of shape (n_heads, n_pos, head_dim)."""
    n_heads, n_pos, head_dim = x.shape
    half = head_dim // 2
    idxs = np.arange(half)
    freqs = 1.0 / (theta ** (2.0 * idxs / head_dim))
    out = x.copy()
    for p in range(n_pos):
        pos = positions[p]
        cos = np.cos(pos * freqs)
        sin = np.sin(pos * freqs)
        x0 = x[:, p, 0::2]
        x1 = x[:, p, 1::2]
        out[:, p, 0::2] = x0 * cos - x1 * sin
        out[:, p, 1::2] = x0 * sin + x1 * cos
    return out


def forward(features, ctx_positions, block_tokens, weights, meta, tok_embd):
    """Mirror tools/dflash-train/main.cpp build forward (in numpy)."""
    n_embd       = int(meta["dflash.hidden_size"])
    n_head       = int(meta["dflash.n_head"])
    n_head_kv    = int(meta["dflash.n_head_kv"])
    n_dec        = int(meta["dflash.n_decoder_layers"])
    n_feat_layers= int(meta["dflash.n_feature_layers"])
    block_size   = int(meta["dflash.block_size"])
    head_dim     = n_embd // n_head
    norm_eps     = float(meta["dflash.norm_eps"])
    rope_theta   = float(meta["dflash.rope_theta"])
    has_qk_norm  = bool(meta.get("dflash.has_qk_norm", False))
    has_hidden_norm = bool(meta.get("dflash.has_hidden_norm", False))
    causal_block_attn = bool(meta.get("dflash.causal_block", False))

    n_ctx = features.shape[0]
    feat_dim = n_feat_layers * n_embd
    assert features.shape == (n_ctx, feat_dim), f"got {features.shape}"

    # Causal block mask: block query position q (0..block_size-1) cannot attend
    # to block key positions > q.  Context positions are always visible.
    # kv layout in `scores`: [0..n_ctx-1] = ctx, [n_ctx..n_ctx+block_size-1] = block.
    # Shape: (block_size, n_ctx + block_size).  Set to -inf where blocked.
    causal_mask = None
    if causal_block_attn:
        kv_len = n_ctx + block_size
        causal_mask = np.zeros((block_size, kv_len), dtype=np.float32)
        for q in range(block_size):
            for kv in range(kv_len):
                if kv >= n_ctx and (kv - n_ctx) > q:
                    causal_mask[q, kv] = -1e30

    fc_w = weights["dflash.fc.weight"]
    fused = fc_w @ features.T   # [n_embd, n_ctx]
    if has_hidden_norm:
        hn = weights["dflash.hidden_norm.weight"]
        fused = rms_norm(fused.T, hn, norm_eps).T

    # Block embeddings (one per block position, all positions share same input)
    x = np.zeros((n_embd, block_size), dtype=np.float32)
    for i in range(block_size):
        x[:, i] = tok_embd[block_tokens[i]]

    pos_q  = np.arange(n_ctx, n_ctx + block_size, dtype=np.int32)
    pos_kv = np.concatenate([ctx_positions, pos_q])

    n_rep = n_head // n_head_kv
    scale_attn = 1.0 / np.sqrt(head_dim)

    for il in range(n_dec):
        prefix = f"dflash.decoder.blk.{il}"
        an = weights[f"{prefix}.attn_norm.weight"]
        x_norm = rms_norm(x.T, an, norm_eps).T

        q_w = weights[f"{prefix}.attn_q.weight"]
        k_w = weights[f"{prefix}.attn_k.weight"]
        v_w = weights[f"{prefix}.attn_v.weight"]

        q     = q_w @ x_norm
        k_blk = k_w @ x_norm
        v_blk = v_w @ x_norm
        k_ctx = k_w @ fused
        v_ctx = v_w @ fused

        def per_head(z, n_h, n_t):
            return z.reshape(n_h, head_dim, n_t).transpose(0, 2, 1)

        q_h  = per_head(q,     n_head,    block_size)
        kb_h = per_head(k_blk, n_head_kv, block_size)
        vb_h = per_head(v_blk, n_head_kv, block_size)
        kc_h = per_head(k_ctx, n_head_kv, n_ctx)
        vc_h = per_head(v_ctx, n_head_kv, n_ctx)

        if has_qk_norm:
            q_nm = weights[f"{prefix}.attn_q_norm.weight"]
            k_nm = weights[f"{prefix}.attn_k_norm.weight"]
            q_h  = rms_norm(q_h, q_nm, norm_eps)
            kb_h = rms_norm(kb_h, k_nm, norm_eps)
            kc_h = rms_norm(kc_h, k_nm, norm_eps)

        k_h = np.concatenate([kc_h, kb_h], axis=1)
        v_h = np.concatenate([vc_h, vb_h], axis=1)

        q_h = apply_rope(q_h, pos_q, rope_theta)
        k_h = apply_rope(k_h, pos_kv, rope_theta)

        k_exp = np.repeat(k_h, n_rep, axis=0)
        v_exp = np.repeat(v_h, n_rep, axis=0)

        scores = np.einsum("hqd,hkd->hqk", q_h, k_exp) * scale_attn
        if causal_mask is not None:
            scores = scores + causal_mask[None, :, :]  # broadcast over heads
        attn = np.exp(scores - scores.max(axis=-1, keepdims=True))
        attn = attn / attn.sum(axis=-1, keepdims=True)
        out_h = np.einsum("hqk,hkd->hqd", attn, v_exp)

        out2 = out_h.transpose(0, 2, 1).reshape(n_head * head_dim, block_size)
        o_w = weights[f"{prefix}.attn_output.weight"]
        x = x + (o_w @ out2)

        ffn_n = weights[f"{prefix}.ffn_norm.weight"]
        xf = rms_norm(x.T, ffn_n, norm_eps).T
        gw = weights[f"{prefix}.ffn_gate.weight"]
        uw = weights[f"{prefix}.ffn_up.weight"]
        dw = weights[f"{prefix}.ffn_down.weight"]
        gate = silu(gw @ xf) * (uw @ xf)
        x = x + dw @ gate

    on = weights["dflash.output_norm.weight"]
    x_n = rms_norm(x.T, on, norm_eps).T
    logits = tok_embd @ x_n      # (n_vocab, block_size)
    return logits.T              # (block_size, n_vocab)


# ---------------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dflash-model", required=True)
    p.add_argument("--target-model", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--mode", choices=["teacher_forced", "mask"], default="teacher_forced")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-token-idx", type=int, default=0,
                   help="cap sampled token indices to <= this (for truncated/partial features files); 0 = use full file")
    p.add_argument("--steps", type=int, default=1,
                   help="iterative refinement passes (>1 = DFlash multi-step diffusion). Each step reveals "
                        "max(1, ceil(remaining_masks/N_remaining_steps)) most-confident masked positions.")
    args = p.parse_args()

    print(f"Loading DFlash + target ({args.mode} mode)…")
    meta, weights = load_dflash(args.dflash_model)
    tgt = load_target(args.target_model)
    tok_embd = tgt["token_embd.weight"]

    n_embd_h, n_layers_h, layer_indices, n_tokens, header_size = read_features_header(args.features)
    print(f"  features: {n_tokens} tokens, n_embd={n_embd_h}, n_layers={n_layers_h}, layers={layer_indices}")

    ctx_len    = int(meta["dflash.ctx_len"])
    block_size = int(meta["dflash.block_size"])
    n_embd     = int(meta["dflash.hidden_size"])
    mask_tok   = int(meta.get("dflash.mask_token_id", 0))
    feat_dim   = int(meta["dflash.n_feature_layers"]) * n_embd
    n_vocab    = tok_embd.shape[0]
    print(f"  dflash: ctx_len={ctx_len} block_size={block_size} mask_token={mask_tok}")

    rng = np.random.default_rng(args.seed)
    # Need: idx in [0, n_tokens - ctx_len - block_size - 1]
    max_idx = int(n_tokens) - ctx_len - block_size - 2
    if args.max_token_idx > 0:
        max_idx = min(max_idx, args.max_token_idx)
        print(f"  [max-token-idx override active: sampling from [0, {max_idx})]")
    sample_indices = rng.integers(0, max_idx, size=args.n_samples)

    pos_correct = np.zeros(block_size, dtype=np.int64)
    pos_total   = np.zeros(block_size, dtype=np.int64)
    pos_top5    = np.zeros(block_size, dtype=np.int64)

    for s, idx in enumerate(sample_indices):
        idx = int(idx)
        # ctx features = features[idx..idx+ctx_len-1]
        feats = read_features(args.features, header_size, idx, ctx_len, feat_dim)
        # Block tokens & targets
        # feat_idx = idx + ctx_len - 1 (the anchor position)
        # block input p = tokens[feat_idx + p + 1] for p in 0..block_size-1
        # target     p = tokens[feat_idx + p + 2] for p in 0..block_size-1
        feat_idx = idx + ctx_len - 1
        toks = read_tokens(args.tokens, feat_idx + 1, block_size + 1)
        # toks[0] = anchor (= block input p=0)
        # toks[p] = block input at position p (p>0 in teacher_forced)
        # target at position p = toks[p+1]
        if args.mode == "teacher_forced":
            block_in = toks[:block_size].astype(np.int32)
        else:  # mask
            block_in = np.full(block_size, mask_tok, dtype=np.int32)
            block_in[0] = toks[0]

        targets = toks[1:block_size + 1]  # length block_size
        ctx_positions = np.arange(ctx_len, dtype=np.int32)

        # Iterative refinement: in mask mode, each step reveals masked positions
        # by replacing them with the head's argmax, then re-runs forward.  The
        # final logits used for accept-rate are from the LAST forward pass.
        # Reveal strategy:
        #   - causal_block: reveal LEFT-TO-RIGHT (position 1 first).  With causal
        #     mask, later positions only attend to earlier ones, so filling in
        #     position 1 first feeds real context to positions 2..N in the next
        #     forward.  Equivalent to AR sampling but parallel for unrevealed.
        #   - non-causal block: reveal by MAX CONFIDENCE (since all positions
        #     attend to all others; revealing wrong ones early corrupts).
        # Teacher_forced mode is single-step (no masks).
        causal_block = bool(meta.get("dflash.causal_block", False))
        if args.mode == "mask" and args.steps > 1:
            is_masked = np.zeros(block_size, dtype=bool)
            is_masked[1:] = True
            remaining_steps = args.steps
            logits = None
            while remaining_steps > 0:
                logits = forward(feats, ctx_positions, block_in, weights, meta, tok_embd)
                still_masked = np.where(is_masked)[0]
                n_still = len(still_masked)
                if n_still == 0 or remaining_steps == 1:
                    break
                k_reveal = max(1, (n_still + remaining_steps - 1) // remaining_steps)
                if causal_block:
                    # Lowest position(s) first
                    top_indices = still_masked[:k_reveal]
                else:
                    conf = logits[still_masked].max(axis=-1)
                    top_indices = still_masked[np.argsort(-conf)[:k_reveal]]
                for p_rev in top_indices:
                    block_in[p_rev] = int(logits[p_rev].argmax())
                    is_masked[p_rev] = False
                remaining_steps -= 1
        else:
            logits = forward(feats, ctx_positions, block_in, weights, meta, tok_embd)

        # logits: (block_size, n_vocab)
        preds = logits.argmax(axis=-1)
        # also track top-5
        top5 = np.argsort(-logits, axis=-1)[:, :5]

        for p in range(block_size):
            if 0 <= targets[p] < n_vocab:
                pos_total[p]   += 1
                pos_correct[p] += (preds[p] == targets[p])
                if targets[p] in top5[p]:
                    pos_top5[p] += 1

        if s < 3:
            print(f"\n  sample {s} (idx={idx}, anchor={int(toks[0])}):")
            for p in range(min(8, block_size)):
                marker = "✓" if preds[p] == targets[p] else "✗"
                print(f"    pos {p:2d}: pred={int(preds[p]):6d}  target={int(targets[p]):6d}  {marker}")

    print(f"\n=== {args.mode} accept rate over {args.n_samples} samples ===")
    print(f"  {'pos':>4}  {'top1':>10}  {'top5':>10}")
    for p in range(block_size):
        if pos_total[p] > 0:
            r1 = 100.0 * pos_correct[p] / pos_total[p]
            r5 = 100.0 * pos_top5[p]    / pos_total[p]
            print(f"  {p:>4d}  {pos_correct[p]:>4d}/{pos_total[p]:<4d} {r1:5.2f}%  {pos_top5[p]:>4d}/{pos_total[p]:<4d} {r5:5.2f}%")
    avg1 = 100.0 * pos_correct.sum() / max(pos_total.sum(), 1)
    avg5 = 100.0 * pos_top5.sum()    / max(pos_total.sum(), 1)
    print(f"  ----")
    print(f"  AVG   {pos_correct.sum():>4d}/{pos_total.sum():<4d} {avg1:5.2f}%  {pos_top5.sum():>4d}/{pos_total.sum():<4d} {avg5:5.2f}%")


if __name__ == "__main__":
    main()
