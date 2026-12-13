#!/usr/bin/env python3
"""EAGLE3 train↔inference parity test (single-step, build_decoder_graph path).

Mirrors scripts/dflash-parity-test.py — loads inputs the C++ inference saw
(via EAGLE3_DEBUG_DUMP=1), runs the training forward in NumPy, and compares
logits.

Inputs from /tmp:
  - eagle3_cpp_features.bin  [n_feature_layers * n_embd] float32
  - eagle3_cpp_fused.bin     [n_embd] float32 (post FC, no separate hidden_norm in EAGLE3)
  - eagle3_cpp_token.bin     [1] int32  (anchor token id)
  - eagle3_cpp_logits.bin    [n_vocab] float32
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf  # noqa: E402


def _dequant_q8_0(raw_bytes, shape):
    bs = 32; bpb = 34
    n_blocks = int(np.prod(shape)) // bs
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)[: n_blocks * bpb].reshape(n_blocks, bpb)
    scales = np.frombuffer(arr[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    return (qs * scales[:, None]).reshape(shape).astype(np.float32)


def load_eagle3(path):
    r = gguf.GGUFReader(path)
    meta = {}
    for f in r.fields.values():
        if f.name.startswith("eagle3"):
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
        if t.name not in ("token_embd.weight", "output_norm.weight", "output.weight"):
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


def rms_norm(x, w, eps):
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope_neox(x, pos, theta=10000.0):
    """RoPE NEOX (mode=2): pair (i, i+head_dim/2). x shape (n_head, head_dim)."""
    n_head, head_dim = x.shape
    half = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(half) / half))
    cos = np.cos(pos * inv)
    sin = np.sin(pos * inv)
    out = x.copy()
    x_lo = x[:, :half]
    x_hi = x[:, half:]
    out[:, :half] = x_lo * cos[None, :] - x_hi * sin[None, :]
    out[:, half:] = x_lo * sin[None, :] + x_hi * cos[None, :]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eagle3-model", required=True)
    p.add_argument("--target-model", required=True)
    p.add_argument("--dump-dir", default="/tmp")
    args = p.parse_args()

    print("Loading EAGLE3 head…")
    meta, weights = load_eagle3(args.eagle3_model)
    for k, v in meta.items():
        print(f"  {k} = {v}")

    def m(*keys, default=None, cast=int):
        for k in keys:
            if k in meta:
                return cast(meta[k])
        if default is not None:
            return default
        raise KeyError(f"None of {keys} in meta")

    n_embd = m("eagle3.n_embd", "eagle3.hidden_size")
    n_head = m("eagle3.n_head")
    n_head_kv = m("eagle3.n_head_kv")
    n_ff = m("eagle3.n_ff")
    head_dim = n_embd // n_head
    n_dec = m("eagle3.n_decoder_layers", default=1)
    n_feat = m("eagle3.n_feature_layers", default=3)
    norm_eps = m("eagle3.norm_eps", default=1e-6, cast=float)
    rope_theta = m("eagle3.rope_theta", default=10000.0, cast=float)
    has_concat_input = bool(meta.get("eagle3.has_concat_input", False))
    n_vocab = 262144  # gemma-4 default

    print("\nLoading target tied embedding + output_norm…")
    tgt = load_target(args.target_model)
    tok_embd = tgt["token_embd.weight"]   # (n_vocab, n_embd)
    out_norm = tgt.get("output_norm.weight")
    lm_head = tgt.get("output.weight", tok_embd)

    # ---- C++ dumps ----
    feats = np.fromfile(f"{args.dump_dir}/eagle3_cpp_features.bin", dtype=np.float32)
    cpp_fused = np.fromfile(f"{args.dump_dir}/eagle3_cpp_fused.bin", dtype=np.float32)
    cpp_logits = np.fromfile(f"{args.dump_dir}/eagle3_cpp_logits.bin", dtype=np.float32)
    token = int(np.fromfile(f"{args.dump_dir}/eagle3_cpp_token.bin", dtype=np.int32)[0])

    print(f"\n[C++ dumps]")
    print(f"  features.shape={feats.shape} (expect {n_feat * n_embd})")
    print(f"  fused.shape={cpp_fused.shape} (expect {n_embd})")
    print(f"  logits.shape={cpp_logits.shape} (expect {n_vocab})")
    print(f"  token={token}")

    # ---- Forward (matches build_decoder_graph at first eval — kv_len=0, pos=0) ----
    fc_w = weights["eagle3.fc.weight"]                  # numpy (n_embd, feat_dim)
    fused = (fc_w @ feats[:, None])[:, 0]               # (n_embd,)
    print(f"\n[Python forward]")
    print(f"  fused stats: mean={fused.mean():.4f} std={fused.std():.4f}")
    print(f"  cpp fused stats: mean={cpp_fused.mean():.4f} std={cpp_fused.std():.4f}")
    fc_match = np.allclose(fused, cpp_fused, atol=1e-3)
    print(f"  FC parity: {'OK' if fc_match else 'MISMATCH'}  max|diff|={np.abs(fused - cpp_fused).max():.4g}")

    emb = tok_embd[token]                               # (n_embd,)
    # build_decoder_graph: x = tok_emb (+ h_prev when not concat_input)
    x = emb.copy()
    if not has_concat_input:
        x = x + fused

    pos = 0  # first eval after reset — kv_len=0
    rep = n_head // n_head_kv
    scale_attn = 1.0 / np.sqrt(head_dim)

    for il in range(n_dec):
        prefix = f"eagle3.decoder.blk.{il}"
        an = weights[f"{prefix}.attn_norm.weight"]
        x_norm = rms_norm(x, an, norm_eps)

        if il == 0 and has_concat_input:
            hn = weights["eagle3.hidden_norm.weight"]
            h_prev_norm = rms_norm(fused, hn, norm_eps)
            qkv_in = np.concatenate([x_norm, h_prev_norm])
        else:
            qkv_in = x_norm

        wq = weights[f"{prefix}.attn_q.weight"]   # (n_head*head_dim, in_dim)
        wk = weights[f"{prefix}.attn_k.weight"]   # (n_head_kv*head_dim, in_dim)
        wv = weights[f"{prefix}.attn_v.weight"]
        wo = weights[f"{prefix}.attn_output.weight"]

        q = wq @ qkv_in
        k = wk @ qkv_in
        v = wv @ qkv_in

        # ggml row layout: m = h*head_dim + d → reshape (n_head, head_dim)
        q_h = q.reshape(n_head, head_dim)
        k_h = k.reshape(n_head_kv, head_dim)
        v_h = v.reshape(n_head_kv, head_dim)

        # RoPE on Q and K with NEOX
        q_h = rope_neox(q_h, pos, rope_theta)
        k_h = rope_neox(k_h, pos, rope_theta)

        # GQA expand: each kv-head appears `rep` times consecutively
        k_exp = np.repeat(k_h, rep, axis=0)             # (n_head, head_dim)
        v_exp = np.repeat(v_h, rep, axis=0)

        # Single-token attention: scores[h] = q_h[h] · k_exp[h] / sqrt(D)
        # softmax over kv axis (only one kv) → 1.0, attn out = v_exp
        # (single token in the cache means attention output reduces to V)
        scores = np.einsum("hd,hd->h", q_h, k_exp) * scale_attn
        attn_w = np.ones_like(scores)  # softmax of single value = 1
        attn = v_exp * attn_w[:, None]

        attn_flat = attn.reshape(n_head * head_dim)
        x = x + (wo @ attn_flat)

        fn = weights[f"{prefix}.ffn_norm.weight"]
        x_ffn = rms_norm(x, fn, norm_eps)
        gw = weights[f"{prefix}.ffn_gate.weight"]
        uw = weights[f"{prefix}.ffn_up.weight"]
        dw = weights[f"{prefix}.ffn_down.weight"]
        gate = silu(gw @ x_ffn) * (uw @ x_ffn)
        x = x + (dw @ gate)

    if out_norm is not None:
        normed = rms_norm(x, out_norm, norm_eps)
    else:
        normed = x

    py_logits = lm_head @ normed                       # (n_vocab,)

    print(f"\n[Compare]")
    print(f"  cpp logits: mean={cpp_logits.mean():.4f} std={cpp_logits.std():.4f}")
    print(f"  py  logits: mean={py_logits.mean():.4f} std={py_logits.std():.4f}")
    diff = py_logits - cpp_logits
    max_abs = np.abs(diff).max()
    rel = max_abs / max(abs(cpp_logits).max(), 1e-6)
    print(f"  max|diff|={max_abs:.4f}  rel={rel:.4%}")
    cpp_top5 = np.argsort(cpp_logits)[::-1][:5]
    py_top5 = np.argsort(py_logits)[::-1][:5]
    overlap = np.intersect1d(cpp_top5, py_top5).size
    print(f"  cpp top5: {cpp_top5.tolist()} scores={cpp_logits[cpp_top5]}")
    print(f"  py  top5: {py_top5.tolist()} scores={py_logits[py_top5]}")
    print(f"  top5 overlap: {overlap}/5")


if __name__ == "__main__":
    main()
