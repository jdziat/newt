#!/usr/bin/env python3
"""Train↔Inference forward parity test for EAGLE3.

Runs the exact training forward pass (multi-layer, real Q·K·softmax·V attention
with KV history across seq_len steps, GQA-interleaved broadcast, RoPE on Q/K)
in pure numpy, then compares the predicted token against what
llama-eagle3-calibrate (the C++ inference path) produces for the same
inputs.

If Python and C++ agree, the architecture is consistent train↔infer; any low
accept rate is undertraining.  If they disagree, there is a silent
train/inference mismatch — the script prints where the divergence happens.

Usage:
  python3 scripts/validate-eagle3-parity.py \
    --eagle3-model ~/models/eagle3-heads/eagle3-gemma4-v2-epoch1.gguf \
    --target-model /path/to/models/gemma4-31b/gemma-4-31B-it-PQ4_1.gguf \
    --features /path/to/home/data/gemma4-specdec/features \
    --tokens /path/to/home/data/gemma4-specdec/features.tokens \
    --idx 0
"""
import argparse
import struct
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf

# ----------------------------------------------------------------------------
def load_eagle3_gguf(path):
    reader = gguf.GGUFReader(path)
    meta = {}
    for f in reader.fields.values():
        if f.name.startswith("eagle3"):
            v = f.parts[-1]
            if hasattr(v, "__len__") and len(v) == 1:
                v = v[0]
            meta[f.name] = v
    weights = {}
    for t in reader.tensors:
        if t.tensor_type != 0:
            print(f"  WARN tensor {t.name} type={t.tensor_type} skipped")
            continue
        data = np.frombuffer(t.data, dtype=np.float32).copy()
        if len(t.shape) == 2:
            data = data.reshape(t.shape[1], t.shape[0])  # ggml [out, in] -> numpy [out, in]
        weights[t.name] = data
    return meta, weights

def dequant_q8_0(raw_bytes, shape):
    """Q8_0: blocks of 32 int8 values + one fp16 scale per block, packed as
    [d (fp16), qs (32 x int8)] = 34 bytes per block."""
    block_size = 32
    bytes_per_block = 34
    n_elements = int(np.prod(shape))
    n_blocks = n_elements // block_size
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)[: n_blocks * bytes_per_block]
    arr = arr.reshape(n_blocks, bytes_per_block)
    scales = np.frombuffer(arr[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)  # [n_blocks, 32]
    deq = qs * scales[:, None]
    return deq.reshape(shape).astype(np.float32)

def dequant_tensor(t):
    if t.tensor_type == 0:  # F32
        return np.frombuffer(t.data, dtype=np.float32).copy()
    if t.tensor_type == 1:  # F16
        return np.frombuffer(t.data, dtype=np.float16).astype(np.float32)
    if t.tensor_type == 8:  # Q8_0
        return dequant_q8_0(t.data, list(t.shape)[::-1])
    return None

def load_target_lm(path):
    reader = gguf.GGUFReader(path)
    out = {}
    for t in reader.tensors:
        if t.name in ("token_embd.weight", "output.weight", "output_norm.weight"):
            data = dequant_tensor(t)
            if data is None:
                print(f"  target {t.name}: can't dequant type={t.tensor_type}")
                continue
            if len(t.shape) == 2:
                # tensor.shape is [in, out] for ggml; we want numpy [out, in] for matmul
                data = data.reshape(t.shape[1], t.shape[0])
            out[t.name] = data
            print(f"  loaded {t.name}: shape={data.shape}, dtype={data.dtype}")
    return out

def read_features_header(path):
    with open(path, "rb") as f:
        magic, ver = struct.unpack("<II", f.read(8))
        n_embd, n_layers = struct.unpack("<II", f.read(8))
        layer_idx = list(struct.unpack(f"<{n_layers}i", f.read(4*n_layers)))
        n_tok, = struct.unpack("<Q", f.read(8))
        header_size = 16 + 4*n_layers + 8
    return n_embd, n_layers, layer_idx, n_tok, header_size

def load_one_example(features_path, tokens_path, idx, seq_len):
    n_embd, n_feat_layers, layer_idx, n_tok, header_size = read_features_header(features_path)
    feat_per_token = n_feat_layers * n_embd
    with open(features_path, "rb") as f:
        f.seek(header_size + idx * feat_per_token * 4)
        feat = np.frombuffer(f.read(feat_per_token * 4), dtype=np.float32).copy()
    with open(tokens_path, "rb") as f:
        f.seek(8 + idx * 4)  # skip 8-byte n_tokens header
        tokens = np.frombuffer(f.read((seq_len + 2) * 4), dtype=np.int32).copy()
    return feat, tokens, layer_idx, n_embd

# ----------------------------------------------------------------------------
def rms_norm(x, w, eps=1e-6):
    var = np.mean(x ** 2, axis=-1, keepdims=True)
    return x / np.sqrt(var + eps) * w

def silu(x):
    return x / (1.0 + np.exp(-x))

def rope(x_4d, pos, head_dim, theta=10000.0):
    """RoPE NEOX style on x of shape [n_head, T, head_dim, B]: pair (i, i+head_dim/2)."""
    out = x_4d.copy()
    half = head_dim // 2
    inv = 1.0 / (theta ** (np.arange(half) / half))  # [half]
    for t in range(x_4d.shape[1]):
        ang = pos[t] * inv
        cos = np.cos(ang)
        sin = np.sin(ang)
        # NEOX pairs (i, i+half) along head_dim axis (axis=2)
        x_low = x_4d[:, t, :half, :]
        x_high = x_4d[:, t, half:, :]
        out[:, t, :half, :] = x_low * cos[None, :, None] - x_high * sin[None, :, None]
        out[:, t, half:, :] = x_low * sin[None, :, None] + x_high * cos[None, :, None]
    return out

def forward_eagle3_train(feat, tokens, weights, meta, target_lm, n_decoder_layers, head_dim,
                          n_head, n_head_kv, n_embd, n_ff, seq_len, norm_eps, freq_base):
    """Pure-numpy re-implementation of the eagle3-train forward graph."""
    fc_w  = weights["eagle3.fc.weight"]                 # [n_embd, feat_dim] in numpy [out=n_embd, in=feat_dim]

    # Frozen target weights — only available for non-quantized targets
    tok_embd = target_lm.get("token_embd.weight")
    out_w    = target_lm.get("output.weight", tok_embd) # tied
    out_norm = target_lm.get("output_norm.weight")
    if isinstance(tok_embd, dict):
        raise SystemExit("target tok_embd is quantized; this validator needs a BF16/F32 target. "
                         "Re-run with --target-model pointing at a non-quant GGUF.")

    # Step 0: fused = fc * features
    # feat is [feat_dim] = [n_layers * n_embd], reshape to [feat_dim, 1] for matmul
    fused = (fc_w @ feat[:, None])[:, 0]                # [n_embd]

    # Per-layer KV history accumulator
    k_history = [None] * n_decoder_layers
    v_history = [None] * n_decoder_layers
    rep = n_head // n_head_kv

    h_prev = None
    step_logits = []

    for s in range(seq_len):
        token = int(tokens[s + 1])  # head input at step s = tokens[idx + s + 1]
        emb = tok_embd[token]                            # [n_embd]
        x = emb + (fused if s == 0 else h_prev)          # [n_embd]

        for il in range(n_decoder_layers):
            attn_norm_w = weights[f"eagle3.decoder.blk.{il}.attn_norm.weight"]
            attn_q      = weights[f"eagle3.decoder.blk.{il}.attn_q.weight"]
            attn_k      = weights[f"eagle3.decoder.blk.{il}.attn_k.weight"]
            attn_v      = weights[f"eagle3.decoder.blk.{il}.attn_v.weight"]
            attn_out    = weights[f"eagle3.decoder.blk.{il}.attn_output.weight"]
            ffn_norm_w  = weights[f"eagle3.decoder.blk.{il}.ffn_norm.weight"]
            ffn_gate    = weights[f"eagle3.decoder.blk.{il}.ffn_gate.weight"]
            ffn_up      = weights[f"eagle3.decoder.blk.{il}.ffn_up.weight"]
            ffn_down    = weights[f"eagle3.decoder.blk.{il}.ffn_down.weight"]

            x_norm = rms_norm(x, attn_norm_w, norm_eps)
            q = (attn_q @ x_norm[:, None])[:, 0]         # [n_head*head_dim]
            k = (attn_k @ x_norm[:, None])[:, 0]         # [n_head_kv*head_dim]
            v = (attn_v @ x_norm[:, None])[:, 0]

            # ggml stores matmul output rows as h-outer, d-inner (m = h*head_dim + d).
            # numpy reshape (n_head, head_dim) preserves that mapping. Use
            # (n_head, T, head_dim, B) layout downstream so head_dim is contiguous.
            q_h = q.reshape(n_head,    1, head_dim, 1)     # [H, T_q=1, D, B=1]
            k_step = k.reshape(n_head_kv, 1, head_dim, 1)
            v_step = v.reshape(n_head_kv, 1, head_dim, 1)

            q_h    = rope(q_h,    [s], head_dim, freq_base)
            k_step = rope(k_step, [s], head_dim, freq_base)

            # KV history concat along T axis (axis=1 in (h, T, d, B))
            if s == 0:
                k_full = k_step
                v_full = v_step
            else:
                k_full = np.concatenate([k_history[il], k_step], axis=1)
                v_full = np.concatenate([v_history[il], v_step], axis=1)
            k_history[il] = k_full
            v_history[il] = v_full
            t_kv = k_full.shape[1]

            # GQA INTERLEAVED expansion: each kv-head appears `rep` consecutive
            # times in the H axis, so h_q // rep = h_kv.
            k_exp = np.repeat(k_full, rep, axis=0)         # (H, T_kv, D, B)
            v_exp = np.repeat(v_full, rep, axis=0)

            # Attention: scores[h, q, kv] = (q_h[h, q, :] · k_exp[h, kv, :]) / sqrt(D)
            scores = np.einsum('hqd,hkd->hqk', q_h[:,:,:,0], k_exp[:,:,:,0]) / np.sqrt(head_dim)
            scores = scores - scores.max(axis=-1, keepdims=True)
            attn_w = np.exp(scores)
            attn_w = attn_w / attn_w.sum(axis=-1, keepdims=True)

            attn = np.einsum('hqk,hkd->hqd', attn_w, v_exp[:,:,:,0])  # (H, T_q=1, D)
            # Pack back to (n_head*head_dim,) with h-outer, d-inner ordering
            attn_flat = attn[:, 0, :].reshape(n_head * head_dim)
            out_proj = (attn_out @ attn_flat[:, None])[:, 0]
            x = x + out_proj

            # FFN: silu(gate(x_ffn)) * up(x_ffn) -> down
            x_ffn = rms_norm(x, ffn_norm_w, norm_eps)
            g = silu((ffn_gate @ x_ffn[:, None])[:, 0])
            u = (ffn_up @ x_ffn[:, None])[:, 0]
            ffn_out = (ffn_down @ (g * u)[:, None])[:, 0]
            x = x + ffn_out

        h_prev = x

        # Logits
        normed = rms_norm(x, out_norm, norm_eps) if out_norm is not None else x
        logits = (out_w @ normed[:, None])[:, 0]
        step_logits.append(logits)

    return step_logits, tokens

# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eagle3-model", required=True)
    ap.add_argument("--target-model", required=True, help="Non-quantized GGUF (BF16/F32) for tok_embd + lm_head")
    ap.add_argument("--features", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--idx", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=4)
    args = ap.parse_args()

    print(f"loading EAGLE3 {args.eagle3_model}")
    meta, weights = load_eagle3_gguf(args.eagle3_model)
    print(f"  hparams: {dict(meta)}")

    n_embd       = int(meta["eagle3.hidden_size"])
    n_head       = int(meta["eagle3.n_head"])
    n_head_kv    = int(meta["eagle3.n_head_kv"])
    n_ff         = int(meta["eagle3.n_ff"])
    norm_eps     = float(meta["eagle3.norm_eps"])
    head_dim     = n_embd // n_head

    # Count decoder blocks by looking at weights
    n_decoder_layers = max(int(name.split('.')[3]) for name in weights if "decoder.blk" in name) + 1
    freq_base = 10000.0  # NEOX default for eagle3

    print(f"  n_embd={n_embd}, n_head={n_head}, n_head_kv={n_head_kv}, n_ff={n_ff}, "
          f"head_dim={head_dim}, n_decoder_layers={n_decoder_layers}")

    print(f"loading target lm weights {args.target_model}")
    target_lm = load_target_lm(args.target_model)

    print(f"loading example {args.idx}")
    feat, tokens, layer_idx, feat_n_embd = load_one_example(args.features, args.tokens, args.idx, args.seq_len)
    print(f"  feat shape: {feat.shape}, tokens (idx..idx+seq_len+2): {tokens.tolist()}")

    print(f"\n=== Python forward (matching training graph) ===")
    logits_list, _ = forward_eagle3_train(
        feat, tokens, weights, meta, target_lm,
        n_decoder_layers=n_decoder_layers,
        head_dim=head_dim, n_head=n_head, n_head_kv=n_head_kv,
        n_embd=n_embd, n_ff=n_ff, seq_len=args.seq_len,
        norm_eps=norm_eps, freq_base=freq_base)

    for s, lg in enumerate(logits_list):
        top1 = int(np.argmax(lg))
        target_top1 = int(tokens[s + 2])
        match = "✓" if top1 == target_top1 else "✗"
        print(f"  step {s}: python_top1={top1}  target_token={target_top1}  {match}")
        # Show top-3
        top3 = np.argsort(lg)[-3:][::-1]
        print(f"           top3: {[(int(t), float(lg[t])) for t in top3]}")

    print("\nUse this Python prediction as ground truth for the training graph.")
    print("Run llama-eagle3-calibrate against the SAME features/tokens position")
    print("and compare its draft prediction against python_top1 above.  If they")
    print("disagree, there's still a train/inference mismatch.")


if __name__ == "__main__":
    main()
