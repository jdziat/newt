#!/usr/bin/env python3
"""Validate DFlash inference graph matches training graph.

Loads the trained DFlash GGUF weights and the target model,
runs a forward pass manually in Python (matching training exactly),
then compares to what the C++ inference produces.

Usage:
  python3 scripts/validate-dflash-inference.py \
    --dflash-model ~/data/dflash-features-v3/dflash-v3.best.gguf \
    --target-model /opt/llama/models/Qwen3-Coder-Next-UD-Q4_K_XL.gguf \
    --features ~/data/dflash-features-v3/features \
    --tokens ~/data/dflash-features-v3/features.tokens
"""

import argparse
import struct
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf


def load_dflash_weights(path):
    """Load all DFlash weights from GGUF into numpy arrays."""
    reader = gguf.GGUFReader(path)

    meta = {}
    for field in reader.fields.values():
        if field.name.startswith("dflash"):
            parts = field.parts
            if len(parts) > 0:
                val = parts[-1]
                if hasattr(val, '__len__') and len(val) == 1:
                    val = val[0]
                meta[field.name] = val

    weights = {}
    for tensor in reader.tensors:
        if tensor.tensor_type == 0:  # F32
            data = np.frombuffer(tensor.data, dtype=np.float32).copy()
            # gguf stores in column-major, reshape accordingly
            if len(tensor.shape) == 2:
                data = data.reshape(tensor.shape[1], tensor.shape[0])  # [out, in] for matmul
            weights[tensor.name] = data
        else:
            print(f"  WARNING: tensor {tensor.name} is type {tensor.tensor_type}, skipping")

    return meta, weights


def _dequant_q8_0(raw_bytes, shape):
    block_size = 32
    bpb = 34
    n_elements = int(np.prod(shape))
    n_blocks = n_elements // block_size
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)[: n_blocks * bpb].reshape(n_blocks, bpb)
    scales = np.frombuffer(arr[:, :2].tobytes(), dtype=np.float16).astype(np.float32)
    qs = arr[:, 2:].view(np.int8).astype(np.float32)
    deq = qs * scales[:, None]
    return deq.reshape(shape).astype(np.float32)

def load_target_weights(path):
    """Load tok_embd and output weights from target model GGUF; handles F32, F16, Q8_0."""
    reader = gguf.GGUFReader(path)
    weights = {}
    for tensor in reader.tensors:
        if tensor.name not in ("token_embd.weight", "output.weight", "output_norm.weight"):
            continue
        if tensor.tensor_type == 0:    # F32
            data = np.frombuffer(tensor.data, dtype=np.float32).copy()
        elif tensor.tensor_type == 1:  # F16
            data = np.frombuffer(tensor.data, dtype=np.float16).astype(np.float32)
        elif tensor.tensor_type == 8:  # Q8_0
            data = _dequant_q8_0(tensor.data, list(tensor.shape)[::-1])
        else:
            print(f"  Target {tensor.name}: type={tensor.tensor_type} can't dequant")
            weights[tensor.name] = {"quantized": True, "shape": tensor.shape, "type": tensor.tensor_type}
            continue
        if len(tensor.shape) == 2:
            data = data.reshape(tensor.shape[1], tensor.shape[0])
        weights[tensor.name] = data
        print(f"  loaded {tensor.name}: shape={data.shape}")
    return weights


def load_features(features_path, tokens_path, idx=0, n_layers=5, n_embd=2048):
    """Load one training example's features and tokens."""
    feat_dim = n_layers * n_embd

    # Read features header
    with open(features_path, "rb") as f:
        magic = struct.unpack("<I", f.read(4))[0]
        version = struct.unpack("<I", f.read(4))[0]
        n_embd_file = struct.unpack("<I", f.read(4))[0]
        n_layers_file = struct.unpack("<I", f.read(4))[0]
        layer_indices = [struct.unpack("<i", f.read(4))[0] for _ in range(n_layers_file)]
        n_tokens = struct.unpack("<Q", f.read(8))[0]
        header_size = 4 + 4 + 4 + 4 + n_layers_file * 4 + 8

        print(f"Features: {n_tokens} tokens, n_embd={n_embd_file}, n_layers={n_layers_file}, layers={layer_indices}")

        # Read feature at position idx
        offset = header_size + idx * feat_dim * 4
        f.seek(offset)
        features = np.frombuffer(f.read(feat_dim * 4), dtype=np.float32).copy()

    # Read tokens
    with open(tokens_path, "rb") as f:
        n_tok_file = struct.unpack("<Q", f.read(8))[0]
        f.seek(8 + idx * 4)
        # Read block_size + 2 tokens starting at idx
        tokens = np.frombuffer(f.read(20 * 4), dtype=np.int32).copy()

    return features, tokens, layer_indices


def rms_norm(x, weight, eps=1e-6):
    """RMSNorm."""
    variance = np.mean(x ** 2, axis=-1, keepdims=True)
    x_normed = x / np.sqrt(variance + eps)
    return x_normed * weight


def silu(x):
    return x / (1.0 + np.exp(-x))


def rope(x, pos, theta=5000000.0):
    """Apply RoPE to x of shape [head_dim, n_heads, n_pos] at given positions."""
    head_dim = x.shape[0]
    n_heads = x.shape[1]
    n_pos = x.shape[2]

    result = x.copy()
    for p in range(n_pos):
        position = pos[p]
        for h in range(n_heads):
            for i in range(0, head_dim, 2):
                freq = 1.0 / (theta ** (float(i) / head_dim))
                angle = position * freq
                cos_val = np.cos(angle)
                sin_val = np.sin(angle)
                x0 = x[i, h, p]
                x1 = x[i+1, h, p]
                result[i, h, p] = x0 * cos_val - x1 * sin_val
                result[i+1, h, p] = x0 * sin_val + x1 * cos_val
    return result


def forward_pass(features, block_tokens, weights, target_weights, meta, block_size=16):
    """Simulate the training forward pass in Python."""
    n_embd = int(meta.get("dflash.hidden_size", 2048))
    n_head = int(meta.get("dflash.n_head", 16))
    n_head_kv = int(meta.get("dflash.n_head_kv", 2))
    n_ff = int(meta.get("dflash.n_ff", 5120))
    n_decoder_layers = int(meta.get("dflash.n_decoder_layers", 8))
    head_dim = n_embd // n_head
    norm_eps = float(meta.get("dflash.norm_eps", 1e-6))
    rope_theta = float(meta.get("dflash.rope_theta", 5000000.0))

    print(f"\nForward pass: n_embd={n_embd}, n_head={n_head}, n_head_kv={n_head_kv}, head_dim={head_dim}")
    print(f"  n_ff={n_ff}, n_layers={n_decoder_layers}, rope_theta={rope_theta}")

    # Step 1: FC projection
    fc_w = weights["dflash.fc.weight"]  # [n_embd, feat_dim]
    fused = fc_w @ features  # [n_embd]
    print(f"  FC output: mean={fused.mean():.4f}, std={fused.std():.4f}, max={np.abs(fused).max():.4f}")

    # Step 2: Token embeddings
    # In training, tok_embd is F32. Target model is quantized.
    tok_embd = target_weights.get("token_embd.weight")
    if isinstance(tok_embd, dict):
        print(f"  WARNING: tok_embd is quantized ({tok_embd['type']}), can't dequantize in Python")
        print(f"  Using random embeddings for validation (won't match inference)")
        tok_embd_data = np.random.randn(151936, n_embd).astype(np.float32) * 0.01
    else:
        tok_embd_data = tok_embd  # [vocab, n_embd]

    # Only use position 0 for validation (anchor token)
    token_0 = block_tokens[1]  # tokens[idx+1] is the anchor
    print(f"  Anchor token: {token_0}")

    emb_0 = tok_embd_data[token_0]  # [n_embd]

    # For zero_future_embs: positions 1+ are zero
    block_embs = np.zeros((n_embd, block_size), dtype=np.float32)
    block_embs[:, 0] = emb_0

    # Step 3: x = block_embs + broadcast(fused)
    x = block_embs + fused[:, np.newaxis]  # broadcast fused across all positions
    print(f"  x after add: mean={x.mean():.4f}, std={x.std():.4f}")

    # Position IDs (training uses [0, 1, ..., block_size] for KV, [1, ..., block_size] for Q)
    kv_pos = np.arange(block_size + 1, dtype=np.int32)  # [0, 1, ..., block_size]
    q_pos = np.arange(1, block_size + 1, dtype=np.int32)  # [1, 2, ..., block_size]

    # Step 4: Decoder layers
    for il in range(n_decoder_layers):
        prefix = f"dflash.decoder.blk.{il}"

        # Pre-norm
        attn_norm_w = weights[f"{prefix}.attn_norm.weight"]
        x_norm = rms_norm(x.T, attn_norm_w, norm_eps).T  # norm along n_embd dim

        # Also norm fused for KV injection (per-layer, like training)
        tgt_norm = rms_norm(fused, attn_norm_w, norm_eps)

        # Q, K, V projections
        q_w = weights[f"{prefix}.attn_q.weight"]  # [n_head*head_dim, n_embd]
        k_w = weights[f"{prefix}.attn_k.weight"]  # [n_head_kv*head_dim, n_embd]
        v_w = weights[f"{prefix}.attn_v.weight"]  # [n_head_kv*head_dim, n_embd]

        q = q_w @ x_norm  # [n_head*head_dim, block_size]
        k_tgt = k_w @ tgt_norm[:, np.newaxis]  # [n_head_kv*head_dim, 1]
        k_dft = k_w @ x_norm  # [n_head_kv*head_dim, block_size]
        k = np.concatenate([k_tgt, k_dft], axis=1)  # [n_head_kv*head_dim, 1+block_size]

        v_tgt = v_w @ tgt_norm[:, np.newaxis]
        v_dft = v_w @ x_norm
        v = np.concatenate([v_tgt, v_dft], axis=1)

        # Reshape for RoPE: [head_dim, n_heads, n_pos]
        q_3d = q.reshape(head_dim, n_head, block_size)
        k_3d = k.reshape(head_dim, n_head_kv, block_size + 1)

        # Apply RoPE
        q_3d = rope(q_3d, q_pos, rope_theta)
        k_3d = rope(k_3d, kv_pos, rope_theta)

        # Simple attention (no GQA expansion for simplicity, just position 0)
        # For position 0: Q[0] attends to all K positions
        # Q for pos 0: [head_dim, n_head]
        # K: [head_dim, n_head_kv, kv_len]

        # For validation, just check position 0's logits
        if il == 0:
            print(f"  Layer 0 Q[pos0] stats: mean={q_3d[:,:,0].mean():.4f}, std={q_3d[:,:,0].std():.4f}")
            print(f"  Layer 0 K[tgt] stats: mean={k_3d[:,:,0].mean():.4f}, std={k_3d[:,:,0].std():.4f}")

        # Full attention with GQA
        n_rep = n_head // n_head_kv
        kv_len = block_size + 1

        # Expand K/V for GQA
        k_expanded = np.repeat(k_3d, n_rep, axis=1)  # [head_dim, n_head, kv_len]
        v_3d = v.reshape(head_dim, n_head_kv, kv_len)
        v_expanded = np.repeat(v_3d, n_rep, axis=1)  # [head_dim, n_head, kv_len]

        # Scores: Q^T @ K / sqrt(head_dim)
        scale = 1.0 / np.sqrt(head_dim)
        # For each head: scores[kv, q] = sum_d(Q[d,h,q] * K[d,h,kv]) * scale
        scores = np.einsum("dhq,dhk->hkq", q_3d, k_expanded) * scale  # [n_head, kv_len, block_size]

        # Softmax
        scores_max = scores.max(axis=1, keepdims=True)
        scores_exp = np.exp(scores - scores_max)
        scores_sum = scores_exp.sum(axis=1, keepdims=True)
        attn_weights = scores_exp / scores_sum

        # Weighted values
        attn_out = np.einsum("hkq,dhk->dhq", attn_weights, v_expanded)  # [head_dim, n_head, block_size]
        attn_out = attn_out.reshape(n_head * head_dim, block_size)

        # Output projection
        o_w = weights[f"{prefix}.attn_output.weight"]  # [n_embd, n_head*head_dim]
        attn_out = o_w @ attn_out

        # Residual
        x = x + attn_out

        # FFN
        ffn_norm_w = weights[f"{prefix}.ffn_norm.weight"]
        x_ffn = rms_norm(x.T, ffn_norm_w, norm_eps).T

        gate_w = weights[f"{prefix}.ffn_gate.weight"]  # [n_ff, n_embd]
        up_w = weights[f"{prefix}.ffn_up.weight"]  # [n_ff, n_embd]
        down_w = weights[f"{prefix}.ffn_down.weight"]  # [n_embd, n_ff]

        gate = silu(gate_w @ x_ffn) * (up_w @ x_ffn)
        ffn_out = down_w @ gate

        x = x + ffn_out

    # Step 5: Output norm
    out_norm_w = weights.get("dflash.output_norm.weight")
    if out_norm_w is not None:
        x_normed = rms_norm(x.T, out_norm_w, norm_eps).T
    else:
        x_normed = x

    print(f"\n  Final hidden (pos 0): mean={x_normed[:, 0].mean():.4f}, std={x_normed[:, 0].std():.4f}")

    # Step 6: LM head — Gemma-4 uses tied embeddings (output = token_embd^T),
    # so fall back to token_embd when output.weight is absent.
    output_w = target_weights.get("output.weight")
    if output_w is None or isinstance(output_w, dict):
        print(f"  output.weight not available, falling back to tied tok_embd")
        output_w = target_weights.get("token_embd.weight")
    if output_w is None or isinstance(output_w, dict):
        print(f"  no usable output weight, returning hidden state")
        return x_normed
    if x_normed.ndim == 1:
        x_normed = x_normed[:, np.newaxis]
    logits = output_w @ x_normed  # [vocab, block_size]
    if True:
        top5_pos0 = np.argsort(logits[:, 0])[-5:][::-1]
        print(f"\n  Position 0 top-5 token IDs: {top5_pos0}")
        print(f"  Position 0 top-5 logits: {logits[top5_pos0, 0]}")

        target_token = block_tokens[2]  # tokens[idx+2] is the target for position 0
        print(f"  Target token: {target_token}, logit: {logits[target_token, 0]:.4f}")
        print(f"  Target rank: {(logits[:, 0] > logits[target_token, 0]).sum()}")

        return logits


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dflash-model", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--features", required=True)
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--idx", type=int, default=100, help="Feature index to test")
    args = parser.parse_args()

    print("Loading DFlash weights...")
    meta, weights = load_dflash_weights(args.dflash_model)
    print(f"  Loaded {len(weights)} tensors")
    for k, v in meta.items():
        print(f"  {k} = {v}")

    print("\nLoading target model weights...")
    target_weights = load_target_weights(args.target_model)

    n_layers = int(meta.get("dflash.n_feature_layers", 5))
    n_embd = int(meta.get("dflash.hidden_size", 2048))
    block_size = int(meta.get("dflash.block_size", 16))

    print(f"\nLoading features at index {args.idx}...")
    features, tokens, layer_indices = load_features(args.features, args.tokens, args.idx, n_layers, n_embd)
    print(f"  Feature stats: mean={features.mean():.4f}, std={features.std():.4f}")
    print(f"  Tokens[idx:idx+18]: {tokens[:18]}")

    print("\n" + "="*60)
    print("Running Python forward pass (should match training)")
    print("="*60)
    result = forward_pass(features, tokens, weights, target_weights, meta, block_size)

    print("\n" + "="*60)
    print("VALIDATION COMPLETE")
    print("="*60)
    print("\nTo compare with C++ inference:")
    print("1. Add debug logging to llama_dflash_eval() to print the same stats")
    print("2. Feed the same features + token to the server")
    print("3. Compare hidden state / logit values")


if __name__ == "__main__":
    main()
