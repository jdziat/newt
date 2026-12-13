#!/usr/bin/env python3
"""DFlash diagnostic: investigate WHY accept rate plateaus.

Hypotheses tested:
  A. Mode collapse — head predicts same handful of tokens regardless of input
  B. Trivial baseline beats the head — just-predict-most-common-token rate
  C. Target labels are noisy — many positions have low-probability "ground truth"
  D. Feature signal is weak — features at layer 45 don't carry enough info to
     distinguish between candidate next tokens
"""
import argparse
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf  # noqa: E402

# Reuse the same forward as dflash-dataset-accept.py
sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
import importlib.util
spec = importlib.util.spec_from_file_location("daa", str(Path(__file__).parent / "dflash-dataset-accept.py"))
daa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(daa)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dflash-model", required=True)
    p.add_argument("--target-model", required=True)
    p.add_argument("--features", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--n-samples", type=int, default=128)
    p.add_argument("--max-token-idx", type=int, default=33000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    print("=" * 60)
    print("Loading dflash + target…")
    meta, weights = daa.load_dflash(args.dflash_model)
    tgt = daa.load_target(args.target_model)
    tok_embd = tgt["token_embd.weight"]

    n_embd_h, n_layers_h, layer_indices, n_tokens, header_size = daa.read_features_header(args.features)
    ctx_len    = int(meta["dflash.ctx_len"])
    block_size = int(meta["dflash.block_size"])
    n_embd     = int(meta["dflash.hidden_size"])
    mask_tok   = int(meta.get("dflash.mask_token_id", 0))
    feat_dim   = int(meta["dflash.n_feature_layers"]) * n_embd
    n_vocab    = tok_embd.shape[0]

    print(f"  ctx_len={ctx_len} block_size={block_size} n_vocab={n_vocab}")

    # ============================================================
    # A. Token distribution in the corpus (the "trivial baseline")
    # ============================================================
    print("\n=== A. Corpus token distribution ===")
    n_tok_for_dist = min(int(n_tokens), 1_000_000)
    with open(args.tokens, "rb") as f:
        f.seek(8)
        sample = np.frombuffer(f.read(n_tok_for_dist * 4), dtype=np.int32)
    counter = Counter(sample.tolist())
    most_common = counter.most_common(10)
    print(f"  Sampled {len(sample)} tokens, {len(counter)} unique.")
    print(f"  Top 10 tokens (id, count, frac):")
    total = len(sample)
    for tok, cnt in most_common:
        # Best-effort decode (Q8_0 dequant won't have vocab; just show id)
        print(f"    {tok:>7d}  {cnt:>7d}  ({100.0*cnt/total:5.2f}%)")
    top1_id, top1_cnt = most_common[0]
    print(f"  Trivial baseline accept rate (always predict {top1_id}): {100.0*top1_cnt/total:.2f}%")

    # ============================================================
    # B. Mode collapse — what does the head predict most often?
    # ============================================================
    print("\n=== B. Head's prediction distribution ===")
    rng = np.random.default_rng(args.seed)
    max_idx = min(int(n_tokens) - ctx_len - block_size - 2, args.max_token_idx)
    sample_indices = rng.integers(0, max_idx, size=args.n_samples)

    all_preds_mask = []
    all_preds_tf = []
    all_targets = []

    for idx in sample_indices:
        idx = int(idx)
        feats = daa.read_features(args.features, header_size, idx, ctx_len, feat_dim)
        feat_idx = idx + ctx_len - 1
        toks = daa.read_tokens(args.tokens, feat_idx + 1, block_size + 1)

        # Both modes
        ctx_positions = np.arange(ctx_len, dtype=np.int32)
        block_in_mask = np.full(block_size, mask_tok, dtype=np.int32)
        block_in_mask[0] = toks[0]
        block_in_tf = toks[:block_size].astype(np.int32)
        targets = toks[1:block_size + 1]

        logits_mask = daa.forward(feats, ctx_positions, block_in_mask, weights, meta, tok_embd)
        logits_tf   = daa.forward(feats, ctx_positions, block_in_tf,   weights, meta, tok_embd)

        all_preds_mask.append(logits_mask.argmax(axis=-1))
        all_preds_tf.append(logits_tf.argmax(axis=-1))
        all_targets.append(targets)

    preds_mask = np.concatenate(all_preds_mask)   # (n_samples * block_size,)
    preds_tf   = np.concatenate(all_preds_tf)
    targets    = np.concatenate(all_targets)

    print(f"  Total predictions: {preds_mask.size}")
    pred_counter_mask = Counter(preds_mask.tolist())
    pred_counter_tf   = Counter(preds_tf.tolist())
    print(f"  Unique predictions (mask):   {len(pred_counter_mask)}/{n_vocab} = {100.0*len(pred_counter_mask)/n_vocab:.4f}%")
    print(f"  Unique predictions (teach):  {len(pred_counter_tf)}/{n_vocab} = {100.0*len(pred_counter_tf)/n_vocab:.4f}%")
    print(f"  Top 10 mask predictions:")
    for tok, cnt in pred_counter_mask.most_common(10):
        marker = " ← in corpus top-10" if tok in {t for t, _ in most_common} else ""
        print(f"    {tok:>7d}  {cnt:>5d}  ({100.0*cnt/preds_mask.size:5.2f}%){marker}")
    print(f"  Top 10 teacher_forced predictions:")
    for tok, cnt in pred_counter_tf.most_common(10):
        marker = " ← in corpus top-10" if tok in {t for t, _ in most_common} else ""
        print(f"    {tok:>7d}  {cnt:>5d}  ({100.0*cnt/preds_tf.size:5.2f}%){marker}")

    # ============================================================
    # C. Target distribution — what are we trying to predict?
    # ============================================================
    print("\n=== C. Target token distribution (what the head is asked to predict) ===")
    target_counter = Counter(targets.tolist())
    print(f"  Unique targets in this {len(targets)}-prediction sample: {len(target_counter)}")
    print(f"  Top 10 targets:")
    for tok, cnt in target_counter.most_common(10):
        print(f"    {tok:>7d}  {cnt:>5d}  ({100.0*cnt/len(targets):5.2f}%)")
    # Constant-prediction accept rate using corpus top-1
    const_pred = top1_id
    const_correct = (targets == const_pred).sum()
    print(f"  Constant-{const_pred} baseline on these targets: {const_correct}/{len(targets)} = {100.0*const_correct/len(targets):.2f}%")

    # ============================================================
    # D. Per-position prediction behavior
    # ============================================================
    print("\n=== D. Per-position prediction-token diversity ===")
    print(f"  Number of unique tokens predicted at each position (mask mode):")
    print(f"    pos | unique | top-1 freq | top-1 token")
    preds_mask_2d = preds_mask.reshape(args.n_samples, block_size)
    for p in range(block_size):
        col = preds_mask_2d[:, p]
        c = Counter(col.tolist())
        top_tok, top_cnt = c.most_common(1)[0]
        print(f"    {p:>3d} | {len(c):>5d}  | {100.0*top_cnt/args.n_samples:5.1f}%  | {top_tok}")

    # ============================================================
    # E. Top-5 "if we knew which top-5 candidate, accept rate"
    #    (oracle performance — upper bound for re-ranking schemes)
    # ============================================================
    print("\n=== E. Oracle candidate analysis ===")
    # Rerun once to get top-5 lists
    pos_correct_top1 = 0
    pos_correct_top5 = 0
    pos_correct_top1_tf = 0
    pos_correct_top5_tf = 0
    pos_correct_top10 = 0
    pos_correct_top20 = 0
    n_total = 0
    for s, idx in enumerate(sample_indices):
        idx = int(idx)
        feats = daa.read_features(args.features, header_size, idx, ctx_len, feat_dim)
        feat_idx = idx + ctx_len - 1
        toks = daa.read_tokens(args.tokens, feat_idx + 1, block_size + 1)
        block_in = np.full(block_size, mask_tok, dtype=np.int32); block_in[0] = toks[0]
        targets_b = toks[1:block_size + 1]
        ctx_positions = np.arange(ctx_len, dtype=np.int32)
        logits = daa.forward(feats, ctx_positions, block_in, weights, meta, tok_embd)

        for p in range(block_size):
            t = int(targets_b[p])
            if 0 <= t < n_vocab:
                top20 = np.argsort(-logits[p])[:20]
                pos_correct_top1  += (top20[0] == t)
                pos_correct_top5  += (t in top20[:5])
                pos_correct_top10 += (t in top20[:10])
                pos_correct_top20 += (t in top20[:20])
                n_total += 1
    print(f"  Mask-mode accept rate at varying k:")
    print(f"    top-1:  {pos_correct_top1}/{n_total}  = {100.0*pos_correct_top1/n_total:5.2f}%")
    print(f"    top-5:  {pos_correct_top5}/{n_total}  = {100.0*pos_correct_top5/n_total:5.2f}%")
    print(f"    top-10: {pos_correct_top10}/{n_total} = {100.0*pos_correct_top10/n_total:5.2f}%")
    print(f"    top-20: {pos_correct_top20}/{n_total} = {100.0*pos_correct_top20/n_total:5.2f}%")
    print(f"  Random top-k baseline: top-1={1/n_vocab:.2e}, top-20={20/n_vocab:.2e}")

if __name__ == "__main__":
    main()
