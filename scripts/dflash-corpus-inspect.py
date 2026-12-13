#!/usr/bin/env python3
"""Inspect the DFlash training corpus by decoding tokens.

Reveals: what the training data actually IS — English text, code, multilingual,
structured data, etc. Compares this against where the head will be deployed.

Outputs:
  - Decode top-K most-frequent tokens to show what tokens dominate
  - Sample N contiguous slices and decode them as text
  - Categorize tokens by Unicode block (ASCII / CJK / Cyrillic / etc.)
"""
import argparse
import struct
import sys
import unicodedata
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
import gguf  # noqa: E402


def load_tokenizer(target_path):
    """Load tokens list from Gemma-4 GGUF tokenizer.ggml.tokens."""
    r = gguf.GGUFReader(target_path)
    for f in r.fields.values():
        if f.name == "tokenizer.ggml.tokens":
            tokens = []
            for offset_idx in f.data:
                try:
                    tokens.append(bytes(f.parts[offset_idx]).decode("utf-8", errors="replace"))
                except Exception:
                    tokens.append(f"<bad{offset_idx}>")
            return tokens
    raise RuntimeError("tokenizer.ggml.tokens not found")


def categorize(s):
    """Best-effort Unicode block category for a decoded string."""
    if not s:
        return "empty"
    cats = []
    for ch in s:
        if ch.isascii():
            if ch.isspace():
                cats.append("ascii_ws")
            elif ch.isdigit():
                cats.append("ascii_digit")
            elif ch.isalpha():
                cats.append("ascii_alpha")
            else:
                cats.append("ascii_punct")
        else:
            try:
                name = unicodedata.name(ch, "")
                if "CJK" in name or "HIRAGANA" in name or "KATAKANA" in name:
                    cats.append("cjk")
                elif "CYRILLIC" in name:
                    cats.append("cyrillic")
                elif "ARABIC" in name:
                    cats.append("arabic")
                elif "DEVANAGARI" in name or "TAMIL" in name or "BENGALI" in name:
                    cats.append("indic")
                elif "HEBREW" in name:
                    cats.append("hebrew")
                else:
                    cats.append("other_unicode")
            except Exception:
                cats.append("unknown")
    # Pick the dominant category
    return Counter(cats).most_common(1)[0][0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--target-model", required=True)
    p.add_argument("--tokens", required=True)
    p.add_argument("--n-tokens-sample", type=int, default=1_000_000,
                   help="how many tokens to sample for distribution analysis")
    p.add_argument("--n-text-slices", type=int, default=10,
                   help="how many contiguous text samples to decode and print")
    p.add_argument("--slice-length", type=int, default=128,
                   help="tokens per text sample")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    print("Loading tokenizer from", args.target_model)
    vocab = load_tokenizer(args.target_model)
    print(f"  vocab size: {len(vocab)}")

    # Read header from tokens file
    with open(args.tokens, "rb") as f:
        n_tokens = struct.unpack("<Q", f.read(8))[0]
        f.seek(8)
        n_to_read = min(args.n_tokens_sample, n_tokens)
        sample = np.frombuffer(f.read(n_to_read * 4), dtype=np.int32)

    print(f"\n=== Corpus stats ===")
    print(f"  total tokens in file: {n_tokens}")
    print(f"  sampled: {len(sample)}")
    print(f"  unique tokens: {len(set(sample.tolist()))}")
    print(f"  token id range: [{sample.min()}, {sample.max()}]")

    # Top-K with decoded values
    counter = Counter(sample.tolist())
    print(f"\n=== Top 30 tokens (decoded) ===")
    print(f"  {'rank':>4}  {'id':>7}  {'count':>7}  {'frac':>6}  {'category':>14}  decoded")
    for rank, (tok, cnt) in enumerate(counter.most_common(30), 1):
        decoded = vocab[tok] if tok < len(vocab) else "<oob>"
        cat = categorize(decoded)
        # Repr of decoded so whitespace is visible
        print(f"  {rank:>4}  {tok:>7}  {cnt:>7}  {100.0*cnt/len(sample):5.2f}%  {cat:>14}  {repr(decoded)[:60]}")

    # Category breakdown across the whole sample
    print(f"\n=== Token category breakdown (by frequency) ===")
    cat_counts = Counter()
    for tok, cnt in counter.items():
        decoded = vocab[tok] if tok < len(vocab) else ""
        cat_counts[categorize(decoded)] += cnt
    for cat, cnt in cat_counts.most_common():
        print(f"  {cat:>16}  {cnt:>9}  ({100.0*cnt/len(sample):5.2f}%)")

    # Decode contiguous text slices to show what the corpus actually contains
    print(f"\n=== {args.n_text_slices} contiguous text slices (each {args.slice_length} tokens) ===")
    rng = np.random.default_rng(args.seed)
    max_start = len(sample) - args.slice_length - 1
    starts = rng.integers(0, max_start, size=args.n_text_slices)
    for i, start in enumerate(starts):
        slice_toks = sample[int(start):int(start) + args.slice_length]
        try:
            decoded = "".join(
                vocab[t] if 0 <= int(t) < len(vocab) else f"<{int(t)}>"
                for t in slice_toks
            )
        except Exception as e:
            decoded = f"<decode error: {e}>"
        print(f"\n--- slice {i+1} (offset {int(start)}) ---")
        # Trim to ~500 chars for printing
        print(decoded[:500] + ("..." if len(decoded) > 500 else ""))


if __name__ == "__main__":
    main()
