#!/usr/bin/env python3
"""Merge two EAGLE3 feature files into one.

Usage: python3 eagle3-merge-features.py <prefix_a> <prefix_b> <prefix_out>
  Merges <prefix>.features + <prefix>.tokens for each pair.

Supports both v1 and v2 feature file formats.
"""
import struct
import sys
import os

MAGIC = b'F3AE'


def read_header(path):
    """Read feature file header, returns (version, n_embd, n_layers, indices, n_tokens, header_size)."""
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == MAGIC, f"bad magic: {magic!r}"
        version = struct.unpack("<I", f.read(4))[0]
        n_embd = struct.unpack("<I", f.read(4))[0]

        if version >= 2:
            # v2: n_layers + indices[n_layers] + n_tokens
            n_layers = struct.unpack("<I", f.read(4))[0]
            indices = [struct.unpack("<i", f.read(4))[0] for _ in range(n_layers)]
            n_tokens = struct.unpack("<q", f.read(8))[0]
            header_size = 16 + n_layers * 4 + 8
        else:
            # v1: indices[3] + padding + n_tokens
            indices = [struct.unpack("<i", f.read(4))[0] for _ in range(3)]
            _padding = struct.unpack("<I", f.read(4))[0]
            n_tokens = struct.unpack("<q", f.read(8))[0]
            n_layers = 3
            header_size = 36

    return version, n_embd, n_layers, indices, n_tokens, header_size


def write_header(f, version, n_embd, n_layers, indices, n_tokens):
    """Write feature file header."""
    f.write(MAGIC)
    f.write(struct.pack("<I", version))
    f.write(struct.pack("<I", n_embd))

    if version >= 2:
        f.write(struct.pack("<I", n_layers))
        for idx in indices:
            f.write(struct.pack("<i", idx))
        f.write(struct.pack("<q", n_tokens))
    else:
        for idx in indices:
            f.write(struct.pack("<i", idx))
        f.write(struct.pack("<I", 0))  # padding
        f.write(struct.pack("<q", n_tokens))


def merge(feat_a, feat_b, feat_out, tok_a, tok_b, tok_out):
    va, n_embd_a, nl_a, idx_a, ntok_a, hsz_a = read_header(feat_a)
    vb, n_embd_b, nl_b, idx_b, ntok_b, hsz_b = read_header(feat_b)

    assert va == vb, f"version mismatch: {va} vs {vb}"
    assert n_embd_a == n_embd_b, f"n_embd mismatch: {n_embd_a} vs {n_embd_b}"
    assert idx_a == idx_b, f"layer_indices mismatch: {idx_a} vs {idx_b}"

    n_tok_total = ntok_a + ntok_b

    print(f"File A: {ntok_a:,} tokens ({os.path.getsize(feat_a) / 1e9:.1f} GB)")
    print(f"File B: {ntok_b:,} tokens ({os.path.getsize(feat_b) / 1e9:.1f} GB)")
    print(f"Total:  {n_tok_total:,} tokens")

    CHUNK = 64 * 1024 * 1024  # 64 MB

    with open(feat_out, "wb") as fout:
        write_header(fout, va, n_embd_a, nl_a, idx_a, n_tok_total)
        for src, hsz in [(feat_a, hsz_a), (feat_b, hsz_b)]:
            with open(src, "rb") as fin:
                fin.seek(hsz)
                while True:
                    chunk = fin.read(CHUNK)
                    if not chunk:
                        break
                    fout.write(chunk)

    # Merge tokens
    with open(tok_a, "rb") as f:
        count_a = struct.unpack("<Q", f.read(8))[0]
        tokens_a = f.read()
    with open(tok_b, "rb") as f:
        count_b = struct.unpack("<Q", f.read(8))[0]
        tokens_b = f.read()

    assert count_a == ntok_a, f"token count mismatch A: {count_a} vs {ntok_a}"
    assert count_b == ntok_b, f"token count mismatch B: {count_b} vs {ntok_b}"

    with open(tok_out, "wb") as f:
        f.write(struct.pack("<Q", n_tok_total))
        f.write(tokens_a)
        f.write(tokens_b)

    print(f"Wrote {feat_out} ({os.path.getsize(feat_out) / 1e9:.1f} GB)")
    print(f"Wrote {tok_out} ({os.path.getsize(tok_out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        print(f"Usage: {sys.argv[0]} <prefix_a> <prefix_b> <prefix_out>")
        print("  Merges <prefix>.features + <prefix>.tokens")
        sys.exit(1)

    a, b, out = sys.argv[1], sys.argv[2], sys.argv[3]
    merge(a + ".features", b + ".features", out + ".features",
          a + ".tokens", b + ".tokens", out + ".tokens")
