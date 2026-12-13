#!/usr/bin/env python3
"""Real-text prompt for the per-layer diff: tokenize TEXT_FILE with the checkpoint's tokenizer.json (HF `tokenizers`), keep the first N ids, write them
space separated (the TOKENS.txt of dsv4-dump-run). Fails when the text is too short, so a 4608-token prompt is never silently shorter.

  make_prompt_tokens.py TOKENIZER_JSON TEXT_FILE N OUT [--bos ID]
"""
import sys
from pathlib import Path


def make(tokenizer_json, text_file, n, out, bos=None):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(tokenizer_json))
    ids = tok.encode(Path(text_file).read_text(encoding="utf-8"), add_special_tokens=False).ids
    if bos is not None:
        ids = [bos] + ids
    if len(ids) < n:
        raise SystemExit(f"{text_file} gives only {len(ids)} tokens, need {n}")
    Path(out).write_text(" ".join(map(str, ids[:n])))
    return ids[:n]


if __name__ == "__main__":
    a = sys.argv[1:]
    bos = int(a[a.index("--bos") + 1]) if "--bos" in a else None
    make(a[0], a[1], int(a[2]), a[3], bos)
