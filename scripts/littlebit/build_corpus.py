#!/usr/bin/env python3
"""Multi-domain tokenized distillation corpus builder for LittleBit QAT (both Python Stage 1/2 and native lbqat).

Synthesizes glm-5.3-flash-little-bit/scripts/build_multidomain_corpus.py and
littlebit-biteme/scripts/qwen4_qat/make_mixed_corpus.py:
  - Prevents C4-only expert starvation by mixing prose, code, reasoning/CoT, and chat/tool-use domains
  - Presets:
      * `balanced`:   40% prose / 30% code / 20% reasoning / 10% chat
      * `code-heavy`: 12% prose / 65% code / 15% reasoning / 8% chat
  - Blake2b deduplication guarantees held-out per-domain eval blocks are strictly disjoint from training
  - Writes BOTH PyTorch tensors (`train.pt`, `eval_by_domain.pt`) for `moe_pipeline/stage1.py` & `stage2.py`
    AND flat `.npy` arrays (`train_ids.npy`, `val_ids.npy`) for `qat.py` and native `llama-lbqat`
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import random
from pathlib import Path

import numpy as np
import torch

PRESETS = {
    "balanced": "prose=0.40,code=0.30,reasoning=0.20,chat=0.10",
    "code-heavy": "prose=0.12,code=0.65,reasoning=0.15,chat=0.08",
}


def extract_text(obj, text_keys=("text", "content", "code", "body"), min_len: int = 120) -> str:
    if isinstance(obj, str):
        return obj if len(obj) >= min_len else ""
    if not isinstance(obj, dict):
        return ""
    msgs = obj.get("messages") or obj.get("conversations")
    if isinstance(msgs, list):
        chunks = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = m.get("role") or m.get("from") or "user"
            content = m.get("content") or m.get("value") or ""
            if isinstance(content, str) and content:
                chunks.append(f"<|{role}|>\n{content}")
        txt = "\n".join(chunks)
        return txt if len(txt) >= min_len else ""
    parts = []
    for k in text_keys:
        v = obj.get(k)
        if isinstance(v, str) and len(v) > 20:
            parts.append(v)
    txt = "\n\n".join(parts)
    return txt if len(txt) >= min_len else ""


def iter_local_jsonl(path: str, text_keys=("text", "content", "code", "body"), min_len: int = 200):
    """Stream `.jsonl`, `.jsonl.gz`, or `.jsonl.zst` files yielding extracted text documents."""
    if path.endswith(".zst"):
        import zstandard as zstd
        dctx = zstd.ZstdDecompressor()
        with open(path, "rb") as fh:
            with dctx.stream_reader(fh) as reader:
                for line in io.TextIOWrapper(reader, encoding="utf-8", errors="ignore"):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    txt = extract_text(obj, text_keys=text_keys, min_len=min_len)
                    if txt:
                        yield txt
    else:
        opener = gzip.open if path.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                txt = extract_text(obj, text_keys=text_keys, min_len=min_len)
                if txt:
                    yield txt


def iter_hf_stream(spec: str, text_keys: tuple[str, ...]):
    from datasets import load_dataset

    parts = spec.split("::")
    repo = parts[0]
    subset = parts[1] if len(parts) > 1 and parts[1] else None
    split = parts[2] if len(parts) > 2 and parts[2] else "train"
    ds = load_dataset(repo, subset, split=split, streaming=True)
    for row in ds:
        txt = extract_text(row, text_keys=text_keys, min_len=120)
        if txt:
            yield txt


def collect_domain_blocks(
    domain: str,
    iterator,
    tokenize_fn,
    eos_id: int | None,
    seq: int,
    n_train_blocks: int,
    n_eval_blocks: int,
    seen_hashes: set[str],
    log=print,
) -> tuple[list[list[int]], list[list[int]]]:
    """Pack documents into contiguous `seq`-token blocks, keeping eval strictly disjoint from train."""
    eval_blocks: list[list[int]] = []
    train_blocks: list[list[int]] = []
    buf: list[int] = []
    need_total = n_eval_blocks + n_train_blocks
    for txt in iterator:
        h = hashlib.blake2b(txt[:512].encode("utf-8", errors="ignore"), digest_size=8).hexdigest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        ids = tokenize_fn(txt)
        if len(ids) < 32:
            continue
        buf.extend(ids[: seq * 4])
        if eos_id is not None:
            buf.append(int(eos_id))
        while len(buf) >= seq:
            blk = buf[:seq]
            buf = buf[seq:]
            if len(eval_blocks) < n_eval_blocks:
                eval_blocks.append(blk)
            else:
                train_blocks.append(blk)
            if len(eval_blocks) + len(train_blocks) >= need_total:
                log(f"[{domain:9s}] collected {len(train_blocks)} train + {len(eval_blocks)} eval blocks (seq={seq})")
                return train_blocks, eval_blocks
    raise RuntimeError(
        f"[{domain}] exhausted source with {len(train_blocks)}/{n_train_blocks} train "
        f"and {len(eval_blocks)}/{n_eval_blocks} eval blocks"
    )


def build_corpus(
    sources: dict,
    tokenize_fn,
    eos_id: int | None,
    *,
    mix: dict[str, float],
    total_tokens: int,
    eval_tokens: int,
    seq: int,
    seed: int,
    out_dir: str | Path,
    tokenizer_name: str = "",
    log=print,
) -> dict:
    wsum = sum(mix.values())
    weights = {k: v / wsum for k, v in mix.items() if v > 0}
    total_train_blocks = max(1, total_tokens // seq)
    total_eval_blocks = max(len(weights), eval_tokens // seq)

    seen: set[str] = set()
    all_train: list[tuple[str, list[int]]] = []
    eval_by_domain: dict[str, torch.Tensor] = {}
    meta = {"tokenizer": tokenizer_name, "seq": seq, "mix": weights, "domains": {}}

    for dom, frac in weights.items():
        ntr = max(1, int(round(total_train_blocks * frac)))
        nev = max(1, int(round(total_eval_blocks * frac)))
        tr_b, ev_b = collect_domain_blocks(dom, sources[dom], tokenize_fn, eos_id, seq, ntr, nev, seen, log=log)
        all_train.extend((dom, b) for b in tr_b)
        eval_by_domain[dom] = torch.tensor(ev_b, dtype=torch.int32)
        meta["domains"][dom] = {"train_blocks": len(tr_b), "eval_blocks": len(ev_b)}

    rng = random.Random(seed)
    rng.shuffle(all_train)
    train_tensor = torch.tensor([b for _, b in all_train], dtype=torch.int32)
    val_flat = torch.cat([t.reshape(-1) for t in eval_by_domain.values()], dim=0)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.save(train_tensor, out / "train.pt")
    torch.save(eval_by_domain, out / "eval_by_domain.pt")
    # Also write flat .npy token arrays for qat.py and native C++ llama-lbqat!
    np.save(out / "train_ids.npy", train_tensor.reshape(-1).numpy().astype(np.int32))
    np.save(out / "val_ids.npy", val_flat.numpy().astype(np.int32))

    meta["total_train_tokens"] = int(train_tensor.numel())
    meta["total_eval_tokens"] = int(val_flat.numel())
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    (out / "train_domains.json").write_text(json.dumps([d for d, _ in all_train]))
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True, help="HF tokenizer path or repo id")
    ap.add_argument("--preset", choices=sorted(PRESETS), default="balanced")
    ap.add_argument("--mix", default="", help="Optional custom domain mix e.g. prose=0.12,code=0.65,reasoning=0.15,chat=0.08")
    ap.add_argument("--c4-path", default="", help="Optional local C4 jsonl[.gz|.zst]")
    ap.add_argument("--code-path", default="", help="Optional local code jsonl[.gz|.zst]")
    ap.add_argument("--code-ds", default="m-a-p/CodeFeedback-Filtered-Instruction::::train")
    ap.add_argument("--reasoning-ds", default="open-r1/OpenR1-Math-220k::default::train")
    ap.add_argument("--chat-ds", default="HuggingFaceH4/ultrachat_200k::::train_sft")
    ap.add_argument("--tokens", type=int, default=8_000_000)
    ap.add_argument("--eval-tokens", type=int, default=262_144)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    mix_str = a.mix or PRESETS[a.preset]
    mix = {k.strip(): float(v) for k, v in (kv.split("=") for kv in mix_str.split(","))}

    sources = {
        "prose": iter_local_jsonl(a.c4_path) if a.c4_path else iter_hf_stream("allenai/c4::en::train", ("text",)),
        "code": iter_local_jsonl(a.code_path) if a.code_path else iter_hf_stream(a.code_ds, ("query", "answer", "code", "content", "text")),
        "reasoning": iter_hf_stream(a.reasoning_ds, ("problem", "solution", "question", "response", "text")),
        "chat": iter_hf_stream(a.chat_ds, ("text", "prompt", "completion")),
    }
    meta = build_corpus(
        sources,
        lambda s: tok(s, add_special_tokens=False)["input_ids"],
        tok.eos_token_id,
        mix=mix, total_tokens=a.tokens, eval_tokens=a.eval_tokens,
        seq=a.seq, seed=a.seed, out_dir=a.out, tokenizer_name=a.tokenizer,
    )
    print(f"Wrote {a.out}: train={meta['total_train_tokens']/1e6:.2f}M tok, eval={meta['total_eval_tokens']/1e3:.1f}k tok", flush=True)


if __name__ == "__main__":
    main()
