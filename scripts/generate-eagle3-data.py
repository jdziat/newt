#!/usr/bin/env python3
"""Generate diverse JSONL training data for EAGLE3 feature extraction.

Pulls from HuggingFace datasets across multiple domains to create
a well-rounded training set that matches the distribution EAGLE3
will see at inference time.

Usage:
    python generate-eagle3-data.py --output diverse-data.jsonl --target-tokens 5000000
"""

import argparse
import json
import random
import sys
from pathlib import Path

# Domain allocation (percentage of target tokens)
DOMAIN_CONFIG = {
    "code_python": {
        "dataset": "codeparrot/github-code-clean",
        "split": "train",
        "text_field": "code",
        "fraction": 0.20,
        "config": "Python-all",
        "streaming": True,
    },
    "code_js": {
        "dataset": "codeparrot/github-code-clean",
        "split": "train",
        "text_field": "code",
        "fraction": 0.15,
        "config": "JavaScript-all",
        "streaming": True,
    },
    "wiki": {
        "dataset": "wikimedia/wikipedia",
        "split": "train",
        "text_field": "text",
        "fraction": 0.20,
        "config": "20231101.en",
        "streaming": True,
    },
    "web": {
        "dataset": "HuggingFaceFW/fineweb",
        "split": "train",
        "text_field": "text",
        "fraction": 0.20,
        "streaming": True,
    },
    "books": {
        "dataset": "emozilla/pg19",
        "split": "train",
        "text_field": "text",
        "fraction": 0.15,
        "streaming": True,
    },
    "math": {
        "dataset": "open-web-math/open-web-math",
        "split": "train",
        "text_field": "text",
        "fraction": 0.10,
        "streaming": True,
    },
}

# Rough chars-per-token ratio for English text
CHARS_PER_TOKEN = 4.0

# Min/max document length in characters
MIN_DOC_LEN = 200
MAX_DOC_LEN = 8000


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN)


def collect_from_dataset(
    dataset_name: str,
    text_field: str,
    target_tokens: int,
    split: str = "train",
    config: str | None = None,
    streaming: bool = True,
) -> list[dict]:
    """Collect documents from a HuggingFace dataset up to target token count."""
    from datasets import load_dataset

    print(f"  Loading {dataset_name} (config={config}, streaming={streaming})...", file=sys.stderr)

    kwargs = {"split": split, "streaming": streaming}
    if config:
        kwargs["name"] = config

    try:
        ds = load_dataset(dataset_name, **kwargs)
    except Exception as e:
        print(f"  WARNING: Failed to load {dataset_name}: {e}", file=sys.stderr)
        return []

    documents = []
    total_tokens = 0

    for i, item in enumerate(ds):
        text = item.get(text_field, "")
        if not text or len(text) < MIN_DOC_LEN:
            continue

        # Truncate very long documents
        if len(text) > MAX_DOC_LEN:
            text = text[:MAX_DOC_LEN]

        tokens = estimate_tokens(text)
        documents.append({"text": text})
        total_tokens += tokens

        if i % 1000 == 0:
            print(f"    {len(documents)} docs, ~{total_tokens:,} tokens...", file=sys.stderr)

        if total_tokens >= target_tokens:
            break

    print(f"  Collected {len(documents)} docs, ~{total_tokens:,} tokens from {dataset_name}", file=sys.stderr)
    return documents


def main():
    parser = argparse.ArgumentParser(description="Generate diverse EAGLE3 training data")
    parser.add_argument("--output", type=str, required=True, help="Output JSONL path")
    parser.add_argument("--target-tokens", type=int, default=5_000_000, help="Target token count (default: 5M)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--domains", type=str, default=None,
                        help="Comma-separated domain names to include (default: all)")
    args = parser.parse_args()

    random.seed(args.seed)

    domains = DOMAIN_CONFIG
    if args.domains:
        selected = set(args.domains.split(","))
        domains = {k: v for k, v in DOMAIN_CONFIG.items() if k in selected}
        # Re-normalize fractions
        total_frac = sum(v["fraction"] for v in domains.values())
        for v in domains.values():
            v["fraction"] /= total_frac

    all_documents = []
    total_tokens = 0

    for domain_name, cfg in domains.items():
        domain_target = int(args.target_tokens * cfg["fraction"])
        print(f"\n[{domain_name}] Target: ~{domain_target:,} tokens ({cfg['fraction']*100:.0f}%)", file=sys.stderr)

        docs = collect_from_dataset(
            dataset_name=cfg["dataset"],
            text_field=cfg["text_field"],
            target_tokens=domain_target,
            split=cfg["split"],
            config=cfg.get("config"),
            streaming=cfg.get("streaming", True),
        )

        for doc in docs:
            doc["_domain"] = domain_name

        all_documents.extend(docs)
        domain_tokens = sum(estimate_tokens(d["text"]) for d in docs)
        total_tokens += domain_tokens

    # Shuffle to mix domains
    random.shuffle(all_documents)

    # Write output
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w") as f:
        for doc in all_documents:
            # Remove internal metadata before writing
            domain = doc.pop("_domain", None)
            json.dump(doc, f, ensure_ascii=False)
            f.write("\n")

    print(f"\nWrote {len(all_documents)} documents (~{total_tokens:,} tokens) to {output_path}", file=sys.stderr)

    # Print domain breakdown
    domain_counts = {}
    for doc in all_documents:
        pass  # already popped _domain

    print(f"Total estimated tokens: {total_tokens:,}", file=sys.stderr)


if __name__ == "__main__":
    main()
