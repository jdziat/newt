#!/usr/bin/env python3
"""Run MoE eval prompts against a llama server's chat completions API."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import urllib.request
import urllib.error


def chat_complete(base_url: str, model: str, prompt: str, max_tokens: int = 256) -> tuple[str, float]:
    """Send a chat completion request. Returns (response_text, elapsed_seconds)."""
    url = f"{base_url}/v1/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "Respond directly and concisely. Do not use internal reasoning blocks."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = json.loads(resp.read())
    except urllib.error.URLError as e:
        return f"(error: {e})", time.time() - t0
    elapsed = time.time() - t0

    text = data["choices"][0]["message"]["content"]
    return text, elapsed


def run_eval(base_url: str, model: str, prompts_path: str, out_dir: str, max_tokens: int) -> None:
    prompts = []
    with open(prompts_path) as f:
        for line in f:
            line = line.strip()
            if line:
                prompts.append(json.loads(line))

    model_dir = Path(out_dir) / model.replace("/", "_")
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Model: {model}")
    print(f"Prompts: {len(prompts)}")
    print(f"Output: {model_dir}")
    print()

    total_time = 0.0
    for i, entry in enumerate(prompts):
        category = entry["category"]
        prompt = entry["prompt"]
        outfile = model_dir / f"{category}-{i}.txt"

        sys.stdout.write(f"  [{i+1:>2}/{len(prompts)}] {category:<15} ")
        sys.stdout.flush()

        response, elapsed = chat_complete(base_url, model, prompt, max_tokens)
        total_time += elapsed

        with open(outfile, "w") as f:
            f.write(f"=== PROMPT ===\n{prompt}\n\n=== RESPONSE ({elapsed:.1f}s) ===\n{response}\n")

        print(f"{elapsed:.1f}s")

    print(f"  Total: {total_time:.1f}s  Avg: {total_time/len(prompts):.1f}s/prompt")
    print()


def main():
    parser = argparse.ArgumentParser(description="Run MoE eval prompts against llama server")
    parser.add_argument("models", nargs="+", help="Model name(s) to evaluate")
    parser.add_argument("--url", default="http://localhost:8080", help="Server base URL")
    parser.add_argument("--prompts", default=str(Path(__file__).parent / "moe-eval-prompts.jsonl"))
    parser.add_argument("--out", default="/tmp/moe-eval", help="Output directory")
    parser.add_argument("--tokens", type=int, default=256, help="Max tokens per response")
    args = parser.parse_args()

    for model in args.models:
        run_eval(args.url, model, args.prompts, args.out, args.tokens)

    if len(args.models) > 1:
        print(f"Compare: diff {args.out}/{args.models[0]}/ {args.out}/{args.models[1]}/")


if __name__ == "__main__":
    main()
