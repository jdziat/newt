#!/usr/bin/env python3
"""Task 18B: build a text-corpus trace for tests/deepseek4/dsv4_hybrid_replay.cpp --corpus.

The V4 tokenizer is not on the box; the DeepSeek-family BPE of DeepSeek-OCR-2 (same 129k byte-level family, a stand-in) tokenizes REAL text (this repository's sources, design docs, agent
reports, JSON). Each document becomes one "request": the prompt (context documents + the head of the target) and the held-out continuation that the model would have to emit.
The continuation is HUMAN-written text, a proxy for greedy output (greedy model text repeats more than human text, so this under-estimates the suffix drafter on real model output).

  dsv4_corpus_trace.py TOKENIZER_JSON REPO_ROOT OUT [GEN_TOKENS]

Output blocks:  CORP <name> <prompt_len>\nT <ids...>   (prompt tokens followed by the continuation)
Workloads: code (context files + the head of a source file), prose (design docs), report (agent reports: assistant-style markdown), json (structured JSON),
edit (SYNTHETIC upper bound: the prompt is a file, the output re-emits it with a few lines changed = patch / rewrite / refactor of a file in context)
"""
import json
import os
import random
import sys

from tokenizers import Tokenizer


def read(p):
    with open(p, encoding="utf-8", errors="replace") as f:
        return f.read()


def main():
    tok = Tokenizer.from_file(sys.argv[1])
    root = sys.argv[2]
    out = open(sys.argv[3], "w")
    gen_n = int(sys.argv[4]) if len(sys.argv) > 4 else 500
    enc = lambda s: tok.encode(s).ids
    rng = random.Random(18)

    def emit(name, prompt_ids, gen_ids):
        if len(gen_ids) < 64:
            return
        gen_ids = gen_ids[:gen_n]
        out.write("CORP %s %d\n" % (name, len(prompt_ids)))
        out.write("T " + " ".join(map(str, prompt_ids + gen_ids)) + "\n")

    def split_doc(path, ctx_paths, head=0.4, ctx_tokens=1500):
        ids = enc(read(path))
        ctx = []
        for c in ctx_paths:
            ctx += enc(read(c))[:ctx_tokens]
        k = int(len(ids) * head)
        return ctx + ids[:k], ids[k:]

    def p(*a):
        return os.path.join(root, *a)

    code = [p("src", "llama-spec-dsv4.cpp"), p("src", "llama-memory-dsv4.cpp"), p("tests", "test-deepseek4-specloop.cpp"), p("src", "llama-memory-dsv4-draft.cpp"),
            p("tests", "deepseek4", "real_dspark_check.py"), p("tests", "deepseek4", "make_tiny_gguf.py")]
    for i, t in enumerate(code):
        others = [c for c in code if c != t]
        pr, gn = split_doc(t, rng.sample(others, 2))
        emit("code.%d" % (i + 1), pr, gn)
        pr, gn = split_doc(t, [])
        emit("codenoctx.%d" % (i + 1), pr, gn)

    specs = [p("docs", "superpowers", "specs", f) for f in ("dsv4-dspark-scoping.md", "dsv4-reference-notes.md", "tp-code-map.md", "2026-11-20-deepseek-v4-flash-tp-design.md",
                                                           "2026-11-18-glm53-tensor-parallel-design.md", "2026-06-28-chronos2-design.md")]
    for i, t in enumerate(specs):
        pr, gn = split_doc(t, rng.sample([s for s in specs if s != t], 1), ctx_tokens=800)
        emit("prose.%d" % (i + 1), pr, gn)

    rd = p(".superpowers", "sdd", "2026-11-20-deepseek-v4-flash-tp")
    reports = [os.path.join(rd, f) for f in ("task-16e-report.md", "task-16f-report.md", "task-17-report.md", "task-13-report.md", "task-15b-report.md", "task-16b-report.md")]
    for i, t in enumerate(reports):
        pr, gn = split_doc(t, rng.sample([s for s in reports if s != t], 1), ctx_tokens=800)
        emit("report.%d" % (i + 1), pr, gn)

    # JSON: the real GGUF header dump, a measurement dump, and a SYNTHETIC tool-call stream (the same schema repeated with different arguments)
    for i, f in enumerate((p("tests", "deepseek4", "data", "mtp_headers.json"), os.path.expanduser("~/dsv4-17/f16ctl/f16.json"))):
        if os.path.exists(f):
            ids = enc(read(f)[:60000])
            emit("json.%d" % (i + 1), ids[: int(len(ids) * 0.2)], ids[int(len(ids) * 0.2):])
    calls = []
    for n in range(40):
        calls.append({"name": rng.choice(["read_file", "grep", "edit_file", "run_tests"]), "arguments": {"path": "src/%s.cpp" % rng.choice(["alpha", "beta", "gamma", "delta"]),
                      "pattern": rng.choice(["TODO", "FIXME", "dsv4_spec", "gate"]), "limit": rng.choice([10, 50, 200]), "recursive": rng.random() < 0.5}, "id": "call_%04d" % rng.randrange(10000)})
    js = json.dumps({"tool_calls": calls}, indent=1)
    ids = enc(js)
    emit("jsontool.1", ids[:300], ids[300:])

    # edit (synthetic upper bound): re-emit a file in context with a few lines changed
    for i, t in enumerate(code[:4]):
        text = read(t)
        lines = text.splitlines()
        k = min(len(lines), 120)
        lines = lines[:k]
        mod = list(lines)
        for _ in range(5):
            j = rng.randrange(len(mod))
            mod[j] = mod[j] + "  // changed"
        pr = enc("\n".join(lines))
        emit("edit.%d" % (i + 1), pr, enc("\n".join(mod)))
    out.close()


if __name__ == "__main__":
    main()
