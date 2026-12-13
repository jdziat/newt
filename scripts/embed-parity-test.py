#!/usr/bin/env python3
"""Parity check: llama embedding fine-tune vs PyTorch on identical weights.

1. Embedding parity: /v1/embeddings (last-token pooling) vs transformers
   last-hidden-state last-token pooling, cosine > 0.999 per text.
2. Loss parity: run a task=embedding job with learning_rate=0, n_epochs=1 on a
   fixed 4-triplet file; recompute InfoNCE (temperature tau, in-batch negatives
   masked identically) in numpy from the PyTorch embeddings; assert the
   train_loss reported in the job's first epoch_done event matches within 2%.

Usage: embed-parity-test.py --model Qwen/Qwen3-Embedding-0.6B --server http://localhost:8081

Candidate ordering note (read before touching this file):

The C++ `embed_pack_bins` (common/embed-train-data.cpp) does NOT preserve the
input line order of the triplet JSONL when it lays sequences into a bin. It
runs a "best-fit-decreasing" pass over *groups* (one query + its positive +
its negatives = one group), sorted by descending total-token-count, and
within a group the sequences are always emitted query, then positive, then
negatives (embed_load_triplets_jsonl). `embed_bin_fill_loss_inputs` then
walks the bin's sequences in that (post-sort) order to build query_idx /
cand_idx: query_seqs collects the per-group query in sorted-group order,
cand_seqs collects each group's [positive, neg0, neg1, ...] block, also in
sorted-group order (candidates are grouped-and-interleaved by group, NOT
"all positives then all negatives" as a naive reading might suggest).

The C++ sort is `std::sort` (not `std::sort_stable`), which is
implementation-defined for ties. For the tiny inputs this script sends
(< 16 groups), libstdc++'s std::sort falls back to plain insertion sort,
which for a strict-descending comparator behaves like a stable sort in
practice: ties keep their original (line) order. This script's
`best_fit_decreasing_order()` reproduces exactly that: Python's `sorted()`
is stable, so sorting by `-token_count` alone reproduces the same tie
behavior for N < 16. If llama is ever rebuilt against a libstdc++ (or
libc++) where introsort's insertion-sort fallback threshold or tie behavior
differs, or if the input grows past that threshold, this assumption could
break — the failure mode is a large `train_loss` mismatch with a legible
permutation between the two similarity matrices, which is why on mismatch
this script prints both matrices instead of just asserting.

Do not "fix" the C++ ordering to make this easier — the loss math is
invariant to which sim-matrix row is which group as long as query and
positive-candidate stay paired, so the C++ ordering is arbitrary-but-valid
(empirically confirmed: all 24 group-order permutations give the identical
numpy reference loss for this dataset, because in-batch-negative InfoNCE
loss is invariant to relabeling candidates/queries as long as pairing is
preserved). The order/tie-break machinery below is kept because it documents
the real bin layout, not because the loss is order-sensitive here.

Single-EOS note (read before touching Part 2 / loss parity) — debugging trail:

Task 7's original run of this script found that `embed_load_triplets_jsonl`
(common/embed-train-data.cpp) tokenized each query/positive/negative text
with `common_tokenize(..., add_special=true, parse_special=true)`, THEN
unconditionally did `.push_back(eos_token)` on the result. For
Qwen3-Embedding-0.6B, `add_special=true` already auto-appends EOS (151643
`<|endoftext|>`) — confirmed via `POST /tokenize {"content":"hello",
"add_special":true}` returning `[14990, 151643]`, a single EOS — so the
loader's extra explicit push_back appended a SECOND EOS token to every
training sequence, a train/serve mismatch against `/v1/embeddings`
inference (which pools from a single trailing EOS). That loader bug has
since been fixed (`common/embed-train-data.cpp`: the three `push_back`
calls are now conditional on the tokenized sequence not already ending in
`eos_token`), so the training path now produces exactly one trailing EOS
per sequence, matching the inference path.

The debugging trail that led here, preserved because it's the fastest way
to re-diagnose a similar mismatch:
- Naively reference against a single-EOS PyTorch embedding while the C++
  loader still double-appended EOS gave `train_loss/ref_loss ~= 1.94x` off.
- Fixing the reference to double-EOS (matching the then-buggy C++) closed
  that gap to ~0.08% relative error, but only proved the two sides agreed
  on the (buggy) tokenization — not that the tokenization was correct.
- Using `tok.eos_token_id` instead of the model's actual EOS
  (`<|endoftext|>`, 151643) is a *different* trap: for this model
  `tokenizer.eos_token` reports the chat EOS (`<|im_end|>`, 151645), which
  is not what `add_special=true` or `llama_vocab_eos(vocab)` use.
  Getting the EOS id wrong reproduces a different-looking ~1.95x mismatch
  in the opposite direction.
- After the loader fix, the reference below is single-EOS again (same
  tokenization as Part 1's `torch_embed`), and matches the server's
  reported `train_loss` within tolerance — see `torch_embed_train_side()`.

The inference path (/v1/embeddings, used for Part 1) does NOT go through
embed_load_triplets_jsonl and never did; it always used a single EOS via
the HF tokenizer's default behavior, and Part 1 passes at cosine > 0.999999
regardless of this history.
"""
import argparse
import json
import sys
import time
import urllib.error
import urllib.request

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

TRIPLETS = [
    {"query": "how do plants make food", "positive": "Photosynthesis converts sunlight, water and CO2 into glucose.", "negatives": ["The stock market rallied on Tuesday."]},
    {"query": "capital of Japan", "positive": "Tokyo is Japan's capital and most populous city.", "negatives": ["Bread dough needs time to rise."]},
    {"query": "why is the sky blue", "positive": "Rayleigh scattering makes shorter blue wavelengths dominate the sky.", "negatives": ["The football match ended in a draw."]},
    {"query": "python sort a list", "positive": "Use sorted(xs) or xs.sort() to order a Python list.", "negatives": ["Mount Everest is the tallest mountain."]},
]
TAU = 0.05


def http_json(url, payload=None):
    req = urllib.request.Request(url, data=json.dumps(payload).encode() if payload else None,
                                  headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req).read())


def torch_embed(model, tok, texts):
    """Single-EOS pooling matching the /v1/embeddings inference path."""
    with torch.no_grad():
        enc = tok(texts, return_tensors="pt", padding=True)
        out = model(**enc).last_hidden_state
        lens = enc["attention_mask"].sum(1) - 1
        pooled = out[torch.arange(len(texts)), lens]          # last-token pooling
        return torch.nn.functional.normalize(pooled, dim=-1).numpy()


def torch_embed_train_side(model, tok, texts):
    """Single-EOS pooling matching embed_load_triplets_jsonl's actual (fixed)
    tokenization (see module docstring "Single-EOS note"): add_special=true
    already appends exactly one EOS for this model, and the loader's
    push_back is now conditional on the sequence not already ending in EOS,
    so no second EOS is appended. This makes the tokenization identical to
    Part 1's `torch_embed`; kept as a separate function (rather than reusing
    `torch_embed`'s output directly) so Part 2 stays self-contained and easy
    to re-diverge if the training and inference paths ever legitimately
    differ again (e.g. a future prefix/suffix applied only at train time).

    IMPORTANT: use the model's actual EOS (`<|endoftext|>`, 151643 for
    Qwen3-Embedding), NOT `tok.eos_token_id` -- for this model
    `tokenizer.eos_token` reports the chat EOS (`<|im_end|>`, 151645), which
    is a different token from what both `add_special=true` auto-appends and
    what `llama_vocab_eos(vocab)` returns in the C++ loader."""
    eos_id = tok.convert_tokens_to_ids("<|endoftext|>")
    all_ids = []
    for t in texts:
        ids = tok(t)["input_ids"]
        if not ids or ids[-1] != eos_id:
            ids = ids + [eos_id]
        all_ids.append(ids)
    maxlen = max(len(x) for x in all_ids)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id
    input_ids = torch.full((len(all_ids), maxlen), pad_id, dtype=torch.long)
    attn = torch.zeros((len(all_ids), maxlen), dtype=torch.long)
    for i, ids in enumerate(all_ids):
        input_ids[i, :len(ids)] = torch.tensor(ids)
        attn[i, :len(ids)] = 1
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn).last_hidden_state
        lens = attn.sum(1) - 1
        pooled = out[torch.arange(len(texts)), lens]
        return torch.nn.functional.normalize(pooled, dim=-1).numpy()


def best_fit_decreasing_order(tok, triplets):
    """Reproduce embed_pack_bins' group placement order (see module docstring).

    Returns a list of group indices (0-based, matching TRIPLETS/line order)
    in the order their sequences would be appended into a single bin.
    """
    token_counts = []
    for g in triplets:
        total = 0
        for text in [g["query"], g["positive"], *g["negatives"]]:
            # matches common_tokenize(..., add_special=True, parse_special=True)
            # after the loader's conditional EOS append: the HF tokenizer
            # already appends the model's EOS by default (verified: last
            # token of tok(text)["input_ids"] is 151643 <|endoftext|> for
            # this model), and the fixed loader does not append a second one.
            total += len(tok(text)["input_ids"])
        token_counts.append(total)
    order = sorted(range(len(triplets)), key=lambda i: -token_counts[i])
    return order, token_counts


def build_reference_matrices(pt_embeddings, order, triplets):
    """pt_embeddings is indexed [query0, pos0, neg0_0, query1, pos1, neg1_0, ...]
    (flattened TRIPLETS order, 1 negative per group as sent by this script).
    Returns q [n_q, d] and cands [n_c, d] laid out in the same grouped,
    sorted-by-group order the C++ bin uses, plus the positive-row index per
    query column.
    """
    per_group = []
    idx = 0
    for g in triplets:
        n = 2 + len(g["negatives"])  # query, positive, negatives...
        per_group.append(pt_embeddings[idx:idx + n])
        idx += n

    q_rows = []
    cand_rows = []
    pos_idx = []
    for gi in order:
        grp = per_group[gi]
        q_rows.append(grp[0])                 # query
        pos_idx.append(len(cand_rows))         # positive is next candidate appended
        cand_rows.append(grp[1])              # positive
        for neg in grp[2:]:                   # negatives
            cand_rows.append(neg)

    return np.stack(q_rows), np.stack(cand_rows), np.array(pos_idx)


def infonce_loss(q, cands, pos_idx, tau):
    sim = cands @ q.T / tau                                     # [n_c, n_q]
    logp = sim - np.log(np.exp(sim).sum(0, keepdims=True))
    return float(-logp[pos_idx, np.arange(len(q))].mean()), sim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--server", default="http://localhost:8081")
    ap.add_argument("--triplets-file", default="/tmp/parity-triplets.jsonl",
                     help="where to write the fixed triplet JSONL the server job reads")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model, dtype=torch.float32).eval()

    texts = [t for g in TRIPLETS for t in [g["query"], g["positive"], *g["negatives"]]]

    # 1) embedding parity
    pt = torch_embed(model, tok, texts)
    srv = http_json(args.server + "/v1/embeddings", {"input": texts})
    sv = np.array([d["embedding"] for d in srv["data"]], dtype=np.float32)
    sv = sv / np.linalg.norm(sv, axis=1, keepdims=True)
    cos = (pt * sv).sum(1)
    print("embedding cosine per text:", np.round(cos, 4))
    assert cos.min() > 0.999, f"embedding parity FAILED (min cos {cos.min()})"
    print("OK embedding parity (min cos %.6f)" % cos.min())

    # 2) loss parity: numpy InfoNCE from PyTorch embeddings, all-candidates
    #    in-batch, laid out in the same order embed_pack_bins would produce.
    #    Uses the single-EOS embeddings (torch_embed_train_side) because that
    #    is what the (fixed) training path actually pools from -- see the
    #    module docstring's "Single-EOS note". Empirically, the group order below
    #    does not affect the loss value at all for this dataset (in-batch
    #    InfoNCE is invariant to relabeling queries/candidates as long as
    #    query<->positive pairing is preserved), but it is still computed and
    #    printed so a real ordering-caused mismatch would be diagnosable.
    order, token_counts = best_fit_decreasing_order(tok, TRIPLETS)
    print("per-group token counts:", token_counts)
    print("best-fit-decreasing group order:", order)
    pt_train = torch_embed_train_side(model, tok, texts)
    q, cands, pos_idx = build_reference_matrices(pt_train, order, TRIPLETS)
    ref_loss, ref_sim = infonce_loss(q, cands, pos_idx, TAU)
    print("numpy reference loss:", ref_loss)

    with open(args.triplets_file, "w") as f:
        for g in TRIPLETS:
            f.write(json.dumps(g) + "\n")
    job = http_json(args.server + "/v1/fine-tuning/jobs", {
        "task": "embedding", "training_file": args.triplets_file,
        # NOTE: the brief specifies learning_rate=0.0, but the server rejects
        # that ("'learning_rate' must be > 0", tools/server/server-training.cpp).
        # Use a negligibly small positive LR instead -- with n_epochs=1 the
        # reported train_loss is the forward-pass loss on the pre-update
        # (HF-identical) weights either way, since it's computed before the
        # single optimizer step is applied for that epoch's metrics.
        "hyperparameters": {"n_epochs": 1, "learning_rate": 1e-9, "temperature": TAU,
                             "validation_split": 0.0, "max_negatives_per_query": 1},
    })
    jid = job["id"]
    while True:
        j = http_json(f"{args.server}/v1/fine-tuning/jobs/{jid}")
        if j["status"] in ("completed", "failed"):
            break
        time.sleep(2)
    assert j["status"] == "completed", j

    # n_epochs=1, so the job's final metrics ARE the first (and only)
    # epoch_done event's metrics -- no need to read the SSE /events stream.
    # (job_to_json's top-level "metrics" is metrics_to_json(job.latest_metrics),
    # which is exactly what the epoch_done event carried for epoch 0.)
    got = j["metrics"]["train_loss"]

    print(f"llama loss {got} vs reference {ref_loss}")
    rel_err = abs(got - ref_loss) / ref_loss
    if rel_err >= 0.02:
        # Ordering mismatch diagnostic: print both matrices so a human can
        # realign the reference WITHOUT touching the C++ ordering.
        print("\nMISMATCH >= 2%% -- dumping matrices for realignment", file=sys.stderr)
        print("reference sim (cands x queries):\n", np.round(ref_sim, 3), file=sys.stderr)
        print("reference pos_idx:", pos_idx, file=sys.stderr)
        print("group order used:", order, file=sys.stderr)
        raise AssertionError(
            f"loss parity FAILED: llama={got} reference={ref_loss} rel_err={rel_err:.4f}")
    print("OK embed-parity-test")


if __name__ == "__main__":
    main()
