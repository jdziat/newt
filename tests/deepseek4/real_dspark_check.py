#!/usr/bin/env python3
"""Real-weight check of the DSpark draft on the CPU (Task 16C): our graphs (tests/deepseek4/dsv4_dspark_run.cpp on the stage GGUF) against ref_layers.RefDSpark
(a port of the HF DSpark classes that tests/deepseek4/test_dspark_ref.py checks against the actual HF code) running on the real checkpoint tensors.

  real_dspark_check.py tokenize  --tokenizer tokenizer.json --out ids.json
  real_dspark_check.py make-cases --ids ids.json --ckpt DIR --out CASES_DIR [--seed N] [--regimes iid,structured]
        writes CASES_DIR/in.bin (the input of dsv4-dspark-run) and CASES_DIR/cases.json (q, anchor, regime, tokens per case)
  real_dspark_check.py ref --ckpt DIR --cases CASES_DIR --out REF.npz --quant gguf|f32|none [--threads N]
        the reference draft (float32, one stage's weights alive at a time as far as the reference caches allow, experts streamed) for every case
  real_dspark_check.py weights --ckpt DIR --gguf STAGES.gguf --out weights.json [--quant gguf]
        the reference weights (Q8_0 round trip etc.) equal the GGUF's dequantized tensors, for a set of tensors / rows (calibration of the emulation)
  real_dspark_check.py compare --cases CASES_DIR --run OUT.bin --ref REF_gguf.npz [--ref-none REF_none.npz] --ckpt DIR --out report.json [--tokenizer tokenizer.json]
        gates + sanity statistics

The checkpoint DIR is any directory of *.safetensors files holding mtp.*, embed.weight and head.weight (plus config.json): the three stage shards and the file
fetch_tensors.py wrote, symlinked next to each other. Everything read from it is untrusted data: tensors only, nothing is executed (run with python -I).

Why the input scale of the synthetic main hidden does not matter: main_x = main_norm(main_proj(main_hidden)) and main_norm is an RMS norm, so only the DIRECTION of every
row (and the relative weight of the three target layers inside it) reaches the stages; `--layer-scales` sets that relative weight (default 1 : 1.15 : 1.3, a mild
growth with depth: an estimate, no real per-layer RMS of layers 40-42 exists in the earlier dump manifests, which stop at layer 4).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

TEXTS = [
    # a short English sentence pair
    "The quick brown fox jumps over the lazy dog. In the morning the farmer opened the barn and fed the animals before the sun was fully up.",
    # code
    "def fibonacci(n):\n    if n < 2:\n        return n\n    a, b = 0, 1\n    for _ in range(n - 1):\n        a, b = b, a + b\n    return b\n\nprint(fibonacci(10))",
    # a longer paragraph (more than the 128-row window of the stages, so the ring wraps)
    ("Speculative decoding lets a small draft model propose several tokens that the large model then verifies in a single forward pass. "
     "When the draft agrees with the large model, several tokens are committed for the price of one step; when it disagrees, the step still "
     "produces one correct token, so the output is exactly what the large model would have produced alone. The speed-up therefore depends on how "
     "often the draft is right, and on how cheap the verification of a few extra rows is compared with a single decoding step. "
     "A draft that shares the embedding and the output head of the large model, and that reads the hidden states of its last layers, is "
     "usually a good fit, because it starts from a representation the large model has already computed for the whole prefix."),
]


def u32(f, v):
    f.write(struct.pack("<i", v))


# ----------------------------------------------------------------------------------------------------------------------------------- tokenize
def cmd_tokenize(a):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(a.tokenizer)
    bos = tk.token_to_id("<｜begin▁of▁sentence｜>")
    out = []
    for t in TEXTS:
        ids = tk.encode(t, add_special_tokens=False).ids
        out.append({"text": t, "ids": ([bos] if bos is not None else []) + ids})
    Path(a.out).write_text(json.dumps({"bos": bos, "texts": out}))
    print("token counts:", [len(o["ids"]) for o in out], "bos", bos)


# ----------------------------------------------------------------------------------------------------------------------------------- checkpoint access
def open_ckpt(ckdir):
    import real_layer_diff as rld
    return rld.LazyCkpt(ckdir)


def read_rows(ck, name, rows):
    """rows of a [V, D] BF16 tensor of the checkpoint -> float32 [len(rows), D]"""
    import torch
    _, t = ck[name]
    return t[torch.as_tensor(rows)].float().numpy()


def cmd_make_cases(a):
    import torch
    cfg = json.loads((Path(a.ckpt) / "config.json").read_text())
    ck = open_ckpt(a.ckpt)
    dim, n_t = cfg["hidden_size"], len(cfg["dspark_target_layer_ids"])
    ids = json.loads(Path(a.ids).read_text())
    scales = [float(x) for x in a.layer_scales.split(":")]
    assert len(scales) == n_t
    rng = np.random.default_rng(a.seed)
    cases = []
    with open(Path(a.out) / "in.bin", "wb") as f:
        regs = a.regimes.split(",")
        u32(f, len(ids["texts"]) * len(regs))
        for ti, t in enumerate(ids["texts"]):
            tok = t["ids"]
            q, anchor = len(tok) - 2, tok[-1]
            emb = read_rows(ck, "embed.weight", tok[:q + 1])                      # real embeddings of the context tokens (BF16 -> F32)
            emb = emb / np.sqrt((emb ** 2).mean(-1, keepdims=True))
            for reg in regs:
                rows = []
                if reg == "iid":
                    h = rng.standard_normal((q + 1, n_t, dim)).astype(np.float32)
                elif reg == "structured":
                    # heavy-tailed channel scales shared by all positions (massive-activation channels of a residual stream) + a component that follows the real
                    # embedding of the row's token + noise: rows are correlated with their token and with each other, unlike iid noise
                    ch = np.exp(rng.standard_normal((n_t, dim)) * 0.8).astype(np.float32)
                    h = (rng.standard_normal((q + 1, n_t, dim)) * 0.7 + 1.5 * emb[:, None, :]).astype(np.float32) * ch[None]
                else:
                    raise SystemExit(f"unknown regime {reg}")
                h *= np.asarray(scales, dtype=np.float32)[None, :, None]
                mh = h.reshape(q + 1, n_t * dim)
                u32(f, q)
                u32(f, anchor)
                f.write(np.ascontiguousarray(mh, dtype="<f4").tobytes())
                cases.append({"text": ti, "regime": reg, "q": q, "anchor": anchor, "tokens": tok, "rms": float(np.sqrt((mh ** 2).mean()))})
    (Path(a.out) / "cases.json").write_text(json.dumps({"cases": cases, "layer_scales": scales, "seed": a.seed, "dim": dim, "n_target": n_t}))
    print(f"{len(cases)} cases:", [(c["text"], c["regime"], c["q"]) for c in cases])


def load_cases(d):
    meta = json.loads((Path(d) / "cases.json").read_text())
    raw = (Path(d) / "in.bin").read_bytes()
    n = struct.unpack_from("<i", raw, 0)[0]
    off, out = 4, []
    width = meta["n_target"] * meta["dim"]
    for i in range(n):
        q, anchor = struct.unpack_from("<ii", raw, off)
        off += 8
        mh = np.frombuffer(raw, dtype="<f4", count=(q + 1) * width, offset=off).reshape(q + 1, width)
        off += (q + 1) * width * 4
        out.append((q, anchor, mh))
    return meta, out


# ----------------------------------------------------------------------------------------------------------------------------------- reference
def make_ref(ckdir, quant, threads=3):
    import torch
    import ref_layers
    torch.set_num_threads(threads)
    ck = open_ckpt(ckdir)
    m = ref_layers.RefModel(ckdir, dtype=torch.float32, quant=quant, ck=ck, stream_experts=True)
    return m, ref_layers.RefDSpark(m, sim=True)


def cmd_ref(a):
    import torch
    meta, cases = load_cases(a.cases)
    m, ds = make_ref(a.ckpt, a.quant, a.threads)
    res = {}
    for i, (q, anchor, mh) in enumerate(cases):
        r = ds.draft_at(torch.from_numpy(np.array(mh)), q, anchor)
        res[f"{i}.ids"] = r["ids"].numpy()
        res[f"{i}.logits"] = r["logits"].numpy()
        res[f"{i}.hidden"] = r["hidden"].numpy()
        res[f"{i}.conf"] = r["conf"].numpy()
        res[f"{i}.stages"] = np.stack([s.numpy() for s in r["stages"]])
        res[f"{i}.moe_margin"] = np.array(min(t.min().item() for t in ds.last["moe_margin"]))
        print(f"ref[{a.quant}] case {i}: q = {q} ids {res[f'{i}.ids'].tolist()}", flush=True)
    np.savez(a.out, **res)


# ----------------------------------------------------------------------------------------------------------------------------------- the weights equal the GGUF
def cmd_weights(a):
    import torch
    import gguf
    m, ds = make_ref(a.ckpt, a.quant)
    rd = gguf.GGUFReader(a.gguf)
    by = {t.name: t for t in rd.tensors}
    n_main = json.loads((Path(a.ckpt) / "config.json").read_text())["num_hidden_layers"]
    last = ds.n_stage - 1

    def deq(name, rows=None):
        t = by[name]
        data = t.data if rows is None else np.asarray(t.data)[list(rows)]
        shape = list(t.shape)[::-1] if rows is None else [len(rows)] + list(t.shape)[::-1][1:]
        x = gguf.quants.dequantize(np.asarray(data), t.tensor_type).astype(np.float32)
        return torch.from_numpy(x.reshape(shape).copy()), gguf.GGMLQuantizationType(t.tensor_type).name

    checks = [(f"blk.{n_main}.dspark.main_proj.weight", ds._main_proj(), None),
              (f"blk.{n_main + last}.dspark.markov_w1.weight", ds._f16_matrix("markov_head.markov_w1.weight", last), None),
              (f"blk.{n_main + last}.dspark.markov_w2.weight", ds._f16_matrix("markov_head.markov_w2.weight", last), None),
              (f"blk.{n_main + last}.dspark.confidence_proj.weight", ds._extra("confidence_head.proj.weight", last), None)]
    for k in range(ds.n_stage):
        for gname, hname in (("attn_q_a", "attn.wq_a"), ("attn_q_b", "attn.wq_b"), ("attn_kv", "attn.wkv"), ("attn_o_a", "attn.wo_a"), ("attn_o_b", "attn.wo_b"),
                             ("ffn_gate_shexp", "ffn.shared_experts.w1"), ("ffn_up_shexp", "ffn.shared_experts.w3"), ("ffn_down_shexp", "ffn.shared_experts.w2")):
            checks.append((f"blk.{n_main + k}.{gname}.weight", m.fp8(f"mtp.{k}.{hname}"), None))
    V = int(by["token_embd.weight"].shape[1])
    rows = sorted({r for r in (0, 1, 7, 100, 4095, 60000, V - 1) if r < V})
    checks.append(("token_embd.weight", m.embed(), rows))
    checks.append(("output.weight", m.head(), rows))
    out, worst = [], 0.0
    for name, ref, sel in checks:
        got, ty = deq(name, sel)
        r = ref[sel] if sel is not None else ref
        d = (got.reshape(r.shape) - r).abs().max().item()
        out.append({"tensor": name, "type": ty, "shape": list(r.shape), "max_abs_diff": d})
        worst = max(worst, d)
        print(f"  gguf vs reference {name:40s} {ty:5s} {str(list(r.shape)):16s} max |diff| {d:.3e}", flush=True)
    Path(a.out).write_text(json.dumps({"worst": worst, "tensors": out}, indent=1))
    return 0 if worst == 0.0 else 1


# ----------------------------------------------------------------------------------------------------------------------------------- compare
def read_run(path, meta_n):
    raw = Path(path).read_bytes()
    n, block, V, dim, n_stage, hc = struct.unpack_from("<6i", raw, 0)
    assert n == meta_n, (n, meta_n)
    off, out = 24, []
    for _ in range(n):
        def take(dt, count):
            nonlocal off
            a = np.frombuffer(raw, dtype=dt, count=count, offset=off)
            off += a.nbytes
            return a
        r = {"ids": take("<i4", block + 1).copy(), "logits": take("<f4", block * V).reshape(block, V).copy(), "hidden": take("<f4", block * dim).reshape(block, dim).copy(),
             "conf": take("<f4", block).copy(), "stages": take("<f4", n_stage * block * hc * dim).reshape(n_stage, block, hc, dim).copy(), "secs": float(take("<f8", 1)[0])}
        out.append(r)
    assert off == len(raw)
    return out


def rel(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-30))


def entropy(logits):
    x = logits.astype(np.float64)
    x = x - x.max(-1, keepdims=True)
    p = np.exp(x)
    p /= p.sum(-1, keepdims=True)
    return -(p * np.log(np.maximum(p, 1e-300))).sum(-1), p.max(-1)


def cmd_compare(a):
    meta, cases = load_cases(a.cases)
    run = read_run(a.run, len(cases))
    ref = np.load(a.ref)
    refn = np.load(a.ref_none) if a.ref_none else None
    rows, worst = [], dict(logits=0.0, hidden=0.0, stage=0.0, conf=0.0)
    ids_ok = True
    for i, ((q, anchor, _), r) in enumerate(zip(cases, run)):
        e = {"case": i, "text": meta["cases"][i]["text"], "regime": meta["cases"][i]["regime"], "q": q, "secs": r["secs"]}
        e["ids"], e["ref_ids"] = r["ids"].tolist(), ref[f"{i}.ids"].tolist()
        e["ids_equal"] = e["ids"] == e["ref_ids"]
        ids_ok &= e["ids_equal"]
        e["logits_rel_l2"] = rel(r["logits"], ref[f"{i}.logits"])
        e["hidden_rel_l2"] = rel(r["hidden"], ref[f"{i}.hidden"])
        e["stage_rel_l2"] = [rel(r["stages"][k].reshape(r["stages"][k].shape[0], -1), ref[f"{i}.stages"][k].reshape(r["stages"][k].shape[0], -1)) for k in range(r["stages"].shape[0])]
        e["conf_abs"] = float(np.abs(r["conf"] - ref[f"{i}.conf"]).max())
        e["conf_ours"], e["conf_ref"] = r["conf"].tolist(), ref[f"{i}.conf"].tolist()
        top2 = np.sort(ref[f"{i}.logits"], axis=-1)[:, -2:]
        e["min_top2_gap_ref"] = float((top2[:, 1] - top2[:, 0]).min())
        e["min_moe_margin_ref"] = float(ref[f"{i}.moe_margin"])
        if refn is not None:
            e["logits_rel_l2_vs_none"] = rel(r["logits"], refn[f"{i}.logits"])
            e["emulation_vs_none"] = rel(ref[f"{i}.logits"], refn[f"{i}.logits"])
            e["ids_equal_none"] = e["ids"] == refn[f"{i}.ids"].tolist()
            e["conf_abs_vs_none"] = float(np.abs(r["conf"] - refn[f"{i}.conf"]).max())
        lg, ent = r["logits"], entropy(r["logits"])
        e["entropy_nats"], e["top1_prob"] = ent[0].tolist(), ent[1].tolist()
        e["logit_std"] = float(lg.std())
        rows.append(e)
        worst["logits"] = max(worst["logits"], e["logits_rel_l2"])
        worst["hidden"] = max(worst["hidden"], e["hidden_rel_l2"])
        worst["stage"] = max(worst["stage"], max(e["stage_rel_l2"]))
        worst["conf"] = max(worst["conf"], e["conf_abs"])
    rep = {"cases": rows, "worst": worst, "ids_all_equal": ids_ok, "gates": {"logits_rel_l2": a.gate_logits, "conf_abs": a.gate_conf}}
    rep["sanity"] = sanity(a, meta, cases, run)
    rep["verdict"] = "PASS" if (ids_ok and worst["logits"] <= a.gate_logits and worst["conf"] <= a.gate_conf) else "FAIL"
    Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("worst", "ids_all_equal", "gates", "verdict")}, indent=1))
    return 0 if rep["verdict"] == "PASS" else 1


def sanity(a, meta, cases, run):
    """is this a trained draft? (1) draft distributions are peaked, not flat; (2) the Markov bias alone predicts real next tokens far above chance"""
    ck = open_ckpt(a.ckpt)
    import torch
    cfg = json.loads((Path(a.ckpt) / "config.json").read_text())
    last = sum(1 for k in range(8) if f"mtp.{k}.attn_norm.weight" in ck) - 1
    V = cfg["vocab_size"]
    out = {"vocab": V, "log_vocab_nats": float(np.log(V))}
    ent = np.array([e for r in run for e in entropy(r["logits"])[0]])
    top1 = np.array([e for r in run for e in entropy(r["logits"])[1]])
    out["draft_entropy_nats"] = {"mean": float(ent.mean()), "min": float(ent.min()), "max": float(ent.max())}
    out["draft_top1_prob"] = {"mean": float(top1.mean()), "median": float(np.median(top1)), "max": float(top1.max())}
    # Markov head alone, on the REAL token pairs of the three texts
    w1 = ck[f"mtp.{last}.markov_head.markov_w1.weight"][1].float().half().float().numpy()     # [V, rank]
    w2 = ck[f"mtp.{last}.markov_head.markov_w2.weight"][1].float().half().float().numpy()
    hits1 = hits10 = hits100 = n = 0
    ranks = []
    seen = set()
    bias_std, bias_max = [], []
    examples = []
    tk = None
    if a.tokenizer:
        from tokenizers import Tokenizer
        tk = Tokenizer.from_file(a.tokenizer)
    for c in meta["cases"]:
        if c["text"] in seen:
            continue
        seen.add(c["text"])
        tok = c["tokens"]
        for i in range(len(tok) - 1):
            bias = w2 @ w1[tok[i]]
            nxt = tok[i + 1]
            rank = int((bias > bias[nxt]).sum())
            ranks.append(rank)
            n += 1
            hits1 += rank == 0
            hits10 += rank < 10
            hits100 += rank < 100
            bias_std.append(float(bias.std()))
            bias_max.append(float(bias.max()))
            if tk is not None and len(examples) < 12 and i % 7 == 3:
                top = np.argsort(-bias)[:5].tolist()
                examples.append({"prev": tk.decode([tok[i]]), "actual_next": tk.decode([nxt]), "markov_top5": [tk.decode([t]) for t in top], "rank_of_actual": rank})
    out["markov_alone_on_real_text"] = {"pairs": n, "top1": hits1 / n, "top10": hits10 / n, "top100": hits100 / n, "median_rank": float(np.median(ranks)),
                                        "chance_top1": 1.0 / V, "chance_top100": 100.0 / V, "bias_std_mean": float(np.mean(bias_std)), "bias_max_mean": float(np.mean(bias_max))}
    out["markov_examples"] = examples
    # the Markov bias magnitude against the head logits it is added to
    lg_std = float(np.mean([r["logits"].std() for r in run]))
    out["logit_std_mean"] = lg_std
    out["conf_logits"] = [float(x) for r in run for x in r["conf"]]
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("tokenize")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("make-cases")
    p.add_argument("--ids", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--regimes", default="iid,structured")
    p.add_argument("--layer-scales", default="1:1.15:1.3")
    p = sub.add_parser("ref")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--cases", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--quant", choices=["gguf", "f32", "f16", "none"], default="gguf")
    p.add_argument("--threads", type=int, default=3)
    p = sub.add_parser("weights")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--quant", choices=["gguf", "f32"], default="gguf")
    p = sub.add_parser("compare")
    p.add_argument("--cases", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--ref", required=True)
    p.add_argument("--ref-none", default=None)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--tokenizer", default=None)
    p.add_argument("--gate-logits", type=float, default=2e-3)
    p.add_argument("--gate-conf", type=float, default=2e-2)
    a = ap.parse_args()
    fn = {"tokenize": cmd_tokenize, "make-cases": cmd_make_cases, "ref": cmd_ref, "weights": cmd_weights, "compare": cmd_compare}[a.cmd]
    sys.exit(fn(a) or 0)


if __name__ == "__main__":
    main()
