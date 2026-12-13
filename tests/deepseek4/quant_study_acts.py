#!/usr/bin/env python3
"""Real-activation study of 4-bit candidates for the Q8_0 tensors of DeepSeek V4 Flash (Task 18C phase 0).

The PyTorch reference of the port (ref_layers.RefModel) runs the first layers of a real-weight GGUF (the 6-layer subset: every layer kind, hash and bias router, ratio
0 / 4 / 128) on a real text. The weights come from the GGUF (Q8_0 dequantized = exactly what the service multiplies; MXFP4 experts through ggml's own dequantizer);
the activation in front of every quantized weight is rounded to Q8_0 like the production build. Then:

  isolated   for every (layer, class), the INPUT the baseline chain really produced is multiplied by the Q8_0 weight and by each candidate's weight: relative L2 of the
             output (teacher forced: one matrix, nothing accumulated)
  chain      the whole chain re-run with the candidate in all attention classes (or a chosen class set): per layer rel L2 of the residual stream against the baseline chain,
             the number of (layer, token) routed-expert SETS that changed (the discrete decision that amplifies a perturbation), and the truncated-model logits
             (head on the 6-layer residual): rel L2, top-1 agreement, KL(base || variant) in nats per token

    python quant_study_acts.py --gguf 6layer.gguf --cfg-dir DIR(config.json, tokenizer.json) --text TEXT --lib libggml-base.so --gguf-py gguf-py \
        --ntok 512 --threads 3 --isolated Q4_0,Q4_K,IQ4_NL,IQ4_XS,MXFP4 --chain "Q4_K:wq_a,wq_b,wkv,wo_a,wo_b" --chain "Q4_0:wq_a,wq_b,wkv,wo_a,wo_b" --out out.json
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import ref_layers  # noqa: E402
from quant_codec import Codec, rel_l2  # noqa: E402

ATTN = ["wq_a", "wq_b", "wkv", "wo_a", "wo_b"]
CLS_OF = {"attn.wq_a": "wq_a", "attn.wq_b": "wq_b", "attn.wkv": "wkv", "attn.wo_a": "wo_a", "attn.wo_b": "wo_b", "attn.indexer.wq_b": "idx_wq_b",
          "ffn.shared_experts.w1": "sh", "ffn.shared_experts.w3": "sh", "ffn.shared_experts.w2": "sh"}
G_MAP = {"attn.wq_a": "attn_q_a", "attn.wq_b": "attn_q_b", "attn.wkv": "attn_kv", "attn.wo_a": "attn_o_a", "attn.wo_b": "attn_o_b",
         "attn.indexer.wq_b": "indexer.wq_b", "ffn.shared_experts.w1": "ffn_gate_shexp", "ffn.shared_experts.w3": "ffn_up_shexp",
         "ffn.shared_experts.w2": "ffn_down_shexp"}
PLAIN = {"attn.q_norm.weight": "attn_q_a_norm.weight", "attn.kv_norm.weight": "attn_kv_norm.weight", "attn.attn_sink": "attn_sink.weight",
         "attn_norm.weight": "attn_norm.weight", "ffn_norm.weight": "ffn_norm.weight", "ffn.gate.weight": "ffn_gate_inp.weight", "ffn.gate.bias": "exp_probs_b.bias",
         "ffn.gate.tid2eid": "ffn_gate_tid2eid.weight",
         "attn.compressor.wkv.weight": "compressor.wkv.weight", "attn.compressor.wgate.weight": "compressor.wgate.weight", "attn.compressor.ape": "compressor.ape.weight",
         "attn.compressor.norm.weight": "compressor.norm.weight", "attn.indexer.weights_proj.weight": "indexer.weights_proj.weight",
         "attn.indexer.compressor.wkv.weight": "indexer.wkv.weight", "attn.indexer.compressor.wgate.weight": "indexer.wgate.weight",
         "attn.indexer.compressor.ape": "indexer.ape.weight", "attn.indexer.compressor.norm.weight": "indexer.norm.weight",
         "hc_attn_fn": "hc_attn_fn.weight", "hc_attn_scale": "hc_attn_scale.weight", "hc_attn_base": "hc_attn_base.weight",
         "hc_ffn_fn": "hc_ffn_fn.weight", "hc_ffn_scale": "hc_ffn_scale.weight", "hc_ffn_base": "hc_ffn_base.weight"}


class Shim:
    """membership test used by RefModel.moe_weights ('gate.bias' / 'gate.tid2eid' present?)"""

    def __init__(self, names):
        self.names = names

    def __contains__(self, hf):
        m = re.match(r"layers\.(\d+)\.(.*)$", hf)
        return bool(m) and PLAIN.get(m[2]) is not None and f"blk.{m[1]}.{PLAIN[m[2]]}" in self.names


class GgufRef(ref_layers.RefModel):
    def __init__(self, gguf_path, cfg_dir, codec, gguf_mod, plan=None, head_fmt=None):
        self.g = gguf_mod
        self.rd = gguf_mod.GGUFReader(gguf_path)
        self.by = {t.name: t for t in self.rd.tensors}
        self.codec, self.plan, self.head_fmt = codec, plan or {}, head_fmt
        self.tags, self.capture, self.w8 = {}, None, {}
        super().__init__(cfg_dir, dtype=torch.float32, quant="gguf", ck=Shim(self.by), stream_experts=True)

    def _tensor_f32(self, gname):
        t = self.by[gname]
        ty = t.tensor_type.name
        if ty == "F32":
            return torch.from_numpy(np.asarray(t.data, dtype=np.float32).copy())
        if ty == "F16":
            return torch.from_numpy(np.asarray(t.data).astype(np.float32))
        if ty == "I32":
            return torch.from_numpy(np.asarray(t.data).copy())
        cols = int(t.shape[0])
        raw = np.asarray(t.data).reshape(-1, self.codec.row_bytes(ty, cols))
        return torch.from_numpy(self.codec.dequantize(raw, ty, cols))

    def _map(self, hf):
        m = re.match(r"layers\.(\d+)\.(.*)$", hf)
        return int(m[1]), m[2]

    def _t(self, name):
        if name == "embed.weight":
            return self._tensor_f32("token_embd.weight")
        if name == "head.weight":
            return self._tensor_f32("output.weight")
        if name == "norm.weight":
            return self._tensor_f32("output_norm.weight")
        il, rest = self._map(name)
        return self._tensor_f32(f"blk.{il}.{PLAIN[rest]}")

    def _plain(self, name):
        key = ("p", name)
        if key not in self.cache:
            if name.startswith("hc_head"):
                self.cache[key] = self._tensor_f32(name + ".weight")
            elif name == "norm.weight":
                self.cache[key] = self._tensor_f32("output_norm.weight")
            else:
                self.cache[key] = self._t(name).float()
        return self.cache[key]

    def _dense(self, gname, tag, fmt):
        key = ("q", gname, fmt)
        if key not in self.cache:
            w8 = self._tensor_f32(gname)
            r = w8 if fmt in (None, "Q8_0") else torch.from_numpy(self.codec.roundtrip(w8.numpy(), fmt))
            self.kinds[id(r)] = "q8"
            self.tags[id(r)] = tag
            self.w8[tag] = w8
            self.cache[key] = r
        return self.cache[key]

    def fp8(self, prefix):
        il, rest = self._map(prefix)
        cls = CLS_OF[rest]
        return self._dense(f"blk.{il}.{G_MAP[rest]}.weight", (il, cls, rest), self.plan.get(cls))

    def fp4(self, prefix):
        m = re.match(r"layers\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])$", prefix)
        il, e, w = int(m[1]), int(m[2]), m[3]
        t = self.by[f"blk.{il}.ffn_{ {'w1': 'gate', 'w3': 'up', 'w2': 'down'}[w] }_exps.weight"]
        rows, cols = int(t.shape[1]), int(t.shape[0])
        raw = np.asarray(t.data)[e].reshape(rows, -1)
        r = torch.from_numpy(self.codec.dequantize(raw, "MXFP4", cols))
        self.kinds[id(r)] = "q8"
        return r

    def embed(self):
        if ("embed",) not in self.cache:
            self.cache[("embed",)] = self._t("embed.weight")
        return self.cache[("embed",)]

    def head(self):
        key = ("head", self.head_fmt)
        if key not in self.cache:
            w8 = self._tensor_f32("output.weight")
            r = w8 if self.head_fmt in (None, "Q8_0") else torch.from_numpy(self.codec.roundtrip(w8.numpy(), self.head_fmt))
            self.kinds[id(r)] = "q8"
            self.cache[key] = r
        return self.cache[key]

    def act_hook(self, t, w):
        out = super().act_hook(t, w)
        tag = self.tags.get(id(w))
        if self.capture is not None and tag is not None:
            self.capture.setdefault(tag, []).append(out.detach().reshape(-1, out.shape[-1]).clone() if tag[1] != "wo_a" else out.detach().reshape(-1, *out.shape[-2:]).clone())
        return out


def tokens_of(cfg_dir, text, n):
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(Path(cfg_dir) / "tokenizer.json"))
    ids = tk.encode(Path(text).read_text(encoding="utf-8"), add_special_tokens=False).ids
    assert len(ids) >= n - 1, f"text gives {len(ids)} tokens"
    return torch.tensor([0] + ids[: n - 1], dtype=torch.long)


def run_chain(m, tokens, layers):
    t0 = time.time()
    logits, outs = m.forward(tokens, layers=layers)
    sets = {il: d for (k, il, d) in m.decisions if k == "moe"}
    print(f"  chain {time.time() - t0:.0f} s", flush=True)
    return logits, outs, sets


def kl_top1(base, var):
    lb, lv = torch.log_softmax(base.double(), -1), torch.log_softmax(var.double(), -1)
    kl = (lb.exp() * (lb - lv)).sum(-1)
    return kl.mean().item(), (base.argmax(-1) == var.argmax(-1)).double().mean().item()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--cfg-dir", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--lib", required=True)
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--ntok", type=int, default=512)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--layers", default="0,1,2,3,4,5")
    ap.add_argument("--isolated", default="Q4_0,Q4_K,IQ4_NL,IQ4_XS,MXFP4,Q5_K")
    ap.add_argument("--chain", action="append", default=[], help="FMT:cls,cls[,head] ; cls in wq_a wq_b wkv wo_a wo_b idx_wq_b sh head")
    ap.add_argument("--out")
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    import gguf
    torch.set_num_threads(a.threads)
    codec = Codec(a.lib)
    layers = [int(x) for x in a.layers.split(",")]
    toks = tokens_of(a.cfg_dir, a.text, a.ntok)
    res = dict(ntok=int(toks.numel()), layers=layers, isolated=[], chain=[])

    base = GgufRef(a.gguf, a.cfg_dir, codec, gguf)
    base.capture = {}
    print("baseline chain (Q8_0 attention / shared expert / head)", flush=True)
    lg0, outs0, sets0 = run_chain(base, toks, layers)
    cap = base.capture
    base.capture = None

    print("isolated per-matrix output error on the baseline's own activations", flush=True)
    for tag in sorted(cap, key=lambda t: (t[0], t[1], t[2])):
        il, cls, rest = tag
        W8 = base.w8[tag]
        X = torch.cat([x for x in cap[tag]], 0)
        if cls == "wo_a":
            Gn, d_o = 8, W8.shape[0] // 8
            def fwd(W):
                return torch.einsum("ngk,grk->ngr", X, W.view(Gn, d_o, -1))
        else:
            def fwd(W):
                return X @ W.T
        y0 = fwd(W8)
        row = dict(layer=il, cls=cls, tensor=rest, n=int(X.shape[0]))
        for c in a.isolated.split(","):
            if W8.shape[1] % codec.traits(c).blck_size:
                row[c] = None
                continue
            Wc = torch.from_numpy(codec.roundtrip(W8.numpy(), c))
            row[c] = rel_l2(fwd(Wc).numpy(), y0.numpy())
            row[c + "_w"] = rel_l2(Wc.numpy(), W8.numpy())
        res["isolated"].append(row)
        print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    for spec in a.chain:
        fmt, cl = spec.split(":")
        classes = cl.split(",")
        plan = {c: fmt for c in classes if c != "head"}
        print(f"chain {spec}", flush=True)
        m = GgufRef(a.gguf, a.cfg_dir, codec, gguf, plan=plan, head_fmt=fmt if "head" in classes else None)
        lg, outs, sets = run_chain(m, toks, layers)
        row = dict(spec=spec, layers=[], logits_rel_l2=rel_l2(lg.numpy(), lg0.numpy()))
        row["kl_nats"], row["top1_agree"] = kl_top1(lg0, lg)
        for j, il in enumerate(layers):
            flips = int((sets0[il] != sets[il]).any(-1).sum())
            row["layers"].append(dict(layer=il, resid_rel_l2=rel_l2(outs[j].numpy(), outs0[j].numpy()), expert_set_changed_tokens=flips))
        res["chain"].append(row)
        print(json.dumps(row), flush=True)
        del m
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
