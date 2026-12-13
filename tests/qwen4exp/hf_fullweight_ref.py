#!/usr/bin/env python3
"""HF float64 autograd reference for FULL-WEIGHT qwen4exp training gradients (W13 M1; the LoRA version is hf_autograd_ref.py).

  hf_fullweight_ref.py CK GGUF WINDOWS --cmp DUMP_PREFIX:NWIN [--cmp ...] [--dtype float64] [--tol X] [--json OUT]

CK        the HF-layout checkpoint (tests/qwen4exp/real/w13_real_ck.py: the real BF16 layers, the first experts, a toy PLE table)
GGUF      the file Llama trains (w13_vocab_cut.py of the converted ck): F32 trunk. Every mapped tensor of the HF model is OVERWRITTEN with the GGUF value (the inverse of the converter's
          transforms: V-head reorder, the +1 of the RMS norms, -exp of A_log, the expert gate / up split), so the two sides hold the same numbers whatever the converter rounded
WINDOWS   one window per line, T + 1 token ids
--cmp     a dump of test-qwen4exp-ep-real (PREFIX.bin / PREFIX.json, --dump grad) and the number of windows its combined batch held: the reference is the gradient of the mean cross entropy over the
          FIRST NWIN windows (equal-length windows: the mean of the per-window means, which is what the data-parallel average of the ranks computes)

The reference differentiates the UNMODIFIED transformers Qwen4Moe text model. The QSA indexer's top-k is a constant in torch autograd (as in W10). For every Llama tensor it prints the relative
L2 error ||g_sal - g_ref|| / ||g_ref|| (grouped by tensor kind) and, with --json, writes the per-tensor numbers.
"""
import argparse
import json
import re
import sys

import numpy as np
import torch

sys.path.insert(0, __file__.rsplit("/tests/", 1)[0] + "/gguf-py")
import gguf  # noqa: E402
from safetensors import safe_open  # noqa: E402
from transformers import AutoConfig  # noqa: E402
from transformers.models.qwen4_moe import modeling_qwen4_moe as M  # noqa: E402


def reorder(t, dim, k_heads, v_per_k, hd):
    """the converter's _reorder_v_heads: grouped -> tiled along `dim`"""
    shape = list(t.shape)
    dim = dim % len(shape)
    ns = shape[:dim] + [k_heads, v_per_k, hd] + shape[dim + 1:]
    t = t.reshape(*ns)
    perm = list(range(len(ns)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def unreorder(t, dim, k_heads, v_per_k, hd):
    return reorder(t, dim, v_per_k, k_heads, hd)   # the swap of the two factors is its own inverse


def make_map(tc):
    """GGUF tensor name -> (HF param name, forward(hf) -> gguf-layout linear part, inverse(gguf value) -> hf value, constant added by the converter, special)"""
    kh, vh = tc.linear_num_key_heads, tc.linear_num_value_heads
    vpk, hv, hk = vh // kh, tc.linear_value_head_dim, tc.linear_key_head_dim
    qk = 2 * kh * hk
    I = tc.moe_intermediate_size
    ident = (lambda x: x, lambda x: x)

    def vrow(dim, hd):
        return (lambda x: reorder(x, dim, kh, vpk, hd), lambda x: unreorder(x, dim, kh, vpk, hd))

    def conv(sq):
        def f(x):
            x = x.squeeze(1)
            return torch.cat([x[:qk], reorder(x[qk:], 0, kh, vpk, hv)], 0)

        def g(x):
            x = torch.cat([x[:qk], unreorder(x[qk:], 0, kh, vpk, hv)], 0)
            return x.unsqueeze(1)
        return (f, g)

    def qkv():
        return (lambda x: torch.cat([x[:qk], reorder(x[qk:], 0, kh, vpk, hv)], 0), lambda x: torch.cat([x[:qk], unreorder(x[qk:], 0, kh, vpk, hv)], 0))

    def ple_conv():
        return (lambda x: x.squeeze(1), lambda x: x.unsqueeze(1))

    out = {}

    def add(g, hf, tf, c=0.0, special=None):
        out[g] = (hf, tf[0], tf[1], c, special)

    for L in range(tc.num_hidden_layers):
        p = f"layers.{L}."
        b = f"blk.{L}."
        for a, g in (("attn", "attn"), ("mlp", "ffn")):
            h = p + a + "_hyper_connection."
            add(b + f"hc_{g}_norm.weight", h + "hc_norm.weight", ident, 1.0)
            add(b + f"hc_{g}_down.weight", h + "input_mix_weight_down.weight", ident)
            add(b + f"hc_{g}_up.weight", h + "input_mix_weight_up.weight", ident)
            add(b + f"hc_{g}_inject.weight", h + "block_inject_weight.weight", ident)
        if tc.layer_types[L] == "linear_attention":
            la = p + "linear_attn."
            add(b + "ssm_a", la + "A_log", vrow(0, 1), 0.0, "neg_exp")
            add(b + "ssm_dt.bias", la + "dt_bias", vrow(0, 1))
            add(b + "ssm_conv1d.weight", la + "conv1d.weight", conv(True))
            add(b + "ssm_alpha.weight", la + "in_proj_a.weight", vrow(0, 1))
            add(b + "ssm_beta.weight", la + "in_proj_b.weight", vrow(0, 1))
            add(b + "attn_qkv.weight", la + "in_proj_qkv.weight", qkv())
            add(b + "attn_gate.weight", la + "in_proj_z.weight", vrow(0, hv))
            add(b + "ssm_norm.weight", la + "norm.weight", ident)
            add(b + "ssm_out.weight", la + "out_proj.weight", vrow(1, hv))
        else:
            sa = p + "self_attn."
            add(b + "attn_q.weight", sa + "q_proj.weight", ident)
            add(b + "attn_k.weight", sa + "k_proj.weight", ident)
            add(b + "attn_v.weight", sa + "v_proj.weight", ident)
            add(b + "attn_output.weight", sa + "o_proj.weight", ident)
            add(b + "attn_q_norm.weight", sa + "q_norm.weight", ident, 1.0)
            add(b + "attn_k_norm.weight", sa + "k_norm.weight", ident, 1.0)
        m = p + "mlp."
        add(b + "ffn_gate_inp.weight", m + "gate.weight", ident)
        add(b + "ffn_gate_shexp.weight", m + "shared_expert.gate_proj.weight", ident)
        add(b + "ffn_up_shexp.weight", m + "shared_expert.up_proj.weight", ident)
        add(b + "ffn_down_shexp.weight", m + "shared_expert.down_proj.weight", ident)
        add(b + "ffn_gate_inp_shexp.weight", m + "shared_expert_gate.weight", ident)
        add(b + "ffn_gate_exps.weight", m + "experts.gate_up_proj", ident, 0.0, ("gate", I))
        add(b + "ffn_up_exps.weight", m + "experts.gate_up_proj", ident, 0.0, ("up", I))
        add(b + "ffn_down_exps.weight", m + "experts.down_proj", ident)
        if (L + 1) in tc.ple_layer_ids:
            pl = p + "ple."
            add(b + "ple_conv1d.weight", pl + "conv1d.weight", ple_conv())
            add(b + "ple_key.weight", pl + "key_proj.weight", ident)
            add(b + "ple_value.weight", pl + "value_proj.weight", ident)
            add(b + "ple_norm_key.weight", pl + "norm_key.weight", ident, 1.0)
            add(b + "ple_norm_query.weight", pl + "norm_query.weight", ident, 1.0)
            add(b + "ple_norm_conv.weight", pl + "norm_conv.weight", ident, 1.0)
    h = "hyper_connection_mixer."
    add("output_hc_norm.weight", h + "hc_norm.weight", ident, 1.0)
    add("output_hc_down.weight", h + "input_mix_weight_down.weight", ident)
    add("output_hc_up.weight", h + "input_mix_weight_up.weight", ident)
    return out


def trim():
    """give freed heap pages back to the OS (the host is shared: the reference must stay inside its memory budget)"""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def anon_gb():
    for ln in open("/proc/self/status"):
        if ln.startswith("RssAnon"):
            return int(ln.split()[1]) / 1048576
    return -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ck")
    ap.add_argument("gguf")
    ap.add_argument("windows")
    ap.add_argument("--cmp", action="append", default=[])
    ap.add_argument("--dtype", default="float64", choices=["float32", "float64"])
    ap.add_argument("--json", default="")
    ap.add_argument("--tol", type=float, default=0.0)
    args = ap.parse_args()
    DT = torch.float64 if args.dtype == "float64" else torch.float32
    torch.manual_seed(0)
    torch.set_num_threads(8)
    torch.set_default_dtype(DT)

    cfg = AutoConfig.from_pretrained(args.ck)
    tc = cfg.text_config
    tc._attn_implementation = "eager"
    tc._experts_implementation = "eager"   # the grouped-mm path has no float64 kernel
    model = M.Qwen4MoeTextModel(tc).eval()
    trim()
    print(f"model built, anonymous memory {anon_gb():.1f} GB", flush=True)
    head = torch.nn.Linear(tc.hidden_size, tc.vocab_size, bias=False).to(DT)
    sd = model.state_dict()
    # 1) the checkpoint: everything it holds (the toy PLE table, buffers, the frozen embedding and head, every dense / expert weight)
    idx = json.load(open(args.ck + "/model.safetensors.index.json"))["weight_map"]
    loaded = set()
    shards = {}
    with torch.no_grad():
        for fn in sorted(set(idx.values())):
            with safe_open(f"{args.ck}/{fn}", "pt") as f:
                for k in f.keys():
                    t = f.get_tensor(k)
                    if k == "lm_head.weight":
                        head.weight.copy_(t.to(DT)); continue
                    kk = k[len("model.language_model."):] if k.startswith("model.language_model.") else None
                    if kk is not None and ".ngram_embedding.shard_" in kk:   # transformers' loader concatenates the row shards into one table
                        base, _, part = kk.partition(".ngram_embedding.shard_")
                        shards.setdefault(base, {})[int(part.split(".")[0])] = t
                        continue
                    if kk is None or kk not in sd:
                        continue
                    sd[kk].copy_(t.to(sd[kk].dtype)); loaded.add(kk)
        for base, parts in shards.items():
            key = base + ".ngram_embedding.weight"
            sd[key].copy_(torch.cat([parts[i] for i in range(len(parts))], 0).to(sd[key].dtype)); loaded.add(key)
        trim()
    missing = [k for k, v in model.named_parameters() if k not in loaded]
    print("parameters not in the checkpoint:", missing[:6], "..." if len(missing) > 6 else "")
    print(f"checkpoint loaded, anonymous memory {anon_gb():.1f} GB", flush=True)
    # 2) the GGUF values over every mapped parameter
    rd = gguf.GGUFReader(args.gguf)
    gt = {t.name: t for t in rd.tensors}
    fmap = make_map(tc)
    params = dict(model.named_parameters())
    for p in params.values():
        p.requires_grad_(False)
    tracked = {}   # hf name -> param that carries a gradient
    seen_hf = {}
    worst_ck = {}
    with torch.no_grad():
        for g, (hf, fwd, inv, c, sp) in fmap.items():
            if g not in gt:
                continue
            val = torch.from_numpy(np.asarray(gt[g].data).astype(np.float32).copy()).to(DT)
            if sp == "neg_exp":
                hfv = inv(torch.log(-val))
            elif sp is not None:
                half, I = sp
                cur = params[hf]
                hfv = cur.detach().clone()
                hfv[:, :I] = val if half == "gate" else hfv[:, :I]
                hfv[:, I:] = val if half == "up" else hfv[:, I:]
            else:
                hfv = inv(val - c)
            # what the checkpoint held vs the GGUF value (the converter's rounding of x + 1 in bf16, nothing else may differ)
            ref = params[hf].detach()
            d = (hfv - ref).abs().max().item() / (ref.abs().max().item() + 1e-30)
            kind = re.sub(r"blk\.\d+\.", "", g)
            worst_ck[kind] = max(worst_ck.get(kind, 0.0), d)
            params[hf].copy_(hfv.reshape(params[hf].shape))
            if not params[hf].requires_grad:
                params[hf].requires_grad_(True)
            tracked[hf] = params[hf]
    print("GGUF tensors mapped:", sum(1 for g in fmap if g in gt), "of", len(fmap), "candidates;", "HF parameters carrying a gradient:", len(tracked))
    print("max |gguf - checkpoint| / max|checkpoint| per kind (the converter's own rounding, e.g. bf16 x + 1):",
          {k: float(f"{v:.2e}") for k, v in sorted(worst_ck.items()) if v > 0})
    unmapped = [t.name for t in rd.tensors if t.tensor_type == gguf.GGMLQuantizationType.F32 and "indexer" not in t.name and t.name not in fmap]
    if unmapped:
        sys.exit(f"F32 GGUF tensors without a mapping: {unmapped}")

    wins = [list(map(int, ln.split())) for ln in open(args.windows) if ln.strip()]
    results = {}
    by_hf = {}
    for g, (hf, fwd, inv, c, sp) in fmap.items():
        by_hf.setdefault(hf, []).append(g)
    trim()
    print(f"GGUF values loaded, anonymous memory {anon_gb():.1f} GB", flush=True)
    specs = {}
    for spec in args.cmp:
        prefix, nw = spec.rsplit(":", 1)
        specs.setdefault(int(nw), []).append(prefix)
    for nw, prefixes in sorted(specs.items()):
        ids = torch.tensor([w[:-1] for w in wins[:nw]])
        lab = torch.tensor([w[1:] for w in wins[:nw]])
        dumps = {}
        for prefix in prefixes:
            dumps[prefix] = (json.load(open(prefix + ".json")), np.memmap(prefix + ".bin", dtype=np.float32, mode="r"))
        ents = {pre: {e["name"]: e for e in d["tensors"]} for pre, (d, _) in dumps.items()}
        per = {pre: {} for pre in prefixes}

        def compare(hf_name, grad):
            # the gradient of one HF parameter against every dump, then dropped: the float64 gradients of the whole model never coexist
            for g in by_hf[hf_name]:
                _, fwd, inv, c, sp = fmap[g]
                if sp is not None and sp != "neg_exp":
                    half, I = sp
                    gl = grad[:, :I] if half == "gate" else grad[:, I:]
                else:
                    gl = fwd(grad)
                if sp == "neg_exp":
                    gl = gl / torch.from_numpy(np.asarray(gt[g].data).astype(np.float32).copy()).to(DT)
                ref = gl.reshape(-1).double().numpy()
                for pre in prefixes:
                    ent = ents[pre].get(g)
                    if ent is None:
                        continue
                    mm = dumps[pre][1]
                    sal = np.asarray(mm[ent["off"] // 4: ent["off"] // 4 + ent["n"]], dtype=np.float64)
                    assert ref.size == sal.size, (g, ref.size, sal.size)
                    per[pre][g] = (float(np.linalg.norm(sal - ref) / (np.linalg.norm(ref) + 1e-300)), float(np.linalg.norm(ref)), float(np.linalg.norm(sal)))

        hooks = [p.register_post_accumulate_grad_hook(lambda prm, n=n: (compare(n, prm.grad), setattr(prm, "grad", None), None)[-1])
                 for n, p in tracked.items()]
        for p in tracked.values():
            p.grad = None
        h = model(input_ids=ids, use_cache=False).last_hidden_state
        loss = torch.nn.functional.cross_entropy(head(h).reshape(-1, tc.vocab_size), lab.reshape(-1))
        loss.backward()
        for hk in hooks:
            hk.remove()
        trim()
        print(f"backward done ({nw} window(s)), anonymous memory {anon_gb():.1f} GB", flush=True)
        for prefix in prefixes:
            dump = dumps[prefix][0]
            sal_loss = float(np.mean([l[0] for l in dump["loss"]]))
            print(f"\n== {prefix}: world {dump['world']}, {nw} window(s): loss llama {sal_loss:.8f}  hf {args.dtype} {loss.item():.8f}  diff {abs(sal_loss - loss.item()):.2e}")
            groups = {}
            for g, (rel, _, _) in per[prefix].items():
                groups.setdefault(re.sub(r"blk\.\d+\.", "", g), []).append(rel)
            for kind, v in sorted(groups.items()):
                print(f"  {kind:26s} {len(v):3d} tensors  max rel L2 {max(v):.3e}")
            worst = max(r[0] for r in per[prefix].values())
            print(f"  worst per-tensor relative L2 error {worst:.3e} over {len(per[prefix])} tensors")
            results[f"{prefix}:{nw}"] = {"worst": worst, "loss_diff": abs(sal_loss - loss.item()), "per_tensor": per[prefix], "groups": {k: max(v) for k, v in groups.items()}}
    if args.json:
        json.dump(results, open(args.json, "w"), indent=1)
    if args.tol:
        bad = [s for s, r in results.items() if r["worst"] > args.tol]
        sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
