#!/usr/bin/env python3
"""HF float32 autograd reference for the qwen4exp training gradients (work package W10).

  hf_autograd_ref.py CHECKPOINT_DIR DUMP_FILE [--n-train N] [--bf16-ok]

CHECKPOINT_DIR is the HF-layout checkpoint of tests/qwen4exp/make_fixtures.py (OUT/ck), DUMP_FILE is written by
`QWEN4EXP_TRAIN_DUMP=file test-qwen4exp-train` (the LoRA A and B values the Llama trainer started from, their gradients, and the loss).

The script loads the UNMODIFIED transformers Qwen4MoeForCausalLM (text model) in float32, adds the same LoRA delta  W' = W + (alpha / r) B A  to every
adapted projection (mapped from the GGUF layout back to the HF layout: the inverse of the converter's V-head reorder, the expert gate / up split), runs the
same next-token cross entropy on the same 24 tokens, and backpropagates with torch autograd. It then prints, per adapter tensor and per group, the relative
L2 error of Llama's gradient against the autograd gradient, and the loss difference.

Fixed selection: the QSA indexer's top-k is a constant in torch autograd as well (transformers has no gradient through the selection), which is the
definition this comparison uses.
"""
import argparse
import json
import re
import struct
import sys

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig
from transformers.models.qwen4_moe import modeling_qwen4_moe as M


def read_dump(path):
    out = {}
    with open(path, "rb") as f:
        loss, = struct.unpack("<d", f.read(8))
        n, = struct.unpack("<q", f.read(8))
        for _ in range(n):
            ln, = struct.unpack("<q", f.read(8))
            name = f.read(ln).decode()
            ne0, ne1, cnt = struct.unpack("<qqq", f.read(24))
            val = np.frombuffer(f.read(4 * cnt), dtype=np.float32).copy()
            grad = np.frombuffer(f.read(4 * cnt), dtype=np.float32).copy()
            out[name] = (ne0, ne1, val, grad)
    return loss, out


def undo_v_reorder(t, dim, k_heads, v_per_k, head_dim):
    """inverse of the converter's _reorder_v_heads (grouped -> tiled): tiled -> grouped along `dim`"""
    shape = list(t.shape)
    new_shape = shape[:dim] + [v_per_k, k_heads, head_dim] + shape[dim + 1:]   # tiled order is [v_per_k, k_heads]
    t = t.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ck")
    ap.add_argument("dump")
    ap.add_argument("--n-train", type=int, default=24)
    ap.add_argument("--tol", type=float, default=2e-3)
    ap.add_argument("--by-layer", default="", help="comma list of tensor kinds whose per-layer errors are printed")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"], help="precision of the reference (float64 = the numerical truth the float32 runs are judged against)")
    ap.add_argument("--save-grads", default="", help="write the per-tensor reference gradients to this npz")
    ap.add_argument("--vs-npz", default="", help="npz written by --save-grads (a float64 run): compare the Llama dump with it, no model is run")
    ap.add_argument("--round-bits", type=int, default=0, help="round every base weight to this many mantissa bits first (10 = TF32): the reference-side noise probe that bounds what reduced-precision matmuls do to the gradients")
    ap.add_argument("--base-only", action="store_true", help="print the loss of the unadapted model and exit (the forward check)")
    args = ap.parse_args()

    if args.vs_npz:
        loss_s, dump = read_dump(args.dump)
        ref = np.load(args.vs_npz)
        groups = {}
        for name, (ne0, ne1, val, g_sal) in dump.items():
            g_ref = ref[name]
            rel = np.linalg.norm(g_sal.astype(np.float64) - g_ref) / (np.linalg.norm(g_ref) + 1e-30)
            kind = re.sub(r"blk\.\d+\.", "", name[:-2]).replace(".weight", "")
            groups.setdefault(kind, []).append((rel, np.linalg.norm(g_ref)))
        bad = 0
        for kind, v in sorted(groups.items()):
            r = max(x[0] for x in v)
            ok = r < args.tol
            bad += not ok
            print(f"  {kind:18s} {len(v):3d} tensors  max rel L2 err {r:.3e}  |g_ref| {np.mean([x[1] for x in v]):.3e}  {'ok' if ok else 'FAIL'}")
        if not groups: sys.exit("no adapter tensors in the dump")
        print(f"llama vs float64 reference: worst per-tensor relative L2 error {max(x[0] for v in groups.values() for x in v):.3e} (tol {args.tol:.1e}); {bad} failing group(s)")
        sys.exit(1 if bad else 0)

    torch.manual_seed(0)
    torch.set_num_threads(8)
    # the official loader (it applies transformers' own checkpoint conversion: stacked experts, n-gram shards, buffers); text path only is used afterwards
    full = M.Qwen4MoeForConditionalGeneration.from_pretrained(args.ck, dtype=torch.float32, attn_implementation="eager")
    if args.round_bits:
        drop = 23 - args.round_bits
        n_rounded = 0
        with torch.no_grad():
            for prm in full.parameters():
                if prm.dtype == torch.float32:
                    xi = prm.view(torch.int32)
                    xi.copy_((xi + (1 << (drop - 1))) & ~((1 << drop) - 1))
                    n_rounded += 1
        print(f"rounded {n_rounded} parameter tensors to {args.round_bits} mantissa bits")
        # TF32 also rounds the ACTIVATIONS entering every matmul: round every nn.Linear input the same way
        def _round_in(mod, inp):
            x = inp[0]
            if x.dtype != torch.float32:
                return None
            xi = x.contiguous().view(torch.int32)
            r = ((xi + (1 << (drop - 1))) & ~((1 << drop) - 1)).view(torch.float32).reshape(x.shape)
            return (x + (r - x).detach(),) + tuple(inp[1:])   # straight-through: the value is rounded, the gradient path is kept
        for mod in full.modules():
            if isinstance(mod, torch.nn.Linear):
                mod.register_forward_pre_hook(_round_in)
    DT = torch.float64 if args.dtype == "float64" else torch.float32
    full = full.to(DT)
    tc = full.config.text_config

    class TextLM(torch.nn.Module):   # the language model + head, token ids in, logits out
        def __init__(self, f):
            super().__init__()
            self.model = f.model.language_model
            self.lm_head = f.lm_head

        def forward(self, ids, use_cache=False):
            h = self.model(input_ids=ids, use_cache=False).last_hidden_state
            return type("O", (), {"logits": self.lm_head(h)})()

    model = TextLM(full)
    model.eval()

    tokens = json.load(open(args.ck.rsplit("/", 1)[0] + "/fixtures.json"))["tokens"][: args.n_train + 1]
    ids = torch.tensor(tokens[: args.n_train])[None]
    labels = torch.tensor(tokens[1: args.n_train + 1])

    if args.base_only:
        with torch.no_grad():
            lg = model(ids, use_cache=False).logits[0]
            print(f"base loss (no adapter), hf float32: {torch.nn.functional.cross_entropy(lg, labels).item():.8f}")
            fx = json.load(open(args.ck.rsplit("/", 1)[0] + "/fixtures.json"))
            full = torch.tensor(fx["tokens"])[None]
            hf_full = model(full, use_cache=False).logits[0].double()
            ref = torch.tensor(fx["logits"], dtype=torch.float64)
            d = (hf_full - ref).abs().max(dim=1).values
            print("hf vs float64 fixture logits, max|d| per position:", " ".join(f"{x:.1e}" for x in d.tolist()))
        return
    loss_s, dump = read_dump(args.dump)
    k_heads, v_heads = tc.linear_num_key_heads, tc.linear_num_value_heads
    v_per_k = v_heads // k_heads
    hv = tc.linear_value_head_dim
    n_exp, inter = tc.num_experts, tc.moe_intermediate_size

    # GGUF tensor name -> (HF parameter path, transform from the GGUF-layout [out, in] delta to the HF-layout delta)
    def hf_target(name):
        m = re.match(r"blk\.(\d+)\.(.*)\.weight", name) or re.match(r"(output)\.weight", name)
        if m is None:
            return None
        if m.group(1) == "output":
            return "lm_head.weight", lambda d: d
        L, kind = int(m.group(1)), m.group(2)
        lay = f"model.layers.{L}."   # TextLM.model is the language model: parameter paths start at "model.layers"
        simple = {
            "attn_q": lay + "self_attn.q_proj.weight", "attn_k": lay + "self_attn.k_proj.weight", "attn_v": lay + "self_attn.v_proj.weight",
            "attn_output": lay + "self_attn.o_proj.weight",
            "ffn_gate_inp": lay + "mlp.gate.weight",
            "ffn_gate_shexp": lay + "mlp.shared_expert.gate_proj.weight", "ffn_up_shexp": lay + "mlp.shared_expert.up_proj.weight",
            "ffn_down_shexp": lay + "mlp.shared_expert.down_proj.weight",
            "hc_attn_down": lay + "attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_up": lay + "attn_hyper_connection.input_mix_weight_up.weight",
            "hc_attn_inject": lay + "attn_hyper_connection.block_inject_weight.weight",
            "hc_ffn_down": lay + "mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_up": lay + "mlp_hyper_connection.input_mix_weight_up.weight",
            "hc_ffn_inject": lay + "mlp_hyper_connection.block_inject_weight.weight",
            "ple_key": lay + "ple.key_proj.weight", "ple_value": lay + "ple.value_proj.weight",
        }
        if kind in simple:
            return simple[kind], lambda d: d
        # the GDN projections: the converter reordered the V heads grouped -> tiled; the delta in the GGUF layout is mapped back
        if kind == "attn_qkv":
            def f(d):
                qk = d[: 2 * k_heads * tc.linear_key_head_dim]
                v = undo_v_reorder(d[2 * k_heads * tc.linear_key_head_dim:], 0, k_heads, v_per_k, hv)
                return torch.cat([qk, v], 0)
            return lay + "linear_attn.in_proj_qkv.weight", f
        if kind == "attn_gate":
            return lay + "linear_attn.in_proj_z.weight", lambda d: undo_v_reorder(d, 0, k_heads, v_per_k, hv)
        if kind == "ssm_beta":
            return lay + "linear_attn.in_proj_b.weight", lambda d: undo_v_reorder(d, 0, k_heads, v_per_k, 1)
        if kind == "ssm_alpha":
            return lay + "linear_attn.in_proj_a.weight", lambda d: undo_v_reorder(d, 0, k_heads, v_per_k, 1)
        if kind == "ssm_out":
            return lay + "linear_attn.out_proj.weight", lambda d: undo_v_reorder(d, 1, k_heads, v_per_k, hv)
        # routed experts: the LoRA is shared by every expert (added to each selected expert's output)
        if kind in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            return (lay + "mlp.experts.gate_up_proj" if kind != "ffn_down_exps" else lay + "mlp.experts.down_proj"), kind
        raise KeyError(kind)

    params = dict(model.named_parameters())
    deltas = {}   # HF param name -> list of (delta tensor requiring grad leaf pair, gguf name)
    leaves = {}
    for name, (ne0, ne1, val, _g) in dump.items():
        if not name.endswith(".A"):
            continue
        base = name[:-2]
        a_shape = dump[base + ".A"]
        a = torch.tensor(dump[base + ".A"][2]).to(DT).reshape(dump[base + ".A"][1], dump[base + ".A"][0])   # ne0 = in, ne1 = rank -> [rank, in]
        b = torch.tensor(dump[base + ".B"][2]).to(DT).reshape(dump[base + ".B"][1], dump[base + ".B"][0])   # ne0 = rank, ne1 = out -> [out, rank]
        a.requires_grad_(True); b.requires_grad_(True)
        leaves[base] = (a, b)
    rank = next(iter(leaves.values()))[0].shape[0]
    scale = 1.0   # alpha = rank in the test
    tgt = {n: hf_target(n) for n in leaves}

    # functional call with W' = W + scale * B A for every adapted dense weight; expert LoRA is added through hooks on the expert module output
    base_sd = {k: v.detach() for k, v in model.named_parameters()}
    new = dict(base_sd)
    expert_lora = {}
    for gname, (a, b) in leaves.items():
        hf_name, tf = tgt[gname]
        if isinstance(tf, str):
            expert_lora.setdefault(hf_name, {})[tf] = (a, b)
            continue
        delta = tf(scale * (b @ a))
        new[hf_name] = new[hf_name] + delta
    # routed-expert LoRA: y_e += scale * B (A x) for every selected expert; patch the experts forward
    for L in range(tc.num_hidden_layers):
        ex = model.model.layers[L].mlp.experts if hasattr(model.model.layers[L], "mlp") else None
        key_gu = f"model.layers.{L}.mlp.experts.gate_up_proj"
        key_dn = f"model.layers.{L}.mlp.experts.down_proj"
        lo = {}
        for kind in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
            g = f"blk.{L}.{kind}.weight"
            if g in leaves:
                lo[kind] = leaves[g]
        if not lo:
            continue
        ex = model.model.layers[L].mlp.experts
        orig = ex.forward
        def make(ex=ex, lo=lo, orig=orig):
            def fwd(hidden_states, top_k_index, top_k_weights):
                out = torch.zeros_like(hidden_states)
                mask = torch.nn.functional.one_hot(top_k_index, num_classes=ex.num_experts).permute(2, 1, 0)
                for e in range(ex.num_experts):
                    idx_k, tok = torch.where(mask[e])
                    if tok.numel() == 0:
                        continue
                    x = hidden_states[tok]
                    gu = x @ ex.gate_up_proj[e].t()
                    gate, up = gu.chunk(2, dim=-1)
                    if "ffn_gate_exps" in lo:
                        a_, b_ = lo["ffn_gate_exps"]; gate = gate + scale * (x @ a_.t()) @ b_.t()
                    if "ffn_up_exps" in lo:
                        a_, b_ = lo["ffn_up_exps"]; up = up + scale * (x @ a_.t()) @ b_.t()
                    h = torch.nn.functional.silu(gate) * up
                    y = h @ ex.down_proj[e].t()
                    if "ffn_down_exps" in lo:
                        a_, b_ = lo["ffn_down_exps"]; y = y + scale * (h @ a_.t()) @ b_.t()
                    out.index_add_(0, tok, y * top_k_weights[tok, idx_k, None])
                return out
            return fwd
        ex.forward = make()
    # load the adapted dense weights
    with torch.no_grad():
        for k, v in new.items():
            if not (k in expert_lora):
                params[k].copy_(v.detach() if not v.requires_grad else v.detach())
    # dense adapted weights must carry autograd: use torch.func.functional_call
    from torch.func import functional_call
    adapted = {k: new[k] for k in new if k not in base_sd or new[k] is not base_sd[k]}
    out = functional_call(model, adapted, (ids,), {"use_cache": False}, strict=False)
    logits = out.logits[0]
    loss = torch.nn.functional.cross_entropy(logits, labels)
    loss.backward()
    print(f"loss: llama {loss_s:.8f}  hf-float32 {loss.item():.8f}  diff {abs(loss_s - loss.item()):.2e}")

    if args.save_grads:
        np.savez(args.save_grads, **{f"{g}.{w}": (leaf.grad.reshape(-1).double().numpy()) for g, (a, b) in leaves.items() for w, leaf in (("A", a), ("B", b))})
        print(f"saved reference gradients to {args.save_grads}")
    # compare gradients
    groups = {}
    worst = 0.0
    for gname, (a, b) in sorted(leaves.items()):
        for which, leaf in (("A", a), ("B", b)):
            ne0, ne1, val, g_sal = dump[f"{gname}.{which}"]
            g_hf = leaf.grad.reshape(-1).double().numpy() if leaf.grad is not None else np.zeros_like(g_sal, dtype=np.float64)
            g_sal = g_sal.astype(np.float64)
            # Llama A is stored [ne0 = in, ne1 = rank] row-major in (ne1, ne0): same flattening as torch [rank, in]; B [ne1 = out, ne0 = rank] = torch [out, rank]
            denom = np.linalg.norm(g_hf) + 1e-30
            rel = np.linalg.norm(g_sal - g_hf) / denom
            kind = re.sub(r"blk\.\d+\.", "", gname).replace(".weight", "")
            groups.setdefault(kind, []).append((rel, np.linalg.norm(g_hf), np.linalg.norm(g_sal)))
            if args.by_layer and kind in args.by_layer.split(","):
                print(f"    {gname}.{which}: rel {rel:.3e}  |hf| {np.linalg.norm(g_hf):.3e}  |sal| {np.linalg.norm(g_sal):.3e}  cos {float(g_sal @ g_hf / (np.linalg.norm(g_sal) * np.linalg.norm(g_hf) + 1e-30)):.5f}")
            worst = max(worst, rel)
    bad = 0
    for kind, v in sorted(groups.items()):
        r = max(x[0] for x in v)
        ok = r < args.tol
        bad += not ok
        print(f"  {kind:18s} {len(v):3d} tensors  max rel L2 err {r:.3e}  |g_hf| {np.mean([x[1] for x in v]):.3e}  {'ok' if ok else 'FAIL'}")
    print(f"worst per-tensor relative L2 error {worst:.3e} (tol {args.tol:.1e}); {bad} failing group(s)")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
