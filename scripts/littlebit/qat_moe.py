"""LittleBit QAT for Granite MoE (Hugging Face GraniteMoeForCausalLM): per-expert factors.

qat.py handles nn.Linear. A GraniteMoe layer keeps its experts as two stacked parameters of `block_sparse_moe`:

    input_linear.weight   [E, 2 * ffn, hidden]   rows [0, ffn) = gate, [ffn, 2 ffn) = up   (silu(gate) * up)
    output_linear.weight  [E, hidden, ffn]       down

They map to the ggml tensors `blk.N.ffn_gate_exps`, `ffn_up_exps`, `ffn_down_exps` (convert_hf_to_gguf.py splits input_linear at
ffn). Here every expert of each of the three stacks gets its own LittleBit factors, trained as one stacked module:

    pri_u [E, d_out, r]   pri_v [E, d_in, r]   pri_h [E, d_out]   pri_g [E, d_in]   pri_l [E, r]   (+ res_* for the residual path)

Forward of expert e on its tokens: ((((x g_e) sign(V_e)) l_e) sign(U_e)^T) h_e, summed over the primary and residual path, the
same Prop. 1 forward as qat.LBLinear. Routing is the dense model's: the router (`block_sparse_moe.router.layer`), the top-k, the
softmax gates and every multiplier (embedding, residual, attention, logits) are untouched HF code and stay frozen. Design,
rank budget and the choices vs shared factors: docs/littlebit/granite-moe-littlebit.md.
"""
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import granite_moe as gm  # noqa: E402
import littlebit as lb  # noqa: E402
import qat  # noqa: E402

_ = lb  # re-exported for callers that build stacks by hand


class LBExpertStack(qat.LBLinear):
    """Stacked per-expert LittleBit factors of one expert tensor (all experts of a gate, up or down stack).

    Subclass of LBLinear: the parameter naming (`pri_u` ...), `export_factors` (the stacked layout of granite_moe.py), the F32
    latents and the FSDP unit policy are inherited; only the forward differs (tokens arrive grouped by expert, as in HF's
    GraniteMoeParallelExperts.forward(inputs, expert_size))."""

    @classmethod
    def from_stacked(cls, f, k=qat.SMOOTHSIGN_K):
        paths = [("pri", f)] + ([("res", f["res"])] if "res" in f else [])
        return cls(paths, k=k)

    @property
    def n_expert(self):
        return self.pri_u.shape[0]

    def forward(self, inputs, expert_size, round_scales=False):
        signs = {}
        for prefix in self.prefixes:  # sign of the whole stack once, indexed per expert below
            signs[prefix] = (qat.SmoothSign.apply(getattr(self, f"{prefix}_u"), self.k),
                             qat.SmoothSign.apply(getattr(self, f"{prefix}_v"), self.k))
        outs, start = [], 0
        for e, n in enumerate(expert_size):
            if n == 0:
                continue
            x = inputs[start:start + n]
            start += n
            y = None
            for prefix in self.prefixes:
                su, sv = signs[prefix]
                h, g, l = (getattr(self, f"{prefix}_{nm}")[e] for nm in ("h", "g", "l"))
                if round_scales:
                    h, g, l = qat._f16(h), qat._f16(g), qat._f16(l)
                yp = ((((x * g) @ sv[e]) * l) @ su[e].t()) * h
                y = yp if y is None else y + yp
            outs.append(y)
        if not outs:  # a rank that got no tokens at all: keep the graph connected, contribute nothing
            return inputs.new_zeros((0, self.pri_u.shape[1])) + 0.0 * self.pri_h.sum()
        return torch.cat(outs, dim=0)


class LBGateUp(nn.Module):
    """Replaces GraniteMoeMoE.input_linear: gate and up are separate stacks (they are separate tensors in the GGUF), the output is
    their concatenation [gate | up], the layout GraniteMoeMoE.forward chunks."""

    def __init__(self, gate, up):
        super().__init__()
        self.gate = gate
        self.up = up

    def forward(self, inputs, expert_size):
        return torch.cat([self.gate(inputs, expert_size), self.up(inputs, expert_size)], dim=-1)


def stack_from_paths(paths):
    """qat._table_from_linears hook: build the module of a checkpoint entry (3D latents = an expert stack)."""
    return LBExpertStack(paths)


def llama_permute(w, n_head):
    """convert_hf_to_gguf.py LlamaModel.permute (used for Granite): the rows of q / k go from HF's rotate-half layout to the
    interleaved layout of ggml's RoPE. Works on any array whose first axis is the output rows (weights, U signs, h)."""
    w = np.asarray(w)
    return w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def llama_unpermute(w, n_head):
    """Inverse of llama_permute (GGUF layout -> HF layout)."""
    w = np.asarray(w)
    return w.reshape(n_head, w.shape[0] // n_head // 2, 2, *w.shape[1:]).swapaxes(1, 2).reshape(w.shape)


def qk_heads(model, gname):
    """Number of heads whose rows the converter permuted for this ggml tensor name, or 0 (not permuted)."""
    cfg = model.config
    if ".attn_q." in gname:
        return cfg.num_attention_heads
    if ".attn_k." in gname:
        return cfg.num_key_value_heads
    return 0


class LBQkLinear(qat.LBLinear):
    """LBLinear of attn_q / attn_k: trains in the HF row order, exports in the GGUF (permuted) row order. Permuting output rows
    is exact on the factors (U rows and h), so the exported model equals the trained one."""

    n_head = 0

    def export_factors(self):
        f = super().export_factors()

        def perm(p):
            p["u_sign"] = llama_permute(p["u_sign"], self.n_head)
            p["h"] = llama_permute(p["h"], self.n_head)

        perm(f)
        if "res" in f:
            perm(f["res"])
        return f


def has_experts(model):
    return any(hasattr(layer, "block_sparse_moe") for layer in getattr(getattr(model, "model", None), "layers", []))


def read_dense(gguf_path):
    """Every factorable tensor of a dense granitemoe GGUF as float32 arrays: 2D attention linears and 3D expert stacks."""
    import gguf

    from convert_gguf import _dequantize

    out = {}
    for t in gguf.GGUFReader(gguf_path).tensors:
        shape = tuple(int(x) for x in reversed(t.shape))
        if (gm.LINEAR_RE.match(t.name) and len(shape) == 2) or (gm.is_expert_name(t.name) and len(shape) == 3):
            out[t.name] = _dequantize(t).reshape(shape)
    return out


def _check_same(name, hf_w, gguf_w):
    a = hf_w.detach().float().cpu().numpy()
    if a.shape != gguf_w.shape:
        raise ValueError(f"{name}: GGUF shape {gguf_w.shape} does not match HF {a.shape}")
    err = float(np.abs(a - gguf_w).max())
    if err > 5e-3 * max(float(np.abs(a).max()), 1e-12):  # F16 rounding of a bf16 / f32 checkpoint is far below this
        raise ValueError(f"{name}: GGUF values do not match the HF checkpoint (max abs diff {err:.3g}); "
                         "was the GGUF converted from this model? (gate and up swapped?)")


def _check_attention(model, linears):
    """The un-permuted GGUF q / k / v / o must be the HF weights (up to F16 rounding): refuses a GGUF that was not converted
    from this model with the Llama-style permutation (and a transformers version that stores them differently)."""
    for il, layer in enumerate(model.model.layers):
        a = layer.self_attn
        for hf, g in ((a.q_proj, "attn_q"), (a.k_proj, "attn_k"), (a.v_proj, "attn_v"), (a.o_proj, "attn_output")):
            name = f"blk.{il}.{g}.weight"
            _check_same(name, hf.weight, linears[name])


def littlebitify_moe(model, dense, bpw, residual=True, log=print):
    """qat.littlebitify for a GraniteMoe model: attention (and any dense MLP) linears get LBLinear, every expert stack gets an
    LBExpertStack with per-expert factors. `dense`: ggml name -> float32 array (read_dense). Returns {ggml name: module}."""
    linears = {}
    for k, v in dense.items():
        if v.ndim != 2:
            continue
        nh = qk_heads(model, k)
        linears[k] = llama_unpermute(v, nh) if nh else v   # the GGUF holds q / k rows permuted; the HF student does not
    _check_attention(model, linears)   # before the HF linears are replaced
    table = qat.littlebitify(model, linears, bpw, residual=residual, log=log)
    for k, mod in list(table.items()):
        nh = qk_heads(model, k)
        if nh:
            mod.__class__ = LBQkLinear
            mod.n_head = nh
    stacks = {k: v for k, v in dense.items() if v.ndim == 3}
    used = set()
    for il, layer in enumerate(model.model.layers):
        moe = getattr(layer, "block_sparse_moe", None)
        if moe is None:
            continue
        w_in, w_out = moe.input_linear.weight, moe.output_linear.weight
        ffn = w_in.shape[1] // 2
        hf = {"gate": w_in[:, :ffn], "up": w_in[:, ffn:], "down": w_out}
        built = {}
        for kind, w_hf in hf.items():
            name = f"blk.{il}.ffn_{kind}_exps.weight"
            if name not in stacks:
                raise ValueError(f"{name} is missing from the dense GGUF")
            _check_same(name, w_hf, stacks[name])
            n_e, d_out, d_in = stacks[name].shape
            r = gm.expert_rank(bpw, d_out, d_in, residual)
            t0 = time.time()
            f = gm.factorize_experts(stacks[name], r, residual=residual, latent=True)
            built[kind] = table[name] = LBExpertStack.from_stacked(f)
            used.add(name)
            log(f"{name}: {n_e} experts x {d_out}x{d_in} rank {r} ({time.time() - t0:.1f}s)")
        moe.input_linear = LBGateUp(built["gate"], built["up"])
        moe.output_linear = built["down"]
    if used != set(stacks):
        raise ValueError(f"{len(set(stacks) - used)} dense expert stacks not matched to HF modules, e.g. {sorted(set(stacks) - used)[:3]}")
    return table


def wrap_qk(model, table):
    """Give the attn_q / attn_k modules of a table loaded from a checkpoint their export permutation (see LBQkLinear)."""
    for name, mod in table.items():
        nh = qk_heads(model, name)
        if nh and not isinstance(mod, LBQkLinear):
            mod.__class__ = LBQkLinear
            mod.n_head = nh


def wrap_qk_from_gguf(table, gguf_path):
    """Export side (no HF model at hand): the head counts come from the dense GGUF's metadata."""
    import gguf

    r = gguf.GGUFReader(gguf_path)
    arch = r.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    n_head = int(r.get_field(f"{arch}.attention.head_count").contents())
    n_kv = int(r.get_field(f"{arch}.attention.head_count_kv").contents())
    for name, mod in table.items():
        nh = n_head if ".attn_q." in name else n_kv if ".attn_k." in name else 0
        if nh and not isinstance(mod, LBQkLinear):
            mod.__class__ = LBQkLinear
            mod.n_head = nh


def install_experts(model, table):
    """qat.install_table hook: put the stacks of `table` in place of the HF expert modules of `model`."""
    if has_experts(model):
        wrap_qk(model, table)
    for il, layer in enumerate(model.model.layers):
        moe = getattr(layer, "block_sparse_moe", None)
        g, u, d = (f"blk.{il}.ffn_{k}_exps.weight" for k in ("gate", "up", "down"))
        if moe is None or g not in table:
            continue
        moe.input_linear = LBGateUp(table[g], table[u])
        moe.output_linear = table[d]
