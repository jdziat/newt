#!/usr/bin/env python3
"""Training memory model of LittleBit QAT per optimizer (docs/littlebit/qat.md, section "Optimizers").

    python3 scripts/littlebit/memory_model.py                 # the table of the doc
    python3 scripts/littlebit/memory_model.py --fit-peak-mib 61000 --fit-optimizer adamw   # calibrate

Terms (bytes), for a Llama / Qwen3 style decoder with LittleBit factors (primary + residual path):

  latents    4 B x trainable parameters (F32 U, V, h, g, l)
  grads      4 B x trainable parameters (0 plus the largest tensor with --fused-update)
  opt state  qat_opt.predict_state_bytes per tensor (what the tests check against real optimizers)
  frozen     bf16 embedding (+ untied head) and norms of the student
  teacher    bf16 dense model (0 on the GPU with --teacher-offload: one layer at a time is resident)
  signs      the forward materialises sign(U), sign(V) in F32 and a bf16 copy for the matmul, and
             autograd keeps both for backward: 6 B x latent U, V elements, for all layers unless
             gradient checkpointing keeps only one layer alive (the `--grad-ckpt` option)
  acts       per-token tensors; two parts: the decoder (boundary activations, plus one layer of
             internals with checkpointing, all layers without) and the logits path of the KL loss
             (student + teacher logits, F32 log-softmax of both, and their gradients: LOGIT_BYTES per
             token and vocabulary entry). The coefficients are rounded estimates and are calibrated
             against one measured peak (`--fit-peak-mib`); see the doc for the measured check.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import littlebit as lb  # noqa: E402
import qat_opt as qo  # noqa: E402

GB = 1e9
GIB = 2**30

SHAPES = {
    # name: (layers, hidden, intermediate, heads, kv_heads, head_dim, vocab, tied)
    "Qwen3-0.6B": (28, 1024, 3072, 16, 8, 128, 151936, True),
    "Qwen3-8B": (36, 4096, 12288, 32, 8, 128, 151936, False),
    "Llama-3-70B-class": (80, 8192, 28672, 64, 8, 128, 128256, False),
}

LOGIT_BYTES = 28.0  # per token and vocabulary entry (see the module doc); calibrated, see the doc
DECODER_ACT_BYTES = 40  # bf16 tensors of one decoder layer per token and hidden unit (with the MLP intermediate counted as 3x)
# Measured on Qwen3-0.6B (RTX PRO 6000, no checkpointing, batch 4 x 2048): the first-principles activation
# terms undercount by 30.7 GiB, equal for every optimizer (spread 40 MiB). That is 3.84 MiB per token, or
# 3.95e6 B x tokens for this 28-layer model. Used only when grad_ckpt is False, scaled by layer count.
UNCOUNTED_ACT_BYTES_PER_TOKEN_PER_LAYER = 3.84 * 2**20 / 28


def linears(shape):
    L, h, inter, nh, nkv, hd, V, tied = shape
    per_layer = [(nh * hd, h), (nkv * hd, h), (nkv * hd, h), (h, nh * hd), (inter, h), (inter, h), (h, inter)]
    return L, per_layer


def factor_shapes(d_out, d_in, bpw, residual=True):
    """Shapes of the trainable tensors of one LittleBit linear."""
    r = lb.rank_for_bpw(bpw, d_out, d_in, residual=residual)
    one = [(d_out, r), (d_in, r), (d_out,), (d_in,), (r,)]
    return one * (2 if residual else 1)


def model_terms(shape, bpw, rule, batch, seq, fused=False, grad_ckpt=True, teacher_offload=False,
                residual=True):
    L, h, inter, nh, nkv, hd, V, tied = shape
    _, per_layer = linears(shape)
    shapes = [s for do, di in per_layer for s in factor_shapes(do, di, bpw, residual)] * L
    mats = [s for s in shapes if len(s) >= 2]
    vecs = [s for s in shapes if len(s) == 1]
    n_lat = sum(a * b for a, b in mats)
    n_vec = sum(s[0] for s in vecs)
    n_train = n_lat + n_vec
    dense_lin = L * sum(do * di for do, di in per_layer)
    norms = L * 2 * h + h + L * 2 * hd
    emb = V * h
    frozen = 2 * (emb * (1 if tied else 2) + norms)
    teacher = 0 if teacher_offload else 2 * (dense_lin + emb * (1 if tied else 2) + norms)
    state = sum(qo.predict_state_bytes(rule, s) for s in mats) + sum(qo.predict_state_bytes("adamw", s) for s in vecs)
    grads = 4 * max(a * b for a, b in mats) if fused else 4 * n_train
    tokens = batch * seq
    # sign(U), sign(V) F32 + bf16 copy, kept for backward; with checkpointing one layer at a time
    sign_total = 6 * n_lat
    signs = sign_total // L if grad_ckpt else sign_total
    boundary = tokens * h * 2 * L
    layer_internals = tokens * h * DECODER_ACT_BYTES
    dec = boundary + layer_internals if grad_ckpt else layer_internals * L
    logits = LOGIT_BYTES * tokens * V
    if not grad_ckpt:
        dec += UNCOUNTED_ACT_BYTES_PER_TOKEN_PER_LAYER * tokens * L * (h / 1024)
    return {
        "trainable_params": n_train, "latent_params": n_lat, "dense_linear_params": dense_lin,
        "latents": 4 * n_train, "grads": grads, "opt_state": state, "frozen": frozen, "teacher": teacher,
        "signs": signs, "acts": dec + logits, "logits": logits,
    }


def total(t):
    return sum(t[k] for k in ("latents", "grads", "opt_state", "frozen", "teacher", "signs", "acts"))


CONFIGS = [
    ("adamw", False),
    ("adamw8bit", False),
    ("lion", False),
    ("adafactor", False),
    ("adamw8bit", True),
    ("lion", True),
    ("adafactor", True),
]


def scaled(shape, factor):
    """The same architecture with every width scaled so that the parameter count grows ~factor."""
    L, h, inter, nh, nkv, hd, V, tied = shape
    k = factor ** 0.5
    return (L, int(h * k) // 128 * 128, int(inter * k) // 128 * 128, int(nh * k), nkv, hd, V, tied)


def largest_fitting(base, bpw, rule, fused, budget, batch, seq, grad_ckpt, teacher_offload):
    """Largest dense parameter count (billions) of the `base` architecture family (depth scaled
    with width: layers x factor^0.5-ish) that fits in `budget` bytes."""
    lo, hi = 0.05, 400.0
    best = None
    for _ in range(40):
        mid = (lo + hi) / 2
        L, h, inter, nh, nkv, hd, V, tied = base
        f = mid * 1e9 / (L * sum(do * di for do, di in linears(base)[1]) + V * h)
        k = f ** (1 / 3)
        shape = (max(1, round(L * k)), max(128, round(h * k) // 128 * 128), max(128, round(inter * k) // 128 * 128),
                 max(1, round(nh * k)), nkv, hd, V, tied)
        t = model_terms(shape, bpw, rule, batch, seq, fused, grad_ckpt, teacher_offload)
        if total(t) <= budget:
            lo, best = mid, (shape, t)
        else:
            hi = mid
    dense = best[1]["dense_linear_params"] + 2 * best[0][6] * best[0][1] * (1 if best[0][7] else 2) / 2
    return best[0], best[1], dense / 1e9


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--seq", type=int, default=2048)
    ap.add_argument("--no-grad-ckpt", action="store_true")
    ap.add_argument("--teacher-offload", action="store_true")
    ap.add_argument("--budget-gib", type=float, default=96.0)
    ap.add_argument("--fit-peak-mib", type=float, help="measured peak of --fit-optimizer on Qwen3-0.6B: print the implied residual")
    ap.add_argument("--fit-optimizer", default="adamw")
    args = ap.parse_args()
    gc = not args.no_grad_ckpt
    if args.fit_peak_mib:
        t = model_terms(SHAPES["Qwen3-0.6B"], 1.0, args.fit_optimizer, args.batch, args.seq, grad_ckpt=gc)
        print(f"modelled {total(t) / 2**20:.0f} MiB, measured {args.fit_peak_mib:.0f} MiB, "
              f"residual {args.fit_peak_mib - total(t) / 2**20:+.0f} MiB")
        return
    for name, shape in SHAPES.items():
        for bpw in (1.0, 0.55):
            print(f"\n{name}, {bpw} bpw, batch {args.batch} x {args.seq}, grad-ckpt {gc}, teacher "
                  f"{'offloaded' if args.teacher_offload else 'on GPU (bf16)'}")
            print(f"{'optimizer':<22}{'train M':>9}{'latent':>8}{'grads':>8}{'state':>8}{'teach':>8}{'frozen':>8}{'signs':>7}"
                  f"{'acts':>8}{'total GB':>10}")
            for rule, fused in CONFIGS:
                t = model_terms(shape, bpw, rule, args.batch, args.seq, fused, gc, args.teacher_offload)
                print(f"{rule + (' +fused' if fused else ''):<22}{t['trainable_params'] / 1e6:>9.0f}"
                      + "".join(f"{t[k] / GB:>8.1f}" for k in ("latents", "grads", "opt_state", "teacher", "frozen"))
                      + f"{t['signs'] / GB:>7.1f}{t['acts'] / GB:>8.1f}{total(t) / GB:>10.1f}")
    print(f"\nLargest model of the Qwen3-8B family fitting {args.budget_gib:.0f} GiB (bpw 1.0, batch {args.batch} x {args.seq}):")
    for off in (False, True):
        print(f"  teacher {'offloaded' if off else 'on GPU'}")
        for rule, fused in CONFIGS:
            shape, t, dense_b = largest_fitting(SHAPES["Qwen3-8B"], 1.0, rule, fused, args.budget_gib * GIB, args.batch,
                                                args.seq, gc, off)
            print(f"    {rule + (' +fused' if fused else ''):<22}{dense_b:>6.1f} B dense linears+embedding ({total(t) / GB:.0f} GB, "
                  f"{t['trainable_params'] / 1e9:.2f} B trainable)")


def moe_stage_memory(
    *,
    n_moe_layers: int,
    n_experts: int,
    hidden_size: int,
    moe_intermediate: int,
    bpw: float,
    ep_world: int = 8,
    residual: bool = True,
    align: int = 8,
    optimizer: str = "adamw8bit",
    latent_dtype_bytes: int = 2,
    active_layers: int = 1,
    non_expert_bytes: int = 19 * GIB,
    act_gib_per_rank: float = 12.0,
) -> dict:
    """Analytic per-rank HBM projector for decoupled 2-stage MoE LittleBit QAT (Stage 1 single-layer EP,
    Stage 2 Tier 2A packed-sign scales, and Stage 2 Tier 2B sliding-window latents).

    Ported from glm-5.3-flash-little-bit/scripts/glm5_scale_model.py and extended with 4-bit/8-bit/offload
    optimizer state and packed-sign layers.
    """
    r_gu = lb.rank_for_bpw(bpw, 2 * moe_intermediate, hidden_size, residual=residual, align=align)
    r_dn = lb.rank_for_bpw(bpw, hidden_size, moe_intermediate, residual=residual, align=align)
    paths = 2 if residual else 1

    def _layer_counts():
        lat_per_exp = paths * (
            (2 * moe_intermediate + hidden_size) * r_gu
            + (hidden_size + moe_intermediate) * r_dn
        )
        scl_per_exp = paths * (
            (2 * moe_intermediate + hidden_size + r_gu)
            + (hidden_size + moe_intermediate + r_dn)
        )
        packed_bits = paths * (
            8 * ((r_gu + 7) // 8) * (2 * moe_intermediate + hidden_size) + 16 * (2 * moe_intermediate + hidden_size + r_gu)
            + 8 * ((r_dn + 7) // 8) * (hidden_size + moe_intermediate) + 16 * (hidden_size + moe_intermediate + r_dn)
        )
        return n_experts * lat_per_exp, n_experts * scl_per_exp, n_experts * packed_bits / 8.0

    lat_l, scl_l, packed_l = _layer_counts()
    opt_b = {"adamw": 8.0, "adamw_bf16": 4.0, "adamw8bit": 2.06, "adamw4bit": 1.06,
             "resqadam": 2.13, "offload_master": 0.0}.get(optimizer, 8.0)

    e_per_rank = max(1, ep_world)
    active = min(max(0, active_layers), n_moe_layers)
    inactive = n_moe_layers - active

    # Active layers hold trainable latents + grads + opt state; inactive layers hold packed 1-bit signs + f16/f32 scales
    act_lat_per_rank = (active * lat_l) / e_per_rank
    act_scl_per_rank = (n_moe_layers * scl_l) / e_per_rank  # Tier 2A trains all layers' scales
    lat_bytes = act_lat_per_rank * latent_dtype_bytes
    grad_bytes = act_lat_per_rank * 4.0 + act_scl_per_rank * 4.0
    opt_bytes = act_lat_per_rank * opt_b + act_scl_per_rank * 8.0
    packed_bytes = (inactive * packed_l) / e_per_rank
    total_bytes = non_expert_bytes + lat_bytes + grad_bytes + opt_bytes + packed_bytes + act_gib_per_rank * GIB

    return {
        "r_gate_up": r_gu,
        "r_down": r_dn,
        "ep_world": e_per_rank,
        "active_layers": active,
        "inactive_packed_layers": inactive,
        "packed_all_experts_gib": (n_moe_layers * packed_l) / GIB,
        "per_rank_gib": total_bytes / GIB,
        "breakdown_gib": {
            "non_expert": non_expert_bytes / GIB,
            "active_latents": lat_bytes / GIB,
            "grads": grad_bytes / GIB,
            "opt_state": opt_bytes / GIB,
            "packed_inactive": packed_bytes / GIB,
            "activations": act_gib_per_rank,
        },
    }


if __name__ == "__main__":
    main()
