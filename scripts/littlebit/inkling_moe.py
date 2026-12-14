#!/usr/bin/env python3
"""Inkling-2-Mini (`inkling2_loop`) GGUF repacker for Llama v3 MoE artifacts.

Repacks a dense/BF16/F16 `inkling2_loop` GGUF together with a trained Stage-1 or Stage-2 safetensors
artifact (Tequila `TQ1_58` and/or `LittleBit` + Top-K Super-Experts + SpQR CSR + KBVQ `*.lb.bias`),
plus optional FP32-merged Healing LoRA (`--healed-fp32`), retuned routers (`--routers`), and
retuned 3-pass loop/residual gates (`--loop-gates`), into a single native Llama `.gguf`.

Usage:
  python3 scripts/littlebit/inkling_moe.py repack \\
      --in inkling2-mini-bf16.gguf \\
      --artifact stage2_artifact.safetensors \\
      --out inkling2-mini-v3-tq158.gguf \\
      [--routers stage2_artifact.routers.safetensors] \\
      [--healed-fp32 stage2_artifact.healed_fp32.safetensors] \\
      [--loop-gates stage2_artifact.loop_gates.safetensors]
"""
from __future__ import annotations

import argparse
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

_LB_DIR = str(Path(__file__).resolve().parent)
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)
_GGUF_PY = str(Path(__file__).resolve().parents[2] / "gguf-py")
if _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

import gguf  # noqa: E402
from qwen4_moe import (  # noqa: E402
    EXPERT_RE,
    LB_EXPERT_RE,
    _artifact_layer_stacks,
    _artifact_router_tensors,
    _copy_non_lb_kv,
    _has_kv,
    _split_gate_up,
    _write_lb_stack,
)

# Maps canonical HF module names from Healing LoRA / loop-gate / router exports to GGUF tensor names
_HF_LAYER_RE = re.compile(r"^(?:model\.(?:language_model\.)?)?layers\.(\d+)\.(.+)$")

_HEALED_SUFFIX_MAP = {
    "self_attn.q_proj.linear.weight": "attn_q.weight",
    "self_attn.k_proj.linear.weight": "attn_k.weight",
    "self_attn.v_proj.linear.weight": "attn_v.weight",
    "self_attn.o_proj.linear.weight": "attn_output.weight",
    "self_attn.o_proj.gate_proj.weight": "attn_gate.weight",
    "mlp.gate.weight": "ffn_gate_inp.weight",
    "mlp.gate.e_score_correction_bias": "exp_probs_b.bias",
    "attention_input.query": "attn_res_q.weight",
    "mlp_input.query": "mlp_res_q.weight",
    "q_message_gate.down_proj.weight": "loop_q_down.weight",
    "q_message_gate.forget_gate_proj.weight": "loop_q_fg.weight",
    "q_message_gate.message_gate_proj.weight": "loop_q_mg.weight",
    "k_message_gate.down_proj.weight": "loop_k_down.weight",
    "k_message_gate.forget_gate_proj.weight": "loop_k_fg.weight",
    "k_message_gate.message_gate_proj.weight": "loop_k_mg.weight",
    "v_message_gate.down_proj.weight": "loop_v_down.weight",
    "v_message_gate.forget_gate_proj.weight": "loop_v_fg.weight",
    "v_message_gate.message_gate_proj.weight": "loop_v_mg.weight",
    "mlp_message_gate.down_proj.weight": "loop_mlp_down.weight",
    "mlp_message_gate.forget_gate_proj.weight": "loop_mlp_fg.weight",
    "mlp_message_gate.message_gate_proj.weight": "loop_mlp_mg.weight",
    "loop_cldc.scale": "loop_cldc_s.weight",
    "loop_cldc.s": "loop_cldc_s.weight",
    "loop_cldc.bias": "loop_cldc_b.bias",
    "loop_cldc.b": "loop_cldc_b.bias",
    "loop_lora.A": "loop_lora_a.weight",
    "loop_lora.a": "loop_lora_a.weight",
    "loop_lora.B": "loop_lora_b.weight",
    "loop_lora.b": "loop_lora_b.weight",
}

_TOP_LEVEL_MAP = {
    "model.final_input.query": "attn_res_final_q.weight",
    "model.language_model.final_input.query": "attn_res_final_q.weight",
    "model.message_input.query": "loop_msg_q.weight",
    "model.language_model.message_input.query": "loop_msg_q.weight",
}


def hf_name_to_gguf(name: str) -> str | None:
    """Translate an Inkling-2-Loop HF parameter name into its GGUF tensor name."""
    if name in _TOP_LEVEL_MAP:
        return _TOP_LEVEL_MAP[name]
    if name.startswith("blk."):
        return name
    m = _HF_LAYER_RE.match(name)
    if not m:
        return None
    bid, rest = m.group(1), m.group(2)
    mapped = _HEALED_SUFFIX_MAP.get(rest)
    if mapped is None:
        return None
    return f"blk.{bid}.{mapped}"


def _load_override_safetensors(paths: list[str]) -> dict[str, np.ndarray]:
    """Load optional FP32/BF16 override tensors (Healing LoRA, loop gates, routers) keyed by GGUF tensor name."""
    from safetensors import safe_open

    overrides: dict[str, np.ndarray] = {}
    for p in paths:
        if not p:
            continue
        with safe_open(p, framework="pt", device="cpu") as sf:
            for k in sf.keys():
                gg_name = hf_name_to_gguf(k)
                if gg_name is None:
                    continue
                overrides[gg_name] = sf.get_tensor(k).float().numpy()
    return overrides


def _orient_cldc_adapter_tensor(
    gg_name: str,
    arr: np.ndarray,
    n_embd: int | None,
    n_passes: int | None,
) -> np.ndarray:
    """Ensure CLDC / loop-LoRA tensors have exact numpy orientation matching GGML reversed shapes:
      - `loop_cldc_s.weight` / `loop_cldc_b.bias`: numpy `[n_passes, n_embd]` -> GGML `[n_embd, n_passes]`
      - `loop_lora_a.weight`: numpy `[n_passes, rank, n_embd]` -> GGML `[n_embd, rank, n_passes]`
      - `loop_lora_b.weight`: numpy `[n_passes, n_embd, rank]` -> GGML `[rank, n_embd, n_passes]`
    """
    if gg_name.endswith(".loop_cldc_s.weight") or gg_name.endswith(".loop_cldc_b.bias") or gg_name.endswith(".loop_cldc_b.weight"):
        if arr.ndim == 2 and n_embd is not None and n_passes is not None and n_embd != n_passes:
            if arr.shape == (n_embd, n_passes):
                arr = np.transpose(arr, (1, 0))
    elif gg_name.endswith(".loop_lora_a.weight"):
        if arr.ndim == 3 and n_embd is not None and n_passes is not None:
            s0, s1, s2 = arr.shape
            if s0 == n_passes and s2 == n_embd:
                pass
            elif s0 == n_passes and s1 == n_embd:
                arr = np.transpose(arr, (0, 2, 1))
            elif s2 == n_passes and s0 == n_embd:
                arr = np.transpose(arr, (2, 1, 0))
            elif s2 == n_passes and s1 == n_embd:
                arr = np.transpose(arr, (2, 0, 1))
    elif gg_name.endswith(".loop_lora_b.weight"):
        if arr.ndim == 3 and n_embd is not None and n_passes is not None:
            s0, s1, s2 = arr.shape
            if s0 == n_passes and s1 == n_embd:
                pass
            elif s0 == n_passes and s2 == n_embd:
                arr = np.transpose(arr, (0, 2, 1))
            elif s2 == n_passes and s1 == n_embd:
                arr = np.transpose(arr, (2, 1, 0))
            elif s2 == n_passes and s0 == n_embd:
                arr = np.transpose(arr, (2, 0, 1))
    return np.ascontiguousarray(arr)


def _load_cldc_adapters(
    path: str,
    n_embd: int | None = None,
    n_passes: int | None = None,
) -> dict[str, np.ndarray]:
    """Load optional per-pass CLDC scaling/bias and loop-specific tiny LoRA tensors from safetensors."""
    if not path:
        return {}
    from safetensors import safe_open
    import torch

    adapters: dict[str, np.ndarray] = {}
    with safe_open(path, framework="pt", device="cpu") as sf:
        for k in sf.keys():
            gg_name = hf_name_to_gguf(k)
            if gg_name is None:
                continue
            if not any(
                gg_name.endswith(suf)
                for suf in (
                    ".loop_cldc_s.weight",
                    ".loop_cldc_b.bias",
                    ".loop_cldc_b.weight",
                    ".loop_lora_a.weight",
                    ".loop_lora_b.weight",
                )
            ):
                continue
            t = sf.get_tensor(k)
            if t.dtype == torch.float16:
                arr = t.numpy()
            else:
                arr = t.float().numpy()
            adapters[gg_name] = _orient_cldc_adapter_tensor(gg_name, arr, n_embd, n_passes)
    return adapters


def repack(
    in_path: str,
    artifact_path: str,
    out_path: str,
    *,
    routers_path: str = "",
    healed_fp32_path: str = "",
    loop_gates_path: str = "",
    cldc_adapters_path: str = "",
    bitcos: bool = False,
    fold_bias: bool = True,
    log=print,
) -> dict:
    """Repack an `inkling2_loop` base GGUF with Stage-1/2 TQ1_58 / BITCOS / LittleBit experts + overrides."""
    t0 = time.perf_counter()
    reader = gguf.GGUFReader(in_path)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "inkling2_loop":
        raise ValueError(f"{in_path}: arch {arch!r} is not 'inkling2_loop'")

    embd_field = reader.get_field(f"{arch}.embedding_length")
    n_embd = int(embd_field.contents()) if embd_field is not None else None
    passes_field = reader.get_field(f"{arch}.loop_num_passes")
    n_passes = int(passes_field.contents()) if passes_field is not None else None

    stacks = _artifact_layer_stacks(artifact_path)
    overrides = _artifact_router_tensors(artifact_path)
    if routers_path:
        overrides.update(_artifact_router_tensors(routers_path))
        overrides.update(_load_override_safetensors([routers_path]))
    overrides.update(_load_override_safetensors([healed_fp32_path, loop_gates_path]))
    cldc_adapters = _load_cldc_adapters(cldc_adapters_path, n_embd=n_embd, n_passes=n_passes)
    written_names: set[str] = set()

    writer = gguf.GGUFWriter(out_path, arch)
    _copy_non_lb_kv(reader, writer)

    split_cache: dict[int, tuple[dict, dict, int]] = {}
    n_replaced = 0
    n_overridden = 0
    n_copied = 0
    has_tq158 = False
    has_bitcos = False
    has_lb = False
    n_se_total = 0
    n_spqr_stacks = 0
    n_kbvq_stacks = 0
    n_folded_bias_stacks = 0

    for t in reader.tensors:
        # Drop any pre-existing packed expert sub-tensors when repacking from a prior packed GGUF
        if LB_EXPERT_RE.match(t.name):
            continue

        m = EXPERT_RE.match(t.name)
        if m:
            layer_idx = int(m.group(1))
            kind = m.group(2)  # gate | up | down
            if layer_idx in stacks:
                layer_st = stacks[layer_idx]
                shape = tuple(int(x) for x in reversed(t.shape))  # [n_expert, d_out, d_in]
                n_expert = int(shape[0])
                if kind in ("gate", "up") and "gate_up" in layer_st:
                    if layer_idx not in split_cache:
                        split_cache[layer_idx] = _split_gate_up(layer_st["gate_up"])
                    g_pack, u_pack, _ = split_cache[layer_idx]
                    pack = g_pack if kind == "gate" else u_pack
                elif kind in layer_st:
                    pack = layer_st[kind]["paths"]
                else:
                    pack = None

                if pack is not None:
                    w_meta = _write_lb_stack(
                        writer, t.name, pack, n_expert, bitcos=bitcos, fold_bias=fold_bias,
                    )
                    n_replaced += 1
                    has_tq158 = has_tq158 or (w_meta["format"] == "tq158")
                    has_bitcos = has_bitcos or (w_meta["format"] == "bitcos")
                    has_lb = has_lb or (w_meta["format"] == "littlebit")
                    if w_meta.get("bias_folded"):
                        n_folded_bias_stacks += 1
                    if "se" in pack:
                        n_se_total += int(len(pack["se"]["se_ids"]))
                    if "sparse" in pack:
                        n_spqr_stacks += 1
                    if "bias" in pack:
                        n_kbvq_stacks += 1
                    continue

        if t.name in cldc_adapters:
            arr = cldc_adapters[t.name]
            writer.add_tensor(t.name, np.ascontiguousarray(arr))
            written_names.add(t.name)
            n_overridden += 1
            continue

        if t.name in overrides:
            arr = overrides[t.name]
            # Preserve original dtype when base tensor is F16/BF16, keep FP32 for F32 tensors
            if t.tensor_type == gguf.GGMLQuantizationType.F16:
                writer.add_tensor(t.name, np.ascontiguousarray(arr, dtype=np.float16))
            elif t.tensor_type == gguf.GGMLQuantizationType.BF16:
                bf16_data = gguf.quants.quantize(
                    np.ascontiguousarray(arr, dtype=np.float32),
                    gguf.GGMLQuantizationType.BF16,
                )
                writer.add_tensor(t.name, bf16_data, raw_dtype=gguf.GGMLQuantizationType.BF16)
            else:
                writer.add_tensor(t.name, np.ascontiguousarray(arr, dtype=np.float32))
            written_names.add(t.name)
            n_overridden += 1
            continue

        writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
        written_names.add(t.name)
        n_copied += 1

    n_cldc_added = 0
    for name in sorted(cldc_adapters.keys()):
        if name in written_names:
            continue
        writer.add_tensor(name, np.ascontiguousarray(cldc_adapters[name]))
        written_names.add(name)
        n_cldc_added += 1

    if has_tq158 and not _has_kv(writer, "tequila.enabled"):
        writer.add_bool("tequila.enabled", True)
    if has_bitcos and not _has_kv(writer, "bitcos.enabled"):
        writer.add_bool("bitcos.enabled", True)
    if has_lb and not _has_kv(writer, "littlebit.enabled"):
        writer.add_bool("littlebit.enabled", True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    bytes_out = os.path.getsize(out_path)
    elapsed = time.perf_counter() - t0
    stats = {
        "out": str(out_path),
        "bytes_out": bytes_out,
        "gb_out": round(bytes_out / (1024 ** 3), 4),
        "n_replaced_stacks": n_replaced,
        "n_overridden": n_overridden,
        "n_cldc_added": n_cldc_added,
        "n_copied": n_copied,
        "has_tq158": has_tq158,
        "has_bitcos": has_bitcos,
        "has_littlebit": has_lb,
        "n_se_total": n_se_total,
        "n_spqr_stacks": n_spqr_stacks,
        "n_kbvq_stacks": n_kbvq_stacks,
        "n_folded_bias_stacks": n_folded_bias_stacks,
        "elapsed_s": round(elapsed, 2),
    }
    log(
        f"[inkling_moe] Repacked -> {out_path} ({stats['gb_out']:.3f} GiB) in {elapsed:.1f}s: "
        f"replaced={n_replaced} stacks (tq158={has_tq158}, bitcos={has_bitcos}, lb={has_lb}, "
        f"se_total={n_se_total}, spqr={n_spqr_stacks}, kbvq={n_kbvq_stacks}, folded_bias={n_folded_bias_stacks}), "
        f"overridden={n_overridden}, copied={n_copied}"
    )
    return stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("repack", help="Repack base inkling2_loop GGUF with trained Stage-1/2 artifact")
    rp.add_argument("--in", dest="in_path", required=True, help="Base inkling2_loop GGUF")
    rp.add_argument("--artifact", required=True, help="Stage-1 or Stage-2 safetensors artifact")
    rp.add_argument("--out", required=True, help="Output repacked GGUF path")
    rp.add_argument("--routers", default="", help="Optional retuned routers safetensors")
    rp.add_argument("--healed-fp32", default="", help="Optional FP32-merged Healing LoRA safetensors")
    rp.add_argument("--loop-gates", default="", help="Optional retuned loop/residual gate safetensors")
    rp.add_argument("--cldc-adapters", default="", help="Optional per-pass CLDC scale/bias & loop-LoRA safetensors")
    rp.add_argument("--bitcos", action="store_true", help="Re-pack TQ1_58 stacks into native BITCOS (~1.48 bpw) GGUF tensors")
    rp.add_argument("--no-fold-bias", dest="fold_bias", action="store_false", default=True,
                    help="Disable folding KBVQ lb.bias into tq158.bias / bitcos.bias")
    a = ap.parse_args(argv)

    if a.cmd == "repack":
        repack(
            a.in_path,
            a.artifact,
            a.out,
            routers_path=a.routers,
            healed_fp32_path=a.healed_fp32,
            loop_gates_path=a.loop_gates,
            cldc_adapters_path=a.cldc_adapters,
            bitcos=a.bitcos,
            fold_bias=a.fold_bias,
        )


if __name__ == "__main__":
    main()
