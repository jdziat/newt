#!/usr/bin/env python3
"""Native Newt Qwen4-MoE (`qwen4exp`) Hybrid GGUF Repacker & Converter.

Supports full per-layer hybrid precision mixing across routed-expert stacks (`blk.N.ffn_{gate,up,down}_exps.weight`):
  - `LittleBit` (pri + optional res + Sub-MoE K-group shared basis `lb_shared.group_ids` + KBVQ `lb.bias`)
  - `TQ1_58` (Tequila 1.58-bit 5-trit/byte ternary + folded bias)
  - `BITCOS` (`--bitcos`: ~1.48 bpw zero-density bitmap + compacted signs + folded bias)
  - `NestQuant E8` (`nestquant_e8` / `nestquant_e8_q4` ~2.2 bpw or `nestquant_e8_q2` ~1.13 bpw)
  - `Q4_K` (native GGML Q4_K for high-sensitivity cliff layers, left untouched or quantized via `gguf.quants`)

Plus Tier-2 MoE overlays & dense model controls:
  - Automatic `tq158.bias + lb.bias` FP32 folding (saves ~52 MiB VRAM + 105 ops/tok on 35L Qwen4 Model D; `--no-fold-bias` opts out)
  - Super-Expert bypass (`*.se_ids` / `*.se_weights` in `F16` or `Q4_K`)
  - SpQR CSR outlier residuals (`*.lb.sparse_{row_ptr,col_idx,val}`)
  - Trained Stage-2/3 routers (`--routers`), RCO expert pruning mask (`--rco-mask`)
  - FP32-merged Healing LoRA overrides (`--healed-fp32`) with bit-exact Qwen4 GDN V-head reordering and cosine guard
  - Dense 2D weight quantization (`--dense-quant keep|q8_0|q6_k|q4_k`) keeping embeddings, PLE, norms, biases, routers,
    and `ssm_*` recurrent scalars safe (`output.weight` stays >= `q6_k`).

Usage:
  qwen4_moe.py convert --in Qwen4-35B-A3B-f16.gguf --out Qwen4-lb.gguf --bpw 2.0 [--dense-out recon.gguf]
  qwen4_moe.py repack  --teacher qwen4-donor.gguf --artifact art.safetensors --out qwen4-hybrid.gguf [--bitcos]
  qwen4_moe.py budget  --d-out 512 --d-in 2048 --experts 256 --bpw 2.0
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

_LB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)
_GGUF_PY = str(Path(__file__).resolve().parents[2] / "gguf-py")
if os.path.isdir(_GGUF_PY) and _GGUF_PY not in sys.path:
    sys.path.insert(0, _GGUF_PY)

import glm53_moe as common  # noqa: E402
import granite_moe as gm  # noqa: E402
import littlebit as lb  # noqa: E402

# Routed-expert stacks only. The shared expert is `ffn_*_shexp`, the router is `ffn_gate_inp`; neither matches.
EXPERT_RE = common.EXPERT_RE
LB_EXPERT_RE = re.compile(
    r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\."
    r"(lb(_res|_shared)?\..+|se_(ids|weights)|tq158\..+|bitcos\..+|e8\..+|flute\..+|qtip\..+|svdq\..+)$"
)
ROUTER_RE = re.compile(r"^blk\.(\d+)\.(ffn_gate_inp\.weight|exp_probs_b\.bias)$")

# Sensitive Qwen4 non-expert tensors that must never be re-quantized by --dense-quant / --dense-type
# (embeddings, PLE table, norms, biases, routers, shared-expert gate, QSA/indexer, HC mixers, and ssm_* recurrent scalars).
_KEEP_DENSE_RE = re.compile(
    r"(\.bias$|norm|token_embd|per_layer_token_embd|ffn_gate_inp|exp_probs|shexp_gate|qsa_|indexer|"
    r"(^|\.)(output_)?hc_|ssm_(a|dt|conv1d|norm|d|state|beta|alpha)(\.|$))"
)
# Large Hyper-Connection bottleneck projections eligible for --hc-quant q8_0 (tiny [8192, 4] *_inject stays BF16).
_HC_QUANT_RE = re.compile(r"^(?:blk\.\d+\.hc_(?:attn|ffn)|output_hc)_(?:down|up)\.weight$")

# HF Healing LoRA full module names -> GGUF qwen4exp tensor leaf names
_HF_TO_GGUF_LEAF = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "linear_attn.in_proj_qkv": "attn_qkv",
    "linear_attn.in_proj_z": "attn_gate",
    "linear_attn.in_proj_a": "ssm_alpha",
    "linear_attn.in_proj_b": "ssm_beta",
    "linear_attn.out_proj": "ssm_out",
    "mlp.shared_expert.gate_proj": "ffn_gate_shexp",
    "mlp.shared_expert.up_proj": "ffn_up_shexp",
    "mlp.shared_expert.down_proj": "ffn_down_shexp",
}


def is_expert_name(name: str) -> bool:
    return EXPERT_RE.match(name) is not None


def hf_healed_key_to_gguf(hf_key: str) -> str | None:
    """Translate a Qwen4 HF Healing LoRA weight key (or direct `blk.*` key) into its GGUF tensor name."""
    if hf_key.startswith("blk.") and hf_key.endswith(".weight"):
        return hf_key
    m = re.search(r"(?:^|\.)layers\.(\d+)\.(.+)\.weight$", hf_key)
    if not m:
        return None
    layer, suffix = int(m.group(1)), m.group(2)
    gguf_leaf = _HF_TO_GGUF_LEAF.get(suffix)
    if gguf_leaf is None:
        return None
    return f"blk.{layer}.{gguf_leaf}.weight"


def _reorder_v_heads_np(
    arr: np.ndarray,
    axis: int,
    num_k_heads: int,
    num_v_per_k: int,
    head_dim: int,
) -> np.ndarray:
    """Bit-exact NumPy port of Newt `convert_hf_to_gguf._LinearAttentionVReorderBase._reorder_v_heads`."""
    shape = list(arr.shape)
    if axis < 0:
        axis += len(shape)
    new_shape = shape[:axis] + [num_k_heads, num_v_per_k, head_dim] + shape[axis + 1 :]
    t = arr.reshape(new_shape)
    perm = list(range(len(new_shape)))
    perm[axis], perm[axis + 1] = perm[axis + 1], perm[axis]
    return np.ascontiguousarray(np.transpose(t, perm).reshape(shape))


def _transform_healed_for_gguf(gguf_name: str, w: np.ndarray, ssm_cfg: dict[str, int]) -> np.ndarray:
    """Apply qwen4exp GGUF linear-attention V-head reordering (grouped -> tiled) to healed HF weights."""
    nk = ssm_cfg.get("num_k_heads", 0)
    nv = ssm_cfg.get("num_v_heads", 0)
    if not (nk > 0 and nv > 0 and nk != nv):
        return w
    hk = ssm_cfg["head_k_dim"]
    hv = ssm_cfg["head_v_dim"]
    v_per_k = nv // nk
    if gguf_name.endswith(".attn_qkv.weight"):
        qk_dim = 2 * nk * hk
        qk = w[:qk_dim]
        v = _reorder_v_heads_np(w[qk_dim:], 0, nk, v_per_k, hv)
        return np.ascontiguousarray(np.concatenate([qk, v], axis=0))
    if gguf_name.endswith(".attn_gate.weight"):
        return _reorder_v_heads_np(w, 0, nk, v_per_k, hv)
    if gguf_name.endswith(".ssm_alpha.weight") or gguf_name.endswith(".ssm_beta.weight"):
        return _reorder_v_heads_np(w, 0, nk, v_per_k, 1)
    if gguf_name.endswith(".ssm_out.weight"):
        return _reorder_v_heads_np(w, 1, nk, v_per_k, hv)
    return w


def _should_requant_dense(name: str, tensor: Any, qtype: Any) -> bool:
    if qtype is None or len(tensor.shape) != 2:
        return False
    if _KEEP_DENSE_RE.search(name):
        return False
    return int(tensor.shape[0]) % 32 == 0


def _quantize_dense_2d(name: str, w_f32: np.ndarray, mode: str):
    """Quantize a 2D dense weight array to `q8_0`, `q6_k`, `q5_k`, or `q4_k` (keeping `output.weight` >= `q6_k`)."""
    import gguf

    w_c = np.ascontiguousarray(w_f32, dtype=np.float32)
    d_in = int(w_c.shape[-1])
    eff_mode = mode.lower()
    if eff_mode in ("q4_k", "q5_k") and name == "output.weight":
        eff_mode = "q6_k"
    if eff_mode in ("q4_k", "q5_k", "q6_k") and d_in % 256 != 0:
        eff_mode = "q8_0"
    qtype = common._ggml_qtype(eff_mode)
    return gguf.quants.quantize(w_c, qtype), qtype


def _should_requant_hc(name: str, tensor: Any, hc_mode: str | None) -> bool:
    if not hc_mode or hc_mode == "keep" or len(tensor.shape) != 2:
        return False
    if not _HC_QUANT_RE.match(name):
        return False
    return int(tensor.shape[0]) % 32 == 0


def _has_kv(writer: Any, key: str) -> bool:
    kv_list = getattr(writer, "kv_data", None)
    return isinstance(kv_list, list) and any(key in kd for kd in kv_list)


def convert(in_path, out_path, bpw, residual=True, dense_out=None, align=8, init_device="auto", log=print):
    """Dense qwen4exp GGUF -> LittleBit GGUF: routed-expert stacks factored per expert, everything else copied verbatim."""
    import gguf

    from convert_gguf import _copy_kv, _dequantize

    reader = gguf.GGUFReader(in_path)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "qwen4exp":
        raise ValueError(f"{in_path}: arch {arch!r} is not qwen4exp")
    writer = gguf.GGUFWriter(out_path, arch)
    dense_writer = gguf.GGUFWriter(dense_out, arch) if dense_out else None
    for w in (writer, dense_writer):
        if w is not None:
            _copy_kv(reader, w)
    writer.add_float32("littlebit.bpw", float(bpw))
    writer.add_bool("littlebit.residual", bool(residual))

    stats = {"n_stacks": 0, "n_copied": 0, "rel_err": {}, "bytes_in": 0}
    t0 = time.time()
    for t in reader.tensors:
        stats["bytes_in"] += int(t.n_bytes)
        shape = tuple(int(x) for x in reversed(t.shape))  # numpy order [(E,) d_out, d_in]
        if not (is_expert_name(t.name) and len(shape) == 3):
            writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            if dense_writer is not None:
                dense_writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            stats["n_copied"] += 1
            continue
        w = _dequantize(t).reshape(shape)
        n_e, d_out, d_in = shape
        rank = lb.rank_for_bpw(bpw, d_out, d_in, residual=residual, align=align)
        f = gm.factorize_experts(w, rank, residual=residual, device=init_device)
        gm.add_expert_stack_to_writer(writer, t.name, f, n_e, d_out, d_in)
        recon = gm.dense_from_stack(f, residual=residual)
        wf = w.reshape(-1, d_out, d_in).astype(np.float64)
        rf = recon.reshape(-1, d_out, d_in).astype(np.float64)
        err = float(np.mean(np.linalg.norm((wf - rf).reshape(n_e, -1), axis=1) /
                            np.maximum(np.linalg.norm(wf.reshape(n_e, -1), axis=1), 1e-30)))
        stats["rel_err"][t.name] = err
        stats["n_stacks"] += 1
        if dense_writer is not None:
            dense_writer.add_tensor(t.name, recon.astype(np.float32))
        log(f"{t.name}: {'x'.join(map(str, shape))} rank {f['l'].shape[1]} mean rel err {err:.3f} ({time.time() - t0:.0f}s)")

    for w in (writer, dense_writer):
        if w is None:
            continue
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()
    stats["bytes_out"] = os.path.getsize(out_path)
    return stats


def _artifact_layer_stacks(path: str) -> dict[int, dict[str, dict[str, Any]]]:
    """Read trained packed factors (LittleBit, TQ1_58, or BITCOS) from safetensors."""
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        md = f.metadata() or {}
        stacks = json.loads(md["stacks"])
        tq_d_in_map = json.loads(md["tequila_d_in"]) if "tequila_d_in" in md else {}
        bc_d_in_map = json.loads(md["bitcos_d_in"]) if "bitcos_d_in" in md else {}
        all_keys = set(f.keys())
        out: dict[int, dict[str, dict[str, Any]]] = {}
        for name, info in stacks.items():
            m = re.search(r"(?:^|\.)(?:layers|blocks)\.(\d+)\.(?:mlp|ffn)\.experts\.(gate_up|gate|up|down)$", name)
            if not m:
                raise ValueError(f"{path}: unexpected stack name {name!r}")
            layer, kind = int(m.group(1)), m.group(2)
            paths: dict[str, Any] = {}
            has_bitcos = (info.get("format") == "bitcos") or (f"{name}.bitcos.bitmap" in all_keys)
            has_tq158 = (info.get("format") == "tq158") or (f"{name}.tq158.packed" in all_keys)
            if has_bitcos:
                sc_key = f"{name}.bitcos.scales" if f"{name}.bitcos.scales" in all_keys else f"{name}.tq158.scales"
                bc_d: dict[str, Any] = {
                    "bitmap": np.asarray(f.get_tensor(f"{name}.bitcos.bitmap")),
                    "signs": np.asarray(f.get_tensor(f"{name}.bitcos.signs")),
                    "row_nz_off": np.asarray(f.get_tensor(f"{name}.bitcos.row_nz_off")).astype(np.int32),
                    "scales": np.asarray(f.get_tensor(sc_key)),
                    "d_in": int(bc_d_in_map.get(name, tq_d_in_map.get(name, info["d_in"]))),
                }
                if f"{name}.bitcos.bias" in all_keys:
                    bc_d["bias"] = np.asarray(f.get_tensor(f"{name}.bitcos.bias")).astype(np.float32)
                elif f"{name}.tq158.bias" in all_keys:
                    bc_d["bias"] = np.asarray(f.get_tensor(f"{name}.tq158.bias")).astype(np.float32)
                paths["bitcos"] = bc_d
            if has_tq158:
                tq_d = {
                    "packed": np.asarray(f.get_tensor(f"{name}.tq158.packed")),
                    "scales": np.asarray(f.get_tensor(f"{name}.tq158.scales")),
                    "d_in": int(tq_d_in_map.get(name, info["d_in"])),
                }
                if f"{name}.tq158.bias" in all_keys:
                    tq_d["bias"] = np.asarray(f.get_tensor(f"{name}.tq158.bias")).astype(np.float32)
                paths["tq158"] = tq_d
            if not has_bitcos and not has_tq158:
                for p in info["paths"]:
                    d = {leaf: np.asarray(f.get_tensor(f"{name}.{p}.{leaf}")) for leaf in ("u_bits", "v_bits", "h", "g", "l")}
                    paths[p] = d
                if info.get("shared_rank", 0) > 0:
                    sh_d = {
                        leaf: np.asarray(f.get_tensor(f"{name}.shared.{leaf}"))
                        for leaf in ("u_bits", "v_bits", "h", "g", "l", "alpha")
                    }
                    if f"{name}.shared.group_ids" in all_keys:
                        sh_d["group_ids"] = np.asarray(f.get_tensor(f"{name}.shared.group_ids")).astype(np.int32)
                    paths["shared"] = sh_d
            if f"{name}.lb.bias" in all_keys:
                paths["bias"] = np.asarray(f.get_tensor(f"{name}.lb.bias")).astype(np.float32)
            elif f"{name}.bias" in all_keys:
                paths["bias"] = np.asarray(f.get_tensor(f"{name}.bias")).astype(np.float32)
            if f"{name}.se_ids" in all_keys and f"{name}.se_weights" in all_keys:
                paths["se"] = {
                    "se_ids": np.asarray(f.get_tensor(f"{name}.se_ids")).astype(np.int32),
                    "se_weights": np.asarray(f.get_tensor(f"{name}.se_weights")),
                }
            if (
                f"{name}.lb.sparse_row_ptr" in all_keys
                and f"{name}.lb.sparse_col_idx" in all_keys
                and f"{name}.lb.sparse_val" in all_keys
            ):
                paths["sparse"] = {
                    "row_ptr": np.asarray(f.get_tensor(f"{name}.lb.sparse_row_ptr")).astype(np.int32),
                    "col_idx": np.asarray(f.get_tensor(f"{name}.lb.sparse_col_idx")).astype(np.int32),
                    "val": np.asarray(f.get_tensor(f"{name}.lb.sparse_val")),
                }
            out.setdefault(layer, {})[kind] = {"info": info, "paths": paths}
    return out


def _load_tq158_stacks(path: str) -> dict[int, dict[str, dict[str, Any]]]:
    """Load standalone Tequila `TQ1_58` stacks (either with `stacks` metadata or flat GGUF/HF tensor keys)."""
    from safetensors import safe_open

    with safe_open(path, "np") as f:
        md = f.metadata() or {}
        if "stacks" in md:
            return _artifact_layer_stacks(path)

        gguf_pat = re.compile(r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\.tq158\.(packed|scales|bias)$")
        hf_pat = re.compile(r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(gate_up|gate|up|down)\.tq158\.(packed|scales|bias)$")
        d_in_map: dict[str, int] = json.loads(md["tequila_d_in"]) if "tequila_d_in" in md else {}
        raw: dict[int, dict[str, dict[str, Any]]] = {}
        for k in f.keys():
            m = gguf_pat.match(k) or hf_pat.search(k)
            if not m:
                continue
            layer, kind, leaf = int(m.group(1)), m.group(2), m.group(3)
            entry = raw.setdefault(layer, {}).setdefault(kind, {})
            entry[leaf] = np.asarray(f.get_tensor(k))
            base = k[: -len(f".tq158.{leaf}")]
            if base in d_in_map:
                entry["d_in"] = int(d_in_map[base])

    out: dict[int, dict[str, dict[str, Any]]] = {}
    for layer, kinds in raw.items():
        ld = out.setdefault(layer, {})
        for kind, entry in kinds.items():
            pk = np.asarray(entry["packed"])
            n_exp, d_out, pk_cols = int(pk.shape[0]), int(pk.shape[1]), int(pk.shape[2])
            d_in = int(entry.get("d_in", pk_cols * 5))
            entry["d_in"] = d_in
            ld[kind] = {
                "info": {"format": "tq158", "experts": n_exp, "d_out": d_out, "d_in": d_in},
                "paths": {"tq158": entry},
            }
    return out


def _load_tier2_extras(path: str) -> dict[tuple[int, str], dict[str, np.ndarray]]:
    """Load optional Tier-2 overlays (Super-Experts, SpQR CSR, KBVQ `lb.bias`) from safetensors."""
    from safetensors import safe_open

    gguf_pat = re.compile(
        r"^blk\.(\d+)\.ffn_(gate|up|down)_exps\.weight\."
        r"(se_ids|se_weights|lb\.bias|lb\.sparse_row_ptr|lb\.sparse_col_idx|lb\.sparse_val)$"
    )
    hf_pat = re.compile(
        r"(?:^|\.)layers\.(\d+)\.mlp\.experts\.(gate_up|gate|up|down)\."
        r"(se_ids|se_weights|lb\.bias|lb\.sparse_row_ptr|lb\.sparse_col_idx|lb\.sparse_val)$"
    )
    out: dict[tuple[int, str], dict[str, np.ndarray]] = {}
    with safe_open(path, "np") as f:
        for k in f.keys():
            m = gguf_pat.match(k) or hf_pat.search(k)
            if not m:
                continue
            layer, kind, leaf = int(m.group(1)), m.group(2), m.group(3)
            out.setdefault((layer, kind), {})[leaf] = np.asarray(f.get_tensor(k))
    return out


def _load_healed_fp32(path: str) -> dict[str, np.ndarray]:
    """Load optional FP32-merged Healing LoRA weight overrides keyed by GGUF tensor name."""
    from safetensors import safe_open

    out: dict[str, np.ndarray] = {}
    with safe_open(path, "np") as f:
        for k in f.keys():
            gk = hf_healed_key_to_gguf(k)
            if gk is not None:
                out[gk] = np.asarray(f.get_tensor(k), dtype=np.float32)
    return out


def _artifact_router_tensors(path: str) -> dict[str, np.ndarray]:
    """Read optional trained router tensors (`blk.L.ffn_gate_inp.weight`, `blk.L.exp_probs_b.bias`) from safetensors."""
    from safetensors import safe_open

    out: dict[str, np.ndarray] = {}
    with safe_open(path, "np") as f:
        for k in f.keys():
            if ROUTER_RE.match(k):
                out[k] = np.asarray(f.get_tensor(k), dtype=np.float32)
            else:
                m = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.gate\.(weight|e_score_correction_bias)$", k)
                if m:
                    lid, leaf = int(m.group(1)), m.group(2)
                    gk = f"blk.{lid}.ffn_gate_inp.weight" if leaf == "weight" else f"blk.{lid}.exp_probs_b.bias"
                    out[gk] = np.asarray(f.get_tensor(k), dtype=np.float32)
    return out


def _split_csr_gate_up(row_ptr, col_idx, val, n_expert, n_ff):
    """Split fused `[E * 2*n_ff + 1]` CSR residual into separate gate `[E*n_ff + 1]` and up `[E*n_ff + 1]` CSRs."""
    rp = np.asarray(row_ptr, dtype=np.int32)
    ci = np.asarray(col_idx, dtype=np.int32)
    vl = np.asarray(val)
    g_rp = [np.zeros((1,), dtype=np.int32)]
    u_rp = [np.zeros((1,), dtype=np.int32)]
    g_ci, g_vl = [], []
    u_ci, u_vl = [], []
    g_off = 0
    u_off = 0
    stride = 2 * n_ff
    for e in range(n_expert):
        r0 = e * stride
        rm = r0 + n_ff
        r1 = r0 + stride
        gp0, gp1 = int(rp[r0]), int(rp[rm])
        up0, up1 = int(rp[rm]), int(rp[r1])
        g_rp.append(rp[r0 + 1 : rm + 1] - gp0 + g_off)
        u_rp.append(rp[rm + 1 : r1 + 1] - up0 + u_off)
        g_ci.append(ci[gp0:gp1])
        g_vl.append(vl[gp0:gp1])
        u_ci.append(ci[up0:up1])
        u_vl.append(vl[up0:up1])
        g_off += gp1 - gp0
        u_off += up1 - up0
    gate_sp = {
        "row_ptr": np.ascontiguousarray(np.concatenate(g_rp), dtype=np.int32),
        "col_idx": np.ascontiguousarray(np.concatenate(g_ci) if g_ci else np.zeros((0,), dtype=np.int32), dtype=np.int32),
        "val": np.ascontiguousarray(np.concatenate(g_vl) if g_vl else np.zeros((0,), dtype=np.float16), dtype=np.float16),
    }
    up_sp = {
        "row_ptr": np.ascontiguousarray(np.concatenate(u_rp), dtype=np.int32),
        "col_idx": np.ascontiguousarray(np.concatenate(u_ci) if u_ci else np.zeros((0,), dtype=np.int32), dtype=np.int32),
        "val": np.ascontiguousarray(np.concatenate(u_vl) if u_vl else np.zeros((0,), dtype=np.float16), dtype=np.float16),
    }
    return gate_sp, up_sp


def _merge_tier2_into_pack(pack: dict[str, Any], extras: dict[str, np.ndarray]) -> dict[str, Any]:
    """Return a shallow copy of `pack` with any missing Tier-2 extras (`bias`, `sparse`, `se`) attached."""
    merged = dict(pack)
    if "lb.bias" in extras and "bias" not in merged:
        merged["bias"] = np.asarray(extras["lb.bias"], dtype=np.float32)
    if (
        all(k in extras for k in ("lb.sparse_row_ptr", "lb.sparse_col_idx", "lb.sparse_val"))
        and "sparse" not in merged
    ):
        merged["sparse"] = {
            "row_ptr": np.asarray(extras["lb.sparse_row_ptr"], dtype=np.int32),
            "col_idx": np.asarray(extras["lb.sparse_col_idx"], dtype=np.int32),
            "val": np.asarray(extras["lb.sparse_val"]),
        }
    if "se_ids" in extras and "se_weights" in extras and "se" not in merged:
        merged["se"] = {
            "se_ids": np.asarray(extras["se_ids"], dtype=np.int32),
            "se_weights": np.asarray(extras["se_weights"]),
        }
    return merged


def _write_tier2_overlays(
    writer,
    gguf_base: str,
    pack: dict[str, Any],
    *,
    emit_separate_lb_bias: bool = True,
    se_quant: str = "f16",
) -> tuple[int, bool, bool, bool]:
    """Write optional Tier-2 overlays (lb.bias, SpQR sparse CSR, Super-Expert se_ids/se_weights)."""
    import gguf

    bytes_written = 0
    has_lb_bias = False
    if emit_separate_lb_bias and "bias" in pack:
        lb_b = np.ascontiguousarray(pack["bias"], dtype=np.float32)
        writer.add_tensor(f"{gguf_base}.lb.bias", lb_b)
        bytes_written += lb_b.nbytes
        has_lb_bias = True

    has_sparse = False
    if "sparse" in pack:
        sp = pack["sparse"]
        rp = np.ascontiguousarray(sp["row_ptr"], dtype=np.int32)
        ci = np.ascontiguousarray(sp["col_idx"], dtype=np.int32)
        vl = np.ascontiguousarray(sp["val"], dtype=np.float16)
        writer.add_tensor(f"{gguf_base}.lb.sparse_row_ptr", rp)
        writer.add_tensor(f"{gguf_base}.lb.sparse_col_idx", ci)
        writer.add_tensor(f"{gguf_base}.lb.sparse_val", vl)
        bytes_written += rp.nbytes + ci.nbytes + vl.nbytes
        has_sparse = True

    has_se = False
    if "se" in pack and len(pack["se"]["se_ids"]) > 0:
        se = pack["se"]
        se_ids = np.ascontiguousarray(se["se_ids"], dtype=np.int32)
        se_w_raw = np.ascontiguousarray(se["se_weights"])
        writer.add_tensor(f"{gguf_base}.se_ids", se_ids)
        if se_quant == "q4_k" and se_w_raw.ndim == 3 and int(se_w_raw.shape[-1]) % 256 == 0:
            se_q = gguf.quants.quantize(se_w_raw.astype(np.float32), gguf.GGMLQuantizationType.Q4_K)
            writer.add_tensor(f"{gguf_base}.se_weights", se_q, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
            bytes_written += se_ids.nbytes + se_q.nbytes
        elif se_quant == "q8_0" and se_w_raw.ndim == 3 and int(se_w_raw.shape[-1]) % 32 == 0:
            se_q = gguf.quants.quantize(se_w_raw.astype(np.float32), gguf.GGMLQuantizationType.Q8_0)
            writer.add_tensor(f"{gguf_base}.se_weights", se_q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
            bytes_written += se_ids.nbytes + se_q.nbytes
        else:
            se_f16 = se_w_raw.astype(np.float16)
            writer.add_tensor(f"{gguf_base}.se_weights", se_f16)
            bytes_written += se_ids.nbytes + se_f16.nbytes
        se_kv_key = f"littlebit.{gguf_base}.n_super_experts"
        if not _has_kv(writer, se_kv_key):
            writer.add_uint32(se_kv_key, int(len(se_ids)))
        has_se = True

    return bytes_written, has_lb_bias, has_sparse, has_se


def _write_lb_stack(
    writer,
    gguf_base,
    pack,
    n_expert,
    *,
    bitcos: bool = False,
    fold_bias: bool = True,
    se_quant: str = "f16",
) -> dict[str, Any]:
    """Write LittleBit (`pri`/`res`/`shared`), Tequila (`tq158`), OR BITCOS + Tier-2 extras (`bias`, `sparse`, `se`).

    When `fold_bias=True` (default) on a `tq158` or `bitcos` stack, any KBVQ `bias` (`lb.bias`) is folded in FP32 into
    `tq158.bias` / `bitcos.bias` and redundant `*.lb.bias` is omitted.
    """
    import gguf

    bias_folded = False
    emit_separate_lb_bias = "bias" in pack
    fmt_written = "littlebit"
    bytes_written = 0

    if "bitcos" in pack and (bitcos or "tq158" not in pack):
        import tequila_paretoq as tp

        bc = pack["bitcos"]
        bc_bias = bc.get("bias")
        kbvq_bias = pack.get("bias")
        if fold_bias:
            eff_bias = tp.fold_tequila_and_kbvq_bias(bc_bias, kbvq_bias)
            bias_folded = kbvq_bias is not None
            emit_separate_lb_bias = False
        else:
            eff_bias = np.ascontiguousarray(bc_bias, dtype=np.float32) if bc_bias is not None else None

        t_dict: dict[str, np.ndarray] = {
            f"{gguf_base}.bitcos.bitmap": np.ascontiguousarray(bc["bitmap"]),
            f"{gguf_base}.bitcos.signs": np.ascontiguousarray(bc["signs"]),
            f"{gguf_base}.bitcos.row_nz_off": np.ascontiguousarray(bc["row_nz_off"], dtype=np.int32),
            f"{gguf_base}.bitcos.scales": np.ascontiguousarray(bc["scales"], dtype=np.float16),
        }
        if eff_bias is not None and not bool(np.all(eff_bias == 0.0)):
            t_dict[f"{gguf_base}.bitcos.bias"] = np.ascontiguousarray(eff_bias, dtype=np.float32)
        tp.write_bitcos_to_gguf_writer(writer, t_dict, {gguf_base: int(bc["d_in"])}, set_enabled=True)
        bytes_written += sum(arr.nbytes for arr in t_dict.values())
        fmt_written = "bitcos"
    elif "tq158" in pack:
        import tequila_paretoq as tp

        tq = pack["tq158"]
        tq_bias = tq.get("bias")
        kbvq_bias = pack.get("bias")
        if fold_bias:
            eff_bias = tp.fold_tequila_and_kbvq_bias(tq_bias, kbvq_bias)
            bias_folded = kbvq_bias is not None
            emit_separate_lb_bias = False
        else:
            eff_bias = np.ascontiguousarray(tq_bias, dtype=np.float32) if tq_bias is not None else None

        if bitcos:
            trits = tp.unpack_5trits_rows(tq["packed"], int(tq["d_in"]))
            bundle = tp.export_bitcos_tensors(trits, tq["scales"], gguf_base, bias=eff_bias)
            tp.write_bitcos_to_gguf_writer(writer, bundle["tensors"], bundle["d_in_map"], set_enabled=True)
            bytes_written += sum(arr.nbytes for arr in bundle["tensors"].values())
            fmt_written = "bitcos"
        else:
            pk = np.ascontiguousarray(tq["packed"])
            pk_i8 = pk.view(np.int8) if pk.dtype == np.uint8 else pk.astype(np.int8, copy=False)
            sc_f16 = np.ascontiguousarray(tq["scales"], dtype=np.float16)
            writer.add_tensor(f"{gguf_base}.tq158.packed", pk_i8)
            writer.add_tensor(f"{gguf_base}.tq158.scales", sc_f16)
            bytes_written += pk_i8.nbytes + sc_f16.nbytes
            if eff_bias is not None and not bool(np.all(eff_bias == 0.0)):
                b_f32 = np.ascontiguousarray(eff_bias, dtype=np.float32)
                writer.add_tensor(f"{gguf_base}.tq158.bias", b_f32)
                bytes_written += b_f32.nbytes
            writer.add_uint32(f"tequila.{gguf_base}.d_in", int(tq["d_in"]))
            fmt_written = "tq158"
    else:
        for pname, prefix in (("pri", "lb"), ("res", "lb_res"), ("shared", "lb_shared")):
            if pname not in pack:
                continue
            p = pack[pname]
            base = f"{gguf_base}.{prefix}"
            u_arr = np.ascontiguousarray(p["u_bits"]).astype(np.int8)
            v_arr = np.ascontiguousarray(p["v_bits"]).astype(np.int8)
            h_arr = np.ascontiguousarray(p["h"]).astype(np.float16)
            g_arr = np.ascontiguousarray(p["g"]).astype(np.float16)
            l_arr = np.ascontiguousarray(p["l"]).astype(np.float16)
            writer.add_tensor(f"{base}.u_sign", u_arr)
            writer.add_tensor(f"{base}.v_sign", v_arr)
            writer.add_tensor(f"{base}.h", h_arr)
            writer.add_tensor(f"{base}.g", g_arr)
            writer.add_tensor(f"{base}.l", l_arr)
            bytes_written += u_arr.nbytes + v_arr.nbytes + h_arr.nbytes + g_arr.nbytes + l_arr.nbytes
            if pname == "shared":
                if "alpha" in p:
                    a_arr = np.ascontiguousarray(p["alpha"]).astype(np.float32)
                    writer.add_tensor(f"{base}.alpha", a_arr)
                    bytes_written += a_arr.nbytes
                if "group_ids" in p:
                    gid_arr = np.ascontiguousarray(p["group_ids"]).astype(np.int32)
                    writer.add_tensor(f"{base}.group_ids", gid_arr)
                    bytes_written += gid_arr.nbytes
        rank = int(pack["pri"]["l"].shape[-1])
        writer.add_uint32(f"littlebit.{gguf_base}.rank", rank)
        writer.add_bool(f"littlebit.{gguf_base}.residual", "res" in pack)
        writer.add_uint32(f"littlebit.{gguf_base}.n_expert", int(n_expert))
        if "shared" in pack:
            sh_l = pack["shared"]["l"]
            writer.add_uint32(f"littlebit.{gguf_base}.shared_rank", int(sh_l.shape[-1]))
            if sh_l.ndim == 2 or "group_ids" in pack["shared"]:
                sh_groups = int(sh_l.shape[0]) if sh_l.ndim == 2 else 1
                writer.add_uint32(f"littlebit.{gguf_base}.shared_groups", sh_groups)

    t2_bytes, has_lb_bias, has_sparse, has_se = _write_tier2_overlays(
        writer,
        gguf_base,
        pack,
        emit_separate_lb_bias=emit_separate_lb_bias,
        se_quant=se_quant,
    )
    bytes_written += t2_bytes

    return {
        "format": fmt_written,
        "bias_folded": bias_folded,
        "has_lb_bias": has_lb_bias,
        "has_sparse": has_sparse,
        "has_se": has_se,
        "bytes": int(bytes_written),
    }


def _split_gate_up(pack):
    """Split a fused gate_up factor pack (LittleBit, TQ1_58, or BITCOS, d_out = 2*n_ff) into separate gate and up packs."""
    def split(d, is_shared=False):
        u = d["u_bits"]
        h = d["h"]
        if is_shared and u.ndim == 2:
            n_ff = u.shape[0] // 2
            g = {"u_bits": np.ascontiguousarray(u[:n_ff]), "v_bits": d["v_bits"], "h": np.ascontiguousarray(h[:n_ff]), "g": d["g"], "l": d["l"]}
            u_p = {"u_bits": np.ascontiguousarray(u[n_ff:]), "v_bits": d["v_bits"], "h": np.ascontiguousarray(h[n_ff:]), "g": d["g"], "l": d["l"]}
            if "alpha" in d:
                g["alpha"] = d["alpha"]
                u_p["alpha"] = d["alpha"]
            if "group_ids" in d:
                g["group_ids"] = d["group_ids"]
                u_p["group_ids"] = d["group_ids"]
            return g, u_p, n_ff
        n_ff = u.shape[1] // 2
        g = {"u_bits": np.ascontiguousarray(u[:, :n_ff]), "v_bits": d["v_bits"], "h": np.ascontiguousarray(h[:, :n_ff]), "g": d["g"], "l": d["l"]}
        u_p = {"u_bits": np.ascontiguousarray(u[:, n_ff:]), "v_bits": d["v_bits"], "h": np.ascontiguousarray(h[:, n_ff:]), "g": d["g"], "l": d["l"]}
        if is_shared:
            if "alpha" in d:
                g["alpha"] = d["alpha"]
                u_p["alpha"] = d["alpha"]
            if "group_ids" in d:
                g["group_ids"] = d["group_ids"]
                u_p["group_ids"] = d["group_ids"]
        return g, u_p, n_ff

    gate, up = {}, {}
    n_ff = int(pack["info"]["d_out"]) // 2 if "info" in pack and "d_out" in pack["info"] else 0
    n_expert = int(pack["info"]["experts"]) if "info" in pack and "experts" in pack["info"] else 0
    for p, d in pack["paths"].items():
        if p == "bitcos":
            import tequila_paretoq as tp

            trits = tp.bitcos_unpack_stack(d["bitmap"], d["signs"], d["row_nz_off"], int(d["d_in"]))
            sc = np.asarray(d["scales"])
            half = trits.shape[1] // 2
            n_ff = half
            n_expert = trits.shape[0]
            g_p = tp.bitcos_pack_stack(np.ascontiguousarray(trits[:, :half, :]))
            u_p = tp.bitcos_pack_stack(np.ascontiguousarray(trits[:, half:, :]))
            g_bc = {"bitmap": g_p["bitmap"], "signs": g_p["signs"], "row_nz_off": g_p["row_nz_off"], "scales": np.ascontiguousarray(sc[:, :half]), "d_in": d["d_in"]}
            u_bc = {"bitmap": u_p["bitmap"], "signs": u_p["signs"], "row_nz_off": u_p["row_nz_off"], "scales": np.ascontiguousarray(sc[:, half:]), "d_in": d["d_in"]}
            if "bias" in d and d["bias"] is not None:
                b = np.asarray(d["bias"])
                g_bc["bias"] = np.ascontiguousarray(b[:, :half])
                u_bc["bias"] = np.ascontiguousarray(b[:, half:])
            gate["bitcos"] = g_bc
            up["bitcos"] = u_bc
            continue
        if p == "tq158":
            pk = np.asarray(d["packed"])
            sc = np.asarray(d["scales"])
            half = pk.shape[1] // 2
            n_ff = half
            n_expert = pk.shape[0]
            g_tq = {"packed": np.ascontiguousarray(pk[:, :half, :]), "scales": np.ascontiguousarray(sc[:, :half]), "d_in": d["d_in"]}
            u_tq = {"packed": np.ascontiguousarray(pk[:, half:, :]), "scales": np.ascontiguousarray(sc[:, half:]), "d_in": d["d_in"]}
            if "bias" in d and d["bias"] is not None:
                b = np.asarray(d["bias"])
                g_tq["bias"] = np.ascontiguousarray(b[:, :half])
                u_tq["bias"] = np.ascontiguousarray(b[:, half:])
            gate["tq158"] = g_tq
            up["tq158"] = u_tq
            continue
        if p == "bias":
            b = np.asarray(d)
            if b.ndim == 2:
                half = b.shape[1] // 2
                gate["bias"] = np.ascontiguousarray(b[:, :half])
                up["bias"] = np.ascontiguousarray(b[:, half:])
            else:
                half = b.shape[0] // 2
                gate["bias"] = np.ascontiguousarray(b[:half])
                up["bias"] = np.ascontiguousarray(b[half:])
            continue
        if p == "se":
            w_se = np.asarray(d["se_weights"])
            half = w_se.shape[1] // 2
            gate["se"] = {"se_ids": d["se_ids"], "se_weights": np.ascontiguousarray(w_se[:, :half])}
            up["se"] = {"se_ids": d["se_ids"], "se_weights": np.ascontiguousarray(w_se[:, half:])}
            continue
        if p == "sparse":
            g_sp, u_sp = _split_csr_gate_up(d["row_ptr"], d["col_idx"], d["val"], n_expert, n_ff)
            gate["sparse"] = g_sp
            up["sparse"] = u_sp
            continue
        g_d, u_d, n_ff_p = split(d, is_shared=(p == "shared"))
        if p == "pri" or n_ff == 0:
            n_ff = n_ff_p
        gate[p] = g_d
        up[p] = u_d
    return gate, up, n_ff


def _dequant_to_f32(t):
    import gguf

    tt = t.tensor_type
    np_shape = tuple(int(x) for x in reversed(t.shape))
    if tt == gguf.GGMLQuantizationType.BF16:
        u16 = np.asarray(t.data).view(np.uint16).reshape(-1)
        w = (u16.astype(np.uint32) << 16).view(np.float32)
        return w[: int(np.prod(np_shape))].reshape(np_shape)
    if tt in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        return np.asarray(t.data, dtype=np.float32).reshape(np_shape)
    return gguf.quants.dequantize(t.data, tt).astype(np.float32).reshape(np_shape)


def _add_quantized(writer, name, t, qtype):
    """Dequantize tensor t to f32 (handling BF16 raw bytes) and re-emit it as qtype (packed bytes)."""
    import gguf

    w = _dequant_to_f32(t)
    q = gguf.quants.quantize(w, qtype)
    writer.add_tensor(name, q, raw_dtype=qtype)
    return int(q.nbytes)


def _copy_non_lb_kv(reader, writer, skip_keys=(), preserve_lb_kv: bool = False, preserve_lb_layers: set[int] | None = None):
    """Copy GGUF KV pairs (preserving donor littlebit/tequila/bitcos KV for untouched donor LB layers)."""
    import gguf

    lb_prefixes = ("littlebit.", "tequila.", "bitcos.")
    skip_set = set(skip_keys)
    blk_re = re.compile(r"\bblk\.(\d+)\.")
    for field in reader.fields.values():
        nm = field.name
        if nm in skip_set or nm.startswith("GGUF.") or nm == "general.architecture":
            continue
        if any(nm.startswith(p) for p in lb_prefixes):
            if not preserve_lb_kv:
                if preserve_lb_layers:
                    bm = blk_re.search(nm)
                    if not bm or int(bm.group(1)) not in preserve_lb_layers:
                        continue
                else:
                    continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(nm, field.contents(), val_type, sub_type=sub_type)


def _pack_desc(info, paths):
    if "bitcos" in paths:
        return f"BITCOS (d_in={paths['bitcos']['d_in']}, extras={[k for k in paths if k != 'bitcos']})"
    if "tq158" in paths:
        return f"TQ1_58 (d_in={paths['tq158']['d_in']}, extras={[k for k in paths if k != 'tq158']})"
    return f"rank {info.get('rank', 0)}, paths={list(paths)}"


def _resolve_hybrid_formats(
    hybrid_plan: dict | str | None,
    q4k_layers: str | list[int] | set[int] | None,
    e8_layers: str | list[int] | set[int] | None,
    e8_format: str,
) -> dict[int, str]:
    plan: dict[int, str] = {}
    if hybrid_plan is not None:
        if isinstance(hybrid_plan, dict):
            src = hybrid_plan["layers"] if ("layers" in hybrid_plan and isinstance(hybrid_plan["layers"], dict)) else hybrid_plan
            plan = {int(k): str(v).lower() for k, v in src.items()}
        else:
            raw = json.loads(Path(str(hybrid_plan)).read_text(encoding="utf-8"))
            src = raw["layers"] if ("layers" in raw and isinstance(raw["layers"], dict)) else raw
            plan = {int(k): str(v).lower() for k, v in src.items()}
    for lid in common._parse_layer_spec(e8_layers):
        plan[int(lid)] = e8_format.lower()
    for lid in common._parse_layer_spec(q4k_layers):
        plan[int(lid)] = "q4_k"
    return plan


def _emit_layer_stacks(
    writer,
    layer,
    layer_d,
    *,
    bitcos: bool = False,
    fold_bias: bool = True,
    se_quant: str = "f16",
    tier2_extras: dict[tuple[int, str], dict[str, np.ndarray]] | None = None,
    log=print,
) -> list[dict[str, Any]]:
    metas: list[dict[str, Any]] = []
    extras = tier2_extras or {}
    if "gate_up" in layer_d:
        gu = layer_d["gate_up"]
        gate, up, _ = _split_gate_up(gu)
        if (layer, "gate") in extras:
            gate = _merge_tier2_into_pack(gate, extras[(layer, "gate")])
        if (layer, "up") in extras:
            up = _merge_tier2_into_pack(up, extras[(layer, "up")])
        metas.append(
            _write_lb_stack(
                writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"],
                bitcos=bitcos, fold_bias=fold_bias, se_quant=se_quant,
            )
        )
        metas.append(
            _write_lb_stack(
                writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"],
                bitcos=bitcos, fold_bias=fold_bias, se_quant=se_quant,
            )
        )
        log(f"blk.{layer}: trained gate(+up) factors, {_pack_desc(gu['info'], gu['paths'])}")
    else:
        for k in ("gate", "up"):
            pack = layer_d[k]
            paths = _merge_tier2_into_pack(pack["paths"], extras[(layer, k)]) if (layer, k) in extras else pack["paths"]
            metas.append(
                _write_lb_stack(
                    writer, f"blk.{layer}.ffn_{k}_exps.weight", paths, pack["info"]["experts"],
                    bitcos=bitcos, fold_bias=fold_bias, se_quant=se_quant,
                )
            )
            log(f"blk.{layer}: trained {k} factors, {_pack_desc(pack['info'], paths)}")
    dn = layer_d["down"]
    dn_paths = _merge_tier2_into_pack(dn["paths"], extras[(layer, "down")]) if (layer, "down") in extras else dn["paths"]
    metas.append(
        _write_lb_stack(
            writer, f"blk.{layer}.ffn_down_exps.weight", dn_paths, dn["info"]["experts"],
            bitcos=bitcos, fold_bias=fold_bias, se_quant=se_quant,
        )
    )
    log(f"blk.{layer}: trained down factors, {_pack_desc(dn['info'], dn_paths)}")
    return metas


def repack(
    artifact,
    teacher_gguf,
    out_path,
    ple_type=None,
    dense_type=None,
    bpw=None,
    rco_mask=None,
    *,
    bitcos: bool = False,
    fold_bias: bool = True,
    tq158_artifact: str | None = None,
    tq158_layers=None,
    q4k_layers=None,
    e8_layers=None,
    e8_format: str = "nestquant_e8_q4",
    e8_group_size: int = 128,
    svdquant_rank: int = 0,
    hybrid_plan=None,
    tier2_extras: str | None = None,
    se_quant: str = "f16",
    routers: str | None = None,
    healed_fp32: str | None = None,
    healed_cos_min: float = 0.90,
    dense_quant: str | None = None,
    hc_quant: str | None = None,
    log=print,
) -> dict[str, Any]:
    """Repack a dense, skeleton, or donor `qwen4exp` GGUF with hybrid LittleBit / TQ1_58 / BITCOS / NestQuant E8 / Q4_K experts."""
    import gguf

    t0 = time.perf_counter()
    stacks: dict[int, dict[str, dict[str, Any]]] = _artifact_layer_stacks(artifact) if artifact else {}
    trained_routers: dict[str, np.ndarray] = _artifact_router_tensors(artifact) if artifact else {}

    if tq158_artifact:
        tq_stacks = _load_tq158_stacks(tq158_artifact)
        sel_tq = common._parse_layer_spec(tq158_layers)
        for lid, ld in tq_stacks.items():
            if sel_tq and lid not in sel_tq:
                continue
            stacks[lid] = ld
        for rk, rv in _artifact_router_tensors(tq158_artifact).items():
            if sel_tq:
                mr = re.match(r"^blk\.(\d+)\.", rk)
                if mr and int(mr.group(1)) not in sel_tq:
                    continue
            trained_routers[rk] = rv

    if routers:
        trained_routers.update(_artifact_router_tensors(routers))

    extras_map = _load_tier2_extras(tier2_extras) if tier2_extras else {}
    layer_formats = _resolve_hybrid_formats(hybrid_plan, q4k_layers, e8_layers, e8_format)
    healed_map = _load_healed_fp32(healed_fp32) if healed_fp32 else {}

    any_res = any(
        "res" in kind_d["paths"]
        for lid, layer_d in stacks.items()
        if layer_formats.get(lid) not in ("q4_k", "teacher", "keep", "nestquant_e8", "nestquant_e8_q4", "nestquant_e8_q2")
        for kind_d in layer_d.values()
    )

    rco_keep = None
    n_kept_rco = None
    if rco_mask:
        import gsq_rco as gr

        rco_keep = gr.load_rco_keep_indices(rco_mask, layer_indices=sorted(stacks.keys()) if stacks else None)
        n_kept_rco = int(next(iter(rco_keep.values())).numel())

    reader = gguf.GGUFReader(teacher_gguf)
    arch = reader.get_field(gguf.Keys.General.ARCHITECTURE).contents()
    if arch != "qwen4exp":
        raise ValueError(f"{teacher_gguf}: arch {arch!r} is not qwen4exp")

    def _kv_int(key: str, default: int = 0) -> int:
        f = reader.get_field(key)
        return int(f.contents()) if f is not None else default

    nk = _kv_int(f"{arch}.ssm.group_count", 0)
    nv = _kv_int(f"{arch}.ssm.time_step_rank", 0)
    hk = _kv_int(f"{arch}.ssm.state_size", 0)
    inner = _kv_int(f"{arch}.ssm.inner_size", 0)
    ssm_cfg = {
        "num_k_heads": nk,
        "num_v_heads": nv,
        "head_k_dim": hk,
        "head_v_dim": (inner // nv) if nv > 0 else 0,
    }
    if healed_map and nk > 0 and nv > 0 and nk != nv:
        healed_map = {k: _transform_healed_for_gguf(k, v, ssm_cfg) for k, v in healed_map.items()}
        log(f"applied qwen4exp GDN V-head reorder (nk={nk}, nv={nv}, hk={hk}, hv={ssm_cfg['head_v_dim']}) to {len(healed_map)} healed weights")

    eff_dense_mode: str | None = None
    if dense_quant is not None:
        dq = dense_quant.lower()
        if dq not in ("", "keep"):
            eff_dense_mode = dq
    elif dense_type is not None:
        dt = dense_type.lower()
        if dt not in ("", "keep"):
            eff_dense_mode = dt

    eff_hc_mode: str | None = None
    if hc_quant is not None:
        hq = hc_quant.lower()
        if hq not in ("", "keep"):
            eff_hc_mode = hq

    writer = gguf.GGUFWriter(out_path, arch)
    preserve_donor_experts = (not stacks and not layer_formats and rco_keep is None)
    untouched_donor_lb_layers: set[int] = set()
    for t in reader.tensors:
        lb_m = LB_EXPERT_RE.match(t.name)
        if lb_m:
            lid = int(lb_m.group(1))
            if lid not in stacks and lid not in layer_formats:
                untouched_donor_lb_layers.add(lid)
    skip_kv: list[str] = []
    if n_kept_rco is not None:
        skip_kv.append(f"{arch}.expert_count")
    if ple_type is not None:
        skip_kv.append("littlebit.ple_type")
    if eff_dense_mode is not None:
        skip_kv.append("littlebit.dense_type")
    if eff_hc_mode is not None:
        skip_kv.append("littlebit.hc_type")
    for lid_e, kind_e in extras_map:
        if "se_ids" in extras_map[(lid_e, kind_e)]:
            skip_kv.append(f"littlebit.blk.{lid_e}.ffn_{kind_e}_exps.weight.n_super_experts")
    _copy_non_lb_kv(
        reader,
        writer,
        skip_keys=tuple(skip_kv),
        preserve_lb_kv=preserve_donor_experts,
        preserve_lb_layers=untouched_donor_lb_layers,
    )
    if n_kept_rco is not None:
        writer.add_uint32(f"{arch}.expert_count", n_kept_rco)
        writer.add_bool("littlebit.rco_pruned", True)
    if not preserve_donor_experts:
        if bpw is not None:
            writer.add_float32("littlebit.bpw", float(bpw))
        writer.add_bool("littlebit.residual", any_res)
        writer.add_string("littlebit.source", "qwen4-trained-artifact")
        if layer_formats:
            writer.add_bool("littlebit.hybrid", True)
            writer.add_string("littlebit.hybrid_plan", json.dumps({str(k): v for k, v in sorted(layer_formats.items())}))

    ple_qtype = common._ggml_qtype(ple_type) if ple_type else None
    dense_qtype = common._ggml_qtype(eff_dense_mode) if eff_dense_mode else None
    hc_qtype = common._ggml_qtype(eff_hc_mode) if eff_hc_mode else None

    ple_quantized = False
    dense_quantized = 0
    hc_quantized = 0
    routers_replaced = 0
    healed_replaced = 0
    written_gate_up: set[int] = set()
    written_layers: set[int] = set()

    stack_counts = {"littlebit": 0, "tq158": 0, "bitcos": 0, "nestquant_e8": 0, "q4_k": 0, "teacher": 0}
    vram_bytes = {"dense": 0, "ple": 0, "experts_littlebit": 0, "experts_tq158": 0, "experts_bitcos": 0, "experts_e8": 0, "experts_q4k": 0, "experts_teacher": 0}
    folded_bias_stacks = 0
    se_stacks = 0
    spqr_stacks = 0

    def _record_meta(meta: dict[str, Any]) -> None:
        nonlocal folded_bias_stacks, se_stacks, spqr_stacks
        fmt = meta["format"]
        stack_counts[fmt] += 1
        vram_bytes[f"experts_{fmt}"] += int(meta.get("bytes", 0))
        if meta.get("bias_folded"):
            folded_bias_stacks += 1
        if meta.get("has_se"):
            se_stacks += 1
        if meta.get("has_sparse"):
            spqr_stacks += 1

    copied_donor_lb_kinds: set[str] = set()
    for t in reader.tensors:
        nm = t.name
        lb_m = LB_EXPERT_RE.match(nm)
        if lb_m:
            lb_layer = int(lb_m.group(1))
            lb_kind = lb_m.group(2)
            lb_suffix = lb_m.group(3)
            if lb_layer in stacks or lb_layer in layer_formats:
                continue
            if (lb_layer, lb_kind) in extras_map and lb_suffix in extras_map[(lb_layer, lb_kind)]:
                continue
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
            vram_bytes["experts_teacher"] += int(t.n_bytes)
            if ".tq158." in nm:
                copied_donor_lb_kinds.add("tq158")
            elif ".bitcos." in nm:
                copied_donor_lb_kinds.add("bitcos")
            elif ".lb." in nm:
                copied_donor_lb_kinds.add("littlebit")
            continue
        m = EXPERT_RE.match(nm)
        shape_rm = tuple(int(x) for x in reversed(t.shape))

        if not m:
            if nm in trained_routers:
                w_r = np.ascontiguousarray(trained_routers[nm], dtype=np.float32)
                if rco_keep is not None:
                    rm = ROUTER_RE.match(nm)
                    if rm and int(rm.group(1)) in rco_keep:
                        keep_np = rco_keep[int(rm.group(1))].numpy()
                        if w_r.shape[0] != len(keep_np):
                            w_r = np.ascontiguousarray(w_r[keep_np], dtype=np.float32)
                writer.add_tensor(nm, w_r)
                vram_bytes["dense"] += w_r.nbytes
                routers_replaced += 1
                log(f"{nm}: replaced with trained router {w_r.shape}")
                continue
            if rco_keep is not None:
                rm = ROUTER_RE.match(nm)
                if rm and int(rm.group(1)) in rco_keep:
                    keep_np = rco_keep[int(rm.group(1))].numpy()
                    w_r = _dequant_to_f32(t)
                    if w_r.shape[0] != len(keep_np):
                        w_r = np.ascontiguousarray(w_r[keep_np], dtype=np.float32)
                        writer.add_tensor(nm, w_r)
                        vram_bytes["dense"] += w_r.nbytes
                        log(f"{nm}: RCO-sliced router to {w_r.shape}")
                        continue
            if nm in healed_map:
                w_h = np.ascontiguousarray(healed_map[nm], dtype=np.float32)
                if w_h.shape != shape_rm:
                    raise ValueError(f"Healed tensor {nm} shape {w_h.shape} != teacher shape {shape_rm}")
                w_don = _dequant_to_f32(t)
                denom = float(np.linalg.norm(w_h) * np.linalg.norm(w_don)) + 1e-12
                cos = float(np.dot(w_h.ravel(), w_don.ravel()) / denom)
                if cos < float(healed_cos_min):
                    raise ValueError(
                        f"Healed tensor {nm} layout mismatch vs teacher (cos={cos:.4f} < {healed_cos_min:.2f})"
                    )
                if eff_hc_mode and hc_qtype is not None and _should_requant_hc(nm, t, eff_hc_mode):
                    q_arr = gguf.quants.quantize(w_h, hc_qtype)
                    writer.add_tensor(nm, q_arr, raw_dtype=hc_qtype)
                    vram_bytes["dense"] += q_arr.nbytes
                    hc_quantized += 1
                elif eff_dense_mode and _should_requant_dense(nm, t, dense_qtype):
                    q_arr, qtype = _quantize_dense_2d(nm, w_h, eff_dense_mode)
                    writer.add_tensor(nm, q_arr, raw_dtype=qtype)
                    vram_bytes["dense"] += q_arr.nbytes
                    dense_quantized += 1
                elif t.tensor_type == gguf.GGMLQuantizationType.F16:
                    w_f16 = np.ascontiguousarray(w_h, dtype=np.float16)
                    writer.add_tensor(nm, w_f16)
                    vram_bytes["dense"] += w_f16.nbytes
                elif t.tensor_type == gguf.GGMLQuantizationType.BF16:
                    q_bf16 = gguf.quants.quantize(w_h, gguf.GGMLQuantizationType.BF16)
                    writer.add_tensor(nm, q_bf16, raw_dtype=gguf.GGMLQuantizationType.BF16)
                    vram_bytes["dense"] += q_bf16.nbytes
                else:
                    writer.add_tensor(nm, w_h)
                    vram_bytes["dense"] += w_h.nbytes
                healed_replaced += 1
                log(f"{nm}: replaced with Healing LoRA FP32 weight (cos={cos:.4f})")
                continue
            if ple_qtype is not None and nm == "per_layer_token_embd.weight":
                if common._quant_block_ok(t, ple_qtype):
                    nb = _add_quantized(writer, nm, t, ple_qtype)
                    vram_bytes["ple"] += nb
                    ple_quantized = True
                    log(f"{nm}: quantized to {ple_type}")
                    continue
                log(f"WARNING: {nm} shape {tuple(int(x) for x in t.shape)} incompatible with --ple-type {ple_type}; copied verbatim")
            if eff_hc_mode and hc_qtype is not None and _should_requant_hc(nm, t, eff_hc_mode):
                w_f32 = _dequant_to_f32(t)
                q_arr = gguf.quants.quantize(np.ascontiguousarray(w_f32, dtype=np.float32), hc_qtype)
                writer.add_tensor(nm, q_arr, raw_dtype=hc_qtype)
                vram_bytes["dense"] += q_arr.nbytes
                hc_quantized += 1
                continue
            if eff_dense_mode and _should_requant_dense(nm, t, dense_qtype):
                w_f32 = _dequant_to_f32(t)
                q_arr, qtype = _quantize_dense_2d(nm, w_f32, eff_dense_mode)
                writer.add_tensor(nm, q_arr, raw_dtype=qtype)
                vram_bytes["dense"] += q_arr.nbytes
                dense_quantized += 1
                continue
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
            if nm == "per_layer_token_embd.weight":
                vram_bytes["ple"] += int(t.n_bytes)
            else:
                vram_bytes["dense"] += int(t.n_bytes)
            continue

        layer, kind = int(m.group(1)), m.group(2)
        fmt_override = layer_formats.get(layer)

        if fmt_override in ("q4_k", "teacher", "keep"):
            if fmt_override == "q4_k" and t.tensor_type != gguf.GGMLQuantizationType.Q4_K and int(t.shape[0]) % 256 == 0:
                w_f32 = _dequant_to_f32(t)
                if rco_keep is not None and layer in rco_keep and w_f32.shape[0] != rco_keep[layer].numel():
                    w_f32 = np.ascontiguousarray(w_f32[rco_keep[layer].numpy()], dtype=np.float32)
                q_arr = gguf.quants.quantize(w_f32, gguf.GGMLQuantizationType.Q4_K)
                writer.add_tensor(nm, q_arr, raw_dtype=gguf.GGMLQuantizationType.Q4_K)
                stack_counts["q4_k"] += 1
                vram_bytes["experts_q4k"] += q_arr.nbytes
            else:
                if rco_keep is not None and layer in rco_keep and shape_rm[0] != rco_keep[layer].numel():
                    w_f32 = np.ascontiguousarray(_dequant_to_f32(t)[rco_keep[layer].numpy()], dtype=np.float32)
                    writer.add_tensor(nm, w_f32)
                    nb = w_f32.nbytes
                else:
                    writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
                    nb = int(t.n_bytes)
                bucket = "q4_k" if (fmt_override == "q4_k" or t.tensor_type == gguf.GGMLQuantizationType.Q4_K) else "teacher"
                stack_counts[bucket] += 1
                vram_bytes["experts_q4k" if bucket == "q4_k" else "experts_teacher"] += nb
            if (layer, kind) in extras_map:
                t2_pack = _merge_tier2_into_pack({}, extras_map[(layer, kind)])
                t2_bytes, _, has_sp, has_se = _write_tier2_overlays(writer, nm, t2_pack, se_quant=se_quant)
                vram_bytes["experts_q4k" if fmt_override == "q4_k" else "experts_teacher"] += t2_bytes
                if has_se:
                    se_stacks += 1
                if has_sp:
                    spqr_stacks += 1
            written_layers.add(layer)
            log(f"{nm}: emitted as hybrid {fmt_override}")
            continue

        if fmt_override in ("nestquant_e8", "nestquant_e8_q4", "nestquant_e8_q2"):
            import nestquant_flute_export as nfe

            nfe_fmt = "nestquant_e8_q4" if fmt_override == "nestquant_e8" else fmt_override
            w_f32 = _dequant_to_f32(t)
            if rco_keep is not None and layer in rco_keep and w_f32.shape[0] != rco_keep[layer].numel():
                w_f32 = np.ascontiguousarray(w_f32[rco_keep[layer].numpy()], dtype=np.float32)
            packed_e8 = nfe.quantize_and_write_gguf(
                writer,
                nm,
                w_f32,
                fmt=nfe_fmt,
                group_size=int(e8_group_size),
                svdquant_rank=int(svdquant_rank),
            )
            e8_bytes = sum(
                int(v.nbytes) for v in packed_e8.values() if isinstance(v, np.ndarray)
            ) if isinstance(packed_e8, dict) else 0
            stack_counts["nestquant_e8"] += 1
            vram_bytes["experts_e8"] += e8_bytes
            written_layers.add(layer)
            log(f"{nm}: emitted as hybrid {nfe_fmt}")
            continue

        if layer not in stacks:
            writer.add_tensor(nm, t.data, raw_dtype=t.tensor_type)
            stack_counts["teacher"] += 1
            vram_bytes["experts_teacher"] += int(t.n_bytes)
            if (layer, kind) in extras_map:
                t2_pack = _merge_tier2_into_pack({}, extras_map[(layer, kind)])
                t2_bytes, _, has_sp, has_se = _write_tier2_overlays(writer, nm, t2_pack, se_quant=se_quant)
                vram_bytes["experts_teacher"] += t2_bytes
                if has_se:
                    se_stacks += 1
                if has_sp:
                    spqr_stacks += 1
            continue

        use_bitcos = bool(bitcos) or (fmt_override == "bitcos")
        layer_d = stacks[layer]
        if kind == "down":
            pack = layer_d["down"]
            paths = _merge_tier2_into_pack(pack["paths"], extras_map[(layer, "down")]) if (layer, "down") in extras_map else pack["paths"]
            _record_meta(_write_lb_stack(writer, nm, paths, pack["info"]["experts"], bitcos=use_bitcos, fold_bias=fold_bias, se_quant=se_quant))
            written_layers.add(layer)
            log(f"{nm}: trained down factors, {_pack_desc(pack['info'], paths)}")
        elif kind in layer_d:
            pack = layer_d[kind]
            paths = _merge_tier2_into_pack(pack["paths"], extras_map[(layer, kind)]) if (layer, kind) in extras_map else pack["paths"]
            _record_meta(_write_lb_stack(writer, nm, paths, pack["info"]["experts"], bitcos=use_bitcos, fold_bias=fold_bias, se_quant=se_quant))
            written_layers.add(layer)
            log(f"{nm}: trained {kind} factors, {_pack_desc(pack['info'], paths)}")
        else:
            if layer in written_gate_up:
                continue
            gu = layer_d["gate_up"]
            gate, up, _ = _split_gate_up(gu)
            if (layer, "gate") in extras_map:
                gate = _merge_tier2_into_pack(gate, extras_map[(layer, "gate")])
            if (layer, "up") in extras_map:
                up = _merge_tier2_into_pack(up, extras_map[(layer, "up")])
            _record_meta(_write_lb_stack(writer, f"blk.{layer}.ffn_gate_exps.weight", gate, gu["info"]["experts"], bitcos=use_bitcos, fold_bias=fold_bias, se_quant=se_quant))
            _record_meta(_write_lb_stack(writer, f"blk.{layer}.ffn_up_exps.weight", up, gu["info"]["experts"], bitcos=use_bitcos, fold_bias=fold_bias, se_quant=se_quant))
            written_gate_up.add(layer)
            written_layers.add(layer)
            log(f"blk.{layer}: trained gate(+up) factors, {_pack_desc(gu['info'], gu['paths'])}")

    # Support donor LittleBit GGUFs and non-expert skeleton teacher GGUFs: emit any trained layers not yet written.
    for layer in sorted(stacks.keys()):
        if layer in written_layers:
            continue
        fmt_override = layer_formats.get(layer)
        if fmt_override in ("q4_k", "teacher", "keep", "nestquant_e8", "nestquant_e8_q4", "nestquant_e8_q2"):
            continue
        use_bitcos = bool(bitcos) or (fmt_override == "bitcos")
        metas = _emit_layer_stacks(
            writer,
            layer,
            stacks[layer],
            bitcos=use_bitcos,
            fold_bias=fold_bias,
            se_quant=se_quant,
            tier2_extras=extras_map,
            log=log,
        )
        for meta in metas:
            _record_meta(meta)
        written_layers.add(layer)

    has_tq158 = stack_counts["tq158"] > 0 or "tq158" in copied_donor_lb_kinds
    has_bitcos = stack_counts["bitcos"] > 0 or "bitcos" in copied_donor_lb_kinds
    has_lb = stack_counts["littlebit"] > 0 or "littlebit" in copied_donor_lb_kinds
    if has_tq158 and not _has_kv(writer, "tequila.enabled"):
        writer.add_bool("tequila.enabled", True)
    if has_bitcos and not _has_kv(writer, "bitcos.enabled"):
        writer.add_bool("bitcos.enabled", True)
    if has_lb and not _has_kv(writer, "littlebit.enabled"):
        writer.add_bool("littlebit.enabled", True)

    if ple_type is not None:
        if ple_quantized:
            writer.add_string("littlebit.ple_type", ple_type.lower())
        else:
            log(f"WARNING: --ple-type {ple_type} requested, but per_layer_token_embd.weight was not quantized")
    if eff_dense_mode is not None and dense_quantized > 0:
        writer.add_string("littlebit.dense_type", eff_dense_mode.lower())
    if eff_hc_mode is not None and hc_quantized > 0:
        writer.add_string("littlebit.hc_type", eff_hc_mode.lower())

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    expected_written = {
        lid for lid in stacks
        if layer_formats.get(lid) not in ("q4_k", "teacher", "keep", "nestquant_e8", "nestquant_e8_q4", "nestquant_e8_q2")
    }
    if written_layers != expected_written and expected_written:
        log(f"[warn] wrote {len(written_layers)} trained layers vs {len(expected_written)} expected from artifact")

    bytes_out = os.path.getsize(out_path)
    elapsed = time.perf_counter() - t0
    return {
        "layers": len(written_layers),
        "bytes_out": bytes_out,
        "gb_out": round(bytes_out / (1024 ** 3), 4),
        "stack_counts": stack_counts,
        "vram_breakdown_bytes": vram_bytes,
        "has_tq158": has_tq158,
        "has_bitcos": has_bitcos,
        "has_littlebit": has_lb,
        "folded_bias_stacks": folded_bias_stacks,
        "se_stacks": se_stacks,
        "spqr_stacks": spqr_stacks,
        "routers_replaced": routers_replaced,
        "healed_replaced": healed_replaced,
        "dense_quantized": dense_quantized,
        "hc_quantized": hc_quantized,
        "elapsed_s": round(elapsed, 2),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert")
    c.add_argument("--in", dest="src", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--bpw", type=float, required=True)
    c.add_argument("--no-residual", dest="residual", action="store_false")
    c.add_argument("--align", type=int, default=8)
    c.add_argument("--dense-out", default=None)
    c.add_argument("--workers", type=int, default=None)
    c.add_argument("--init-device", choices=["cpu", "cuda", "auto"], default="auto",
                   help="Device for Dual-SVID factorization (auto/cuda uses batched GPU SVD via gpu_init.py)")

    rp = sub.add_parser("repack")
    rp.add_argument("--artifact", default="", help="trained LittleBit/TQ1_58/BITCOS artifact.safetensors")
    rp.add_argument("--teacher", "--donor", dest="teacher", required=True, help="dense, skeleton, or donor qwen4exp GGUF")
    rp.add_argument("--out", required=True)
    rp.add_argument("--bitcos", action="store_true", help="re-pack TQ1_58 stacks into native BITCOS (~1.48 bpw) GGUF tensors")
    rp.add_argument("--no-fold-bias", dest="fold_bias", action="store_false", default=True,
                    help="disable folding KBVQ lb.bias into tq158.bias / bitcos.bias")
    rp.add_argument("--tq158-artifact", default=None, help="optional standalone Tequila TQ1_58 expert safetensors")
    rp.add_argument("--tq158-layers", default=None, help="optional layer subset for --tq158-artifact (e.g. '0-34')")
    rp.add_argument("--q4k-layers", default=None, help="optional cliff layers emitted as native Q4_K (e.g. '26,35-39')")
    rp.add_argument("--e8-layers", default=None, help="optional layers quantized as NestQuant E8 (e.g. '30-34')")
    rp.add_argument("--e8-format", default="nestquant_e8_q4", choices=["nestquant_e8_q4", "nestquant_e8_q2"])
    rp.add_argument("--e8-group-size", type=int, default=128)
    rp.add_argument("--svdquant-rank", type=int, default=0)
    rp.add_argument("--hybrid-plan", default=None, help="optional JSON per-layer hybrid plan")
    rp.add_argument("--tier2-extras", default=None, help="optional Tier-2 overlay safetensors (SE / SpQR / KBVQ bias)")
    rp.add_argument("--se-quant", default="f16", choices=["f16", "q8_0", "q4_k"], help="storage dtype for Super-Expert weights")
    rp.add_argument("--routers", default=None, help="optional trained routers safetensors override")
    rp.add_argument("--healed-fp32", default=None, help="optional FP32-merged Healing LoRA safetensors override")
    rp.add_argument("--healed-cos-min", type=float, default=0.90, help="minimum cosine similarity guard for healed weights")
    rp.add_argument("--dense-quant", default=None, choices=["keep", "q8_0", "q6_k", "q5_k", "q4_k"],
                    help="quantize eligible 2D dense non-expert weights (keeps embeddings, PLE, norms, HC mixers, ssm_* scalars safe)")
    rp.add_argument("--hc-quant", default=None, choices=["keep", "q8_0"],
                    help="quantize large 2D Hyper-Connection down/up weights to Q8_0 (keeps tiny *_inject in BF16)")
    rp.add_argument("--dense-type", default=None, help="alias for --dense-quant")
    rp.add_argument("--ple-type", default=None, help="quantize per_layer_token_embd.weight to this ggml type")
    rp.add_argument("--bpw", type=float, default=None, help="optional littlebit.bpw KV value to record in output GGUF")
    rp.add_argument("--rco-mask", default=None, help="optional RCO expert prune mask (.pt)")

    b = sub.add_parser("budget")
    b.add_argument("--d-out", type=int, required=True)
    b.add_argument("--d-in", type=int, required=True)
    b.add_argument("--experts", type=int, required=True)
    b.add_argument("--bpw", type=float, required=True)

    a = ap.parse_args(argv)
    if a.cmd == "convert":
        if a.workers:
            os.environ["LB_WORKERS"] = str(a.workers)
        st = convert(a.src, a.out, a.bpw, residual=a.residual, dense_out=a.dense_out, align=a.align, init_device=a.init_device)
        print(f"wrote {a.out}: {st['n_stacks']} expert stacks, {st['n_copied']} tensors copied, "
              f"{st['bytes_in']/1e9:.1f}GB -> {st['bytes_out']/1e9:.1f}GB", flush=True)
    elif a.cmd == "repack":
        st = repack(
            a.artifact,
            a.teacher,
            a.out,
            ple_type=a.ple_type,
            dense_type=a.dense_type,
            bpw=a.bpw,
            rco_mask=a.rco_mask,
            bitcos=a.bitcos,
            fold_bias=a.fold_bias,
            tq158_artifact=a.tq158_artifact,
            tq158_layers=a.tq158_layers,
            q4k_layers=a.q4k_layers,
            e8_layers=a.e8_layers,
            e8_format=a.e8_format,
            e8_group_size=a.e8_group_size,
            svdquant_rank=a.svdquant_rank,
            hybrid_plan=a.hybrid_plan,
            tier2_extras=a.tier2_extras,
            se_quant=a.se_quant,
            routers=a.routers,
            healed_fp32=a.healed_fp32,
            healed_cos_min=a.healed_cos_min,
            dense_quant=a.dense_quant,
            hc_quant=a.hc_quant,
        )
        print(
            f"wrote {a.out}: {st['layers']} layers, stacks={st['stack_counts']}, "
            f"folded_bias={st['folded_bias_stacks']}, {st['gb_out']:.3f} GiB",
            flush=True,
        )
    elif a.cmd == "budget":
        st = gm.budget(a.d_out, a.d_in, a.experts, a.bpw)
        print(st)


if __name__ == "__main__":
    main()
