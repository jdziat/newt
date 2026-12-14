#!/usr/bin/env python3
"""LittleBit 1-bit conversion, repacking, and inspection for Lightricks/LTX-2.5.

Converts a dense/quantized LTX-2.5 DiT GGUF (or official Diffusers/ComfyUI
safetensors) into a LittleBit 1-bit GGUF loadable natively by `llama-ltx2`:

  - Factorizes all 28 large 2D linear projections per AV transformer block
    (6 attention modules x 4 linears + video/audio FF x 2 linears), and
    optionally the 8-layer video & audio embeddings connectors
    (`--include-connectors`).
  - Keeps tiny / high-sensitivity tensors exact: `to_gate_logits`, `q_norm`,
    `k_norm`, `patchify_proj`, `audio_patchify_proj`, `proj_out`,
    `audio_proj_out`, all 8 `*_adaln_single`, all `scale_shift_table*`,
    `learnable_registers`, `keyframes_abs_pos_embedding`, all biases, and any
    embedded `msr.*` tensors.
  - Supports GPU/CPU batched Dual-SVID (`--init-device auto|cuda|cpu`), RCO
    mixed-BPW schedules (`--bpw-schedule`), integer activation rounding
    (`--act-bits 16|8|6|4`), continuous latents export (`--save-latents` for
    native `llama-ltx2-train`), and exact-reconstruction dense export
    (`--dense-out` for C++ forward parity verification).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, "..", ".."))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)
if os.path.join(_REPO_ROOT, "gguf-py") not in sys.path:
    sys.path.insert(1, os.path.join(_REPO_ROOT, "gguf-py"))

import gguf  # noqa: E402
import littlebit as lb  # noqa: E402


# 28 large linear projections per LTX-2.5 AV transformer block:
#   attn1 / attn2 / audio_attn1 / audio_attn2 / audio_to_video_attn / video_to_audio_attn
#   x {to_q, to_k, to_v, to_out.0}  +  {ff, audio_ff} x {net.0.proj, net.2}
LTX25_BLOCK_LINEAR_RE = re.compile(
    r"^transformer_blocks\.(?P<block>\d+)\."
    r"(?:(?:attn1|attn2|audio_attn1|audio_attn2|audio_to_video_attn|video_to_audio_attn)"
    r"\.(?:to_q|to_k|to_v|to_out\.0)"
    r"|(?:ff|audio_ff)\.(?:net\.0\.proj|net\.2))\.weight$"
)

LTX25_CONNECTOR_LINEAR_RE = re.compile(
    r"^(?:video|audio)_embeddings_connector\.transformer_1d_blocks\.(?P<block>\d+)\."
    r"(?:attn1\.(?:to_q|to_k|to_v|to_out\.0)|ff\.(?:net\.0\.proj|net\.2))\.weight$"
)

# Canonical Diffusers/ComfyUI -> Llama GGUF tensor name rules for official LTX-2.5 safetensors.
_PREFIX_STRIPS = ("model.diffusion_model.", "transformer.", "diffusion_model.")
_EXACT_PREFIX_RENAMES = (
    ("proj_in.", "patchify_proj."),
    ("audio_proj_in.", "audio_patchify_proj."),
    ("time_embed.", "adaln_single."),
    ("audio_time_embed.", "audio_adaln_single."),
    ("prompt_adaln.", "prompt_adaln_single."),
    ("audio_prompt_adaln.", "audio_prompt_adaln_single."),
    ("av_cross_attn_video_scale_shift.", "av_ca_video_scale_shift_adaln_single."),
    ("av_cross_attn_video_a2v_gate.", "av_ca_a2v_gate_adaln_single."),
    ("av_cross_attn_audio_scale_shift.", "av_ca_audio_scale_shift_adaln_single."),
    ("av_cross_attn_audio_v2a_gate.", "av_ca_v2a_gate_adaln_single."),
    ("video_connector.", "video_embeddings_connector."),
    ("audio_connector.", "audio_embeddings_connector."),
)


def canonicalize_ltx25_name(raw_name: str) -> str:
    """Map official Diffusers / ComfyUI LTX-2.5 tensor names to Llama GGUF names."""
    name = raw_name
    for pref in _PREFIX_STRIPS:
        if name.startswith(pref):
            name = name[len(pref):]
            break
    for old, new in _EXACT_PREFIX_RENAMES:
        if name.startswith(old):
            name = new + name[len(old):]
            break
    name = name.replace("embeddings_connector.transformer_blocks.", "embeddings_connector.transformer_1d_blocks.")
    name = name.replace(".norm_q.", ".q_norm.")
    name = name.replace(".norm_k.", ".k_norm.")
    name = name.replace(".video_a2v_cross_attn_scale_shift_table", ".scale_shift_table_a2v_ca_video")
    name = name.replace(".audio_a2v_cross_attn_scale_shift_table", ".scale_shift_table_a2v_ca_audio")
    return name


def is_ltx25_target_linear(name: str, include_connectors: bool = False) -> bool:
    if LTX25_BLOCK_LINEAR_RE.match(name):
        return True
    if include_connectors and LTX25_CONNECTOR_LINEAR_RE.match(name):
        return True
    return False


def block_index_of(name: str) -> Optional[int]:
    m = LTX25_BLOCK_LINEAR_RE.match(name)
    if m:
        return int(m.group("block"))
    return None


def _resolve_init_device(init_device: str) -> str:
    if init_device == "auto":
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"
    return init_device


def _dequantize_gguf_tensor(t) -> np.ndarray:
    if t.tensor_type in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
        return np.asarray(t.data, dtype=np.float32)
    return gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)


def _copy_kv(reader: gguf.GGUFReader, writer: gguf.GGUFWriter, skip_keys: set[str] | None = None) -> None:
    skip = skip_keys or set()
    for field in reader.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF.") or field.name in skip:
            continue
        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), val_type, sub_type=sub_type)


def _factorize_matrix(
    w_f32: np.ndarray,
    bpw: float,
    residual: bool,
    rank_align: Optional[int],
    init_device: str,
    return_latents: bool = False,
) -> Dict[str, Any]:
    """Factorize a 2D weight matrix [d_out, d_in] using GPU or CPU Dual-SVID."""
    w_copy = np.array(w_f32, dtype=np.float32, copy=True)
    d_out, d_in = w_copy.shape
    r = lb.rank_for_bpw(bpw, d_out, d_in, residual=residual, align=rank_align)
    raw = lb.factorize(w_copy, r, residual=residual, latent=return_latents, device=init_device)

    def _norm(p: Dict[str, Any]) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "u": np.asarray(p["u_sign"], dtype=np.int8),
            "v": np.asarray(p["v_sign"], dtype=np.int8),
            "h": np.asarray(p["h"], dtype=np.float32),
            "g": np.asarray(p["g"], dtype=np.float32),
            "l": np.asarray(p["l"], dtype=np.float32),
        }
        if return_latents and "u_lat" in p and "v_lat" in p:
            d["u_lat"] = np.asarray(p["u_lat"], dtype=np.float32)
            d["v_lat"] = np.asarray(p["v_lat"], dtype=np.float32)
        return d

    out: Dict[str, Any] = {"primary": _norm(raw)}
    if residual and "res" in raw and raw["res"] is not None:
        out["residual"] = _norm(raw["res"])
    return out


def _pack_path_tensors(name: str, tag: str, path: Dict[str, Any]) -> list[tuple[str, np.ndarray, gguf.GGMLQuantizationType]]:
    u_packed = path["u_packed"] if "u_packed" in path else lb.pack_signs(path["u"])
    v_packed = path["v_packed"] if "v_packed" in path else lb.pack_signs(path["v"])
    h = np.asarray(path["h"], dtype=np.float16)
    g = np.asarray(path["g"], dtype=np.float16)
    l = np.asarray(path["l"], dtype=np.float16)
    return [
        (f"{name}.{tag}.u_sign", np.ascontiguousarray(u_packed, dtype=np.int8), gguf.GGMLQuantizationType.I8),
        (f"{name}.{tag}.v_sign", np.ascontiguousarray(v_packed, dtype=np.int8), gguf.GGMLQuantizationType.I8),
        (f"{name}.{tag}.h", np.ascontiguousarray(h, dtype=np.float16), gguf.GGMLQuantizationType.F16),
        (f"{name}.{tag}.g", np.ascontiguousarray(g, dtype=np.float16), gguf.GGMLQuantizationType.F16),
        (f"{name}.{tag}.l", np.ascontiguousarray(l, dtype=np.float16), gguf.GGMLQuantizationType.F16),
    ]


def _reconstruct_from_factors(factors: Dict[str, Any]) -> np.ndarray:
    def _rec_path(p: Dict[str, Any]) -> np.ndarray:
        h = np.asarray(p["h"], dtype=np.float16).astype(np.float32)
        g = np.asarray(p["g"], dtype=np.float16).astype(np.float32)
        l = np.asarray(p["l"], dtype=np.float16).astype(np.float32)
        r = len(l)
        if "u_packed" in p:
            u = lb.unpack_signs(p["u_packed"], r).astype(np.float32)
            v = lb.unpack_signs(p["v_packed"], r).astype(np.float32)
        else:
            u = np.asarray(p["u"], dtype=np.float32)
            v = np.asarray(p["v"], dtype=np.float32)
        return (h[:, None] * u) @ (l[:, None] * v.T) * g[None, :]

    w = _rec_path(factors["primary"])
    if "residual" in factors and factors["residual"] is not None:
        w = w + _rec_path(factors["residual"])
    return w.astype(np.float32)


def _load_bpw_schedule(path: Optional[str]) -> Dict[str, float]:
    if not path:
        return {}
    raw = json.loads(Path(path).read_text())
    if isinstance(raw, dict):
        if "bpw_by_layer" in raw:
            raw = raw["bpw_by_layer"]
        elif "layers" in raw:
            raw = raw["layers"]
    return {str(k): float(v) for k, v in raw.items()}


def convert_gguf_to_littlebit(
    in_path: str,
    out_path: str,
    bpw: float = 1.0,
    residual: bool = True,
    rank_align: Optional[int] = None,
    act_bits: int = 16,
    include_connectors: bool = False,
    init_device: str = "auto",
    bpw_schedule: Optional[Dict[str, float]] = None,
    factors_for: Optional[Callable[[str], Optional[Dict[str, Any]]]] = None,
    dense_out: Optional[str] = None,
    save_latents: Optional[str] = None,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Convert a dense/quantized LTX-2.5 GGUF into a LittleBit 1-bit GGUF."""
    if act_bits not in (4, 6, 8, 16):
        raise ValueError(f"act_bits must be 4, 6, 8, or 16, got {act_bits}")
    device = _resolve_init_device(init_device)
    reader = gguf.GGUFReader(in_path)
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = str(arch_field.contents()) if arch_field is not None else "ltxv"

    writer = gguf.GGUFWriter(out_path, arch)
    _copy_kv(reader, writer, skip_keys={"littlebit.format_version", "littlebit.format_minor", "littlebit.bpw", "littlebit.act_bits"})
    writer.add_uint32("littlebit.format_version", 1)
    writer.add_float32("littlebit.bpw", float(bpw))
    if act_bits < 16:
        writer.add_uint32("littlebit.format_minor", 1)
        writer.add_uint32("littlebit.act_bits", int(act_bits))

    dense_writer = None
    if dense_out:
        dense_writer = gguf.GGUFWriter(dense_out, arch)
        _copy_kv(reader, dense_writer)

    lat_writer = None
    if save_latents:
        lat_writer = gguf.GGUFWriter(save_latents, "ltx2-lbqat-latents")
        lat_writer.add_float32("lbqat.bpw", float(bpw))
        lat_writer.add_bool("lbqat.residual", bool(residual))

    sched = bpw_schedule or {}
    t0 = time.time()
    n_factored = 0
    n_kept = 0
    bytes_in_factored = 0
    bytes_out_factored = 0
    total_elems_factored = 0
    rel_errors: list[float] = []

    for tensor in reader.tensors:
        name = tensor.name
        shape_py = tuple(int(x) for x in reversed(tensor.shape))
        is_target = is_ltx25_target_linear(name, include_connectors=include_connectors) and len(shape_py) == 2

        custom = factors_for(name) if factors_for is not None else None
        if not is_target and custom is None:
            writer.add_tensor(name, tensor.data, raw_shape=shape_py, raw_dtype=tensor.tensor_type)
            if dense_writer is not None:
                dense_writer.add_tensor(name, tensor.data, raw_shape=shape_py, raw_dtype=tensor.tensor_type)
            n_kept += 1
            continue

        w_f32 = _dequantize_gguf_tensor(tensor).reshape(shape_py)
        d_out, d_in = w_f32.shape
        blk = block_index_of(name)
        layer_bpw = sched.get(name, sched.get(str(blk), bpw)) if blk is not None else sched.get(name, bpw)

        if custom is not None:
            factors = custom
        else:
            factors = _factorize_matrix(
                w_f32,
                bpw=layer_bpw,
                residual=residual,
                rank_align=rank_align,
                init_device=device,
                return_latents=(lat_writer is not None),
            )

        for tname, arr, dtype in _pack_path_tensors(name, "lb", factors["primary"]):
            writer.add_tensor(tname, arr, raw_dtype=dtype)
            bytes_out_factored += arr.nbytes
        if "residual" in factors and factors["residual"] is not None:
            for tname, arr, dtype in _pack_path_tensors(name, "lb_res", factors["residual"]):
                writer.add_tensor(tname, arr, raw_dtype=dtype)
                bytes_out_factored += arr.nbytes

        if lat_writer is not None:
            for tag, pkey in (("lb", "primary"), ("lb_res", "residual")):
                if pkey not in factors or factors[pkey] is None:
                    continue
                p = factors[pkey]
                u_l = np.asarray(p.get("u_lat", p["u"]), dtype=np.float32)
                v_l = np.asarray(p.get("v_lat", p["v"]), dtype=np.float32)
                lat_writer.add_tensor(f"{name}.{tag}.u", np.ascontiguousarray(u_l, dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
                lat_writer.add_tensor(f"{name}.{tag}.v", np.ascontiguousarray(v_l, dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
                lat_writer.add_tensor(f"{name}.{tag}.h", np.ascontiguousarray(p["h"], dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
                lat_writer.add_tensor(f"{name}.{tag}.g", np.ascontiguousarray(p["g"], dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)
                lat_writer.add_tensor(f"{name}.{tag}.l", np.ascontiguousarray(p["l"], dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

        w_rec = _reconstruct_from_factors(factors)
        if dense_writer is not None:
            dense_writer.add_tensor(name, np.ascontiguousarray(w_rec, dtype=np.float32), raw_dtype=gguf.GGMLQuantizationType.F32)

        denom = float(np.linalg.norm(w_f32))
        if denom > 0.0:
            rel_errors.append(float(np.linalg.norm(w_f32 - w_rec)) / denom)
        bytes_in_factored += int(tensor.n_bytes)
        total_elems_factored += d_out * d_in
        n_factored += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    if dense_writer is not None:
        dense_writer.write_header_to_file()
        dense_writer.write_kv_data_to_file()
        dense_writer.write_tensors_to_file()
        dense_writer.close()

    if lat_writer is not None:
        lat_writer.write_header_to_file()
        lat_writer.write_kv_data_to_file()
        lat_writer.write_tensors_to_file()
        lat_writer.close()

    stored_bpw = (8.0 * bytes_out_factored / total_elems_factored) if total_elems_factored > 0 else 0.0
    stats = {
        "n_factored": n_factored,
        "n_kept": n_kept,
        "bytes_in_factored": bytes_in_factored,
        "bytes_out_factored": bytes_out_factored,
        "stored_bpw": stored_bpw,
        "mean_rel_err": float(np.mean(rel_errors)) if rel_errors else 0.0,
        "elapsed_s": time.time() - t0,
        "device": device,
    }
    log(
        f"[ltx25-littlebit] factored {n_factored} linears (kept {n_kept} exact) on {device}: "
        f"{bytes_in_factored / 1e6:.2f} MB -> {bytes_out_factored / 1e6:.2f} MB "
        f"(stored {stored_bpw:.4f} bpw, mean rel err {stats['mean_rel_err']:.4f}) in {stats['elapsed_s']:.1f}s"
    )
    return stats


def load_trained_factors(ckpt_path: str) -> Dict[str, Dict[str, Any]]:
    """Load trained LittleBit factors from either a Python `factors.pt` or a native GGUF latents/ckpt file."""
    p = Path(ckpt_path)
    if p.suffix == ".gguf":
        reader = gguf.GGUFReader(str(p))
        by_name = {t.name: t for t in reader.tensors}
        out: Dict[str, Dict[str, Any]] = {}
        for tname in by_name:
            if not tname.endswith(".lb.h"):
                continue
            base = tname[: -len(".lb.h")]
            entry: Dict[str, Any] = {}
            for pkey, tag in (("primary", "lb"), ("residual", "lb_res")):
                if f"{base}.{tag}.h" not in by_name:
                    continue
                tu = by_name[f"{base}.{tag}.u"]
                tv = by_name[f"{base}.{tag}.v"]
                th = by_name[f"{base}.{tag}.h"]
                tg = by_name[f"{base}.{tag}.g"]
                tl = by_name[f"{base}.{tag}.l"]
                h = _dequantize_gguf_tensor(th).reshape(-1)
                g = _dequantize_gguf_tensor(tg).reshape(-1)
                l = _dequantize_gguf_tensor(tl).reshape(-1)
                if tu.tensor_type == gguf.GGMLQuantizationType.I8:
                    u_shape = tuple(int(x) for x in reversed(tu.shape))
                    v_shape = tuple(int(x) for x in reversed(tv.shape))
                    entry[pkey] = {
                        "u_packed": np.asarray(tu.data, dtype=np.int8).reshape(u_shape),
                        "v_packed": np.asarray(tv.data, dtype=np.int8).reshape(v_shape),
                        "h": h,
                        "g": g,
                        "l": l,
                    }
                else:
                    u_shape = tuple(int(x) for x in reversed(tu.shape))
                    v_shape = tuple(int(x) for x in reversed(tv.shape))
                    u_f = _dequantize_gguf_tensor(tu).reshape(u_shape)
                    v_f = _dequantize_gguf_tensor(tv).reshape(v_shape)
                    entry[pkey] = {
                        "u": np.where(u_f >= 0.0, 1, -1).astype(np.int8),
                        "v": np.where(v_f >= 0.0, 1, -1).astype(np.int8),
                        "h": h,
                        "g": g,
                        "l": l,
                    }
            out[base] = entry
        return out

    import torch
    blob = torch.load(str(p), map_location="cpu", weights_only=False)
    raw_factors = blob.get("factors", blob)
    out = {}
    for base, rec in raw_factors.items():
        if not isinstance(rec, dict) or "primary" not in rec:
            continue
        entry = {}
        for pkey in ("primary", "residual"):
            if pkey not in rec or rec[pkey] is None:
                continue
            rp = rec[pkey]
            if "u_packed" in rp:
                entry[pkey] = {
                    "u_packed": rp["u_packed"].cpu().numpy().astype(np.int8) if torch.is_tensor(rp["u_packed"]) else np.asarray(rp["u_packed"], dtype=np.int8),
                    "v_packed": rp["v_packed"].cpu().numpy().astype(np.int8) if torch.is_tensor(rp["v_packed"]) else np.asarray(rp["v_packed"], dtype=np.int8),
                    "h": rp["h"].float().cpu().numpy() if torch.is_tensor(rp["h"]) else np.asarray(rp["h"], dtype=np.float32),
                    "g": rp["g"].float().cpu().numpy() if torch.is_tensor(rp["g"]) else np.asarray(rp["g"], dtype=np.float32),
                    "l": rp["l"].float().cpu().numpy() if torch.is_tensor(rp["l"]) else np.asarray(rp["l"], dtype=np.float32),
                }
            else:
                u_t = rp.get("u_lat", rp["u"])
                v_t = rp.get("v_lat", rp["v"])
                u_arr = u_t.float().cpu().numpy() if torch.is_tensor(u_t) else np.asarray(u_t, dtype=np.float32)
                v_arr = v_t.float().cpu().numpy() if torch.is_tensor(v_t) else np.asarray(v_t, dtype=np.float32)
                entry[pkey] = {
                    "u": np.where(u_arr >= 0.0, 1, -1).astype(np.int8),
                    "v": np.where(v_arr >= 0.0, 1, -1).astype(np.int8),
                    "h": rp["h"].float().cpu().numpy() if torch.is_tensor(rp["h"]) else np.asarray(rp["h"], dtype=np.float32),
                    "g": rp["g"].float().cpu().numpy() if torch.is_tensor(rp["g"]) else np.asarray(rp["g"], dtype=np.float32),
                    "l": rp["l"].float().cpu().numpy() if torch.is_tensor(rp["l"]) else np.asarray(rp["l"], dtype=np.float32),
                }
        out[canonicalize_ltx25_name(base)] = entry
    return out


def inspect_gguf(path: str) -> Dict[str, Any]:
    reader = gguf.GGUFReader(path)
    arch_field = reader.get_field(gguf.Keys.General.ARCHITECTURE)
    arch = str(arch_field.contents()) if arch_field is not None else ""
    cfg_field = reader.get_field("config")
    cfg = json.loads(str(cfg_field.contents())) if cfg_field is not None else {}
    lb_bases = set()
    lb_res_bases = set()
    total_bytes = 0
    lb_bytes = 0
    for t in reader.tensors:
        total_bytes += int(t.n_bytes)
        if t.name.endswith(".lb.u_sign"):
            lb_bases.add(t.name[: -len(".lb.u_sign")])
        elif t.name.endswith(".lb_res.u_sign"):
            lb_res_bases.add(t.name[: -len(".lb_res.u_sign")])
        if ".lb." in t.name or ".lb_res." in t.name:
            lb_bytes += int(t.n_bytes)
    act_f = reader.get_field("littlebit.act_bits")
    bpw_f = reader.get_field("littlebit.bpw")
    return {
        "path": path,
        "architecture": arch,
        "n_tensors": len(reader.tensors),
        "n_littlebit_linears": len(lb_bases),
        "n_littlebit_residual": len(lb_res_bases),
        "act_bits": int(act_f.contents()) if act_f is not None else 16,
        "declared_bpw": float(bpw_f.contents()) if bpw_f is not None else None,
        "total_bytes": total_bytes,
        "littlebit_bytes": lb_bytes,
        "num_layers": cfg.get("transformer", {}).get("num_layers"),
    }


def convert_safetensors_to_gguf(
    safetensors_paths: list[str],
    out_path: str,
    config_json: Optional[str] = None,
    littlebit_bpw: Optional[float] = None,
    residual: bool = True,
    rank_align: Optional[int] = 8,
    act_bits: int = 16,
    include_connectors: bool = False,
    init_device: str = "auto",
    bpw_schedule: Optional[Dict[str, float]] = None,
    out_dtype: str = "bf16",
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Stream official Lightricks/LTX-2.5 safetensors (single-file ComfyUI or Diffusers shards)
    directly to a Llama `ltxv` GGUF (either dense BF16/F16/F32 or LittleBit 1-bit)."""
    import torch
    from safetensors import safe_open

    if act_bits not in (4, 6, 8, 16):
        raise ValueError(f"act_bits must be 4, 6, 8, or 16, got {act_bits}")
    device = _resolve_init_device(init_device) if littlebit_bpw is not None else "cpu"
    dtype_map = {
        "f32": gguf.GGMLQuantizationType.F32,
        "f16": gguf.GGMLQuantizationType.F16,
        "bf16": gguf.GGMLQuantizationType.BF16,
    }
    if out_dtype not in dtype_map:
        raise ValueError(f"out_dtype must be f32, f16, or bf16, got {out_dtype}")

    cfg_str: Optional[str] = None
    if config_json:
        cfg_str = Path(config_json).read_text()
    else:
        for sp in safetensors_paths:
            with safe_open(sp, framework="pt") as f:
                meta = f.metadata() or {}
                if "config" in meta:
                    cfg_str = meta["config"]
                    break
    if not cfg_str:
        raise ValueError("No config JSON found in safetensors metadata and --config-json was not provided")

    writer = gguf.GGUFWriter(out_path, "ltxv")
    writer.add_string("config", cfg_str)
    if littlebit_bpw is not None:
        writer.add_uint32("littlebit.format_version", 1)
        writer.add_float32("littlebit.bpw", float(littlebit_bpw))
        if act_bits < 16:
            writer.add_uint32("littlebit.format_minor", 1)
            writer.add_uint32("littlebit.act_bits", int(act_bits))

    sched = bpw_schedule or {}
    seen: set[str] = set()
    n_factored = 0
    n_kept = 0
    for sp in safetensors_paths:
        with safe_open(sp, framework="pt") as f:
            for raw_name in f.keys():
                if raw_name.startswith(("video_text_proj_in.", "audio_text_proj_in.")):
                    continue
                name = canonicalize_ltx25_name(raw_name)
                if name in seen:
                    continue
                seen.add(name)
                ten = f.get_tensor(raw_name)
                is_target = (
                    littlebit_bpw is not None
                    and ten.ndim == 2
                    and is_ltx25_target_linear(name, include_connectors=include_connectors)
                )
                if is_target:
                    w_f32 = ten.float().cpu().numpy()
                    blk = block_index_of(name)
                    layer_bpw = sched.get(name, sched.get(str(blk), littlebit_bpw)) if blk is not None else sched.get(name, littlebit_bpw)
                    factors = _factorize_matrix(
                        w_f32, bpw=layer_bpw, residual=residual, rank_align=rank_align, init_device=device
                    )
                    for tname, arr, dt in _pack_path_tensors(name, "lb", factors["primary"]):
                        writer.add_tensor(tname, arr, raw_dtype=dt)
                    if "residual" in factors and factors["residual"] is not None:
                        for tname, arr, dt in _pack_path_tensors(name, "lb_res", factors["residual"]):
                            writer.add_tensor(tname, arr, raw_dtype=dt)
                    n_factored += 1
                else:
                    keep_f32 = (
                        ten.ndim == 1
                        or name.endswith("scale_shift_table")
                        or "scale_shift_table_a2v" in name
                        or name.endswith("learnable_registers")
                        or name == "keyframes_abs_pos_embedding"
                    )
                    if keep_f32 or out_dtype == "f32":
                        arr = np.ascontiguousarray(ten.float().cpu().numpy(), dtype=np.float32)
                        writer.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F32)
                    elif out_dtype == "f16":
                        arr = np.ascontiguousarray(ten.to(torch.float16).cpu().numpy(), dtype=np.float16)
                        writer.add_tensor(name, arr, raw_dtype=gguf.GGMLQuantizationType.F16)
                    else:
                        arr = np.ascontiguousarray(ten.to(torch.bfloat16).view(torch.uint16).cpu().numpy(), dtype=np.uint16)
                        writer.add_tensor(name, arr, raw_shape=tuple(ten.shape), raw_dtype=gguf.GGMLQuantizationType.BF16)
                    n_kept += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    log(f"[ltx25-safetensors] wrote {out_path} ({n_factored} LittleBit, {n_kept} exact)")
    return {"n_factored": n_factored, "n_kept": n_kept, "out_path": out_path}


def main(argv: Optional[list[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("convert", help="Convert a dense LTX-2.5 DiT GGUF to a LittleBit 1-bit GGUF")
    c.add_argument("--dense-gguf", required=True, help="Input dense/quantized LTX-2.5 DiT GGUF")
    c.add_argument("--out", required=True, help="Output LittleBit 1-bit LTX-2.5 GGUF")
    c.add_argument("--bpw", type=float, default=1.0, help="Target bits per weight (default: 1.0)")
    c.add_argument("--no-residual", action="store_true", help="Disable dual-path residual factor")
    c.add_argument("--rank-align", type=int, default=8, help="Round rank down to a multiple of N (default: 8)")
    c.add_argument("--act-bits", type=int, default=16, choices=(4, 6, 8, 16), help="Runtime activation bits (default: 16)")
    c.add_argument("--include-connectors", action="store_true", help="Also LittleBit-factorize connector linears")
    c.add_argument("--init-device", default="auto", choices=("auto", "cuda", "cpu"), help="Device for Dual-SVID init")
    c.add_argument("--bpw-schedule", default=None, help="Optional JSON mapping block index or tensor name -> bpw")
    c.add_argument("--dense-out", default=None, help="Optional F32 dense-reconstruction GGUF for parity verification")
    c.add_argument("--save-latents", default=None, help="Optional continuous F32 latents GGUF for llama-ltx2-train")

    r = sub.add_parser("repack", help="Repack trained LTX-2.5 LittleBit QAT factors into a deployable GGUF")
    r.add_argument("--dense-gguf", required=True, help="Base dense LTX-2.5 DiT GGUF (metadata + exact non-factored tensors)")
    r.add_argument("--ckpt", required=True, help="Trained factors.pt or native ckpt.gguf")
    r.add_argument("--out", required=True, help="Output deployable LittleBit LTX-2.5 GGUF")
    r.add_argument("--bpw", type=float, default=1.0)
    r.add_argument("--act-bits", type=int, default=16, choices=(4, 6, 8, 16))
    r.add_argument("--dense-out", default=None)

    i = sub.add_parser("inspect", help="Inspect a dense or LittleBit LTX-2.5 GGUF")
    i.add_argument("path", help="GGUF path")

    s = sub.add_parser("convert-safetensors", help="Convert official Lightricks/LTX-2.5 safetensors to dense or LittleBit GGUF")
    s.add_argument("--safetensors", nargs="+", required=True, help="One or more LTX-2.5 DiT/connector safetensors files")
    s.add_argument("--config-json", default=None, help="Path to LTX-2.5 config JSON (if not in safetensors metadata)")
    s.add_argument("--out", required=True, help="Output Llama ltxv GGUF")
    s.add_argument("--bpw", type=float, default=None, help="If set, convert directly to LittleBit 1-bit at this BPW")
    s.add_argument("--no-residual", action="store_true")
    s.add_argument("--rank-align", type=int, default=8)
    s.add_argument("--act-bits", type=int, default=16, choices=(4, 6, 8, 16))
    s.add_argument("--include-connectors", action="store_true")
    s.add_argument("--init-device", default="auto", choices=("auto", "cuda", "cpu"))
    s.add_argument("--bpw-schedule", default=None)
    s.add_argument("--out-dtype", default="bf16", choices=("f32", "f16", "bf16"))

    args = ap.parse_args(argv)
    if args.cmd == "convert":
        convert_gguf_to_littlebit(
            in_path=args.dense_gguf,
            out_path=args.out,
            bpw=args.bpw,
            residual=not args.no_residual,
            rank_align=args.rank_align,
            act_bits=args.act_bits,
            include_connectors=args.include_connectors,
            init_device=args.init_device,
            bpw_schedule=_load_bpw_schedule(args.bpw_schedule),
            dense_out=args.dense_out,
            save_latents=args.save_latents,
        )
    elif args.cmd == "repack":
        trained = load_trained_factors(args.ckpt)
        if not trained:
            raise SystemExit(f"No LittleBit factors found in {args.ckpt}")
        convert_gguf_to_littlebit(
            in_path=args.dense_gguf,
            out_path=args.out,
            bpw=args.bpw,
            residual=any("residual" in v for v in trained.values()),
            act_bits=args.act_bits,
            include_connectors=any("embeddings_connector" in k for k in trained),
            factors_for=lambda nm: trained.get(nm),
            dense_out=args.dense_out,
        )
    elif args.cmd == "inspect":
        print(json.dumps(inspect_gguf(args.path), indent=2))
    elif args.cmd == "convert-safetensors":
        convert_safetensors_to_gguf(
            safetensors_paths=args.safetensors,
            out_path=args.out,
            config_json=args.config_json,
            littlebit_bpw=args.bpw,
            residual=not args.no_residual,
            rank_align=args.rank_align,
            act_bits=args.act_bits,
            include_connectors=args.include_connectors,
            init_device=args.init_device,
            bpw_schedule=_load_bpw_schedule(args.bpw_schedule),
            out_dtype=args.out_dtype,
        )


if __name__ == "__main__":
    main()
