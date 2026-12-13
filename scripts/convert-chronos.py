#!/usr/bin/env python3
"""Convert amazon/chronos-2 (HF safetensors) to GGUF for Llama."""
from __future__ import annotations

import re

_SUBLAYER = {0: "time_attn", 1: "group_attn", 2: "ffn"}


def map_tensor_name(src: str) -> str:
    """Map a Chronos-2 safetensors tensor name to its ggml name."""
    m = re.fullmatch(r"encoder\.block\.(\d+)\.layer\.([012])\.(.+)", src)
    if m:
        i, layer, rest = m.group(1), int(m.group(2)), m.group(3)
        sub = _SUBLAYER[layer]
        if rest == "layer_norm.weight":
            return f"blk.{i}.{sub}.norm.weight"
        if layer in (0, 1):
            mm = re.fullmatch(r"self_attention\.([qkvo])\.weight", rest)
            if mm:
                return f"blk.{i}.{sub}.{mm.group(1)}.weight"
        if layer == 2:
            mm = re.fullmatch(r"mlp\.(wi|wo)\.weight", rest)
            if mm:
                return f"blk.{i}.ffn.{mm.group(1)}.weight"
        raise KeyError(src)

    m = re.fullmatch(r"(input|output)_patch_embedding\.(hidden|output|residual)_layer\.(weight|bias)", src)
    if m:
        which = "input_embed" if m.group(1) == "input" else "output_embed"
        return f"{which}.{m.group(2)}.{m.group(3)}"

    if src == "encoder.final_layer_norm.weight":
        return "output_norm.weight"
    if src == "shared.weight":
        return "reg_embd.weight"

    raise KeyError(src)


def expected_source_names() -> list[str]:
    """The full set of 170 source tensor names in the released checkpoint."""
    names = ["shared.weight", "encoder.final_layer_norm.weight"]
    for which in ("input", "output"):
        for layer in ("hidden", "output", "residual"):
            names.append(f"{which}_patch_embedding.{layer}_layer.weight")
            names.append(f"{which}_patch_embedding.{layer}_layer.bias")
    for i in range(12):
        names.append(f"encoder.block.{i}.layer.0.layer_norm.weight")
        for x in "qkvo":
            names.append(f"encoder.block.{i}.layer.0.self_attention.{x}.weight")
        names.append(f"encoder.block.{i}.layer.1.layer_norm.weight")
        for x in "qkvo":
            names.append(f"encoder.block.{i}.layer.1.self_attention.{x}.weight")
        names.append(f"encoder.block.{i}.layer.2.layer_norm.weight")
        names.append(f"encoder.block.{i}.layer.2.mlp.wi.weight")
        names.append(f"encoder.block.{i}.layer.2.mlp.wo.weight")
    return names


import argparse  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / "gguf-py"))
from gguf import GGUFWriter  # noqa: E402
from safetensors.numpy import load_file  # noqa: E402

INSTANCE_NORM_EPS = 1e-5


def write_metadata(w: GGUFWriter, cfg: dict) -> None:
    cc = cfg.get("chronos_config", cfg)
    w.add_string("general.name", "chronos-2")
    w.add_uint32("chronos.d_model", int(cfg["d_model"]))
    w.add_uint32("chronos.block_count", int(cfg["num_layers"]))
    w.add_uint32("chronos.head_count", int(cfg["num_heads"]))
    w.add_uint32("chronos.d_kv", int(cfg["d_kv"]))
    w.add_uint32("chronos.d_ff", int(cfg["d_ff"]))
    w.add_float32("chronos.layer_norm_epsilon", float(cfg["layer_norm_epsilon"]))
    w.add_float32("chronos.instance_norm_eps", INSTANCE_NORM_EPS)
    w.add_float32("chronos.rope_theta", float(cfg.get("rope_theta", 10000.0)))
    w.add_uint32("chronos.input_patch_size", int(cc["input_patch_size"]))
    w.add_uint32("chronos.input_patch_stride", int(cc.get("input_patch_stride", cc["input_patch_size"])))
    w.add_uint32("chronos.output_patch_size", int(cc["output_patch_size"]))
    w.add_uint32("chronos.max_output_patches", int(cc["max_output_patches"]))
    w.add_uint32("chronos.context_length", int(cc["context_length"]))
    w.add_uint32("chronos.time_encoding_scale", int(cc["time_encoding_scale"]))
    q = [float(x) for x in cc["quantiles"]]
    w.add_uint32("chronos.num_quantiles", len(q))
    w.add_array("chronos.quantiles", q)
    w.add_bool("chronos.use_arcsinh", bool(cc["use_arcsinh"]))
    w.add_bool("chronos.use_reg_token", bool(cc.get("use_reg_token", True)))
    w.add_uint32("chronos.reg_token_id", int(cfg.get("reg_token_id", 1)))


def convert(input_safetensors: str, config_json: str, output_gguf: str) -> int:
    cfg = json.loads(Path(config_json).read_text())
    tensors = load_file(input_safetensors)  # dict[str, np.ndarray], all F32

    w = GGUFWriter(path=None, arch="chronos2")
    write_metadata(w, cfg)

    count = 0
    for src, arr in tensors.items():
        dst = map_tensor_name(src)  # raises KeyError on any unexpected name
        # NO transpose: PyTorch [out,in] row-major reinterprets as ggml [in,out].
        w.add_tensor(dst, np.ascontiguousarray(np.asarray(arr, dtype=np.float32)))
        count += 1

    w.write_header_to_file(Path(output_gguf))
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=True)
    w.close()
    return count


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert amazon/chronos-2 to GGUF")
    ap.add_argument("--input", required=True, help="path to model.safetensors")
    ap.add_argument("--config", required=True, help="path to config.json")
    ap.add_argument("--output", required=True, help="output .gguf path")
    args = ap.parse_args()
    n = convert(args.input, args.config, args.output)
    print(f"wrote {n} tensors to {args.output}")


if __name__ == "__main__":
    main()
