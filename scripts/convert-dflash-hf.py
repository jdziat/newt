#!/usr/bin/env python3
"""Convert z-lab DFlash / DFlash2 HuggingFace model to Llama GGUF format.

DFlash2 (upstream llama.cpp b10f9ca58, "local convolution + candidate selector"):
detected by the presence of candidate_selector tensors in the checkpoint.
Adds per-layer dynamic conv tensors, model-level selector tensors and the
dflash.conv_kernel_size / conv_group_size / selector_rank / selector_top_k keys.

Naming rule: this is the *dflash2-selector* architecture. It is unrelated to our
internal "DFlash v2" (persistent KV materialization), which every dflash GGUF
already is.
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

try:
    import safetensors.torch as st
    import torch
except ImportError:
    print("pip install safetensors torch")
    sys.exit(1)

try:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))
    import gguf
except ImportError:
    print("gguf-py not found, install it or run from repo root")
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Convert z-lab DFlash HF model to GGUF")
    parser.add_argument("--model-dir", required=True, help="Path to HF model directory")
    parser.add_argument("--output", required=True, help="Output GGUF path")
    parser.add_argument("--ftype", default="f32", choices=["f32", "f16"], help="Output type")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)

    # Load config
    with open(model_dir / "config.json") as f:
        cfg = json.load(f)

    dflash_cfg = cfg.get("dflash_config", {})
    n_layers = cfg["num_hidden_layers"]
    n_embd = cfg["hidden_size"]
    n_head = cfg["num_attention_heads"]
    n_head_kv = cfg["num_key_value_heads"]
    n_ff = cfg["intermediate_size"]
    head_dim = cfg.get("head_dim", n_embd // n_head)
    block_size = cfg.get("block_size", 16)
    norm_eps = cfg.get("rms_norm_eps", 1e-6)
    rope_theta = cfg.get("rope_theta", 10000000.0)
    target_layer_ids = dflash_cfg.get("target_layer_ids", [])
    mask_token_id = dflash_cfg.get("mask_token_id", 0)
    n_target_layers = cfg.get("num_target_layers", 48)
    vocab_size = cfg.get("vocab_size", 151936)

    print(f"DFlash model: {n_layers} layers, n_embd={n_embd}, n_head={n_head}, n_head_kv={n_head_kv}")
    print(f"  n_ff={n_ff}, head_dim={head_dim}, block_size={block_size}")
    print(f"  rope_theta={rope_theta}, norm_eps={norm_eps}")
    print(f"  target_layer_ids={target_layer_ids}, mask_token_id={mask_token_id}")

    # Load tensors
    tensors = st.load_file(str(model_dir / "model.safetensors"))
    print(f"  Loaded {len(tensors)} tensors")

    # Some releases prefix everything with "model." — strip it so one name map works.
    tensors = {
        (name[len("model."):] if name.startswith("model.") else name): t
        for name, t in tensors.items()
    }

    # ---- DFlash2 (selector) detection ----
    is_dflash2 = "candidate_selector.hidden_projection" in tensors
    conv_kernel_size = int(dflash_cfg.get("conv_kernel_size", 0))
    conv_group_size = int(dflash_cfg.get("conv_group_size", 0))
    selector_rank = int(dflash_cfg.get("selector_rank", 0))
    selector_top_k = int(dflash_cfg.get("selector_top_k", 0))

    if is_dflash2:
        if min(conv_kernel_size, conv_group_size, selector_rank, selector_top_k) <= 0:
            sys.exit("ERROR: DFlash2 checkpoint is missing conv/selector metadata in dflash_config")
        if n_embd % conv_group_size != 0:
            sys.exit(f"ERROR: hidden_size {n_embd} not divisible by conv_group_size {conv_group_size}")
        if n_embd < selector_top_k * (selector_top_k + 1):
            sys.exit(f"ERROR: hidden_size {n_embd} too small for selector lattice (top_k={selector_top_k})")
        print(f"  DFlash2: conv kernel={conv_kernel_size} group={conv_group_size} "
              f"selector rank={selector_rank} top_k={selector_top_k}")

    # RoPE weight layout. HF rope_is_neox_style=True (the default) means the weights
    # expect rotate-half (NeoX) application. Our C++ decoder applies ggml NORMAL
    # (interleaved-pair) RoPE, so NeoX-layout Q/K rows must be re-permuted to the
    # interleaved layout: new_row[2k] = old_row[k], new_row[2k+1] = old_row[k + hd/2].
    # rope_is_neox_style=False checkpoints are already interleaved — no permute.
    # Applied only for DFlash2 conversions to leave validated v1 conversions untouched.
    rope_is_neox_style = bool(cfg.get("rope_is_neox_style", True))
    permute_rope = is_dflash2 and rope_is_neox_style
    if is_dflash2:
        print(f"  rope_is_neox_style={rope_is_neox_style} -> "
              f"{'permuting q/k (+norms) NeoX->interleaved' if permute_rope else 'no rope permute'}")

    def neox_to_interleaved(t, hd):
        shape = t.shape
        return t.reshape(-1, 2, hd // 2, *shape[1:]).transpose(1, 2).reshape(shape)

    # Create GGUF writer
    gguf_writer = gguf.GGUFWriter(args.output, "dflash")

    # Metadata
    gguf_writer.add_uint32("dflash.n_feature_layers", len(target_layer_ids))
    gguf_writer.add_array("dflash.layer_indices", target_layer_ids)
    gguf_writer.add_uint32("dflash.hidden_size", n_embd)
    gguf_writer.add_uint32("dflash.n_head", n_head)
    gguf_writer.add_uint32("dflash.n_head_kv", n_head_kv)
    gguf_writer.add_uint32("dflash.n_ff", n_ff)
    gguf_writer.add_uint32("dflash.head_dim", head_dim)
    gguf_writer.add_float32("dflash.norm_eps", norm_eps)
    gguf_writer.add_float32("dflash.rope_theta", rope_theta)
    gguf_writer.add_uint32("dflash.n_decoder_layers", n_layers)
    gguf_writer.add_uint32("dflash.block_size", block_size)
    gguf_writer.add_uint32("dflash.mask_token_id", mask_token_id)
    gguf_writer.add_uint32("dflash.vocab_size", vocab_size)
    gguf_writer.add_bool("dflash.has_qk_norm", True)
    gguf_writer.add_bool("dflash.has_hidden_norm", True)
    gguf_writer.add_bool("dflash.zero_future_embs", True)
    gguf_writer.add_bool("dflash.causal_block", False)
    gguf_writer.add_float32("dflash.noise_prob", 0.0)

    # ---- DFlash2 metadata (keys mirror upstream {arch}.* names under our dflash.* prefix) ----
    if is_dflash2:
        gguf_writer.add_uint32("dflash.conv_kernel_size", conv_kernel_size)
        gguf_writer.add_uint32("dflash.conv_group_size", conv_group_size)
        gguf_writer.add_uint32("dflash.selector_rank", selector_rank)
        gguf_writer.add_uint32("dflash.selector_top_k", selector_top_k)

    # Output transforms (consumed directly by the selector; data-driven, usually absent for Qwen)
    output_multiplier = dflash_cfg.get("output_multiplier", cfg.get("output_multiplier"))
    if output_multiplier is not None:
        gguf_writer.add_float32("dflash.logit_scale", float(output_multiplier))
    softcap = dflash_cfg.get("final_logit_softcapping", cfg.get("final_logit_softcapping"))
    if softcap is not None and float(softcap) > 0:
        gguf_writer.add_float32("dflash.final_logit_softcapping", float(softcap))
    embedding_scale = dflash_cfg.get("input_embedding_scale", cfg.get("input_embedding_scale"))
    if embedding_scale is not None:
        # Unsupported in our runtime (we embed via the target's tok_embd, unscaled).
        # Written anyway so the loader can flag it loudly instead of silently mis-running.
        print(f"  WARNING: checkpoint carries input_embedding_scale={embedding_scale}; "
              "our runtime does NOT apply it — the loader will refuse unless it is 1.0")
        gguf_writer.add_float32("dflash.embedding_scale", float(embedding_scale))

    # Tensor name mapping: HF -> GGUF
    name_map = {
        "fc.weight": "dflash.fc.weight",
        "hidden_norm.weight": "dflash.hidden_norm.weight",
        "norm.weight": "dflash.output_norm.weight",
    }

    if is_dflash2:
        # basenames mirror upstream GGUF names ("selector_hidden.weight" etc.,
        # codebooks get ".weight" appended, conv base kernels carry no suffix)
        name_map.update({
            "candidate_selector.predecessor_codebook": "dflash.selector_predecessor.weight",
            "candidate_selector.successor_codebook": "dflash.selector_successor.weight",
            "candidate_selector.hidden_projection.weight": "dflash.selector_hidden.weight",
            "candidate_selector.hidden_projection": "dflash.selector_hidden.weight",
        })

    for i in range(n_layers):
        name_map.update({
            f"layers.{i}.input_layernorm.weight": f"dflash.decoder.blk.{i}.attn_norm.weight",
            f"layers.{i}.self_attn.q_proj.weight": f"dflash.decoder.blk.{i}.attn_q.weight",
            f"layers.{i}.self_attn.k_proj.weight": f"dflash.decoder.blk.{i}.attn_k.weight",
            f"layers.{i}.self_attn.v_proj.weight": f"dflash.decoder.blk.{i}.attn_v.weight",
            f"layers.{i}.self_attn.o_proj.weight": f"dflash.decoder.blk.{i}.attn_output.weight",
            f"layers.{i}.self_attn.q_norm.weight": f"dflash.decoder.blk.{i}.attn_q_norm.weight",
            f"layers.{i}.self_attn.k_norm.weight": f"dflash.decoder.blk.{i}.attn_k_norm.weight",
            f"layers.{i}.post_attention_layernorm.weight": f"dflash.decoder.blk.{i}.ffn_norm.weight",
            f"layers.{i}.mlp.gate_proj.weight": f"dflash.decoder.blk.{i}.ffn_gate.weight",
            f"layers.{i}.mlp.up_proj.weight": f"dflash.decoder.blk.{i}.ffn_up.weight",
            f"layers.{i}.mlp.down_proj.weight": f"dflash.decoder.blk.{i}.ffn_down.weight",
        })
        if is_dflash2:
            name_map.update({
                f"layers.{i}.attention_conv.base_kernel": f"dflash.decoder.blk.{i}.attn_conv_base",
                f"layers.{i}.attention_conv.kernel_projection": f"dflash.decoder.blk.{i}.attn_conv_proj.weight",
                f"layers.{i}.mlp_conv.base_kernel": f"dflash.decoder.blk.{i}.ffn_conv_base",
                f"layers.{i}.mlp_conv.kernel_projection": f"dflash.decoder.blk.{i}.ffn_conv_proj.weight",
            })

    # Convert and write tensors
    out_type = gguf.GGMLQuantizationType.F32 if args.ftype == "f32" else gguf.GGMLQuantizationType.F16

    rope_permute_suffixes = (
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.q_norm.weight",
        "self_attn.k_norm.weight",
    )

    for hf_name, tensor in sorted(tensors.items()):
        gguf_name = name_map.get(hf_name)
        if gguf_name is None:
            print(f"  WARNING: unmapped tensor '{hf_name}', skipping")
            continue

        if permute_rope and hf_name.endswith(rope_permute_suffixes):
            tensor = neox_to_interleaved(tensor, head_dim)
            print(f"  (rope NeoX->interleaved permute on {hf_name})")

        data = tensor.float().numpy()
        print(f"  {hf_name} -> {gguf_name} {list(data.shape)}")

        if args.ftype == "f16" and data.ndim >= 2:
            gguf_writer.add_tensor(gguf_name, data, raw_dtype=gguf.GGMLQuantizationType.F16)
        else:
            gguf_writer.add_tensor(gguf_name, data)

    gguf_writer.write_header_to_file()
    gguf_writer.write_kv_data_to_file()
    gguf_writer.write_tensors_to_file()
    gguf_writer.close()

    print(f"\nWrote GGUF to {args.output}")


if __name__ == "__main__":
    main()
