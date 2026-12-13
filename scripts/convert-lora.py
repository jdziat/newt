#!/usr/bin/env python3
"""
Convert LoRA safetensors to Llama GGUF format.

Reads a LoRA safetensors file (A1111 or diffusers format) and writes
a GGUF file with proper tensor naming and metadata for llama_lora_load().

The loader expects tensor pairs:
  - {base_name}.lora_a / {base_name}.lora_b

Tensor base names must match model tensor names in the diffusion.unet.* namespace.

For --arch krea2 the base names are the Krea-2 checkpoint tensor names
(blocks.N.attn.wq.weight, txtfusion.refiner_blocks.N.mlp.up.weight, ...) that the
krea2 DiT registers at load time.

For --arch ltx25 they are the LTX-2.5 DiT tensor names
(transformer_blocks.N.attn1.to_q.weight, ...) that ltx2_load registers.

Usage:
    python scripts/convert-lora.py --input lora.safetensors --output lora.gguf
    python scripts/convert-lora.py --arch krea2 -i style.safetensors -o style.gguf
    python scripts/convert-lora.py --arch ltx25 -i motion.safetensors -o motion.gguf
"""

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
from safetensors import safe_open

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))

import gguf
from gguf import GGUFWriter, GGMLQuantizationType

# Known compound words in A1111 naming that use underscores
# When converting A1111 underscores to dots, these must be preserved
COMPOUND_WORDS = [
    ("down.blocks", "down_blocks"),
    ("up.blocks", "up_blocks"),
    ("mid.block", "mid_block"),
    ("transformer.blocks", "transformer_blocks"),
    ("to.q", "to_q"),
    ("to.k", "to_k"),
    ("to.v", "to_v"),
    ("to.out", "to_out"),
    ("proj.in", "proj_in"),
    ("proj.out", "proj_out"),
    ("time.emb.proj", "time_emb_proj"),
    ("conv.shortcut", "conv_shortcut"),
    ("group.norm", "group_norm"),
]

# SD1.5 down block index mapping: (block_idx, resnet_idx) → flat index
# input_blocks: [0]=conv_in, [1,2]=block0, [3]=down, [4,5]=block1, [6]=down, [7,8]=block2, [9]=down, [10,11]=block3
DOWN_RESNET_FLAT = {
    (0, 0): 1, (0, 1): 2,
    (1, 0): 4, (1, 1): 5,
    (2, 0): 7, (2, 1): 8,
    (3, 0): 10, (3, 1): 11,
}
DOWN_ATTN_FLAT = {
    (0, 0): 1, (0, 1): 2,
    (1, 0): 4, (1, 1): 5,
    (2, 0): 7, (2, 1): 8,
}
DOWN_DOWNSAMPLE_FLAT = {0: 3, 1: 6, 2: 9}

# Up block index mapping: (block_idx, resnet_idx) → flat index
# output_blocks: 3 per block, so block_idx*3 + resnet_idx
UP_FLAT = {
    (0, 0): 0, (0, 1): 1, (0, 2): 2,
    (1, 0): 3, (1, 1): 4, (1, 2): 5,
    (2, 0): 6, (2, 1): 7, (2, 2): 8,
    (3, 0): 9, (3, 1): 10, (3, 2): 11,
}
UP_UPSAMPLE_FLAT = {0: 2, 1: 5, 2: 8}


def a1111_to_diffusers(name):
    """Convert A1111 underscore-separated name to diffusers dot-separated name."""
    # Replace all underscores with dots
    name = name.replace('_', '.')
    # Fix known compound words (order matters: longest first)
    for broken, fixed in COMPOUND_WORDS:
        name = name.replace(broken, fixed)
    return name


def diffusers_to_llama(name):
    """Convert diffusers-style UNet name to Llama model tensor name.

    Input: e.g. 'down_blocks.0.attentions.0.transformer_blocks.0.attn1.to_q'
    Output: e.g. 'down.1.attn.block.0.self_attn.q'
    """
    # Down blocks: resnets
    m = re.match(r'down_blocks\.(\d+)\.resnets\.(\d+)\.(.+)', name)
    if m:
        block_idx, resnet_idx, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        flat = DOWN_RESNET_FLAT.get((block_idx, resnet_idx))
        if flat is not None:
            rest = remap_resnet_sublayer(rest)
            return f"down.{flat}.resblock.0.{rest}"

    # Down blocks: attentions
    m = re.match(r'down_blocks\.(\d+)\.attentions\.(\d+)\.(.+)', name)
    if m:
        block_idx, attn_idx, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        flat = DOWN_ATTN_FLAT.get((block_idx, attn_idx))
        if flat is not None:
            rest = remap_attn_sublayer(rest)
            return f"down.{flat}.attn.{rest}"

    # Down blocks: downsamplers
    m = re.match(r'down_blocks\.(\d+)\.downsamplers\.0\.conv\.(.+)', name)
    if m:
        block_idx, rest = int(m.group(1)), m.group(2)
        flat = DOWN_DOWNSAMPLE_FLAT.get(block_idx)
        if flat is not None:
            return f"down.{flat}.downsample.{rest}"

    # Mid block: resnets
    m = re.match(r'mid_block\.resnets\.(\d+)\.(.+)', name)
    if m:
        resnet_idx, rest = int(m.group(1)), m.group(2)
        rest = remap_resnet_sublayer(rest)
        resblock_name = f"resblock{resnet_idx + 1}"
        return f"mid.{resblock_name}.{rest}"

    # Mid block: attentions
    m = re.match(r'mid_block\.attentions\.0\.(.+)', name)
    if m:
        rest = m.group(1)
        rest = remap_attn_sublayer(rest)
        return f"mid.attn.{rest}"

    # Up blocks: resnets
    m = re.match(r'up_blocks\.(\d+)\.resnets\.(\d+)\.(.+)', name)
    if m:
        block_idx, resnet_idx, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        flat = UP_FLAT.get((block_idx, resnet_idx))
        if flat is not None:
            rest = remap_resnet_sublayer(rest)
            return f"up.{flat}.resblock.0.{rest}"

    # Up blocks: attentions
    m = re.match(r'up_blocks\.(\d+)\.attentions\.(\d+)\.(.+)', name)
    if m:
        block_idx, attn_idx, rest = int(m.group(1)), int(m.group(2)), m.group(3)
        flat = UP_FLAT.get((block_idx, attn_idx))
        if flat is not None:
            rest = remap_attn_sublayer(rest)
            return f"up.{flat}.attn.{rest}"

    # Up blocks: upsamplers
    m = re.match(r'up_blocks\.(\d+)\.upsamplers\.0\.conv\.(.+)', name)
    if m:
        block_idx, rest = int(m.group(1)), m.group(2)
        flat = UP_UPSAMPLE_FLAT.get(block_idx)
        if flat is not None:
            return f"up.{flat}.upsample.{rest}"

    # Time embedding
    m = re.match(r'time_embedding\.linear_1\.(.+)', name)
    if m:
        return f"time_embed.linear1.{m.group(1)}"
    m = re.match(r'time_embedding\.linear_2\.(.+)', name)
    if m:
        return f"time_embed.linear2.{m.group(1)}"

    # Conv in/out
    m = re.match(r'conv_in\.(.+)', name)
    if m:
        return f"conv_in.{m.group(1)}"
    m = re.match(r'conv_out\.(.+)', name)
    if m:
        return f"conv_out.{m.group(1)}"

    # Fallback: return as-is
    return name


def remap_resnet_sublayer(rest):
    """Map diffusers ResNet sub-layer name to Llama.

    Handles both with and without trailing suffix (e.g., 'time_emb_proj' and 'time_emb_proj.weight').
    """
    replacements = [
        (r"^time_emb_proj(?:\.(.+))?$", lambda m: f"time_emb.{m.group(1)}" if m.group(1) else "time_emb"),
        (r"^conv_shortcut(?:\.(.+))?$", lambda m: f"skip.{m.group(1)}" if m.group(1) else "skip"),
        # norm1, conv1, norm2, conv2 stay the same
    ]
    for pattern, repl_fn in replacements:
        m = re.match(pattern, rest)
        if m:
            return repl_fn(m)
    return rest


def remap_attn_sublayer(rest):
    """Map diffusers attention sub-layer name to Llama.

    Note: LoRA base names don't include .weight suffix, so patterns
    must handle both with and without trailing content.
    """
    # Transformer block attention: attn1 (self) / attn2 (cross)
    m = re.match(r'transformer_blocks\.(\d+)\.attn1\.to_(\w+)(?:\.0)?(?:\.(.+))?$', rest)
    if m:
        block_idx, proj, suffix = m.group(1), m.group(2), m.group(3)
        result = f"block.{block_idx}.self_attn.{proj}"
        if suffix:
            result += f".{suffix}"
        return result

    m = re.match(r'transformer_blocks\.(\d+)\.attn2\.to_(\w+)(?:\.0)?(?:\.(.+))?$', rest)
    if m:
        block_idx, proj, suffix = m.group(1), m.group(2), m.group(3)
        result = f"block.{block_idx}.cross_attn.{proj}"
        if suffix:
            result += f".{suffix}"
        return result

    # FFN: ff.net.0.proj → ff.geglu, ff.net.2 → ff.linear
    m = re.match(r'transformer_blocks\.(\d+)\.ff\.net\.0\.proj(?:\.(.+))?$', rest)
    if m:
        result = f"block.{m.group(1)}.ff.geglu"
        if m.group(2):
            result += f".{m.group(2)}"
        return result

    m = re.match(r'transformer_blocks\.(\d+)\.ff\.net\.2(?:\.(.+))?$', rest)
    if m:
        result = f"block.{m.group(1)}.ff.linear"
        if m.group(2):
            result += f".{m.group(2)}"
        return result

    # Norms inside transformer blocks
    m = re.match(r'transformer_blocks\.(\d+)\.(norm[123])(?:\.(.+))?$', rest)
    if m:
        result = f"block.{m.group(1)}.{m.group(2)}"
        if m.group(3):
            result += f".{m.group(3)}"
        return result

    # Top-level attention components (proj_in, proj_out, norm)
    m = re.match(r'(proj_in|proj_out|norm)(?:\.(.+))?$', rest)
    if m:
        result = m.group(1)
        if m.group(2):
            result += f".{m.group(2)}"
        return result

    return rest


def remap_tensor_name(name):
    """Map a LoRA tensor name to Llama conventions."""
    # Detect and strip LoRA-specific suffixes to get base name + suffix
    lora_suffix = None
    base = name
    for suffix in [".lora_down.weight", ".lora_up.weight", ".lora_A.weight", ".lora_B.weight",
                   ".lora_down", ".lora_up", ".lora_a", ".lora_b"]:
        if name.endswith(suffix):
            base = name[:-len(suffix)]
            # Normalize to lora_a/lora_b.  The A suffixes do not all share a
            # shape ("_a", "_A.weight", ".lora_A.weight"), so match the exact
            # forms rather than a suffix that only catches some of them.
            if suffix in (".lora_A.weight", ".lora_down.weight", ".lora_down", ".lora_a"):
                lora_suffix = ".lora_a"
            else:
                lora_suffix = ".lora_b"
            break

    if lora_suffix is None:
        # Scalar alpha or other non-LoRA tensor — skip it
        return None

    # Detect format and extract diffusers-style name
    is_a1111 = False
    for prefix in ["lora_unet_", "lora_te_", "lora_te1_", "lora_te2_"]:
        if base.startswith(prefix):
            component = {
                "lora_unet_": "unet",
                "lora_te_": "text_encoder",
                "lora_te1_": "text_encoder",
                "lora_te2_": "text_encoder_2",
            }[prefix]
            base = base[len(prefix):]
            base = a1111_to_diffusers(base)
            is_a1111 = True
            break
    else:
        # Diffusers format: strip known prefixes
        component = None
        for prefix in ["unet.", "text_encoder_2.", "text_encoder."]:
            if base.startswith(prefix):
                component = prefix.rstrip(".")
                base = base[len(prefix):]
                break
        if component is None:
            component = "unet"

    # Map diffusers name to Llama name
    if component == "unet":
        mapped = diffusers_to_llama(base)
        return f"diffusion.unet.{mapped}{lora_suffix}"
    else:
        # Text encoder LoRA — pass through (loader handles text encoder matching)
        return f"diffusion.{component}.{base}{lora_suffix}"


# ---------------------------------------------------------------------------
# Krea-2 (arch `krea2`)
#
# Two LoRA naming families exist for Krea-2 and both must land on the checkpoint
# tensor names our GGUF stores, because llama_lora_apply() matches the merge
# target by exact name:
#   * PEFT/diffusers (the official krea/Krea-2-LoRA-* adapters):
#     `transformer.<diffusers module attribute path>.lora_A|lora_B.weight`.
#     The attribute paths differ from the checkpoint names and need the rename
#     tables below.
#   * ComfyUI (community in-context adapters):
#     `diffusion_model.<checkpoint name>.lora_A|lora_B.weight` -- the names are
#     already ours, so stripping the prefix is the whole rename.
#
# A key that maps to no krea2 tensor is an ERROR: a silently dropped key is a
# LoRA that loads, reports success and changes nothing.
# ---------------------------------------------------------------------------

# LoRA half -> the suffix llama_lora_load() splits on.
KREA2_LORA_SUFFIXES = {
    ".lora_A.weight": ".lora_a",
    ".lora_B.weight": ".lora_b",
}

# Sub-module renames inside a DiT block or a text-fusion block. These are the
# only adaptable (matmul) sub-modules: krea2 has no transformer biases, and the
# GGUF `.scale` tensors hold pre-baked 1+w, so neither may ever be a target.
KREA2_SUBMODULE = {
    "attn.to_q":     "attn.wq",
    "attn.to_k":     "attn.wk",
    "attn.to_v":     "attn.wv",
    "attn.to_gate":  "attn.gate",
    "attn.to_out.0": "attn.wo",
    "ff.gate":       "mlp.gate",
    "ff.up":         "mlp.up",
    "ff.down":       "mlp.down",
}

# Repeated-block containers: diffusers attribute path -> checkpoint prefix.
KREA2_BLOCK_PREFIXES = {
    "transformer_blocks":             "blocks",
    "text_fusion.layerwise_blocks":   "txtfusion.layerwise_blocks",
    "text_fusion.refiner_blocks":     "txtfusion.refiner_blocks",
}

# Standalone modules: diffusers attribute path -> checkpoint tensor.
KREA2_STANDALONE = {
    "img_in":                "first.weight",
    "final_layer.linear":    "last.linear.weight",
    "time_embed.linear_1":   "tmlp.0.weight",
    "time_embed.linear_2":   "tmlp.2.weight",
    "time_mod_proj":         "tproj.1.weight",
    "txt_in.linear_1":       "txtmlp.1.weight",
    "txt_in.linear_2":       "txtmlp.3.weight",
    "text_fusion.projector": "txtfusion.projector.weight",
}


def _krea2_block_target(path, prefixes, submodules, key):
    """Resolve `<container>.<index>.<submodule>` against one prefix table."""
    for src_prefix, dst_prefix in prefixes.items():
        m = re.fullmatch(re.escape(src_prefix) + r"\.(\d+)\.(.+)", path)
        if not m:
            continue
        index, submodule = m.group(1), m.group(2)
        if submodule not in submodules:
            raise ValueError(
                f"krea2 LoRA key targets unknown sub-module '{submodule}' in "
                f"{src_prefix}.{index}: {key}")
        return f"{dst_prefix}.{index}.{submodules[submodule]}.weight"
    return None


def krea2_lora_target(key):
    """Map one Krea-2 LoRA tensor key to (GGUF target name, '.lora_a'|'.lora_b').

    Raises ValueError for any key that does not name a krea2 merge target.
    """
    for src_suffix, dst_suffix in KREA2_LORA_SUFFIXES.items():
        if key.endswith(src_suffix):
            stem = key[:-len(src_suffix)]
            break
    else:
        raise ValueError(
            f"not a LoRA weight key (expected .lora_A.weight/.lora_B.weight): {key}")

    if stem.startswith("diffusion_model."):
        path = stem[len("diffusion_model."):]
        # ComfyUI family: already checkpoint names, but still validated so a
        # stray key cannot slip through as a no-op target.
        target = _krea2_block_target(
            path,
            {p: p for p in KREA2_BLOCK_PREFIXES.values()},
            {v: v for v in KREA2_SUBMODULE.values()},
            key)
        if target:
            return target, dst_suffix
        if path == "txtfusion.projector":
            return "txtfusion.projector.weight", dst_suffix
        raise ValueError(f"krea2 LoRA key maps to no krea2 tensor: {key}")

    if stem.startswith("transformer."):
        path = stem[len("transformer."):]
        if path in KREA2_STANDALONE:
            return KREA2_STANDALONE[path], dst_suffix
        target = _krea2_block_target(path, KREA2_BLOCK_PREFIXES, KREA2_SUBMODULE, key)
        if target:
            return target, dst_suffix
        raise ValueError(f"krea2 LoRA key maps to no krea2 tensor: {key}")

    raise ValueError(
        f"unrecognized krea2 LoRA key prefix (expected 'transformer.' or "
        f"'diffusion_model.'): {key}")


def convert_krea2(sf, keys, args, lora_name):
    """Convert a Krea-2 LoRA. Every key is mapped BEFORE anything is written, so
    an unknown key fails without leaving a partial GGUF behind."""
    mapped = {}       # gguf tensor name -> source key
    targets = set()
    for key in sorted(keys):
        target, suffix = krea2_lora_target(key)
        out_name = target + suffix
        if out_name in mapped:
            raise ValueError(
                f"two LoRA keys map to '{out_name}': {mapped[out_name]} and {key}")
        mapped[out_name] = key
        targets.add(target)

    # Rank is a single GGUF KV and the merge scales every pair by alpha/rank, so
    # a mixed-rank adapter would be silently mis-scaled. Check, do not assume.
    ranks = {}
    for out_name, key in mapped.items():
        shape = sf.get_slice(key).get_shape()
        r = int(shape[0] if out_name.endswith(".lora_a") else shape[1])
        ranks.setdefault(r, key)
    if len(ranks) != 1:
        raise ValueError(
            "LoRA has more than one rank, which one lora.rank KV cannot describe: "
            + ", ".join(f"{r} ({k})" for r, k in sorted(ranks.items())))
    detected_rank = next(iter(ranks))

    rank = args.rank
    if rank is None:
        rank = detected_rank
        print(f"Detected rank: {rank}")
    elif rank != detected_rank:
        raise ValueError(f"--rank {rank} disagrees with the adapter's rank {detected_rank}")

    if args.alpha is not None:
        alpha = args.alpha
        print(f"LoRA alpha: {alpha} (from --alpha)")
    else:
        alpha = float(rank)
        print(f"LoRA alpha: {alpha} — no alpha in the adapter metadata, using alpha = rank")

    print(f"Mapped {len(mapped)} tensors onto {len(targets)} krea2 merge targets")
    print(f"Writing GGUF to: {args.output}")
    writer = GGUFWriter(args.output, arch="lora")
    writer.add_string("lora.name", lora_name)
    writer.add_string("lora.base_arch", "krea2")
    writer.add_int32("lora.rank", rank)
    writer.add_float32("lora.alpha", alpha)
    if args.in_context:
        writer.add_bool("lora.in_context", True)

    out_dtype = np.float16 if args.dtype == "f16" else np.float32
    out_ggml_type = GGMLQuantizationType.F16 if args.dtype == "f16" else GGMLQuantizationType.F32

    # PEFT stores A as [rank, in] and B as [out, rank] row-major; GGUF reverses
    # the dim order, so writing them verbatim gives the loader A [in, rank] and
    # B [rank, out] — exactly what llama_lora_apply expects. Same
    # convention as the UNet path: no explicit transpose.
    for out_name in sorted(mapped):
        tensor = read_tensor(sf, mapped[out_name])
        if tensor.dtype != out_dtype:
            tensor = tensor.astype(out_dtype)
        writer.add_tensor(out_name, tensor, raw_dtype=out_ggml_type)


    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = os.path.getsize(args.output)
    print(f"\nDone! Converted {len(mapped)} tensors ({len(targets)} pairs)")
    print(f"Output: {args.output} ({file_size / 1024 / 1024:.1f} MB)")
    print(f"LoRA: name={lora_name}, base_arch=krea2, rank={rank}, alpha={alpha}"
          + (", in_context=true" if args.in_context else ""))



# ---------------------------------------------------------------------------
# LTX-2.5 (arch `ltx25`)
#
# The Llama LTX-2.5 trainer emits standard diffusers LoRA keys:
#   diffusion_model.transformer_blocks.<N>.attn{1,2}.to_{q,k,v}.lora_{A,B}.weight
#   diffusion_model.transformer_blocks.<N>.attn{1,2}.to_out.0.lora_{A,B}.weight
#
# The DiT GGUF registers those same modules WITHOUT the `diffusion_model.`
# prefix and with a `.weight` suffix -- see the `src.attn(b.attn1, p + ".attn1",
# ...)` block in src/llama-ltx2.cpp -- so stripping the prefix IS the
# rename. It is still validated module by module rather than passed through,
# for the same reason the krea2 path validates: llama_lora_apply() matches
# by exact name and SILENTLY SKIPS what it cannot find, so one stale key spells
# the difference between an adapter that works and an adapter that loads,
# reports success and changes nothing.
#
# Only the four attention projections are adaptable here. The gate
# (`to_gate_logits`), the qk norms and the several `scale_shift_table` tensors
# are NOT matmul weights of the shape B@A produces, and the trainer does not
# emit them; a key naming one is a bug in the producer, not something to drop.
# ---------------------------------------------------------------------------

LTX25_LORA_SUFFIXES = {
    ".lora_A.weight": ".lora_a",
    ".lora_B.weight": ".lora_b",
}

# Attention modules per transformer block, and the projections inside each that
# a LoRA may target. These are exactly the names ltx2_load registers.
# EVERY MERGE TARGET, AS module.projection PAIRS rather than a cross product.
#
# It was two lists, attention modules and attention projections, which meant
# only attn1/attn2 could be adapted; the MSR adapter also trains the
# feed-forward and was refused outright. A cross product would be worse than
# either: it would accept "attn1.net.2", a name no LTX-2.5 block has, and turn
# a typo into a pair that converts cleanly and then merges into nothing.
#
# These names are the model's own. llama-ltx2.cpp builds each block from
# transformer_blocks.N.ff.net.0.proj.weight and .ff.net.2.weight (see the block
# loader around :3279), so a LoRA naming them has something to merge into.
LTX25_MERGE_TARGETS = frozenset(
    [f"{m}.{p}" for m in ("attn1", "attn2") for p in ("to_q", "to_k", "to_v", "to_out.0")]
    + ["ff.net.0.proj", "ff.net.2"]
)


def ltx25_lora_target(key):
    """Map one LTX-2.5 LoRA key to (GGUF target name, '.lora_a'|'.lora_b').

    Raises ValueError for any key that does not name an LTX-2.5 merge target.
    """
    for src_suffix, dst_suffix in LTX25_LORA_SUFFIXES.items():
        if key.endswith(src_suffix):
            stem = key[: -len(src_suffix)]
            break
    else:
        raise ValueError(
            f"not a LoRA weight key (expected .lora_A.weight/.lora_B.weight): {key}")

    # Both the trainer prefix and the bare checkpoint form are accepted; the
    # bare form is what a re-converted adapter or a hand-built one looks like.
    if stem.startswith("diffusion_model."):
        path = stem[len("diffusion_model."):]
    elif stem.startswith("transformer."):
        path = stem[len("transformer."):]
    else:
        path = stem

    m = re.fullmatch(r"transformer_blocks\.(\d+)\.([a-z0-9_]+)\.(.+)", path)
    if not m:
        raise ValueError(
            f"LTX-2.5 LoRA key does not name a transformer block projection: {key}")
    index, module, projection = m.group(1), m.group(2), m.group(3)

    if f"{module}.{projection}" not in LTX25_MERGE_TARGETS:
        raise ValueError(
            f"LTX-2.5 LoRA key targets '{module}.{projection}' in "
            f"transformer_blocks.{index}, which is not a weight this model exposes "
            f"for merging: {key}")

    return f"transformer_blocks.{index}.{module}.{projection}.weight", dst_suffix



def read_tensor(sf, key):
    """One tensor as float32 numpy, whatever the file stores it as.

    BF16 IS NOT A NUMPY DTYPE. safetensors' numpy backend raises
    "data type 'bfloat16' not understood" on it, and BF16 is what modern
    adapters ship: the MSR reference adapter is entirely BF16. Widening is
    exact rather than lossy -- a bfloat16 IS the high 16 bits of a float32 --
    so this reads the raw halves and puts them back where they came from
    instead of depending on torch being installed.
    """
    try:
        return sf.get_tensor(key).astype(np.float32)
    except TypeError as e:
        if "bfloat16" not in str(e):
            raise
    import json as _json, struct as _struct
    # safe_open exposes no path, so the caller records it once (see main).
    path = _BF16_PATHS.get(id(sf))
    if path is None:
        raise RuntimeError("BF16 tensor but the source path was not registered")
    meta = _BF16_HEADERS.get(id(sf))
    if meta is None:
        with open(path, "rb") as f:
            n = _struct.unpack("<Q", f.read(8))[0]
            meta = (_json.loads(f.read(n).decode()), 8 + n)
        _BF16_HEADERS[id(sf)] = meta
    header, data_start = meta
    entry = header[key]
    if entry["dtype"] != "BF16":
        raise ValueError(f"{key}: expected BF16, file says {entry['dtype']}")
    begin, end = entry["data_offsets"]
    with open(path, "rb") as f:
        f.seek(data_start + begin)
        raw = f.read(end - begin)
    halves = np.frombuffer(raw, dtype=np.uint16)
    widened = np.zeros(halves.size, dtype=np.uint32)
    widened |= halves.astype(np.uint32) << 16
    return widened.view(np.float32).reshape(entry["shape"])


_BF16_HEADERS = {}
_BF16_PATHS = {}

# ── MSR: the reference slot embedding ──────────────────────────────────────
#
# LiconStudio/LTX-2.5-Multiple-Subject-Reference ships 960 ordinary rank-128
# LoRA pairs AND five tensors that are not a LoRA at all: a Fourier-MLP that
# turns one reference's time offset into a 128-dim slot embedding. They are
# CARRIED, not merged -- there is no base weight to add them to -- and the
# runtime reads them to build reference tokens.
#
# Named exactly, not by prefix match. A pattern like "anything containing
# reference_" would quietly adopt a future tensor this converter does not
# understand, and an adapter whose extra weights are copied but unused is the
# silent half-merge the LTX-2.5 loader header already refuses.
MSR_SLOT_TENSORS = {
    "reference_slot_embedding.frequencies",
    "reference_slot_embedding.net.0.weight",
    "reference_slot_embedding.net.0.bias",
    "reference_slot_embedding.net.2.weight",
    "reference_slot_embedding.net.2.bias",
}

# The metadata keys the adapter states its own contract in. Carried onto the
# GGUF so the runtime reads the trained values rather than assuming them.
MSR_METADATA_KEYS = (
    "reference_slot_embedding_type",
    "reference_slot_embedding_num_frequencies",
    "reference_slot_embedding_hidden_dim",
    "reference_slot_embedding_dim",
    "reference_slot_time_offsets",
    "reference_token_order",
)


def msr_slot_name(key):
    """The bare slot-embedding name for a key, or None if it is not one."""
    path = key
    for prefix in ("diffusion_model.", "transformer."):
        if path.startswith(prefix):
            path = path[len(prefix):]
            break
    return path if path in MSR_SLOT_TENSORS else None


def convert_ltx25(sf, keys, args, lora_name):
    """Convert an LTX-2.5 LoRA. Every key is mapped BEFORE anything is written,
    so an unknown key fails without leaving a partial GGUF behind."""
    mapped = {}       # gguf tensor name -> source key
    slots = {}        # gguf tensor name -> source key, for the MSR slot embedding
    targets = set()
    for key in sorted(keys):
        slot = msr_slot_name(key)
        if slot:
            slots["msr." + slot] = key
            continue
        target, suffix = ltx25_lora_target(key)
        out_name = target + suffix
        if out_name in mapped:
            raise ValueError(
                f"two LoRA keys map to '{out_name}': {mapped[out_name]} and {key}")
        mapped[out_name] = key
        targets.add(target)

    # Every target needs BOTH halves. A lone A or B is not a weaker adapter, it
    # is an adapter the merge will skip -- llama_lora_load pairs by name
    # and drops an unpaired half, so this would convert cleanly and then apply
    # fewer pairs than it contains.
    unpaired = sorted(t for t in targets
                      if (t + ".lora_a") not in mapped or (t + ".lora_b") not in mapped)
    if unpaired:
        raise ValueError(
            "LoRA has targets with only one of lora_A/lora_B: "
            + ", ".join(unpaired[:5])
            + (f" (and {len(unpaired) - 5} more)" if len(unpaired) > 5 else ""))

    if not targets:
        # MSR-only adapter: there is no LoRA rank to detect, and the five slot
        # tensors are carried verbatim.  Require the adapter to be one of the
        # two supported shapes before the rank check can reject the empty map.
        if not slots:
            raise ValueError("adapter contains no LoRA or MSR tensors")
        missing = sorted(MSR_SLOT_TENSORS - {n[len("msr."):] for n in slots})
        if missing:
            raise ValueError(
                "MSR reference slot embedding is incomplete, missing: " + ", ".join(missing))
        rank = args.rank if args.rank is not None else 0
        alpha = args.alpha if args.alpha is not None else 0.0
        print("Mapped 0 LTX-2.5 merge targets; carrying MSR slot tensors only")
        print(f"Writing GGUF to: {args.output}")
        writer = GGUFWriter(args.output, arch="lora")
        writer.add_string("lora.name", lora_name)
        writer.add_string("lora.base_arch", "ltx2.5")
        writer.add_int32("lora.rank", rank)
        writer.add_float32("lora.alpha", alpha)
        writer.add_bool("lora.msr", True)
        meta = getattr(sf, "metadata", lambda: {})() or {}
        for k in MSR_METADATA_KEYS:
            if k in meta:
                writer.add_string("lora." + k, str(meta[k]))
        for out_name in sorted(slots):
            tensor = read_tensor(sf, slots[out_name])
            writer.add_tensor(out_name, tensor, raw_dtype=GGMLQuantizationType.F32)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        file_size = os.path.getsize(args.output)
        print(f"Output: {args.output} ({file_size / 1024 / 1024:.1f} MB)")
        print(f"LoRA: name={lora_name}, base_arch=ltx2.5, MSR-only")
        return

    # Rank is a single GGUF KV and the merge scales every pair by alpha/rank, so
    # a mixed-rank adapter would be silently mis-scaled. Check, do not assume.
    ranks = {}
    for out_name, key in mapped.items():
        shape = sf.get_slice(key).get_shape()
        r = int(shape[0] if out_name.endswith(".lora_a") else shape[1])
        ranks.setdefault(r, key)
    if len(ranks) != 1:
        raise ValueError(
            "LoRA has more than one rank, which one lora.rank KV cannot describe: "
            + ", ".join(f"{r} ({k})" for r, k in sorted(ranks.items())))
    detected_rank = next(iter(ranks))

    rank = args.rank
    if rank is None:
        rank = detected_rank
        print(f"Detected rank: {rank}")
    elif rank != detected_rank:
        raise ValueError(f"--rank {rank} disagrees with the adapter's rank {detected_rank}")

    if args.alpha is not None:
        alpha = args.alpha
        print(f"LoRA alpha: {alpha} (from --alpha)")
    else:
        alpha = float(rank)
        print(f"LoRA alpha: {alpha} - no alpha in the adapter metadata, using alpha = rank")

    blocks = sorted({int(t.split(".")[1]) for t in targets})
    print(f"Mapped {len(mapped)} tensors onto {len(targets)} LTX-2.5 merge targets "
          f"across blocks {blocks[0]}-{blocks[-1]}")
    print(f"Writing GGUF to: {args.output}")
    writer = GGUFWriter(args.output, arch="lora")
    writer.add_string("lora.name", lora_name)
    writer.add_string("lora.base_arch", "ltx2.5")
    writer.add_int32("lora.rank", rank)
    writer.add_float32("lora.alpha", alpha)

    # ALL FIVE OR NONE. A slot embedding missing a layer is not a weaker
    # adapter, it is a forward pass that cannot run; refusing here is cheaper
    # than a null deref at render time.
    if slots:
        missing = sorted(MSR_SLOT_TENSORS - {n[len("msr."):] for n in slots})
        if missing:
            raise ValueError(
                "MSR reference slot embedding is incomplete, missing: " + ", ".join(missing))
        writer.add_bool("lora.msr", True)
        meta = getattr(sf, "metadata", lambda: {})() or {}
        for k in MSR_METADATA_KEYS:
            if k in meta:
                writer.add_string("lora." + k, str(meta[k]))
        print(f"MSR: carrying {len(slots)} reference slot-embedding tensors")

    out_dtype = np.float16 if args.dtype == "f16" else np.float32
    out_ggml_type = GGMLQuantizationType.F16 if args.dtype == "f16" else GGMLQuantizationType.F32

    # PEFT stores A as [rank, in] and B as [out, rank] row-major; GGUF reverses
    # the dim order, so writing them verbatim gives the loader A [in, rank] and
    # B [rank, out] -- exactly what llama_lora_apply expects. Same
    # convention as the UNet and krea2 paths: no explicit transpose.
    for out_name in sorted(mapped):
        tensor = read_tensor(sf, mapped[out_name])
        if tensor.dtype != out_dtype:
            tensor = tensor.astype(out_dtype)
        writer.add_tensor(out_name, tensor, raw_dtype=out_ggml_type)

    # The slot embedding is F32 whatever --dtype says: it is 100 KB against the
    # adapter's gigabyte, and it runs once per reference rather than per token,
    # so there is nothing to buy by halving it and precision to lose.
    for out_name in sorted(slots):
        tensor = read_tensor(sf, slots[out_name])
        writer.add_tensor(out_name, tensor, raw_dtype=GGMLQuantizationType.F32)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = os.path.getsize(args.output)
    print(f"\nDone! Converted {len(mapped)} tensors ({len(targets)} pairs)")
    print(f"Output: {args.output} ({file_size / 1024 / 1024:.1f} MB)")
    print(f"LoRA: name={lora_name}, base_arch=ltx2.5, rank={rank}, alpha={alpha}")



def main():
    parser = argparse.ArgumentParser(description="Convert LoRA safetensors to Llama GGUF")
    parser.add_argument("--input", "-i", required=True, help="Input safetensors file")
    parser.add_argument("--output", "-o", required=True, help="Output GGUF file")
    parser.add_argument("--name", help="LoRA name (default: filename without extension)")
    parser.add_argument("--arch", choices=["unet", "krea2", "ltx25"], default="unet",
                        help="Base model architecture the LoRA targets (default: unet)")
    parser.add_argument("--in-context", action="store_true",
                        help="Mark the adapter as an in-context (reference-image) adapter "
                             "by writing lora.in_context=true")
    parser.add_argument("--rank", type=int, help="Override LoRA rank (default: auto-detect from tensor shapes)")
    parser.add_argument("--alpha", type=float, help="LoRA alpha (default: rank)")
    parser.add_argument("--dtype", choices=["f16", "f32"], default="f16", help="Output data type (default: f16)")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: input file not found: {args.input}")
        sys.exit(1)

    lora_name = args.name or Path(args.input).stem

    # Open safetensors and read tensors
    print(f"Loading LoRA from: {args.input}")
    sf = safe_open(args.input, framework="numpy")
    # read_tensor needs the path to widen BF16 by hand; safe_open exposes none.
    _BF16_PATHS[id(sf)] = args.input
    keys = list(sf.keys())
    print(f"Found {len(keys)} tensors")

    if args.arch == "krea2":
        try:
            convert_krea2(sf, keys, args, lora_name)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        return

    if args.arch == "ltx25":
        try:
            convert_ltx25(sf, keys, args, lora_name)
        except ValueError as e:
            print(f"Error: {e}", file=sys.stderr)
            sys.exit(1)
        return

    # Auto-detect rank from first lora_down tensor
    rank = args.rank
    if rank is None:
        for key in keys:
            if "lora_down" in key or "lora_a" in key.lower():
                tensor = read_tensor(sf, key)
                if tensor.ndim == 0:
                    continue  # skip alpha scalars
                # For down projection: rank is the smallest dimension
                rank = min(tensor.shape[:2]) if tensor.ndim >= 2 else tensor.shape[0]
                print(f"Auto-detected rank: {rank} (from {key}, shape {tensor.shape})")
                break
    if rank is None:
        print("Warning: could not auto-detect rank, defaulting to 64")
        rank = 64

    alpha = args.alpha if args.alpha is not None else float(rank)

    # Create GGUF writer
    print(f"Writing GGUF to: {args.output}")
    writer = GGUFWriter(args.output, arch="lora")

    # Write metadata
    writer.add_string("lora.name", lora_name)
    writer.add_int32("lora.rank", rank)
    writer.add_float32("lora.alpha", alpha)

    # Process tensors
    out_dtype = np.float16 if args.dtype == "f16" else np.float32
    out_ggml_type = GGMLQuantizationType.F16 if args.dtype == "f16" else GGMLQuantizationType.F32
    n_converted = 0
    n_skipped = 0

    for key in sorted(keys):
        tensor = read_tensor(sf, key)
        new_name = remap_tensor_name(key)

        if new_name is None:
            # Alpha scalar or non-LoRA tensor — skip
            n_skipped += 1
            continue

        # Reshape conv LoRA tensors to 2D:
        # A (lora_down): [rank, in_ch, kH, kW] → [rank, in_ch*kH*kW]
        # B (lora_up):   [out_ch, rank, 1, 1]  → [out_ch, rank]
        if tensor.ndim > 2:
            tensor = tensor.reshape(tensor.shape[0], -1)

        # Convert data type
        if tensor.dtype != out_dtype:
            tensor = tensor.astype(out_dtype)

        print(f"  {key} -> {new_name} {list(tensor.shape)}")
        writer.add_tensor(new_name, tensor, raw_dtype=out_ggml_type)
        n_converted += 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = os.path.getsize(args.output)
    print(f"\nDone! Converted {n_converted} tensors, skipped {n_skipped}")
    print(f"Output: {args.output} ({file_size / 1024 / 1024:.1f} MB)")
    print(f"LoRA: name={lora_name}, rank={rank}, alpha={alpha}")


if __name__ == "__main__":
    main()
