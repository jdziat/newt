#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert LTX-2.5's text encoder (Gemma-4 + aggregate projections) and its
video/audio VAEs from official safetensors checkpoints to GGUF.

The encoder and VAE weights ship as bf16 safetensors files. Llama's
loaders read GGUF, so this script re-packs the tensors this project actually
needs into GGUF, preserving bf16 and streaming the (up to 25 GB) source files
one tensor at a time rather than loading them wholesale.

For the encoder, the two aggregate projections
(`text_embedding_projection.{video,audio}_aggregate_embed.{weight,bias}`)
are what make LTX-2.5 condition correctly (an aggregate over all 48 Gemma
layers plus the embedding layer -> 49 * 3840 = 188160 input features). If
either is silently dropped or renamed, the model still loads and generates
plausible-looking garbage with no error, so this script fails loudly --
naming the missing tensor -- rather than warning and continuing.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
try:
    import torch
except ImportError:  # pragma: no cover - optional for pure-numpy policy/quant unit tests
    torch = None  # type: ignore[assignment]
try:
    from safetensors import safe_open
except ImportError:  # pragma: no cover
    safe_open = None  # type: ignore[assignment]

if 'NO_LOCAL_GGUF' not in __import__('os').environ:
    sys.path.insert(1, str(Path(__file__).parent / 'gguf-py'))
import gguf

# ---------------------------------------------------------------------------
# Encoder tensor bookkeeping
# ---------------------------------------------------------------------------

# Prefixes copied into the output GGUF verbatim (bf16 preserved).
ENCODER_KEEP_PREFIXES = (
    "model.",
    "text_embedding_projection.",
)

# Prefixes dropped on purpose: Gemma-4's multimodal components and asset
# blobs the LTX text-conditioning path never touches. NOTE: tokenizer_json
# and hf_asset__tokenizer_config.json are *not* in this list -- they are
# consumed (not copied verbatim) to build standard tokenizer.ggml.* KV; see
# ENCODER_TOKENIZER_KEYS below. Dropping them outright was the original
# spec's bug (round-1 review finding 3): without them the produced GGUF
# cannot turn text into token ids at all, stranding Task 7.
ENCODER_DROP_PREFIXES = (
    "vision_model.",
    "audio_projector.",
    "multi_modal_projector.",
    "hf_asset__chat_template",     # a text encoder needs no chat template
    "hf_asset__generation_config",  # sampling defaults, irrelevant to conditioning
    "hf_asset__processor_config",   # image/audio feature-extractor config, unused here
)

# Exact keys consumed to build the vocab rather than copied as raw tensors.
# Both are required: tokenizer_json is the fast-tokenizer definition (vocab +
# BPE merges + added tokens); hf_asset__tokenizer_config.json supplies the
# special-token strings (bos/eos/pad/...) needed to resolve special token ids.
ENCODER_TOKENIZER_KEYS = (
    "tokenizer_json",
    "hf_asset__tokenizer_config.json",
)

# The two tensors this whole conversion exists to carry through intact.
# aggregate_layers (49) * caption_channels (3840) == 188160 input features.
REQUIRED_ENCODER_TENSORS = (
    "text_embedding_projection.video_aggregate_embed.weight",
    "text_embedding_projection.video_aggregate_embed.bias",
    "text_embedding_projection.audio_aggregate_embed.weight",
    "text_embedding_projection.audio_aggregate_embed.bias",
)

EXPECTED_VIDEO_AGGREGATE_SHAPE = (4096, 188160)
EXPECTED_AUDIO_AGGREGATE_SHAPE = (2048, 188160)

CAPTION_CHANNELS = 3840
AGGREGATE_LAYERS = 49
VIDEO_DIM = 4096
AUDIO_DIM = 2048

# ---------------------------------------------------------------------------
# gemma_config -> ltx2.encoder.* KV
#
# The source safetensors' __metadata__["gemma_config"] carries the FULL
# Gemma-4 architecture as a JSON string. Task 3's converter dropped it, and
# that silently stranded the encoder forward pass (Task 7d): the checkpoint
# is a Gemma-3-style 5:1 sliding/global interleave -- two head geometries,
# two RoPE schedules, and V==K on the global layers (which is why exactly
# 8 of 48 layers carry no v_proj tensor) -- none of which is recoverable
# from the tensor shapes alone. This section reads gemma_config out of the
# encoder safetensors' metadata and writes it back as typed ltx2.encoder.*
# GGUF KV, the contract Task 7d's forward pass consumes.
#
# CONTRACT (exact KV keys/types written by write_encoder_config_kv below):
#   ltx2.encoder.block_count                        u32   (== 48)
#   ltx2.encoder.hidden_size                         u32   (== 3840)
#   ltx2.encoder.intermediate_size                   u32   (== 15360, MLP width)
#   ltx2.encoder.vocab_size                          u32   (== 262144)
#   ltx2.encoder.num_attention_heads                 u32   (== 16, query heads)
#   ltx2.encoder.head_dim                             u32   sliding-layer head dim
#   ltx2.encoder.global_head_dim                      u32   full-attention-layer head dim
#   ltx2.encoder.num_key_value_heads                  u32   sliding-layer KV heads
#   ltx2.encoder.num_global_key_value_heads           u32   full-attention-layer KV heads
#   ltx2.encoder.num_kv_shared_layers                 u32
#   ltx2.encoder.sliding_window                       u32
#   ltx2.encoder.rms_norm_eps                         f32
#   ltx2.encoder.attention_k_eq_v                      bool  true -> V := K on full-attention layers
#   ltx2.encoder.layer_is_full_attention               i32[block_count]
#       1 == this block is "full_attention" (global: global_head_dim /
#       num_global_key_value_heads geometry, V := K, NO v_proj tensor).
#       0 == "sliding_attention" (windowed at sliding_window, head_dim /
#       num_key_value_heads geometry, has v_proj).
#   ltx2.encoder.rope_theta_sliding                    f32
#   ltx2.encoder.rope_theta_full                       f32
#   ltx2.encoder.rope_partial_rotary_factor_sliding    f32   (1.0 -- see note below)
#   ltx2.encoder.rope_partial_rotary_factor_full       f32
#
# `sliding_attention`'s rope_parameters entry in the source config carries no
# partial_rotary_factor key at all (only full_attention does) -- that is the
# HF convention for "full rotary", not an omission this script needs to fail
# on, so rope_partial_rotary_factor_sliding is filled with the literal 1.0
# rather than read. Every OTHER key below is read from gemma_config and this
# script aborts, naming the missing key, if it is absent.

ENCODER_FULL_ATTENTION = "full_attention"
ENCODER_SLIDING_ATTENTION = "sliding_attention"

# The rope_type each section of the shipped checkpoint declares, read out of
# gemma4-12b-with-proj-ltx-2.5-bf16.safetensors' gemma_config. Both name an
# UNSCALED schedule, which is what the encoder graph implements; see the
# refusal in parse_gemma_text_config for why a different value must abort.
ENCODER_ROPE_TYPE_FULL = "proportional"
ENCODER_ROPE_TYPE_SLIDING = "default"


def parse_gemma_text_config(metadata: dict[str, str] | None, encoder_path: Path) -> dict:
    """Extract and validate the `text_config` section of gemma_config from the
    encoder safetensors' __metadata__. Raises RuntimeError naming the exact
    missing/malformed key on any failure -- this is the fail-loudly path Task
    7b exists to add; a silently-missing key here is what stranded Task 7d."""
    if not metadata or "gemma_config" not in metadata:
        raise RuntimeError(
            f"FATAL: {encoder_path} has no __metadata__[\"gemma_config\"]. Aborting "
            f"conversion -- without it the encoder GGUF cannot carry the Gemma-4 "
            f"tower's architecture (layer_types, head geometry, RoPE schedules), and "
            f"a silently-missing gemma_config is exactly what stranded the encoder "
            f"forward pass (Task 7d) after Task 3's conversion."
        )
    try:
        gemma_config = json.loads(metadata["gemma_config"])
    except json.JSONDecodeError as e:
        raise RuntimeError(f"FATAL: __metadata__[\"gemma_config\"] is not valid JSON: {e}") from e

    if "text_config" not in gemma_config:
        raise RuntimeError(
            "FATAL: gemma_config has no \"text_config\" section -- refusing to guess "
            "the Gemma tower's architecture."
        )
    tc = gemma_config["text_config"]

    required_scalars = (
        "attention_k_eq_v", "head_dim", "global_head_dim",
        "num_key_value_heads", "num_global_key_value_heads",
        "num_kv_shared_layers", "sliding_window", "rms_norm_eps",
        "num_hidden_layers", "hidden_size", "num_attention_heads",
        "intermediate_size", "vocab_size",
        "layer_types", "rope_parameters",
    )
    for key in required_scalars:
        if key not in tc:
            raise RuntimeError(
                f"FATAL: gemma_config[\"text_config\"] is missing required key "
                f"\"{key}\". Aborting conversion rather than inventing a default."
            )

    rp = tc["rope_parameters"]
    for section, needed in ((ENCODER_SLIDING_ATTENTION, ("rope_theta", "rope_type")),
                             (ENCODER_FULL_ATTENTION, ("rope_theta", "partial_rotary_factor", "rope_type"))):
        if section not in rp:
            raise RuntimeError(
                f"FATAL: gemma_config[\"text_config\"][\"rope_parameters\"] is missing "
                f"the \"{section}\" section."
            )
        for key in needed:
            if key not in rp[section]:
                raise RuntimeError(
                    f"FATAL: gemma_config[\"text_config\"][\"rope_parameters\"][\"{section}\"] "
                    f"is missing required key \"{key}\"."
                )

    # The encoder forward pass (src/llama-ltx2-encoder.cpp:454-460) calls
    # ggml_rope_ext with freq_scale 1.0 and ext_factor 0.0 on BOTH sections --
    # i.e. it implements exactly the two rope_type values this checkpoint
    # declares and no scaled variant (linear/dynamic/yarn/llama3). Nothing in
    # the GGUF carries rope_type, so a checkpoint that switched to a scaled
    # schedule would convert cleanly and then be silently rotated with the
    # wrong frequencies. Refuse instead, in the same style as the VAE half's
    # causality_axis / norm_layer / spatial_padding_mode aborts.
    for section, expect in ((ENCODER_SLIDING_ATTENTION, ENCODER_ROPE_TYPE_SLIDING),
                            (ENCODER_FULL_ATTENTION, ENCODER_ROPE_TYPE_FULL)):
        got = rp[section]["rope_type"]
        if got != expect:
            raise RuntimeError(
                f"FATAL: gemma_config[\"text_config\"][\"rope_parameters\"][\"{section}\"]"
                f"[\"rope_type\"] is {got!r}, expected {expect!r}. The encoder graph applies an "
                "UNSCALED rotary (freq_scale 1.0, ext_factor 0.0) to this section and carries no "
                "KV that could tell it otherwise, so converting a scaled schedule would produce a "
                "GGUF that loads and conditions on wrongly-rotated keys. Implement the schedule in "
                "src/llama-ltx2-encoder.cpp and widen this check deliberately."
            )

    layer_types = tc["layer_types"]
    num_hidden_layers = int(tc["num_hidden_layers"])
    if len(layer_types) != num_hidden_layers:
        raise RuntimeError(
            f"FATAL: gemma_config[\"text_config\"][\"layer_types\"] has "
            f"{len(layer_types)} entries but num_hidden_layers is {num_hidden_layers}."
        )
    for i, lt in enumerate(layer_types):
        if lt not in (ENCODER_SLIDING_ATTENTION, ENCODER_FULL_ATTENTION):
            raise RuntimeError(
                f"FATAL: gemma_config[\"text_config\"][\"layer_types\"][{i}] is "
                f"{lt!r}, expected {ENCODER_SLIDING_ATTENTION!r} or {ENCODER_FULL_ATTENTION!r}."
            )

    return tc


def encoder_config_kv(tc: dict) -> dict:
    """Reduce a validated text_config dict to the exact ltx2.encoder.* values
    (see the CONTRACT comment above). Pure function, no I/O, so it is testable
    (and used verbatim by the v_proj cross-check below) without touching a GGUF."""
    rp = tc["rope_parameters"]
    layer_is_full = [1 if lt == ENCODER_FULL_ATTENTION else 0 for lt in tc["layer_types"]]
    return {
        "block_count": int(tc["num_hidden_layers"]),
        "hidden_size": int(tc["hidden_size"]),
        "intermediate_size": int(tc["intermediate_size"]),
        "vocab_size": int(tc["vocab_size"]),
        "num_attention_heads": int(tc["num_attention_heads"]),
        "head_dim": int(tc["head_dim"]),
        "global_head_dim": int(tc["global_head_dim"]),
        "num_key_value_heads": int(tc["num_key_value_heads"]),
        "num_global_key_value_heads": int(tc["num_global_key_value_heads"]),
        "num_kv_shared_layers": int(tc["num_kv_shared_layers"]),
        "sliding_window": int(tc["sliding_window"]),
        "rms_norm_eps": float(tc["rms_norm_eps"]),
        "attention_k_eq_v": bool(tc["attention_k_eq_v"]),
        "layer_is_full_attention": layer_is_full,
        "rope_theta_sliding": float(rp[ENCODER_SLIDING_ATTENTION]["rope_theta"]),
        "rope_theta_full": float(rp[ENCODER_FULL_ATTENTION]["rope_theta"]),
        # See the CONTRACT note above: sliding has no partial_rotary_factor key
        # in the source (full rotary), 1.0 is the documented fill, not a guess.
        "rope_partial_rotary_factor_sliding": 1.0,
        "rope_partial_rotary_factor_full": float(rp[ENCODER_FULL_ATTENTION]["partial_rotary_factor"]),
    }


def write_encoder_config_kv(writer: "gguf.GGUFWriter", kv: dict) -> None:
    writer.add_uint32("ltx2.encoder.block_count", kv["block_count"])
    writer.add_uint32("ltx2.encoder.hidden_size", kv["hidden_size"])
    writer.add_uint32("ltx2.encoder.intermediate_size", kv["intermediate_size"])
    writer.add_uint32("ltx2.encoder.vocab_size", kv["vocab_size"])
    writer.add_uint32("ltx2.encoder.num_attention_heads", kv["num_attention_heads"])
    writer.add_uint32("ltx2.encoder.head_dim", kv["head_dim"])
    writer.add_uint32("ltx2.encoder.global_head_dim", kv["global_head_dim"])
    writer.add_uint32("ltx2.encoder.num_key_value_heads", kv["num_key_value_heads"])
    writer.add_uint32("ltx2.encoder.num_global_key_value_heads", kv["num_global_key_value_heads"])
    writer.add_uint32("ltx2.encoder.num_kv_shared_layers", kv["num_kv_shared_layers"])
    writer.add_uint32("ltx2.encoder.sliding_window", kv["sliding_window"])
    writer.add_float32("ltx2.encoder.rms_norm_eps", kv["rms_norm_eps"])
    writer.add_bool("ltx2.encoder.attention_k_eq_v", kv["attention_k_eq_v"])
    writer.add_array("ltx2.encoder.layer_is_full_attention", kv["layer_is_full_attention"])
    writer.add_float32("ltx2.encoder.rope_theta_sliding", kv["rope_theta_sliding"])
    writer.add_float32("ltx2.encoder.rope_theta_full", kv["rope_theta_full"])
    writer.add_float32("ltx2.encoder.rope_partial_rotary_factor_sliding",
                        kv["rope_partial_rotary_factor_sliding"])
    writer.add_float32("ltx2.encoder.rope_partial_rotary_factor_full",
                        kv["rope_partial_rotary_factor_full"])


def check_v_proj_matches_layer_types(keys: list[str], layer_is_full: list[int], encoder_path: Path) -> None:
    """Cross-check the checkpoint's actual v_proj presence/absence against
    what layer_types says it should be. This is the fact that explains the
    checkpoint's one confusing feature (v_proj present on only 40/48 layers)
    -- so if the two disagree, gemma_config and the tensor data have diverged
    and this is exactly the kind of thing that must fail loudly, naming the
    layer, rather than produce a GGUF whose conformance check (Task 7b's C++
    side) would then encode the wrong expectation."""
    key_set = set(keys)
    for i, is_full in enumerate(layer_is_full):
        name = f"model.layers.{i}.self_attn.v_proj.weight"
        present = name in key_set
        if is_full and present:
            raise RuntimeError(
                f"FATAL: layer_types says block {i} is \"{ENCODER_FULL_ATTENTION}\" "
                f"(attention_k_eq_v -> no v_proj expected) but {encoder_path} carries "
                f"\"{name}\" anyway. gemma_config and the tensor data have diverged."
            )
        if not is_full and not present:
            raise RuntimeError(
                f"FATAL: layer_types says block {i} is \"{ENCODER_SLIDING_ATTENTION}\" "
                f"(v_proj expected) but {encoder_path} has no \"{name}\". gemma_config "
                f"and the tensor data have diverged."
            )


def human_bytes(n: int) -> str:
    v = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024.0:
            return f"{v:.2f} {unit}"
        v /= 1024.0
    return f"{v:.2f} PB"


# ---------------------------------------------------------------------------
# Output dtype policy
# ---------------------------------------------------------------------------
#
# bf16 is the output dtype for everything, and for the shipped LTX-2.5
# checkpoints that is BIT-EXACT rather than a downcast. MEASURED from the
# safetensors headers on disk: the encoder is 681/681 BF16 (its other 5
# tensors are U8 JSON blobs that are consumed or dropped, never written), the
# conv video VAE 170/170 BF16, the audio artifact 1329/1329 BF16. The
# precision of `audio_vae.per_channel_statistics.*` (which set the audio
# output LEVEL) and of `vocoder.mel_stft.*` was therefore already spent by the
# checkpoint publisher; widening them to f32 here would double their size and
# recover nothing.
#
# What was missing was the CHECK, not the width. Two guards now stand where
# the blanket `tensor.to(torch.float32)` used to:
#
#   * a tensor whose SOURCE dtype is not a float type aborts by name, instead
#     of being reinterpreted as bf16 garbage;
#   * a tensor in PRECISION_CRITICAL_TENSORS whose source is WIDER than bf16
#     (f32/f64) is written as F32 rather than truncated to ~3 significant
#     decimal digits.
#
# The F32 branch cannot produce a file the loader refuses: both C++ readers of
# those four tensors already accept either dtype -- `aud_read_f32`
# (src/llama-ltx2-audio.cpp:557) handles F32/BF16/F16 and `aud_f32`
# (:78) casts anything non-F32 -- so old (all-bf16) and new files both load.
#
# The bf16 path also no longer widens to f32 first when the source is already
# bf16: the bytes are reinterpreted, which is both exact and a third of the
# peak RAM the f32 round trip cost, in a script whose whole point is
# streaming one tensor at a time.

# Small tensors whose ABSOLUTE values set output level / basis geometry rather
# than being one term among thousands in a matmul.
PRECISION_CRITICAL_TENSORS = (
    "audio_vae.per_channel_statistics.mean-of-means",
    "audio_vae.per_channel_statistics.std-of-means",
    "vocoder.mel_stft.mel_basis",
    "vocoder.mel_stft.stft_fn.forward_basis",
)

# safetensors dtype string -> bytes per element. Anything not in here is not a
# float and is refused.
SAFETENSORS_FLOAT_DTYPES = ("BF16", "F16", "F32", "F64")


def output_dtype_for(name: str, src_dtype: str, tag: str) -> str:
    """Decide the GGUF dtype for one tensor from its SOURCE dtype and name."""
    if src_dtype not in SAFETENSORS_FLOAT_DTYPES:
        raise SystemExit(
            f"[{tag}] tensor {name!r} has source dtype {src_dtype!r}, which is not one of "
            f"{SAFETENSORS_FLOAT_DTYPES}. This converter writes float weights; reinterpreting "
            "an integer/bool tensor as bf16 would produce a GGUF full of garbage that still "
            "loads. Refusing -- teach the converter what this tensor is."
        )
    if src_dtype in ("F32", "F64") and name in PRECISION_CRITICAL_TENSORS:
        return "F32"
    return "BF16"


def tensor_out_nbytes(shape: tuple[int, ...], out_dtype: str) -> int:
    n = int(np.prod(shape)) if shape else 1
    return n * (4 if out_dtype == "F32" else 2)


def pack_tensor(tensor: torch.Tensor, out_dtype: str) -> np.ndarray:
    """Convert one torch tensor to the GGUF-ready byte/float array for
    `out_dtype`. Shape is irrelevant to the writer (it asserts on nbytes only),
    so the bf16 fast path is free to flatten."""
    if out_dtype == "F32":
        return np.ascontiguousarray(tensor.to(torch.float32).numpy())
    if tensor.dtype is torch.bfloat16:
        # Already bf16: reinterpret the bytes. Bit-identical to the f32 round
        # trip below, without its 3x peak RAM.
        return tensor.contiguous().view(torch.int16).numpy().reshape(-1).view(np.uint8)
    data = tensor.to(torch.float32).numpy()
    return gguf.quants.quantize(data, gguf.GGMLQuantizationType.BF16)


def add_tensor_info_for(writer: gguf.GGUFWriter, name: str, shape: tuple[int, ...],
                        out_dtype: str, nbytes: int) -> None:
    """Register tensor metadata (name/shape/dtype/offset) without touching
    the tensor's data, so the GGUF header/tensor-info section can be written
    before any tensor payload is read from the source file. This is what
    makes the second pass (see write_tensor_data below) able to stream: by
    the time we get there, the file's layout is already fixed."""
    if out_dtype == "F32":
        writer.add_tensor_info(name, shape, np.dtype(np.float32), nbytes)
        return
    byte_shape = gguf.quant_shape_to_byte_shape(shape, gguf.GGMLQuantizationType.BF16)
    writer.add_tensor_info(name, byte_shape, np.dtype(np.uint8), nbytes, raw_dtype=gguf.GGMLQuantizationType.BF16)


def classify_prefix(key: str, keep_prefixes: tuple[str, ...], drop_prefixes: tuple[str, ...],
                     tokenizer_keys: tuple[str, ...] = ()) -> str:
    if key in tokenizer_keys:
        return "tokenizer"
    if any(key.startswith(p) for p in keep_prefixes):
        return "keep"
    if any(key.startswith(p) for p in drop_prefixes):
        return "drop"
    raise RuntimeError(
        f"unrecognized tensor prefix for key {key!r}: not in the keep list "
        f"{keep_prefixes}, the drop list {drop_prefixes}, nor the tokenizer "
        f"key list {tokenizer_keys}. Refusing to silently include or "
        f"exclude it -- update the converter explicitly."
    )


def does_token_look_special(token: str) -> bool:
    """Standalone copy of TextModel.does_token_look_special from
    convert_hf_to_gguf.py (that classmethod lives on a class we don't
    subclass here, so the heuristic is duplicated verbatim rather than
    imported)."""
    seems_special = token in ("<pad>", "<mask>", "<2mass>", "[@BOS@]")
    seems_special = seems_special or (token.startswith("<|") and token.endswith("|>"))
    seems_special = seems_special or (token.startswith("<｜") and token.endswith("｜>"))
    seems_special = seems_special or (token.startswith("<unused") and token.endswith(">"))
    return seems_special


def build_gemma4_vocab(tokenizer_dir: Path) -> tuple[list[bytes], list[float], list[int]]:
    """Build tokenizer.ggml.* token/score/type arrays for Gemma-4's
    BPE-with-SPM-emulation tokenizer.

    This is convert_hf_to_gguf.py's Gemma4Model.set_vocab(), copied (not
    imported: that method lives on a TextModel subclass with a full HF model
    directory, whereas here we only have two JSON blobs extracted from the
    safetensors checkpoint into `tokenizer_dir`) so the same
    tokenizer.ggml.model="llama" convention Task 7's Gemma-4 loading path
    already expects is reproduced exactly.

    Loads tokenizer.json with the low-level `tokenizers` library rather than
    `transformers.AutoTokenizer`/`PreTrainedTokenizerFast`: the checkpoint's
    tokenizer_config.json carries a Gemma-4 `extra_special_tokens` field as a
    *list* (`["<|video|>"]`), and the installed transformers version's
    `_set_model_specific_special_tokens()` assumes a dict and raises
    `AttributeError: 'list' object has no attribute 'keys'` on it. The
    low-level `tokenizers.Tokenizer` has no such special-token bookkeeping
    and reads vocab/merges/added-tokens directly from tokenizer.json, so it
    sidesteps the incompatibility entirely.
    """
    import json as _json

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
    vocab = tok.get_vocab()  # token string -> id, includes added tokens
    vocab_size = len(vocab)

    with open(tokenizer_dir / "tokenizer.json") as f:
        tj = _json.load(f)
    bpe_merges = tj["model"]["merges"]
    merge_rank: dict[str, int] = {}
    for i, merge_pair in enumerate(bpe_merges):
        merged = merge_pair[0] + merge_pair[1]
        merge_rank[merged] = i

    reverse_vocab = {id_: tok_str for tok_str, id_ in vocab.items()}
    added_tokens_decoder = tok.get_added_tokens_decoder()  # id -> AddedToken(.content, .special)
    added_vocab = {at.content for at in added_tokens_decoder.values()}

    byte_token_re = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")

    tokens: list[bytes] = []
    scores: list[float] = []
    toktypes: list[int] = []

    for i in range(vocab_size):
        if i not in reverse_vocab:
            tokens.append(f"[PAD{i}]".encode("utf-8"))
            scores.append(-10000.0)
            toktypes.append(gguf.TokenType.UNUSED)
        else:
            token_str: str = reverse_vocab[i]

            if token_str in added_vocab:
                if added_tokens_decoder[i].special or does_token_look_special(token_str):
                    toktypes.append(gguf.TokenType.CONTROL)
                else:
                    toktypes.append(gguf.TokenType.USER_DEFINED)
                scores.append(-1000.0)
            elif byte_token_re.match(token_str):
                toktypes.append(gguf.TokenType.BYTE)
                scores.append(0.0)
            elif does_token_look_special(token_str):
                toktypes.append(gguf.TokenType.CONTROL)
                scores.append(-1000.0)
            else:
                toktypes.append(gguf.TokenType.NORMAL)
                if token_str in merge_rank:
                    scores.append(-float(merge_rank[token_str]))
                else:
                    scores.append(-100000.0)

            tokens.append(token_str.encode("utf-8"))

    return tokens, scores, toktypes


def top_level_prefix(key: str) -> str:
    return key.split(".")[0] + ("." if "." in key else "")


# ---------------------------------------------------------------------------
# Encoder conversion
# ---------------------------------------------------------------------------

def convert_encoder(encoder_path: Path, outdir: Path) -> None:
    out_path = outdir / "ltx2-text-encoder-bf16.gguf"
    # M24: build into a sibling temp path and rename only once the file is
    # complete, so an aborted pass 2 cannot leave a truncated
    # ltx2-text-encoder-bf16.gguf that the substring-matching finder in
    # src/llama-video-diffusion.cpp:1374-1446 would happily select. The
    # ".partial" suffix means the leftover is not even a .gguf to that scan.
    tmp_path = out_path.with_name(out_path.name + ".partial")
    print(f"[encoder] {encoder_path} -> {out_path}")

    kept_count: dict[str, int] = {}
    kept_bytes: dict[str, int] = {}
    dropped_count: dict[str, int] = {}
    dropped_bytes: dict[str, int] = {}
    tokenizer_bytes: dict[str, int] = {}

    writer = None
    try:
        with tempfile.TemporaryDirectory(prefix="ltx2_tokenizer_") as tmpdir_str, \
                safe_open(str(encoder_path), framework="pt") as f:
            tmpdir = Path(tmpdir_str)
            keys = list(f.keys())

            # Fail loudly, before any output file is even opened, if gemma_config
            # is absent or malformed -- see the CONTRACT comment above
            # ENCODER_FULL_ATTENTION for what this carries and why.
            text_config = parse_gemma_text_config(f.metadata(), encoder_path)
            encoder_kv = encoder_config_kv(text_config)
            check_v_proj_matches_layer_types(keys, encoder_kv["layer_is_full_attention"], encoder_path)
            print(f"[encoder] gemma_config: {encoder_kv['block_count']} layers, "
                  f"{sum(encoder_kv['layer_is_full_attention'])} full_attention "
                  f"(v_proj-less) at {[i for i, v in enumerate(encoder_kv['layer_is_full_attention']) if v]}")

            writer = gguf.GGUFWriter(str(tmp_path), "ltx2-encoder", use_temp_file=False)
            # GGUFWriter.__init__ already calls add_architecture() using `arch`.
            writer.add_uint32("ltx2.caption_channels", CAPTION_CHANNELS)
            writer.add_uint32("ltx2.aggregate_layers", AGGREGATE_LAYERS)
            writer.add_uint32("ltx2.video_dim", VIDEO_DIM)
            writer.add_uint32("ltx2.audio_dim", AUDIO_DIM)
            write_encoder_config_kv(writer, encoder_kv)

            # --- pass 1: classify every key, register raw-tensor info (no tensor
            # data touched yet), and extract the tokenizer JSON blobs to disk. ---
            keep_keys: list[str] = []
            keep_shapes: dict[str, tuple[int, ...]] = {}
            keep_dtypes: dict[str, str] = {}
            seen_tokenizer_keys: set[str] = set()

            for key in keys:
                slice_ = f.get_slice(key)
                shape = tuple(slice_.get_shape())
                nbytes = int(np.prod(shape)) * 2 if shape else 2  # bf16 == 2 bytes/elem
                pre = top_level_prefix(key)

                verdict = classify_prefix(key, ENCODER_KEEP_PREFIXES, ENCODER_DROP_PREFIXES, ENCODER_TOKENIZER_KEYS)

                if verdict == "tokenizer":
                    seen_tokenizer_keys.add(key)
                    tokenizer_bytes[key] = nbytes
                    out_name = "tokenizer.json" if key == "tokenizer_json" else "tokenizer_config.json"
                    (tmpdir / out_name).write_bytes(f.get_tensor(key).numpy().tobytes())
                    continue

                if verdict == "drop":
                    dropped_count[pre] = dropped_count.get(pre, 0) + 1
                    dropped_bytes[pre] = dropped_bytes.get(pre, 0) + nbytes
                    continue

                out_dtype = output_dtype_for(key, slice_.get_dtype(), "encoder")
                nbytes = tensor_out_nbytes(shape, out_dtype)
                kept_count[pre] = kept_count.get(pre, 0) + 1
                kept_bytes[pre] = kept_bytes.get(pre, 0) + nbytes
                keep_keys.append(key)
                keep_shapes[key] = shape
                keep_dtypes[key] = out_dtype
                add_tensor_info_for(writer, key, shape, out_dtype, nbytes)

            # Fail loudly if anything we require is missing -- no warn-and-continue.
            for req in REQUIRED_ENCODER_TENSORS:
                if req not in keep_keys:
                    writer.close()
                    raise RuntimeError(
                        f"FATAL: required tensor {req!r} is absent from {encoder_path}. "
                        f"Aborting conversion -- a silently missing aggregate projection "
                        f"would produce a model that loads and generates plausible garbage."
                    )
            for req in ENCODER_TOKENIZER_KEYS:
                if req not in seen_tokenizer_keys:
                    writer.close()
                    raise RuntimeError(
                        f"FATAL: required tokenizer asset {req!r} is absent from {encoder_path}. "
                        f"Aborting conversion -- without it the produced GGUF cannot turn "
                        f"text into token ids."
                    )

            video_shape = keep_shapes["text_embedding_projection.video_aggregate_embed.weight"]
            audio_shape = keep_shapes["text_embedding_projection.audio_aggregate_embed.weight"]
            if video_shape != EXPECTED_VIDEO_AGGREGATE_SHAPE:
                writer.close()
                raise RuntimeError(
                    f"FATAL: text_embedding_projection.video_aggregate_embed.weight has "
                    f"shape {video_shape}, expected {EXPECTED_VIDEO_AGGREGATE_SHAPE}"
                )
            if audio_shape != EXPECTED_AUDIO_AGGREGATE_SHAPE:
                writer.close()
                raise RuntimeError(
                    f"FATAL: text_embedding_projection.audio_aggregate_embed.weight has "
                    f"shape {audio_shape}, expected {EXPECTED_AUDIO_AGGREGATE_SHAPE}"
                )

            # Standard tokenizer.ggml.* KV, built the same way convert_hf_to_gguf.py's
            # Gemma4Model.set_vocab() does, so Task 7 can use the existing Gemma-4
            # vocab loading path instead of a bespoke one.
            tokens, scores, toktypes = build_gemma4_vocab(tmpdir)
            writer.add_tokenizer_model("llama")
            writer.add_tokenizer_pre("default")
            writer.add_token_list(tokens)
            writer.add_token_scores(scores)
            writer.add_token_types(toktypes)
            writer.add_add_space_prefix(False)
            special_vocab = gguf.SpecialVocab(tmpdir, load_merges=False, n_vocab=len(tokens))
            special_vocab.add_to_gguf(writer)
            print(f"[encoder] tokenizer: {len(tokens)} tokens (tokenizer.ggml.model=llama), "
                  f"special token ids: {special_vocab.special_token_ids}")

            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()

            # --- pass 2: stream tensor data straight to disk, one tensor at a
            # time, in the same order tensor info was registered in pass 1. ---
            for key in keep_keys:
                tensor = f.get_tensor(key)  # streamed: one tensor read at a time
                data = pack_tensor(tensor, keep_dtypes[key])
                writer.write_tensor_data(data)
                del tensor, data

            writer.close()
            writer = None
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except OSError as close_err:
                print(f"[dit] warning: failed to close partial writer: {close_err}", file=sys.stderr)
        tmp_path.unlink(missing_ok=True)
        raise

    tmp_path.replace(out_path)

    print("\n[encoder] kept prefixes (tensors, bytes):")
    for pre in sorted(kept_count):
        print(f"    {pre:30s} {kept_count[pre]:5d} tensors  {human_bytes(kept_bytes[pre])}")
    print("[encoder] dropped prefixes (tensors, bytes):")
    for pre in sorted(dropped_count):
        print(f"    {pre:30s} {dropped_count[pre]:5d} tensors  {human_bytes(dropped_bytes[pre])}")
    print("[encoder] consumed for tokenizer vocab (not copied as raw tensors):")
    for key in sorted(tokenizer_bytes):
        print(f"    {key:40s} {human_bytes(tokenizer_bytes[key])}")
    total_kept = sum(kept_bytes.values())
    total_dropped = sum(dropped_bytes.values())
    total_tokenizer = sum(tokenizer_bytes.values())
    print(f"[encoder] total kept:               {human_bytes(total_kept)}")
    print(f"[encoder] total dropped:            {human_bytes(total_dropped)}")
    print(f"[encoder] total consumed (tokenizer): {human_bytes(total_tokenizer)}")
    print(f"[encoder] output:        {out_path} ({human_bytes(out_path.stat().st_size)})")


# ---------------------------------------------------------------------------
# VAE conversion
# ---------------------------------------------------------------------------

# The conv video VAE's decode geometry. The checkpoint carries the weights but
# no config, so the geometry lives here -- and is CHECKED against the weight
# shapes below, so a checkpoint that disagrees fails conversion rather than
# silently producing a GGUF whose KV lies about the model.
#
# Each upsample stage is a causal 3x3x3 conv whose output channels are then
# depth-to-space'd by (stride_t, stride_h, stride_w) / upscale_factor. That is
# what fixes out_ch = in_ch * st*sh*sw / upscale:
#
#   up_blocks.1  1024 -> 4096  stride (2,2,2) upscale 2  -> 512 ch
#   up_blocks.3   512 -> 4096  stride (2,2,2) upscale 1  -> 512 ch
#   up_blocks.5   512 ->  512  stride (2,1,1) upscale 2  -> 256 ch
#   up_blocks.7   256 ->  512  stride (1,2,2) upscale 2  -> 128 ch
#
# temporal compression = 2*2*2 = 8; spatial = 2*2*2 = 8, times the final 4x4
# unpatchify at conv_out (48 = 3 RGB * 4 * 4) = 32.
VIDEO_CONV_UPSAMPLES = [
    # (up_blocks index, stride_t, stride_h, stride_w, upscale_factor)
    (1, 2, 2, 2, 2),
    (3, 2, 2, 2, 1),
    (5, 2, 1, 1, 2),
    (7, 1, 2, 2, 2),
]


# ---------------------------------------------------------------------------
# Named-key config access, shared by both VAE geometry paths
# ---------------------------------------------------------------------------
#
# `safe_open(...).metadata()` returns None when the file has no __metadata__
# block, so `f.metadata()["config"]` is a TypeError on a checkpoint that was
# saved without one, and every deep index below it is a bare KeyError naming
# nothing. The encoder half of this file validates every key by name
# (parse_gemma_text_config); these three helpers give the VAE half the same
# discipline: a missing/renamed key names itself, its path, and its siblings.


def vae_config_from_metadata(f, vae_path: Path, tag: str) -> dict:
    """Read and JSON-decode __metadata__["config"], or abort naming the file."""
    md = f.metadata()
    if md is None:
        raise SystemExit(
            f"[{tag}] {vae_path} has no safetensors __metadata__ block at all, so it carries no "
            "\"config\". This converter takes the decode geometry from that config and refuses to "
            "invent it -- re-export the checkpoint with its config metadata."
        )
    if "config" not in md:
        raise SystemExit(
            f"[{tag}] {vae_path} has __metadata__ but no \"config\" key (has: {sorted(md)}). "
            "The decode geometry is read from that config and will not be guessed."
        )
    try:
        cfg = json.loads(md["config"])
    except json.JSONDecodeError as e:
        raise SystemExit(f"[{tag}] {vae_path} __metadata__[\"config\"] is not valid JSON: {e}") from e
    if not isinstance(cfg, dict):
        raise SystemExit(f"[{tag}] {vae_path} __metadata__[\"config\"] decoded to "
                         f"{type(cfg).__name__}, expected a JSON object")
    return cfg


def cfg_need(d, key, where: str, tag: str):
    """Fetch `d[key]`, aborting by NAME (and path) if it is absent or if `d` is
    not an object at all."""
    if not isinstance(d, dict):
        raise SystemExit(f"[{tag}] config {where} is {type(d).__name__}, expected an object "
                         f"carrying the key {key!r}")
    if key not in d:
        raise SystemExit(f"[{tag}] config {where} is missing required key {key!r} "
                         f"(it carries: {sorted(d)}). Refusing to guess it.")
    return d[key]


def cfg_section(d, key, where: str, tag: str) -> dict:
    """cfg_need plus the requirement that the value is itself an object."""
    v = cfg_need(d, key, where, tag)
    if not isinstance(v, dict):
        raise SystemExit(f"[{tag}] config {where}[{key!r}] is {type(v).__name__}, expected an object")
    return v


def video_conv_geometry(f, vae_path: Path) -> dict:
    """Derive + verify the conv video VAE decode geometry from weight shapes.

    Raises SystemExit naming the offending tensor if the checkpoint does not
    match VIDEO_CONV_UPSAMPLES, so a silently-wrong KV block is impossible.
    """
    tag = "video-conv-vae"

    def shape(key: str):
        if key not in f.keys():
            raise SystemExit(f"[video-conv-vae] missing tensor {key!r}; cannot derive decode geometry")
        return tuple(f.get_slice(key).get_shape())

    def need(d, key, where):
        return cfg_need(d, key, where, tag)

    # conv weights are PyTorch conv3d [out, in, kD, kH, kW]
    latent_ch = shape("decoder.conv_in.conv.weight")[1]
    out_patched = shape("decoder.conv_out.conv.weight")[0]

    # The config's `decoder_blocks` is written in ENCODER order; the decoder
    # walks it reversed, which is what makes the flat `up_blocks.N` list
    # alternate res-stage / upsample. Rebuilding VIDEO_CONV_UPSAMPLES from it
    # turns the stride table from an assumption into a reading of the config.
    cfg = cfg_section(vae_config_from_metadata(f, vae_path, tag), "vae", "(root)", tag)
    stride_of = {"compress_all": (2, 2, 2), "compress_time": (2, 1, 1), "compress_space": (1, 2, 2)}
    decoder_blocks = need(cfg, "decoder_blocks", "[\"vae\"]")
    from_cfg = []
    for i, entry in enumerate(reversed(decoder_blocks)):
        if not (isinstance(entry, (list, tuple)) and len(entry) == 2):
            raise SystemExit(f"[video-conv-vae] config [\"vae\"][\"decoder_blocks\"] entry {i} is "
                             f"{entry!r}, expected a (name, kwargs) pair")
        name, kw = entry
        if name == "res_x":
            continue
        if name not in stride_of:
            raise SystemExit(f"[video-conv-vae] config decoder block {name!r} is not a known upsample; "
                             "the `_res` (residual) variants are NOT what this decoder uses")
        st, sh, sw = stride_of[name]
        from_cfg.append((i, st, sh, sw,
                         int(need(kw, "multiplier", f"[\"vae\"][\"decoder_blocks\"][{i}][1]"))))
    if from_cfg != VIDEO_CONV_UPSAMPLES:
        raise SystemExit(f"[video-conv-vae] config decoder_blocks imply upsamples {from_cfg}, but "
                         f"VIDEO_CONV_UPSAMPLES says {VIDEO_CONV_UPSAMPLES}")

    t_comp, s_comp = 1, 1
    for idx, st, sh, sw, up in VIDEO_CONV_UPSAMPLES:
        key = f"decoder.up_blocks.{idx}.conv.conv.weight"
        w_out, w_in = shape(key)[0], shape(key)[1]
        want = w_in * st * sh * sw // up
        if w_out != want:
            raise SystemExit(
                f"[video-conv-vae] {key} has out_channels={w_out}, but stride "
                f"({st},{sh},{sw}) / upscale {up} on in_channels={w_in} implies {want}. "
                "VIDEO_CONV_UPSAMPLES does not describe this checkpoint."
            )
        t_comp *= st
        s_comp *= sh  # sh == sw for every stage in this checkpoint

    # The checkpoint DOES carry its own config -- as a JSON string in the
    # safetensors header metadata, not as a sidecar file. Everything below was
    # first derived from weight shapes alone; now that the config is in hand it
    # is CHECKED against it, and a disagreement aborts the conversion. The
    # config is also what settles `causal_decoder`, which no shape can reveal
    # and which decides how the decoder pads in time.
    if need(cfg, "_class_name", "[\"vae\"]") != "CausalVideoAutoencoder":
        raise SystemExit(f"[video-conv-vae] config _class_name is {cfg.get('_class_name')!r}, "
                         "expected 'CausalVideoAutoencoder' -- this is not the conv VAE")
    for key, want in (("latent_channels", latent_ch), ("dims", 3)):
        if need(cfg, key, "[\"vae\"]") != want:
            raise SystemExit(f"[video-conv-vae] config {key}={cfg[key]} disagrees with the weights ({want})")
    if need(cfg, "norm_layer", "[\"vae\"]") != "pixel_norm":
        raise SystemExit(f"[video-conv-vae] config norm_layer={cfg['norm_layer']!r}; the decoder this "
                         "converter describes is parameter-free pixel_norm (== RMSNorm, eps 1e-8)")
    if need(cfg, "timestep_conditioning", "[\"vae\"]"):
        raise SystemExit("[video-conv-vae] config timestep_conditioning is true; the conv decoder "
                         "would then need scale_shift tables that this checkpoint does not carry")
    if float(need(cfg, "scaling_factor", "[\"vae\"]")) != 1.0:
        raise SystemExit(f"[video-conv-vae] config scaling_factor={cfg['scaling_factor']}; the decode "
                         "path assumes 1.0 and does not rescale latents")
    if need(cfg, "spatial_padding_mode", "[\"vae\"]") != "zeros":
        raise SystemExit(f"[video-conv-vae] config spatial_padding_mode={cfg['spatial_padding_mode']!r}, "
                         "expected 'zeros'")

    # conv_out emits patch_size^2 * out_channels (patch_size_t == 1).
    patch = int(need(cfg, "patch_size", "[\"vae\"]"))
    rgb = out_patched // (patch * patch)
    if rgb * patch * patch != out_patched:
        raise SystemExit(
            f"[video-conv-vae] decoder.conv_out emits {out_patched} channels, "
            f"which is not divisible by patch_size^2 = {patch*patch}"
        )
    if need(cfg, "out_channels", "[\"vae\"]") != rgb:
        raise SystemExit(f"[video-conv-vae] config out_channels={cfg['out_channels']} disagrees with "
                         f"decoder.conv_out ({rgb})")
    s_comp *= patch

    return {
        # DECISIVE and NOT derivable from any weight shape: with
        # causal_decoder=false the decoder pads time by REPLICATING the first
        # frame (k-1)//2 times on the left AND the last frame (k-1)//2 times on
        # the right -- not the (k-1)-on-the-left causal pad, and emphatically
        # not the zero pad the repo's shared vae_causal_conv3d does.
        "ltx2.vae.causal_decoder":        1 if need(cfg, "causal_decoder", "[\"vae\"]") else 0,
        "ltx2.vae.config":                json.dumps(cfg, separators=(",", ":")),
        # Flat (stride_t, stride_h, stride_w) triples, one per upsample, in
        # decoder order. NOT derivable from weight shapes -- only the PRODUCT
        # st*sh*sw is, so (2,1,1) and (1,2,2) are indistinguishable from the
        # channel counts alone. Read from the config above and checked against
        # them, then carried here so the C++ decoder reads the factorisation
        # instead of guessing it.
        "ltx2.vae.upsample_strides":      [int(v) for _, st, sh, sw, _ in VIDEO_CONV_UPSAMPLES
                                           for v in (st, sh, sw)],
        "ltx2.vae.latent_channels":       int(latent_ch),
        "ltx2.vae.out_channels":          int(rgb),
        "ltx2.vae.patch_size":            int(patch),
        "ltx2.vae.patch_size_t":          1,
        "ltx2.vae.spatial_compression":   int(s_comp),
        "ltx2.vae.temporal_compression":  int(t_comp),
        "ltx2.vae.norm_eps":              1e-8,
    }


# ---------------------------------------------------------------------------
# Audio decode geometry
# ---------------------------------------------------------------------------
#
# The audio artifact is NOT a small VAE. 1,329 tensors, of which 102 are
# `audio_vae.*` and 1,227 are `vocoder.*`. The decode chain the weights
# actually require is
#
#   latent -> audio VAE decoder -> log-mel -> BigVGAN vocoder (16 kHz stereo)
#          -> stored-basis mel -> BWE generator -> +48 kHz high band
#
# Like the video VAE, this checkpoint carries its OWN config as a JSON string
# in the safetensors header metadata under the key "config". Everything below
# is read from there and CHECKED against the weight shapes; a disagreement
# aborts the conversion by name rather than producing a GGUF whose KV lies.
#
# Three facts the config does NOT state and that were settled by measurement
# against the weights (see tests/ltx2-audio-reference.py, which reproduces
# each number):
#
#   * `snake_logscale`. SnakeBeta's alpha/beta are stored centred on 0 and take
#     both signs, which is the `alpha_logscale=True` signature (init zeros,
#     exp applied); with logscale off the 1/(beta+eps) factor goes negative.
#     Measured: vocoder(mel) reproduces the input mel at corr +0.8575 with
#     logscale on and +0.6786 with it off.
#   * `causality_axis: "height"` fixes the VAE image layout as
#     [B, C, H=time, W=mel]: causal (k-1, 0) padding on H, zeros on W, and BOTH
#     axes resampled by 2 per level. Measured by VAE encode->decode
#     reconstruction: +0.9691 for this one, +0.9664 for mel-axis-only and
#     <= +0.8204 for every other layout/padding/axis combination. The
#     checkpoint's `downsample_time: false` is NOT followed -- see below.
#   * The BWE generator emits a HIGH-BAND RESIDUAL, not a full-band signal:
#     0.02% of its output energy sits below 1 kHz and 75.6% above 8 kHz. The
#     48 kHz result is a band-limited 3x interpolation of the 16 kHz vocoder
#     output PLUS this residual.
AUDIO_MEL_CLIP = 1e-5      # dynamic_range_compression: log(clamp(mag, 1e-5))
AUDIO_NORM_EPS = 1e-8      # pixel_norm, parameter-free (no norm weights exist)

# `apply_final_activation` is the BWE config's analogue of `use_bias_at_final`,
# and it is FALSE while the checkpoint still carries act_post weights. The
# override -- run act_post anyway -- is decided HERE, from the weights, rather
# than asserted in prose:
#
#   BigVGAN's SnakeBeta initialises alpha and beta to zeros (log scale, so
#   exp(0) = 1). An act_post that was never trained therefore has alpha == 0 to
#   within round-off. This checkpoint's `vocoder.bwe_generator.act_post.act.alpha`
#   has mean -0.545 and std 0.213, every entry non-zero and FARTHER from the
#   initialisation than its own resblock activations -- it was trained, so
#   dropping it would discard a trained layer. (Measured effect of skipping it:
#   6.65% RMS on the residual, ~0.4% of the final signal, band profile
#   unchanged. Small, but wrong.)
#
# So: when the config says false, the weights must AGREE that the layer is
# untrained before this converter will believe it. If they do not, the flag is
# overridden and the override is recorded in KV as
# `<tag>.apply_final_activation` (what the decoder does) alongside
# `<tag>.config_apply_final_activation` (what the config said), so a checkpoint
# that changes either surfaces instead of being ignored. If a future checkpoint
# ships an act_post that really is at initialisation, this raises rather than
# silently running an identity-ish layer that was meant to be skipped.
AUDIO_ACT_POST_TRAINED_RMS = 0.05


def audio_geometry(f, vae_path: Path) -> dict:
    """Derive + verify the audio decode geometry. Aborts by tensor name."""
    tag = "audio-vae"

    def shape(key: str):
        if key not in f.keys():
            raise SystemExit(f"[audio-vae] missing tensor {key!r}; cannot derive decode geometry")
        return tuple(f.get_slice(key).get_shape())

    def need(d, key, where):
        return cfg_need(d, key, where, tag)

    def section(d, key, where):
        return cfg_section(d, key, where, tag)

    cfg = vae_config_from_metadata(f, vae_path, tag)
    av = section(cfg, "audio_vae", "(root)")
    dd = section(section(section(av, "model", "[\"audio_vae\"]"),
                         "params", "[\"audio_vae\"][\"model\"]"),
                 "ddconfig", "[\"audio_vae\"][\"model\"][\"params\"]")
    dd_at = "[\"audio_vae\"][\"model\"][\"params\"][\"ddconfig\"]"
    pre = section(av, "preprocessing", "[\"audio_vae\"]")
    vc = section(cfg, "vocoder", "(root)")
    voc = section(vc, "vocoder", "[\"vocoder\"]")
    bwe = section(vc, "bwe", "[\"vocoder\"]")

    # ---- audio VAE --------------------------------------------------------
    if need(dd, "norm_type", dd_at) != "pixel":
        raise SystemExit(f"[audio-vae] ddconfig norm_type={dd['norm_type']!r}; this converter "
                         "describes parameter-free pixel_norm (which is why no norm weights exist)")
    if need(dd, "causality_axis", dd_at) != "height":
        raise SystemExit(f"[audio-vae] ddconfig causality_axis={dd['causality_axis']!r}; the decoder "
                         "pads causally along H, and H is the axis this names")
    # `downsample_time` IS DELIBERATELY NOT ACTED ON. This used to abort when the
    # key was true, reasoning that "then the latent would carry z_channels *
    # mel_bins per step, not the 128 the transformer emits" -- a non-sequitur:
    # the time axis is orthogonal to the latent WIDTH, which is z_channels *
    # mel_latent_bins under either reading. The decoder resamples time by the
    # same factor it resamples mel (LTX2AudioUpsample takes a scalar
    # scale_factor), and both the encode->decode reconstruction (+0.9691 for
    # both axes against +0.9664 for mel alone) and the transformer's audio RoPE
    # clock say so; see `clock-and-colour.md` and ltx2_audio_temporal_compression.
    # The value the checkpoint carries is still in the verbatim
    # `ltx2.audio.config` KV; nothing derived here depends on it.
    _ = need(dd, "downsample_time", dd_at)
    if need(dd, "attn_resolutions", dd_at) or need(dd, "mid_block_add_attention", dd_at):
        raise SystemExit("[audio-vae] ddconfig asks for attention, which this checkpoint carries no "
                         "weights for")
    z_ch = need(dd, "z_channels", dd_at)
    if shape("audio_vae.decoder.conv_in.conv.weight")[1] != z_ch:
        raise SystemExit(f"[audio-vae] decoder.conv_in takes "
                         f"{shape('audio_vae.decoder.conv_in.conv.weight')[1]} channels, config says "
                         f"z_channels={z_ch}")
    if shape("audio_vae.encoder.conv_out.conv.weight")[0] != 2 * z_ch:
        raise SystemExit("[audio-vae] encoder.conv_out does not emit 2*z_channels (mean+logvar); "
                         "double_z is not what this checkpoint does")
    out_ch = shape("audio_vae.decoder.conv_out.conv.weight")[0]
    pre_audio = section(pre, "audio", "[\"audio_vae\"][\"preprocessing\"]")
    stereo = need(pre_audio, "stereo", "[\"audio_vae\"][\"preprocessing\"][\"audio\"]")
    if out_ch != need(dd, "out_ch", dd_at) or out_ch != (2 if stereo else 1):
        raise SystemExit(f"[audio-vae] decoder.conv_out emits {out_ch} channels; config out_ch="
                         f"{dd['out_ch']}, stereo={stereo}")
    n_lev = len(need(dd, "ch_mult", dd_at))
    mel_bins = need(dd, "mel_bins", dd_at)
    if mel_bins % (1 << (n_lev - 1)):
        raise SystemExit(f"[audio-vae] mel_bins={mel_bins} is not divisible by the "
                         f"{1 << (n_lev - 1)}x mel-axis compression of {n_lev} levels")
    mel_latent = mel_bins // (1 << (n_lev - 1))
    latent_ch = z_ch * mel_latent
    for nm in ("mean-of-means", "std-of-means"):
        n = shape(f"audio_vae.per_channel_statistics.{nm}")[0]
        if n != latent_ch:
            raise SystemExit(f"[audio-vae] per_channel_statistics.{nm} has {n} entries, but "
                             f"z_channels*mel_latent_bins = {z_ch}*{mel_latent} = {latent_ch}. "
                             "That product IS the transformer's audio_out_channels; a mismatch "
                             "means the latent layout below is wrong.")
    # The decoder must upsample the mel axis at every level except 0.
    for lev in range(n_lev):
        key = f"audio_vae.decoder.up.{lev}.upsample.conv.conv.weight"
        if (lev != 0) != (key in f.keys()):
            raise SystemExit(f"[audio-vae] decoder up level {lev}: upsample present={key in f.keys()}, "
                             f"expected {lev != 0}")

    # ---- the two generators ------------------------------------------------
    def gen_geometry(gen_tag, prefix, g, g_at):
        rates = need(g, "upsample_rates", g_at)
        uks = need(g, "upsample_kernel_sizes", g_at)
        rks = need(g, "resblock_kernel_sizes", g_at)
        dils = need(g, "resblock_dilation_sizes", g_at)
        if need(g, "resblock", g_at) != "AMP1":
            raise SystemExit(f"[audio-vae] {gen_tag} resblock={g['resblock']!r}; only AMP1 is implemented")
        if need(g, "activation", g_at) != "snakebeta":
            raise SystemExit(f"[audio-vae] {gen_tag} activation={g['activation']!r}; only snakebeta is "
                             "implemented")
        if len(rates) != len(uks):
            raise SystemExit(f"[audio-vae] {gen_tag} upsample_rates and upsample_kernel_sizes differ in length")
        if any(len(d) != len(dils[0]) for d in dils) or len(dils) != len(rks):
            raise SystemExit(f"[audio-vae] {gen_tag} resblock_dilation_sizes is not [len(rks)][n]")
        ch = need(g, "upsample_initial_channel", g_at)
        w = shape(f"{prefix}.conv_pre.weight")
        want_in = out_ch * mel_bins
        if tuple(w) != (ch, want_in, 7):
            raise SystemExit(f"[audio-vae] {prefix}.conv_pre has shape {w}, expected "
                             f"({ch}, {want_in}, 7) -- {out_ch} channels x {mel_bins} mel bins in, "
                             f"upsample_initial_channel out, kernel 7")
        for i, (u, uk) in enumerate(zip(rates, uks)):
            key = f"{prefix}.ups.{i}.weight"
            got = tuple(shape(key))
            want = (ch, ch // 2, uk)          # ConvTranspose1d [Cin, Cout, K]
            if got != want:
                raise SystemExit(f"[audio-vae] {key} has shape {got}, expected {want} for "
                                 f"upsample_rate {u} / kernel {uk}")
            if (uk - u) % 2:
                raise SystemExit(f"[audio-vae] {prefix} upsample {i}: kernel {uk} and stride {u} give "
                                 "a fractional padding (uk-u)//2")
            ch //= 2
        n_rb = len(rates) * len(rks)
        if f"{prefix}.resblocks.{n_rb}.convs1.0.weight" in f.keys():
            raise SystemExit(f"[audio-vae] {prefix} has more than {n_rb} resblocks")
        for i in range(len(rates)):
            for j, k in enumerate(rks):
                r = i * len(rks) + j
                for l in range(len(dils[j])):
                    got = tuple(shape(f"{prefix}.resblocks.{r}.convs1.{l}.weight"))
                    if got[2] != k:
                        raise SystemExit(f"[audio-vae] {prefix}.resblocks.{r}.convs1.{l} has kernel "
                                         f"{got[2]}, config resblock_kernel_sizes says {k}")
        pw = tuple(shape(f"{prefix}.conv_post.weight"))
        if pw != (out_ch, ch, 7):
            raise SystemExit(f"[audio-vae] {prefix}.conv_post has shape {pw}, expected ({out_ch}, {ch}, 7)")
        has_bias = f"{prefix}.conv_post.bias" in f.keys()
        if has_bias != bool(need(g, "use_bias_at_final", g_at)):
            raise SystemExit(f"[audio-vae] {prefix}.conv_post bias present={has_bias} but config "
                             f"use_bias_at_final={g['use_bias_at_final']}")

        # The same discipline for `apply_final_activation`. See the block
        # comment on AUDIO_ACT_POST_TRAINED_RMS.
        cfg_apply = bool(g.get("apply_final_activation", True))
        alpha = f.get_tensor(f"{prefix}.act_post.act.alpha").float().numpy()
        beta = f.get_tensor(f"{prefix}.act_post.act.beta").float().numpy()
        a_rms = float(np.sqrt((alpha.astype(np.float64) ** 2).mean()))
        b_rms = float(np.sqrt((beta.astype(np.float64) ** 2).mean()))
        trained = a_rms > AUDIO_ACT_POST_TRAINED_RMS or b_rms > AUDIO_ACT_POST_TRAINED_RMS
        apply_act = cfg_apply or trained
        if not cfg_apply and not trained:
            raise SystemExit(
                f"[audio-vae] {prefix}: config apply_final_activation is false AND act_post is "
                f"at its zero initialisation (alpha RMS {a_rms:.4f}, beta RMS {b_rms:.4f}, "
                f"threshold {AUDIO_ACT_POST_TRAINED_RMS}). This checkpoint really does want the "
                "final activation skipped; the decoder would run it. Set "
                "ltx2.audio.*.apply_final_activation to 0 deliberately rather than letting this "
                "converter guess."
            )
        if not cfg_apply:
            print(f"[audio-vae] {prefix}: config apply_final_activation=false, but act_post was "
                  f"TRAINED (alpha RMS {a_rms:.4f}, beta RMS {b_rms:.4f} vs the "
                  f"{AUDIO_ACT_POST_TRAINED_RMS} zero-init threshold) -- running it. "
                  "The config's value is preserved as config_apply_final_activation.")
        total = 1
        for u in rates:
            total *= u
        return {
            f"ltx2.audio.{gen_tag}.upsample_rates":        [int(v) for v in rates],
            f"ltx2.audio.{gen_tag}.upsample_kernels":      [int(v) for v in uks],
            f"ltx2.audio.{gen_tag}.resblock_kernels":      [int(v) for v in rks],
            f"ltx2.audio.{gen_tag}.resblock_dilations":    [int(v) for row in dils for v in row],
            f"ltx2.audio.{gen_tag}.initial_channels":      int(need(g, "upsample_initial_channel", g_at)),
            f"ltx2.audio.{gen_tag}.upsample_total":        int(total),
            f"ltx2.audio.{gen_tag}.use_tanh_at_final":     1 if need(g, "use_tanh_at_final", g_at) else 0,
            f"ltx2.audio.{gen_tag}.use_bias_at_final":     1 if need(g, "use_bias_at_final", g_at) else 0,
            # what the decoder does, and what the config asked for. They differ
            # for the BWE, and the difference is a decision this converter makes
            # from the act_post weight statistics -- not one the C++ hardcodes.
            f"ltx2.audio.{gen_tag}.apply_final_activation":        1 if apply_act else 0,
            f"ltx2.audio.{gen_tag}.config_apply_final_activation": 1 if cfg_apply else 0,
        }

    kv = {}
    kv.update(gen_geometry("vocoder", "vocoder.vocoder", voc, "[\"vocoder\"][\"vocoder\"]"))
    kv.update(gen_geometry("bwe", "vocoder.bwe_generator", bwe, "[\"vocoder\"][\"bwe\"]"))

    stft = section(pre, "stft", "[\"audio_vae\"][\"preprocessing\"]")
    hop_length = need(stft, "hop_length", "[\"audio_vae\"][\"preprocessing\"][\"stft\"]")
    bwe_at = "[\"vocoder\"][\"bwe\"]"
    if kv["ltx2.audio.vocoder.upsample_total"] != hop_length:
        raise SystemExit(f"[audio-vae] the vocoder upsamples by "
                         f"{kv['ltx2.audio.vocoder.upsample_total']} but the training STFT hop is "
                         f"{hop_length}; one mel frame must become one hop of samples")
    sr = int(need(pre_audio, "sampling_rate", "[\"audio_vae\"][\"preprocessing\"][\"audio\"]"))
    if int(need(bwe, "input_sampling_rate", bwe_at)) != sr:
        raise SystemExit("[audio-vae] bwe input_sampling_rate disagrees with the audio sampling_rate")
    ratio = int(need(bwe, "output_sampling_rate", bwe_at)) // sr
    if kv["ltx2.audio.bwe.upsample_total"] != int(need(bwe, "hop_length", bwe_at)) * ratio:
        raise SystemExit(f"[audio-vae] the BWE upsamples by {kv['ltx2.audio.bwe.upsample_total']}, but "
                         f"hop {bwe['hop_length']} at {ratio}x rate implies "
                         f"{int(bwe['hop_length']) * ratio}")

    # ---- the BWE front-end mel, whose bases ARE in the checkpoint ----------
    n_fft = int(need(bwe, "n_fft", bwe_at))
    n_freq = n_fft // 2 + 1
    num_mels = int(need(bwe, "num_mels", bwe_at))
    if tuple(shape("vocoder.mel_stft.mel_basis")) != (num_mels, n_freq):
        raise SystemExit(f"[audio-vae] vocoder.mel_stft.mel_basis is "
                         f"{shape('vocoder.mel_stft.mel_basis')}, expected "
                         f"({bwe['num_mels']}, {n_freq}) for n_fft={n_fft}")
    if tuple(shape("vocoder.mel_stft.stft_fn.forward_basis")) != (2 * n_freq, 1, n_fft):
        raise SystemExit(f"[audio-vae] vocoder.mel_stft.stft_fn.forward_basis is "
                         f"{shape('vocoder.mel_stft.stft_fn.forward_basis')}, expected "
                         f"({2 * n_freq}, 1, {n_fft})")
    if num_mels != mel_bins:
        raise SystemExit("[audio-vae] the BWE mel has a different bin count than the VAE mel; the "
                         "decode path assumes one mel geometry")

    kv.update({
        "ltx2.audio.config":              json.dumps(cfg, separators=(",", ":")),
        "ltx2.audio.sample_rate":         sr,
        "ltx2.audio.output_sample_rate":  int(need(bwe, "output_sampling_rate", bwe_at)),
        "ltx2.audio.channels":            int(out_ch),
        "ltx2.audio.latent_channels":     int(latent_ch),
        "ltx2.audio.z_channels":          int(z_ch),
        "ltx2.audio.mel_bins":            int(mel_bins),
        "ltx2.audio.mel_latent_bins":     int(mel_latent),
        "ltx2.audio.vae_num_res_blocks":  int(need(dd, "num_res_blocks", dd_at)),
        "ltx2.audio.vae_num_levels":      int(n_lev),
        "ltx2.audio.hop_length":          int(hop_length),
        "ltx2.audio.bwe.hop_length":      int(need(bwe, "hop_length", bwe_at)),
        "ltx2.audio.bwe.n_fft":           n_fft,
        "ltx2.audio.norm_eps":            AUDIO_NORM_EPS,
        "ltx2.audio.mel_clip":            AUDIO_MEL_CLIP,
        # MEASURED, not stated by the config -- see the block comment above.
        "ltx2.audio.snake_logscale":      1,
        "ltx2.audio.bwe.is_residual":     1,
    })
    return kv


def ggml_4d_shape(name: str, shape: tuple[int, ...]) -> tuple[int, ...]:
    """Fold a PyTorch conv3d weight down to the four dimensions GGML can hold.

    GGML_MAX_DIMS is 4 and `gguf_init_from_file` REJECTS a tensor info with
    more -- "invalid number of dimensions: 5 > 4" -- so a conv3d weight written
    with its natural PyTorch rank produces a GGUF that cannot be opened at all.
    Folding [OC, IC, kD, kH, kW] to [OC*IC, kD, kH, kW] is a pure metadata
    change: the bytes are identical, and the result is exactly the kernel
    layout `ggml_conv_3d` documents (`a: [OC*IC, KD, KH, KW]`), with IC the
    faster of the two folded indices in both conventions.
    """
    if len(shape) <= 4:
        return shape
    if len(shape) != 5:
        raise SystemExit(f"[vae] tensor {name!r} has rank {len(shape)}; only rank<=5 is foldable")
    return (shape[0] * shape[1],) + tuple(shape[2:])


# The only VAE kinds this converter is ALLOWED to emit -- i.e. the ones a
# consumer in this tree can actually load.
#
#   video-conv : ltx2_vae_load (src/llama-ltx2-vae.cpp:367-377) accepts
#                ltx2.vae_kind == "video-conv" and nothing else.
#   audio      : ltx2_audio_load.
#
# The DIFFUSION video VAE ("video") is deliberately NOT here. Its decoder is a
# det_stages/diff_blocks sampler with attention and timestep conditioning that
# no loader in this tree implements, convert_vae emits no geometry KV for it,
# and ltx2_vae_load refuses it by name -- so converting it burned a multi-GB
# pass to produce ltx2-video-vae-bf16.gguf, a file that cannot load and that
# deploy/deployment/.../gen-finder-conventions.json documents as the trap the
# substring-matching finder must dodge. A converter that can only write files
# a loader accepts is the fix; when the diffusion decoder is implemented, add
# "video" here together with its geometry.
LOADABLE_VAE_KINDS = ("video-conv", "audio")


def convert_vae(vae_path: Path, outdir: Path, kind: str) -> None:
    if kind not in LOADABLE_VAE_KINDS:
        raise SystemExit(
            f"[{kind}-vae] refusing to convert: no loader in this tree accepts a VAE GGUF of kind "
            f"{kind!r} (loadable kinds: {LOADABLE_VAE_KINDS}). ltx2_vae_load takes only "
            "\"video-conv\", and convert_vae writes no geometry KV for anything else, so the "
            f"output would be a multi-GB ltx2-{kind}-vae-bf16.gguf that is rejected at load."
        )

    out_path = outdir / f"ltx2-{kind}-vae-bf16.gguf"
    # M24: write to a sibling temp path and rename only on success. A crashed
    # pass 2 used to leave a truncated ltx2-*-vae-bf16.gguf that
    # discover_ltx2_components (substring matching, src/llama-video-
    # diffusion.cpp:1374-1446) cannot tell from a complete one. The suffix does
    # NOT end in .gguf, so a leftover temp is invisible to that scan too.
    tmp_path = out_path.with_name(out_path.name + ".partial")
    print(f"[{kind}-vae] {vae_path} -> {out_path}")

    writer = None
    try:
        with safe_open(str(vae_path), framework="pt") as f:
            keys = list(f.keys())

            writer = gguf.GGUFWriter(str(tmp_path), "ltx2-vae", use_temp_file=False)
            # GGUFWriter.__init__ already calls add_architecture() using `arch`.
            writer.add_string("ltx2.vae_kind", kind)

            # The decode path needs geometry the checkpoint does not carry. Derive
            # it here (verified against weight shapes) so the C++ side reads it from
            # KV instead of hardcoding constants. Every LOADABLE_VAE_KINDS entry
            # MUST produce geometry -- an empty block means the loader would refuse
            # the file, which is exactly the bug this branch shipped.
            if kind == "video-conv":
                geometry = video_conv_geometry(f, vae_path)
            elif kind == "audio":
                geometry = audio_geometry(f, vae_path)
            else:
                raise SystemExit(f"[{kind}-vae] internal: kind is in LOADABLE_VAE_KINDS but "
                                 "convert_vae has no geometry path for it")
            if not geometry:
                raise SystemExit(f"[{kind}-vae] internal: geometry block is empty; the produced GGUF "
                                 "would carry no ltx2.* KV and be refused at load")
            for k, v in geometry.items():
                if isinstance(v, list):
                    writer.add_array(k, v)
                elif isinstance(v, str):
                    writer.add_string(k, v)
                elif isinstance(v, float):
                    writer.add_float32(k, v)
                else:
                    writer.add_uint32(k, v)

            # Pass 1: register tensor info only (cheap; no tensor data read yet).
            total_bytes = 0
            out_dtypes: dict[str, str] = {}
            for key in keys:
                slice_ = f.get_slice(key)
                shape = tuple(slice_.get_shape())
                out_dtypes[key] = output_dtype_for(key, slice_.get_dtype(), f"{kind}-vae")
                nbytes = tensor_out_nbytes(shape, out_dtypes[key])
                total_bytes += nbytes
                add_tensor_info_for(writer, key, ggml_4d_shape(key, shape), out_dtypes[key], nbytes)

            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()

            # Pass 2: stream tensor data straight to disk, one tensor at a time.
            for key in keys:
                tensor = f.get_tensor(key)
                data = pack_tensor(tensor, out_dtypes[key])
                writer.write_tensor_data(data)
                del tensor, data

            writer.close()
            writer = None
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except OSError as close_err:
                print(f"[dit] warning: failed to close partial writer: {close_err}", file=sys.stderr)
        tmp_path.unlink(missing_ok=True)
        raise

    tmp_path.replace(out_path)

    print(f"[{kind}-vae] {len(keys)} tensors, {human_bytes(total_bytes)} kept")
    print(f"[{kind}-vae] output: {out_path} ({human_bytes(out_path.stat().st_size)})")


# ---------------------------------------------------------------------------
# LTX-2.5 DiT Quantization Policy & Hardware-Matched Quantizers
#
# CRITICAL INVARIANT:
#   The 321+ structural/modulation tensors (adaln_single, scale_shift tables,
#   proj_out, patchify_proj, timestep embedders, q_norm/k_norm, biases,
#   learnable_registers, keyframes_abs_pos_embedding) MUST ALWAYS stay F32.
#   Quantizing any of them causes NaN / black frames or trajectory drift.
#
#   ONLY the 1,744 block & connector attention/FFN linear weight matrices
#   matched by _LTX2_QUANTIZE_RE may be quantized.
# ---------------------------------------------------------------------------

_LTX2_QUANTIZE_RE = re.compile(
    r"^(?:transformer_blocks\.\d+"
    r"|(?:video|audio)_embeddings_connector\.transformer_1d_blocks\.\d+)\."
    r"(?:"
    r"(?:attn1|attn2|audio_attn1|audio_attn2|audio_to_video_attn|video_to_audio_attn)\."
    r"(?:to_q|to_k|to_v|to_out\.0|to_gate_logits)\.weight"
    r"|(?:audio_)?ff\.net\.(?:0\.proj|2)\.weight"
    r")$"
)

LTX2_QUANT_CHOICES = ("none", "bf16", "nvfp4", "convrot_int8", "pq4_2")

# Canonical PQ4_2 constants (bit-exact match to ggml/src/ggml-common.h)
_PQ4_2_QK = 256
_PQ4_2_ROT = 128
_PQ4_2_SGN_B0 = 0xD23F7632D5A3CC0C
_PQ4_2_SGN_B1 = 0xF06A95C1AD97C152
_PQ4_2_MAG_LUT = np.array([
    [1,  1,  2,  3,  4,  5,  6,   8],
    [1,  3,  6,  8, 11, 14, 18,  23],
    [2,  5,  8, 12, 16, 21, 26,  35],
    [2,  7, 11, 16, 21, 27, 35,  47],
    [3,  8, 13, 19, 25, 32, 41,  54],
    [3,  9, 15, 22, 29, 37, 47,  62],
    [3, 10, 16, 23, 30, 39, 50,  66],
    [3, 10, 17, 24, 32, 41, 53,  70],
    [4, 11, 18, 26, 34, 43, 56,  74],
    [4, 11, 19, 27, 36, 46, 59,  78],
    [4, 12, 21, 30, 39, 50, 65,  85],
    [5, 14, 23, 32, 43, 55, 71,  93],
    [5, 15, 24, 35, 46, 59, 76, 101],
    [5, 16, 26, 38, 50, 64, 82, 109],
    [6, 17, 28, 40, 53, 68, 88, 116],
    [6, 18, 30, 43, 57, 73, 94, 124],
], dtype=np.float32)


def ltx2_keep_f32(name: str) -> bool:
    """True if this LTX-2.5 DiT tensor MUST stay F32 (never quantized)."""
    return _LTX2_QUANTIZE_RE.match(name) is None


def dit_output_dtype_for(name: str, shape: tuple[int, ...], quant_mode: str) -> str:
    """Determine the GGUF storage dtype for one LTX-2.5 DiT tensor.

    Strictly obeys _LTX2_QUANTIZE_RE: every structural/modulation/norm/bias
    tensor returns 'F32' regardless of quant_mode.
    """
    if quant_mode not in LTX2_QUANT_CHOICES:
        raise ValueError(f"Unsupported LTX-2.5 quant mode {quant_mode!r}; expected one of {LTX2_QUANT_CHOICES}")
    if ltx2_keep_f32(name):
        return "F32"
    if quant_mode == "none":
        return "F32"
    if quant_mode == "bf16":
        return "BF16"
    last_dim = int(shape[-1]) if shape else 0
    if quant_mode == "nvfp4":
        return "NVFP4" if (last_dim > 0 and last_dim % 64 == 0) else "F32"
    if quant_mode == "convrot_int8":
        return "CONVROT_INT8" if (last_dim > 0 and last_dim % 32 == 0) else "F32"
    if quant_mode == "pq4_2":
        return "PQ4_2" if (last_dim > 0 and last_dim % _PQ4_2_QK == 0) else "F32"
    return "F32"


def _fwht_last_axis(x: np.ndarray) -> np.ndarray:
    """Orthonormal Fast Walsh-Hadamard Transform along the last axis (power-of-2)."""
    n = x.shape[-1]
    assert n > 0 and (n & (n - 1)) == 0, f"FWHT requires power-of-2 size, got {n}"
    y = x.astype(np.float32, copy=True)
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :].copy()
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(*x.shape)
        h <<= 1
    y *= np.float32(1.0 / np.sqrt(float(n)))
    return y


def _pq4_2_sign_vec() -> np.ndarray:
    signs = np.ones(_PQ4_2_ROT, dtype=np.float32)
    for i in range(64):
        if (_PQ4_2_SGN_B0 >> i) & 1:
            signs[i] = -1.0
        if (_PQ4_2_SGN_B1 >> i) & 1:
            signs[64 + i] = -1.0
    return signs


def quantize_nvfp4(data: np.ndarray) -> np.ndarray:
    """Quantize FP32 tensor (last dim multiple of 64) to GGML_TYPE_NVFP4 (36 B / 64 elems).

    Bit-compatible with gguf.quants.NVFP4.dequantize_blocks (4x unsigned E4M3FN scales
    for 4 sub-blocks of 16 + 32 bytes packed E2M1 nibbles).
    """
    arr = np.ascontiguousarray(data, dtype=np.float32)
    n_elems = arr.size
    if n_elems % 64 != 0:
        raise ValueError(f"NVFP4 requires element count multiple of 64, got {n_elems}")
    n_super = n_elems // 64
    # Reshape to (n_super, 4, 16)
    blocks = arr.reshape(n_super, 4, 16)
    amax = np.max(np.abs(blocks), axis=-1)  # (n_super, 4)
    # NVFP4 kvalues are doubled {0, 1, 2, 3, 4, 6, 8, 12} with ue4m3_to_fp32 * 0.5,
    # so max representable value is 6.0 * raw_ue4m3. Scale raw_ue4m3 = amax / 6.0.
    d_bytes = gguf.quants.NVFP4.fp32_to_ue4m3(amax / np.float32(6.0))  # (n_super, 4) uint8
    d_eff = gguf.quants.NVFP4.ue4m3_to_fp32(d_bytes).reshape(n_super, 4, 1)  # already includes * 0.5

    inv_d = np.where(d_eff > 0.0, 1.0 / np.where(d_eff > 0.0, d_eff, 1.0), 0.0).astype(np.float32)
    scaled = blocks * inv_d  # in [-12, 12]
    signs = (scaled < 0.0).astype(np.uint8) << 3
    mag = np.abs(scaled)
    # Nearest bucket among {0, 1, 2, 3, 4, 6, 8, 12}; midpoints {0.5, 1.5, 2.5, 3.5, 5.0, 7.0, 10.0}
    code = np.zeros_like(signs)
    code = np.where(mag >= 0.5, 1, code)
    code = np.where(mag >= 1.5, 2, code)
    code = np.where(mag >= 2.5, 3, code)
    code = np.where(mag >= 3.5, 4, code)
    code = np.where(mag >= 5.0, 5, code)
    code = np.where(mag >= 7.0, 6, code)
    code = np.where(mag >= 10.0, 7, code)
    nibbles = (signs | code.astype(np.uint8))  # (n_super, 4, 16)

    # NVFP4.dequantize_blocks unpacks lo = qs & 0xF as indices 0..7 and hi = qs >> 4 as indices 8..15
    lo = nibbles[:, :, 0:8]
    hi = nibbles[:, :, 8:16]
    qs = (lo | (hi << np.uint8(4))).reshape(n_super, 32)  # (n_super, 32)

    out = np.concatenate([d_bytes.reshape(n_super, 4), qs], axis=1)
    return np.ascontiguousarray(out, dtype=np.uint8).reshape(-1)


_CONVROT_SEED = 0x4C54583243524F54  # 'LTX2CROT'


def _convrot_signs(rot_blk: int) -> np.ndarray:
    """Canonical deterministic SplitMix64 Rademacher sign vector matching
    src/llama-ltx2.cpp::ltx2_apply_convrot_f32 bit-for-bit."""
    signs = np.empty(rot_blk, dtype=np.float32)
    mask64 = (1 << 64) - 1
    for i in range(rot_blk):
        z = (_CONVROT_SEED + i) & mask64
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        z = z ^ (z >> 31)
        signs[i] = -1.0 if (z & 1) else 1.0
    return signs


def quantize_convrot_int8(data: np.ndarray, block_size: int = 64) -> np.ndarray:
    """Apply blockwise ConvRot / Hadamard orthogonal rotation + symmetric Q8_0 quantization.

    Uses the canonical SplitMix64 Rademacher sign mask + orthonormal FWHT so that
    applying the identical online transform to activations in llama-ltx2.cpp
    satisfies (W @ Q) @ (Q^T @ x) = (H D w)^T (H D x) = w^T x.
    """
    arr = np.ascontiguousarray(data, dtype=np.float32)
    last_dim = arr.shape[-1]
    if last_dim % 32 != 0:
        raise ValueError(f"convrot_int8 requires last dim multiple of 32, got {last_dim}")
    rot_blk = block_size if (last_dim % block_size == 0) else 32
    signs = _convrot_signs(rot_blk)
    reshaped = arr.reshape(*arr.shape[:-1], last_dim // rot_blk, rot_blk)
    rotated = _fwht_last_axis(reshaped * signs).reshape(arr.shape)
    return gguf.quants.quantize(rotated, gguf.GGMLQuantizationType.Q8_0)


def quantize_pq4_2(data: np.ndarray) -> np.ndarray:
    """Quantize FP32 tensor (last dim multiple of 256) to GGML_TYPE_PQ4_2 (144 B / 256 elems).

    Bit-exact layout match to ggml/src/ggml-common.h `block_pq4_2` and
    ggml/src/ggml-quants.c `dequantize_row_pq4_2`.
    """
    arr = np.ascontiguousarray(data, dtype=np.float32)
    n_elems = arr.size
    if n_elems % _PQ4_2_QK != 0:
        raise ValueError(f"PQ4_2 requires element count multiple of {_PQ4_2_QK}, got {n_elems}")
    n_blocks = n_elems // _PQ4_2_QK
    signs = _pq4_2_sign_vec()  # (128,)

    # Each 256-elem block is 2 halves of 128 elements; apply D then FWHT-128
    halves = arr.reshape(n_blocks, 2, _PQ4_2_ROT) * signs[None, None, :]
    rot = _fwht_last_axis(halves)  # (n_blocks, 2, 128)

    # Split each 128-elem half into 8 micro-blocks of 16
    subs = rot.reshape(n_blocks, 2, 8, 16)
    sub_max = np.max(np.abs(subs), axis=-1)  # (n_blocks, 2, 8)
    half_max = np.max(sub_max, axis=-1)      # (n_blocks, 2)
    # Super-scale d maps max magnitude to 124 (PQ4_2_MAG_LUT[15][7])
    d = np.where(half_max > 0.0, half_max / np.float32(124.0), np.float32(0.0)).astype(np.float32)
    inv_d = np.where(d > 0.0, 1.0 / np.where(d > 0.0, d, 1.0), 0.0).astype(np.float32)

    # Choose best micro-block scale index sc in 0..15 per 16-elem sub-block
    lut_max = _PQ4_2_MAG_LUT[:, 7]  # (16,) -> [8, 23, ..., 124]
    norm_sub_max = sub_max * inv_d[:, :, None]  # (n_blocks, 2, 8)
    # Pick smallest LUT entry whose max >= norm_sub_max (clipped to 15)
    sc_idx = np.clip(np.searchsorted(lut_max, norm_sub_max, side="left"), 0, 15).astype(np.uint8)

    # Pack 8x 4-bit scale indices into uint32 per half
    sc_u32 = np.zeros((n_blocks, 2), dtype=np.uint32)
    for s in range(8):
        sc_u32 |= sc_idx[:, :, s].astype(np.uint32) << np.uint32(4 * s)

    # Quantize each 16-elem micro-block against PQ4_2_MAG_LUT[sc_idx]
    scaled = subs * inv_d[:, :, None, None]  # (n_blocks, 2, 8, 16)
    q_sign = (scaled < 0.0).astype(np.uint8) << 3
    q_abs = np.abs(scaled)
    # Gather LUT rows: shape (n_blocks, 2, 8, 8)
    lut_rows = _PQ4_2_MAG_LUT[sc_idx]  # (n_blocks, 2, 8, 8)
    # Nearest magnitude index in 0..7
    diffs = np.abs(q_abs[:, :, :, :, None] - lut_rows[:, :, :, None, :])  # (n_blocks, 2, 8, 16, 8)
    q_mag = np.argmin(diffs, axis=-1).astype(np.uint8)  # (n_blocks, 2, 8, 16)
    q_nib = q_sign | q_mag

    # Pack lo = j (0..7), hi = j + 8 (8..15) per 16-elem sub-block
    lo = q_nib[:, :, :, 0:8]
    hi = q_nib[:, :, :, 8:16]
    qs = (lo | (hi << np.uint8(4))).reshape(n_blocks, 128)  # (n_blocks, 128)

    # Assemble 144-byte block_pq4_2: d[2] (8 B) + sc[2] (8 B) + qs[128] (128 B)
    d_bytes = np.ascontiguousarray(d, dtype="<f4").view(np.uint8).reshape(n_blocks, 8)
    sc_bytes = np.ascontiguousarray(sc_u32, dtype="<u4").view(np.uint8).reshape(n_blocks, 8)
    out = np.concatenate([d_bytes, sc_bytes, qs], axis=1)
    return np.ascontiguousarray(out, dtype=np.uint8).reshape(-1)


def _dit_ggml_qtype(out_dtype: str) -> gguf.GGMLQuantizationType | None:
    if out_dtype == "NVFP4":
        return gguf.GGMLQuantizationType.NVFP4
    if out_dtype == "CONVROT_INT8":
        return gguf.GGMLQuantizationType.Q8_0
    if out_dtype == "PQ4_2":
        return gguf.GGMLQuantizationType.PQ4_2
    if out_dtype == "BF16":
        return gguf.GGMLQuantizationType.BF16
    return None


def dit_tensor_out_nbytes(shape: tuple[int, ...], out_dtype: str) -> int:
    n = int(np.prod(shape)) if shape else 1
    if out_dtype == "F32":
        return n * 4
    if out_dtype == "BF16":
        return n * 2
    if out_dtype == "NVFP4":
        return (n // 64) * 36
    if out_dtype == "CONVROT_INT8":
        return (n // 32) * 34
    if out_dtype == "PQ4_2":
        return (n // 256) * 144
    raise ValueError(f"Unknown DiT output dtype: {out_dtype}")


def pack_dit_tensor(tensor: torch.Tensor, out_dtype: str) -> np.ndarray:
    if out_dtype == "F32":
        return np.ascontiguousarray(tensor.to(torch.float32).numpy())
    if out_dtype == "BF16":
        return pack_tensor(tensor, "BF16")
    arr = tensor.to(torch.float32).numpy()
    if out_dtype == "NVFP4":
        return quantize_nvfp4(arr)
    if out_dtype == "CONVROT_INT8":
        return quantize_convrot_int8(arr)
    if out_dtype == "PQ4_2":
        return quantize_pq4_2(arr)
    raise ValueError(f"Unknown DiT output dtype: {out_dtype}")


def add_dit_tensor_info_for(writer: gguf.GGUFWriter, name: str, shape: tuple[int, ...],
                            out_dtype: str, nbytes: int) -> None:
    if out_dtype == "F32":
        writer.add_tensor_info(name, shape, np.dtype(np.float32), nbytes)
        return
    qtype = _dit_ggml_qtype(out_dtype)
    assert qtype is not None
    byte_shape = gguf.quant_shape_to_byte_shape(shape, qtype)
    writer.add_tensor_info(name, byte_shape, np.dtype(np.uint8), nbytes, raw_dtype=qtype)


def convert_dit(dit_path: Path, outdir: Path, quant_mode: str = "none") -> Path:
    """Convert an LTX-2.5 DiT safetensors checkpoint to GGUF with hardware-matched quantization.

    Strictly preserves F32 on all structural/modulation/norm/bias tensors via _LTX2_QUANTIZE_RE.
    """
    if quant_mode not in LTX2_QUANT_CHOICES:
        raise SystemExit(f"[dit] invalid --quant {quant_mode!r}; expected one of {LTX2_QUANT_CHOICES}")
    suffix = "f32" if quant_mode == "none" else quant_mode
    out_path = outdir / f"ltx2-dit-{suffix}.gguf"
    tmp_path = out_path.with_name(out_path.name + ".partial")
    print(f"[dit] {dit_path} -> {out_path} (quant={quant_mode})")

    writer = None
    f32_count = 0
    quant_count = 0
    total_bytes = 0
    try:
        with safe_open(str(dit_path), framework="pt") as f:
            keys = list(f.keys())
            md = f.metadata() or {}
            writer = gguf.GGUFWriter(str(tmp_path), "ltxv", use_temp_file=False)
            if "config" in md:
                writer.add_string("config", md["config"])
            writer.add_string("ltx2.quant.scheme", quant_mode)
            if quant_mode == "convrot_int8":
                writer.add_uint32("ltx2.quant.convrot_block", 64)

            out_dtypes: dict[str, str] = {}
            for key in keys:
                slice_ = f.get_slice(key)
                shape = tuple(slice_.get_shape())
                # Validate float source dtype
                _ = output_dtype_for(key, slice_.get_dtype(), "dit")
                od = dit_output_dtype_for(key, shape, quant_mode)
                out_dtypes[key] = od
                if od == "F32":
                    f32_count += 1
                else:
                    quant_count += 1
                nbytes = dit_tensor_out_nbytes(shape, od)
                total_bytes += nbytes
                add_dit_tensor_info_for(writer, key, shape, od, nbytes)

            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_ti_data_to_file()

            for key in keys:
                tensor = f.get_tensor(key)
                data = pack_dit_tensor(tensor, out_dtypes[key])
                writer.write_tensor_data(data)
                del tensor, data

            writer.close()
            writer = None
    except BaseException:
        if writer is not None:
            try:
                writer.close()
            except OSError as close_err:
                print(f"[dit] warning: failed to close partial writer: {close_err}", file=sys.stderr)
        tmp_path.unlink(missing_ok=True)
        raise

    tmp_path.replace(out_path)
    print(f"[dit] {len(keys)} tensors ({quant_count} quantized as {quant_mode}, {f32_count} kept F32), "
          f"{human_bytes(total_bytes)}")
    return out_path


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dit", type=Path, default=None, help="optional path to the LTX-2.5 DiT safetensors checkpoint")
    ap.add_argument("--quant", type=str, default="none", choices=LTX2_QUANT_CHOICES,
                    help="hardware-matched DiT quantization scheme (nvfp4 for Blackwell/DGX Spark, convrot_int8 for 32-48GB/Strix Halo, pq4_2 for Strix Halo KILN0 & M5 Pro Metal 4)")
    ap.add_argument("--encoder", type=Path, default=None, help="path to the Gemma-4 + aggregate-projection safetensors checkpoint")
    ap.add_argument("--video-vae-conv", type=Path, default=None, help="path to the LTX-2.5 *conv* video VAE safetensors checkpoint (deterministic single-pass decoder; this is the only video VAE any consumer in this tree loads)")
    ap.add_argument("--video-vae", type=Path, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--audio-vae", type=Path, default=None, help="path to the LTX-2.5 audio VAE safetensors checkpoint")
    ap.add_argument("--outdir", type=Path, required=True, help="output directory for the produced GGUF files")
    args = ap.parse_args()

    # --video-vae used to be REQUIRED and always converted, and the result --
    # ltx2-video-vae-bf16.gguf, the DIFFUSION video VAE -- is rejected outright
    # by ltx2_vae_load. Following the documented signature therefore cost a
    # multi-GB pass and produced an unloadable file, while --video-vae-conv,
    # the only video VAE anything here loads, defaulted to None and was skipped
    # in silence. The two have swapped roles; the old flag is kept only so an
    # operator with the old command line gets this explanation instead of
    # argparse's "unrecognized arguments".
    if args.video_vae is not None:
        raise SystemExit(
            "--video-vae (the DIFFUSION video VAE) is no longer converted: no loader in this tree "
            "reads it. ltx2_vae_load accepts only ltx2.vae_kind=\"video-conv\", and the file this "
            "flag used to produce (ltx2-video-vae-bf16.gguf) is documented in "
            "deploy/deployment/roles/llama/files/gen-finder-conventions.json as the trap the "
            "component finder must dodge. Pass --video-vae-conv <conv checkpoint> instead."
        )

    if args.dit is None and args.encoder is None and args.video_vae_conv is None and args.audio_vae is None:
        ap.error("at least one of --dit, --encoder, --video-vae-conv, or --audio-vae is required")

    args.outdir.mkdir(parents=True, exist_ok=True)

    if args.dit is not None:
        convert_dit(args.dit, args.outdir, args.quant)
    if args.encoder is not None:
        convert_encoder(args.encoder, args.outdir)
    if args.video_vae_conv is not None:
        convert_vae(args.video_vae_conv, args.outdir, "video-conv")
    if args.audio_vae is not None:
        convert_vae(args.audio_vae, args.outdir, "audio")


if __name__ == "__main__":
    main()
