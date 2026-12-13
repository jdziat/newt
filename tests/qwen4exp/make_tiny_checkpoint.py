"""Synthetic Qwen3.8-Flash-Next (HF model_type qwen4_exp) checkpoint with the real HF tensor names and layouts, scaled down.

Every structural feature of the real model is present (checked against the real shard headers, see the design doc
qwen4exp architecture spec):
  - 8 layers: GDN at 0,1,2,4,5,6 and QSA full attention at 3,7 (full_attention_interval 4)
  - the PLE n-gram layer at layer index 1 (ple_layer_ids [2] is one-based), its table split in row shards
  - 4 hyper-connection streams with the low-rank gated residual, a final hyper_connection_mixer, no final norm
  - GDN with fewer key heads than value heads (2 : 6), so the converter's V-head reorder is exercised
  - GQA attention (4 query heads, 2 KV heads) with [q | gate] per head and partial RoPE (8 of 32 dims)
  - QSA indexer with a small budget (8 tokens = 2 blocks of 4), so a 40-token prompt is sparse
  - MoE: 8 experts, top 3, fused gate_up_proj [E, 2I, H], a shared expert with a sigmoid gate
  - the int64 hash constants computed exactly as transformers' Qwen4ExpTextNGramEmbedding does (splitmix64, primes)
  - the full mtp.* head (fc_embedding / fc_hidden / norms / one trunk-shaped block / its own head mixer) and model.visual.* tensors that the text converter must drop

--family qwen4: the Qwen4-35B-A3B file layout instead (HF class Qwen4MoeForConditionalGeneration, model_type qwen4_moe): the
tokenizer lives in tokenizer-compat/ (the repo root has no tokenizer.json, only a remote-code Qwen4Tokenizer config) and the chat
template is tokenizer-compat/chat_template.jinja. QWEN4_GEOMETRY keeps the real per-layer ratios (16 query / 2 KV heads of 256,
GDN 16 K : 32 V heads of 128 as 4 : 8, indexer 4 x 128 with a 2048-token budget, mrope [11, 11, 10], top-8 routing) at hidden 64.

Usage: make_tiny_checkpoint.py OUT_DIR [--seed N] [--family qwen4exp|qwen4]
"""
from __future__ import annotations

import argparse
import json
import os
import math
import shutil
import struct
from pathlib import Path

import numpy as np

HIDDEN = 64
HC = 4
HC_LOWRANK = 8
N_LAYERS = 8
LAYER_TYPES = ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(N_LAYERS)]
N_HEAD, N_KV, HEAD_DIM = 4, 2, 32
LIN_K_HEADS, LIN_V_HEADS, LIN_K_DIM, LIN_V_DIM, CONV_K = 2, 6, 16, 16, 4
N_EXPERTS, TOP_K, MOE_INTER, SHARED_INTER = 8, 3, 32, 32
IDX_HEADS, IDX_DIM, IDX_BUDGET, IDX_RATIO = 2, 16, 8, 4
MROPE_SECTION = [2, 1, 1]   # sums to head_dim * partial_rotary_factor / 2 (the "mid" geometry uses the real [11, 11, 10])
GDN_QK_SCALE = 1.0          # scales the q / k rows of in_proj_qkv: with a small value the sum of squares of the pre-normalisation q / k is of the order of the l2-norm epsilon (the real
                            # model has such vectors at its first token positions), which separates the reference's x * rsqrt(sum(x^2) + eps) from ggml's x / max(sqrt(sum(x^2)), eps)
ROUTER_STD = 0.5            # std of the MoE router weights; the "mid" geometry raises it so the top-k choice has real margins (random routers tie, and a tie flips with any rounding)
# 12 shards: with 10 or more, name order (shard_10 < shard_2) differs from index order, so a converter that concatenates in
# arrival or name order fails the test (the real checkpoint has 128)
NGRAM, HEADS_PER_NGRAM, NGRAM_BASE, NGRAM_DIVISOR, SPLIT_PARTS, PLE_CONV = 3, 2, 50, 16, 12, 4
PLE_LAYER_IDS = [2]     # one-based, as in the real config
VOCAB = 512
SEED_HASH = 1234        # transformers' Qwen4ExpTextConfig.seed default
SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
            "<tool_response>", "</tool_response>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"]

# the real Qwen3.8 tokenizer.json pre_tokenizer (Split with the Qwen3.5 regex + ByteLevel), so the converter can recognize it
QWEN35_PRE_REGEX = ("(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?[\\p{L}\\p{M}]+|\\p{N}| ?[^\\s\\p{L}\\p{M}\\p{N}]+[\\r\\n]*"
                    "|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")
QWEN35_PRE_TOKENIZER = {"type": "Sequence", "pretokenizers": [
    {"type": "Split", "pattern": {"Regex": QWEN35_PRE_REGEX}, "behavior": "Isolated", "invert": False},
    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]}

# The Qwen4-35B-A3B layer count (40: 10 x [3 GDN, 1 QSA]), PLE shard count (128) and ratios at a size a laptop converts in seconds. The ratios that matter to the converter are kept: GDN has twice as many
# value heads as key heads (the V-head reorder path), 8 query heads per KV head, 16 experts with top-8, expert FF 512/16 = 32.
QWEN4_GEOMETRY = dict(N_LAYERS=40, SPLIT_PARTS=128, NGRAM_DIVISOR=128, N_HEAD=16, N_KV=2, HEAD_DIM=256, LIN_K_HEADS=4, LIN_V_HEADS=8, LIN_K_DIM=128, LIN_V_DIM=128,
                      N_EXPERTS=16, TOP_K=8, MOE_INTER=32, SHARED_INTER=32, IDX_HEADS=4, IDX_DIM=128, IDX_BUDGET=2048,
                      HC_LOWRANK=16, MROPE_SECTION=[11, 11, 10])
# the Qwen4 token set (ids 0.. here, 248044.. in the real vocabulary); the real one has more reserved tokens
QWEN4_TEMPLATE = Path(__file__).resolve().parents[2] / "models" / "templates" / "Qwen-Qwen4-35B-A3B.jinja"

# ---- the hash constants, transcribed from transformers modeling_qwen4_exp.py ----
_MASK64 = (1 << 64) - 1
_GAMMA, _M1, _M2, _PRIME_1 = 0x9E3779B97F4A7C15, 0xBF58476D1CE4E5B9, 0x94D049BB133111EB, 10007


def splitmix64(v):
    v = (v + _GAMMA) & _MASK64
    v = ((v ^ (v >> 30)) * _M1) & _MASK64
    v = ((v ^ (v >> 27)) * _M2) & _MASK64
    return (v ^ (v >> 31)) & _MASK64


def layer_multipliers(unigram_vocab, ngram_size, ple_layer_index, seed):
    multiplier_max = ((1 << 63) - 1) // max(unigram_vocab, 1)
    half = max(1, multiplier_max // 2)
    base = seed + _PRIME_1 * ple_layer_index
    return [2 * (splitmix64((base + _GAMMA * (i + 1)) & _MASK64) % half) + 1 for i in range(ngram_size)]


def is_prime(v):
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    return all(v % d for d in range(3, math.isqrt(v) + 1, 2))


def nth_prime_after(start, count):
    p = start
    for _ in range(count):
        p += 1
        while not is_prime(p):
            p += 1
    return p


def ngram_tables(ple_layer_index=0):
    n_heads = (NGRAM - 1) * HEADS_PER_NGRAM
    sizes, offsets, total = [], [], 0
    for h in range(n_heads):
        s = nth_prime_after(NGRAM_BASE - 1, ple_layer_index * n_heads + h + 1)
        sizes.append(s); offsets.append(total); total += s
    padded = math.ceil(total / NGRAM_DIVISOR) * NGRAM_DIVISOR
    return sizes, offsets, padded


# ---- safetensors writer (header + raw little-endian bytes) ----
class Shard:
    def __init__(self, name):
        self.name, self.tensors = name, {}

    def add(self, key, arr: np.ndarray, dtype="F32"):
        assert key not in self.tensors, key
        if dtype == "F32":
            raw = np.ascontiguousarray(arr, dtype="<f4").tobytes()
        elif dtype == "BF16":
            a = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
            raw = ((a + 0x7FFF + ((a >> 16) & 1)) >> 16).astype("<u2").tobytes()   # round to nearest even
        elif dtype == "I64":
            raw = np.ascontiguousarray(arr, dtype="<i8").tobytes()
        else:
            raise ValueError(dtype)
        self.tensors[key] = (dtype, list(arr.shape), raw)

    def write(self, out_dir: Path):
        header, off = {}, 0
        for k, (dt, shape, raw) in self.tensors.items():
            header[k] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + len(raw)]}
            off += len(raw)
        hj = json.dumps(header).encode()
        hj += b" " * ((8 - len(hj) % 8) % 8)
        with open(out_dir / self.name, "wb") as f:
            f.write(struct.pack("<Q", len(hj)))
            f.write(hj)
            for _, _, raw in self.tensors.values():
                f.write(raw)


def make_config(eos_id, family="qwen4exp"):
    text = {
        "attention_bias": False, "attention_dropout": 0.0, "bos_token_id": eos_id, "eos_token_id": eos_id, "dtype": "bfloat16",
        "full_attention_interval": 4, "hc_count": HC, "hc_lowrank": HC_LOWRANK, "head_dim": HEAD_DIM,
        "heads_per_ngram": HEADS_PER_NGRAM, "hidden_act": "silu", "hidden_size": HIDDEN,
        "indexer_budget": IDX_BUDGET, "indexer_compress_ratio": IDX_RATIO, "indexer_head_dim": IDX_DIM,
        "indexer_kv_heads": 1, "indexer_n_heads": IDX_HEADS, "initializer_range": 0.02, "layer_types": LAYER_TYPES,
        "linear_conv_kernel_dim": CONV_K, "linear_key_head_dim": LIN_K_DIM, "linear_num_key_heads": LIN_K_HEADS,
        "linear_num_value_heads": LIN_V_HEADS, "linear_value_head_dim": LIN_V_DIM,
        "make_ngram_vocab_size_divisible_by": NGRAM_DIVISOR, "mamba_ssm_dtype": "float32", "max_position_embeddings": 4096,
        "model_type": "qwen4_exp_text", "moe_intermediate_size": MOE_INTER,
        "mtp": {"hybrid": True, "layer_types": ["full_attention"], "mtp_use_hidden_state_from_layer": None,
                "num_hidden_layers": 1, "rope_theta": 10000000},
        "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": False,
        "ngram_size": NGRAM, "ngram_vocab_size_base": NGRAM_BASE, "num_attention_heads": N_HEAD,
        "num_experts": N_EXPERTS, "num_experts_per_tok": TOP_K, "num_hidden_layers": N_LAYERS, "num_key_value_heads": N_KV,
        "output_gate_type": "sigmoid", "output_router_logits": False, "pad_token_id": None, "partial_rotary_factor": 0.25,
        "ple_conv_kernel_size": PLE_CONV, "ple_embed_dim": HIDDEN, "ple_layer_ids": PLE_LAYER_IDS, "rms_norm_eps": 1e-06,
        "rope_parameters": {"mrope_interleaved": True, "mrope_section": MROPE_SECTION, "partial_rotary_factor": 0.25,
                            "rope_theta": 10000000, "rope_type": "default"},
        "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": SHARED_INTER, "split_ngram_parts": SPLIT_PARTS,
        "tie_word_embeddings": False, "use_cache": True, "vocab_size": VOCAB,
    }
    q4 = family == "qwen4"
    if q4:
        text["model_type"] = "qwen4_moe_text"
        text["max_position_embeddings"] = 1048576   # the real value: the loader's n_ctx_train and every int32 size derived from it
    return {
        "architectures": ["Qwen4MoeForConditionalGeneration" if q4 else "Qwen4ExpForConditionalGeneration"],
        "image_token_id": SPECIALS.index("<|image_pad|>"),
        "language_model_only": False, "model_type": "qwen4_moe" if q4 else "qwen4_exp", "text_config": text, "tie_word_embeddings": False,
        "transformers_version": "5.26.0.dev0" if q4 else "5.8.0.dev0", "video_token_id": VOCAB - 1,
        "vision_config": {"deepstack_visual_indexes": [], "depth": 1, "hidden_act": "gelu_pytorch_tanh", "hidden_size": 32,
                          "in_channels": 3, "initializer_range": 0.02, "intermediate_size": 64, "model_type": "qwen4_moe_vision" if q4 else "qwen4_exp",
                          "num_heads": 2, "num_position_embeddings": 16, "out_hidden_size": HIDDEN, "patch_size": 16,
                          "spatial_merge_size": 2, "temporal_patch_size": 2},
        "vision_end_token_id": SPECIALS.index("<|vision_end|>"), "vision_start_token_id": SPECIALS.index("<|vision_start|>"),
    }


def write_tokenizer(out_dir: Path, family="qwen4exp"):
    """A real byte-level BPE (HF `tokenizers`) with the Qwen3.5 pre-tokenizer, the specials at ids 0.., at most VOCAB ids."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(QWEN35_PRE_REGEX), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    corpus = ["the quick brown fox jumps over the lazy dog", "hello world", "a tiny model of a large one",
              "see the dog run", "no one knows the way", "call the weather tool for paris"] * 4
    chars = "ĠĊ" + "abcdefghijklmnopqrstuvwxyz"
    if os.environ.get("Q4X_FULL_ALPHABET"):
        # the server tests (test_qwen4exp_serving.py) make the random model write tool calls through a grammar: every character of the call syntax
        # and of JSON values must be reachable by some token, or the grammar masks every candidate
        chars += "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<>=_/{}[]\":,.-+'"
    alphabet = sorted(set(pre_tokenizers.ByteLevel.alphabet()) & set(chars))
    trainer = trainers.BpeTrainer(vocab_size=VOCAB - 8, special_tokens=SPECIALS, initial_alphabet=alphabet,
                                  limit_alphabet=len(alphabet), show_progress=False)
    tok.train_from_iterator(corpus, trainer)
    spec = json.loads(tok.to_str())
    spec["pre_tokenizer"] = QWEN35_PRE_TOKENIZER
    spec["normalizer"] = {"type": "NFC"}
    spec["decoder"] = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    m = spec["model"]
    m["merges"] = [" ".join(x) if isinstance(x, list) else x for x in m["merges"]]
    assert len(m["vocab"]) <= VOCAB
    if family == "qwen4":
        write_qwen4_tokenizer_files(out_dir, spec)
        return
    (out_dir / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    tc = {"add_bos_token": False, "add_prefix_space": False, "bos_token": None, "eos_token": "<|im_end|>",
          "pad_token": "<|endoftext|>", "unk_token": None, "tokenizer_class": "Qwen2Tokenizer", "model_max_length": 4096,
          "split_special_tokens": False, "errors": "replace", "clean_up_tokenization_spaces": False}
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False), encoding="utf-8")


def write_qwen4_tokenizer_files(out_dir: Path, spec: dict):
    """The Qwen4-35B-A3B tokenizer layout: tokenizer.json + tokenizer_config.json (class TokenizersBackend) + chat_template.jinja in
    tokenizer-compat/, and at the root only a remote-code Qwen4Tokenizer config whose module has a side effect when imported (the
    converter must never import it: tests/test_convert_qwen4.py checks the sentinel file does not appear)."""
    compat = out_dir / "tokenizer-compat"
    compat.mkdir(exist_ok=True)
    (compat / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    shutil.copyfile(QWEN4_TEMPLATE, compat / "chat_template.jinja")
    added = {str(i): {"content": c, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False, "special": True}
             for i, c in enumerate(SPECIALS)}
    base = {"add_prefix_space": False, "added_tokens_decoder": added, "bos_token": None, "clean_up_tokenization_spaces": False,
            "eos_token": "<|im_end|>", "errors": "replace", "model_max_length": 4096, "pad_token": "<|endoftext|>",
            "split_special_tokens": False, "unk_token": None, "additional_special_tokens": sorted(SPECIALS[1:])}
    (compat / "tokenizer_config.json").write_text(json.dumps(dict(base, add_bos_token=False, tokenizer_class="TokenizersBackend",
                                                                 pretokenize_regex=QWEN35_PRE_REGEX)), encoding="utf-8")
    (out_dir / "tokenizer_config.json").write_text(json.dumps(dict(base, tokenizer_class="Qwen4Tokenizer",
                                                                  auto_map={"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]})),
                                                   encoding="utf-8")
    (out_dir / "tiktoken.model").write_bytes(b"not a real tiktoken file\n")
    (out_dir / "tokenization_qwen4.py").write_text(
        "from pathlib import Path\nPath(__file__).with_name('REMOTE_CODE_RAN').write_text('x')\n", encoding="utf-8")


class Gen:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)

    def n(self, *shape, std=0.1, mean=0.0):
        return (self.rng.standard_normal(shape) * std + mean).astype(np.float32)

    def u(self, lo, hi, *shape):
        return self.rng.uniform(lo, hi, shape).astype(np.float32)


def add_gated_residual(g: Gen, s: Shard, p: str, use_combine=True):
    D = HC * HIDDEN
    s.add(p + "hc_norm.weight", g.n(D, std=0.2), "BF16")
    s.add(p + "input_mix_weight_down.weight", g.n(HC_LOWRANK, D, std=0.3), "BF16")
    s.add(p + "input_mix_weight_up.weight", g.n(D, HC_LOWRANK, std=0.6), "BF16")
    if use_combine:
        s.add(p + "block_inject_weight.weight", g.n(HC, D, std=0.3), "BF16")


def add_moe(g: Gen, s: Shard, p: str):
    s.add(p + "mlp.gate.weight", g.n(N_EXPERTS, HIDDEN, std=ROUTER_STD), "BF16")
    s.add(p + "mlp.experts.gate_up_proj", g.n(N_EXPERTS, 2 * MOE_INTER, HIDDEN, std=0.15), "BF16")
    s.add(p + "mlp.experts.down_proj", g.n(N_EXPERTS, HIDDEN, MOE_INTER, std=0.15), "BF16")
    s.add(p + "mlp.shared_expert.gate_proj.weight", g.n(SHARED_INTER, HIDDEN, std=0.15), "BF16")
    s.add(p + "mlp.shared_expert.up_proj.weight", g.n(SHARED_INTER, HIDDEN, std=0.15), "BF16")
    s.add(p + "mlp.shared_expert.down_proj.weight", g.n(HIDDEN, SHARED_INTER, std=0.15), "BF16")
    s.add(p + "mlp.shared_expert_gate.weight", g.n(1, HIDDEN, std=0.3), "BF16")


def add_attention(g: Gen, s: Shard, p: str):
    s.add(p + "self_attn.q_proj.weight", g.n(N_HEAD * HEAD_DIM * 2, HIDDEN, std=0.15), "BF16")
    s.add(p + "self_attn.k_proj.weight", g.n(N_KV * HEAD_DIM, HIDDEN, std=0.15), "BF16")
    s.add(p + "self_attn.v_proj.weight", g.n(N_KV * HEAD_DIM, HIDDEN, std=0.15), "BF16")
    s.add(p + "self_attn.o_proj.weight", g.n(HIDDEN, N_HEAD * HEAD_DIM, std=0.15), "BF16")
    s.add(p + "self_attn.q_norm.weight", g.n(HEAD_DIM, std=0.2), "BF16")
    s.add(p + "self_attn.k_norm.weight", g.n(HEAD_DIM, std=0.2), "BF16")
    # the key head shares a direction with the query heads, so relu(q.k) is mostly positive: with independent weights most
    # block scores are relu-clipped to exactly 0 and the top-k choice becomes a tie, which no tolerance can test
    wq = g.n(IDX_HEADS * IDX_DIM, HIDDEN, std=0.4)
    wk = wq.reshape(IDX_HEADS, IDX_DIM, HIDDEN).mean(axis=0) + g.n(IDX_DIM, HIDDEN, std=0.2)
    s.add(p + "self_attn.indexer.index_qk_proj.weight", np.concatenate([wq, wk], axis=0), "BF16")
    s.add(p + "self_attn.indexer.q_layernorm.weight", g.n(IDX_DIM, std=0.2), "BF16")
    s.add(p + "self_attn.indexer.k_layernorm.weight", g.n(IDX_DIM, std=0.2), "BF16")


def add_gdn(g: Gen, s: Shard, p: str):
    key_dim, value_dim = LIN_K_HEADS * LIN_K_DIM, LIN_V_HEADS * LIN_V_DIM
    conv_dim = 2 * key_dim + value_dim
    q = p + "linear_attn."
    wqkv = g.n(conv_dim, HIDDEN, std=0.15)
    wqkv[:2 * key_dim] *= GDN_QK_SCALE
    s.add(q + "in_proj_qkv.weight", wqkv, "BF16")
    s.add(q + "in_proj_z.weight", g.n(value_dim, HIDDEN, std=0.15), "BF16")
    s.add(q + "in_proj_b.weight", g.n(LIN_V_HEADS, HIDDEN, std=0.3), "BF16")
    s.add(q + "in_proj_a.weight", g.n(LIN_V_HEADS, HIDDEN, std=0.3), "BF16")
    s.add(q + "conv1d.weight", g.n(conv_dim, 1, CONV_K, std=0.4), "BF16")
    s.add(q + "dt_bias", g.n(LIN_V_HEADS, std=0.5), "BF16")
    s.add(q + "A_log", np.log(g.u(0.5, 4.0, LIN_V_HEADS)), "BF16")
    s.add(q + "norm.weight", g.n(LIN_V_DIM, std=0.1, mean=1.0), "BF16")   # NOT zero-centred (ones at init)
    s.add(q + "out_proj.weight", g.n(HIDDEN, value_dim, std=0.15), "BF16")


def scrambled_shard_order():
    order = list(range(SPLIT_PARTS))
    if SPLIT_PARTS == 12:
        return [2, 0, 11, 3, 10, 1, 7, 4, 9, 5, 8, 6]
    np.random.default_rng(7).shuffle(order)
    return order


def add_visual(g: Gen, s: Shard, depth: int, hidden=32):
    """All model.visual.* names of the Qwen4 vision tower (Qwen3-VL ViT layout, no deepstack mergers) at tiny dims. The text converter
    must drop every one of them; the dims are NOT the real ones (the real mmproj is W8)."""
    v = "model.visual."
    s.add(v + "patch_embed.proj.weight", g.n(hidden, 3, 2, 16, 16, std=0.02), "BF16")
    s.add(v + "patch_embed.proj.bias", g.n(hidden, std=0.02), "BF16")
    s.add(v + "pos_embed.weight", g.n(16, hidden, std=0.02), "BF16")
    for b in range(depth):
        p = f"{v}blocks.{b}."
        for n, shape in (("attn.qkv", (3 * hidden, hidden)), ("attn.proj", (hidden, hidden)), ("mlp.linear_fc1", (2 * hidden, hidden)),
                         ("mlp.linear_fc2", (hidden, 2 * hidden))):
            s.add(p + n + ".weight", g.n(*shape, std=0.02), "BF16")
            s.add(p + n + ".bias", g.n(shape[0], std=0.02), "BF16")
        for n in ("norm1", "norm2"):
            s.add(p + n + ".weight", g.n(hidden, std=0.02), "BF16")
            s.add(p + n + ".bias", g.n(hidden, std=0.02), "BF16")
    s.add(v + "merger.norm.weight", g.n(hidden, std=0.02), "BF16")
    s.add(v + "merger.norm.bias", g.n(hidden, std=0.02), "BF16")
    s.add(v + "merger.linear_fc1.weight", g.n(4 * hidden, 4 * hidden, std=0.02), "BF16")
    s.add(v + "merger.linear_fc1.bias", g.n(4 * hidden, std=0.02), "BF16")
    s.add(v + "merger.linear_fc2.weight", g.n(HIDDEN, 4 * hidden, std=0.02), "BF16")
    s.add(v + "merger.linear_fc2.bias", g.n(HIDDEN, std=0.02), "BF16")


def add_ple(g: Gen, s: Shard, p: str, ple_layer_index: int, eos_unused):
    D = HC * HIDDEN
    sizes, offsets, padded = ngram_tables(ple_layer_index)
    n_heads = (NGRAM - 1) * HEADS_PER_NGRAM
    head_dim = HIDDEN // n_heads
    e = p + "ple.ple_embedding."
    s.add(e + "layer_multipliers", np.array(layer_multipliers(VOCAB, NGRAM, ple_layer_index, SEED_HASH), dtype=np.int64), "I64")
    s.add(e + "ngram_heads_vocab_sizes", np.array(sizes, dtype=np.int64), "I64")
    s.add(e + "ngram_heads_offsets", np.array(offsets, dtype=np.int64), "I64")
    assert padded % SPLIT_PARTS == 0
    rows = padded // SPLIT_PARTS
    # shards in a scrambled insertion order: the converter must order them by index, not by arrival
    for k in scrambled_shard_order():
        s.add(e + f"ngram_embedding.shard_{k}.weight", g.n(rows, head_dim, std=1.0), "BF16")
    s.add(p + "ple.key_proj.weight", g.n(D, HIDDEN, std=0.3), "BF16")
    s.add(p + "ple.value_proj.weight", g.n(HIDDEN, HIDDEN, std=0.3), "BF16")
    s.add(p + "ple.norm_key.weight", g.n(D, std=0.2), "BF16")
    s.add(p + "ple.norm_query.weight", g.n(D, std=0.2), "BF16")
    s.add(p + "ple.norm_conv.weight", g.n(D, std=0.2), "BF16")
    s.add(p + "ple.conv1d.weight", g.n(D, 1, PLE_CONV, std=0.4), "BF16")


def use_family(family):
    """Switch the module geometry to the family's (qwen4: the Qwen4-35B-A3B ratios, qwen4exp: the default tiny model)."""
    if family == "qwen4":
        for k, v in QWEN4_GEOMETRY.items():
            globals()[k] = v
        globals()["LAYER_TYPES"] = ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(N_LAYERS)]
    elif family != "qwen4exp":
        raise ValueError(family)


def make_checkpoint(out_dir: Path, seed=0, mtp_as_layer=False, family="qwen4exp"):
    """mtp_as_layer: write the MTP block's trunk-shaped tensors as layer N_LAYERS (a 9-layer trunk with a trailing full-attention layer), so the
    ordinary converter turns them into blk.8.* exactly as the trunk's; make_mtp_head.py cuts the head GGUF out of that conversion."""
    out_dir.mkdir(parents=True, exist_ok=True)
    write_tokenizer(out_dir, family)
    eos_id = SPECIALS.index("<|endoftext|>")
    cfg = make_config(eos_id, family)
    if mtp_as_layer:
        cfg["text_config"]["num_hidden_layers"] = N_LAYERS + 1
        cfg["text_config"]["layer_types"] = LAYER_TYPES + ["full_attention"]
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    (out_dir / "generation_config.json").write_text(json.dumps({"bos_token_id": eos_id, "eos_token_id": [2, eos_id]}))
    g = Gen(seed)
    top = Shard("model-00001-of-00004.safetensors")
    top.add("model.language_model.embed_tokens.weight", g.n(VOCAB, HIDDEN, std=1.0), "BF16")
    top.add("lm_head.weight", g.n(VOCAB, HIDDEN, std=0.3), "BF16")
    add_gated_residual(g, top, "model.language_model.hyper_connection_mixer.", use_combine=False)
    layers = Shard("model-00002-of-00004.safetensors")
    ple_ids = [i - 1 for i in PLE_LAYER_IDS]
    for il in range(N_LAYERS):
        p = f"model.language_model.layers.{il}."
        add_gated_residual(g, layers, p + "attn_hyper_connection.")
        add_gated_residual(g, layers, p + "mlp_hyper_connection.")
        (add_gdn if LAYER_TYPES[il] == "linear_attention" else add_attention)(g, layers, p)
        add_moe(g, layers, p)
        if il in ple_ids:
            add_ple(g, layers, p, ple_ids.index(il), eos_id)
    extra = Shard("model-00003-of-00004.safetensors")
    # the MTP head (the text converter drops it; make_mtp_head.py builds the head GGUF from it). Names as in the real checkpoint's index.
    mtp_dst = layers if mtp_as_layer else extra
    mp = f"model.language_model.layers.{N_LAYERS}." if mtp_as_layer else "mtp.layers.0."
    mtp_extra = Shard("model-00004-of-00004.safetensors")
    mtp_extra.add("mtp.fc_embedding.weight", g.n(HIDDEN, HIDDEN, std=0.2), "BF16")
    mtp_extra.add("mtp.fc_hidden.weight", g.n(HIDDEN, HIDDEN, std=0.2), "BF16")
    mtp_extra.add("mtp.pre_fc_norm_embedding.weight", g.n(HIDDEN, std=0.2), "BF16")
    mtp_extra.add("mtp.pre_fc_norm_hidden.weight", g.n(HC * HIDDEN, std=0.2), "BF16")
    add_gated_residual(g, mtp_extra, "mtp.hyper_connection_mixer.", use_combine=False)
    add_gated_residual(g, mtp_dst, mp + "attn_hyper_connection.")
    add_gated_residual(g, mtp_dst, mp + "mlp_hyper_connection.")
    add_attention(g, mtp_dst, mp)
    add_moe(g, mtp_dst, mp)
    if family == "qwen4":
        add_visual(g, extra, depth=27)   # the real tower: 333 tensors (27 blocks)
    else:
        extra.add("model.visual.patch_embed.proj.weight", g.n(32, 3, 2, 16, 16, std=0.02), "BF16")
        extra.add("model.visual.merger.linear_fc2.weight", g.n(HIDDEN, 128, std=0.02), "BF16")
    weight_map = {}
    for sh in (top, layers, extra) + ((mtp_extra,) if not mtp_as_layer else (mtp_extra,)):
        sh.write(out_dir)
        weight_map.update({k: sh.name for k in sh.tensors})
    (out_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}, indent=1))
    return out_dir


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--family", choices=["qwen4exp", "qwen4"], default="qwen4exp")
    a = ap.parse_args()
    use_family(a.family)
    print(make_checkpoint(Path(a.out_dir), a.seed, family=a.family))
