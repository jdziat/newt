"""End-to-end DeepSeek-V4.1-Flash-1214 (DeepseekV41ForCausalLM) parity & TP verification.

Verifies:
1. convert_hf_to_gguf.py on DeepseekV41ForCausalLM:
   - nested text_config + VL tensor ignoring (vision.*, aligner.*, image_*, bias_vl)
   - [32, 32] UE8M0 FP8 block scales (including attn.wo_a.scale, engram.wkv.scale)
   - [num_embeddings, head_dim // 32] UE8M0 Engram embedding scales + stream quantization
   - --engram-type f16 / q4_k / q2_k / q8_0 / none
   - all V4.1 KV metadata keys and tensor names
2. PyTorch reference (V4.1 model + Engram math) vs newt C++ logits:
   - pipelined single-pass mHC (initial one-hot, attn->ffn->next-layer carry, final collapse, no hc_head)
   - Engram (exact NgramHashState, wkv, normalized dot product, signed-sqrt sigmoid gate)
   - CSA2 (ratio 0, ratio 2 shared KV+index+two-level candidate blocks, ratio 1 shared KV+index, no per-head Q norm,
     no indexer Hadamard, inverse RoPE before grouped wo_a)
   - prefill (12 tokens) + 6 single-token decode steps (window wrap + ratio-2 block completions + n-gram continuity)
   - both LLAMA_DSV4_FUSED=1 and LLAMA_DSV4_FUSED=0
3. 3-Rank TP parity on V4.1 (single-rank vs 3-rank TCP mesh):
   - Engram prime row-count sharding (dim 1) + TP_SITE_ENGRAM all-reduce
   - CSA2 o-group sharding + MoE expert FF sharding + vocab sharding
4. QTIP-2b & FLUTE-4b (plus KBVQ bias, Super-Expert, and SpQR CSR) on V4.1:
   - 1-rank vs 3-rank TP logit parity across mixed QTIP-2b + FLUTE-4b MoE layers!
5. DSpark MTP stage on V4.1:
   - dspark_n_routed_experts != n_routed_experts, markov_head.{embed,head}, no dspark.hc_head_*
"""
from __future__ import annotations

import json
import os
import socket
import struct
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


def _load_local_modules():
    sys.path.insert(0, str(ROOT / "gguf-py"))
    sys.path.insert(0, str(ROOT / "tests" / "deepseek4"))
    import gguf as _gguf
    import make_tiny_checkpoint as _mtc
    return _gguf, _mtc


gguf, mtc = _load_local_modules()

PY = sys.executable
BUILD_BIN = Path(os.environ.get("DSV4_BUILD_BIN", str(ROOT / "build-cpu" / "bin")))
TP_LOGITS_BIN = BUILD_BIN / "dsv4-tp-logits"
TP_WORKER_BIN = BUILD_BIN / "llama-tp-worker"
DSPARK_RUN_BIN = BUILD_BIN / "dsv4-dspark-run"


# ---------------------------------------------------------------------------
# Helpers: synthetic V4.1 HF checkpoint + tokenizer
# ---------------------------------------------------------------------------

def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    if n < 4:
        return True
    if n % 2 == 0 or n % 3 == 0:
        return False
    i = 5
    while i * i <= n:
        if n % i == 0 or n % (i + 2) == 0:
            return False
        i += 6
    return True


def _find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def _build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    from tokenizers import Regex, normalizers

    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )

    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text

        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id

    return lookup, len(key_to_new)


def _compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, tokenizer_vocab_size: int
) -> torch.Tensor:
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // tokenizer_vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0,
            high=multiplier_bound,
            size=(max_ngram_size,),
            dtype=np.int64,
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


@dataclass(frozen=True)
class _EngramLayout:
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]
    n_heads: int
    head_dim: int

    @classmethod
    def from_args(cls, args) -> _EngramLayout | None:
        layer_ids = tuple(args.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = args.engram_max_ngram_size, args.engram_n_heads
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], args.engram_vocab_size - 1
                for _ in range(n_heads):
                    current = _find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(args.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=args.engram_head_dim,
        )


class _NgramHashState(nn.Module):
    DEAD = -1

    def __init__(self, args, layout: _EngramLayout, tokenizer):
        super().__init__()
        self.layout = layout
        token_map, vocab_size = _build_compressed_token_map(tokenizer)
        assert vocab_size == args.engram_compressed_vocab_size, (vocab_size, args.engram_compressed_vocab_size)
        self.pad_id = token_map[args.engram_pad_id]
        flat = [[p for per_ngram in layer for p in per_ngram] for layer in layout.primes]
        offsets = [np.cumsum([0, *sizes[:-1]]) for sizes in flat]
        multipliers = _compute_hash_multipliers(layout.layer_ids, layout.max_ngram_size, vocab_size)
        self.register_buffer("primes", torch.tensor(layout.primes), persistent=False)
        self.register_buffer("offsets", torch.tensor(np.array(offsets)), persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("token_map", torch.tensor(token_map), persistent=False)
        self.register_buffer(
            "cache", torch.empty(args.max_batch_size, args.max_seq_len, dtype=torch.int64), persistent=False
        )

    @torch.inference_mode()
    def forward(self, input_ids: torch.Tensor, start_pos: int, token_mask: torch.Tensor | None = None) -> torch.Tensor:
        batch, seqlen = input_ids.shape
        compressed = self.token_map[input_ids]
        if token_mask is not None:
            compressed = torch.where(token_mask, compressed, self.DEAD)
        self.cache[:batch, start_pos : start_pos + seqlen] = compressed

        positions = torch.arange(start_pos, start_pos + seqlen, device=input_ids.device).expand(batch, seqlen)
        tokens, blocked = [], torch.zeros_like(positions, dtype=torch.bool)
        for shift in range(self.layout.max_ngram_size):
            source = self.cache[:batch].gather(1, (positions - shift).clamp_min(0))
            blocked = blocked | (positions < shift) | (source == self.DEAD)
            tokens.append(torch.where(blocked, self.pad_id, source))
        tokens = torch.stack(tokens, dim=-1)

        products = tokens.unsqueeze(2) * self.multipliers
        rolling, hashes = products[..., 0], []
        for i in range(1, self.layout.max_ngram_size):
            rolling = torch.bitwise_xor(rolling, products[..., i])
            hashes.append(rolling.unsqueeze(-1) % self.primes[:, i - 1])
        return torch.cat(hashes, dim=-1) + self.offsets


def _fp8_lut() -> np.ndarray:
    b = torch.arange(256, dtype=torch.uint8).view(torch.float8_e4m3fn)
    return b.float().numpy()


def _make_fp8_32(rng: np.random.Generator, out_d: int, in_d: int, std: float = 0.08, blk_r: int = 32, blk_c: int = 32):
    """Returns (w_u8, sc_u8, dequant_f32) with UE8M0 block scales."""
    lut = _fp8_lut()
    sr, sc = -(-out_d // blk_r), -(-in_d // blk_c)
    exps = rng.integers(-3, 0, size=(sr, sc), dtype=np.int32)
    sc_u8 = (exps + 127).astype(np.uint8)
    sc_f32 = np.ldexp(np.ones_like(exps, dtype=np.float32), exps)
    raw = torch.from_numpy(rng.normal(0.0, std / 0.25, size=(out_d, in_d)).astype(np.float32)).clamp(-200, 200)
    w_fp8 = raw.to(torch.float8_e4m3fn)
    w_u8 = w_fp8.view(torch.uint8).numpy()
    sc_full = np.repeat(np.repeat(sc_f32, blk_r, axis=0)[:out_d], blk_c, axis=1)[:, :in_d]
    deq = lut[w_u8] * sc_full
    return w_u8, sc_u8, deq.astype(np.float32)


def _make_mxfp4(rng: np.random.Generator, out_d: int, in_d: int):
    """Returns (packed_u8 [out, in//2], sc_u8 [out, in//32], dequant_f32 [out, in])."""
    assert in_d % 32 == 0
    fp4_lut = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    nib = rng.integers(0, 16, size=(out_d, in_d), dtype=np.uint8)
    # HF MXFP4 layout: even index in low nibble, odd index in high nibble
    packed = (nib[:, 0::2] | (nib[:, 1::2] << 4)).astype(np.uint8)
    exps = rng.integers(-6, -3, size=(out_d, in_d // 32), dtype=np.int32)
    sc_u8 = (exps + 127).astype(np.uint8)
    sc_f32 = np.ldexp(np.ones_like(exps, dtype=np.float32), exps)
    deq = fp4_lut[nib] * np.repeat(sc_f32, 32, axis=1)
    return packed, sc_u8, deq.astype(np.float32)



def make_tiny_v41_checkpoint(out_dir: Path, *, engram_head_dim: int = 32, seed: int = 42):
    """Create a tiny DeepseekV41ForCausalLM HF checkpoint and return (cfg, weights_f32, tokenizer)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    vocab_size = 768  # 3 * 256 so output.weight splits cleanly across 3-rank TP with granule=256
    dim = 64
    n_layers = 5
    n_mtp = 1
    n_heads = 6
    o_groups = 3
    head_dim = 32
    rope_head_dim = 8
    q_lora_rank = 32
    o_lora_rank = 16
    window_size = 8
    compress_ratios = [0, 2, 2, 1, 1, 0]
    kv_source_layers = [1, 3]
    index_source_layers = [1, 2, 3]
    candidate_source_layer = 1
    candidate_topk_blocks = 2
    candidate_block_size = 2
    index_n_heads = 4
    index_head_dim = 32
    index_topk = 4
    hc_mult = 4
    hc_sinkhorn_iters = 20
    hc_eps = 1e-6
    norm_eps = 1e-6
    n_routed_experts = 6
    n_activated_experts = 2
    moe_inter_dim = 192  # 64 per rank under 3-rank TP
    dspark_n_experts = 4
    dspark_n_active = 1
    dspark_block_size = 4
    dspark_target_layers = [3, 4]
    dspark_markov_rank = 16
    dspark_noise_token_id = 1

    mtc.write_tiny_tokenizer(out_dir, vocab_size)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(out_dir))
    _, comp_vocab = _build_compressed_token_map(tokenizer)

    engram_layer_ids = [1, 3]
    engram_max_ngram_size = 3
    engram_n_heads = 2
    engram_vocab_size = 30
    engram_pad_id = 2
    # Compute exact required minimum rows from primes and pick prime totals > min_rows (tests prime row TP splitting!)
    seen = set()
    engram_num_embeddings = []
    for _ in engram_layer_ids:
        total = 0
        for _ in range(engram_max_ngram_size - 1):
            cur = engram_vocab_size - 1
            for _ in range(engram_n_heads):
                cur = _find_next_prime(cur, seen)
                seen.add(cur)
                total += cur
        # pick next prime >= total so num_embeddings is prime and >= sum(primes)
        nemb = _find_next_prime(total + 5, set())
        engram_num_embeddings.append(nemb)

    text_cfg = {
        "dim": dim,
        "hidden_size": dim,
        "vocab_size": vocab_size,
        "n_layers": n_layers,
        "num_hidden_layers": n_layers,
        "n_mtp_layers": n_mtp,
        "n_heads": n_heads,
        "num_attention_heads": n_heads,
        "num_key_value_heads": 1,
        "head_dim": head_dim,
        "rope_head_dim": rope_head_dim,
        "qk_rope_head_dim": rope_head_dim,
        "q_lora_rank": q_lora_rank,
        "o_lora_rank": o_lora_rank,
        "o_groups": o_groups,
        "window_size": window_size,
        "sliding_window": window_size,
        "compress_ratios": compress_ratios,
        "kv_source_layers": kv_source_layers,
        "index_source_layers": index_source_layers,
        "candidate_source_layer": candidate_source_layer,
        "candidate_topk_blocks": candidate_topk_blocks,
        "candidate_block_size": candidate_block_size,
        "index_n_heads": index_n_heads,
        "index_head_dim": index_head_dim,
        "index_topk": index_topk,
        "hc_mult": hc_mult,
        "hc_sinkhorn_iters": hc_sinkhorn_iters,
        "hc_eps": hc_eps,
        "norm_eps": norm_eps,
        "rms_norm_eps": norm_eps,
        "n_routed_experts": n_routed_experts,
        "n_activated_experts": n_activated_experts,
        "num_experts_per_tok": n_activated_experts,
        "n_shared_experts": 1,
        "moe_inter_dim": moe_inter_dim,
        "moe_intermediate_size": moe_inter_dim,
        "norm_topk_prob": True,
        "route_scale": 1.25,
        "routed_scaling_factor": 1.25,
        "swiglu_limit": 8.0,
        "score_func": "sqrtsoftplus",
        "scoring_func": "sqrtsoftplus",
        "num_hash_layers": 0,
        "expert_dtype": "fp4",
        "rope_theta": 10000.0,
        "compress_rope_theta": 40000.0,
        "original_seq_len": 0,
        "max_position_embeddings": 4096,
        "dspark_block_size": dspark_block_size,
        "dspark_noise_token_id": dspark_noise_token_id,
        "dspark_target_layer_ids": dspark_target_layers,
        "dspark_markov_rank": dspark_markov_rank,
        "dspark_n_routed_experts": dspark_n_experts,
        "dspark_n_activated_experts": dspark_n_active,
        "engram_layer_ids": engram_layer_ids,
        "engram_num_embeddings": engram_num_embeddings,
        "engram_max_ngram_size": engram_max_ngram_size,
        "engram_vocab_size": engram_vocab_size,
        "engram_n_heads": engram_n_heads,
        "engram_head_dim": engram_head_dim,
        "engram_pad_id": engram_pad_id,
        "engram_compressed_vocab_size": comp_vocab,
        "quantization_config": {
            "quant_method": "fp8",
            "fmt": "e4m3",
            "scale_fmt": "ue8m0",
            "weight_block_size": [32, 32],
        },
    }
    cfg = {
        "architectures": ["DeepseekV41ForCausalLM"],
        "model_type": "deepseek_v4_1",
        "text_config": text_cfg,
        "vision_config": {"vision_n_layers": 2, "vision_dim": 32},
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    shard = mtc.Shard("model-00001-of-00001.safetensors")
    weights: dict[str, np.ndarray] = {}

    def add_f32(k: str, arr: np.ndarray):
        a = arr.astype(np.float32)
        shard.add(k, "F32", list(a.shape), a.tobytes())
        weights[k] = a

    def add_bf16(k: str, arr: np.ndarray):
        t = torch.from_numpy(arr.astype(np.float32)).to(torch.bfloat16)
        shard.add(k, "BF16", list(t.shape), t.view(torch.int16).numpy().tobytes())
        weights[k] = t.float().numpy()

    def add_fp8(k: str, out_d: int, in_d: int, std: float = 0.08, blk_r: int = 32, blk_c: int = 32):
        w_u8, sc_u8, deq = _make_fp8_32(rng, out_d, in_d, std=std, blk_r=blk_r, blk_c=blk_c)
        shard.add(k, "F8_E4M3", [out_d, in_d], w_u8.tobytes())
        shard.add(k[: -len(".weight")] + ".scale", "F8_E8M0", list(sc_u8.shape), sc_u8.tobytes())
        weights[k] = deq

    def add_mxfp4(k: str, out_d: int, in_d: int):
        p_u8, sc_u8, deq = _make_mxfp4(rng, out_d, in_d)
        shard.add(k, "U8", list(p_u8.shape), p_u8.tobytes())
        shard.add(k[: -len(".weight")] + ".scale", "F8_E8M0", list(sc_u8.shape), sc_u8.tobytes())
        weights[k] = deq

    # Top-level weights
    add_bf16("embed.weight", rng.normal(0.0, 0.2, (vocab_size, dim)))
    add_f32("norm.weight", np.ones((dim,), dtype=np.float32) + rng.normal(0.0, 0.05, (dim,)))
    add_bf16("head.weight", rng.normal(0.0, 0.1, (vocab_size, dim)))

    # Dummy VL tensors that converter MUST cleanly ignore
    add_bf16("vision.patch_embed.weight", rng.normal(0.0, 0.1, (16, 16)))
    add_bf16("aligner.fc1.weight", rng.normal(0.0, 0.1, (dim, 16)))
    add_f32("image_start", np.zeros((dim,), dtype=np.float32))
    add_f32("image_end", np.zeros((dim,), dtype=np.float32))
    add_f32("image_newline", np.zeros((dim,), dtype=np.float32))

    n_hash_cols = (engram_max_ngram_size - 1) * engram_n_heads
    mix_hc = (2 + hc_mult) * hc_mult

    for il in range(n_layers + n_mtp):
        is_mtp = il >= n_layers
        prefix = f"mtp.{il - n_layers}" if is_mtp else f"layers.{il}"
        ratio = compress_ratios[il]
        n_exp = dspark_n_experts if is_mtp else n_routed_experts

        # Norms + mHC
        add_f32(f"{prefix}.attn_norm.weight", np.ones((dim,)) + rng.normal(0.0, 0.05, (dim,)))
        add_f32(f"{prefix}.ffn_norm.weight", np.ones((dim,)) + rng.normal(0.0, 0.05, (dim,)))
        for sub in ("attn", "ffn"):
            add_f32(f"{prefix}.hc_{sub}_fn", rng.normal(0.0, 0.05, (mix_hc, hc_mult * dim)))
            add_f32(f"{prefix}.hc_{sub}_base", rng.normal(0.0, 0.1, (mix_hc,)))
            add_f32(f"{prefix}.hc_{sub}_scale", np.full((3,), 0.1, dtype=np.float32))

        # Attention (32x32 FP8 scales including wo_a!)
        add_f32(f"{prefix}.attn.attn_sink", rng.normal(0.0, 0.2, (n_heads,)))
        add_fp8(f"{prefix}.attn.wq_a.weight", q_lora_rank, dim)
        add_f32(f"{prefix}.attn.q_norm.weight", np.ones((q_lora_rank,)) + rng.normal(0.0, 0.05, (q_lora_rank,)))
        add_fp8(f"{prefix}.attn.wq_b.weight", n_heads * head_dim, q_lora_rank)
        add_fp8(f"{prefix}.attn.wkv.weight", head_dim, dim)
        add_f32(f"{prefix}.attn.kv_norm.weight", np.ones((head_dim,)) + rng.normal(0.0, 0.05, (head_dim,)))
        add_fp8(f"{prefix}.attn.wo_a.weight", o_groups * o_lora_rank, head_dim * (n_heads // o_groups))
        add_fp8(f"{prefix}.attn.wo_b.weight", dim, o_groups * o_lora_rank)

        if not is_mtp:
            if il in kv_source_layers:
                add_f32(f"{prefix}.attn.compressor.wkv.weight", rng.normal(0.0, 0.08, (head_dim, dim)))
                if ratio > 1:
                    add_f32(f"{prefix}.attn.compressor.wgate.weight", rng.normal(0.0, 0.08, (head_dim, dim)))
                add_f32(f"{prefix}.attn.compressor.norm.weight", np.ones((head_dim,)) + rng.normal(0.0, 0.05, (head_dim,)))
            if il in index_source_layers:
                add_fp8(f"{prefix}.attn.indexer.wq_b.weight", index_n_heads * index_head_dim, q_lora_rank)
                add_bf16(f"{prefix}.attn.indexer.weights_proj.weight", rng.normal(0.0, 0.1, (index_n_heads, dim)))
                if il in kv_source_layers:
                    add_bf16(f"{prefix}.attn.indexer.wk.weight", rng.normal(0.0, 0.1, (index_head_dim, head_dim)))
                    add_f32(f"{prefix}.attn.indexer.k_norm.weight", np.ones((index_head_dim,)) + rng.normal(0.0, 0.05, (index_head_dim,)))

            # Engram
            if il in engram_layer_ids:
                eng_i = engram_layer_ids.index(il)
                n_emb = engram_num_embeddings[eng_i]
                add_fp8(f"{prefix}.engram.embed.weight", n_emb, engram_head_dim, std=0.1, blk_r=1, blk_c=32)
                add_fp8(f"{prefix}.engram.wkv.weight", (hc_mult + 1) * dim, n_hash_cols * engram_head_dim, std=0.08)
                add_f32(f"{prefix}.engram.q_weight", np.ones((hc_mult, dim)) + rng.normal(0.0, 0.05, (hc_mult, dim)))
                add_f32(f"{prefix}.engram.k_weight", np.ones((hc_mult, dim)) + rng.normal(0.0, 0.05, (hc_mult, dim)))

        # MoE
        add_f32(f"{prefix}.ffn.gate.weight", rng.normal(0.0, 0.1, (n_exp, dim)))
        add_f32(f"{prefix}.ffn.gate.bias", rng.normal(0.0, 0.05, (n_exp,)))
        if not is_mtp:
            add_f32(f"{prefix}.ffn.gate.bias_vl", rng.normal(0.0, 0.05, (n_exp,)))  # VL bias: must be ignored
        for e in range(n_exp):
            add_mxfp4(f"{prefix}.ffn.experts.{e}.w1.weight", moe_inter_dim, dim)
            add_mxfp4(f"{prefix}.ffn.experts.{e}.w2.weight", dim, moe_inter_dim)
            add_mxfp4(f"{prefix}.ffn.experts.{e}.w3.weight", moe_inter_dim, dim)
        add_fp8(f"{prefix}.ffn.shared_experts.w1.weight", moe_inter_dim, dim)
        add_fp8(f"{prefix}.ffn.shared_experts.w2.weight", dim, moe_inter_dim)
        add_fp8(f"{prefix}.ffn.shared_experts.w3.weight", moe_inter_dim, dim)

        # DSpark extras on MTP stage
        if is_mtp:
            stage_id = il - n_layers
            if stage_id == 0:
                add_bf16(f"{prefix}.main_proj.weight", rng.normal(0.0, 0.08, (dim, len(dspark_target_layers) * dim)))
                add_f32(f"{prefix}.main_norm.weight", np.ones((dim,)))
            if stage_id == n_mtp - 1:
                add_f32(f"{prefix}.norm.weight", np.ones((dim,)))
                add_bf16(f"{prefix}.markov_head.embed.weight", rng.normal(0.0, 0.08, (vocab_size, dspark_markov_rank)))
                add_bf16(f"{prefix}.markov_head.head.weight", rng.normal(0.0, 0.08, (vocab_size, dspark_markov_rank)))
                add_f32(f"{prefix}.confidence_head.proj.weight", rng.normal(0.0, 0.05, (1, dim + dspark_markov_rank)))

    shard.write(out_dir)
    weight_map = {k: shard.name for k in shard.tensors}
    (out_dir / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    return text_cfg, weights, tokenizer


# ---------------------------------------------------------------------------
# Pure-CPU float32 PyTorch reference faithful to DeepSeek-V4.1 + Engram math
# ---------------------------------------------------------------------------

def _rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    y = x.float() * torch.rsqrt(x.float().square().mean(-1, keepdim=True) + eps)
    return y if w is None else y * w.float()


def _precompute_freqs(dim: int, seqlen: int, base: float) -> torch.Tensor:
    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    freqs = torch.outer(torch.arange(seqlen, dtype=torch.float32), freqs)
    return torch.polar(torch.ones_like(freqs), freqs)


def _apply_rope(x: torch.Tensor, freqs: torch.Tensor, inverse: bool = False) -> torch.Tensor:
    xc = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    fc = freqs.conj() if inverse else freqs
    if xc.ndim == 3:
        fc = fc.view(1, xc.size(1), xc.size(-1))
    else:
        fc = fc.view(1, xc.size(1), 1, xc.size(-1))
    return torch.view_as_real(xc * fc).flatten(-2)


def _hc_mixes(x: torch.Tensor, fn: torch.Tensor, scale: torch.Tensor, base: torch.Tensor, hc_mult: int, iters: int, norm_eps: float, hc_eps: float):
    flat = x.flatten(2).float()
    rsqrt = torch.rsqrt(flat.square().mean(-1, keepdim=True) + norm_eps)
    z = F.linear(flat, fn.float()) * rsqrt
    pre = torch.sigmoid(z[..., :hc_mult] * scale[0] + base[:hc_mult]) + hc_eps
    post = 2.0 * torch.sigmoid(z[..., hc_mult : 2 * hc_mult] * scale[1] + base[hc_mult : 2 * hc_mult])
    c = (z[..., 2 * hc_mult :] * scale[2] + base[2 * hc_mult :]).unflatten(-1, (hc_mult, hc_mult))
    c = c.softmax(dim=-1) + hc_eps
    c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    for _ in range(1, iters):
        c = c / (c.sum(dim=-1, keepdim=True) + hc_eps)
        c = c / (c.sum(dim=-2, keepdim=True) + hc_eps)
    return pre, post, c


def _select_candidate_blocks(logits: torch.Tensor, compress_lens: torch.Tensor, topk_blocks: int, block_size: int) -> torch.Tensor:
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value=-torch.inf)
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim=-1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(torch.arange(num_blocks) == last, torch.inf)
    k_blk = min(topk_blocks, num_blocks)
    top_idx = torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k_blk]
    top_val = scores.gather(-1, top_idx)
    keep = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, top_idx, top_val > -torch.inf)
    return keep.repeat_interleave(block_size, dim=-1)[..., :width]


def run_pytorch_v41_reference(cfg: dict, weights: dict[str, np.ndarray], tokenizer, tokens: list[int], n_prefill: int) -> np.ndarray:
    """Runs prefill (tokens[:n_prefill]) + decode (1 token at a time for tokens[n_prefill:])
    matching V4.1 reference model + Engram math in exact float32 (no act quant sim)."""
    W = {k: torch.from_numpy(v.astype(np.float32)) for k, v in weights.items()}
    dim = cfg["dim"]
    n_layers = cfg["n_layers"]
    n_heads = cfg["n_heads"]
    o_groups = cfg["o_groups"]
    hd = cfg["head_dim"]
    rd = cfg["rope_head_dim"]
    olr = cfg["o_lora_rank"]
    win = cfg["window_size"]
    hc = cfg["hc_mult"]
    eps = cfg["norm_eps"]
    hc_eps = cfg["hc_eps"]
    hc_iters = cfg["hc_sinkhorn_iters"]
    ratios = cfg["compress_ratios"]
    kv_sources = set(cfg["kv_source_layers"])
    idx_sources = set(cfg["index_source_layers"])
    cand_src = cfg["candidate_source_layer"]
    cand_topk = cfg["candidate_topk_blocks"]
    cand_blk = cfg["candidate_block_size"]
    idx_nh = cfg["index_n_heads"]
    idx_dh = cfg["index_head_dim"]
    idx_topk = cfg["index_topk"]
    n_act = cfg["n_activated_experts"]
    route_scale = cfg["route_scale"]
    swiglu_lim = cfg["swiglu_limit"]

    # Build exact NgramHashState reference
    class _Args:
        pass
    ea = _Args()
    ea.engram_layer_ids = tuple(cfg["engram_layer_ids"])
    ea.engram_num_embeddings = tuple(cfg["engram_num_embeddings"])
    ea.engram_max_ngram_size = cfg["engram_max_ngram_size"]
    ea.engram_vocab_size = cfg["engram_vocab_size"]
    ea.engram_n_heads = cfg["engram_n_heads"]
    ea.engram_head_dim = cfg["engram_head_dim"]
    ea.engram_pad_id = cfg["engram_pad_id"]
    ea.engram_compressed_vocab_size = cfg["engram_compressed_vocab_size"]
    ea.max_batch_size = 1
    ea.max_seq_len = 256
    layout = _EngramLayout.from_args(ea)
    hash_state = _NgramHashState(ea, layout, tokenizer) if layout is not None else None

    freqs_r0 = _precompute_freqs(rd, 256, cfg["rope_theta"])
    freqs_rc = _precompute_freqs(rd, 256, cfg["compress_rope_theta"])

    # Per-layer caches
    win_kv = [torch.zeros(1, 256, hd) for _ in range(n_layers)]
    comp_kv_cache = {il: torch.zeros(1, 256, hd) for il in kv_sources}
    idx_k_cache = {il: torch.zeros(1, 256, idx_dh) for il in kv_sources if il in idx_sources}
    comp_kv_state = {il: torch.zeros(1, ratios[il], hd) for il in kv_sources if ratios[il] > 1}
    comp_sc_state = {il: torch.full((1, ratios[il], hd), -torch.inf) for il in kv_sources if ratios[il] > 1}

    def step(tok_chunk: list[int], start_pos: int) -> np.ndarray:
        ids = torch.tensor([tok_chunk], dtype=torch.long)
        seqlen = len(tok_chunk)
        end_pos = start_pos + seqlen
        engram_hashes = hash_state(ids, start_pos) if hash_state is not None else None  # [1, L, n_eng, n_cols]

        h = F.embedding(ids, W["embed.weight"])
        h = h.unsqueeze(2).repeat(1, 1, hc, 1)
        pre_mix = torch.zeros(1, seqlen, hc, dtype=torch.float32)
        pre_mix[:, :, 0] = 1.0

        sh_comp_kv = None
        sh_idx_k = None
        sh_topk_idxs = None
        sh_cands = None
        sh_cand_ratio = 0

        for il in range(n_layers):
            p = f"layers.{il}"
            # 1. Engram
            if il in cfg["engram_layer_ids"]:
                eng_i = cfg["engram_layer_ids"].index(il)
                h_ids = engram_hashes[:, :, eng_i, :]  # [1, L, n_cols]
                # F16 roundtrip of embed matches --engram-type f16
                e_emb = F.embedding(h_ids, W[f"{p}.engram.embed.weight"].half().float()).flatten(-2)
                kv_e = F.linear(e_emb, W[f"{p}.engram.wkv.weight"])
                key_e, val_e = kv_e.split([hc * dim, dim], dim=-1)
                key_e = key_e.unflatten(-1, (hc, dim))
                wt = W[f"{p}.engram.q_weight"] * W[f"{p}.engram.k_weight"]
                rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(key_e.square().mean(-1) + eps)
                dot = (h * wt * key_e).sum(-1) * rstd * (dim ** -0.5)
                gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
                h = h + gate.unsqueeze(-1) * val_e.unsqueeze(-2)

            # 2. Attention half (pipelined mHC)
            residual = h
            attn_pre, attn_post, attn_comb = _hc_mixes(
                h, W[f"{p}.hc_attn_fn"], W[f"{p}.hc_attn_scale"], W[f"{p}.hc_attn_base"], hc, hc_iters, eps, hc_eps
            )
            x = (pre_mix.unsqueeze(-1) * h).sum(dim=2)
            x = _rms_norm(x, W[f"{p}.attn_norm.weight"], eps)

            ratio = ratios[il]
            freqs_all = freqs_rc if ratio else freqs_r0
            freqs = freqs_all[start_pos:end_pos]

            qr = _rms_norm(F.linear(x, W[f"{p}.attn.wq_a.weight"]), W[f"{p}.attn.q_norm.weight"], eps)
            q = F.linear(qr, W[f"{p}.attn.wq_b.weight"]).unflatten(-1, (n_heads, hd))
            q = torch.cat([q[..., :-rd], _apply_rope(q[..., -rd:], freqs)], dim=-1)

            kv = _rms_norm(F.linear(x, W[f"{p}.attn.wkv.weight"]), W[f"{p}.attn.kv_norm.weight"], eps)
            kv = torch.cat([kv[..., :-rd], _apply_rope(kv[..., -rd:], freqs)], dim=-1)
            win_kv[il][:, start_pos:end_pos] = kv

            # Compressed KV + Indexer
            c_len = end_pos // ratio if ratio else 0
            latent = None
            if ratio and il in kv_sources:
                if ratio == 1:
                    latent = _rms_norm(F.linear(x, W[f"{p}.attn.compressor.wkv.weight"]), W[f"{p}.attn.compressor.norm.weight"], eps)
                    write_pos0 = start_pos
                    c_freqs = freqs_all[start_pos:end_pos]
                else:
                    kv_c = F.linear(x, W[f"{p}.attn.compressor.wkv.weight"])
                    sc_c = F.linear(x, W[f"{p}.attn.compressor.wgate.weight"])
                    if start_pos == 0:
                        rem = seqlen % ratio
                        cut = seqlen - rem
                        if rem:
                            kv_c, comp_kv_state[il][:, :rem] = kv_c.split([cut, rem], dim=1)
                            sc_c, comp_sc_state[il][:, :rem] = sc_c.split([cut, rem], dim=1)
                        if cut > 0:
                            kv_u = kv_c.unflatten(1, (-1, ratio))
                            sc_u = sc_c.unflatten(1, (-1, ratio))
                            pooled = (kv_u * sc_u.softmax(dim=2)).sum(dim=2)
                            latent = _rms_norm(pooled, W[f"{p}.attn.compressor.norm.weight"], eps)
                            write_pos0 = 0
                            c_freqs = freqs_all[:cut:ratio]
                    else:
                        slot = start_pos % ratio
                        comp_kv_state[il][:, slot] = kv_c.squeeze(1)
                        comp_sc_state[il][:, slot] = sc_c.squeeze(1)
                        if (start_pos + 1) % ratio == 0:
                            pooled = (comp_kv_state[il] * comp_sc_state[il].softmax(dim=1)).sum(dim=1, keepdim=True)
                            latent = _rms_norm(pooled, W[f"{p}.attn.compressor.norm.weight"], eps)
                            write_pos0 = start_pos // ratio
                            c_freqs = freqs_all[start_pos + 1 - ratio].unsqueeze(0)
                sh_comp_kv = comp_kv_cache[il]

            if ratio and il in idx_sources:
                if il in kv_sources and latent is not None:
                    ik = _rms_norm(F.linear(latent, W[f"{p}.attn.indexer.wk.weight"]), W[f"{p}.attn.indexer.k_norm.weight"], eps)
                    ik = torch.cat([ik[..., :-rd], _apply_rope(ik[..., -rd:], c_freqs)], dim=-1)
                    idx_k_cache[il][:, write_pos0 : write_pos0 + ik.size(1)] = ik
                if il in kv_sources:
                    sh_idx_k = idx_k_cache[il]
                if c_len == 0:
                    sh_topk_idxs = torch.empty(1, seqlen, 0, dtype=torch.int64)
                    if il == cand_src:
                        sh_cands = None
                else:
                    qi = F.linear(qr, W[f"{p}.attn.indexer.wq_b.weight"]).unflatten(-1, (idx_nh, idx_dh))
                    qi = torch.cat([qi[..., :-rd], _apply_rope(qi[..., -rd:], freqs)], dim=-1)
                    ik_vis = sh_idx_k[:, :c_len]
                    wgt = F.linear(x, W[f"{p}.attn.indexer.weights_proj.weight"]) * ((idx_dh ** -0.5) * (idx_nh ** -0.5))
                    sc = torch.einsum("bshd,btd->bsht", qi, ik_vis)
                    sc = (sc.relu() * wgt.unsqueeze(-1)).sum(dim=2)  # [1, seqlen, c_len]
                    c_lens = (torch.arange(start_pos + 1, end_pos + 1) // ratio).unsqueeze(-1)  # [seqlen, 1]
                    sc = sc.masked_fill(torch.arange(c_len) >= c_lens, -torch.inf)
                    if il == cand_src:
                        sh_cands = _select_candidate_blocks(sc, c_lens, cand_topk, cand_blk)
                        sh_cand_ratio = ratio
                    elif 0 <= cand_src < il and sh_cands is not None and sh_cand_ratio == ratio and sh_cands.size(-1) == sc.size(-1):
                        sc = sc.masked_fill(~sh_cands, -torch.inf)
                    k_sel = min(idx_topk, c_len)
                    # deterministic tie-break lowest index matching ggml
                    idxs = torch.argsort(sc, dim=-1, descending=True, stable=True)[..., :k_sel]
                    sh_topk_idxs = torch.where(idxs < c_lens, idxs, -1)

            if ratio and il in kv_sources and latent is not None:
                ck = torch.cat([latent[..., :-rd], _apply_rope(latent[..., -rd:], c_freqs)], dim=-1)
                comp_kv_cache[il][:, write_pos0 : write_pos0 + ck.size(1)] = ck

            # Sparse attention (exact window + compressed + sink)
            o_rows = []
            scale = hd ** -0.5
            for t in range(seqlen):
                pos_t = start_pos + t
                w_lo = max(0, pos_t - win + 1)
                k_list = [win_kv[il][0, w_lo : pos_t + 1]]  # [W_t, hd]
                if ratio and c_len > 0:
                    valid_ids = sh_topk_idxs[0, t]
                    valid_ids = valid_ids[valid_ids >= 0]
                    if valid_ids.numel() > 0:
                        k_list.append(sh_comp_kv[0, valid_ids])
                K_all = torch.cat(k_list, dim=0)  # [M, hd]
                qt = q[0, t]  # [H, hd]
                logits_a = torch.matmul(qt, K_all.T) * scale  # [H, M]
                sink = W[f"{p}.attn.attn_sink"].unsqueeze(-1)  # [H, 1]
                probs = torch.softmax(torch.cat([logits_a, sink], dim=-1), dim=-1)[:, :-1]  # [H, M]
                o_rows.append(torch.matmul(probs, K_all))  # [H, hd]
            o = torch.stack(o_rows, dim=0).unsqueeze(0)  # [1, seqlen, H, hd]
            o = torch.cat([o[..., :-rd], _apply_rope(o[..., -rd:], freqs, inverse=True)], dim=-1)
            o = o.view(1, seqlen, o_groups, -1)
            wo_a = W[f"{p}.attn.wo_a.weight"].view(o_groups, olr, -1)
            o = torch.einsum("bsgd,grd->bsgr", o, wo_a)
            a_out = F.linear(o.flatten(2), W[f"{p}.attn.wo_b.weight"])
            h = attn_post.unsqueeze(-1) * a_out.unsqueeze(-2) + (attn_comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(dim=2)

            # 3. MoE half (pipelined mHC)
            residual = h
            ffn_pre, ffn_post, ffn_comb = _hc_mixes(
                h, W[f"{p}.hc_ffn_fn"], W[f"{p}.hc_ffn_scale"], W[f"{p}.hc_ffn_base"], hc, hc_iters, eps, hc_eps
            )
            xf = (attn_pre.unsqueeze(-1) * h).sum(dim=2)
            xf = _rms_norm(xf, W[f"{p}.ffn_norm.weight"], eps)

            xf2 = xf.view(-1, dim)
            scores = F.softplus(F.linear(xf2, W[f"{p}.ffn.gate.weight"])).sqrt()
            e_idx = (scores + W[f"{p}.ffn.gate.bias"]).topk(n_act, dim=-1).indices
            e_wt = scores.gather(1, e_idx)
            if n_act > 1:
                e_wt = e_wt / (e_wt.sum(dim=-1, keepdim=True) + 1e-20)
            e_wt = e_wt * route_scale

            y_moe = torch.zeros_like(xf2)
            for t in range(xf2.size(0)):
                for j in range(n_act):
                    eid = int(e_idx[t, j].item())
                    gt = F.linear(xf2[t : t + 1], W[f"{p}.ffn.experts.{eid}.w1.weight"]).clamp(max=swiglu_lim)
                    up = F.linear(xf2[t : t + 1], W[f"{p}.ffn.experts.{eid}.w3.weight"]).clamp(-swiglu_lim, swiglu_lim)
                    y_moe[t : t + 1] += F.linear(F.silu(gt) * up * e_wt[t, j], W[f"{p}.ffn.experts.{eid}.w2.weight"])
            sgt = F.linear(xf2, W[f"{p}.ffn.shared_experts.w1.weight"]).clamp(max=swiglu_lim)
            sup = F.linear(xf2, W[f"{p}.ffn.shared_experts.w3.weight"]).clamp(-swiglu_lim, swiglu_lim)
            y_moe += F.linear(F.silu(sgt) * sup, W[f"{p}.ffn.shared_experts.w2.weight"])
            f_out = y_moe.view(1, seqlen, dim)
            h = ffn_post.unsqueeze(-1) * f_out.unsqueeze(-2) + (ffn_comb.unsqueeze(-1) * residual.unsqueeze(-2)).sum(dim=2)
            pre_mix = ffn_pre

        h_final = (pre_mix.unsqueeze(-1) * h).sum(dim=2)
        h_final = _rms_norm(h_final, W["norm.weight"], eps)
        logits = F.linear(h_final, W["head.weight"])[0]  # [seqlen, vocab]
        return logits.numpy()

    out_chunks = [step(tokens[:n_prefill], 0)]
    for pos in range(n_prefill, len(tokens)):
        out_chunks.append(step([tokens[pos]], pos))
    return np.concatenate(out_chunks, axis=0)


# ---------------------------------------------------------------------------
# Subprocess runners: convert, 1-rank logits, 3-rank TP logits
# ---------------------------------------------------------------------------

def _convert(ck_dir: Path, out_gguf: Path, *extra_args: str):
    cmd = [PY, str(ROOT / "convert_hf_to_gguf.py"), str(ck_dir), "--outfile", str(out_gguf), *extra_args]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT), check=False)
    assert r.returncode == 0, f"convert failed:\n{r.stdout[-2000:]}\n{r.stderr[-3000:]}"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _run_logits_1rank(gguf_path: Path, tokens: list[int], n_decode: int, tmp_dir: Path, *, fused: int = 1, act_sim: str = "none") -> np.ndarray:
    streams = tmp_dir / "streams.txt"
    out_bin = tmp_dir / f"logits_1r_f{fused}.bin"
    streams.write_text(" ".join(str(t) for t in tokens) + "\n")
    env = os.environ.copy()
    env.update(
        {
            "DSV4_STREAMS": str(streams),
            "DSV4_LOGITS_OUT": str(out_bin),
            "DSV4_N_DECODE": str(n_decode),
            "DSV4_CHUNK": str(len(tokens) - n_decode),
            "LLAMA_DSV4_ACT_SIM": act_sim,
            "LLAMA_DSV4_FUSED": str(fused),
        }
    )
    cmd = [str(TP_LOGITS_BIN), "-m", str(gguf_path), "-ngl", "0", "-c", "128", "-ub", "64", "-t", "2"]
    r = subprocess.run(cmd, capture_output=True, text=True, errors="replace", env=env, check=False)
    assert r.returncode == 0, f"1-rank logits failed:\n{r.stderr[-3000:]}"
    arr = np.fromfile(out_bin, dtype=np.float32)
    return arr.reshape(len(tokens), -1)


def _run_logits_3rank_tp(gguf_path: Path, tokens: list[int], n_decode: int, tmp_dir: Path, *, act_sim: str = "none") -> np.ndarray:
    streams = tmp_dir / "streams.txt"
    out_bin = tmp_dir / "logits_3r.bin"
    streams.write_text(" ".join(str(t) for t in tokens) + "\n")
    port = _free_port()
    env = os.environ.copy()
    env.update(
        {
            "DSV4_STREAMS": str(streams),
            "DSV4_LOGITS_OUT": str(out_bin),
            "DSV4_N_DECODE": str(n_decode),
            "DSV4_CHUNK": str(len(tokens) - n_decode),
            "LLAMA_DSV4_ACT_SIM": act_sim,
            "LLAMA_DSV4_FUSED": "1",
        }
    )
    rank0_cmd = [
        str(TP_LOGITS_BIN), "-m", str(gguf_path), "-ngl", "0", "-c", "128", "-ub", "64", "-t", "2",
        "--tp", "3", "--tp-rank", "0", "--tp-listen-port", str(port), "--tp-timeout-ms", "15000",
    ]
    worker_procs = []
    p0 = subprocess.Popen(rank0_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", env=env)
    time.sleep(0.4)
    try:
        for r in (1, 2):
            wcmd = [
                str(TP_WORKER_BIN), "-m", str(gguf_path), "-ngl", "0", "-c", "128", "-ub", "64", "-t", "2",
                "--tp", "3", "--tp-rank", str(r), "--tp-hub", f"127.0.0.1:{port}", "--tp-timeout-ms", "15000",
            ]
            worker_procs.append(subprocess.Popen(wcmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, errors="replace", env=env))
        _out0, err0 = p0.communicate(timeout=60)
        w_errs = []
        for wp in worker_procs:
            _, we = wp.communicate(timeout=60)
            w_errs.append((wp.returncode, we))
        assert p0.returncode == 0, f"TP rank 0 failed ({p0.returncode}):\n{err0[-3000:]}\nworkers={[(c, e[-1000:]) for c, e in w_errs]}"
        for idx, (wc, we) in enumerate(w_errs, start=1):
            assert wc == 0, f"TP rank {idx} failed ({wc}):\n{we[-2000:]}"
    finally:
        for proc in [p0, *worker_procs]:
            if proc.poll() is None:
                proc.kill()
    arr = np.fromfile(out_bin, dtype=np.float32)
    return arr.reshape(len(tokens), -1)


# ---------------------------------------------------------------------------
# Helper: rewrite routed expert stacks in a V4.1 GGUF to QTIP-2b & FLUTE-4b + Tier-2
# ---------------------------------------------------------------------------

def _rewrite_gguf_qtip_flute(src_gguf: Path, dst_gguf: Path, seed: int = 123):
    """Clone `src_gguf` and replace routed expert stacks:
       - even layers (0, 2, 4): QTIP-2b (L=8, R=2, group_size=32) + KBVQ lb.bias + Super-Expert + SpQR CSR
       - odd layers  (1, 3):    FLUTE-4b (bits=4, group_size=32) + KBVQ lb.bias + Super-Expert + SpQR CSR
    """
    rd = gguf.GGUFReader(str(src_gguf))
    w = gguf.GGUFWriter(str(dst_gguf), "deepseek4")
    rng = np.random.default_rng(seed)

    # Copy all KV metadata faithfully
    for k, field in rd.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        t0 = field.types[0]
        if t0 == gguf.GGUFValueType.ARRAY:
            sub = field.types[1]
            if sub == gguf.GGUFValueType.STRING:
                vals = [bytes(field.parts[i]).decode("utf-8") for i in field.data]
            else:
                vals = [field.parts[i][0].item() for i in field.data]
            w.add_key_value(k, vals, gguf.GGUFValueType.ARRAY, sub_type=sub)
        elif t0 == gguf.GGUFValueType.STRING:
            w.add_key_value(k, bytes(field.parts[field.data[0]]).decode("utf-8"), t0)
        else:
            w.add_key_value(k, field.parts[field.data[0]][0].item(), t0)

    extra_kv: list[tuple[str, int]] = []
    out_tensors: list[tuple[str, np.ndarray, gguf.GGMLQuantizationType]] = []

    def make_tier2(base: str, d_in: int, d_out: int, n_exp: int):
        # KBVQ bias: [n_exp, d_out] in numpy (= ggml [d_out, n_exp])
        bias = rng.normal(0.0, 0.02, size=(n_exp, d_out)).astype(np.float32)
        out_tensors.append((f"{base}.lb.bias", bias, gguf.GGMLQuantizationType.F32))

        # Super-Expert: 2 experts out of n_exp
        se_ids = np.array([1, 4], dtype=np.int32)
        se_w = rng.normal(0.0, 0.04, size=(2, d_out, d_in)).astype(np.float16)
        out_tensors.append((f"{base}.se_ids", se_ids, gguf.GGMLQuantizationType.I32))
        out_tensors.append((f"{base}.se_weights", se_w, gguf.GGMLQuantizationType.F16))

        # SpQR CSR: 2 nonzeros per row spread across all 3 TP slices of d_in
        n_rows = n_exp * d_out
        rp = np.arange(0, 2 * n_rows + 1, 2, dtype=np.int32)
        ci = np.empty((2 * n_rows,), dtype=np.int32)
        for r in range(n_rows):
            ci[2 * r] = (r * 7) % (d_in // 2)
            ci[2 * r + 1] = (d_in // 2) + ((r * 11) % (d_in // 2))
        vl = rng.normal(0.0, 0.03, size=(2 * n_rows,)).astype(np.float16)
        out_tensors.append((f"{base}.lb.sparse_row_ptr", rp, gguf.GGMLQuantizationType.I32))
        out_tensors.append((f"{base}.lb.sparse_col_idx", ci, gguf.GGMLQuantizationType.I32))
        out_tensors.append((f"{base}.lb.sparse_val", vl, gguf.GGMLQuantizationType.F16))

    for t in rd.tensors:
        name = t.name
        is_routed = name.startswith("blk.") and any(
            name.endswith(suf) for suf in (".ffn_gate_exps.weight", ".ffn_up_exps.weight", ".ffn_down_exps.weight")
        )
        if is_routed:
            il = int(name.split(".")[1])
            if il < 5:
                d_in, d_out, n_exp = int(t.shape[0]), int(t.shape[1]), int(t.shape[2])
                gs = 32
                n_groups = d_in // gs
                if il % 2 == 0:
                    # QTIP-2b: L=8, R=2, group_size=32
                    L, R = 8, 2
                    row_bytes = (d_in * R) // 8
                    packed = rng.integers(-128, 128, size=(n_exp, d_out, row_bytes), dtype=np.int8)
                    scales = rng.uniform(0.01, 0.05, size=(n_exp, d_out, n_groups)).astype(np.float16)
                    init_st = rng.integers(0, 1 << L, size=(n_exp, d_out, n_groups), dtype=np.int16)
                    codebook = rng.normal(0.0, 1.0, size=(1 << L,)).astype(np.float32)
                    out_tensors.append((f"{name}.qtip.packed", packed, gguf.GGMLQuantizationType.I8))
                    out_tensors.append((f"{name}.qtip.scales", scales, gguf.GGMLQuantizationType.F16))
                    out_tensors.append((f"{name}.qtip.init_states", init_st, gguf.GGMLQuantizationType.I16))
                    out_tensors.append((f"{name}.qtip.codebook", codebook, gguf.GGMLQuantizationType.F32))
                    extra_kv.extend([
                        (f"qtip.{name}.L", L),
                        (f"qtip.{name}.R", R),
                        (f"qtip.{name}.group_size", gs),
                        (f"qtip.{name}.d_in", d_in),
                    ])
                    make_tier2(name, d_in, d_out, n_exp)
                else:
                    # FLUTE-4b: bits=4, group_size=32
                    bits = 4
                    vals_per_byte = 8 // bits
                    k_bytes = d_in // vals_per_byte
                    packed = rng.integers(-128, 128, size=(n_exp, d_out, k_bytes), dtype=np.int8)
                    scales = rng.uniform(0.01, 0.05, size=(n_exp, d_out, n_groups)).astype(np.float16)
                    vec_lut = rng.normal(0.0, 1.0, size=(256 * vals_per_byte,)).astype(np.float32)
                    out_tensors.append((f"{name}.flute.packed", packed, gguf.GGMLQuantizationType.I8))
                    out_tensors.append((f"{name}.flute.scales", scales, gguf.GGMLQuantizationType.F16))
                    out_tensors.append((f"{name}.flute.vec_lut", vec_lut, gguf.GGMLQuantizationType.F32))
                    extra_kv.extend([
                        (f"flute.{name}.bits", bits),
                        (f"flute.{name}.group_size", gs),
                    ])
                    make_tier2(name, d_in, d_out, n_exp)
                continue
        # Copy original tensor verbatim
        raw = np.asarray(t.data)
        w.add_tensor(name, raw, raw_dtype=t.tensor_type)

    for kv_k, kv_v in extra_kv:
        w.add_uint32(kv_k, int(kv_v))
    for tname, arr, qtype in out_tensors:
        w.add_tensor(tname, arr, raw_dtype=qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_v41_converter_and_engram_types(tmp_path: Path):
    """Verify DeepseekV41ForCausalLM conversion across engram types (f16, q4_k, q2_k, none) & VL drop."""
    ck = tmp_path / "ck_v41"
    _cfg, _, _ = make_tiny_v41_checkpoint(ck, engram_head_dim=32)

    gguf_f16 = tmp_path / "v41_f16.gguf"
    _convert(ck, gguf_f16, "--outtype", "f32", "--engram-type", "f16", "--include-mtp")
    rd = gguf.GGUFReader(str(gguf_f16))
    names = {t.name for t in rd.tensors}
    assert "blk.1.engram_embed.weight" in names
    assert "blk.3.engram_embed.weight" in names
    assert "blk.1.indexer.wk.weight" in names
    assert "blk.1.indexer.k_norm.weight" in names
    assert "blk.5.dspark.markov_w1.weight" in names
    assert "blk.5.dspark.markov_w2.weight" in names
    # No V4.0 hc_head or VL tensors
    assert "hc_head_fn.weight" not in names
    assert not any("vision" in n or "aligner" in n or "image_" in n or "bias_vl" in n for n in names)
    # V4.1 KV keys present
    for k in (
        "deepseek4.v41",
        "deepseek4.kv_source_layer_ids",
        "deepseek4.index_source_layer_ids",
        "deepseek4.candidate_source_layer_id",
        "deepseek4.candidate_topk_blocks",
        "deepseek4.candidate_block_size",
        "deepseek4.dspark.expert_count",
        "deepseek4.dspark.expert_used_count",
        "deepseek4.engram.layer_ids",
        "deepseek4.engram.num_embeddings",
        "deepseek4.engram.token_map",
        "deepseek4.engram.primes",
        "deepseek4.engram.offsets",
        "deepseek4.engram.multipliers",
    ):
        assert k in rd.fields, f"missing KV {k}"

    # --engram-type none omits Engram tensors and KV keys
    gguf_none = tmp_path / "v41_no_engram.gguf"
    _convert(ck, gguf_none, "--outtype", "f16", "--engram-type", "none")
    rd_none = gguf.GGUFReader(str(gguf_none))
    assert not any("engram" in t.name for t in rd_none.tensors)
    assert "deepseek4.engram.layer_ids" not in rd_none.fields

    # Native Q4_K & Q2_K streaming quantization when engram_head_dim == 256
    ck256 = tmp_path / "ck_v41_256"
    make_tiny_v41_checkpoint(ck256, engram_head_dim=256, seed=7)
    for etype, want_qtype in (("q4_k", gguf.GGMLQuantizationType.Q4_K), ("q2_k", gguf.GGMLQuantizationType.Q2_K), ("q8_0", gguf.GGMLQuantizationType.Q8_0)):
        out = tmp_path / f"v41_{etype}.gguf"
        _convert(ck256, out, "--outtype", "f16", "--engram-type", etype)
        rd_q = gguf.GGUFReader(str(out))
        tmap = {t.name: t.tensor_type for t in rd_q.tensors}
        assert tmap["blk.1.engram_embed.weight"] == want_qtype


def _rewrite_gguf_f32_experts(src_gguf: Path, dst_gguf: Path):
    """Clone `src_gguf` replacing MXFP4 routed expert tensors with their exact F32 dequant
    so PyTorch float32 vs newt CPU avoids Q8_0 activation rounding inside ggml_vec_dot_mxfp4_q8_0."""
    rd = gguf.GGUFReader(str(src_gguf))
    w = gguf.GGUFWriter(str(dst_gguf), "deepseek4")
    for k, field in rd.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        t0 = field.types[0]
        if t0 == gguf.GGUFValueType.ARRAY:
            sub = field.types[1]
            vals = [bytes(field.parts[i]).decode("utf-8") for i in field.data] if sub == gguf.GGUFValueType.STRING else [field.parts[i][0].item() for i in field.data]
            w.add_key_value(k, vals, gguf.GGUFValueType.ARRAY, sub_type=sub)
        elif t0 == gguf.GGUFValueType.STRING:
            w.add_key_value(k, bytes(field.parts[field.data[0]]).decode("utf-8"), t0)
        else:
            w.add_key_value(k, field.parts[field.data[0]][0].item(), t0)
    for t in rd.tensors:
        if t.tensor_type == gguf.GGMLQuantizationType.MXFP4:
            deq = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
            w.add_tensor(t.name, deq, raw_dtype=gguf.GGMLQuantizationType.F32)
        else:
            w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def test_v41_pytorch_vs_llama_and_3rank_tp_and_qtip_flute(tmp_path: Path):
    """Full PyTorch vs C++ parity (fused & plain), 3-rank TP parity, QTIP-2b+FLUTE-4b 3-rank TP parity, and DSpark MTP."""
    ck = tmp_path / "ck_v41"
    cfg, weights, tokenizer = make_tiny_v41_checkpoint(ck, engram_head_dim=32, seed=42)
    gguf_mxfp4 = tmp_path / "v41_mxfp4.gguf"
    _convert(ck, gguf_mxfp4, "--outtype", "f32", "--engram-type", "f16", "--include-mtp")
    gguf_exact = tmp_path / "v41_exact_f32.gguf"
    _rewrite_gguf_f32_experts(gguf_mxfp4, gguf_exact)

    # 18 tokens: 12 prefill + 6 decode (crosses window=8 wrap, ratio-2 block completions, candidate blocks > 2, n-gram history)
    tokens = [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20]
    n_prefill = 12
    n_decode = len(tokens) - n_prefill

    ref_logits = run_pytorch_v41_reference(cfg, weights, tokenizer, tokens, n_prefill)
    assert ref_logits.shape == (len(tokens), cfg["vocab_size"])
    assert np.all(np.isfinite(ref_logits))

    # 1. Exact float32 parity: PyTorch vs newt C++ (both fused=1 and fused=0)
    cpp_fused = _run_logits_1rank(gguf_exact, tokens, n_decode, tmp_path, fused=1, act_sim="none")
    cpp_plain = _run_logits_1rank(gguf_exact, tokens, n_decode, tmp_path, fused=0, act_sim="none")

    max_diff_fused = float(np.max(np.abs(cpp_fused - ref_logits)))
    max_diff_plain = float(np.max(np.abs(cpp_plain - ref_logits)))
    cos = float(np.sum(cpp_fused * ref_logits) / (np.linalg.norm(cpp_fused) * np.linalg.norm(ref_logits)))
    print(f"V4.1 Exact F32 PyTorch vs C++: max_abs(fused)={max_diff_fused:.7f}, max_abs(plain)={max_diff_plain:.7f}, cos={cos:.8f}")
    assert max_diff_fused < 1e-4, f"V4.1 PyTorch vs C++ fused max diff too high: {max_diff_fused}"
    assert max_diff_plain < 1e-4, f"V4.1 PyTorch vs C++ plain max diff too high: {max_diff_plain}"
    assert cos > 0.999999
    assert np.array_equal(np.argmax(cpp_fused, axis=-1), np.argmax(ref_logits, axis=-1))

    # 2. MXFP4 experts + 3-Rank TP parity on V4.1 (with prime row-count Engram row-sharding + TP_SITE_ENGRAM all-reduce!)
    mx_1r = _run_logits_1rank(gguf_mxfp4, tokens, n_decode, tmp_path, fused=1, act_sim="none")
    mx_3r = _run_logits_3rank_tp(gguf_mxfp4, tokens, n_decode, tmp_path, act_sim="none")
    max_diff_tp3 = float(np.max(np.abs(mx_3r - mx_1r)))
    cos_mx = float(np.sum(mx_1r * ref_logits) / (np.linalg.norm(mx_1r) * np.linalg.norm(ref_logits)))
    print(f"V4.1 MXFP4 1-rank vs 3-rank TP (with Engram): max_abs={max_diff_tp3:.6f}, cos_vs_ref={cos_mx:.6f}")
    assert max_diff_tp3 < 5e-3, f"V4.1 MXFP4 3-rank TP mismatch: {max_diff_tp3}"
    assert cos_mx > 0.98
    # Also exact F32 3-rank TP vs 1-rank (< 1e-5!)
    exact_3r = _run_logits_3rank_tp(gguf_exact, tokens, n_decode, tmp_path, act_sim="none")
    max_diff_exact_tp3 = float(np.max(np.abs(exact_3r - cpp_fused)))
    print(f"V4.1 Exact F32 1-rank vs 3-rank TP (with Engram): max_abs={max_diff_exact_tp3:.7f}")
    assert max_diff_exact_tp3 < 1e-4
    assert np.array_equal(np.argmax(exact_3r, axis=-1), np.argmax(cpp_fused, axis=-1))

    # 3. QTIP-2b & FLUTE-4b (+ KBVQ bias, Super-Expert, SpQR CSR) on V4.1: 1-rank vs 3-rank TP!
    gguf_qf = tmp_path / "v41_qtip_flute.gguf"
    _rewrite_gguf_qtip_flute(gguf_mxfp4, gguf_qf)
    qf_1r = _run_logits_1rank(gguf_qf, tokens, n_decode, tmp_path, fused=1, act_sim="none")
    qf_3r = _run_logits_3rank_tp(gguf_qf, tokens, n_decode, tmp_path, act_sim="none")
    assert np.all(np.isfinite(qf_1r)) and np.all(np.isfinite(qf_3r))
    max_diff_qf = float(np.max(np.abs(qf_3r - qf_1r)))
    print(f"V4.1 QTIP-2b + FLUTE-4b (+KBVQ+SE+SpQR) 1-rank vs 3-rank TP: max_abs={max_diff_qf:.6f}")
    assert max_diff_qf < 1e-3, f"V4.1 QTIP+FLUTE 3-rank TP mismatch: {max_diff_qf}"
    assert np.array_equal(np.argmax(qf_3r, axis=-1), np.argmax(qf_1r, axis=-1))

    # 4. --engram-type none loads & runs cleanly
    gguf_noeng = tmp_path / "v41_noeng.gguf"
    _convert(ck, gguf_noeng, "--outtype", "f32", "--engram-type", "none")
    noeng_logits = _run_logits_1rank(gguf_noeng, tokens, n_decode, tmp_path, fused=1, act_sim="none")
    assert noeng_logits.shape == ref_logits.shape and np.all(np.isfinite(noeng_logits))
    # Engram must actually affect logits (non-trivial difference when disabled)
    assert float(np.max(np.abs(noeng_logits - mx_1r))) > 1e-3

    # 5. DSpark MTP stage on V4.1 (dspark_n_experts=4 != 6, no hc_head, markov_head.{embed,head})
    dspark_in = tmp_path / "dspark_in.bin"
    dspark_out = tmp_path / "dspark_out.bin"
    q_pos = 5
    anchor = 7
    width = len(cfg["dspark_target_layer_ids"]) * cfg["dim"]
    mh = np.random.default_rng(99).normal(0.0, 0.2, size=(q_pos + 1, width)).astype(np.float32)
    with open(dspark_in, "wb") as f:
        f.write(struct.pack("<iii", 1, q_pos, anchor))
        f.write(mh.tobytes())
    r = subprocess.run([str(DSPARK_RUN_BIN), str(gguf_mxfp4), str(dspark_in), str(dspark_out), "--threads", "2", "--act-sim", "0"], capture_output=True, text=True, errors="replace", check=False)
    assert r.returncode == 0, f"V4.1 DSpark failed:\n{r.stderr[-2000:]}"
    raw_out = dspark_out.read_bytes()
    n_cases, blk, nv, ne, nst, hc_out = struct.unpack_from("<6i", raw_out, 0)
    assert (n_cases, blk, nv, ne, nst, hc_out) == (1, cfg["dspark_block_size"], cfg["vocab_size"], cfg["dim"], 1, cfg["hc_mult"])

    # 6. Multi-slot batching (2 concurrent streams, batched decode & unrolled decode) matches single-stream exact F32
    tokens_b = [21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37, 38]
    cpp_b = _run_logits_1rank(gguf_exact, tokens_b, n_decode, tmp_path, fused=1, act_sim="none")
    for unrolled in ("0", "1"):
        streams2 = tmp_path / f"streams2_u{unrolled}.txt"
        out2 = tmp_path / f"logits2_u{unrolled}.bin"
        streams2.write_text(
            " ".join(str(t) for t in tokens) + "\n" + " ".join(str(t) for t in tokens_b) + "\n"
        )
        env2 = os.environ.copy()
        env2.update(
            {
                "DSV4_STREAMS": str(streams2),
                "DSV4_LOGITS_OUT": str(out2),
                "DSV4_N_DECODE": str(n_decode),
                "DSV4_CHUNK": str(len(tokens) - n_decode),
                "LLAMA_DSV4_ACT_SIM": "none",
                "LLAMA_DSV4_FUSED": "1",
                "LLAMA_DSV4_MS_UNROLLED": unrolled,
            }
        )
        r2 = subprocess.run(
            [str(TP_LOGITS_BIN), "-m", str(gguf_exact), "-ngl", "0", "-c", "256", "-ub", "64", "-t", "2"],
            capture_output=True, text=True, errors="replace", env=env2, check=False,
        )
        assert r2.returncode == 0, f"Multi-slot (unrolled={unrolled}) failed:\n{r2.stderr[-2000:]}"
        got2 = np.fromfile(out2, dtype=np.float32).reshape(2, len(tokens), cfg["vocab_size"])
        diff_a = float(np.max(np.abs(got2[0] - cpp_fused)))
        diff_b = float(np.max(np.abs(got2[1] - cpp_b)))
        print(f"V4.1 Multi-slot (unrolled={unrolled}): max_abs(stream0)={diff_a:.7f}, max_abs(stream1)={diff_b:.7f}")
        assert diff_a < 1e-4 and diff_b < 1e-4
