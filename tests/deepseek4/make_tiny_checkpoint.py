"""Synthetic DeepSeek-V4-Flash-style checkpoint with the real HF tensor names.

3 main layers (ratio 0 hash / ratio 4 hash + indexer / ratio 128 with gate.bias), 8 experts per layer, 3 mtp stages,
experts FP4 (packed e2m1 in int8 + ue8m0 scales), attention FP8 e4m3 with 128x128 block scales, everything else bf16 / f32.
Safetensors files are written by hand (header + raw bytes) so the F8_E8M0 dtype works without torch support for it.

Usage: make_tiny_checkpoint.py OUT_DIR [--big]   (--big: larger shards for the memory-bound test)
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch

N_LAYERS = 3
N_MTP = 3
RATIOS = [0, 4, 128]  # per main layer
HASH_LAYERS = 2        # layers 0,1 carry tid2eid, layer 2 carries gate.bias
FP8_EXP = (-3, 3)      # same for the fp8 block scales
FP4_EXP = (-4, 2)      # expert block scales are 2**randint(lo, hi); make_tiny_gguf.py narrows it so expert pre-activations are O(1), not O(30)


def make_config(hidden=256, vocab=512, n_experts=8, moe_inter=64):
    return {
        "architectures": ["DeepseekV4ForCausalLM"],
        "model_type": "deepseek_v4",
        "expert_dtype": "fp4",
        "hc_eps": 1e-06, "hc_mult": 4, "hc_sinkhorn_iters": 20,
        "head_dim": 64, "hidden_size": hidden,
        "index_head_dim": 32, "index_n_heads": 4, "index_topk": 8,
        "max_position_embeddings": 4096,
        "moe_intermediate_size": moe_inter,
        "n_routed_experts": n_experts, "n_shared_experts": 1, "norm_topk_prob": True,
        "num_attention_heads": 4, "num_experts_per_tok": 2, "num_hidden_layers": N_LAYERS,
        "num_hash_layers": HASH_LAYERS, "num_key_value_heads": 1, "num_nextn_predict_layers": 1,
        "o_groups": 2, "o_lora_rank": 64, "q_lora_rank": 192, "qk_rope_head_dim": 16,
        "quantization_config": {"activation_scheme": "dynamic", "fmt": "e4m3", "quant_method": "fp8",
                                "scale_fmt": "ue8m0", "weight_block_size": [128, 128]},
        "rms_norm_eps": 1e-06,
        "rope_scaling": {"beta_fast": 32, "beta_slow": 1, "factor": 16, "original_max_position_embeddings": 256, "type": "yarn"},
        "rope_theta": 10000, "routed_scaling_factor": 1.5, "scoring_func": "sqrtsoftplus",
        "sliding_window": 16, "swiglu_limit": 10.0, "tie_word_embeddings": False,
        "topk_method": "noaux_tc", "torch_dtype": "bfloat16", "vocab_size": vocab,
        "compress_rope_theta": 160000,
        "compress_ratios": RATIOS + [0] * N_MTP,
        "dspark_block_size": 5, "dspark_noise_token_id": vocab - 1,
        "dspark_target_layer_ids": [0, 1, 2], "dspark_markov_rank": 32,
    }


def dspark_extra_shapes(dim, n_target, rank, vocab):
    """Torch (HF) shapes of the DSpark extras relative to the model dims, checked against the REAL checkpoint headers (data/mtp_headers.json: main_proj
    [4096, 12288] = 3 target layers x 4096, confidence head [1, 4352] = 4096 + markov rank 256, Markov matrices [129280, 256] each).
    main_proj / main_norm live in stage 0, the rest in the last stage."""
    return {
        "main_proj.weight": (dim, n_target * dim),
        "main_norm.weight": (dim,),
        "norm.weight": (dim,),
        "hc_head_fn": (4, 4 * dim),
        "hc_head_base": (4,),
        "hc_head_scale": (1,),
        "markov_head.markov_w1.weight": (vocab, rank),
        "markov_head.markov_w2.weight": (vocab, rank),
        "confidence_head.proj.weight": (1, dim + rank),
    }


class Shard:
    """One safetensors file under construction. Tensors are (dtype_str, shape, raw bytes)."""

    def __init__(self, name):
        self.name = name
        self.tensors: dict[str, tuple[str, list[int], bytes]] = {}

    def add(self, key, dtype, shape, raw):
        assert key not in self.tensors, key
        self.tensors[key] = (dtype, list(shape), raw)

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
        return off


class Gen:
    def __init__(self, seed=0):
        self.g = torch.Generator().manual_seed(seed)

    def randn(self, *shape, std=0.05):
        return torch.randn(*shape, generator=self.g) * std

    def bf16(self, shard, key, *shape, std=0.05):
        t = self.randn(*shape, std=std).to(torch.bfloat16)
        shard.add(key, "BF16", shape, t.view(torch.int16).numpy().tobytes())

    def f32(self, shard, key, *shape, std=0.05, offset=0.0):
        shard.add(key, "F32", shape, (self.randn(*shape, std=std) + offset).numpy().astype(np.float32).tobytes())

    def i32(self, shard, key, shape, hi):
        a = torch.randint(0, hi, tuple(shape), generator=self.g, dtype=torch.int32).numpy()
        shard.add(key, "I32", shape, a.tobytes())

    def fp8(self, w_shard, s_shard, key, out, inn, scale_dtype="F8_E8M0"):
        """FP8 e4m3 weight [out,in] plus 128x128 block scales (ue8m0 by default, F32 optional)."""
        sh = (-(-out // 128), -(-inn // 128))
        exp = torch.randint(FP8_EXP[0], FP8_EXP[1], sh, generator=self.g)   # block scale = 2**exp
        w = (self.randn(out, inn, std=1.0) * 0.5).clamp(-400, 400).to(torch.float8_e4m3fn)
        w_shard.add(key + ".weight", "F8_E4M3", (out, inn), w.view(torch.uint8).numpy().tobytes())
        if scale_dtype == "F8_E8M0":
            s_shard.add(key + ".scale", "F8_E8M0", sh, (exp + 127).to(torch.uint8).numpy().tobytes())
        else:
            s_shard.add(key + ".scale", "F32", sh, (2.0 ** exp.float()).numpy().astype(np.float32).tobytes())

    def fp4(self, w_shard, s_shard, key, out, inn):
        """FP4 expert weight [out,in]: int8 [out,in/2], low nibble first; ue8m0 scales [out,in/32]."""
        nib = torch.randint(0, 16, (out, inn), generator=self.g, dtype=torch.uint8)
        packed = nib[:, 0::2] | (nib[:, 1::2] << 4)
        exp = torch.randint(FP4_EXP[0], FP4_EXP[1], (out, inn // 32), generator=self.g)
        w_shard.add(key + ".weight", "I8", (out, inn // 2), packed.numpy().tobytes())
        s_shard.add(key + ".scale", "F8_E8M0", (out, inn // 32), (exp + 127).to(torch.uint8).numpy().tobytes())


def build_block(gen, wsh, ssh, p, ratio, hidden, cfg, gate_kind, n_experts):
    """p = 'layers.N.' or 'mtp.K.'. wsh holds weights/norms, ssh holds the `.scale` siblings (a different shard on purpose)."""
    nh, hd, ql = cfg["num_attention_heads"], cfg["head_dim"], cfg["q_lora_rank"]
    og, olr, mi, hc = cfg["o_groups"], cfg["o_lora_rank"], cfg["moe_intermediate_size"], cfg["hc_mult"]
    gen.bf16(wsh, p + "attn_norm.weight", hidden, std=0.5)
    gen.bf16(wsh, p + "ffn_norm.weight", hidden, std=0.5)
    for s in ("attn", "ffn"):
        gen.f32(wsh, p + f"hc_{s}_fn", (2 + hc) * hc, hc * hidden)
        gen.f32(wsh, p + f"hc_{s}_base", (2 + hc) * hc)
        gen.f32(wsh, p + f"hc_{s}_scale", 3)
    gen.f32(wsh, p + "attn.attn_sink", nh)
    gen.bf16(wsh, p + "attn.q_norm.weight", ql, std=0.5)
    gen.bf16(wsh, p + "attn.kv_norm.weight", hd, std=0.5)
    gen.fp8(wsh, ssh, p + "attn.wq_a", ql, hidden)
    gen.fp8(wsh, ssh, p + "attn.wq_b", nh * hd, ql)
    gen.fp8(wsh, ssh, p + "attn.wkv", hd, hidden)
    gen.fp8(wsh, ssh, p + "attn.wo_a", og * olr, nh * hd // og)
    gen.fp8(wsh, ssh, p + "attn.wo_b", hidden, og * olr)
    if ratio:
        coff = 2 if ratio == 4 else 1
        gen.f32(wsh, p + "attn.compressor.ape", ratio, coff * hd)
        gen.bf16(wsh, p + "attn.compressor.norm.weight", hd, std=0.5)
        gen.bf16(wsh, p + "attn.compressor.wgate.weight", coff * hd, hidden)
        gen.bf16(wsh, p + "attn.compressor.wkv.weight", coff * hd, hidden)
    if ratio == 4:
        ihd, inh = cfg["index_head_dim"], cfg["index_n_heads"]
        gen.f32(wsh, p + "attn.indexer.compressor.ape", 4, 2 * ihd)
        gen.bf16(wsh, p + "attn.indexer.compressor.norm.weight", ihd, std=0.5)
        gen.bf16(wsh, p + "attn.indexer.compressor.wgate.weight", 2 * ihd, hidden)
        gen.bf16(wsh, p + "attn.indexer.compressor.wkv.weight", 2 * ihd, hidden)
        gen.bf16(wsh, p + "attn.indexer.weights_proj.weight", inh, hidden)
        gen.fp8(wsh, ssh, p + "attn.indexer.wq_b", inh * ihd, ql)
    gen.bf16(wsh, p + "ffn.gate.weight", n_experts, hidden)
    if gate_kind == "hash":
        gen.i32(wsh, p + "ffn.gate.tid2eid", (cfg["vocab_size"], cfg["num_experts_per_tok"]), n_experts)
    else:
        gen.f32(wsh, p + "ffn.gate.bias", n_experts)
    gen.fp8(wsh, ssh, p + "ffn.shared_experts.w1", mi, hidden, scale_dtype="F32")
    gen.fp8(wsh, ssh, p + "ffn.shared_experts.w3", mi, hidden, scale_dtype="F32")
    gen.fp8(wsh, ssh, p + "ffn.shared_experts.w2", hidden, mi, scale_dtype="F32")
    for e in range(n_experts):
        gen.fp4(wsh, ssh, p + f"ffn.experts.{e}.w1", mi, hidden)
        gen.fp4(wsh, ssh, p + f"ffn.experts.{e}.w3", mi, hidden)
        gen.fp4(wsh, ssh, p + f"ffn.experts.{e}.w2", hidden, mi)


# the V4 pre-tokenizer spec, copied from the real tokenizer.json (the converter checks it equals this)
V4_PRE_TOKENIZER = {"type": "Sequence", "pretokenizers": [
    {"type": "Split", "pattern": {"Regex": "\\p{N}{1,3}"}, "behavior": "Isolated", "invert": False},
    {"type": "Split", "pattern": {"Regex": "[\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+"}, "behavior": "Isolated", "invert": False},
    {"type": "Split", "pattern": {"Regex": "[!\"#$%&'()*+,\\-./:;<=>?@\\[\\\\\\]^_`{|}~][A-Za-z]+|[^\r\n\\p{L}\\p{P}\\p{S}]?[\\p{L}\\p{M}]+| ?[\\p{P}\\p{S}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+"}, "behavior": "Isolated", "invert": False},
    {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
TINY_SPECIALS = ["<\uff5cbegin\u2581of\u2581sentence\uff5c>", "<\uff5cend\u2581of\u2581sentence\uff5c>", "<\uff5c\u2581pad\u2581\uff5c>",
                 "<\uff5cUser\uff5c>", "<\uff5cAssistant\uff5c>", "<think>", "</think>"]


def write_tiny_tokenizer(out_dir, vocab):
    """A real byte-level BPE tokenizer.json (trained with HF `tokenizers`) over {space, newline, a-z} with the V4 pre-tokenizer, the V4
    special-token names at ids 0..6 and at most `vocab` ids; tokenizer_config.json like the real one (no chat_template)."""
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    corpus = ["the quick brown fox jumps over the lazy dog", "hello world", "a little tiny model", "see the dog run", "no one knows the way"] * 4
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(V4_PRE_TOKENIZER["pretokenizers"][2]["pattern"]["Regex"]), "isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    alphabet = sorted(set(pre_tokenizers.ByteLevel.alphabet()) & set("\u0120\u010a" + "abcdefghijklmnopqrstuvwxyz"))
    trainer = trainers.BpeTrainer(vocab_size=vocab - 1, special_tokens=TINY_SPECIALS, initial_alphabet=alphabet, limit_alphabet=len(alphabet), show_progress=False)
    tok.train_from_iterator(corpus, trainer)
    spec = json.loads(tok.to_str())
    spec["pre_tokenizer"] = V4_PRE_TOKENIZER
    spec["post_processor"] = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": False, "use_regex": True}
    spec["decoder"] = {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True}
    m = spec["model"]
    m["merges"] = [" ".join(x) if isinstance(x, list) else x for x in m["merges"]]
    assert len(m["vocab"]) <= vocab
    (out_dir / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    bos, eos = TINY_SPECIALS[0], TINY_SPECIALS[1]
    tc = {"add_bos_token": False, "add_eos_token": False, "bos_token": bos, "eos_token": eos, "pad_token": eos, "unk_token": None,
          "legacy": True, "tokenizer_class": "PreTrainedTokenizerFast"}
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tc, ensure_ascii=False), encoding="utf-8")


def make_checkpoint(out_dir, hidden=256, vocab=512, n_experts=8, moe_inter=64, seed=0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = make_config(hidden, vocab, n_experts, moe_inter)
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=1))
    write_tiny_tokenizer(out_dir, vocab)
    gen = Gen(seed)
    shards: list[Shard] = []

    top = Shard("model-00001.safetensors")
    gen.bf16(top, "embed.weight", vocab, hidden)
    gen.bf16(top, "head.weight", vocab, hidden)
    gen.bf16(top, "norm.weight", hidden, std=0.5)
    gen.f32(top, "hc_head_base", cfg["hc_mult"])
    gen.f32(top, "hc_head_fn", cfg["hc_mult"], cfg["hc_mult"] * hidden)
    gen.f32(top, "hc_head_scale", 1)
    shards.append(top)

    # one weights shard per block; its scales live in the NEXT shard file (cross-shard pairing)
    scale_shard = Shard("model-scales.safetensors")
    for il in range(N_LAYERS):
        w = Shard(f"model-{il + 2:05d}.safetensors")
        build_block(gen, w, scale_shard, f"layers.{il}.", RATIOS[il], hidden, cfg,
                    "hash" if il < HASH_LAYERS else "bias", n_experts)
        shards.append(w)
    for k in range(N_MTP):
        w = Shard(f"model-{N_LAYERS + 2 + k:05d}.safetensors")
        p = f"mtp.{k}."
        build_block(gen, w, scale_shard, p, 0, hidden, cfg, "bias", n_experts)
        if k == 0:
            gen.fp8(w, scale_shard, p + "main_proj", hidden, len(cfg["dspark_target_layer_ids"]) * hidden)
            gen.bf16(w, p + "main_norm.weight", hidden, std=0.5)
        if k == 2:
            gen.bf16(w, p + "norm.weight", hidden, std=0.5)
            gen.f32(w, p + "hc_head_base", cfg["hc_mult"])
            gen.f32(w, p + "hc_head_fn", cfg["hc_mult"], cfg["hc_mult"] * hidden)
            gen.f32(w, p + "hc_head_scale", 1)
            # std 0.5, not the 0.05 of the rest: the Markov bias must be able to change the drafted ids of the tiny model (logit spreads of ~0.1), or the tests could not see it
            gen.bf16(w, p + "markov_head.markov_w1.weight", vocab, cfg["dspark_markov_rank"], std=0.5)
            gen.bf16(w, p + "markov_head.markov_w2.weight", vocab, cfg["dspark_markov_rank"], std=0.5)
            gen.bf16(w, p + "confidence_head.proj.weight", 1, hidden + cfg["dspark_markov_rank"])
        shards.append(w)
    shards.append(scale_shard)

    weight_map, total = {}, 0
    for s in shards:
        total += s.write(out_dir)
        for k in s.tensors:
            weight_map[k] = s.name
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=1))
    return cfg, weight_map


def make_big_checkpoint(out_dir, seed=1):
    """Shards of tens of MB so a converter that holds the whole model in memory is distinguishable from a streaming one."""
    return make_checkpoint(out_dir, hidden=1024, vocab=4096, n_experts=24, moe_inter=512, seed=seed)


if __name__ == "__main__":
    big = "--big" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    (make_big_checkpoint if big else make_checkpoint)(args[0])
