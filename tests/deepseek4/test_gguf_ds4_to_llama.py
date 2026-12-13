"""gguf_ds4_to_llama.py on tiny synthetic GGUFs in the antirez ds4 layout (no big files needed).
Run: python -I -m pytest tests/deepseek4/test_gguf_ds4_to_llama.py"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import gguf  # noqa: E402
from gguf import GGUFValueType as VT  # noqa: E402

import gguf_ds4_to_llama as conv  # noqa: E402

P = "deepseek4."
SCRIPT = HERE / "gguf_ds4_to_llama.py"
RATIOS = [0, 0, 4, 128, 4, 128, 0]   # 6 layers + the nextn entry


def make_ds4(path: Path, swiglu=(10.0,) * 6, pre="joyai-llm", with_q8=True):
    rng = np.random.default_rng(1)
    w = gguf.GGUFWriter(str(path), "deepseek4")
    w.add_key_value("general.license", "mit", VT.STRING)
    w.add_key_value(P + "block_count", 6, VT.UINT32)
    w.add_key_value(P + "expert_gating_func", 4, VT.UINT32)
    w.add_key_value(P + "hyper_connection.count", 4, VT.UINT32)
    w.add_key_value(P + "hyper_connection.sinkhorn_iterations", 20, VT.UINT32)
    w.add_key_value(P + "hyper_connection.epsilon", 1e-6, VT.FLOAT32)
    w.add_key_value(P + "attention.sliding_window", 128, VT.UINT32)
    w.add_key_value(P + "attention.output_group_count", 8, VT.UINT32)
    w.add_key_value(P + "attention.output_lora_rank", 1024, VT.UINT32)
    w.add_key_value(P + "attention.q_lora_rank", 1024, VT.UINT32)
    w.add_key_value(P + "hash_layer_count", 2, VT.UINT32)
    w.add_key_value(P + "expert_weights_scale", 1.5, VT.FLOAT32)
    w.add_key_value(P + "attention.compress_rope_freq_base", 160000.0, VT.FLOAT32)
    w.add_key_value(P + "attention.indexer.head_count", 64, VT.UINT32)
    w.add_key_value(P + "attention.indexer.key_length", 128, VT.UINT32)
    w.add_key_value(P + "attention.indexer.top_k", 512, VT.UINT32)
    w.add_key_value(P + "attention.compress_ratios", RATIOS, VT.ARRAY, VT.INT32)
    w.add_key_value(P + "swiglu_clamp_exp", list(swiglu), VT.ARRAY, VT.FLOAT32)
    w.add_key_value(P + "expert_count", 4, VT.UINT32)
    w.add_key_value("tokenizer.ggml.model", "gpt2", VT.STRING)
    w.add_key_value("tokenizer.ggml.pre", pre, VT.STRING)
    w.add_key_value("tokenizer.chat_template", "DS4 TEMPLATE", VT.STRING)
    f16 = lambda *s: rng.standard_normal(s).astype(np.float16)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)
    w.add_tensor("token_embd.weight", f16(8, 64))
    w.add_tensor("output_hc_fn.weight", f16(4, 64))
    w.add_tensor("output_hc_base.weight", f32(4))
    w.add_tensor("output_hc_scale.weight", f32(1))
    w.add_tensor("output_norm.weight", f32(64))
    for b in range(6):
        w.add_tensor(f"blk.{b}.attn_norm.weight", f32(64))
        w.add_tensor(f"blk.{b}.attn_sinks.weight", f32(4))
        w.add_tensor(f"blk.{b}.attn_kv_a_norm.weight", f32(16))
        w.add_tensor(f"blk.{b}.hc_attn_fn.weight", f16(24, 64))
        w.add_tensor(f"blk.{b}.hc_attn_base.weight", f32(24))
        w.add_tensor(f"blk.{b}.attn_output_a.weight", f32(8, 32))
        w.add_tensor(f"blk.{b}.attn_output_b.weight", f32(8, 32))
        if RATIOS[b]:
            w.add_tensor(f"blk.{b}.attn_compressor_ape.weight", f16(RATIOS[b], 32))
            w.add_tensor(f"blk.{b}.attn_compressor_kv.weight", f16(32, 64))
            w.add_tensor(f"blk.{b}.attn_compressor_gate.weight", f16(32, 64))
            w.add_tensor(f"blk.{b}.attn_compressor_norm.weight", f32(16))
        if RATIOS[b] == 4:
            w.add_tensor(f"blk.{b}.indexer.attn_q_b.weight", f16(16, 64))
            w.add_tensor(f"blk.{b}.indexer.proj.weight", f16(8, 64))
            w.add_tensor(f"blk.{b}.indexer_compressor_ape.weight", f16(4, 16))
            w.add_tensor(f"blk.{b}.indexer_compressor_kv.weight", f16(16, 64))
            w.add_tensor(f"blk.{b}.indexer_compressor_gate.weight", f16(16, 64))
            w.add_tensor(f"blk.{b}.indexer_compressor_norm.weight", f32(8))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()


def read(path):
    rd = gguf.GGUFReader(str(path))
    return rd, {t.name: t for t in rd.tensors}


@pytest.fixture()
def pair(tmp_path):
    src, dst = tmp_path / "ds4.gguf", tmp_path / "sal.gguf"
    make_ds4(src)
    st = conv.convert(src, dst)
    return src, dst, st


def test_keys_renamed(pair):
    src, dst, _ = pair
    rd, _t = read(dst)
    f = lambda k: rd.fields[P + k].contents()
    assert f("hc_mult") == 4 and f("hc_sinkhorn_iters") == 20 and f("sliding_window") == 128 and f("o_groups") == 8
    assert f("o_lora_rank") == 1024 and f("q_lora_rank") == 1024 and f("n_hash_layers") == 2 and f("route_scale") == 1.5
    assert f("compress_rope_theta") == 160000.0 and f("indexer.n_head") == 64 and f("indexer.head_dim") == 128 and f("indexer.top_k") == 512
    assert f("swiglu_limit") == 10.0 and list(f("compress_ratios")) == RATIOS
    assert rd.fields["tokenizer.ggml.pre"].contents() == "deepseek-v3"
    assert rd.fields["general.architecture"].contents() == "deepseek4"
    for old in ("hyper_connection.count", "attention.q_lora_rank", "hash_layer_count", "swiglu_clamp_exp"):
        assert P + old not in rd.fields


def test_tensor_renames_and_bytes(pair):
    src, dst, st = pair
    _, a = read(src)
    _, b = read(dst)
    assert len(a) == len(b) == st["tensors"]
    for old, new in [("blk.2.attn_output_a.weight", "blk.2.attn_o_a.weight"), ("blk.0.attn_sinks.weight", "blk.0.attn_sink.weight"),
                     ("blk.2.attn_compressor_kv.weight", "blk.2.compressor.wkv.weight"), ("blk.2.attn_compressor_gate.weight", "blk.2.compressor.wgate.weight"),
                     ("blk.2.indexer.attn_q_b.weight", "blk.2.indexer.wq_b.weight"), ("blk.2.indexer.proj.weight", "blk.2.indexer.weights_proj.weight"),
                     ("blk.2.indexer_compressor_norm.weight", "blk.2.indexer.norm.weight"), ("output_hc_fn.weight", "hc_head_fn.weight"),
                     ("blk.1.attn_kv_a_norm.weight", "blk.1.attn_kv_norm.weight")]:
        assert old in a and new in b and old not in b
        assert tuple(a[old].shape) == tuple(b[new].shape)
    # byte-identical (type unchanged) tensors
    for old, new in [("blk.2.attn_compressor_kv.weight", "blk.2.compressor.wkv.weight"), ("token_embd.weight", "token_embd.weight"),
                     ("blk.2.indexer.attn_q_b.weight", "blk.2.indexer.wq_b.weight"), ("blk.0.attn_norm.weight", "blk.0.attn_norm.weight")]:
        assert a[old].tensor_type == b[new].tensor_type
        assert bytes(np.asarray(a[old].data).tobytes()) == bytes(np.asarray(b[new].data).tobytes())


def test_widened_tensors_are_exact(pair):
    src, dst, st = pair
    _, a = read(src)
    _, b = read(dst)
    pairs = [("blk.0.hc_attn_fn.weight", "blk.0.hc_attn_fn.weight"), ("output_hc_fn.weight", "hc_head_fn.weight"),
             ("blk.2.attn_compressor_ape.weight", "blk.2.compressor.ape.weight"), ("blk.2.indexer.proj.weight", "blk.2.indexer.weights_proj.weight"),
             ("blk.2.indexer_compressor_ape.weight", "blk.2.indexer.ape.weight")]
    for old, new in pairs:
        assert a[old].tensor_type == gguf.GGMLQuantizationType.F16 and b[new].tensor_type == gguf.GGMLQuantizationType.F32
        assert np.array_equal(np.asarray(a[old].data).astype(np.float32), np.asarray(b[new].data))
    assert st["widened"] > 0


def test_keep_f16(tmp_path):
    src, dst = tmp_path / "s.gguf", tmp_path / "d.gguf"
    make_ds4(src)
    st = conv.convert(src, dst, keep_f16=True)
    _, b = read(dst)
    assert st["widened"] == 0 and b["blk.0.hc_attn_fn.weight"].tensor_type == gguf.GGMLQuantizationType.F16


def test_chat_template_from(tmp_path):
    src, dst, other = tmp_path / "s.gguf", tmp_path / "d.gguf", tmp_path / "o.gguf"
    make_ds4(src)
    w = gguf.GGUFWriter(str(other), "deepseek4")
    w.add_key_value("tokenizer.chat_template", "LIVE TEMPLATE", VT.STRING)
    w.add_tensor("x", np.zeros(4, np.float32))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(progress=False); w.close()
    conv.convert(src, dst, template_from=other)
    rd, _ = read(dst)
    assert rd.fields["tokenizer.chat_template"].contents() == "LIVE TEMPLATE"


def test_nonuniform_swiglu_is_an_error(tmp_path):
    src = tmp_path / "s.gguf"
    make_ds4(src, swiglu=(10.0, 10.0, 7.0, 10.0, 10.0, 10.0))
    with pytest.raises(ValueError, match="swiglu_clamp_exp"):
        conv.convert(src, tmp_path / "d.gguf")


def test_already_llama_layout_refused(pair, tmp_path):
    _, dst, _ = pair
    with pytest.raises(ValueError, match="already carries"):
        conv.convert(dst, tmp_path / "again.gguf")


def test_layers_subset(tmp_path):
    src, dst = tmp_path / "s.gguf", tmp_path / "d.gguf"
    make_ds4(src)
    conv.convert(src, dst, layers="1-2,4")
    rd, t = read(dst)
    assert rd.fields[P + "block_count"].contents() == 3
    assert list(rd.fields[P + "compress_ratios"].contents()) == [0, 4, 4, 0]
    assert list(rd.fields[P + "original_layer_ids"].contents()) == [1, 2, 4]
    assert rd.fields[P + "n_hash_layers"].contents() == 1
    assert "blk.1.compressor.wkv.weight" in t and "blk.3.attn_norm.weight" not in t and "output_norm.weight" in t


def test_cli_refuses_overwrite(pair):
    src, dst, _ = pair
    r = subprocess.run([sys.executable, str(SCRIPT), str(src), str(dst)], capture_output=True, text=True)
    assert r.returncode == 2 and "exists" in r.stderr
