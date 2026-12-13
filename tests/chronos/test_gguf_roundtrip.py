import importlib.util
import os
import pathlib
import sys

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_CC_PATH = _ROOT / "scripts" / "convert-chronos.py"
sys.path.insert(0, str(_ROOT / "gguf-py"))
from gguf import GGUFReader  # noqa: E402


def _load_cc():
    spec = importlib.util.spec_from_file_location("convert_chronos", _CC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def gguf_path(tmp_path_factory):
    from huggingface_hub import hf_hub_download

    st = hf_hub_download("amazon/chronos-2", "model.safetensors")
    cfg = hf_hub_download("amazon/chronos-2", "config.json")
    out = tmp_path_factory.mktemp("chronos") / "chronos-2.gguf"
    cc = _load_cc()
    n = cc.convert(st, cfg, str(out))
    assert n == 170
    return str(out)


def _kv(reader, key):
    assert key in reader.fields, f"missing metadata key {key}"
    return reader.fields[key].contents()


def test_tensor_count_and_names(gguf_path):
    r = GGUFReader(gguf_path)
    assert len(r.tensors) == 170
    names = {t.name for t in r.tensors}
    for expected in (
        "reg_embd.weight",
        "input_embed.hidden.weight",
        "output_embed.output.weight",
        "blk.0.time_attn.q.weight",
        "blk.11.group_attn.o.weight",
        "blk.5.ffn.wi.weight",
        "output_norm.weight",
    ):
        assert expected in names


def test_no_transpose_gives_ggml_in_out_shape(gguf_path):
    r = GGUFReader(gguf_path)
    byname = {t.name: t for t in r.tensors}
    # PyTorch hidden_layer.weight is [out=3072, in=48]; ggml ne must be [in=48, out=3072]
    assert list(byname["input_embed.hidden.weight"].shape) == [48, 3072]
    # output_layer.weight PyTorch [336, 3072] -> ggml [3072, 336]
    assert list(byname["output_embed.output.weight"].shape) == [3072, 336]
    # attention q.weight PyTorch [768, 768] -> ggml [768, 768]
    assert list(byname["blk.0.time_attn.q.weight"].shape) == [768, 768]


def test_metadata_contract(gguf_path):
    r = GGUFReader(gguf_path)
    assert _kv(r, "general.architecture") == "chronos2"
    assert int(_kv(r, "chronos.d_model")) == 768
    assert int(_kv(r, "chronos.block_count")) == 12
    assert int(_kv(r, "chronos.head_count")) == 12
    assert int(_kv(r, "chronos.d_kv")) == 64
    assert int(_kv(r, "chronos.d_ff")) == 3072
    assert int(_kv(r, "chronos.input_patch_size")) == 16
    assert int(_kv(r, "chronos.output_patch_size")) == 16
    assert int(_kv(r, "chronos.num_quantiles")) == 21
    assert int(_kv(r, "chronos.time_encoding_scale")) == 8192
    assert bool(_kv(r, "chronos.use_arcsinh")) is True
    assert abs(float(_kv(r, "chronos.instance_norm_eps")) - 1e-5) < 1e-12
    assert abs(float(_kv(r, "chronos.layer_norm_epsilon")) - 1e-6) < 1e-12
    q = _kv(r, "chronos.quantiles")
    assert len(q) == 21
    assert abs(float(q[0]) - 0.01) < 1e-9 and abs(float(q[10]) - 0.5) < 1e-9
