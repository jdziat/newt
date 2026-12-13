import importlib.util
import pathlib

_CC_PATH = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "convert-chronos.py"


def _load_cc():
    spec = importlib.util.spec_from_file_location("convert_chronos", _CC_PATH)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_all_170_names_map_uniquely():
    cc = _load_cc()
    src = cc.expected_source_names()
    assert len(src) == 170
    dst = [cc.map_tensor_name(s) for s in src]
    assert len(set(dst)) == 170  # bijective, no collisions


def test_specific_mappings():
    cc = _load_cc()
    assert cc.map_tensor_name("shared.weight") == "reg_embd.weight"
    assert cc.map_tensor_name("encoder.final_layer_norm.weight") == "output_norm.weight"
    assert cc.map_tensor_name("encoder.block.0.layer.0.layer_norm.weight") == "blk.0.time_attn.norm.weight"
    assert cc.map_tensor_name("encoder.block.0.layer.0.self_attention.q.weight") == "blk.0.time_attn.q.weight"
    assert cc.map_tensor_name("encoder.block.11.layer.1.self_attention.o.weight") == "blk.11.group_attn.o.weight"
    assert cc.map_tensor_name("encoder.block.5.layer.2.mlp.wi.weight") == "blk.5.ffn.wi.weight"
    assert cc.map_tensor_name("input_patch_embedding.hidden_layer.bias") == "input_embed.hidden.bias"
    assert cc.map_tensor_name("output_patch_embedding.residual_layer.weight") == "output_embed.residual.weight"


def test_unknown_name_raises():
    cc = _load_cc()
    import pytest
    with pytest.raises(KeyError):
        cc.map_tensor_name("encoder.block.0.layer.0.bogus.weight")
