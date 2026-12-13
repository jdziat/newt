"""GLM-5.3-Flash (glm5_next -> glm-dsa) converter tests.

The authoritative GGUF side is src/llama-arch.cpp (Task 1): the tensor-name table
and the KV keys the hparam loader REQUIRES are parsed out of that file, so drift between the
converter and the loader is caught here.
"""
import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[2]
FIXTURES = Path(__file__).parent / "fixtures"
ARCH_CPP = ROOT / "src" / "llama-arch.cpp"
WEIGHTS4 = FIXTURES / "weights4.safetensors"

sys.path.insert(0, str(ROOT / "gguf-py"))
import gguf  # noqa: E402


def _load_converter():
    sys.path.insert(1, str(ROOT))
    spec = importlib.util.spec_from_file_location("convert_hf_to_gguf", ROOT / "convert_hf_to_gguf.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["convert_hf_to_gguf"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def conv():
    return _load_converter()


# ---------------------------------------------------------------------------
# Task 1 tables, parsed from llama-arch.cpp
# ---------------------------------------------------------------------------

def _arch_src() -> str:
    return ARCH_CPP.read_text()


def glm_dsa_tensor_names() -> set[str]:
    """blk.%d.* / global names of every tensor in the glm-dsa tensor list."""
    src = _arch_src()
    names = dict(re.findall(r'\{\s*(LLM_TENSOR_\w+),\s*"([^"]+)"\s*\}', src))
    start = src.index("case LLM_ARCH_GLM_DSA:\n            return {")
    block = src[start:src.index("};", start)]
    enums = re.findall(r"^\s*(LLM_TENSOR_\w+),", block, re.M)
    assert len(enums) > 40
    return {names[e] for e in enums}


def glm_dsa_required_keys() -> dict[str, str]:
    """full KV key name -> 'u32' | 'f32' for each REQUIRED key of llm_glm_dsa_hparams_from_gguf."""
    src = _arch_src()
    kvnames = dict(re.findall(r'\{\s*(LLM_KV_\w+),\s*"([^"]+)"\s*\}', src))
    start = src.index("bool llm_glm_dsa_hparams_from_gguf")
    body = src[start:src.index("hp.layer_types.assign", start)]
    out = {}
    for kind, key, rest in re.findall(r"get_(u32|f32)\((LLM_KV_\w+),([^)]*)\)", body):
        if kind == "u32" and "false" in rest:
            continue  # optional
        out[kvnames[key].replace("%s", "glm-dsa")] = kind
    return out


def _stripped(name: str) -> str:
    for suf in (".weight", ".bias"):
        if name.endswith(suf):
            return name[: -len(suf)]
    return name


def _table_name_to_regex(tmpl: str) -> str:
    return "^" + re.escape(tmpl).replace("%d", r"\d+") + "$"


# ---------------------------------------------------------------------------
# helpers to build a converter instance without real weights
# ---------------------------------------------------------------------------

def official_config(n_layers=45, n_experts=288) -> dict:
    cfg = json.loads((FIXTURES / "official_config_text.json").read_text())
    t = cfg["text_config"]
    t["num_hidden_layers"] = n_layers
    t["n_routed_experts"] = n_experts
    for k in ("layer_types", "mlp_layer_types", "indexer_types"):
        t[k] = t[k][:n_layers]
    lac = t["linear_attn_config"]
    lac["kda_layers"] = [i for i in lac["kda_layers"] if i < n_layers]
    lac["full_attn_layers"] = [i for i in lac["full_attn_layers"] if i < n_layers]
    return cfg


def make_model(conv, tmp_path, cfg, weights_link: Path | None = None):
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    if weights_link is not None:
        (tmp_path / "model.safetensors").symlink_to(weights_link)
    else:
        save_file({"model.language_model.norm.weight": torch.zeros(4)}, str(tmp_path / "model.safetensors"))
    cls = conv.ModelBase.from_model_architecture("Glm5NextForConditionalGeneration")
    return cls(tmp_path, gguf.LlamaFileType.MOSTLY_F16, tmp_path / "out.gguf", eager=True)


def dummy(shape):
    """real rank, real shape when small (conv reshape needs it), 1-sized otherwise"""
    n = 1
    for s in shape:
        n *= s
    return torch.zeros(*(shape if n <= 100_000 else [1] * len(shape)))


def released_names() -> list[str]:
    return json.loads((FIXTURES / "released_names_layers_0_3.json").read_text())["names"]


def weights4_shapes() -> dict[str, list[int]]:
    return {k: v["shape"] for k, v in json.loads((FIXTURES / "weights4.names.json").read_text()).items()}


EXPERT_RE = re.compile(r"\.mlp\.experts\.(\d+)\.")


def convert_names(model, names, shapes):
    """run modify_tensors over names (experts of layer 3 expanded to all 16); returns {hf_name: [(gguf_name, tensor)]}"""
    out = {}
    for n in names:
        if n.endswith(".weight_scale_inv") or EXPERT_RE.search(n):
            continue
        bid = next((int(p) for p in n.split(".") if p.isdecimal()), None)
        out[n] = list(model.modify_tensors(dummy(shapes[n]), n, bid))
    for e in range(16):
        for p in ("gate_proj", "up_proj", "down_proj"):
            n = f"model.language_model.layers.3.mlp.experts.{e}.{p}.weight"
            out[n] = list(model.modify_tensors(dummy(shapes[n]), n, 3))
    return out


# ---------------------------------------------------------------------------
# (1) name mapping
# ---------------------------------------------------------------------------

def test_every_released_name_maps_into_the_task1_table(conv, tmp_path):
    table = glm_dsa_tensor_names()
    pats = [re.compile(_table_name_to_regex(t)) for t in table]
    model = make_model(conv, tmp_path, official_config(4, 16))
    got = convert_names(model, released_names() + [n for n in weights4_shapes() if EXPERT_RE.search(n)],
                        weights4_shapes())
    emitted = {}
    for hf, outs in got.items():
        for gname, _ in outs:
            emitted.setdefault(gname, hf)
            assert any(p.match(_stripped(gname)) for p in pats), f"{hf} -> {gname} not in Task 1 table"
    # experts are stacked: 3 stacked tensors come out once, in the last expert's call
    for t in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        assert f"blk.3.{t}.weight" in emitted
    # per-expert names must not leak through
    assert not any("experts." in g and "_exps" not in g for g in emitted)


def test_layer_type_branches(conv, tmp_path):
    model = make_model(conv, tmp_path, official_config(4, 16))
    got = convert_names(model, released_names(), weights4_shapes())
    emitted = {g for outs in got.values() for g, _ in outs}
    # KDA layers 0-2 use the kimi-linear ssm_* names
    for il in (0, 1, 2):
        for t in ("ssm_conv1d_q", "ssm_conv1d_k", "ssm_conv1d_v", "ssm_f_a", "ssm_f_b", "ssm_beta",
                  "ssm_g_a", "ssm_g_b", "ssm_norm", "ssm_a", "ssm_dt", "attn_q", "attn_k", "attn_v",
                  "attn_output", "ffn_gate", "ffn_up", "ffn_down", "hc_attn_fn", "hc_ffn_scale"):
            assert any(_stripped(g) == f"blk.{il}.{t}" for g in emitted), (il, t)
        assert not any(g.startswith(f"blk.{il}.indexer") or f"blk.{il}.attn_q_a" in g for g in emitted)
    # DSA layer 3: MLA + indexer + MoE
    for t in ("attn_q_a", "attn_q_a_norm", "attn_q_b", "attn_kv_a_mqa", "attn_kv_a_norm", "attn_kv_b",
              "attn_output", "indexer.attn_q_b", "indexer.attn_k", "indexer.k_norm", "indexer.proj",
              "indexer.kpool_ape", "indexer.kpool_gate", "ffn_gate_inp", "exp_probs_b", "ffn_gate_shexp",
              "ffn_up_shexp", "ffn_down_shexp", "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps"):
        assert any(_stripped(g) == f"blk.3.{t}" for g in emitted), t
    assert not any(g.startswith("blk.3.ssm_") for g in emitted)
    assert {"token_embd.weight", "output_norm.weight", "output.weight"} <= {
        g for hf in ("model.language_model.embed_tokens.weight", "model.language_model.norm.weight", "lm_head.weight")
        for g, _ in got.get(hf, [])}


def test_conv_expert_and_a_log_shapes(conv, tmp_path):
    model = make_model(conv, tmp_path, official_config(4, 16))
    got = convert_names(model, released_names(), weights4_shapes())
    (n, t), = got["model.language_model.layers.0.self_attn.q_conv1d.weight"]
    assert n == "blk.0.ssm_conv1d_q.weight" and tuple(t.shape) == (1, 8192, 1, 4)
    (n, t), = got["model.language_model.layers.0.self_attn.A_log"]
    assert n == "blk.0.ssm_a" and tuple(t.shape) == (1, 1, 64, 1)
    (n, t), = got["model.language_model.layers.0.self_attn.dt_bias"]
    assert n == "blk.0.ssm_dt.bias"
    (n, t), = got["model.language_model.layers.3.mlp.gate.e_score_correction_bias"]
    assert n == "blk.3.exp_probs_b.bias"
    stacked = got["model.language_model.layers.3.mlp.experts.15.down_proj.weight"]
    assert [n for n, _ in stacked] == ["blk.3.ffn_gate_exps.weight", "blk.3.ffn_down_exps.weight", "blk.3.ffn_up_exps.weight"]
    # earlier experts only accumulate
    assert got["model.language_model.layers.3.mlp.experts.0.gate_proj.weight"] == []
    assert all(t.shape[0] == 16 for _, t in stacked)


def test_converter_output_naming_convention(conv, tmp_path):
    """Handoff contract for the Task 3 loader: exact converted names (see fixtures/README.md)."""
    model = make_model(conv, tmp_path, official_config(4, 16))
    got = convert_names(model, released_names(), weights4_shapes())
    emitted = {g for outs in got.values() for g, _ in outs}
    for il in range(4):
        for t in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            assert f"blk.{il}.{t}" in emitted, (il, t)  # no .weight suffix
            assert f"blk.{il}.{t}.weight" not in emitted
    for t in ("indexer.kpool_ape", "indexer.kpool_gate"):
        assert f"blk.3.{t}" in emitted and f"blk.3.{t}.weight" not in emitted
    for t in ("indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.attn_q_b.weight",
              "indexer.attn_k.weight", "indexer.proj.weight"):
        assert f"blk.3.{t}" in emitted, t
    assert not any(g.startswith(f"blk.{il}.indexer") for il in (0, 1, 2) for g in emitted)


def test_unmapped_name_raises(conv, tmp_path):
    model = make_model(conv, tmp_path, official_config(4, 16))
    with pytest.raises(ValueError, match="Can not map"):
        list(model.modify_tensors(torch.zeros(2, 2), "model.language_model.layers.3.self_attn.not_a_tensor.weight", 3))


def test_mtp_layer_maps_to_nextn_names_and_vision_is_skipped(conv, tmp_path, caplog):
    model = make_model(conv, tmp_path, official_config(45, 288))
    assert model.block_count == 46 and model.n_main_layers == 45 and model.n_nextn == 1
    caplog.set_level("INFO")
    z = torch.zeros(2, 2)
    table = glm_dsa_tensor_names()
    pats = [re.compile(_table_name_to_regex(t)) for t in table]
    exp = {
        "model.language_model.layers.45.eh_proj.weight": "blk.45.nextn.eh_proj.weight",
        "model.language_model.layers.45.enorm.weight": "blk.45.nextn.enorm.weight",
        "model.language_model.layers.45.hnorm.weight": "blk.45.nextn.hnorm.weight",
        "model.language_model.layers.45.shared_head.norm.weight": "blk.45.nextn.shared_head_norm.weight",
        "model.language_model.layers.45.self_attn.q_a_proj.weight": "blk.45.attn_q_a.weight",
        "model.language_model.layers.45.self_attn.indexer.wk.weight": "blk.45.indexer.attn_k.weight",
        "model.language_model.layers.45.input_layernorm.weight": "blk.45.attn_norm.weight",
        "model.language_model.layers.45.post_attention_layernorm.weight": "blk.45.ffn_norm.weight",
        "model.language_model.layers.45.mlp.gate.e_score_correction_bias": "blk.45.exp_probs_b.bias",
    }
    for hf, g in exp.items():
        (name, _), = list(model.modify_tensors(z, hf, 45))
        assert name == g, (hf, name)
        assert any(p.match(_stripped(name)) for p in pats), f"{name} not in the C++ glm-dsa tensor table"
    # beyond the NextN layers: skipped
    assert list(model.modify_tensors(z, "model.language_model.layers.46.eh_proj.weight", 46)) == []
    # a real released layer-3 name still maps with the same model
    assert list(model.modify_tensors(z, "model.language_model.layers.3.self_attn.q_a_proj.weight", 3))
    assert list(model.modify_tensors(z, "model.visual.blocks.0.attn.qkv.weight", 0)) == []
    assert list(model.modify_tensors(z, "model.visual.patch_embed.proj.weight", None)) == []
    assert "vision" in caplog.text.lower()


def test_mtp_only_mode_reads_only_mtp_shards(conv, tmp_path):
    """--mtp-only: only shards holding layer >= num_hidden_layers, embed_tokens, lm_head and norm are opened; the
    trunk tensors are dropped even if a needed shard also holds some of them"""
    cfg = official_config(4, 16)
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    shard_a = {"model.language_model.embed_tokens.weight": torch.zeros(8, 4), "lm_head.weight": torch.zeros(8, 4),
               "model.language_model.layers.4.eh_proj.weight": torch.zeros(4, 8),
               "model.language_model.layers.0.input_layernorm.weight": torch.zeros(4)}
    shard_b = {"model.language_model.norm.weight": torch.zeros(4),
               "model.language_model.layers.4.enorm.weight": torch.zeros(4)}
    save_file(shard_a, str(tmp_path / "model-00001-of-00003.safetensors"))
    save_file(shard_b, str(tmp_path / "model-00003-of-00003.safetensors"))
    wm = {k: "model-00001-of-00003.safetensors" for k in shard_a}
    wm.update({k: "model-00003-of-00003.safetensors" for k in shard_b})
    wm["model.language_model.layers.1.input_layernorm.weight"] = "model-00002-of-00003.safetensors"  # absent shard
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": wm}))
    cls = conv.ModelBase.from_model_architecture("Glm5NextForConditionalGeneration")
    try:
        cls.mtp_only = True
        model = cls(tmp_path, gguf.LlamaFileType.MOSTLY_F16, tmp_path / "out.gguf", eager=True)
    finally:
        cls.mtp_only = False
    model.mtp_only = True
    assert sorted(model.model_tensors) == sorted([
        "model.language_model.embed_tokens.weight", "lm_head.weight", "model.language_model.layers.4.eh_proj.weight",
        "model.language_model.norm.weight", "model.language_model.layers.4.enorm.weight"])
    model.set_gguf_parameters()
    kv = model.gguf_writer.kv_data[0]
    assert kv["glm-dsa.block_count"].value == 5 and kv["glm-dsa.nextn_predict_layers"].value == 1
    assert list(kv["glm-dsa.attention.layer_types"].value)[4] == "indexed_attention"


# ---------------------------------------------------------------------------
# (2) KV
# ---------------------------------------------------------------------------

def test_required_kv_keys_present_with_right_types(conv, tmp_path):
    model = make_model(conv, tmp_path, official_config(45, 288))
    model.set_gguf_parameters()
    kv = model.gguf_writer.kv_data[0]
    required = glm_dsa_required_keys()
    assert len(required) >= 18 and "glm-dsa.mhc.eps" in required
    for key, kind in required.items():
        assert key in kv, f"missing required key {key}"
        want = gguf.GGUFValueType.UINT32 if kind == "u32" else gguf.GGUFValueType.FLOAT32
        assert kv[key].type == want, f"{key}: {kv[key].type} != {want}"
    exp = {
        "glm-dsa.block_count": 46, "glm-dsa.nextn_predict_layers": 1, "glm-dsa.embedding_length": 4096, "glm-dsa.attention.head_count": 64,
        "glm-dsa.kda.head_dim": 128, "glm-dsa.attention.index_topk": 2048, "glm-dsa.mhc.hc_mult": 4,
        "glm-dsa.mhc.sinkhorn_iters": 20, "glm-dsa.attention.indexer.head_count": 32,
        "glm-dsa.attention.indexer.key_length": 128, "glm-dsa.attention.indexer.pool_size": 4,
        "glm-dsa.expert_count": 288, "glm-dsa.expert_used_count": 8, "glm-dsa.expert_shared_count": 1,
        "glm-dsa.leading_dense_block_count": 3, "glm-dsa.attention.kv_lora_rank": 512,
        "glm-dsa.attention.q_lora_rank": 1536, "glm-dsa.attention.key_length": 256,
        "glm-dsa.attention.value_length": 256, "glm-dsa.expert_feed_forward_length": 2048,
        "glm-dsa.ssm.conv_kernel": 4, "glm-dsa.vocab_size": 154880,
    }
    for k, v in exp.items():
        assert kv[k].value == v, k
    assert kv["glm-dsa.expert_weights_scale"].value == pytest.approx(2.5)
    assert kv["glm-dsa.mhc.eps"].value == pytest.approx(1e-6)
    assert kv["glm-dsa.attention.layer_norm_rms_epsilon"].value == pytest.approx(1e-5)


def test_layer_types_dsa_exactly_at_3_mod_4(conv, tmp_path):
    model = make_model(conv, tmp_path, official_config(45, 288))
    model.set_gguf_parameters()
    kv = model.gguf_writer.kv_data[0]["glm-dsa.attention.layer_types"]
    assert kv.type == gguf.GGUFValueType.ARRAY and all(isinstance(t, str) for t in kv.value)
    types = list(kv.value)
    assert len(types) == 46  # 45 trunk layers + the MTP layer (a DSA block)
    dsa = {i for i, t in enumerate(types) if t == "indexed_attention"}
    assert dsa == set(range(3, 45, 4)) | {45}
    assert set(types) == {"indexed_attention", "linear_attention"}  # labels the C++ loader maps


# ---------------------------------------------------------------------------
# (3) fp8 dequant at conversion time
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape,block", [((256, 256), 128), ((1536, 4096), 128), ((200, 300), 128)])
def test_fp8_block_dequant_matches_numpy(conv, tmp_path, shape, block):
    model = make_model(conv, tmp_path, official_config(4, 16))
    assert model.hparams["quantization_config"]["quant_method"] == "fp8"
    assert model.hparams["quantization_config"]["weight_block_size"] == [128, 128]
    g = torch.Generator().manual_seed(0)
    w8 = (torch.randn(shape, generator=g) * 4).to(torch.float8_e4m3fn)
    scale = torch.rand(-(-shape[0] // block), -(-shape[1] // block), generator=g) + 0.5  # ceil: non-divisible shapes
    name = "model.language_model.layers.3.self_attn.q_a_proj.weight"
    model.model_tensors = {name: lambda: w8, name + "_scale_inv": lambda: scale}
    model.dequant_model()
    assert list(model.model_tensors) == [name]
    got = model.model_tensors[name]().numpy()
    ref = w8.float().numpy() * np.repeat(np.repeat(scale.numpy(), block, 0), block, 1)[:shape[0], :shape[1]]
    assert got.dtype == np.float32 and got.shape == shape
    np.testing.assert_array_equal(got, ref)


# ---------------------------------------------------------------------------
# (4) end to end on the exported 4-layer fixture
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not WEIGHTS4.exists(),
                    reason="tests/glm-dsa/fixtures/weights4.safetensors (10.8 GB, gitignored) is not present; "
                           "regenerate with make_reference.py --weights-only")
def test_end_to_end_four_layer_conversion(conv, tmp_path):
    cfg = official_config(4, 16)
    model = make_model(conv, tmp_path, cfg, weights_link=WEIGHTS4)
    model.set_vocab = lambda: None  # no tokenizer files in the fixture
    model.write()
    r = gguf.GGUFReader(str(model.fname_out))
    shapes = {t.name: tuple(int(x) for x in t.shape) for t in r.tensors}

    for il in range(4):
        for t in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            assert f"blk.{il}.{t}" in shapes, (il, t)
    assert shapes["blk.0.hc_attn_fn"] == (16384, 24)
    assert shapes["token_embd.weight"] == (4096, 154880)
    assert shapes["output.weight"] == (4096, 154880)
    assert shapes["blk.0.ssm_conv1d_q.weight"] == (4, 1, 8192, 1)
    assert shapes["blk.0.ffn_gate.weight"] == (4096, 12288)
    assert shapes["blk.3.ffn_gate_exps.weight"] == (4096, 2048, 16)
    assert shapes["blk.3.ffn_down_exps.weight"] == (2048, 4096, 16)
    assert shapes["blk.3.ffn_gate_inp.weight"] == (4096, 16)
    assert shapes["blk.3.exp_probs_b.bias"] == (16,)
    assert shapes["blk.3.attn_q_a.weight"] == (4096, 1536)
    assert shapes["blk.3.attn_kv_b.weight"] == (512, 32768)
    assert shapes["blk.3.indexer.attn_q_b.weight"] == (1536, 4096)
    assert shapes["blk.3.indexer.proj.weight"] == (4096, 32)
    # all tensors are in the Task 1 table
    pats = [re.compile(_table_name_to_regex(t)) for t in glm_dsa_tensor_names()]
    for n in shapes:
        assert any(p.match(_stripped(n)) for p in pats), n
    # KV round-trip
    assert r.get_field("general.architecture").contents() == "glm-dsa"
    assert r.get_field("glm-dsa.expert_count").contents() == 16
    assert not any("experts." in n for n in shapes)
