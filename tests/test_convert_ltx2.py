"""LTX-2.5 Diffusers->GGUF mapping, quant-policy and config-KV coverage tests.

src/llama-ltx2.cpp resolves every weight by ORIGINAL Lightricks name
(`patchify_proj.weight`, `transformer_blocks.N.attn1.q_norm.weight`,
`video_embeddings_connector.transformer_1d_blocks.N....`) and then refuses to
load a file that carries one tensor it did not claim. So the converter's name
contract is exact in BOTH directions, and these tests pin it that way:

  * every reference tensor maps, or sits on an explicit ignore-list;
  * the emitted name set EQUALS the community GGUF's name set -- no extras;
  * the quant policy reproduces the community file's own F32/quantized split;
  * the synthesized `config` KV carries every key ltx2_config_parse /
    ltx2_scheduler_config_parse require, with the community file's values.

Fixture: tests/fixtures/ltx2-tensors.json, four sections --
  "transformer"  4091 names -> {dtype, shape} from
                 ~/models/ltx25/diffusers/transformer (Lightricks/LTX-2.5-Diffusers,
                 the DISTILLED DiT; `transformer_full/` is the SFT one);
  "connectors"    262 names -> {dtype, shape} from that repo's connectors/;
  "gguf"         4349 names -> {type, shape} from the community
                 LTX-2.5-Distilled-Q4_K_M.gguf (the load target);
  "gguf_config"  that file's `config` KV, parsed.
"""

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CONVERTER = _ROOT / "scripts" / "convert-diffusion.py"
_FIXTURE = _ROOT / "tests" / "fixtures" / "ltx2-tensors.json"


def _load_converter():
    # convert-diffusion.py imports the in-tree gguf-py, which is not installed.
    sys.path.insert(0, str(_ROOT / "gguf-py"))
    spec = importlib.util.spec_from_file_location("convert_diffusion", _CONVERTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cd():
    return _load_converter()


@pytest.fixture(scope="module")
def fx():
    with open(_FIXTURE) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def ref(fx):
    """Every source tensor the converter reads: transformer/ plus connectors/."""
    merged = dict(fx["transformer"])
    merged.update(fx["connectors"])
    assert len(merged) == len(fx["transformer"]) + len(fx["connectors"])
    return merged


@pytest.fixture(scope="module")
def mapping(cd):
    return cd.TensorNameMapper.get_mapper(cd.ModelType.DIT, cd.ModelArch.LTX2)


def _emit(cd, mapping, names):
    """{emitted name: [source names]} for everything not on the ignore-list."""
    out = {}
    for name in names:
        if cd.ltx2_is_ignored(name):
            continue
        gguf_name = cd.TensorNameMapper.map_name(name, mapping)
        if gguf_name is None:
            continue
        out.setdefault(gguf_name, []).append(name)
    return out


# ---------------------------------------------------------------------------
# Fixture / arch wiring
# ---------------------------------------------------------------------------

def test_fixture_is_the_full_reference_dump(fx):
    assert len(fx["transformer"]) == 4091
    assert len(fx["connectors"]) == 262
    assert len(fx["gguf"]) == 4349


def test_arch_enum_and_mapper_exist(cd, mapping):
    assert hasattr(cd.ModelArch, "LTX2")
    assert mapping, "get_mapper returned an empty mapping for LTX2/DIT"


def test_gguf_architecture_tag_is_ltxv(cd, tmp_path):
    """The loader identifies LTX-2.5 by tensor names; the arch string it carries
    today -- in both community files -- is `ltxv`, not `ltx2`."""
    w = cd.DiffusionGGUFWriter(tmp_path / "x.gguf", cd.ModelType.DIT, cd.ModelArch.LTX2, "q8_0")
    assert w._get_arch_name() == "ltxv"


# ---------------------------------------------------------------------------
# Name mapping
# ---------------------------------------------------------------------------

def test_every_reference_tensor_maps_or_is_explicitly_ignored(cd, mapping, ref):
    unmapped = [
        name for name in ref
        if not cd.ltx2_is_ignored(name)
        and cd.TensorNameMapper.map_name(name, mapping) is None
    ]
    assert unmapped == [], f"{len(unmapped)} reference tensors silently dropped: {unmapped[:10]}"


def test_emitted_names_are_exactly_the_community_gguf_names(cd, mapping, ref, fx):
    """Both directions. The loader requires every name it looks up AND refuses
    any tensor it does not claim, so a superset is as fatal as a subset."""
    emitted = set(_emit(cd, mapping, ref))
    expected = set(fx["gguf"])
    assert emitted - expected == set(), f"extra tensors: {sorted(emitted - expected)[:10]}"
    assert expected - emitted == set(), f"missing tensors: {sorted(expected - emitted)[:10]}"


def test_mapping_is_injective(cd, mapping, ref):
    collisions = {k: v for k, v in _emit(cd, mapping, ref).items() if len(v) > 1}
    assert not collisions, f"emitted-name collisions: {collisions}"


def test_ignore_list_only_holds_real_reference_names_absent_from_the_gguf(cd, ref, fx):
    ignored = [n for n in ref if cd.ltx2_is_ignored(n)]
    assert ignored, "the ignore-list matched nothing -- it is supposed to hold the text projections"
    for name in ignored:
        assert name in ref, f"ignore-list entry is not a reference tensor: {name}"
        assert name not in fx["gguf"], f"ignored tensor is present in the load target: {name}"


def test_the_ignored_tensors_are_the_two_text_projections(cd, ref):
    """`{video,audio}_text_proj_in.*` are the caption projections. llama
    keeps them on the text-encoder side (~/models/ltx25/text_encoders is a
    `gemma4-12b-WITH-PROJ` checkpoint), which is why the DiT GGUF has none."""
    assert sorted(n for n in ref if cd.ltx2_is_ignored(n)) == [
        "audio_text_proj_in.bias",
        "audio_text_proj_in.weight",
        "video_text_proj_in.bias",
        "video_text_proj_in.weight",
    ]


def test_unknown_names_are_refused_rather_than_copied_through(cd, mapping):
    for name in ("transformer_blocks.0.attn1.to_qkv.weight", "made.up.tensor",
                 "video_connector.transformer_blocks.0.attn1.to_qkv.weight"):
        assert cd.TensorNameMapper.map_name(name, mapping) is None
        assert not cd.ltx2_is_ignored(name)


def test_the_renames_are_the_ones_the_diff_found(cd, mapping):
    """One representative per rename family (the rest are covered wholesale by
    test_emitted_names_are_exactly_the_community_gguf_names)."""
    cases = {
        "proj_in.weight": "patchify_proj.weight",
        "audio_proj_in.bias": "audio_patchify_proj.bias",
        "time_embed.linear.weight": "adaln_single.linear.weight",
        "audio_time_embed.emb.timestep_embedder.linear_1.bias":
            "audio_adaln_single.emb.timestep_embedder.linear_1.bias",
        "prompt_adaln.linear.bias": "prompt_adaln_single.linear.bias",
        "audio_prompt_adaln.linear.bias": "audio_prompt_adaln_single.linear.bias",
        "av_cross_attn_video_scale_shift.linear.weight":
            "av_ca_video_scale_shift_adaln_single.linear.weight",
        "av_cross_attn_audio_scale_shift.linear.weight":
            "av_ca_audio_scale_shift_adaln_single.linear.weight",
        "av_cross_attn_video_a2v_gate.linear.weight":
            "av_ca_a2v_gate_adaln_single.linear.weight",
        "av_cross_attn_audio_v2a_gate.linear.weight":
            "av_ca_v2a_gate_adaln_single.linear.weight",
        "transformer_blocks.7.attn1.norm_q.weight": "transformer_blocks.7.attn1.q_norm.weight",
        "transformer_blocks.7.audio_to_video_attn.norm_k.weight":
            "transformer_blocks.7.audio_to_video_attn.k_norm.weight",
        "transformer_blocks.7.video_a2v_cross_attn_scale_shift_table":
            "transformer_blocks.7.scale_shift_table_a2v_ca_video",
        "transformer_blocks.7.audio_a2v_cross_attn_scale_shift_table":
            "transformer_blocks.7.scale_shift_table_a2v_ca_audio",
        "video_connector.learnable_registers": "video_embeddings_connector.learnable_registers",
        "audio_connector.transformer_blocks.3.attn1.norm_q.weight":
            "audio_embeddings_connector.transformer_1d_blocks.3.attn1.q_norm.weight",
        "video_connector.transformer_blocks.3.ff.net.0.proj.weight":
            "video_embeddings_connector.transformer_1d_blocks.3.ff.net.0.proj.weight",
        # identity families
        "transformer_blocks.7.attn1.to_out.0.weight": "transformer_blocks.7.attn1.to_out.0.weight",
        "keyframes_abs_pos_embedding": "keyframes_abs_pos_embedding",
        "scale_shift_table": "scale_shift_table",
    }
    for src, want in cases.items():
        assert cd.TensorNameMapper.map_name(src, mapping) == want, src


def test_type_filter_keeps_every_ltx2_source_tensor(cd, ref):
    kept = cd.filter_tensors_by_type(list(ref), cd.ModelType.DIT, cd.ModelArch.LTX2)
    assert set(kept) == set(ref)


# ---------------------------------------------------------------------------
# Quantization policy
# ---------------------------------------------------------------------------

def test_quantized_set_equals_the_community_files_quantized_set(cd, fx):
    """The community Q4_K_M file is the ground truth for what the loader
    tolerates: only the block/connector attention and feed-forward matmuls are
    quantized (1744 of 4349). Everything else -- biases, q/k norms, every
    scale_shift table, the adaLN embedders, patchify_proj/proj_out, the
    keyframe table -- is stored F32 there and here."""
    community_quantized = {n for n, v in fx["gguf"].items() if v["type"] not in ("F32", "F16")}
    mine = {n for n in fx["gguf"] if not cd.ltx2_keep_f32(n)}
    assert len(community_quantized) == 1744
    assert mine == community_quantized, (
        f"would quantize but community did not: {sorted(mine - community_quantized)[:8]}; "
        f"community quantized but we keep F32: {sorted(community_quantized - mine)[:8]}"
    )


def test_learnable_registers_are_kept_f32(cd, fx):
    """The one place we are deliberately MORE precise than the community file,
    which stores the two register tables F16. They are 129 KiB of embeddings
    that every padded prompt position reads, and ltx2_build_connector upcasts
    them to F32 anyway (ltx2_ensure_f32)."""
    regs = [n for n in fx["gguf"] if n.endswith(".learnable_registers")]
    assert len(regs) == 2
    for n in regs:
        assert fx["gguf"][n]["type"] == "F16"
        assert cd.ltx2_keep_f32(n)


def test_keep_f32_covers_every_emitted_name(cd, mapping, ref, fx):
    """No emitted name may fall outside the policy's two buckets by accident."""
    for name in _emit(cd, mapping, ref):
        assert isinstance(cd.ltx2_keep_f32(name), bool)
        if cd.ltx2_keep_f32(name):
            assert fx["gguf"][name]["type"] in ("F32", "F16")


# ---------------------------------------------------------------------------
# The `config` KV
#
# ltx2_load() refuses any file without a string `config` KV and takes every
# architectural constant from it (llama-ltx2.cpp:2885-2905). The diffusers
# repo does not ship that JSON, so the converter synthesizes it; these tests
# pin it against the community file's own.
# ---------------------------------------------------------------------------

# Exactly the keys ltx2_config_parse() requires (need_i/need_f/need_b/cfg_str/
# cfg_nums, llama-ltx2.cpp:1718-1808). Missing any one is a hard load failure.
_REQUIRED_TRANSFORMER_KEYS = [
    "num_layers", "num_attention_heads", "attention_head_dim",
    "audio_num_attention_heads", "audio_attention_head_dim",
    "cross_attention_dim", "audio_cross_attention_dim", "caption_channels",
    "in_channels", "out_channels", "audio_out_channels",
    "norm_eps", "positional_embedding_theta",
    "timestep_scale_multiplier", "av_ca_timestep_scale_multiplier",
    "connector_num_layers", "connector_num_learnable_registers",
    "connector_num_attention_heads", "audio_connector_num_attention_heads",
    "connector_norm_output", "use_audio_video_cross_attention",
    "use_embeddings_connector", "causal_temporal_positioning",
    "use_middle_indices_grid", "use_keyframes_abs_pos_embedding",
    "norm_elementwise_affine", "text_encoder_norm_type",
    "positional_embedding_max_pos", "audio_positional_embedding_max_pos",
    "connector_positional_embedding_max_pos",
]
# Keys ltx2_config_parse does NOT require but tests/test-ltx2.cpp reads off the
# same KV (json_bool/json_number(cfg, ...)); test_av_block_against_real_weights
# and test_connector_against_real_weights refuse to run without them.
_REQUIRED_BY_TEST_LTX2_CPP = {
    "share_ff": False,
    "double_self_attention": False,
    "only_cross_attention": False,
    "cross_attention_norm": True,
    "connector_attention_head_dim": 128,
}
_REQUIRED_SCHEDULER_KEYS = ["_class_name", "num_train_timesteps", "sampler",
                            "shifting", "base_resolution"]

_DIFFUSERS_TRANSFORMER_CONFIG = {
    "_class_name": "LTX2VideoTransformer3DModel", "activation_fn": "gelu-approximate",
    "attention_bias": True, "attention_head_dim": 128, "attention_out_bias": True,
    "audio_attention_head_dim": 64, "audio_cross_attention_dim": 2048,
    "audio_cross_attn_mod": True, "audio_ff_bias": True, "audio_gated_attn": True,
    "audio_in_channels": 128, "audio_num_attention_heads": 32, "audio_out_channels": 128,
    "audio_patch_size": 1, "audio_patch_size_t": 1, "audio_pos_embed_max_pos": 20,
    "base_height": 2048, "base_width": 2048, "caption_channels": 3840,
    "causal_offset": 1, "cross_attention_dim": 4096, "cross_attn_mod": True,
    "cross_attn_timestep_scale_multiplier": 1000, "ff_bias": False, "gated_attn": True,
    "in_channels": 128, "norm_elementwise_affine": False, "norm_eps": 1e-06,
    "num_attention_heads": 32, "num_layers": 48, "out_channels": 128,
    "patch_size": 1, "patch_size_t": 1, "pos_embed_max_pos": 20,
    "qk_norm": "rms_norm_across_heads", "rope_double_precision": True,
    "rope_theta": 10000.0, "rope_type": "split",
    "timestep_scale_multiplier": 1000, "use_keyframes_abs_pos_embedding": True,
    "use_prompt_adaln_single": True, "use_prompt_embeddings": False,
    "vae_scale_factors": [8, 32, 32],
}
_DIFFUSERS_CONNECTORS_CONFIG = {
    "_class_name": "LTX2TextConnectors", "audio_connector_attention_head_dim": 64,
    "audio_connector_num_attention_heads": 32, "audio_connector_num_layers": 8,
    "audio_connector_num_learnable_registers": 128, "audio_hidden_dim": 2048,
    "caption_channels": 3840, "connector_rope_base_seq_len": 4096,
    "per_modality_projections": True, "rope_theta": 10000.0, "rope_type": "split",
    "text_proj_in_factor": 49, "video_connector_attention_head_dim": 128,
    "video_connector_num_attention_heads": 32, "video_connector_num_layers": 8,
    "video_connector_num_learnable_registers": 128, "video_hidden_dim": 4096,
}
_DIFFUSERS_SCHEDULER_CONFIG = {
    "_class_name": "FlowMatchEulerDiscreteScheduler", "num_train_timesteps": 1000,
    "shift": 1.0, "shift_terminal": None, "use_dynamic_shifting": False,
}


@pytest.fixture(scope="module")
def built_config(cd, ref):
    return json.loads(cd.ltx2_build_config_kv(
        _DIFFUSERS_TRANSFORMER_CONFIG,
        _DIFFUSERS_CONNECTORS_CONFIG,
        _DIFFUSERS_SCHEDULER_CONFIG,
        list(ref),
    ))


def test_config_kv_has_both_sections(built_config):
    assert set(built_config) >= {"transformer", "scheduler"}


def test_config_kv_carries_every_key_the_loader_requires(built_config):
    missing = [k for k in _REQUIRED_TRANSFORMER_KEYS if k not in built_config["transformer"]]
    assert missing == [], f"ltx2_config_parse would fail on: {missing}"
    missing = [k for k in _REQUIRED_SCHEDULER_KEYS if k not in built_config["scheduler"]]
    assert missing == [], f"ltx2_scheduler_config_parse would fail on: {missing}"


def test_config_kv_values_match_the_community_file(built_config, fx):
    """Every required key, against the config the loader runs today."""
    for key in _REQUIRED_TRANSFORMER_KEYS:
        assert built_config["transformer"][key] == fx["gguf_config"]["transformer"][key], key
    for key in _REQUIRED_SCHEDULER_KEYS:
        assert built_config["scheduler"][key] == fx["gguf_config"]["scheduler"][key], key


def test_config_kv_carries_the_keys_the_c_test_suite_reads(built_config, fx):
    for key, want in _REQUIRED_BY_TEST_LTX2_CPP.items():
        assert built_config["transformer"][key] == want, key
        assert built_config["transformer"][key] == fx["gguf_config"]["transformer"][key], key


def test_config_kv_scheduler_is_the_one_the_loader_integrates(built_config):
    """ltx2_scheduler_config_parse refuses anything but RectifiedFlowScheduler,
    and refuses a non-null `shifting`/`base_resolution` (both unimplemented).
    The distilled scheduler/ carries use_dynamic_shifting=false, so null is the
    honest transcription -- not a convenience."""
    s = built_config["scheduler"]
    assert s["_class_name"] == "RectifiedFlowScheduler"
    assert s["sampler"] in ("LinearQuadratic", "Uniform")
    assert s["shifting"] is None and s["base_resolution"] is None


def test_config_kv_refuses_a_scheduler_that_shifts(cd, ref):
    """A checkpoint whose scheduler DOES shift must not be silently flattened
    into `"shifting": null` -- that is a different sampling trajectory."""
    sched = dict(_DIFFUSERS_SCHEDULER_CONFIG, use_dynamic_shifting=True)
    with pytest.raises(ValueError, match="shifting"):
        cd.ltx2_build_config_kv(_DIFFUSERS_TRANSFORMER_CONFIG, _DIFFUSERS_CONNECTORS_CONFIG,
                                sched, list(ref))


def test_config_kv_refuses_a_transformer_config_missing_a_key(cd, ref):
    cfg = dict(_DIFFUSERS_TRANSFORMER_CONFIG)
    del cfg["num_layers"]
    with pytest.raises(KeyError):
        cd.ltx2_build_config_kv(cfg, _DIFFUSERS_CONNECTORS_CONFIG,
                                _DIFFUSERS_SCHEDULER_CONFIG, list(ref))


def test_config_kv_derives_the_av_and_connector_flags_from_the_checkpoint(cd):
    """use_audio_video_cross_attention and use_embeddings_connector are read off
    the tensor set, not assumed: no a2v tensors -> false."""
    names = ["transformer_blocks.0.attn1.to_q.weight"]
    built = json.loads(cd.ltx2_build_config_kv(
        _DIFFUSERS_TRANSFORMER_CONFIG, _DIFFUSERS_CONNECTORS_CONFIG,
        _DIFFUSERS_SCHEDULER_CONFIG, names))
    assert built["transformer"]["use_audio_video_cross_attention"] is False
    assert built["transformer"]["use_embeddings_connector"] is False


def test_config_kv_sections_are_findable_by_the_c_parser(built_config, cd, ref):
    """cfg_section() takes the FIRST `"transformer"`/`"scheduler"` in the string
    and brace-matches from there, so no earlier key may carry those names."""
    raw = cd.ltx2_build_config_kv(_DIFFUSERS_TRANSFORMER_CONFIG, _DIFFUSERS_CONNECTORS_CONFIG,
                                  _DIFFUSERS_SCHEDULER_CONFIG, list(ref))
    for section in ("transformer", "scheduler"):
        needle = '"%s"' % section
        assert raw.count(needle) == 1, f"{section} appears {raw.count(needle)} times"
        assert raw[raw.index(needle) + len(needle):].lstrip().startswith(":")


# ---------------------------------------------------------------------------
# convert_model wiring
#
# The tests above call the mapper and the policy directly. These drive
# convert_model end to end over stub loaders and a capturing writer, so the
# lines that actually apply the rename, the F32 flag, the second (connectors)
# input and the config KV are covered.
# ---------------------------------------------------------------------------

_STUB_TRANSFORMER = {
    "proj_in.weight": np.full((4, 32), 0.5, dtype=np.float32),
    "transformer_blocks.0.attn1.to_q.weight": np.full((4, 32), 0.25, dtype=np.float32),
    "transformer_blocks.0.attn1.to_q.bias": np.array([1.0, 2.0], dtype=np.float32),
    "transformer_blocks.0.attn1.norm_q.weight": np.array([0.75], dtype=np.float32),
    "transformer_blocks.0.video_a2v_cross_attn_scale_shift_table":
        np.zeros((5, 4), dtype=np.float32),
    "scale_shift_table": np.zeros((2, 4), dtype=np.float32),
}
_STUB_CONNECTORS = {
    "video_connector.learnable_registers": np.zeros((8, 4), dtype=np.float32),
    "video_connector.transformer_blocks.0.attn1.to_k.weight":
        np.full((4, 32), 0.125, dtype=np.float32),
    "audio_connector.learnable_registers": np.zeros((8, 4), dtype=np.float32),
    "video_text_proj_in.weight": np.full((4, 32), 9.0, dtype=np.float32),
}


class _StubLoader:
    """SafeTensorsLoader stand-in; picks its dict by path."""

    def __init__(self, path):
        # by the DIRECTORY the file sits in -- pytest's tmp_path carries the
        # test name, so a substring match on the whole path is not safe
        self.tensors = (_STUB_CONNECTORS if pathlib.Path(path).parent.name == "connectors"
                        else _STUB_TRANSFORMER)

    def get_tensor_names(self):
        return list(self.tensors)

    def get_tensor(self, name):
        return self.tensors[name].copy()


class _CapturingWriter:
    instances = []

    def __init__(self, output_path, model_type, arch, output_type="f16"):
        self.arch = arch
        self.calls = []
        self.strings = {}
        self.written = False
        _CapturingWriter.instances.append(self)

    def add_metadata(self, config):
        self.config = config

    def add_string_kv(self, key, value):
        self.strings[key] = value

    def add_tensor(self, name, tensor, keep_f32=False):
        self.calls.append((name, tensor, keep_f32))

    def write(self):
        self.written = True


@pytest.fixture
def converted(cd, monkeypatch, tmp_path):
    _CapturingWriter.instances.clear()
    monkeypatch.setattr(cd, "SafeTensorsLoader", _StubLoader)
    monkeypatch.setattr(cd, "DiffusionGGUFWriter", _CapturingWriter)
    monkeypatch.setattr(cd, "ltx2_read_json_configs",
                        lambda *a, **k: (_DIFFUSERS_TRANSFORMER_CONFIG,
                                         _DIFFUSERS_CONNECTORS_CONFIG,
                                         _DIFFUSERS_SCHEDULER_CONFIG))
    # ltx2_verify_emitted checks the emitted count against LTX2_KNOWN_TENSOR_COUNT
    # absolutely. These stubs are a nine-tensor "checkpoint", so the constant is
    # what THIS checkpoint's complete count is; the real 4349 is exercised by
    # test_a_short_source_aborts_before_writing below.
    monkeypatch.setattr(cd, "LTX2_KNOWN_TENSOR_COUNT",
                        sum(1 for n in (*_STUB_TRANSFORMER, *_STUB_CONNECTORS)
                            if not cd.ltx2_is_ignored(n)))
    cd.convert_model(
        tmp_path / "transformer" / "diffusion_pytorch_model.safetensors",
        tmp_path / "out.gguf",
        cd.ModelType.DIT,
        cd.ModelArch.LTX2,
        output_type="q8_0",
        extra_inputs=[tmp_path / "connectors" / "diffusion_pytorch_model.safetensors"],
    )
    writer = _CapturingWriter.instances[-1]
    assert writer.written
    return writer


def test_convert_model_reads_both_inputs_and_renames(converted):
    """RED if convert_model stops consulting the connectors input or the map."""
    assert set(n for n, _, _ in converted.calls) == {
        "patchify_proj.weight",
        "transformer_blocks.0.attn1.to_q.weight",
        "transformer_blocks.0.attn1.to_q.bias",
        "transformer_blocks.0.attn1.q_norm.weight",
        "transformer_blocks.0.scale_shift_table_a2v_ca_video",
        "scale_shift_table",
        "video_embeddings_connector.learnable_registers",
        "audio_embeddings_connector.learnable_registers",
        "video_embeddings_connector.transformer_1d_blocks.0.attn1.to_k.weight",
    }


def test_convert_model_drops_the_ignored_text_projection(converted):
    assert not any("text_proj_in" in n for n, _, _ in converted.calls)


def test_convert_model_passes_the_keep_f32_flag(converted):
    flags = {n: keep for n, _, keep in converted.calls}
    assert flags["transformer_blocks.0.attn1.to_q.weight"] is False
    assert flags["video_embeddings_connector.transformer_1d_blocks.0.attn1.to_k.weight"] is False
    assert flags["patchify_proj.weight"] is True
    assert flags["transformer_blocks.0.attn1.to_q.bias"] is True
    assert flags["transformer_blocks.0.attn1.q_norm.weight"] is True
    assert flags["transformer_blocks.0.scale_shift_table_a2v_ca_video"] is True
    assert flags["scale_shift_table"] is True
    assert flags["video_embeddings_connector.learnable_registers"] is True


def test_convert_model_writes_the_config_kv(converted):
    assert "config" in converted.strings, "no `config` KV -- ltx2_load refuses the file"
    parsed = json.loads(converted.strings["config"])
    assert parsed["transformer"]["num_layers"] == 48
    assert parsed["scheduler"]["_class_name"] == "RectifiedFlowScheduler"


def test_convert_model_leaves_tensor_values_alone(converted):
    """LTX-2.5 needs no krea2-style value transform; anything else is a bug."""
    by_name = {n: t for n, t, _ in converted.calls}
    assert np.array_equal(by_name["transformer_blocks.0.attn1.to_q.weight"],
                          _STUB_TRANSFORMER["transformer_blocks.0.attn1.to_q.weight"])
    assert np.array_equal(by_name["transformer_blocks.0.attn1.q_norm.weight"],
                          _STUB_TRANSFORMER["transformer_blocks.0.attn1.norm_q.weight"])


def test_unified_and_full_paths_refuse_ltx2(cd, tmp_path):
    """Those paths write no `config` KV and know nothing about connectors."""
    with pytest.raises(NotImplementedError):
        cd.convert_full_model(tmp_path / "in.safetensors", tmp_path / "out", cd.ModelArch.LTX2)
    with pytest.raises(NotImplementedError):
        cd.write_unified_gguf(tmp_path / "in.safetensors", tmp_path / "out.gguf", cd.ModelArch.LTX2)


def test_no_diffusion_model_type_kv_is_written(cd, tmp_path):
    """get_diffusion_type_from_gguf() reads `diffusion.model_type` BEFORE
    general.architecture, and knows no "ltx2" string -- writing one would put
    an unrecognised type key in front of the `ltxv` mapping that actually
    routes this file. Both community LTX-2.5 GGUFs carry no diffusion.* KV at
    all; match them."""
    written = {}

    class _W:
        def add_string(self, k, v):
            written[k] = v

        def add_uint32(self, k, v):
            written[k] = v

        def add_float32(self, k, v):
            written[k] = v

        def add_bool(self, k, v):
            written[k] = v

    w = cd.DiffusionGGUFWriter(tmp_path / "x.gguf", cd.ModelType.DIT, cd.ModelArch.LTX2, "q8_0")
    w.writer = _W()
    w.add_metadata(cd.get_default_config(cd.ModelType.DIT, cd.ModelArch.LTX2))
    assert written["general.architecture"] == "ltxv"
    assert [k for k in written if k.startswith("diffusion.")] == []


# ---------------------------------------------------------------------------
# Hard failures (review finding: a silently-skipped name produced a file that
# LOADS -- every tensor in it claimed -- and only misbehaved at
# ltx2_run_connectors, because use_embeddings_connector is derived from the
# same name set that went missing).
# ---------------------------------------------------------------------------

@pytest.fixture
def ltx2_convert(cd, monkeypatch, tmp_path):
    """Run convert_model over caller-supplied stub tensor dicts."""
    def _run(transformer, connectors, known_total=None):
        class _L:
            def __init__(self, path):
                self.t = (connectors if pathlib.Path(path).parent.name == "connectors"
                          else transformer)

            def get_tensor_names(self):
                return list(self.t)

            def get_tensor(self, name):
                v = self.t[name]
                if isinstance(v, Exception):
                    raise v
                return v.copy()

        _CapturingWriter.instances.clear()
        monkeypatch.setattr(cd, "SafeTensorsLoader", _L)
        monkeypatch.setattr(cd, "DiffusionGGUFWriter", _CapturingWriter)
        monkeypatch.setattr(cd, "ltx2_read_json_configs",
                            lambda *a, **k: (_DIFFUSERS_TRANSFORMER_CONFIG,
                                             _DIFFUSERS_CONNECTORS_CONFIG,
                                             _DIFFUSERS_SCHEDULER_CONFIG))
        # `known_total=None` means "this stub checkpoint is complete"; a test that
        # wants the REAL 4349 (a short source) passes it explicitly.
        monkeypatch.setattr(cd, "LTX2_KNOWN_TENSOR_COUNT",
                            known_total if known_total is not None else
                            sum(1 for n in (*transformer, *connectors)
                                if not cd.ltx2_is_ignored(n)))
        cd.convert_model(
            tmp_path / "transformer" / "diffusion_pytorch_model.safetensors",
            tmp_path / "out.gguf",
            cd.ModelType.DIT,
            cd.ModelArch.LTX2,
            output_type="q8_0",
            extra_inputs=[tmp_path / "connectors" / "diffusion_pytorch_model.safetensors"],
        )
        return _CapturingWriter.instances[-1]

    return _run


def test_an_unmapped_name_aborts_the_conversion_by_name(ltx2_convert):
    """(a) An unknown source name must not be dropped at logger.debug."""
    bad = dict(_STUB_TRANSFORMER)
    bad["transformer_blocks.0.attn1.to_qkv.weight"] = np.zeros((4, 32), dtype=np.float32)
    with pytest.raises(ValueError, match="to_qkv"):
        ltx2_convert(bad, _STUB_CONNECTORS)


def test_the_abort_happens_before_anything_is_written(ltx2_convert):
    bad = dict(_STUB_TRANSFORMER)
    bad["made.up.tensor"] = np.zeros((4, 32), dtype=np.float32)
    with pytest.raises(ValueError):
        ltx2_convert(bad, _STUB_CONNECTORS)
    assert not _CapturingWriter.instances[-1].written


def test_a_per_tensor_failure_aborts_rather_than_warning(ltx2_convert):
    """(b) A short file still loads, so a read failure may not be a warning."""
    broken = dict(_STUB_TRANSFORMER)
    broken["scale_shift_table"] = OSError("short read")
    with pytest.raises(RuntimeError, match="scale_shift_table"):
        ltx2_convert(broken, _STUB_CONNECTORS)
    assert not _CapturingWriter.instances[-1].written


def test_missing_connectors_abort_instead_of_writing_a_loadable_wrong_file(ltx2_convert):
    """(c) The failure mode the review names: no connector tensors ->
    use_embeddings_connector false -> a file that loads and then fails at
    ltx2_run_connectors."""
    with pytest.raises(ValueError, match="use_embeddings_connector"):
        ltx2_convert(_STUB_TRANSFORMER, {})
    assert not _CapturingWriter.instances[-1].written


def test_a_short_source_aborts_before_writing(cd, ltx2_convert):
    """(c) The case the derived count is blind to: the SOURCE is short (an
    undownloaded shard), so `expected` shrinks with it and only the absolute
    LTX2_KNOWN_TENSOR_COUNT check can see it."""
    with pytest.raises(ValueError, match=r"4349"):
        ltx2_convert(_STUB_TRANSFORMER, _STUB_CONNECTORS,
                     known_total=4349)          # i.e. the real constant
    assert not _CapturingWriter.instances[-1].written
    assert cd.LTX2_KNOWN_TENSOR_COUNT == 4349   # unpatched module value


def test_a_good_conversion_still_writes(ltx2_convert):
    w = ltx2_convert(_STUB_TRANSFORMER, _STUB_CONNECTORS)
    assert w.written


def test_verify_emitted_counts_and_names(cd, monkeypatch):
    """The pre-write check on its own: count, connector presence, registers."""
    good = ["transformer_blocks.0.attn1.to_q.weight",
            "video_embeddings_connector.learnable_registers",
            "audio_embeddings_connector.learnable_registers"]

    # drift between the scan and the writer
    with pytest.raises(ValueError, match="4349"):
        cd.ltx2_verify_emitted(good, expected=4, use_embeddings_connector=True)
    # ... and the absolute count, which the drift check cannot see: here the
    # source, the expectation and the output all agree on 3 tensors.
    monkeypatch_free = cd.LTX2_KNOWN_TENSOR_COUNT
    assert monkeypatch_free == 4349
    with pytest.raises(ValueError, match=r"3 tensors would be written.*4349"):
        cd.ltx2_verify_emitted(good, expected=3, use_embeddings_connector=True)
    # the connector checks, with the absolute count neutralised so that it is
    # the connector rule under test and not the size rule
    monkeypatch.setattr(cd, "LTX2_KNOWN_TENSOR_COUNT", 3)
    cd.ltx2_verify_emitted(good, expected=3, use_embeddings_connector=True)
    monkeypatch.setattr(cd, "LTX2_KNOWN_TENSOR_COUNT", 2)
    with pytest.raises(ValueError, match="learnable_registers"):
        cd.ltx2_verify_emitted(good[:2], expected=2, use_embeddings_connector=True)
    monkeypatch.setattr(cd, "LTX2_KNOWN_TENSOR_COUNT", 1)
    with pytest.raises(ValueError, match="use_embeddings_connector"):
        cd.ltx2_verify_emitted(good[:1], expected=1, use_embeddings_connector=False)


def test_other_arches_still_skip_unknown_names(cd, monkeypatch, tmp_path):
    """The guards must not change behaviour for anything but LTX2."""
    tensors = {"layers.0.attention_norm.weight": np.array([0.5], dtype=np.float32),
               "totally.unknown.tensor": np.array([0.5], dtype=np.float32)}

    class _L:
        def __init__(self, path):
            pass

        def get_tensor_names(self):
            return list(tensors)

        def get_tensor(self, name):
            return tensors[name].copy()

    _CapturingWriter.instances.clear()
    monkeypatch.setattr(cd, "SafeTensorsLoader", _L)
    monkeypatch.setattr(cd, "DiffusionGGUFWriter", _CapturingWriter)
    cd.convert_model(tmp_path / "z.safetensors", tmp_path / "out.gguf",
                     cd.ModelType.DIT, cd.ModelArch.Z_IMAGE, output_type="q8_0")
    assert _CapturingWriter.instances[-1].written
