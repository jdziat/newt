"""Krea-2-Turbo Diffusers->GGUF mapping coverage tests.

The Task 8.5 C++ loader looks tensors up by the exact names this mapper emits,
so these tests pin the whole name contract: every one of the 432 reference
tensors must map (or be on an explicit ignore-list), the emitted names must be
unique, and the conversion-time transforms (zero-centered RMSNorm +1 bake, AdaLN
table reshape) and the F32-retention policy must match the reference dump.

Reference dump: tests/fixtures/krea2-tensors.json (name -> {dtype, shape}),
extracted from the CalamitousFelicitousness/Krea-2-Turbo-Diffusers safetensors
index in Task 1.
"""

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CONVERTER = _ROOT / "scripts" / "convert-diffusion.py"
_FIXTURE = _ROOT / "tests" / "fixtures" / "krea2-tensors.json"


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
def ref():
    with open(_FIXTURE) as f:
        return json.load(f)


def test_fixture_is_the_full_reference_dump(ref):
    assert len(ref) == 432


def test_arch_enum_and_mapper_exist(cd):
    assert hasattr(cd.ModelArch, "KREA2")
    mapping = cd.TensorNameMapper.get_mapper(cd.ModelType.DIT, cd.ModelArch.KREA2)
    assert mapping, "get_mapper returned an empty mapping for KREA2/DIT"


def test_every_reference_tensor_maps_or_is_explicitly_ignored(cd, ref):
    mapping = cd.TensorNameMapper.get_mapper(cd.ModelType.DIT, cd.ModelArch.KREA2)
    ignored = cd.TensorNameMapper.DIT_KREA2_IGNORE
    unmapped = []
    for name in ref:
        if cd.TensorNameMapper.map_name(name, mapping) is None and name not in ignored:
            unmapped.append(name)
    assert unmapped == [], f"{len(unmapped)} reference tensors silently dropped: {unmapped[:10]}"


def test_mapping_is_identity_and_injective(cd, ref):
    """Names are stored verbatim so the Task 8.5 loader can use reference names."""
    mapping = cd.TensorNameMapper.get_mapper(cd.ModelType.DIT, cd.ModelArch.KREA2)
    emitted = {}
    for name in ref:
        if name in cd.TensorNameMapper.DIT_KREA2_IGNORE:
            continue
        out = cd.TensorNameMapper.map_name(name, mapping)
        assert out == name, f"non-identity mapping: {name} -> {out}"
        emitted.setdefault(out, []).append(name)
    collisions = {k: v for k, v in emitted.items() if len(v) > 1}
    assert not collisions, f"emitted-name collisions: {collisions}"
    assert len(emitted) == 432


def test_ignore_list_only_holds_real_reference_names(cd, ref):
    for name in cd.TensorNameMapper.DIT_KREA2_IGNORE:
        assert name in ref, f"ignore-list entry is not a reference tensor: {name}"


def test_type_filter_keeps_every_krea2_dit_tensor(cd, ref):
    kept = cd.filter_tensors_by_type(list(ref), cd.ModelType.DIT, cd.ModelArch.KREA2)
    assert set(kept) == set(ref)


def test_keep_f32_set_equals_the_reference_f32_set(cd, ref):
    """Source dtype is the policy: BF16 matmul weights quantize, F32 stays F32.

    The RMSNorm scales in particular MUST stay F32: they are zero-centered, and
    after the +1 bake an F16 store would round 1+w to ~1e-3 resolution.
    """
    expected = {n for n, v in ref.items() if v["dtype"] == "F32"}
    actual = {n for n in ref if cd.krea2_keep_f32(n)}
    assert actual == expected, (
        f"missing: {sorted(expected - actual)[:8]}, extra: {sorted(actual - expected)[:8]}"
    )


def test_bf16_matmul_weights_are_the_only_quantized_tensors(cd, ref):
    """Q8_0 must quantize exactly the BF16 block/refiner matmuls (256 of 432)."""
    quantized = []
    for name, v in ref.items():
        shape = tuple(v["shape"])
        if cd.krea2_keep_f32(name):
            continue
        if len(shape) >= 2 and shape[-1] % 32 == 0:
            quantized.append(name)
    assert {ref[n]["dtype"] for n in quantized} == {"BF16"}
    assert len(quantized) == sum(1 for v in ref.values() if v["dtype"] == "BF16")


def test_rmsnorm_scales_get_the_plus_one_bake(cd, ref):
    scales = [n for n in ref if n.endswith(".scale")]
    assert len(scales) == 130  # 28*4 DiT + 4*4 fusion + last.norm + txtmlp.0
    for name in scales:
        t = np.full(tuple(ref[name]["shape"]), 0.25, dtype=np.float32)
        out_name, out = cd.krea2_transform_tensor(name, t)
        assert out_name == name
        assert np.allclose(out, 1.25), f"{name} scale not +1 baked"


def test_non_scale_tensors_are_not_shifted(cd, ref):
    for name in ("blocks.0.attn.wq.weight", "txtmlp.1.bias", "txtfusion.projector.weight"):
        t = np.full(tuple(ref[name]["shape"]), 0.25, dtype=np.float32)
        _, out = cd.krea2_transform_tensor(name, t)
        assert np.allclose(out, 0.25), f"{name} was modified"


def test_adaln_table_is_reshaped_to_hidden_by_six(cd, ref):
    """dit_krea2_block reads scale_shift_table as [hidden, 6]; the mirror flattens it."""
    for i in (0, 13, 27):
        name = f"blocks.{i}.mod.lin"
        assert tuple(ref[name]["shape"]) == (36864,)
        t = np.arange(36864, dtype=np.float32)
        _, out = cd.krea2_transform_tensor(name, t)
        assert out.shape == (6, 6144)  # ggml ne = [6144, 6]
        assert np.array_equal(out[0], t[:6144])  # row-major: order preserved


def test_final_modulation_table_is_left_alone(cd, ref):
    t = np.zeros((2, 6144), dtype=np.float32)
    _, out = cd.krea2_transform_tensor("last.modulation.lin", t)
    assert out.shape == (2, 6144)


def test_gguf_architecture_tag_is_krea2(cd, tmp_path):
    w = cd.DiffusionGGUFWriter(tmp_path / "x.gguf", cd.ModelType.DIT, cd.ModelArch.KREA2, "q8_0")
    assert w._get_arch_name() == "krea2"


def test_default_config_matches_resolved_arch_facts(cd):
    cfg = cd.get_default_config(cd.ModelType.DIT, cd.ModelArch.KREA2)
    assert cfg["hidden_size"] == 6144
    assert cfg["depth"] == 28
    assert cfg["num_heads"] == 48
    assert cfg["patch_size"] == 2


# ---------------------------------------------------------------------------
# convert_model wiring
#
# The tests above exercise krea2_transform_tensor / krea2_keep_f32 directly. These
# drive convert_model end to end over a stub loader and a capturing writer, so the
# two lines in convert_model that actually apply the transform and the F32 flag are
# covered: delete the `if arch == ModelArch.KREA2:` block there and these go RED.
# ---------------------------------------------------------------------------

# One tensor per family that the transforms or the F32 policy touch, plus one that
# neither should touch. Real names, tiny shapes.
_STUB_TENSORS = {
    "blocks.0.prenorm.scale": np.array([0.5, -0.25], dtype=np.float32),
    "blocks.0.attn.qknorm.qnorm.scale": np.array([-0.75], dtype=np.float32),
    "blocks.0.mod.lin": np.arange(24, dtype=np.float32),
    "blocks.0.attn.wq.weight": np.full((4, 32), 0.5, dtype=np.float32),
    "blocks.0.mlp.gate.weight": np.full((4, 32), 0.25, dtype=np.float32),
    "txtmlp.0.scale": np.array([0.125], dtype=np.float32),
    "txtmlp.1.bias": np.array([2.0, 3.0], dtype=np.float32),
    "txtfusion.projector.weight": np.array([[1.0] * 12], dtype=np.float32),
    "last.norm.scale": np.array([-0.5], dtype=np.float32),
    "last.linear.weight": np.full((2, 32), 0.75, dtype=np.float32),
}


class _StubLoader:
    def __init__(self, path):
        pass

    def get_tensor_names(self):
        return list(_STUB_TENSORS)

    def get_tensor(self, name):
        return _STUB_TENSORS[name].copy()


class _CapturingWriter:
    """Stands in for DiffusionGGUFWriter, recording (name, tensor, keep_f32)."""

    instances = []

    def __init__(self, output_path, model_type, arch, output_type="f16"):
        self.arch = arch
        self.calls = []
        self.written = False
        _CapturingWriter.instances.append(self)

    def add_metadata(self, config):
        self.config = config

    def add_tensor(self, name, tensor, keep_f32=False):
        self.calls.append((name, tensor, keep_f32))

    def write(self):
        self.written = True


@pytest.fixture
def converted(cd, monkeypatch):
    """Run convert_model over the stub and return {name: (tensor, keep_f32)}."""
    _CapturingWriter.instances.clear()
    monkeypatch.setattr(cd, "SafeTensorsLoader", _StubLoader)
    monkeypatch.setattr(cd, "DiffusionGGUFWriter", _CapturingWriter)
    cd.convert_model(
        pathlib.Path("/nonexistent/krea2.safetensors"),
        pathlib.Path("/nonexistent/out.gguf"),
        cd.ModelType.DIT,
        cd.ModelArch.KREA2,
        output_type="q8_0",
    )
    writer = _CapturingWriter.instances[-1]
    assert writer.written
    return {name: (tensor, keep_f32) for name, tensor, keep_f32 in writer.calls}


def test_convert_model_writes_every_stub_tensor(converted):
    assert set(converted) == set(_STUB_TENSORS)


def test_convert_model_bakes_the_plus_one_on_the_way_to_the_writer(converted):
    """RED if convert_model stops calling krea2_transform_tensor."""
    for name in ("blocks.0.prenorm.scale", "blocks.0.attn.qknorm.qnorm.scale",
                 "txtmlp.0.scale", "last.norm.scale"):
        tensor, _ = converted[name]
        assert np.allclose(tensor, _STUB_TENSORS[name] + 1.0), f"{name} reached the writer unbaked"


def test_convert_model_reshapes_the_adaln_table(converted):
    tensor, _ = converted["blocks.0.mod.lin"]
    assert tensor.shape == (6, 4)
    assert np.array_equal(tensor.ravel(), _STUB_TENSORS["blocks.0.mod.lin"])


def test_convert_model_passes_the_keep_f32_flag(converted):
    """RED if convert_model stops calling krea2_keep_f32."""
    expected_f32 = {
        "blocks.0.prenorm.scale", "blocks.0.attn.qknorm.qnorm.scale", "blocks.0.mod.lin",
        "txtmlp.0.scale", "txtmlp.1.bias", "txtfusion.projector.weight",
        "last.norm.scale", "last.linear.weight",
    }
    actual_f32 = {name for name, (_, keep) in converted.items() if keep}
    assert actual_f32 == expected_f32


def test_convert_model_leaves_the_quantized_matmuls_untouched(converted):
    for name in ("blocks.0.attn.wq.weight", "blocks.0.mlp.gate.weight"):
        tensor, keep_f32 = converted[name]
        assert keep_f32 is False
        assert np.array_equal(tensor, _STUB_TENSORS[name])


def test_convert_model_does_not_transform_other_architectures(cd, monkeypatch):
    """The KREA2 guard must be a guard: Z-Image tensors go through unmodified."""
    _CapturingWriter.instances.clear()
    tensors = {"layers.0.attention_norm.weight": np.array([0.5], dtype=np.float32)}

    class _Loader(_StubLoader):
        def get_tensor_names(self):
            return list(tensors)

        def get_tensor(self, name):
            return tensors[name].copy()

    monkeypatch.setattr(cd, "SafeTensorsLoader", _Loader)
    monkeypatch.setattr(cd, "DiffusionGGUFWriter", _CapturingWriter)
    cd.convert_model(
        pathlib.Path("/nonexistent/z.safetensors"),
        pathlib.Path("/nonexistent/out.gguf"),
        cd.ModelType.DIT,
        cd.ModelArch.Z_IMAGE,
        output_type="q8_0",
    )
    calls = _CapturingWriter.instances[-1].calls
    assert len(calls) == 1
    _, tensor, keep_f32 = calls[0]
    assert keep_f32 is False
    assert np.array_equal(tensor, np.array([0.5], dtype=np.float32))


def test_unified_and_full_paths_refuse_krea2(cd, tmp_path):
    """Those paths bypass the transforms; they must fail loudly, not silently."""
    with pytest.raises(NotImplementedError):
        cd.convert_full_model(tmp_path / "in.safetensors", tmp_path / "out", cd.ModelArch.KREA2)
    with pytest.raises(NotImplementedError):
        cd.write_unified_gguf(tmp_path / "in.safetensors", tmp_path / "out.gguf", cd.ModelArch.KREA2)


# ---------------------------------------------------------------------------
# diffusion.krea2_distilled
#
# Turbo and Base are the same architecture ("krea2") and the same tensor names;
# only transformer/config.json's `is_distilled` tells them apart. The converter
# copies it into the GGUF so the C++ loader can pick 8 steps / no CFG (Turbo)
# vs 28 steps / CFG 4.5 / dynamic shift (Base). A MISSING key means Turbo --
# every krea2 GGUF converted before this key existed is a Turbo file.
# ---------------------------------------------------------------------------

def _write_config(dirpath, **fields):
    cfg = {"_class_name": "Krea2Transformer2DModel", "features": 6144, "layers": 28}
    cfg.update(fields)
    (dirpath / "config.json").write_text(json.dumps(cfg))


def test_read_distilled_from_base_config(cd, tmp_path):
    _write_config(tmp_path, is_distilled=False)
    assert cd.krea2_read_distilled(tmp_path / "diffusion_pytorch_model-00001-of-00006.safetensors") is False


def test_read_distilled_from_turbo_config(cd, tmp_path):
    _write_config(tmp_path, is_distilled=True)
    assert cd.krea2_read_distilled(tmp_path / "model.safetensors") is True


def test_read_distilled_is_none_without_a_config(cd, tmp_path):
    """No config.json and no is_distilled field: say nothing rather than guess."""
    assert cd.krea2_read_distilled(tmp_path / "model.safetensors") is None
    _write_config(tmp_path)
    assert cd.krea2_read_distilled(tmp_path / "model.safetensors") is None


def test_metadata_writes_the_distilled_kv(cd, tmp_path):
    for value in (True, False):
        w = cd.DiffusionGGUFWriter(tmp_path / f"x{value}.gguf", cd.ModelType.DIT,
                                   cd.ModelArch.KREA2, "q8_0")
        cfg = cd.get_default_config(cd.ModelType.DIT, cd.ModelArch.KREA2)
        cfg["krea2_distilled"] = value
        w.add_metadata(cfg)
        kv = w.writer.kv_data[0]
        assert "diffusion.krea2_distilled" in kv, "converter did not write the distilled KV"
        assert kv["diffusion.krea2_distilled"].value is value


def test_metadata_omits_the_kv_when_unknown(cd, tmp_path):
    """An absent config.json must leave the key out, so the file reads as Turbo."""
    w = cd.DiffusionGGUFWriter(tmp_path / "y.gguf", cd.ModelType.DIT, cd.ModelArch.KREA2, "q8_0")
    w.add_metadata(cd.get_default_config(cd.ModelType.DIT, cd.ModelArch.KREA2))
    assert "diffusion.krea2_distilled" not in w.writer.kv_data[0]


def test_metadata_kv_is_krea2_only(cd, tmp_path):
    """The key names a krea2 fact; it must not leak onto another architecture."""
    w = cd.DiffusionGGUFWriter(tmp_path / "z.gguf", cd.ModelType.DIT, cd.ModelArch.Z_IMAGE, "q8_0")
    cfg = cd.get_default_config(cd.ModelType.DIT, cd.ModelArch.Z_IMAGE)
    cfg["krea2_distilled"] = False
    w.add_metadata(cfg)
    assert "diffusion.krea2_distilled" not in w.writer.kv_data[0]


def test_convert_model_reads_is_distilled_from_the_checkpoint_dir(cd, monkeypatch, tmp_path):
    """End to end: config.json next to the safetensors reaches add_metadata."""
    for is_distilled in (True, False):
        _write_config(tmp_path, is_distilled=is_distilled)
        _CapturingWriter.instances.clear()
        monkeypatch.setattr(cd, "SafeTensorsLoader", _StubLoader)
        monkeypatch.setattr(cd, "DiffusionGGUFWriter", _CapturingWriter)
        cd.convert_model(
            tmp_path / "diffusion_pytorch_model.safetensors",
            tmp_path / "out.gguf",
            cd.ModelType.DIT,
            cd.ModelArch.KREA2,
            output_type="q8_0",
        )
        cfg = _CapturingWriter.instances[-1].config
        assert cfg["krea2_distilled"] is is_distilled


def test_comfy_prefix_and_scaled_weights(cd, monkeypatch):
    prefix = 'model.diffusion_model.'
    weights = {prefix + k: v for k, v in _STUB_TENSORS.items()}
    base = prefix + 'blocks.0.attn.wq.'
    weights[base + 'weight_scale'] = np.array(0.125, dtype=np.float32)
    weights[base + 'comfy_quant'] = np.frombuffer(
        b'{"format": "float8_e4m3fn"}', dtype=np.uint8)

    class Loader(_StubLoader):
        def get_tensor_names(self):
            return list(weights)

        def get_tensor(self, name):
            return weights[name].copy()

    monkeypatch.setattr(cd, 'SafeTensorsLoader', Loader)
    monkeypatch.setattr(cd, 'DiffusionGGUFWriter', _CapturingWriter)
    cd.convert_model(pathlib.Path('/nonexistent/comfy.safetensors'),
                     pathlib.Path('/nonexistent/out.gguf'),
                     cd.ModelType.DIT, cd.ModelArch.KREA2, source_prefix=prefix)
    writer = _CapturingWriter.instances[-1]
    emitted = {name: data for name, data, _ in writer.calls}
    assert writer.written
    assert set(emitted) == set(_STUB_TENSORS)
    np.testing.assert_array_equal(emitted['blocks.0.attn.wq.weight'],
                                  _STUB_TENSORS['blocks.0.attn.wq.weight'] * 0.125)


def test_failed_krea_read_never_writes_output(cd, monkeypatch):
    class Loader(_StubLoader):
        def get_tensor(self, name):
            raise ValueError('broken tensor')
    monkeypatch.setattr(cd, 'SafeTensorsLoader', Loader)
    monkeypatch.setattr(cd, 'DiffusionGGUFWriter', _CapturingWriter)
    with pytest.raises(RuntimeError):
        cd.convert_model(pathlib.Path('/nonexistent/broken.safetensors'),
                         pathlib.Path('/nonexistent/out.gguf'),
                         cd.ModelType.DIT, cd.ModelArch.KREA2)
    assert not _CapturingWriter.instances[-1].written
