"""Krea-2 LoRA key -> GGUF tensor mapping coverage tests.

`llama_lora_apply` (src/llama-lora.cpp) looks the merge target up by
the *exact* name the krea2 DiT registered at load time, so the converter's key
map is a hard contract: every key of a real krea2 LoRA must map onto a tensor
that exists in the krea2 GGUF, the map must be injective, and any key it does
not know must be a loud error rather than a silent drop (a silently dropped key
is a LoRA that loads, reports success and changes nothing).

Two naming families are covered, both against key lists dumped from the real
adapters:
  * PEFT/diffusers  (tests/fixtures/krea2-lora-peft-keys.json, 528 keys =
    264 pairs, from krea/Krea-2-LoRA-retroanime) -- diffusers *module attribute*
    names, which differ from the checkpoint names our GGUF stores.
  * ComfyUI         (tests/fixtures/krea2-lora-comfy-keys.json, 512 keys =
    256 pairs, from krea2_identity_edit_v1_2_r64) -- checkpoint names already,
    behind a `diffusion_model.` prefix.

Targets are cross-checked against tests/fixtures/krea2-tensors.json, the real
432-tensor krea2 reference dump, so a typo in the map cannot pass.
"""

import importlib.util
import json
import pathlib
import subprocess
import sys

import numpy as np
import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CONVERTER = _ROOT / "scripts" / "convert-lora.py"
_PEFT_KEYS = _ROOT / "tests" / "fixtures" / "krea2-lora-peft-keys.json"
_COMFY_KEYS = _ROOT / "tests" / "fixtures" / "krea2-lora-comfy-keys.json"
_MODEL_TENSORS = _ROOT / "tests" / "fixtures" / "krea2-tensors.json"


def _load_converter():
    # convert-lora.py imports the in-tree gguf-py, which is not installed.
    sys.path.insert(0, str(_ROOT / "gguf-py"))
    spec = importlib.util.spec_from_file_location("convert_lora", _CONVERTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cl():
    return _load_converter()


@pytest.fixture(scope="module")
def peft_keys():
    with open(_PEFT_KEYS) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def comfy_keys():
    with open(_COMFY_KEYS) as f:
        return json.load(f)


@pytest.fixture(scope="module")
def model_tensors():
    with open(_MODEL_TENSORS) as f:
        return set(json.load(f))


def _map_all(cl, keys):
    """Map every key; returns {(target, suffix): [source keys]}."""
    emitted = {}
    for key in keys:
        target, suffix = cl.krea2_lora_target(key)
        emitted.setdefault((target, suffix), []).append(key)
    return emitted


# --- fixtures are the real adapters -----------------------------------------


def test_fixtures_are_the_full_key_dumps(peft_keys, comfy_keys):
    assert len(peft_keys) == 528  # 264 lora_A/lora_B pairs
    assert len(comfy_keys) == 512  # 256 lora_A/lora_B pairs


# --- PEFT / diffusers family ------------------------------------------------


def test_every_peft_key_maps(cl, peft_keys):
    unmapped = []
    for key in peft_keys:
        try:
            cl.krea2_lora_target(key)
        except ValueError as e:
            unmapped.append((key, str(e)))
    assert unmapped == [], f"{len(unmapped)} unmapped PEFT keys: {unmapped[:8]}"


def test_peft_mapping_is_injective_and_complete(cl, peft_keys):
    emitted = _map_all(cl, peft_keys)
    collisions = {k: v for k, v in emitted.items() if len(v) > 1}
    assert not collisions, f"two LoRA keys map to one target: {collisions}"
    assert len(emitted) == 528

    targets = {t for t, _ in emitted}
    assert len(targets) == 264, "expected 264 distinct merge targets"
    for target in targets:
        assert (target, ".lora_a") in emitted, f"{target} has no A half"
        assert (target, ".lora_b") in emitted, f"{target} has no B half"


def test_peft_targets_exist_in_the_krea2_model(cl, peft_keys, model_tensors):
    missing = sorted({cl.krea2_lora_target(k)[0] for k in peft_keys} - model_tensors)
    assert missing == [], f"targets absent from the krea2 GGUF: {missing}"


def test_peft_rename_table(cl):
    """The Phase E rename table, verbatim, plus the head/embed entries."""
    cases = {
        "transformer.transformer_blocks.3.attn.to_q": "blocks.3.attn.wq.weight",
        "transformer.transformer_blocks.3.attn.to_k": "blocks.3.attn.wk.weight",
        "transformer.transformer_blocks.3.attn.to_v": "blocks.3.attn.wv.weight",
        "transformer.transformer_blocks.3.attn.to_gate": "blocks.3.attn.gate.weight",
        "transformer.transformer_blocks.3.attn.to_out.0": "blocks.3.attn.wo.weight",
        "transformer.transformer_blocks.3.ff.gate": "blocks.3.mlp.gate.weight",
        "transformer.transformer_blocks.3.ff.up": "blocks.3.mlp.up.weight",
        "transformer.transformer_blocks.3.ff.down": "blocks.3.mlp.down.weight",
        "transformer.text_fusion.layerwise_blocks.1.attn.to_q":
            "txtfusion.layerwise_blocks.1.attn.wq.weight",
        "transformer.text_fusion.layerwise_blocks.1.ff.down":
            "txtfusion.layerwise_blocks.1.mlp.down.weight",
        "transformer.text_fusion.refiner_blocks.0.attn.to_out.0":
            "txtfusion.refiner_blocks.0.attn.wo.weight",
        "transformer.text_fusion.projector": "txtfusion.projector.weight",
        "transformer.img_in": "first.weight",
        "transformer.final_layer.linear": "last.linear.weight",
        "transformer.time_embed.linear_1": "tmlp.0.weight",
        "transformer.time_embed.linear_2": "tmlp.2.weight",
        "transformer.time_mod_proj": "tproj.1.weight",
        "transformer.txt_in.linear_1": "txtmlp.1.weight",
        "transformer.txt_in.linear_2": "txtmlp.3.weight",
    }
    for stem, expected in cases.items():
        assert cl.krea2_lora_target(stem + ".lora_A.weight") == (expected, ".lora_a")
        assert cl.krea2_lora_target(stem + ".lora_B.weight") == (expected, ".lora_b")


# --- ComfyUI family ---------------------------------------------------------


def test_every_comfy_key_maps(cl, comfy_keys):
    unmapped = []
    for key in comfy_keys:
        try:
            cl.krea2_lora_target(key)
        except ValueError as e:
            unmapped.append((key, str(e)))
    assert unmapped == [], f"{len(unmapped)} unmapped ComfyUI keys: {unmapped[:8]}"


def test_comfy_mapping_is_injective_and_complete(cl, comfy_keys):
    emitted = _map_all(cl, comfy_keys)
    collisions = {k: v for k, v in emitted.items() if len(v) > 1}
    assert not collisions, f"two LoRA keys map to one target: {collisions}"
    assert len(emitted) == 512
    targets = {t for t, _ in emitted}
    assert len(targets) == 256
    for target in targets:
        assert (target, ".lora_a") in emitted
        assert (target, ".lora_b") in emitted


def test_comfy_targets_exist_in_the_krea2_model(cl, comfy_keys, model_tensors):
    missing = sorted({cl.krea2_lora_target(k)[0] for k in comfy_keys} - model_tensors)
    assert missing == [], f"targets absent from the krea2 GGUF: {missing}"


def test_comfy_prefix_strip_is_the_whole_rename(cl):
    assert cl.krea2_lora_target(
        "diffusion_model.blocks.7.mlp.up.lora_A.weight"
    ) == ("blocks.7.mlp.up.weight", ".lora_a")
    assert cl.krea2_lora_target(
        "diffusion_model.txtfusion.refiner_blocks.1.attn.wo.lora_B.weight"
    ) == ("txtfusion.refiner_blocks.1.attn.wo.weight", ".lora_b")


# --- krea2 invariants -------------------------------------------------------


def test_no_target_is_a_norm_scale_or_a_bias(cl, peft_keys, comfy_keys):
    """GGUF `.scale` tensors are pre-baked 1+w and there are no transformer
    biases to adapt, so a LoRA must never target either."""
    for key in list(peft_keys) + list(comfy_keys):
        target, _ = cl.krea2_lora_target(key)
        assert not target.endswith(".scale"), target
        assert not target.endswith(".bias"), target
        assert target.endswith(".weight"), target


# --- unknown keys are errors, never silent drops ----------------------------


@pytest.mark.parametrize("key", [
    "transformer.transformer_blocks.3.attn.to_nonsense.lora_A.weight",
    "transformer.mystery_module.lora_B.weight",
    "unet.down_blocks.0.attn.to_q.lora_A.weight",
    "transformer.transformer_blocks.3.norm1.lora_A.weight",
    "diffusion_model.blocks.7.mlp.sideways.lora_A.weight",
    "transformer.transformer_blocks.3.attn.to_q.weight",   # no LoRA half
    "transformer.transformer_blocks.3.attn.to_q.alpha",    # PEFT alpha scalar
])
def test_unknown_key_is_an_error(cl, key):
    with pytest.raises(ValueError):
        cl.krea2_lora_target(key)


# --- end to end: KVs, tensor names and the transpose convention -------------


def _write_mini_lora(path, rank=4):
    """A 2-pair PEFT-style LoRA: A is [rank, in], B is [out, rank]."""
    from safetensors.numpy import save_file
    rng = np.random.default_rng(0)
    tensors = {}
    for stem, in_f, out_f in [
        ("transformer.transformer_blocks.0.attn.to_q", 6144, 6144),
        ("transformer.img_in", 64, 6144),
    ]:
        tensors[stem + ".lora_A.weight"] = rng.standard_normal((rank, in_f), dtype=np.float32)
        tensors[stem + ".lora_B.weight"] = rng.standard_normal((out_f, rank), dtype=np.float32)
    save_file(tensors, str(path))
    return tensors


def _convert(inp, out, *extra):
    return subprocess.run(
        [sys.executable, str(_CONVERTER), "--arch", "krea2",
         "--input", str(inp), "--output", str(out), *extra],
        capture_output=True, text=True,
    )


def test_end_to_end_writes_loader_ready_gguf(tmp_path):
    sys.path.insert(0, str(_ROOT / "gguf-py"))
    from gguf import GGUFReader

    src = tmp_path / "mini.safetensors"
    dst = tmp_path / "mini.gguf"
    _write_mini_lora(src)
    r = _convert(src, dst)
    assert r.returncode == 0, r.stdout + r.stderr

    reader = GGUFReader(str(dst))
    kv = {f.name: f for f in reader.fields.values()}

    def _str(name):
        return str(bytes(kv[name].parts[kv[name].data[0]]), encoding="utf-8")

    assert _str("general.architecture") == "lora"
    assert _str("lora.base_arch") == "krea2"
    assert kv["lora.rank"].parts[kv["lora.rank"].data[0]][0] == 4
    assert kv["lora.alpha"].parts[kv["lora.alpha"].data[0]][0] == pytest.approx(4.0)
    assert "lora.in_context" not in kv

    shapes = {t.name: list(t.shape) for t in reader.tensors}
    # ggml order: A is [in, rank], B is [rank, out] -- what llama_lora_apply
    # reads as A->ne[0]=in / A->ne[1]=rank and B->ne[0]=rank / B->ne[1]=out.
    assert shapes["blocks.0.attn.wq.weight.lora_a"] == [6144, 4]
    assert shapes["blocks.0.attn.wq.weight.lora_b"] == [4, 6144]
    assert shapes["first.weight.lora_a"] == [64, 4]
    assert shapes["first.weight.lora_b"] == [4, 6144]
    assert len(shapes) == 4


def test_in_context_flag_sets_the_kv(tmp_path):
    sys.path.insert(0, str(_ROOT / "gguf-py"))
    from gguf import GGUFReader

    src = tmp_path / "mini.safetensors"
    dst = tmp_path / "mini-ic.gguf"
    _write_mini_lora(src)
    r = _convert(src, dst, "--in-context")
    assert r.returncode == 0, r.stdout + r.stderr

    reader = GGUFReader(str(dst))
    kv = {f.name: f for f in reader.fields.values()}
    assert bool(kv["lora.in_context"].parts[kv["lora.in_context"].data[0]][0]) is True


def test_unknown_key_fails_the_whole_conversion(tmp_path):
    from safetensors.numpy import save_file

    src = tmp_path / "bad.safetensors"
    dst = tmp_path / "bad.gguf"
    tensors = _write_mini_lora(src)
    tensors["transformer.who_knows.lora_A.weight"] = np.zeros((4, 8), dtype=np.float32)
    tensors["transformer.who_knows.lora_B.weight"] = np.zeros((8, 4), dtype=np.float32)
    save_file(tensors, str(src))

    r = _convert(src, dst)
    assert r.returncode != 0
    assert "who_knows" in (r.stdout + r.stderr)
    assert not dst.exists(), "a failed conversion must not leave a partial GGUF"


def test_mixed_rank_is_rejected(tmp_path):
    """One lora.rank KV describes the whole adapter, and the merge scales every
    pair by alpha/rank, so a mixed-rank file must not convert silently."""
    from safetensors.numpy import save_file

    src = tmp_path / "mixed.safetensors"
    dst = tmp_path / "mixed.gguf"
    tensors = _write_mini_lora(src)
    tensors["transformer.transformer_blocks.1.ff.up.lora_A.weight"] = np.zeros((8, 6144), dtype=np.float32)
    tensors["transformer.transformer_blocks.1.ff.up.lora_B.weight"] = np.zeros((16384, 8), dtype=np.float32)
    save_file(tensors, str(src))

    r = _convert(src, dst)
    assert r.returncode != 0
    assert "more than one rank" in (r.stdout + r.stderr)
