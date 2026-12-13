"""LTX-2.5 LoRA converter contract tests.

The merge in src/llama-ltx2.cpp looks every adapter tensor up by the
*exact* name the DiT GGUF registered at load time, so the converter's key map
is a hard contract. A key that maps to nothing, or to a name that does not
exist in the model, would be silently skipped by the merge and the adapter
would load with fewer pairs than it contains.

The names covered here come from the real Llama LTX-2.5 trainer output:
`diffusion_model.transformer_blocks.<N>.attn{1,2}.to_{q,k,v,out.0}`.
"""

import importlib.util
import pathlib
import subprocess
import sys

import numpy as np
import pytest

from safetensors.numpy import save_file

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_CONVERTER = _ROOT / "scripts" / "convert-lora.py"

# The exact adaptable projections ltx2_load registers, with their input and
# output widths on the shipped 22B checkpoint. Shape is part of the contract:
# the converter writes PEFT tensors verbatim, and the merge requires A [in,
# rank] and B [rank, out] in GGUF order, which is what reversing those
# row-major shapes produces.
LTX25_PROJECTIONS = [
    ("attn1", "to_q", 4096, 4096),
    ("attn1", "to_k", 4096, 4096),
    ("attn1", "to_v", 4096, 4096),
    ("attn1", "to_out.0", 4096, 4096),
    ("attn2", "to_q", 4096, 4096),
    ("attn2", "to_k", 8192, 4096),
    ("attn2", "to_v", 8192, 4096),
    ("attn2", "to_out.0", 4096, 4096),
]


def _load_converter():
    sys.path.insert(0, str(_ROOT / "gguf-py"))
    spec = importlib.util.spec_from_file_location("convert_lora_ltx25", _CONVERTER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def cl():
    return _load_converter()


def _key(block, module, projection, half):
    return (
        f"diffusion_model.transformer_blocks.{block}.{module}.{projection}.lora_{half}.weight"
    )


def test_trainer_prefix_is_stripped(cl):
    key = "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight"
    target, suffix = cl.ltx25_lora_target(key)
    assert target == "transformer_blocks.0.attn1.to_q.weight"
    assert suffix == ".lora_a"


def test_every_trained_projection_maps(cl):
    """The real trainer targets attn1 and attn2 across all 48 blocks."""
    for block in range(48):
        for module, projection, _, _ in LTX25_PROJECTIONS:
            target, suffix = cl.ltx25_lora_target(_key(block, module, projection, "A"))
            assert target == f"transformer_blocks.{block}.{module}.{projection}.weight"
            assert suffix == ".lora_a"


def test_unknown_projection_is_rejected(cl):
    with pytest.raises(ValueError, match="to_gate_logits"):
        cl.ltx25_lora_target(
            "diffusion_model.transformer_blocks.0.attn1.to_gate_logits.lora_A.weight"
        )


def test_unknown_module_is_rejected(cl):
    with pytest.raises(ValueError, match="audio_to_video_attn"):
        cl.ltx25_lora_target(
            "diffusion_model.transformer_blocks.0.audio_to_video_attn.to_q.lora_A.weight"
        )


def test_non_block_key_is_rejected(cl):
    with pytest.raises(ValueError, match="transformer block"):
        cl.ltx25_lora_target("diffusion_model.patchify_proj.lora_A.weight")


def _write_mini_lora(path, rank=4):
    """A 2-pair trainer-style LoRA: A is [rank, in], B is [out, rank]."""
    rng = np.random.default_rng(0)
    tensors = {}
    for block, (module, projection, in_f, out_f) in enumerate(LTX25_PROJECTIONS[:2]):
        stem = f"diffusion_model.transformer_blocks.{block}.{module}.{projection}"
        tensors[stem + ".lora_A.weight"] = rng.standard_normal((rank, in_f), dtype=np.float32)
        tensors[stem + ".lora_B.weight"] = rng.standard_normal((out_f, rank), dtype=np.float32)
    save_file(tensors, str(path))
    return tensors


def _convert(inp, out, *extra):
    return subprocess.run(
        [sys.executable, str(_CONVERTER), "--arch", "ltx25",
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
    assert _str("lora.base_arch") == "ltx2.5"
    assert kv["lora.rank"].parts[kv["lora.rank"].data[0]][0] == 4
    assert kv["lora.alpha"].parts[kv["lora.alpha"].data[0]][0] == pytest.approx(4.0)

    names = {t.name for t in reader.tensors}
    expected = {
        "transformer_blocks.0.attn1.to_q.weight.lora_a",
        "transformer_blocks.0.attn1.to_q.weight.lora_b",
        "transformer_blocks.1.attn1.to_k.weight.lora_a",
        "transformer_blocks.1.attn1.to_k.weight.lora_b",
    }
    assert names == expected


def test_unpaired_half_is_rejected(tmp_path):
    """The merge pairs by name; a lone half would convert and then be skipped."""
    src = tmp_path / "unpaired.safetensors"
    dst = tmp_path / "unpaired.gguf"
    tensors = _write_mini_lora(src)
    del tensors["diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight"]
    save_file(tensors, str(src))

    r = _convert(src, dst)
    assert r.returncode != 0
    assert "only one of lora_A/lora_B" in (r.stdout + r.stderr)
    assert not dst.exists(), "a failed conversion must not leave a partial GGUF"


def test_mixed_rank_is_rejected(tmp_path):
    src = tmp_path / "mixed.safetensors"
    dst = tmp_path / "mixed.gguf"
    tensors = _write_mini_lora(src)
    stem = "diffusion_model.transformer_blocks.0.attn1.to_q"
    tensors[stem + ".lora_A.weight"] = np.zeros((8, 4096), dtype=np.float32)
    tensors[stem + ".lora_B.weight"] = np.zeros((4096, 8), dtype=np.float32)
    save_file(tensors, str(src))

    r = _convert(src, dst)
    assert r.returncode != 0
    assert "more than one rank" in (r.stdout + r.stderr)
