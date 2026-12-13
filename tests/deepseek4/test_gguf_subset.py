"""gguf_subset.py: a layer subset cut out of an already converted GGUF (no checkpoint needed) must equal what the converter's --layers path writes
from the checkpoint, tensor for tensor (bytes) and key for key. Run: python -I -m pytest tests/deepseek4/test_gguf_subset.py"""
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
import make_tiny_checkpoint as mtc  # noqa: E402

PY = sys.executable
CONVERT = ROOT / "convert_hf_to_gguf.py"
SUBSET = HERE / "gguf_subset.py"


def convert(ck, out, *extra):
    r = subprocess.run([PY, "-I", str(CONVERT), str(ck), "--outfile", str(out), "--outtype", "q8_0", *extra], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]


def subset(src, out, spec):
    return subprocess.run([PY, "-I", str(SUBSET), str(src), str(out), "--layers", spec], capture_output=True, text=True, cwd=ROOT)


def tensors(path):
    return {t.name: (t.tensor_type, tuple(t.shape), bytes(np.asarray(t.data).tobytes())) for t in gguf.GGUFReader(str(path)).tensors}


def keys(path):
    rd = gguf.GGUFReader(str(path))
    # general.size_label is the converter's parameter-count label of what it wrote ("8x2.0M"); the source's label is kept (cosmetic, not read by the loader)
    return {k: f.contents() for k, f in rd.fields.items() if not k.startswith("GGUF.") and k != "general.size_label"}


@pytest.fixture(scope="module")
def full(tmp_path_factory):
    d = tmp_path_factory.mktemp("sub")
    ck = d / "ck"
    mtc.make_checkpoint(ck)
    out = d / "full.gguf"
    convert(ck, out)
    return ck, out, d


@pytest.mark.parametrize("spec", ["1-2", "0,2", "0-1"])
def test_subset_equals_converter_layers(full, spec):
    ck, src, d = full
    ref, got = d / f"ref-{spec}.gguf", d / f"got-{spec}.gguf"
    convert(ck, ref, "--layers", spec)
    r = subset(src, got, spec)
    assert r.returncode == 0, r.stderr[-2000:]
    assert tensors(got) == tensors(ref)
    assert keys(got) == keys(ref)


def test_subset_of_a_subset_composes_original_ids(full):
    ck, src, d = full
    mid, got, ref = d / "mid.gguf", d / "got-c.gguf", d / "ref-c.gguf"
    assert subset(src, mid, "0-2").returncode == 0
    assert subset(mid, got, "1-2").returncode == 0
    convert(ck, ref, "--layers", "1-2")
    assert keys(got) == keys(ref)
    assert tensors(got) == tensors(ref)


def test_subset_with_stage_blocks_refused_when_a_target_is_dropped(full, tmp_path):
    """convert --layers 0,2 --include-mtp and gguf_subset of an mtp GGUF both refuse (target layer 1 is gone), naming it."""
    ck, src, d = full
    srcm = tmp_path / "m.gguf"
    convert(ck, srcm, "--include-mtp")
    r = subprocess.run([PY, "-I", str(CONVERT), str(ck), "--outfile", str(tmp_path / "ref.gguf"), "--outtype", "q8_0", "--layers", "0,2", "--include-mtp"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "target layer 1" in (r.stderr + r.stdout)
    got = tmp_path / "got.gguf"
    r = subset(srcm, got, "0,2")
    assert r.returncode != 0 and "target layer 1" in (r.stderr + r.stdout) and not got.exists()


def test_subset_keeping_every_target_carries_stage_blocks(full, tmp_path):
    """--layers 0-2 keeps every DSpark target: the converter and gguf_subset agree byte for byte, stages included."""
    ck, src, d = full
    srcm, ref, got = tmp_path / "m.gguf", tmp_path / "ref.gguf", tmp_path / "got.gguf"
    convert(ck, srcm, "--include-mtp")
    convert(ck, ref, "--layers", "0-2", "--include-mtp")
    assert subset(srcm, got, "0-2").returncode == 0
    assert tensors(got) == tensors(ref)
    assert keys(got) == keys(ref)


@pytest.mark.parametrize("spec,msg", [("2,1", "ascending"), ("7", "out of range"), ("", "empty"), ("a-b", "invalid")])
def test_bad_specs_refused(full, tmp_path, spec, msg):
    ck, src, d = full
    out = tmp_path / "bad.gguf"
    r = subset(src, out, spec)
    assert r.returncode != 0 and msg in (r.stderr + r.stdout)
    assert not out.exists()


F16_RE = r"compressor\.(wkv|wgate)\.weight|indexer\.(wkv|wgate)\.weight|ffn_gate_inp\.weight"


def test_f16_tensors_only_changes_the_dtype_of_the_matching_f32_tensors(full):
    """--f16-tensors (Task 15): matching F32 tensors become F16 with the values the F16 rounding gives, every other tensor and every key is byte-identical"""
    ck, src, d = full
    out = d / "f16.gguf"
    r = subprocess.run([PY, "-I", str(SUBSET), str(src), str(out), "--f16-tensors", F16_RE], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-2000:]
    a, b = tensors(src), tensors(out)
    assert a.keys() == b.keys()
    import re
    n = 0
    for name, (ty, shape, data) in a.items():
        if ty == gguf.GGMLQuantizationType.F32 and re.search(F16_RE, name):
            n += 1
            assert b[name][0] == gguf.GGMLQuantizationType.F16 and b[name][1] == shape, name
            want = np.frombuffer(data, dtype=np.float32).astype(np.float16).tobytes()
            assert b[name][2] == want, name
        else:
            assert b[name] == (ty, shape, data), name
    assert n > 0
    ka, kb = keys(src), keys(out)
    kb.pop("deepseek4.original_layer_ids", None) if "deepseek4.original_layer_ids" not in ka else None   # the tool records the identity ids when the source has none
    assert ka == kb
