"""Qwen4-35B-A3B vision tower -> mmproj GGUF.

The converter class is Qwen4VisionModel (registered for Qwen4MoeForConditionalGeneration next to the text class Qwen4ExpTextModel). No real weights:
a checkpoint with EXACTLY the 333 `model.visual.*` names of the real index is written at a tiny size (random float32 data), and the converter runs on it.
  * the 333 names of tests/fixtures/qwen4-35b-a3b-index-names.json map to 334 GGUF tensors (the Conv3d patch embedding is split into two Conv2d kernels)
  * projector type qwen4vl_merger, ViT sizes, the preprocessor's pixel limits and the mean / std are written
  * the merger and the patch kernels land where the clip loader reads them (mm.0, mm.2, v.post_ln, v.patch_embd[.1])
  * unsupported variants (axial theta other than 10000, deepstack, a non-tanh GELU) are refused instead of converted wrongly
Run: python3 -m pytest tests/test_convert_qwen4_vision.py   (needs torch, numpy, safetensors)
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(ROOT))

import gguf  # noqa: E402

FIXTURE = HERE / "fixtures" / "qwen4-35b-a3b-index-names.json"
DEPTH, HID, FF, HEADS, OUT, NPOS, PATCH = 2, 32, 48, 2, 24, 16, 4


def visual_names(depth: int) -> list[str]:
    names = ["model.visual.patch_embed.proj.weight", "model.visual.patch_embed.proj.bias", "model.visual.pos_embed.weight"]
    for i in range(depth):
        for t in ("attn.qkv.weight", "attn.qkv.bias", "attn.proj.weight", "attn.proj.bias", "mlp.linear_fc1.weight", "mlp.linear_fc1.bias",
                  "mlp.linear_fc2.weight", "mlp.linear_fc2.bias", "norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"):
            names.append(f"model.visual.blocks.{i}.{t}")
    for t in ("norm.weight", "norm.bias", "linear_fc1.weight", "linear_fc1.bias", "linear_fc2.weight", "linear_fc2.bias"):
        names.append(f"model.visual.merger.{t}")
    return names


def shape_of(name: str) -> tuple[int, ...]:
    m = 4 * HID
    return {
        "patch_embed.proj.weight": (HID, 3, 2, PATCH, PATCH), "patch_embed.proj.bias": (HID,), "pos_embed.weight": (NPOS, HID),
        "attn.qkv.weight": (3 * HID, HID), "attn.qkv.bias": (3 * HID,), "attn.proj.weight": (HID, HID), "attn.proj.bias": (HID,),
        "mlp.linear_fc1.weight": (FF, HID), "mlp.linear_fc1.bias": (FF,), "mlp.linear_fc2.weight": (HID, FF), "mlp.linear_fc2.bias": (HID,),
        "norm1.weight": (HID,), "norm1.bias": (HID,), "norm2.weight": (HID,), "norm2.bias": (HID,),
        "merger.norm.weight": (HID,), "merger.norm.bias": (HID,), "merger.linear_fc1.weight": (m, m), "merger.linear_fc1.bias": (m,),
        "merger.linear_fc2.weight": (OUT, m), "merger.linear_fc2.bias": (OUT,),
    }[re.sub(r"^model\.visual\.(blocks\.\d+\.)?", "", name)]


import re  # noqa: E402


def write_ck(d: pathlib.Path, rope=None, deepstack=None, act="gelu_pytorch_tanh") -> pathlib.Path:
    from safetensors.numpy import save_file
    rng = np.random.default_rng(3)
    d.mkdir(parents=True, exist_ok=True)
    save_file({n: rng.normal(0, 0.1, shape_of(n)).astype(np.float32) for n in visual_names(DEPTH)}, str(d / "model.safetensors"))
    vc = dict(depth=DEPTH, hidden_size=HID, intermediate_size=FF, num_heads=HEADS, out_hidden_size=OUT, num_position_embeddings=NPOS, patch_size=PATCH,
              temporal_patch_size=2, spatial_merge_size=2, in_channels=3, hidden_act=act, deepstack_visual_indexes=deepstack or [],
              model_type="qwen4_moe_vision")
    if rope is not None:
        vc["rope_parameters"] = rope
    (d / "config.json").write_text(json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe",
        "image_token_id": 248056, "text_config": {"hidden_size": OUT, "rms_norm_eps": 1e-6}, "vision_config": vc}))
    (d / "preprocessor_config.json").write_text(json.dumps({"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": PATCH,
        "temporal_patch_size": 2, "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5]}))
    return d


def convert(ck: pathlib.Path, out: pathlib.Path):
    import subprocess
    r = subprocess.run([sys.executable, "-P", str(ROOT / "convert_hf_to_gguf.py"), "--mmproj", "--outfile", str(out), "--outtype", "f32", str(ck)],
                       capture_output=True, text=True, cwd=ROOT)
    return r


@pytest.fixture(scope="module")
def mm(tmp_path_factory):
    d = tmp_path_factory.mktemp("q4v")
    r = convert(write_ck(d / "ck"), d / "mmproj.gguf")
    assert r.returncode == 0, r.stderr[-3000:]
    return gguf.GGUFReader(str(d / "mmproj.gguf"))


def test_the_visual_names_of_the_fixture_are_the_real_333_names():
    real = [n for n in json.loads(FIXTURE.read_text())["names"] if n.startswith("model.visual.")]
    assert len(real) == 333
    assert len(visual_names(27)) == 333 and sorted(visual_names(27)) == sorted(real)


def test_tensor_count_is_the_visual_names_plus_the_split_patch_kernel(mm):
    assert len(mm.tensors) == len(visual_names(DEPTH)) + 1


def test_projector_type_and_vit_hparams(mm):
    f = mm.fields
    assert f["clip.projector_type"].contents() == "qwen4vl_merger"
    assert f["clip.vision.embedding_length"].contents() == HID
    assert f["clip.vision.feed_forward_length"].contents() == FF
    assert f["clip.vision.block_count"].contents() == DEPTH
    assert f["clip.vision.attention.head_count"].contents() == HEADS
    assert f["clip.vision.patch_size"].contents() == PATCH
    assert f["clip.vision.spatial_merge_size"].contents() == 2
    assert f["clip.vision.projection_dim"].contents() == OUT
    assert f["clip.vision.image_size"].contents() == int(NPOS ** 0.5) * PATCH      # the learned grid is 4 x 4 patches
    assert f["clip.vision.image_min_pixels"].contents() == 65536 and f["clip.vision.image_max_pixels"].contents() == 16777216
    assert list(f["clip.vision.image_mean"].contents()) == [0.5] * 3 and list(f["clip.vision.image_std"].contents()) == [0.5] * 3


def test_merger_and_patch_tensors_land_where_the_clip_loader_reads_them(mm):
    t = {x.name: tuple(int(v) for v in x.shape) for x in mm.tensors}
    m = 4 * HID
    assert t["mm.0.weight"] == (m, m) and t["mm.0.bias"] == (m,)           # merger.linear_fc1
    assert t["mm.2.weight"] == (m, OUT) and t["mm.2.bias"] == (OUT,)       # merger.linear_fc2
    assert t["v.post_ln.weight"] == (HID,) and t["v.post_ln.bias"] == (HID,)   # merger.norm: LayerNorm of the per-patch hidden, before the 2 x 2 merge
    assert t["v.patch_embd.weight"] == (PATCH, PATCH, 3, HID) and t["v.patch_embd.weight.1"] == t["v.patch_embd.weight"]
    assert t["v.position_embd.weight"] == (HID, NPOS)
    assert "v.deepstack" not in " ".join(t)


def test_patch_kernel_is_split_along_the_temporal_axis(mm, tmp_path):
    from safetensors.numpy import load_file
    ck = write_ck(tmp_path / "ck")
    w = load_file(str(ck / "model.safetensors"))["model.visual.patch_embed.proj.weight"]       # [HID, 3, 2, P, P]
    out = tmp_path / "m.gguf"
    assert convert(ck, out).returncode == 0
    r = gguf.GGUFReader(str(out))
    got = {x.name: np.array(x.data).reshape(tuple(reversed([int(v) for v in x.shape]))) for x in r.tensors if x.name.startswith("v.patch_embd.weight")}
    np.testing.assert_array_equal(got["v.patch_embd.weight"], w[:, :, 0])
    np.testing.assert_array_equal(got["v.patch_embd.weight.1"], w[:, :, 1])
    # RED control: the two frames of a real checkpoint differ, so a converter that wrote frame 0 twice would fail the second assertion
    assert not np.array_equal(w[:, :, 0], w[:, :, 1])


@pytest.mark.parametrize("kw, why", [
    (dict(rope={"rope_type": "axial", "rope_theta": 5000.0}), "theta"),
    (dict(rope={"rope_type": "default", "rope_theta": 10000.0}), "rope type"),
    (dict(deepstack=[3]), "deepstack"),
    (dict(act="gelu"), "gelu variant"),
])
def test_unsupported_variants_are_refused(tmp_path, kw, why):
    r = convert(write_ck(tmp_path / "ck", **kw), tmp_path / "m.gguf")
    assert r.returncode != 0, f"a {why} variant was converted silently"
    assert not (tmp_path / "m.gguf").exists()
