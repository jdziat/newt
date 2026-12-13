"""Converter tests for DeepseekV4ForCausalLM (Task 3). Run: /tmp/dsv4venv/bin/python -I -m pytest tests/deepseek4/test_convert.py"""
from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import gguf  # noqa: E402
from gguf.constants import GGMLQuantizationType as QT  # noqa: E402

import make_tiny_checkpoint as mtc  # noqa: E402
import ref_ops  # noqa: E402

PY = sys.executable
CONVERT = ROOT / "convert_hf_to_gguf.py"


# --------------------------------------------------------------------------------------- helpers

def read_safetensors(path: Path) -> dict[str, tuple[str, list[int], bytes]]:
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in header.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            out[k] = (v["dtype"], v["shape"], f.read(b - a))
    return out


def hf_tensor(ck: Path, name: str) -> tuple[str, list[int], bytes]:
    wm = json.loads((ck / "model.safetensors.index.json").read_text())["weight_map"]
    return read_safetensors(ck / wm[name])[name]


def as_torch(dt: str, shape, raw: bytes) -> torch.Tensor:
    if dt == "F32":
        return torch.from_numpy(np.frombuffer(raw, np.float32).copy()).reshape(shape)
    if dt == "BF16":
        return torch.from_numpy(np.frombuffer(raw, np.int16).copy()).view(torch.bfloat16).reshape(shape).float()
    if dt == "F8_E4M3":
        return torch.from_numpy(np.frombuffer(raw, np.uint8).copy()).view(torch.float8_e4m3fn).reshape(shape).float()
    if dt == "F8_E8M0":  # raw byte b -> 2**(b-127), decoded here independently of the converter
        return torch.pow(2.0, torch.from_numpy(np.frombuffer(raw, np.uint8).astype(np.int32)).float() - 127.0).reshape(shape)
    if dt in ("I8", "U8"):
        return torch.from_numpy(np.frombuffer(raw, np.uint8).copy()).reshape(shape)
    raise AssertionError(dt)


def run_convert(ck: Path, out: Path, *extra: str):
    r = subprocess.run([PY, "-I", str(CONVERT), str(ck), "--outfile", str(out), *extra],
                       capture_output=True, text=True, cwd=ROOT)
    return r


def load_gguf(path: Path):
    return gguf.GGUFReader(str(path))


def gguf_tensor(rd, name):
    for t in rd.tensors:
        if t.name == name:
            return t
    raise KeyError(name)


def registry_names() -> set[str]:
    names = set()
    for line in (HERE / "gguf_names.txt").read_text().splitlines():
        if line.startswith("tensor "):
            names.add(line.split(" ", 1)[1])
    return names


def registry_matches(gguf_name: str, reg: set[str]) -> bool:
    base = re.sub(r"\.(weight|bias)$", "", gguf_name)
    base = re.sub(r"^blk\.\d+\.", "blk.%d.", base)
    return base in reg


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    d = tmp_path_factory.mktemp("tiny")
    ck = d / "ck"
    cfg, wm = mtc.make_checkpoint(ck)
    return ck, cfg, wm


@pytest.fixture(scope="module")
def converted_q8(tiny, tmp_path_factory):
    ck, cfg, wm = tiny
    out = tmp_path_factory.mktemp("o_q8") / "tiny-q8.gguf"
    r = run_convert(ck, out, "--outtype", "q8_0")
    assert r.returncode == 0, r.stderr[-3000:]
    return out, r


@pytest.fixture(scope="module")
def converted_f32(tiny, tmp_path_factory):
    ck, cfg, wm = tiny
    out = tmp_path_factory.mktemp("o_f32") / "tiny-f32.gguf"
    r = run_convert(ck, out, "--outtype", "f32")
    assert r.returncode == 0, r.stderr[-3000:]
    return out


# --------------------------------------------------------------------------------------- tests

def test_mxfp4_roundtrip_exact(tiny, converted_q8):
    """Experts stay MXFP4: dequantizing the GGUF tensor with ggml's MXFP4 formula equals ref_ops.dequant_fp4 exactly."""
    ck, cfg, wm = tiny
    out, _ = converted_q8
    rd = load_gguf(out)
    n_exp = cfg["n_routed_experts"]
    for bid in range(mtc.N_LAYERS):
        for hf_kind, gg in (("w1", "ffn_gate_exps"), ("w3", "ffn_up_exps"), ("w2", "ffn_down_exps")):
            t = gguf_tensor(rd, f"blk.{bid}.{gg}.weight")
            assert t.tensor_type == QT.MXFP4
            assert list(t.shape)[::-1][0] == n_exp or t.shape[-1] == n_exp  # ne = [in, out, E]
            got = gguf.quants.dequantize(np.asarray(t.data), QT.MXFP4)
            assert got.shape[0] == n_exp
            for e in range(n_exp):
                dt, shp, raw = hf_tensor(ck, f"layers.{bid}.ffn.experts.{e}.{hf_kind}.weight")
                sdt, sshp, sraw = hf_tensor(ck, f"layers.{bid}.ffn.experts.{e}.{hf_kind}.scale")
                ref = ref_ops.dequant_fp4(as_torch(dt, shp, raw), as_torch(sdt, sshp, sraw)).numpy()
                assert got[e].shape == ref.shape
                # `+ 0.0` folds -0.0 into +0.0: ggml's int8 table has no negative zero, values are otherwise identical
                assert np.array_equal(got[e] + np.float32(0.0), ref + np.float32(0.0)), (bid, hf_kind, e)


def test_mxfp4_bytes_are_a_pure_relayout(tiny, converted_q8):
    """No requantization: the multiset of nibbles and the scale bytes of every block are unchanged."""
    ck, cfg, wm = tiny
    out, _ = converted_q8
    t = gguf_tensor(load_gguf(out), "blk.1.ffn_gate_exps.weight")
    raw = np.asarray(t.data).reshape(cfg["n_routed_experts"], cfg["moe_intermediate_size"], -1, 17)
    dt, shp, packed = hf_tensor(ck, "layers.1.ffn.experts.3.w1.weight")
    _, _, sc = hf_tensor(ck, "layers.1.ffn.experts.3.w1.scale")
    hf_nib = np.frombuffer(packed, np.uint8).reshape(shp)
    hf_nib = np.stack([hf_nib & 15, hf_nib >> 4], -1).reshape(shp[0], -1, 32)
    qs = raw[3, :, :, 1:]
    gg_nib = np.concatenate([qs & 15, qs >> 4], -1)
    assert np.array_equal(np.sort(hf_nib, -1), np.sort(gg_nib, -1))
    assert np.array_equal(raw[3, :, :, 0], np.frombuffer(sc, np.uint8).reshape(raw.shape[1], -1))


def test_fp8_to_q8_within_tolerance(tiny, converted_q8):
    ck, cfg, wm = tiny
    out, _ = converted_q8
    rd = load_gguf(out)
    checks = [("layers.0.attn.wq_a", "blk.0.attn_q_a.weight"),     # ragged 192 rows vs 128 blocks
              ("layers.1.attn.indexer.wq_b", "blk.1.indexer.wq_b.weight"),
              ("layers.2.ffn.shared_experts.w2", "blk.2.ffn_down_shexp.weight"),  # F32 scale sibling
              ("layers.0.attn.wo_b", "blk.0.attn_o_b.weight")]
    for hf, gg in checks:
        w = as_torch(*hf_tensor(ck, hf + ".weight"))
        s = as_torch(*hf_tensor(ck, hf + ".scale"))
        ref = ref_ops.dequant_fp8(w, s).numpy()
        t = gguf_tensor(rd, gg)
        assert t.tensor_type == QT.Q8_0, gg
        got = gguf.quants.dequantize(np.asarray(t.data), QT.Q8_0).reshape(ref.shape)
        step = np.abs(ref).max() / 127.0
        assert np.abs(got - ref).max() <= 0.51 * step + 1e-7, (gg, np.abs(got - ref).max(), step)


def test_fp8_dequant_exact_in_f32(tiny, converted_f32):
    """--outtype f32 isolates the dequantization from the requantization: it must equal ref_ops.dequant_fp8 exactly."""
    ck, cfg, wm = tiny
    rd = load_gguf(converted_f32)
    for hf, gg in (("layers.0.attn.wq_a", "blk.0.attn_q_a.weight"), ("layers.2.attn.wkv", "blk.2.attn_kv.weight")):
        ref = ref_ops.dequant_fp8(as_torch(*hf_tensor(ck, hf + ".weight")), as_torch(*hf_tensor(ck, hf + ".scale"))).numpy()
        t = gguf_tensor(rd, gg)
        assert t.tensor_type == QT.F32
        assert np.array_equal(np.asarray(t.data).reshape(ref.shape), ref)
    # experts are MXFP4 regardless of --outtype
    assert gguf_tensor(rd, "blk.0.ffn_up_exps.weight").tensor_type == QT.MXFP4


def test_all_tensors_mapped(tiny, converted_q8):
    """Every HF tensor is emitted (possibly stacked / dequantized), consumed as a .scale sibling, or logged as skipped: none silently dropped."""
    ck, cfg, wm = tiny
    out, run = converted_q8
    rd = load_gguf(out)
    emitted = {t.name for t in rd.tensors}
    reg = registry_names()
    unregistered = {n for n in emitted if not registry_matches(n, reg)}
    assert not unregistered, unregistered

    main = {k for k in wm if not k.startswith("mtp.")}
    mtp = {k for k in wm if k.startswith("mtp.") and not k.endswith(".scale")}
    scales = {k for k in main if k.endswith(".scale")}
    experts = {k for k in main if ".ffn.experts." in k and not k.endswith(".scale")}
    one_to_one = main - scales - experts
    # each non-scale, non-expert HF tensor maps to exactly one GGUF tensor; each (layer, kind) of experts to one stacked tensor
    assert len(emitted) == len(one_to_one) + 3 * mtc.N_LAYERS, (len(emitted), len(one_to_one))
    assert not any(n.startswith("blk.%d." % i) for n in emitted for i in range(mtc.N_LAYERS, mtc.N_LAYERS + mtc.N_MTP))
    # mtp stages are skipped by default and the skip is announced with a count that matches the checkpoint
    log = run.stderr
    assert "skipping" in log.lower() and "mtp" in log.lower()
    assert f"{len(mtp)} tensors" in log, log[-1500:]
    # no .scale tensor leaks out
    assert not any(n.endswith(".scale") for n in emitted)
    # per-layer structure follows the notes: tid2eid on hash layers, bias after; compressor/indexer by ratio
    assert "blk.0.ffn_gate_tid2eid.weight" in emitted and "blk.1.ffn_gate_tid2eid.weight" in emitted
    assert "blk.2.exp_probs_b.bias" in emitted and "blk.2.ffn_gate_tid2eid.weight" not in emitted
    assert "blk.0.compressor.wkv.weight" not in emitted
    assert "blk.1.indexer.wq_b.weight" in emitted and "blk.2.indexer.wq_b.weight" not in emitted
    assert "blk.2.compressor.ape.weight" in emitted
    assert gguf_tensor(rd, "blk.0.ffn_gate_tid2eid.weight").tensor_type == QT.I32


def test_small_fp32_modules_stay_f32(converted_q8):
    out, _ = converted_q8
    rd = load_gguf(out)
    for n in ("blk.1.compressor.wkv.weight", "blk.1.compressor.wgate.weight", "blk.1.compressor.ape.weight",
              "blk.1.indexer.wkv.weight", "blk.0.ffn_gate_inp.weight", "blk.0.hc_attn_fn.weight", "blk.0.attn_sink.weight",
              "hc_head_fn.weight", "blk.0.attn_norm.weight", "blk.1.indexer.weights_proj.weight"):
        assert gguf_tensor(rd, n).tensor_type == QT.F32, n
    assert gguf_tensor(rd, "output.weight").tensor_type == QT.Q8_0
    assert gguf_tensor(rd, "token_embd.weight").tensor_type == QT.Q8_0


def test_metadata_keys(tiny, converted_q8):
    ck, cfg, wm = tiny
    out, _ = converted_q8
    rd = load_gguf(out)

    def val(key):
        f = rd.fields[key]
        return f.contents()

    assert val("general.architecture") == "deepseek4"
    assert val("deepseek4.compress_ratios") == cfg["compress_ratios"]
    assert val("deepseek4.hc_mult") == 4 and val("deepseek4.hc_sinkhorn_iters") == 20
    assert val("deepseek4.sliding_window") == cfg["sliding_window"]
    assert val("deepseek4.o_groups") == 2 and val("deepseek4.o_lora_rank") == 64 and val("deepseek4.q_lora_rank") == 192
    assert val("deepseek4.n_hash_layers") == 2
    assert abs(val("deepseek4.swiglu_limit") - 10.0) < 1e-6 and abs(val("deepseek4.route_scale") - 1.5) < 1e-6
    assert val("deepseek4.compress_rope_theta") == 160000.0
    assert val("deepseek4.indexer.n_head") == 4 and val("deepseek4.indexer.head_dim") == 32 and val("deepseek4.indexer.top_k") == 8
    assert val("deepseek4.block_count") == mtc.N_LAYERS
    assert val("deepseek4.expert_count") == 8 and val("deepseek4.expert_used_count") == 2
    assert val("deepseek4.rope.scaling.type") == "yarn" and val("deepseek4.rope.scaling.factor") == 16
    assert val("deepseek4.dspark.block_size") == 5 and val("deepseek4.dspark.markov_rank") == 32


def test_include_mtp_emits_stage_blocks(tiny, tmp_path):
    ck, cfg, wm = tiny
    out = tmp_path / "mtp.gguf"
    r = run_convert(ck, out, "--outtype", "q8_0", "--include-mtp")
    assert r.returncode == 0, r.stderr[-3000:]
    rd = load_gguf(out)
    names = {t.name for t in rd.tensors}
    reg = registry_names()
    assert all(registry_matches(n, reg) for n in names), {n for n in names if not registry_matches(n, reg)}
    # stage k lives in block count + k
    first = mtc.N_LAYERS
    for n in (f"blk.{first}.dspark.main_proj.weight", f"blk.{first}.dspark.main_norm.weight", f"blk.{first + 2}.dspark.norm.weight",
              f"blk.{first + 2}.dspark.hc_head_fn.weight", f"blk.{first + 2}.dspark.markov_w1.weight",
              f"blk.{first + 2}.dspark.confidence_proj.weight", f"blk.{first + 1}.ffn_gate_exps.weight", f"blk.{first + 2}.attn_q_a.weight"):
        assert n in names, n
    assert gguf_tensor(rd, f"blk.{first}.ffn_up_exps.weight").tensor_type == QT.MXFP4
    n_scale_free = len([k for k in wm if not k.endswith(".scale") and ".ffn.experts." not in k])
    assert len(names) == n_scale_free + 3 * (mtc.N_LAYERS + mtc.N_MTP)


REAL_MTP = json.loads((HERE / "data" / "mtp_headers.json").read_text())   # dtype + shape of every mtp.* tensor of the real 0731 checkpoint (HTTP Range reads of shards 46-48)
REAL_CFG = dict(dim=4096, vocab=129280, n_target=3, rank=256)


def test_real_mtp_headers_match_the_dspark_shape_formulas():
    """The shapes the loader enforces and the tiny generator emits (mtc.dspark_extra_shapes) reproduce the REAL extras of mtp.0 / mtp.2: main_proj is
    [dim, 3 * dim] (3 target layers), the confidence head [1, dim + rank], both Markov matrices [vocab, rank]."""
    sh = mtc.dspark_extra_shapes(REAL_CFG["dim"], REAL_CFG["n_target"], REAL_CFG["rank"], REAL_CFG["vocab"])
    assert tuple(REAL_MTP["mtp.0.main_proj.weight"][1]) == sh["main_proj.weight"] == (4096, 12288)
    assert tuple(REAL_MTP["mtp.2.confidence_head.proj.weight"][1]) == sh["confidence_head.proj.weight"] == (1, 4352)
    assert tuple(REAL_MTP["mtp.2.markov_head.markov_w1.weight"][1]) == sh["markov_head.markov_w1.weight"] == (129280, 256)
    assert tuple(REAL_MTP["mtp.2.markov_head.markov_w2.weight"][1]) == sh["markov_head.markov_w2.weight"]
    assert tuple(REAL_MTP["mtp.0.main_norm.weight"][1]) == sh["main_norm.weight"] == (4096,)
    assert tuple(REAL_MTP["mtp.2.norm.weight"][1]) == sh["norm.weight"]
    assert tuple(REAL_MTP["mtp.2.hc_head_fn"][1]) == sh["hc_head_fn"] == (4, 16384)
    assert tuple(REAL_MTP["mtp.2.hc_head_base"][1]) == sh["hc_head_base"] and tuple(REAL_MTP["mtp.2.hc_head_scale"][1]) == sh["hc_head_scale"]
    # which stage holds which extra
    extras = {n.split(".", 2)[2] for n in REAL_MTP if not n.endswith(".scale") and ".experts." not in n} - {n.split(".", 2)[2] for n in REAL_MTP if n.startswith("mtp.1.")}
    assert {k for k in REAL_MTP if k.startswith("mtp.0.") and "main_" in k} == {"mtp.0.main_proj.weight", "mtp.0.main_proj.scale", "mtp.0.main_norm.weight"}
    assert not any("main_" in k or "markov" in k or "confidence" in k or ".hc_head" in k or k.endswith(".norm.weight") and k.count(".") == 2 for k in REAL_MTP if k.startswith("mtp.1."))
    assert extras


def test_tiny_checkpoint_has_real_relative_dspark_shapes(tiny):
    ck, cfg, wm = tiny
    sh = mtc.dspark_extra_shapes(cfg["hidden_size"], len(cfg["dspark_target_layer_ids"]), cfg["dspark_markov_rank"], cfg["vocab_size"])
    assert len(cfg["dspark_target_layer_ids"]) == 3 and cfg["dspark_target_layer_ids"] == list(range(cfg["num_hidden_layers"] - 3, cfg["num_hidden_layers"]))
    for name, shape in sh.items():
        stage = {"main_proj.weight": 0, "main_norm.weight": 0}.get(name, 2)
        _, got, _ = hf_tensor(ck, f"mtp.{stage}.{name}")
        assert tuple(got) == shape, (name, got, shape)


def test_real_mtp_names_convert_to_the_dspark_gguf_names():
    """Every one of the 4705 mtp.* names of the real checkpoint is routed (none skipped, none dropped) to a distinct block-(43 + k) tensor, with the extras under
    blk.N.dspark.*; kinds: main_proj FP8->quantized, the Markov matrices F16 (bf16 source: half the bytes of F32), the confidence head F32."""
    names, routes = _route_all(include_mtp=True)
    mtp = [n for n in names if n.startswith("mtp.")]
    assert len(mtp) == 4705
    assert not any(routes[n][0] == "skip" for n in mtp)
    got = {}
    for n in mtp:
        r = routes[n]
        if r[0] == "scale":
            continue
        if r[0] == "expert":
            continue
        key, bid, suffix, kind = r[1]
        base = gguf.TENSOR_NAMES[key].format(bid=bid) + suffix
        assert base not in got, (n, got[base])
        got[base] = (n, kind)
    want = {
        "blk.43.dspark.main_proj.weight": ("mtp.0.main_proj.weight", "fp8"),
        "blk.43.dspark.main_norm.weight": ("mtp.0.main_norm.weight", "f32"),
        "blk.45.dspark.norm.weight": ("mtp.2.norm.weight", "f32"),
        "blk.45.dspark.hc_head_fn.weight": ("mtp.2.hc_head_fn", "f32"),
        "blk.45.dspark.hc_head_base.weight": ("mtp.2.hc_head_base", "f32"),
        "blk.45.dspark.hc_head_scale.weight": ("mtp.2.hc_head_scale", "f32"),
        "blk.45.dspark.markov_w1.weight": ("mtp.2.markov_head.markov_w1.weight", "f16"),
        "blk.45.dspark.markov_w2.weight": ("mtp.2.markov_head.markov_w2.weight", "f16"),
        "blk.45.dspark.confidence_proj.weight": ("mtp.2.confidence_head.proj.weight", "f32"),
    }
    for g, (hf, kind) in want.items():
        assert got.get(g) == (hf, kind), (g, got.get(g))
    # the extras exist ONLY at these blocks
    assert {g for g in got if ".dspark." in g} == set(want)
    # the stage blocks carry the same per-block tensors as a main block (attention, mHC, norms, gate + bias, shared expert)
    per_block = lambda b: {g.split(".", 2)[2] for g in got if g.startswith(f"blk.{b}.") and ".dspark." not in g}
    assert per_block(43) == per_block(44) == per_block(45) and "ffn_gate_inp.weight" in per_block(43) and "exp_probs_b.bias" in per_block(43)
    assert not any("tid2eid" in g for g in got)


def test_dspark_extras_dtypes_and_shapes_in_the_gguf(tiny, tmp_path):
    ck, cfg, wm = tiny
    out = tmp_path / "ds.gguf"
    r = run_convert(ck, out, "--outtype", "q8_0", "--include-mtp")
    assert r.returncode == 0, r.stderr[-3000:]
    rd = load_gguf(out)
    first, hid, rank, vocab = mtc.N_LAYERS, cfg["hidden_size"], cfg["dspark_markov_rank"], cfg["vocab_size"]
    mp = gguf_tensor(rd, f"blk.{first}.dspark.main_proj.weight")
    assert tuple(int(x) for x in mp.shape) == (3 * hid, hid) and mp.tensor_type == QT.Q8_0           # ggml ne = reversed torch shape
    w1, w2 = (gguf_tensor(rd, f"blk.{first + 2}.dspark.markov_w{i}.weight") for i in (1, 2))
    assert tuple(int(x) for x in w1.shape) == (rank, vocab) == tuple(int(x) for x in w2.shape) and w1.tensor_type == w2.tensor_type == QT.F16
    cf = gguf_tensor(rd, f"blk.{first + 2}.dspark.confidence_proj.weight")
    assert tuple(int(x) for x in cf.shape) == (hid + rank, 1) and cf.tensor_type == QT.F32
    # the F16 Markov matrices are the bf16 source, rounded once (no information beyond the bf16 grid is invented)
    _, sh, raw = hf_tensor(ck, f"mtp.2.markov_head.markov_w1.weight")
    src = as_torch("BF16", sh, raw).numpy()
    assert np.array_equal(np.asarray(w1.data).astype(np.float32).reshape(src.shape), src.astype(np.float16).astype(np.float32))
    for key in ("target_layer_ids", "noise_token_id"):
        assert f"deepseek4.dspark.{key}" in rd.fields
    assert rd.fields["deepseek4.dspark.target_layer_ids"].contents() == cfg["dspark_target_layer_ids"]
    assert rd.fields["deepseek4.dspark.noise_token_id"].contents() == cfg["dspark_noise_token_id"]


def test_subset_with_mtp_refuses_when_a_dspark_target_is_dropped(tiny, tmp_path):
    """--layers 0,2 --include-mtp would give a draft whose main_proj reads 3 target hiddens of which one layer is gone: refuse, naming the layer."""
    ck, cfg, wm = tiny
    r = run_convert(ck, tmp_path / "bad.gguf", "--outtype", "q8_0", "--layers", "0,2", "--include-mtp")
    assert r.returncode != 0 and "dspark" in (r.stdout + r.stderr).lower() and "layer 1" in (r.stdout + r.stderr)


def test_kquant_attn_types(tiny, tmp_path):
    """--attn-type q4_k / q6_k quantizes the FP8-origin weights; experts and F32 modules are untouched."""
    ck, cfg, wm = tiny
    w = as_torch(*hf_tensor(ck, "layers.0.attn.wq_a.weight"))
    ref = ref_ops.dequant_fp8(w, as_torch(*hf_tensor(ck, "layers.0.attn.wq_a.scale"))).numpy()
    for flag, qt, tol in (("q6_k", QT.Q6_K, 0.04), ("q4_k", QT.Q4_K, 0.15)):
        out = tmp_path / f"{flag}.gguf"
        r = run_convert(ck, out, "--outtype", "q8_0", "--attn-type", flag)
        assert r.returncode == 0, r.stderr[-3000:]
        rd = load_gguf(out)
        t = gguf_tensor(rd, "blk.0.attn_q_a.weight")
        assert t.tensor_type == qt
        got = gguf.quants.dequantize(np.asarray(t.data), qt).reshape(ref.shape)
        rel = np.sqrt(((got - ref) ** 2).mean()) / np.sqrt((ref ** 2).mean())
        assert rel < tol, (flag, rel)
        assert gguf_tensor(rd, "blk.0.ffn_gate_exps.weight").tensor_type == QT.MXFP4
        assert gguf_tensor(rd, "output.weight").tensor_type == QT.Q8_0


def test_unknown_tensor_is_an_error(tiny, tmp_path):
    """A tensor the converter cannot map must abort the conversion rather than be dropped."""
    ck, cfg, wm = tiny
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(ck, bad)
    shard = bad / "model-00001.safetensors"
    ts = read_safetensors(shard)
    ts["mystery.weight"] = ("F32", [4], np.zeros(4, np.float32).tobytes())
    s = mtc.Shard(shard.name)
    s.tensors = ts
    s.write(bad)
    idx = json.loads((bad / "model.safetensors.index.json").read_text())
    idx["weight_map"]["mystery.weight"] = shard.name
    (bad / "model.safetensors.index.json").write_text(json.dumps(idx))
    r = run_convert(bad, tmp_path / "bad.gguf", "--outtype", "q8_0")
    assert r.returncode != 0
    assert "mystery.weight" in r.stderr


# --------------------------------------------------------------------------------------- scale bytes / fallback (Task 8.5 step 3)

def _patched_copy(ck: Path, dst: Path, tensor: str, fn):
    """Copy a checkpoint and replace the raw bytes of one tensor with fn(bytes) -> bytes (same length)."""
    import shutil
    shutil.copytree(ck, dst)
    wm = json.loads((dst / "model.safetensors.index.json").read_text())["weight_map"]
    shard = dst / wm[tensor]
    ts = read_safetensors(shard)
    dt, shp, raw = ts[tensor]
    new = fn(raw)
    assert len(new) == len(raw)
    ts[tensor] = (dt, shp, new)
    s = mtc.Shard(shard.name)
    s.tensors = ts
    s.write(dst)
    return dst


def _set_bytes(values):
    def fn(raw):
        a = bytearray(raw)
        for i, v in enumerate(values):
            a[i] = v
        return bytes(a)
    return fn


def test_extreme_scale_bytes(tiny, tmp_path):
    """e8m0 bytes 0, 1, 2 and 254 (2^-127 .. 2^127) are legal: expert scale bytes pass through to the MXFP4 blocks unchanged, and FP8 block
    scales 0/1/2 dequantize exactly in f32."""
    ck, cfg, wm = tiny
    vals = [0, 1, 2, 254]
    pe = _patched_copy(ck, tmp_path / "pe", "layers.1.ffn.experts.3.w1.scale", _set_bytes(vals))
    out = tmp_path / "e.gguf"
    r = run_convert(pe, out, "--outtype", "q8_0")
    assert r.returncode == 0, r.stderr[-3000:]
    t = gguf_tensor(load_gguf(out), "blk.1.ffn_gate_exps.weight")
    raw = np.asarray(t.data).reshape(cfg["n_routed_experts"], cfg["moe_intermediate_size"], -1, 17)
    assert raw[3, 0, :4, 0].tolist() == vals
    # FP8 block scales 0, 1, 2: exact, tiny (subnormal for byte 0) but finite
    pf = _patched_copy(ck, tmp_path / "pf", "layers.0.attn.wq_a.scale", _set_bytes([0, 1, 2]))
    outf = tmp_path / "f.gguf"
    r = run_convert(pf, outf, "--outtype", "f32")
    assert r.returncode == 0, r.stderr[-3000:]
    w = as_torch(*hf_tensor(pf, "layers.0.attn.wq_a.weight"))
    ref = ref_ops.dequant_fp8(w, as_torch(*hf_tensor(pf, "layers.0.attn.wq_a.scale"))).numpy()
    got = np.asarray(gguf_tensor(load_gguf(outf), "blk.0.attn_q_a.weight").data).reshape(ref.shape)
    assert np.array_equal(got, ref)
    assert np.abs(got[:128, :128]).max() < 1e-30   # the byte-0 block really is 2^-127 scaled


def test_e8m0_255_is_a_hard_error(tiny, tmp_path):
    ck, cfg, wm = tiny
    for tensor in ("layers.1.ffn.experts.3.w1.scale", "layers.0.attn.wq_a.scale", "layers.2.ffn.shared_experts.w1.scale"):
        dt = hf_tensor(ck, tensor)[0]
        if dt != "F8_E8M0":
            continue   # an F32-scaled sibling has no e8m0 byte
        bad = _patched_copy(ck, tmp_path / tensor.replace(".", "_"), tensor, _set_bytes([255]))
        r = run_convert(bad, tmp_path / "bad.gguf", "--outtype", "q8_0")
        assert r.returncode != 0, tensor
        assert "e8m0 byte 255" in r.stderr and tensor in r.stderr, (tensor, r.stderr[-500:])


def test_fp8_scale_overflow_is_a_hard_error(tiny, tmp_path):
    """Byte 254 on an FP8 block (2^127 * up to 448) overflows float32: refuse instead of writing inf."""
    ck, cfg, wm = tiny
    bad = _patched_copy(ck, tmp_path / "ovf", "layers.0.attn.wq_a.scale", _set_bytes([254]))
    r = run_convert(bad, tmp_path / "ovf.gguf", "--outtype", "f32")
    assert r.returncode != 0
    assert "overflow" in r.stderr


def test_kquant_row_fallback_is_q8_0_not_f16(tmp_path):
    """--attn-type q4_k/q6_k on rows that are a multiple of 32 but not of 256 (hidden 192) fall back to Q8_0 with a warning, not F16."""
    ck = tmp_path / "ck192"
    mtc.make_checkpoint(ck, hidden=192, vocab=96, n_experts=6, moe_inter=96)
    for flag in ("q4_k", "q6_k"):
        out = tmp_path / f"{flag}.gguf"
        r = run_convert(ck, out, "--outtype", "q8_0", "--attn-type", flag)
        assert r.returncode == 0, r.stderr[-3000:]
        rd = load_gguf(out)
        t = gguf_tensor(rd, "blk.0.attn_q_a.weight")     # [192 q_lora rows, 192 hidden cols]
        assert t.tensor_type == QT.Q8_0, (flag, t.tensor_type)
        assert "storing as Q8_0 instead of" in r.stderr
        assert not any(x.tensor_type == QT.F16 for x in rd.tensors if x.name.startswith("blk.") and "attn" in x.name and "weight" in x.name), flag


# --------------------------------------------------------------------------------------- tokenizer (Task 8.5 step 1)

def _tiny_hf_tokenizer(ck: Path):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(str(ck / "tokenizer.json"))


def test_tiny_gguf_has_vocab_and_template(tiny, converted_q8):
    """The converted tiny GGUF carries tokens, token types, merges, special ids, pre-tokenizer name and a chat template, and the tokens are
    the HF vocab id for id."""
    ck, cfg, wm = tiny
    out, _ = converted_q8
    rd = load_gguf(out)
    f = rd.fields
    for key in ("tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
                "tokenizer.ggml.merges", "tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id", "tokenizer.chat_template"):
        assert key in f, key
    assert f["tokenizer.ggml.model"].contents() == "gpt2"
    assert f["tokenizer.ggml.pre"].contents() == "deepseek-v3"
    tokens = f["tokenizer.ggml.tokens"].contents()
    assert len(tokens) == cfg["vocab_size"]
    hf = _tiny_hf_tokenizer(ck)
    for tok, i in hf.get_vocab().items():
        assert tokens[i] == tok, (i, tok, tokens[i])
    merges = f["tokenizer.ggml.merges"].contents()
    assert merges == json.loads((ck / "tokenizer.json").read_text(encoding="utf-8"))["model"]["merges"]
    types = f["tokenizer.ggml.token_type"].contents()
    for i, name in enumerate(mtc.TINY_SPECIALS):
        assert tokens[i] == name and types[i] == gguf.TokenType.CONTROL, (i, name)
    assert f["tokenizer.ggml.bos_token_id"].contents() == 0 and f["tokenizer.ggml.eos_token_id"].contents() == 1
    tpl = f["tokenizer.chat_template"].contents()
    assert "{{" in tpl
    assert tpl == _converter_template() and "<｜DSML｜tool_calls>" in tpl   # the DSML template: tools render and the server takes tool requests


def test_set_vocab_raises_instead_of_writing_a_vocabless_gguf(tiny, tmp_path):
    ck, cfg, wm = tiny
    import shutil
    bad = tmp_path / "novocab"
    shutil.copytree(ck, bad)
    (bad / "tokenizer.json").unlink()
    r = run_convert(bad, tmp_path / "novocab.gguf", "--outtype", "q8_0")
    assert r.returncode != 0
    assert not (tmp_path / "novocab.gguf").exists() or (tmp_path / "novocab.gguf").stat().st_size == 0


def test_unknown_pretokenizer_is_an_error(tiny, tmp_path):
    """A tokenizer.json whose pre_tokenizer differs from the V3/V4 one must not be tagged 'deepseek-v3' silently."""
    ck, cfg, wm = tiny
    import shutil
    bad = tmp_path / "otherpre"
    shutil.copytree(ck, bad)
    spec = json.loads((bad / "tokenizer.json").read_text(encoding="utf-8"))
    spec["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"] = "\\p{N}{1,2}"
    (bad / "tokenizer.json").write_text(json.dumps(spec, ensure_ascii=False), encoding="utf-8")
    r = run_convert(bad, tmp_path / "otherpre.gguf", "--outtype", "q8_0")
    assert r.returncode != 0
    assert "pre_tokenizer" in r.stderr


def _render(template: str, messages, **kw) -> str:
    import jinja2

    def raise_exception(m):
        raise jinja2.TemplateError(m)

    env = jinja2.Environment()
    env.globals["raise_exception"] = raise_exception
    env.filters["tojson"] = lambda v, **k: json.dumps(v, ensure_ascii=False)   # jinja2's own is html-safe and sorts keys
    return env.from_string(template).render(messages=messages, bos_token=mtc.TINY_SPECIALS[0], eos_token=mtc.TINY_SPECIALS[1], **kw)


def _converter_template() -> str:
    """The template the converter writes: models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja (the converter class reads that file)."""
    src = (CONVERT).read_text(encoding="utf-8")
    assert '_CHAT_TEMPLATE_FILE = Path(__file__).resolve().parent / "models" / "templates" / "deepseek-ai-DeepSeek-V4-Flash.jinja"' in src
    return (ROOT / "models" / "templates" / "deepseek-ai-DeepSeek-V4-Flash.jinja").read_text(encoding="utf-8")


def test_chat_template_matches_hf_encoding_reference():
    """tests/deepseek4/data/ holds HF's encoding/tests/test_{input,output}_2 (thinking mode, reasoning of the earlier turn dropped); the tool-calling
    vectors against the full reference encoder are in test_dsml_template.py."""
    msgs = json.loads((HERE / "data" / "encoding_test_input_2.json").read_text(encoding="utf-8"))
    want = (HERE / "data" / "encoding_test_output_2.txt").read_text(encoding="utf-8")
    assert _render(_converter_template(), msgs, enable_thinking=True) == want
    # chat mode + generation prompt (README quick start layout)
    chat = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}]
    assert _render(_converter_template(), chat, enable_thinking=False, add_generation_prompt=True) == \
        "<\uff5cbegin\u2581of\u2581sentence\uff5c>S<\uff5cUser\uff5c>U<\uff5cAssistant\uff5c></think>"
    assert _render(_converter_template(), chat, enable_thinking=True, add_generation_prompt=True).endswith("<\uff5cAssistant\uff5c><think>")


@pytest.mark.parametrize("kind,messages,kw,needle", [
    # tools, tool_calls, tool results, reasoning_effort and text-part content are rendered now (DSML); what stays unimplemented still fails loudly
    ("developer", [{"role": "developer", "content": "x"}], {}, "unsupported role developer"),
    ("latest_reminder", [{"role": "latest_reminder", "content": "x"}], {}, "unsupported role latest_reminder"),
    ("function_role", [{"role": "function", "content": "x"}], {}, "unsupported role function"),
    ("bad_effort", [{"role": "user", "content": "x"}], {"reasoning_effort": "medium"}, "reasoning_effort"),
    ("image_part", [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], {}, "only text content parts"),
])
def test_chat_template_refuses_what_it_cannot_render(kind, messages, kw, needle):
    """Writing a partial template into the GGUF is only acceptable if it fails loudly on everything it does not implement."""
    import jinja2
    with pytest.raises(jinja2.TemplateError, match=needle):
        _render(_converter_template(), messages, enable_thinking=True, **kw)


def test_chat_template_supported_inputs_still_render():
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "U"}, {"role": "assistant", "content": "A"}]
    for think in (False, True):
        out = _render(_converter_template(), msgs, enable_thinking=think, add_generation_prompt=True, tools=[], reasoning_effort=None)
        assert out.startswith("<\uff5cbegin\u2581of\u2581sentence\uff5c>S<\uff5cUser\uff5c>U<\uff5cAssistant\uff5c>") and out.endswith("<\uff5cend\u2581of\u2581sentence\uff5c><\uff5cAssistant\uff5c>" + ("<think>" if think else "</think>"))


def test_tiny_tokenizer_matches_hf_ids(tiny, converted_q8, tmp_path):
    """Ids of fixed prompts from the HF tokenizer == ids from the GGUF vocab through the real C++ tokenizer (build/bin/test-tokenizer-0),
    when that binary exists (DSV4_TOKENIZER_BIN or the default build dir); the python half (vocab id-for-id) always runs above."""
    import os
    import shutil
    ck, cfg, wm = tiny
    out, _ = converted_q8
    binp = os.environ.get("DSV4_TOKENIZER_BIN")
    if not binp or not Path(binp).exists():
        if os.environ.get("DSV4_UNDER_CTEST"):
            pytest.fail(f"DSV4_TOKENIZER_BIN={binp!r} is missing under CTest: the C++ tokenizer equivalence check must run there")
        pytest.skip("SKIP: DSV4_TOKENIZER_BIN (test-tokenizer-0) not set; the tiny-vocab C++ tokenizer check did NOT run")
    work = tmp_path / "vocab.gguf"
    shutil.copy(out, work)
    import make_tokenizer_fixtures as mtf
    mtf.PROMPTS = ["", " ", "hello world", "the quick brown fox", "see the dog run\nno one knows", "a  b\n\nc", "123 4567", "tiny model"]
    mtf.main(str(ck / "tokenizer.json"), str(work))
    r = subprocess.run([binp, str(work)], capture_output=True, text=True, errors="replace")
    assert r.returncode == 0, (r.stdout + r.stderr)[-3000:]


# --------------------------------------------------------------------------------------- real checkpoint names (Task 8.5 step 2)

MTP_NON_SCALE = 2376   # mtp.* weights/vectors without their .scale siblings in the real index (see dsv4-reference-notes.md)


# ------------------------------------------------------------------------------------ --mtp-only (Task 16C): the stage-only GGUF

MTP_ONLY_FILES = ("--outtype", "q8_0", "--mtp-only")


@pytest.fixture(scope="module")
def mtp_only_gguf(tiny, tmp_path_factory):
    ck, cfg, wm = tiny
    out = tmp_path_factory.mktemp("o_mtp_only") / "stages.gguf"
    r = run_convert(ck, out, *MTP_ONLY_FILES)
    assert r.returncode == 0, r.stderr[-3000:]
    return out


def test_mtp_only_writes_exactly_the_draft_tensors(tiny, mtp_only_gguf, tmp_path):
    """--mtp-only: the 3 stage blocks (blk.<n_layer>..), embed + head (the draft shares them) and nothing else (no main layer, no output norm / main hc_head);
    every tensor identical (type, shape, bytes) to the same tensor of a --include-mtp conversion."""
    ck, cfg, wm = tiny
    full = tmp_path / "full.gguf"
    r = run_convert(ck, full, "--outtype", "q8_0", "--include-mtp")
    assert r.returncode == 0, r.stderr[-3000:]
    rd, rf = load_gguf(mtp_only_gguf), load_gguf(full)
    names = [t.name for t in rd.tensors]
    assert len(names) == len(set(names))
    first = mtc.N_LAYERS
    assert not [n for n in names if re.match(r"blk\.(\d+)\.", n) and int(re.match(r"blk\.(\d+)\.", n)[1]) < first], "a main layer tensor was written"
    assert not {"output_norm.weight", "hc_head_fn.weight", "hc_head_base.weight", "hc_head_scale.weight"} & set(names)
    assert {"token_embd.weight", "output.weight"} <= set(names)
    assert {int(re.match(r"blk\.(\d+)\.", n)[1]) for n in names if n.startswith("blk.")} == {first, first + 1, first + 2}
    other = {t.name: t for t in rf.tensors}
    for t in rd.tensors:
        o = other[t.name]
        assert t.tensor_type == o.tensor_type and tuple(t.shape) == tuple(o.shape), t.name
        assert np.asarray(t.data).tobytes() == np.asarray(o.data).tobytes(), t.name
    want = {n for n in other if n.startswith(("blk.%d." % first, "blk.%d." % (first + 1), "blk.%d." % (first + 2)))} | {"token_embd.weight", "output.weight"}
    assert set(names) == want


def test_mtp_only_metadata(tiny, mtp_only_gguf, tmp_path):
    """block_count stays the MAIN layer count (the stage blocks are named blk.<block_count + k>, the targets are main layer ids), the flag deepseek4.dspark.only
    says the main layers are absent, the DSpark keys and the per-layer arrays are those of the full conversion; no tokenizer."""
    ck, cfg, wm = tiny
    rd = load_gguf(mtp_only_gguf)
    f = rd.fields
    assert f["deepseek4.block_count"].contents() == mtc.N_LAYERS
    assert f["deepseek4.dspark.only"].contents() is True or f["deepseek4.dspark.only"].contents() == 1
    assert f["deepseek4.dspark.target_layer_ids"].contents() == cfg["dspark_target_layer_ids"]
    assert f["deepseek4.dspark.block_size"].contents() == cfg["dspark_block_size"]
    assert f["deepseek4.dspark.markov_rank"].contents() == cfg["dspark_markov_rank"]
    assert f["deepseek4.vocab_size"].contents() == cfg["vocab_size"]
    assert len(f["deepseek4.compress_ratios"].contents()) == mtc.N_LAYERS + mtc.N_MTP
    assert [k for k in f if k.startswith("tokenizer.")] == ["tokenizer.ggml.model"] and f["tokenizer.ggml.model"].contents() == "no_vocab", \
        "a stage-only GGUF carries no tokenizer (the draft shares the main model's): only the loader's no_vocab marker"
    full = tmp_path / "full2.gguf"
    assert run_convert(ck, full, "--outtype", "q8_0", "--include-mtp").returncode == 0
    ff = load_gguf(full).fields
    assert "deepseek4.dspark.only" not in ff
    for k in ("deepseek4.embedding_length", "deepseek4.attention.head_count", "deepseek4.expert_count", "deepseek4.rope.scaling.factor", "deepseek4.hyper_connection.count"):
        if k in ff:
            assert f[k].contents() == ff[k].contents(), k


def test_mtp_only_is_refused_with_layers_and_forces_include_mtp(tiny, tmp_path):
    ck, cfg, wm = tiny
    r = run_convert(ck, tmp_path / "x.gguf", "--outtype", "q8_0", "--mtp-only", "--layers", "3-5")
    assert r.returncode != 0 and "--layers" in (r.stdout + r.stderr)
    r = run_convert(ck, tmp_path / "y.gguf", "--outtype", "q8_0", "--mtp-only", "--include-mtp")
    assert r.returncode == 0, r.stderr[-2000:]


def test_mtp_only_with_a_missing_embedding_is_an_error(tiny, tmp_path):
    """the draft shares embed / head: a checkpoint dir without them must fail loudly, not write a GGUF that loads a null embedding"""
    ck, cfg, wm = tiny
    import shutil
    d = tmp_path / "ck_noembed"
    shutil.copytree(ck, d)
    for sh in sorted(d.glob("*.safetensors")):
        raw = sh.read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        h = json.loads(raw[8:8 + n])
        if "embed.weight" in h:
            sh.write_bytes(_without_tensor(raw, "embed.weight"))
    r = run_convert(d, tmp_path / "z.gguf", *MTP_ONLY_FILES)
    assert r.returncode != 0 and "embed.weight" in (r.stdout + r.stderr)


def _without_tensor(raw: bytes, name: str) -> bytes:
    n = struct.unpack("<Q", raw[:8])[0]
    h = json.loads(raw[8:8 + n])
    base = 8 + n
    keep, blobs, off = {}, [], 0
    for k, v in h.items():
        if k == "__metadata__":
            keep[k] = v
            continue
        if k == name:
            continue
        lo, hi = v["data_offsets"]
        blobs.append(raw[base + lo:base + hi])
        keep[k] = dict(v, data_offsets=[off, off + hi - lo])
        off += hi - lo
    jb = json.dumps(keep).encode()
    jb += b" " * (-len(jb) % 8)
    return struct.pack("<Q", len(jb)) + jb + b"".join(blobs)


def test_mtp_only_routing_over_the_real_names():
    """over the 72317 real names: only mtp.* (all kinds) and embed.weight / head.weight are kept, the main layers' weights are dropped silently (no error for the
    main layers, no unmapped name), every kept name maps to a distinct registered GGUF tensor"""
    cls = _converter_class()
    stub = _stub(cls, True)
    stub.mtp_only = True
    stub.n_main = 43
    stub._map_name = lambda name: cls._map_name(stub, name)
    names = (HERE / "hf_names.txt").read_text().splitlines()
    kept, dropped = [], 0
    for n in names:
        r = cls._route(stub, n)
        if r[0] == "drop":
            dropped += 1
        else:
            kept.append((n, r))
    assert dropped + sum(1 for n in names if n.endswith('.scale')) > 60000 and dropped > 30000
    non_mtp = [n for n, r in kept if not n.startswith("mtp.") and r[0] != "scale"]
    assert sorted(non_mtp) == ["embed.weight", "head.weight"], non_mtp
    # embed.weight / head.weight carry no .scale sibling in the real checkpoint
    assert not [n for n in names if n in ("embed.scale", "head.scale")]
    assert {r[1] if r[0] == "expert" else r[1][1] for n, r in kept if n.startswith("mtp.") and r[0] in ("expert", "tensor")} - {None} == {43, 44, 45}


def _converter_class():
    import importlib.util
    spec = importlib.util.spec_from_file_location("convert_hf_to_gguf_for_names", CONVERT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["convert_hf_to_gguf_for_names"] = mod
    spec.loader.exec_module(mod)
    return mod.DeepseekV4Model


def _stub(cls, include_mtp: bool, n_main: int = 43):
    from types import SimpleNamespace
    return SimpleNamespace(n_main=n_main, include_mtp=include_mtp, mtp_only=False, _BLOCK_MAP=cls._BLOCK_MAP, _DSPARK_MAP=cls._DSPARK_MAP, _TOP_MAP=cls._TOP_MAP,
                           _EXPERT_RE=cls._EXPERT_RE, _normalize=cls._normalize, _map_name=lambda name, _c=cls: None,
                           sel=None, _new_block=lambda orig: orig)


def _route_all(include_mtp: bool):
    """Run the converter's own routing (DeepseekV4Model._route) over the 72317 names of the real model.safetensors.index.json."""
    cls = _converter_class()
    stub = _stub(cls, include_mtp)
    stub._map_name = lambda name: cls._map_name(stub, name)
    names = (HERE / "hf_names.txt").read_text().splitlines()
    return names, {n: cls._route(stub, n) for n in names}


def test_all_hf_names_mapped():
    """Every tensor name of the real DeepSeek-V4-Flash-0731 checkpoint is mapped, consumed (scale / per-expert stacking) or deliberately
    skipped (mtp.*); nothing is unmapped and nothing is silently dropped."""
    names, routes = _route_all(include_mtp=False)
    assert len(names) == 72317 and len(set(names)) == len(names)
    kinds = {}
    for n, r in routes.items():
        kinds.setdefault(r[0], []).append(n)
    # mtp.* is skipped by default, and only mtp.* (explicit set, not "whatever was not mapped")
    assert set(kinds["skip"]) == {n for n in names if n.startswith("mtp.") and not n.endswith(".scale")}
    assert len(kinds["skip"]) == MTP_NON_SCALE
    # every .scale has its .weight sibling in the list, every consumed weight has its scale sibling
    nameset = set(names)
    assert all(n[: -len(".scale")] + ".weight" in nameset for n in kinds["scale"])
    quantized = {n[: -len(".scale")] + ".weight" for n in kinds["scale"]}
    for n in quantized:
        assert routes[n][0] in ("expert", "tensor", "skip"), n
    # experts: each (block, w1|w2|w3) is a complete stack of 256 distinct experts
    stacks = {}
    for n in kinds["expert"]:
        _, bid, eid, w = routes[n]
        stacks.setdefault((bid, w), set()).add(eid)
    assert len(stacks) == 43 * 3 and all(e == set(range(256)) for e in stacks.values())
    # every mapped name lands on a distinct registered GGUF tensor (a collision would be a silent overwrite)
    reg = registry_names()
    seen = {}
    for n in kinds["tensor"]:
        key, bid, suffix, kind = routes[n][1]
        base = gguf.TENSOR_NAMES[key].format(bid=bid) if bid is not None else gguf.TENSOR_NAMES[key]
        assert base + suffix not in seen, (n, seen.get(base + suffix))
        seen[base + suffix] = n
        assert re.sub(r"^blk\.\d+\.", "blk.%d.", base) in reg, (n, base)


def test_all_hf_names_mapped_with_mtp():
    """--include-mtp maps every mtp.* tensor too (stage blocks follow the 43 main blocks)."""
    names, routes = _route_all(include_mtp=True)
    assert not any(r[0] == "skip" for r in routes.values())
    blocks = {r[1][1] for r in routes.values() if r[0] == "tensor" and r[1][1] is not None} | {r[1] for r in routes.values() if r[0] == "expert"}
    assert blocks == set(range(46)), sorted(blocks)


def test_unmapped_name_is_detected():
    """RED for the test above: a made-up name must raise in the router."""
    cls = _converter_class()
    stub = _stub(cls, False)
    stub._map_name = lambda name: cls._map_name(stub, name)
    with pytest.raises(ValueError, match="cannot map"):
        cls._route(stub, "layers.3.attn.mystery.weight")


MEM_SCRIPT = r"""
import gc, importlib.util, logging, os, resource, sys, threading, time
ck, out = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(os.getcwd(), "gguf-py"))
import numpy, torch, transformers  # noqa: F401  (heavy imports belong to the baseline)
spec = importlib.util.spec_from_file_location("convert_hf_to_gguf", "convert_hf_to_gguf.py")
mod = importlib.util.module_from_spec(spec)
sys.modules["convert_hf_to_gguf"] = mod
spec.loader.exec_module(mod)          # compiling the converter is part of the baseline too
sys.argv = ["convert_hf_to_gguf.py", ck, "--outfile", out, "--outtype", "q8_0"]
logging.disable(logging.CRITICAL)
gc.collect()

def rss():
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")

base, peak, stop = rss(), [0], [False]
def sample():
    while not stop[0]:
        peak[0] = max(peak[0], rss())
        time.sleep(0.002)
th = threading.Thread(target=sample, daemon=True)
th.start()
try:
    mod.main()
except SystemExit as e:
    if e.code not in (0, None):
        raise
stop[0] = True
th.join()
print("RSS_BYTES", base, max(peak[0], base), resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
"""


def test_streaming_memory_bound(tmp_path):
    """Peak RSS growth during conversion stays below 2x the largest input shard (whole-model loading would be ~total size)."""
    ck = tmp_path / "big"
    cfg, wm = mtc.make_big_checkpoint(ck)
    sizes = {p.name: p.stat().st_size for p in ck.glob("*.safetensors")}
    largest = max(sizes.values())
    total = sum(sizes.values())
    assert total > 4 * largest  # the bound must be distinguishable from loading everything
    out = tmp_path / "big.gguf"
    r = subprocess.run([PY, "-I", "-c", MEM_SCRIPT, str(ck), str(out)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-3000:]
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RSS_BYTES")][-1]
    base, peak, ru_peak = (int(x) for x in line.split()[1:])
    growth = peak - base
    print(f"largest shard {largest/2**20:.1f} MiB, total {total/2**20:.1f} MiB, RSS growth {growth/2**20:.1f} MiB (getrusage lifetime peak {ru_peak/2**20:.0f} MiB)")
    assert growth < 2 * largest, (growth, largest, total)


# --------------------------------------------------------------------------------------- Task 9a: --layers subsets and --small-dtype

def _tensor_bytes(rd):
    return {t.name: (t.tensor_type, bytes(np.asarray(t.data).tobytes())) for t in rd.tensors}


@pytest.fixture(scope="module")
def full_f32_bytes(converted_f32):
    return _tensor_bytes(load_gguf(converted_f32))


def test_layers_subset_renumbers_and_carries_per_layer_metadata(tiny, tmp_path, full_f32_bytes):
    """--layers 1-2: blk.0 / blk.1 are the ORIGINAL layers 1 / 2 byte for byte, block_count 2, the ratios keep the original order (+ the stage
    entries), layer 1 was hash-routed (n_hash_layers 1 for the subset: original layers < 2 that are kept), original_layer_ids records the mapping,
    the DSpark target ids follow the renumbering."""
    ck, cfg, wm = tiny
    out = tmp_path / "sub.gguf"
    r = run_convert(ck, out, "--outtype", "f32", "--layers", "1-2")
    assert r.returncode == 0, r.stderr[-3000:]
    rd = load_gguf(out)
    got = _tensor_bytes(rd)
    for new, orig in ((0, 1), (1, 2)):
        pre_o, pre_n = f"blk.{orig}.", f"blk.{new}."
        sel = {n[len(pre_n):] for n in got if n.startswith(pre_n)}
        want = {n[len(pre_o):] for n in full_f32_bytes if n.startswith(pre_o)}
        assert sel == want and sel, (new, orig)
        for s in sel:
            assert got[pre_n + s] == full_f32_bytes[pre_o + s], pre_n + s
    assert not any(n.startswith("blk.2.") for n in got)
    for n in ("token_embd.weight", "output.weight", "output_norm.weight", "hc_head_fn.weight"):
        assert got[n] == full_f32_bytes[n], n
    val = lambda k: rd.fields[k].contents()
    assert val("deepseek4.block_count") == 2
    assert val("deepseek4.compress_ratios") == [4, 128] + cfg["compress_ratios"][3:]
    assert val("deepseek4.n_hash_layers") == 1
    assert val("deepseek4.original_layer_ids") == [1, 2]
    assert val("deepseek4.dspark.target_layer_ids") == [0, 1]   # original [0, 1, 2]: 0 is dropped, 1 -> 0, 2 -> 1
    # the loader would reject a hash layer without tid2eid / a bias layer with it: layer 0 of the subset must carry the hash tensor, layer 1 the bias
    assert "blk.0.ffn_gate_tid2eid.weight" in got and "blk.0.exp_probs_b.bias" not in got
    assert "blk.1.exp_probs_b.bias" in got and "blk.1.ffn_gate_tid2eid.weight" not in got


def test_layers_subset_spec_forms_and_mtp_blocks(tiny, tmp_path):
    """A subset WITHOUT stages keeps the layers it names (a dropped DSpark target is only a metadata remap there); the stage blocks follow block_count."""
    ck, cfg, wm = tiny
    out = tmp_path / "sub.gguf"
    r = run_convert(ck, out, "--outtype", "q8_0", "--layers", "0,2")
    assert r.returncode == 0, r.stderr[-3000:]
    rd = load_gguf(out)
    names = {t.name for t in rd.tensors}
    assert "blk.1.compressor.wkv.weight" in names and "blk.1.indexer.wkv.weight" not in names   # original layer 2: ratio 128
    assert not any(".dspark." in n or n.startswith("blk.2.") for n in names)
    val = lambda k: rd.fields[k].contents()
    assert val("deepseek4.compress_ratios") == [0, 128, 0, 0, 0]
    assert val("deepseek4.n_hash_layers") == 1 and val("deepseek4.original_layer_ids") == [0, 2]
    assert val("deepseek4.dspark.target_layer_ids") == [0, 1]     # original 0 and 2 survive as blocks 0 and 1


def test_full_model_gguf_is_unchanged_by_the_subset_feature(tiny, converted_f32, tmp_path, full_f32_bytes):
    """--layers 0-2 (every layer) and no flag give the same tensors, and the full model writes no original_layer_ids key."""
    ck, cfg, wm = tiny
    rd = load_gguf(converted_f32)
    assert "deepseek4.original_layer_ids" not in rd.fields
    out = tmp_path / "all.gguf"
    r = run_convert(ck, out, "--outtype", "f32", "--layers", "0-2")
    assert r.returncode == 0, r.stderr[-3000:]
    assert _tensor_bytes(load_gguf(out)) == full_f32_bytes


@pytest.mark.parametrize("spec,msg", [("2,1", "ascending"), ("1,1", "ascending"), ("7", "out of range"), ("", "empty"), ("a-b", "invalid"), ("2-1", "invalid")])
def test_layers_bad_specs_are_refused(tiny, tmp_path, spec, msg):
    ck, cfg, wm = tiny
    out = tmp_path / "bad.gguf"
    r = run_convert(ck, out, "--outtype", "f32", "--layers", spec)
    assert r.returncode != 0 and msg in (r.stderr + r.stdout), (r.stderr[-800:])
    assert not out.exists() or out.stat().st_size == 0


SMALL = ("blk.1.compressor.wkv.weight", "blk.1.compressor.wgate.weight", "blk.1.indexer.wkv.weight", "blk.1.indexer.wgate.weight",
         "blk.1.indexer.weights_proj.weight", "blk.0.ffn_gate_inp.weight")
STAYS_F32 = ("blk.1.compressor.ape.weight", "blk.1.indexer.ape.weight", "blk.1.compressor.norm.weight", "blk.0.hc_attn_fn.weight",
             "blk.0.attn_sink.weight", "blk.0.attn_norm.weight", "hc_head_fn.weight", "output_norm.weight")


@pytest.mark.parametrize("flag,qt,tol", [("f16", QT.F16, 1.5e-3), ("q8_0", QT.Q8_0, 1e-2), ("f32", QT.F32, 0.0)])
def test_small_dtype(tiny, tmp_path, converted_f32, flag, qt, tol):
    """--small-dtype quantizes the replicated 2-D small matrices (compressor / indexer projections, router gate); ape, norms and hc params stay F32.
    The relative RMS error of the stored values vs the F32 conversion is bounded (f16: 2^-11 = 4.9e-4 per element, and exactly 0 for the
    checkpoint's bf16 values on a small range; q8_0 ~ 4e-3; the real checkpoint's wkv / wgate are bf16 too)."""
    ck, cfg, wm = tiny
    out = tmp_path / f"small-{flag}.gguf"
    r = run_convert(ck, out, "--outtype", "f32", "--small-dtype", flag)
    assert r.returncode == 0, r.stderr[-3000:]
    rd, ref = load_gguf(out), load_gguf(converted_f32)
    for n in SMALL:
        t, t0 = gguf_tensor(rd, n), gguf_tensor(ref, n)
        assert t.tensor_type == qt, (n, t.tensor_type)
        a = gguf.quants.dequantize(np.asarray(t.data), qt).astype(np.float64)
        b = np.asarray(t0.data).astype(np.float64)
        assert a.shape == b.shape, n
        rel = np.sqrt(((a - b) ** 2).mean()) / np.sqrt((b ** 2).mean())
        assert rel <= tol, (n, rel)
        if flag == "q8_0":
            assert rel > 0, n   # really quantized, not copied (f16 holds the checkpoint's bf16 values exactly, so its error is 0 here)
    for n in STAYS_F32:
        assert gguf_tensor(rd, n).tensor_type == QT.F32, n
    assert gguf_tensor(rd, "blk.0.attn_q_a.weight").tensor_type == QT.F32   # --outtype f32 still governs the attention weights
