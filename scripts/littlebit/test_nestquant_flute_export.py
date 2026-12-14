#!/usr/bin/env python3
"""Unit & integration tests for NestQuant E8, FLUTE SRAM-LUT, QTIP Trellis VQ, SVDQuant GGUF export,
hybrid_evopress byte accounting, and glm53_moe.py hybrid repack.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))

import gguf  # noqa: E402
import glm53_moe  # noqa: E402
import nestquant_flute_export as nfe  # noqa: E402


def _make_outlier_weight(shape, seed=0):
    rng = np.random.default_rng(seed)
    w = rng.normal(0.0, 0.25, size=shape).astype(np.float32)
    # Inject strong rank-2 channel outliers so SVDQuant significantly reduces MSE
    if w.ndim == 2:
        u = rng.normal(0.0, 2.5, size=(shape[0], 2)).astype(np.float32)
        v = rng.normal(0.0, 1.5, size=(2, shape[1])).astype(np.float32)
        w = w + u @ v
    else:
        for e in range(shape[0]):
            u = rng.normal(0.0, 2.5, size=(shape[1], 2)).astype(np.float32)
            v = rng.normal(0.0, 1.5, size=(2, shape[2])).astype(np.float32)
            w[e] = w[e] + u @ v
    return w


def test_e8_voronoi_and_packers():
    # Verify E8/2E8 LUT has 256 valid E8 lattice points (all int even-sum or all half-int even-sum)
    lut = nfe.build_e8_q2_lut()
    assert lut.shape == (256, 8) and lut.dtype == np.float32
    for row in lut:
        is_int = np.all(np.abs(row - np.round(row)) < 1e-5) and (int(np.sum(np.round(row))) % 2 == 0)
        is_half = np.all(np.abs((row - 0.5) - np.round(row - 0.5)) < 1e-5) and (int(np.sum(np.round(row - 0.5))) % 2 == 0)
        assert is_int or is_half, f"Not an E8 lattice point: {row}"

    # 2D & 3D NestQuant E8 q=2, q=4 with and without SVDQuant
    w2d = _make_outlier_weight((32, 128), seed=11)
    p_q4 = nfe.pack_nestquant_e8(w2d, q=4, group_size=64, svdquant_rank=0)
    p_q4_svdq = nfe.pack_nestquant_e8(w2d, q=4, group_size=64, svdquant_rank=4)
    w_hat = nfe.decode_nestquant_e8(p_q4)
    w_hat_svdq = nfe.decode_nestquant_e8(p_q4_svdq)
    mse_plain = float(np.mean((w2d - w_hat) ** 2))
    mse_svdq = float(np.mean((w2d - w_hat_svdq) ** 2))
    assert mse_svdq < mse_plain * 0.25, f"SVDQuant should crush outlier MSE: plain={mse_plain} vs svdq={mse_svdq}"

    w3d = _make_outlier_weight((4, 24, 128), seed=17)
    for q in (2, 3, 4):
        p3 = nfe.pack_nestquant_e8(w3d, q=q, group_size=64, svdquant_rank=4)
        assert p3["codes"].shape == (4, 24, 16)
        assert p3["codes"].dtype == (np.uint8 if q == 2 else np.uint16)
        assert p3["scales"].shape == (4, 24, 2) and p3["scales"].dtype == np.float16
        assert p3["l1"].shape == (4, 24, 4) and p3["l2"].shape == (4, 4, 128)
        rec = nfe.decode_nestquant_e8(p3)
        assert rec.shape == w3d.shape
        rel = float(np.linalg.norm(w3d - rec) / np.linalg.norm(w3d))
        assert rel < (0.35 if q == 2 else 0.15), f"NestQuant E8 q={q} rel err too high: {rel}"


def test_flute_packers():
    w2d = _make_outlier_weight((32, 128), seed=21)
    p2 = nfe.pack_flute(w2d, bits=2, group_size=64, svdquant_rank=0)
    p2_svdq = nfe.pack_flute(w2d, bits=2, group_size=64, svdquant_rank=4)
    p4 = nfe.pack_flute(w2d, bits=4, group_size=64, svdquant_rank=0)

    assert p2["packed"].shape == (32, 32) and p2["vec_lut"].shape == (256 * 4,)
    assert p4["packed"].shape == (32, 64) and p4["vec_lut"].shape == (256 * 2,)

    mse2 = float(np.mean((w2d - nfe.decode_flute(p2)) ** 2))
    mse2_svdq = float(np.mean((w2d - nfe.decode_flute(p2_svdq)) ** 2))
    mse4 = float(np.mean((w2d - nfe.decode_flute(p4)) ** 2))
    assert mse2_svdq < mse2 * 0.25, f"FLUTE+SVDQuant MSE check failed: {mse2_svdq} vs {mse2}"
    assert mse4 < mse2 * 0.15, f"FLUTE 4-bit should beat 2-bit: {mse4} vs {mse2}"


def test_qtip_packer():
    rng = np.random.default_rng(31)
    w = rng.normal(0.0, 1.0, size=(3, 16, 128)).astype(np.float32)
    p = nfe.pack_qtip(w, L=8, R=2, group_size=64)
    assert p["packed"].shape == (3, 16, 32)
    assert p["scales"].shape == (3, 16, 2) and p["scales"].dtype == np.float16
    assert p["init_states"].shape == (3, 16, 2) and p["init_states"].dtype == np.uint16
    assert p["codebook"].shape == (256,) and p["codebook"].dtype == np.float32
    rec = nfe.decode_qtip(p)
    mse = float(np.mean((w - rec) ** 2))
    assert mse < 0.16, f"QTIP 2-bit Viterbi Gaussian MSE too high: {mse}"


def test_gguf_tensor_layout_roundtrip():
    rng = np.random.default_rng(42)
    w_e8 = rng.normal(0.0, 0.5, size=(32, 128)).astype(np.float32)
    w_fl = rng.normal(0.0, 0.5, size=(4, 24, 128)).astype(np.float32)
    w_qt = rng.normal(0.0, 0.5, size=(4, 16, 128)).astype(np.float32)

    with tempfile.TemporaryDirectory() as td:
        path = Path(td) / "layout.gguf"
        writer = gguf.GGUFWriter(str(path), "glm-dsa")
        nfe.quantize_and_write_gguf(writer, "blk.0.ffn_gate.weight", w_e8, fmt="nestquant_e8_q4", group_size=64, svdquant_rank=8)
        nfe.quantize_and_write_gguf(writer, "blk.3.ffn_down_exps.weight", w_fl, fmt="flute_2b", group_size=64, svdquant_rank=4)
        nfe.quantize_and_write_gguf(writer, "blk.4.ffn_up_exps.weight", w_qt, fmt="qtip_2b", group_size=64, qtip_L=8)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        reader = gguf.GGUFReader(str(path))
        tmap = {t.name: t for t in reader.tensors}

        # Check NestQuant E8 2D + SVDQuant shapes (GGUF shape is [ne0, ne1, ...])
        assert tuple(tmap["blk.0.ffn_gate.weight.e8.codes"].shape) == (16, 32)
        assert tmap["blk.0.ffn_gate.weight.e8.codes"].tensor_type == gguf.GGMLQuantizationType.I16
        assert tuple(tmap["blk.0.ffn_gate.weight.e8.scales"].shape) == (2, 32)
        assert tmap["blk.0.ffn_gate.weight.e8.scales"].tensor_type == gguf.GGMLQuantizationType.F16
        assert tuple(tmap["blk.0.ffn_gate.weight.svdq.l1"].shape) == (8, 32)
        assert tuple(tmap["blk.0.ffn_gate.weight.svdq.l2"].shape) == (128, 8)
        assert int(reader.get_field("nestquant.blk.0.ffn_gate.weight.q").contents()) == 4
        assert int(reader.get_field("nestquant.blk.0.ffn_gate.weight.group_size").contents()) == 64
        assert int(reader.get_field("nestquant.blk.0.ffn_gate.weight.rank").contents()) == 8

        # Check FLUTE 3D + SVDQuant shapes
        assert tuple(tmap["blk.3.ffn_down_exps.weight.flute.packed"].shape) == (32, 24, 4)
        assert tmap["blk.3.ffn_down_exps.weight.flute.packed"].tensor_type == gguf.GGMLQuantizationType.I8
        assert tuple(tmap["blk.3.ffn_down_exps.weight.flute.scales"].shape) == (2, 24, 4)
        assert tuple(tmap["blk.3.ffn_down_exps.weight.flute.vec_lut"].shape) == (1024,)
        assert tmap["blk.3.ffn_down_exps.weight.flute.vec_lut"].tensor_type == gguf.GGMLQuantizationType.F32
        assert tuple(tmap["blk.3.ffn_down_exps.weight.svdq.l1"].shape) == (4, 24, 4)
        assert tuple(tmap["blk.3.ffn_down_exps.weight.svdq.l2"].shape) == (128, 4, 4)
        assert int(reader.get_field("flute.blk.3.ffn_down_exps.weight.bits").contents()) == 2
        assert int(reader.get_field("flute.blk.3.ffn_down_exps.weight.group_size").contents()) == 64
        assert int(reader.get_field("flute.blk.3.ffn_down_exps.weight.rank").contents()) == 4

        # Check QTIP 3D shapes
        assert tuple(tmap["blk.4.ffn_up_exps.weight.qtip.packed"].shape) == (32, 16, 4)
        assert tmap["blk.4.ffn_up_exps.weight.qtip.packed"].tensor_type == gguf.GGMLQuantizationType.I8
        assert tuple(tmap["blk.4.ffn_up_exps.weight.qtip.scales"].shape) == (2, 16, 4)
        assert tuple(tmap["blk.4.ffn_up_exps.weight.qtip.init_states"].shape) == (2, 16, 4)
        assert tmap["blk.4.ffn_up_exps.weight.qtip.init_states"].tensor_type == gguf.GGMLQuantizationType.I16
        assert tuple(tmap["blk.4.ffn_up_exps.weight.qtip.codebook"].shape) == (256,)
        assert int(reader.get_field("qtip.blk.4.ffn_up_exps.weight.d_in").contents()) == 128
        assert int(reader.get_field("qtip.blk.4.ffn_up_exps.weight.L").contents()) == 8
        assert int(reader.get_field("qtip.blk.4.ffn_up_exps.weight.R").contents()) == 2
        assert int(reader.get_field("qtip.blk.4.ffn_up_exps.weight.group_size").contents()) == 64


def test_glm53_moe_hybrid_repack_all_cliff_formats():
    from safetensors.numpy import save_file

    rng = np.random.default_rng(99)
    n_e, d_in, d_mid = 4, 64, 32
    rank = 8
    rb = (rank + 7) // 8
    layers = [3, 4, 5, 6, 7, 8]

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        teacher_path = td_p / "teacher.gguf"
        art_path = td_p / "artifact.safetensors"
        out_path = td_p / "hybrid_out.gguf"

        # 1. Synthetic glm-dsa teacher GGUF
        tw = gguf.GGUFWriter(str(teacher_path), "glm-dsa")
        tw.add_uint32("glm-dsa.block_count", 9)
        tw.add_uint32("glm-dsa.expert_count", n_e)
        tw.add_tensor("token_embd.weight", rng.normal(0, 0.1, (16, d_in)).astype(np.float16))
        for L in layers:
            tw.add_tensor(f"blk.{L}.ffn_gate_inp.weight", rng.normal(0, 0.1, (n_e, d_in)).astype(np.float32))
            tw.add_tensor(f"blk.{L}.ffn_gate_exps.weight", rng.normal(0, 0.4, (n_e, d_mid, d_in)).astype(np.float16))
            tw.add_tensor(f"blk.{L}.ffn_up_exps.weight", rng.normal(0, 0.4, (n_e, d_mid, d_in)).astype(np.float16))
            tw.add_tensor(f"blk.{L}.ffn_down_exps.weight", rng.normal(0, 0.4, (n_e, d_in, d_mid)).astype(np.float16))
        tw.write_header_to_file()
        tw.write_kv_data_to_file()
        tw.write_tensors_to_file()
        tw.close()

        # 2. Synthetic LittleBit trained artifact covering all layers
        st_tensors = {}
        stacks_meta = {}
        for L in layers:
            for kind, d_o, d_i in (("gate", d_mid, d_in), ("up", d_mid, d_in), ("down", d_in, d_mid)):
                stem = f"model.layers.{L}.mlp.experts.{kind}"
                stacks_meta[stem] = {"experts": n_e, "rank": rank, "paths": ["pri"]}
                st_tensors[f"{stem}.pri.u_bits"] = rng.integers(-128, 127, size=(n_e, d_o, rb), dtype=np.int8)
                st_tensors[f"{stem}.pri.v_bits"] = rng.integers(-128, 127, size=(n_e, d_i, rb), dtype=np.int8)
                st_tensors[f"{stem}.pri.h"] = np.ones((n_e, d_o), dtype=np.float16)
                st_tensors[f"{stem}.pri.g"] = np.ones((n_e, d_i), dtype=np.float16)
                st_tensors[f"{stem}.pri.l"] = np.ones((n_e, rank), dtype=np.float16)
        save_file(st_tensors, str(art_path), metadata={"stacks": json.dumps(stacks_meta)})

        # 3. Hybrid plan covering LittleBit + all 5 new NestQuant/FLUTE/QTIP cliff formats + SVDQuant rank=4
        hybrid_plan = {
            3: "littlebit_submoe",
            4: "nestquant_e8_q2",
            5: "nestquant_e8_q4",
            6: "flute_2b",
            7: "flute_4b",
            8: "qtip_2b",
        }
        stats = glm53_moe.repack(
            str(art_path),
            str(teacher_path),
            str(out_path),
            hybrid_plan=hybrid_plan,
            svdquant_rank=4,
            cliff_group_size=32,
            log=lambda *a, **k: None,
        )
        assert stats["layers"] == 6
        assert stats["hybrid_cliff_layers"] == 5

        # 4. Read back with gguf.GGUFReader and verify all emitted tensors & metadata
        reader = gguf.GGUFReader(str(out_path))
        tmap = {t.name: t for t in reader.tensors}

        # Layer 3 -> LittleBit
        assert "blk.3.ffn_gate_exps.weight.lb.u_sign" in tmap
        # Layer 4 -> NestQuant E8 q=2 + SVDQuant
        assert tmap["blk.4.ffn_gate_exps.weight.e8.codes"].tensor_type == gguf.GGMLQuantizationType.I8
        assert tuple(tmap["blk.4.ffn_gate_exps.weight.e8.codes"].shape) == (d_in // 8, d_mid, n_e)
        assert "blk.4.ffn_gate_exps.weight.svdq.l1" in tmap
        assert "blk.4.ffn_gate_exps.weight.svdq.l2" in tmap
        assert int(reader.get_field("nestquant.blk.4.ffn_gate_exps.weight.q").contents()) == 2
        assert int(reader.get_field("nestquant.blk.4.ffn_gate_exps.weight.rank").contents()) == 4
        # Layer 5 -> NestQuant E8 q=4 + SVDQuant
        assert tmap["blk.5.ffn_down_exps.weight.e8.codes"].tensor_type == gguf.GGMLQuantizationType.I16
        assert tuple(tmap["blk.5.ffn_down_exps.weight.e8.codes"].shape) == (d_mid // 8, d_in, n_e)
        assert int(reader.get_field("nestquant.blk.5.ffn_down_exps.weight.q").contents()) == 4
        # Layer 6 -> FLUTE 2-bit + SVDQuant
        assert tuple(tmap["blk.6.ffn_up_exps.weight.flute.packed"].shape) == (d_in // 4, d_mid, n_e)
        assert tuple(tmap["blk.6.ffn_up_exps.weight.flute.vec_lut"].shape) == (1024,)
        assert "blk.6.ffn_up_exps.weight.svdq.l1" in tmap
        assert int(reader.get_field("flute.blk.6.ffn_up_exps.weight.bits").contents()) == 2
        # Layer 7 -> FLUTE 4-bit + SVDQuant
        assert tuple(tmap["blk.7.ffn_gate_exps.weight.flute.packed"].shape) == (d_in // 2, d_mid, n_e)
        assert tuple(tmap["blk.7.ffn_gate_exps.weight.flute.vec_lut"].shape) == (512,)
        assert int(reader.get_field("flute.blk.7.ffn_gate_exps.weight.bits").contents()) == 4
        # Layer 8 -> QTIP 2-bit
        assert tuple(tmap["blk.8.ffn_down_exps.weight.qtip.packed"].shape) == ((d_mid * 2 + 7) // 8, d_in, n_e)
        assert "blk.8.ffn_down_exps.weight.qtip.init_states" in tmap
        assert "blk.8.ffn_down_exps.weight.qtip.codebook" in tmap
        assert int(reader.get_field("qtip.blk.8.ffn_down_exps.weight.R").contents()) == 2
        assert int(reader.get_field("littlebit.svdquant_rank").contents()) == 4


def test_hybrid_evopress_formats_and_svdquant_bytes():
    try:
        import hybrid_evopress as he
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            print("[SKIP] test_hybrid_evopress_formats_and_svdquant_bytes (torch not installed locally)")
            return
        raise
    for fmt in ("nestquant_e8_q2", "nestquant_e8_q4", "flute_2b", "flute_4b", "qtip_2b"):
        assert fmt in he.HYBRID_FORMATS
        b0 = he.layer_format_bytes(fmt, n_experts=16, d_in=512, d_mid=256, svdquant_rank=0)
        b16 = he.layer_format_bytes(fmt, n_experts=16, d_in=512, d_mid=256, svdquant_rank=16)
        assert b0 > 0
        if fmt != "qtip_2b":
            assert b16 > b0, f"SVDQuant rank=16 should increase byte cost for {fmt}"

    # Verify CLI --cliff-format and --svdquant-rank parse & solve cleanly
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        curves_p = td_p / "curves.json"
        out_p = td_p / "plan.json"
        curves = {
            str(L): {"littlebit_submoe": 0.05 + 0.02 * L, "nestquant_e8_q4": 0.01}
            for L in range(4)
        }
        curves_p.write_text(json.dumps(curves))
        he.main([
            "solve",
            "--kl-curves", str(curves_p),
            "--n-experts", "8",
            "--d-in", "256",
            "--d-mid", "128",
            "--budget-gib", "1.0",
            "--fixed-gib", "0.1",
            "--cliff-format", "nestquant_e8_q4",
            "--svdquant-rank", "16",
            "--out", str(out_p),
        ])
        loaded = json.loads(out_p.read_text())
        assert loaded["summary"]["svdquant_rank"] == 16
        assert set(loaded["layers"].values()) <= {"littlebit_submoe", "nestquant_e8_q4"}


if __name__ == "__main__":
    test_e8_voronoi_and_packers()
    print("[PASS] test_e8_voronoi_and_packers")
    test_flute_packers()
    print("[PASS] test_flute_packers")
    test_qtip_packer()
    print("[PASS] test_qtip_packer")
    test_gguf_tensor_layout_roundtrip()
    print("[PASS] test_gguf_tensor_layout_roundtrip")
    test_glm53_moe_hybrid_repack_all_cliff_formats()
    print("[PASS] test_glm53_moe_hybrid_repack_all_cliff_formats")
    test_hybrid_evopress_formats_and_svdquant_bytes()
    print("[PASS] test_hybrid_evopress_formats_and_svdquant_bytes")
    print("test_nestquant_flute_export: ALL OK")
