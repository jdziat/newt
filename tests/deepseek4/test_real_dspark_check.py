"""The real-weight DSpark check (tests/deepseek4/real_dspark_check.py + the dsv4-dspark-run tool) verified end to end on the TINY checkpoint, before it touches real weights:
tool output vs RefDSpark on the same checkpoint passes; each deliberate corruption (an id, a scaled logit row, a different input, a corrupted weight in the reference) fails;
the stage-only GGUF and the full-with-stages GGUF give byte-identical tool output.

Needs DSV4_TEST_GGUF (the directory of tests/deepseek4/make_tiny_gguf.py) and DSV4_DSPARK_RUN (the built dsv4-dspark-run); skipped without them.
Run: /tmp/dsv4venv/bin/python -I -m pytest tests/deepseek4/test_real_dspark_check.py
"""
from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "gguf-py"))

import make_tiny_checkpoint as mtc  # noqa: E402
import make_tiny_gguf as mtg  # noqa: E402

GGUF_DIR = os.environ.get("DSV4_TEST_GGUF")
RUN_BIN = os.environ.get("DSV4_DSPARK_RUN")
pytestmark = pytest.mark.skipif(not GGUF_DIR or not RUN_BIN, reason="DSV4_TEST_GGUF / DSV4_DSPARK_RUN not set")
CHECK = HERE / "real_dspark_check.py"


def py(*args, **kw):
    return subprocess.run([sys.executable, "-I", str(CHECK), *map(str, args)], capture_output=True, text=True, **kw)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    d = tmp_path_factory.mktemp("rdc")
    mtg.configure()
    ck = d / "ck"
    mtc.make_checkpoint(ck, hidden=mtg.HIDDEN, vocab=mtg.VOCAB, n_experts=mtg.N_EXPERTS, moe_inter=96)
    rng = np.random.default_rng(3)
    ids = {"bos": 0, "texts": [{"text": "t", "ids": [0] + rng.integers(1, mtg.VOCAB, 9).tolist()},
                              {"text": "t", "ids": [0] + rng.integers(1, mtg.VOCAB, 30).tolist()}]}     # q = 8 (ring not full) and q = 29 (window 16: wrapped)
    (d / "ids.json").write_text(json.dumps(ids))
    cases = d / "cases"
    cases.mkdir()
    r = py("make-cases", "--ids", d / "ids.json", "--ckpt", ck, "--out", cases)
    assert r.returncode == 0, r.stderr
    r = py("ref", "--ckpt", ck, "--cases", cases, "--out", d / "ref.npz", "--quant", "f32")
    assert r.returncode == 0, r.stderr[-3000:]
    r = py("ref", "--ckpt", ck, "--cases", cases, "--out", d / "none.npz", "--quant", "none")
    assert r.returncode == 0, r.stderr[-3000:]
    runs = {}
    for name in ("dsv4-tiny-stages-f32.gguf", "dsv4-tiny-mtp-f32.gguf"):
        out = d / (name + ".out")
        p = subprocess.run([RUN_BIN, str(Path(GGUF_DIR) / name), str(cases / "in.bin"), str(out), "--threads", "2", "--no-mmap"], capture_output=True, text=True)
        assert p.returncode == 0, p.stderr[-3000:]
        runs[name] = out
    return d, ck, cases, runs


def compare(world, run=None, ref=None, cases=None, extra=()):
    d, ck, c, runs = world
    out = d / "report.json"
    r = py("compare", "--cases", cases or c, "--run", run or runs["dsv4-tiny-stages-f32.gguf"], "--ref", ref or d / "ref.npz", "--ref-none", d / "none.npz", "--ckpt", ck, "--out", out, *extra)
    return r, json.loads(out.read_text())


def test_tool_matches_reference_and_passes(world):
    r, rep = compare(world)
    assert r.returncode == 0, r.stdout + r.stderr[-2000:]
    assert rep["verdict"] == "PASS" and rep["ids_all_equal"]
    assert rep["worst"]["logits"] < 1e-4 and rep["worst"]["stage"] < 1e-4 and rep["worst"]["conf"] < 1e-3, rep["worst"]
    assert rep["sanity"]["markov_alone_on_real_text"]["pairs"] > 10


def test_stage_only_and_full_gguf_outputs_are_byte_identical(world):
    d, ck, c, runs = world
    a = runs["dsv4-tiny-stages-f32.gguf"].read_bytes()
    b = runs["dsv4-tiny-mtp-f32.gguf"].read_bytes()
    # the trailing double of every case is the wall time: compare everything else
    assert len(a) == len(b)
    n, block, V, dim, n_stage, hc = struct.unpack_from("<6i", a, 0)
    per = 4 * (block + 1) + 4 * block * V + 4 * block * dim + 4 * block + 4 * n_stage * block * hc * dim
    off = 24
    for _ in range(n):
        assert a[off:off + per] == b[off:off + per]
        off += per + 8


def test_a_wrong_id_fails(world):
    d, ck, c, runs = world
    raw = bytearray(runs["dsv4-tiny-stages-f32.gguf"].read_bytes())
    struct.pack_into("<i", raw, 24 + 4 * 2, (struct.unpack_from("<i", raw, 24 + 4 * 2)[0] + 1) % 96)    # drafted id 2 of case 0
    bad = d / "bad_id.out"
    bad.write_bytes(bytes(raw))
    r, rep = compare(world, run=bad)
    assert r.returncode == 1 and rep["verdict"] == "FAIL" and not rep["ids_all_equal"]


def test_a_scaled_logit_row_fails(world):
    d, ck, c, runs = world
    raw = bytearray(runs["dsv4-tiny-stages-f32.gguf"].read_bytes())
    n, block, V, dim, n_stage, hc = struct.unpack_from("<6i", raw, 0)
    off = 24 + 4 * (block + 1)
    lg = np.frombuffer(raw, dtype="<f4", count=block * V, offset=off).copy().reshape(block, V)
    lg[1] *= 1.01                                    # a 1 percent error in one row
    raw[off:off + lg.nbytes] = lg.astype("<f4").tobytes()
    bad = d / "bad_logit.out"
    bad.write_bytes(bytes(raw))
    r, rep = compare(world, run=bad)
    assert r.returncode == 1 and rep["worst"]["logits"] > 2e-3 and rep["verdict"] == "FAIL"


def test_different_input_fails(world):
    """the tool run on ANOTHER input against the reference of this one (a tool that ignored its input file would pass the other tests, not this one)"""
    d, ck, c, runs = world
    other = d / "cases2"
    other.mkdir(exist_ok=True)
    r = py("make-cases", "--ids", d / "ids.json", "--ckpt", ck, "--out", other, "--seed", "99")
    assert r.returncode == 0, r.stderr
    out = d / "other.out"
    p = subprocess.run([RUN_BIN, str(Path(GGUF_DIR) / "dsv4-tiny-stages-f32.gguf"), str(other / "in.bin"), str(out), "--threads", "2", "--no-mmap"], capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    r, rep = compare(world, run=out)
    assert r.returncode == 1 and rep["verdict"] == "FAIL" and rep["worst"]["logits"] > 2e-3


def test_a_corrupted_reference_weight_fails(world, tmp_path):
    """RED half for the reference side: the reference run on a checkpoint whose mtp.1 wo_b scale byte is changed no longer agrees with the tool"""
    d, ck, c, runs = world
    bad = tmp_path / "ck_bad"
    import shutil
    shutil.copytree(ck, bad)
    for sh in sorted(bad.glob("*.safetensors")):
        raw = bytearray(sh.read_bytes())
        n = struct.unpack("<Q", raw[:8])[0]
        h = json.loads(raw[8:8 + n])
        if "mtp.1.attn.wo_b.scale" in h:
            lo, hi = h["mtp.1.attn.wo_b.scale"]["data_offsets"]
            raw[8 + n + lo] = (raw[8 + n + lo] + 1) % 255          # one e8m0 byte x2
            sh.write_bytes(bytes(raw))
    r = py("ref", "--ckpt", bad, "--cases", c, "--out", tmp_path / "bad.npz", "--quant", "f32")
    assert r.returncode == 0, r.stderr[-2000:]
    r, rep = compare(world, ref=tmp_path / "bad.npz")
    assert r.returncode == 1 and rep["worst"]["logits"] > 2e-3 or not rep["ids_all_equal"], rep["worst"]


def test_the_reference_weights_equal_the_gguf_and_a_wrong_gguf_is_detected(world, tmp_path):
    """the calibration step: the reference's (de)quantized weights are exactly what the GGUF holds, tensor by tensor; the stage GGUF of a DIFFERENT conversion type is not"""
    d, ck, c, runs = world
    r = py("weights", "--ckpt", ck, "--gguf", Path(GGUF_DIR) / "dsv4-tiny-stages-f32.gguf", "--out", tmp_path / "w.json", "--quant", "f32")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rep = json.loads((tmp_path / "w.json").read_text())
    assert rep["worst"] == 0.0 and len(rep["tensors"]) > 20
    # the q8_0 conversion's weights differ from the exact f32 reference (Q8_0 rounding): the check must notice
    r = py("weights", "--ckpt", ck, "--gguf", Path(GGUF_DIR) / "dsv4-tiny-stages.gguf", "--out", tmp_path / "w2.json", "--quant", "f32")
    assert r.returncode == 1 and json.loads((tmp_path / "w2.json").read_text())["worst"] > 0.0
