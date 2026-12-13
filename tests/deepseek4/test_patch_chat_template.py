"""scripts/dsv4-patch-chat-template.py on tiny synthetic GGUFs (no big files needed): only the chat-template KV changes, every tensor byte and tensor info is
identical, the data section stays aligned, and the file loads with gguf-py.
Run: /tmp/dsv4venv/bin/python -I -m pytest tests/deepseek4/test_patch_chat_template.py"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFValueType as VT  # noqa: E402

SCRIPT = ROOT / "scripts" / "dsv4-patch-chat-template.py"
spec = importlib.util.spec_from_file_location("dsv4_patch", SCRIPT)
patcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patcher)

DSML = (ROOT / "models" / "templates" / "deepseek-ai-DeepSeek-V4-Flash.jinja").read_text(encoding="utf-8")


def make(path: Path, template: str | None = "SIMPLE TEMPLATE", alignment: int | None = None, order_template_last=False):
    rng = np.random.default_rng(7)
    w = gguf.GGUFWriter(str(path), "deepseek4")
    if alignment is not None:
        w.add_key_value("general.alignment", alignment, VT.UINT32)
        w.data_alignment = alignment
    w.add_key_value("general.name", "tiny", VT.STRING)
    w.add_key_value("deepseek4.block_count", 2, VT.UINT32)
    w.add_key_value("tokenizer.ggml.tokens", [f"tok{i}▁é日本" for i in range(300)], VT.ARRAY, VT.STRING)
    w.add_key_value("tokenizer.ggml.token_type", [1] * 300, VT.ARRAY, VT.INT32)
    if template is not None and not order_template_last:
        w.add_key_value("tokenizer.chat_template", template, VT.STRING)
    w.add_key_value("deepseek4.rope.freq", 10000.0, VT.FLOAT32)
    w.add_key_value("tokenizer.ggml.add_bos", True, VT.BOOL)
    if template is not None and order_template_last:
        w.add_key_value("tokenizer.chat_template", template, VT.STRING)
    for i in range(5):
        w.add_tensor(f"blk.{i}.w", rng.standard_normal((7 + i, 13)).astype(np.float32))
    w.add_tensor("blk.q8", rng.integers(0, 255, size=(4, 34), dtype=np.uint8), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def read(path: Path):
    r = gguf.GGUFReader(str(path))
    return r, {t.name: bytes(t.data.tobytes()) for t in r.tensors}


def fields_but_template(r):
    return {k: (str(f.types), bytes(f.parts[-1].tobytes()) if f.types[0] != VT.ARRAY else b"", len(f.data)) for k, f in r.fields.items()
            if k != "tokenizer.chat_template" and not k.startswith("GGUF.")}


@pytest.mark.parametrize("old,new", [
    ("SIMPLE TEMPLATE", DSML),                       # much longer
    (DSML, "short"),                                  # shorter
    ("SIMPLE TEMPLATE", "SIMPLE TEMPLATE"),           # same length
    ("x" * 31, "y" * 33),                             # moves the data start across an alignment boundary
])
@pytest.mark.parametrize("alignment", [None, 64, 128])
@pytest.mark.parametrize("last", [False, True])
def test_replaces_only_the_template(tmp_path, old, new, alignment, last):
    src, dst = tmp_path / "src.gguf", tmp_path / "dst.gguf"
    make(src, old, alignment, last)
    rep = patcher.patch(src, dst, new, verify_data=True)
    rs, ts = read(src)
    rd, td = read(dst)
    assert rep["kv_count"] == len(rs.fields) - sum(k.startswith("GGUF.") for k in rs.fields) == len([k for k in rd.fields if not k.startswith("GGUF.")])   # replaced in place: same count
    assert dst.stat().st_size == rep["dst_size"]
    assert rd.fields["tokenizer.chat_template"].contents() == new
    assert rs.fields["tokenizer.chat_template"].contents() == old                # the source is untouched
    assert ts == td                                                               # every tensor byte
    assert [(t.name, t.tensor_type, list(t.shape)) for t in rs.tensors] == [(t.name, t.tensor_type, list(t.shape)) for t in rd.tensors]
    assert fields_but_template(rs) == fields_but_template(rd)
    assert rd.data_offset % (alignment or 32) == 0
    assert rd.fields["tokenizer.ggml.tokens"].contents() == [f"tok{i}▁é日本" for i in range(300)]


def test_appends_when_there_is_no_template(tmp_path):
    src, dst = tmp_path / "src.gguf", tmp_path / "dst.gguf"
    make(src, None)
    assert "tokenizer.chat_template" not in read(src)[0].fields
    rep = patcher.patch(src, dst, DSML, verify_data=True)
    rs, ts = read(src)
    rd, td = read(dst)
    n_src = len([k for k in rs.fields if not k.startswith("GGUF.")])
    assert rep["kv_count"] == n_src + 1 == len([k for k in rd.fields if not k.startswith("GGUF.")])   # one KV appended
    assert rd.fields["tokenizer.chat_template"].contents() == DSML
    assert ts == td and fields_but_template(rs) == fields_but_template(rd)


def test_refuses_to_overwrite_and_leaves_no_partial_file(tmp_path):
    src, dst = tmp_path / "src.gguf", tmp_path / "dst.gguf"
    make(src)
    dst.write_bytes(b"keep me")
    with pytest.raises(FileExistsError):
        patcher.patch(src, dst, DSML)
    assert dst.read_bytes() == b"keep me" and not (tmp_path / "dst.gguf.partial").exists()
    # a failed verification removes the partial file and never creates the destination
    dst2 = tmp_path / "dst2.gguf"
    orig = patcher.verify
    patcher.verify = lambda *a, **k: (_ for _ in ()).throw(ValueError("boom"))
    try:
        with pytest.raises(ValueError, match="boom"):
            patcher.patch(src, dst2, DSML)
    finally:
        patcher.verify = orig
    assert not dst2.exists() and not (tmp_path / "dst2.gguf.partial").exists()


def test_dry_run_writes_nothing_and_cli_works(tmp_path):
    src, dst = tmp_path / "src.gguf", tmp_path / "dst.gguf"
    make(src)
    tpl = tmp_path / "t.jinja"
    tpl.write_text("{{ bos_token }}NEW", encoding="utf-8")
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(src), str(dst), "--template", str(tpl), "--dry-run"], capture_output=True, text=True)
    assert r.returncode == 0 and "dry run" in r.stdout and not dst.exists()
    r = subprocess.run([sys.executable, "-I", str(SCRIPT), str(src), str(dst), "--template", str(tpl)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert read(dst)[0].fields["tokenizer.chat_template"].contents() == "{{ bos_token }}NEW"
    again = subprocess.run([sys.executable, "-I", str(SCRIPT), str(src), str(dst), "--template", str(tpl)], capture_output=True, text=True)
    assert again.returncode != 0


def test_detects_corrupted_copy(tmp_path):
    """verify() is not a rubber stamp: flipping a tensor byte, or editing a tensor info, in the copy is caught."""
    src, dst = tmp_path / "src.gguf", tmp_path / "dst.gguf"
    make(src)
    patcher.patch(src, dst, DSML)
    s, d = patcher.Gguf(src), patcher.Gguf(dst)
    raw = bytearray(dst.read_bytes())
    raw[d.data_start + 3] ^= 0xFF
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="tensor data differs"):
        patcher.verify(src, bad, DSML, s.n_kv, full=True)
    raw = bytearray(dst.read_bytes())
    raw[d.kv_end + 20] ^= 0x01
    bad.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="tensor info"):
        patcher.verify(src, bad, DSML, s.n_kv, full=False)
