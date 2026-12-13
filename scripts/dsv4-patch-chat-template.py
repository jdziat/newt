#!/usr/bin/env python3
"""Rewrite only `tokenizer.chat_template` of a GGUF, in a COPY, streaming; every tensor byte is copied verbatim.

    python3 scripts/dsv4-patch-chat-template.py SRC.gguf DST.gguf [--template models/templates/deepseek-ai-DeepSeek-V4-Flash.jinja] [--dry-run] [--verify-data]

Why this is cheap and safe: a GGUF is  header | KV section | tensor infos | padding | tensor data.  Tensor-info offsets are relative to the start of the
data section, so replacing one KV only moves where the data section starts; the tensor infos are copied byte for byte and the padding is recomputed
(`general.alignment`, default 32). Nothing is decoded, nothing is re-quantised, RAM use is one 64 MiB buffer.

* SRC is only read. DST must not exist; it is written as DST.partial and renamed on success, so a crash never leaves a half file under the final name.
* Disk: DST is a full copy (the size of SRC); there is no in-place mode on purpose.
* If SRC has no `tokenizer.chat_template` KV one is appended (kv_count + 1).
* Checks after writing: DST parses, its chat template is the new one, kv/tensor counts are as expected, the tensor-info block is byte-identical, and the first and
  last 256 MiB of tensor data equal SRC's. `--verify-data` compares the whole data section (reads both files once more).

Only needs the python standard library.
"""
from __future__ import annotations

import argparse
import os
import struct
import sys
from pathlib import Path

KEY = "tokenizer.chat_template"
DEFAULT_TEMPLATE = Path(__file__).resolve().parent.parent / "models" / "templates" / "deepseek-ai-DeepSeek-V4-Flash.jinja"
MAGIC = b"GGUF"
CHUNK = 64 * 1024 * 1024
EDGE = 256 * 1024 * 1024

# GGUF value types
U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 = range(13)
_SCALAR = {U8: "<B", I8: "<b", U16: "<H", I16: "<h", U32: "<I", I32: "<i", F32: "<f", BOOL: "<?", U64: "<Q", I64: "<q", F64: "<d"}


class Gguf:
    """Offsets of the parts of a GGUF file (version 2 or 3); values are decoded only where this script needs them."""

    def __init__(self, path: Path):
        self.path = path
        self.size = path.stat().st_size
        with open(path, "rb") as f:
            self.f = f
            head = f.read(24)
            if head[:4] != MAGIC:
                raise ValueError(f"{path}: not a GGUF file")
            self.version, self.n_tensors, self.n_kv = struct.unpack("<IQQ", head[4:24])
            if self.version not in (2, 3):
                raise ValueError(f"{path}: GGUF version {self.version} (only 2 and 3 are handled)")
            self.kv_start = 24
            self.template_span: tuple[int, int] | None = None
            self.template: str | None = None
            self.alignment = 32
            pos = 24
            for _ in range(self.n_kv):
                start = pos
                key, pos = self._string(pos)
                (vt,) = struct.unpack("<I", self._read(pos, 4))
                pos += 4
                if key == KEY:
                    if vt != STR:
                        raise ValueError(f"{path}: {KEY} is not a string (type {vt})")
                    self.template, _ = self._string(pos)
                value_start = pos
                pos = self._skip(vt, pos)
                if key == KEY:
                    self.template_span = (start, pos)
                elif key == "general.alignment":
                    (self.alignment,) = struct.unpack(_SCALAR[vt], self._read(value_start, struct.calcsize(_SCALAR[vt])))
            self.kv_end = pos
            for _ in range(self.n_tensors):
                _, pos = self._string(pos)
                (nd,) = struct.unpack("<I", self._read(pos, 4))
                pos += 4 + 8 * nd + 4 + 8
            self.infos_end = pos
            self.data_start = (pos + self.alignment - 1) // self.alignment * self.alignment

    def _read(self, pos: int, n: int) -> bytes:
        self.f.seek(pos)
        b = self.f.read(n)
        if len(b) != n:
            raise ValueError(f"{self.path}: truncated at {pos}")
        return b

    def _string(self, pos: int) -> tuple[str, int]:
        (n,) = struct.unpack("<Q", self._read(pos, 8))
        return self._read(pos + 8, n).decode("utf-8"), pos + 8 + n

    def _skip(self, vt: int, pos: int) -> int:
        if vt in _SCALAR:
            return pos + struct.calcsize(_SCALAR[vt])
        if vt == STR:
            (n,) = struct.unpack("<Q", self._read(pos, 8))
            return pos + 8 + n
        if vt == ARR:
            et, n = struct.unpack("<IQ", self._read(pos, 12))
            pos += 12
            if et in _SCALAR:
                return pos + n * struct.calcsize(_SCALAR[et])
            for _ in range(n):
                pos = self._skip(et, pos)
            return pos
        raise ValueError(f"{self.path}: unknown GGUF value type {vt} at {pos}")


def kv_bytes(value: str) -> bytes:
    k = KEY.encode()
    v = value.encode("utf-8")
    return struct.pack("<Q", len(k)) + k + struct.pack("<I", STR) + struct.pack("<Q", len(v)) + v


def copy_range(src, dst, start: int, end: int) -> None:
    src.seek(start)
    left = end - start
    while left > 0:
        buf = src.read(min(CHUNK, left))
        if not buf:
            raise ValueError("unexpected end of source")
        dst.write(buf)
        left -= len(buf)


def same_range(a, b, a_start: int, b_start: int, n: int) -> bool:
    a.seek(a_start)
    b.seek(b_start)
    left = n
    while left > 0:
        x, y = a.read(min(CHUNK, left)), b.read(min(CHUNK, left))
        if x != y or not x:
            return False
        left -= len(x)
    return True


def patch(src_path: Path, dst_path: Path, template: str, dry_run: bool = False, verify_data: bool = False) -> dict:
    src = Gguf(src_path)
    new_kv = kv_bytes(template)
    if src.template_span is not None:
        prefix_end, tail_from = src.template_span   # replace the KV entry in place: everything before it, the new entry, everything after it
        n_kv = src.n_kv
        old_len = tail_from - prefix_end
    else:
        prefix_end, tail_from = src.kv_end, src.kv_end   # append the entry after the last KV
        n_kv = src.n_kv + 1
        old_len = 0
    delta = len(new_kv) - old_len
    infos_len = src.infos_end - src.kv_end
    new_infos_end = src.infos_end + delta
    new_data_start = (new_infos_end + src.alignment - 1) // src.alignment * src.alignment
    data_len = src.size - src.data_start
    new_size = new_data_start + data_len
    report = dict(src_size=src.size, dst_size=new_size, kv_count=n_kv, tensors=src.n_tensors, old_template_bytes=len(src.template.encode()) if src.template is not None else None,
                  new_template_bytes=len(template.encode()), data_start_old=src.data_start, data_start_new=new_data_start, alignment=src.alignment)
    if dry_run:
        return report
    if dst_path.exists():
        raise FileExistsError(f"{dst_path} exists; refusing to overwrite")
    tmp = dst_path.with_name(dst_path.name + ".partial")
    if tmp.exists():
        raise FileExistsError(f"{tmp} exists (a previous run?); remove it first")
    try:
        with open(src_path, "rb") as s, open(tmp, "wb") as d:
            d.write(MAGIC + struct.pack("<IQQ", src.version, src.n_tensors, n_kv))
            copy_range(s, d, 24, prefix_end)
            d.write(new_kv)
            copy_range(s, d, tail_from, src.infos_end)            # the remaining KVs and every tensor info, byte for byte
            d.write(b"\0" * (new_data_start - new_infos_end))
            copy_range(s, d, src.data_start, src.size)
        got = os.path.getsize(tmp)
        if got != new_size:
            raise ValueError(f"wrote {got} bytes, expected {new_size}")
        verify(src_path, tmp, template, n_kv, verify_data)
        os.replace(tmp, dst_path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise
    return report


def verify(src_path: Path, dst_path: Path, template: str, n_kv: int, full: bool) -> None:
    s, d = Gguf(src_path), Gguf(dst_path)
    if d.template != template:
        raise ValueError("verify: chat template in the copy is not the new one")
    if (d.n_tensors, d.n_kv) != (s.n_tensors, n_kv):
        raise ValueError(f"verify: counts differ: tensors {d.n_tensors} vs {s.n_tensors}, kv {d.n_kv} vs {n_kv}")
    if d.alignment != s.alignment:
        raise ValueError("verify: alignment changed")
    with open(src_path, "rb") as sf, open(dst_path, "rb") as df:
        # tensor infos: from the end of the KV section to the end of the infos block
        if not same_range(sf, df, s.kv_end, d.kv_end, s.infos_end - s.kv_end):
            raise ValueError("verify: tensor info block differs")
        n = s.size - s.data_start
        if d.size - d.data_start != n:
            raise ValueError("verify: data section size differs")
        if full:
            ok = same_range(sf, df, s.data_start, d.data_start, n)
        else:
            e = min(EDGE, n)
            ok = same_range(sf, df, s.data_start, d.data_start, e) and same_range(sf, df, s.data_start + n - e, d.data_start + n - e, e)
        if not ok:
            raise ValueError("verify: tensor data differs")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--template", type=Path, default=DEFAULT_TEMPLATE, help="jinja file to write (default: the DSML template of this repo)")
    ap.add_argument("--dry-run", action="store_true", help="print what would change; write nothing")
    ap.add_argument("--verify-data", action="store_true", help="after writing, compare the whole tensor data section with the source")
    a = ap.parse_args()
    template = a.template.read_text(encoding="utf-8")
    if not template.strip():
        print("template file is empty", file=sys.stderr)
        return 2
    rep = patch(a.src, a.dst, template, a.dry_run, a.verify_data)
    for k, v in rep.items():
        print(f"{k}: {v}")
    print("dry run: nothing written" if a.dry_run else f"wrote {a.dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
