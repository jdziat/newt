"""GLM shard plans must not change (Task 12.5 step 5a). The deepseek4 work rewrote the granule rules of src/llama-tp-shard.cpp; the GLM cluster
runs the same function on every tensor, so a drift there would silently re-slice the live model.

  gen_glm_plan_golden.py tensors  OUT_TXT  (--header FILE | --fetch HOST:PATH [--bytes N])
        parse the GGUF HEADER (metadata + tensor-info table, no tensor data) into "name ggml_type ne0 ne1 ne2 ne3" lines; --fetch reads the first N bytes
        (default 32 MiB) of a remote file over ssh with `head -c` (read only; nothing is written remotely)
  gen_glm_plan_golden.py dump     TENSOR_TXT DUMP_BIN OUT_TXT
        runs DUMP_BIN (glm_plan_dump.cpp built against a tree) for shares 1:1:1 and 1.1,0.8,1.1 (n_head 64, n_main_layers 0) and for the exclusion variant
        (n_main_layers 44, tensors blk.44.* only), writes the plan lines
  gen_glm_plan_golden.py check    TENSOR_TXT DUMP_BIN GOLDEN_GZ    dump + compare with the committed golden (exit 1 and the first differing lines on a drift)
  gen_glm_plan_golden.py golden   TENSOR_TXT DUMP_BIN GOLDEN_GZ    dump and write the golden (gzip)
"""
from __future__ import annotations

import gzip
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

SHARES = [("eq", "1,1,1"), ("skew", "1.1,0.8,1.1")]
N_HEAD, N_MAIN_FULL, N_MAIN_EXCL, MIN_BLK_EXCL = 64, 0, 44, 44

_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def parse_header(b: bytes) -> tuple[dict, list[tuple[str, int, list[int]]]]:
    p = 0

    def rd(fmt):
        nonlocal p
        v = struct.unpack_from(fmt, b, p)
        p += struct.calcsize(fmt)
        return v

    def rstr():
        nonlocal p
        (n,) = rd("<Q")
        s = b[p:p + n]
        p += n
        return s.decode()

    magic, ver = rd("<4sI")
    assert magic == b"GGUF" and ver == 3, (magic, ver)
    n_t, n_kv = rd("<QQ")
    meta = {}
    for _ in range(n_kv):
        k = rstr()
        (t,) = rd("<I")
        if t == 8:
            meta[k] = rstr()
        elif t == 9:
            (et,) = rd("<I")
            (n,) = rd("<Q")
            if et == 8:
                for _ in range(n):
                    rstr()
            else:
                p += _SZ[et] * n
        else:
            fm = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}[t]
            (meta[k],) = rd(fm)
    tensors = []
    for _ in range(n_t):
        name = rstr()
        (nd,) = rd("<I")
        ne = list(rd(f"<{nd}Q")) + [1] * (4 - nd)
        (ty,) = rd("<I")
        rd("<Q")   # offset
        tensors.append((name, ty, ne))
    return meta, tensors


def cmd_tensors(out: Path, header: Path | None, fetch: str | None, nbytes: int):
    if fetch:
        host, path = fetch.split(":", 1)
        b = subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"head -c {nbytes} {path}"], check=True, capture_output=True).stdout
    else:
        b = header.read_bytes()
    meta, tensors = parse_header(b)
    lines = [f"# {meta.get('general.architecture')} block_count={meta.get('glm-dsa.block_count')} head_count={meta.get('glm-dsa.attention.head_count')} tensors={len(tensors)}"]
    for name, ty, ne in tensors:
        lines.append(f"{name} {ty} {ne[0]} {ne[1]} {ne[2]} {ne[3]}")
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}: {len(tensors)} tensors, {meta.get('general.architecture')}, block_count {meta.get('glm-dsa.block_count')}")


def dump(tensors: Path, binary: Path) -> list[str]:
    out = []
    for sid, sh in SHARES:
        for nmain, minblk in ((N_MAIN_FULL, None), (N_MAIN_EXCL, MIN_BLK_EXCL)):
            args = [str(binary), str(tensors), str(N_HEAD), str(nmain), f"{sid}.main{nmain}", sh] + ([str(minblk)] if minblk is not None else [])
            r = subprocess.run(args, check=True, capture_output=True, text=True)
            out += r.stdout.splitlines()
    return out


def main():
    cmd = sys.argv[1]
    if cmd == "tensors":
        out = Path(sys.argv[2])
        hdr = fetch = None
        nbytes = 32 * 1024 * 1024
        a = sys.argv[3:]
        while a:
            if a[0] == "--header":
                hdr = Path(a[1]); a = a[2:]
            elif a[0] == "--fetch":
                fetch = a[1]; a = a[2:]
            elif a[0] == "--bytes":
                nbytes = int(a[1]); a = a[2:]
            else:
                raise SystemExit(f"unknown {a[0]}")
        cmd_tensors(out, hdr, fetch, nbytes)
    elif cmd == "dump":
        lines = dump(Path(sys.argv[2]), Path(sys.argv[3]))
        Path(sys.argv[4]).write_text("\n".join(lines) + "\n")
        print(f"wrote {sys.argv[4]}: {len(lines)} plan lines")
    elif cmd in ("check", "golden"):
        lines = dump(Path(sys.argv[2]), Path(sys.argv[3]))
        gz = Path(sys.argv[4])
        text = "\n".join(lines) + "\n"
        if cmd == "golden":
            with gzip.open(gz, "wt") as f:
                f.write(text)
            print(f"wrote {gz}: {len(lines)} plan lines")
            return
        want = gzip.open(gz, "rt").read()
        if want == text:
            print(f"GLM shard plans identical to the golden: {len(lines)} lines")
            return
        a, b = want.splitlines(), text.splitlines()
        n = 0
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y and n < 10:
                print(f"line {i}: golden {x!r}\n         now    {y!r}")
                n += 1
        print(f"GLM shard plans DIFFER from the golden ({len(a)} vs {len(b)} lines)")
        sys.exit(1)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
