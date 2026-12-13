#!/usr/bin/env python3
"""Fetch a handful of named tensors out of Hugging Face safetensors shards with HTTP Range reads (Task 16C).

  fetch_tensors.py --dest DIR --revision SHA --tensor SHARD:NAME [--tensor ...] [--out NAME.safetensors]
                   [--max-bytes N] [--min-free N] [--dry-run] [--repo R] [--base-url U]

For every --tensor the script reads the 8-byte header length and the JSON header of the shard (two small Range requests), looks the tensor up, and then reads
exactly its byte range [8 + header_len + lo, 8 + header_len + hi) in chunks. The tensors of all shards are written, in order, into ONE new safetensors file
DIR/OUT (default tensors.safetensors) that every safetensors reader (and the V4 converter's _SafetensorsFile) can open; DIR/fetch_tensors.json records, per
tensor, the shard, dtype, shape, byte count and the sha256 of its bytes.

Safety:
* the revision is mandatory (a commit sha: one run never mixes commits); --max-bytes REFUSES (exit 2) when the planned total (from the headers, before any
  data byte is requested) exceeds it; --min-free REFUSES when the free space of DIR's filesystem minus the plan would drop below it;
* DIR must not exist, be empty, or carry this script's marker: foreign content is refused; nothing is written outside DIR;
* every range answer is checked: HTTP 206, Content-Range equals the request, byte count equals the header's. The header of a shard is validated (length cap,
  JSON object, offsets inside the file as far as the Content-Range total says, no overlap, dtype/shape/byte size consistent). A Range read cannot be verified
  against the shard's LFS sha256 (that hashes the whole file): the sha256 of each tensor's bytes is recorded instead, and --expect NAME=SHA256 checks it.
* the downloaded bytes are only copied into the output file, never interpreted.

Exit codes: 0 ok, 1 usage / network failure, 2 refused, 3 verification failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

DEFAULT_REPO = "deepseek-ai/DeepSeek-V4-Flash-0731"
DEFAULT_BASE = "https://huggingface.co"
MARKER = ".fetch_tensors_owner"
SHARD_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
REV_RE = re.compile(r"^[0-9a-f]{40}$")
OUT_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*\.safetensors$")
MAX_HEADER = 64 << 20
CHUNK = 8 << 20
DT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1, "F8_E5M2": 1, "F8_E8M0": 1}


class Refused(Exception):
    pass


class VerifyError(Exception):
    pass


class _Redirect(urllib.request.HTTPRedirectHandler):
    """never forward the token to another host (the CDN)"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and (urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc
                                or urllib.parse.urlparse(newurl).scheme != "https"):  # also drop it on an https -> http downgrade
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_opener = urllib.request.build_opener(_Redirect)


def open_range(url: str, lo: int, hi: int, timeout: int = 60):
    """response for bytes [lo, hi] inclusive; the caller checks status and Content-Range"""
    h = {"User-Agent": "fetch_tensors/1", "Range": f"bytes={lo}-{hi}"}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return _opener.open(urllib.request.Request(url, headers=h), timeout=timeout)


def read_exact(url: str, lo: int, n: int, sink=None, retries: int = 4) -> tuple[bytes | None, int]:
    """bytes [lo, lo + n): returned (sink None) or passed chunk-wise to sink(bytes). Returns (data, total file size from Content-Range)."""
    last = None
    for attempt in range(retries):
        got = 0
        parts: list[bytes] = []
        try:
            with open_range(url, lo, lo + n - 1) as r:
                if r.status != 206:
                    raise VerifyError(f"{url}: HTTP {r.status} for a Range request (expected 206)")
                m = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", r.headers.get("Content-Range", ""))
                if not m or int(m[1]) != lo or int(m[2]) != lo + n - 1:
                    raise VerifyError(f"{url}: Content-Range {r.headers.get('Content-Range')!r} does not match the request {lo}-{lo + n - 1}")
                total = int(m[3])
                while got < n:
                    b = r.read(min(CHUNK, n - got))
                    if not b:
                        break
                    got += len(b)
                    if sink:
                        sink(b)
                    else:
                        parts.append(b)
            if got != n:
                raise VerifyError(f"{url}: short read, {got} of {n} bytes")
            return (None if sink else b"".join(parts)), total
        except VerifyError:
            raise
        except (urllib.error.URLError, OSError, ConnectionError) as e:
            last = e
            if sink and got:
                raise VerifyError(f"{url}: connection lost after {got} bytes of a streamed range ({e}); re-run (the output file is rebuilt from scratch)")
            time.sleep(1.0 * (attempt + 1))
    raise OSError(f"{url}: {last}")


def read_header(url: str) -> tuple[int, dict, int]:
    """(header_len, header dict without __metadata__, file size)"""
    raw, total = read_exact(url, 0, 8)
    n = struct.unpack("<Q", raw)[0]
    if n == 0 or n > MAX_HEADER or 8 + n > total:
        raise VerifyError(f"{url}: implausible safetensors header length {n} (file {total} bytes)")
    jb, _ = read_exact(url, 8, n)
    h = json.loads(jb)
    if not isinstance(h, dict):
        raise VerifyError(f"{url}: header is not a JSON object")
    h.pop("__metadata__", None)
    spans = []
    for name, e in h.items():
        if not isinstance(e, dict) or e.get("dtype") not in DT_BYTES or not isinstance(e.get("shape"), list) or not isinstance(e.get("data_offsets"), list):
            raise VerifyError(f"{url}: bad header entry for {name!r}")
        lo, hi = e["data_offsets"]
        cnt = 1
        for d in e["shape"]:
            cnt *= int(d)
        if hi < lo or lo < 0 or 8 + n + hi > total or hi - lo != cnt * DT_BYTES[e["dtype"]]:
            raise VerifyError(f"{url}: {name!r}: offsets {lo}..{hi}, shape {e['shape']}, dtype {e['dtype']} are inconsistent (file {total} bytes)")
        spans.append((lo, hi, name))
    spans.sort()
    for a, b in zip(spans, spans[1:]):
        if b[0] < a[1]:
            raise VerifyError(f"{url}: tensors {a[2]!r} and {b[2]!r} overlap")
    return n, h, total


def plan(args) -> list[dict]:
    rows = []
    cache: dict[str, tuple[int, dict, int]] = {}
    for spec in args.tensor:
        shard, _, name = spec.partition(":")
        if not name or not SHARD_RE.match(shard):
            raise Refused(f"--tensor {spec!r}: expected SHARD:NAME with a plain shard file name")
        url = f"{args.base_url}/{args.repo}/resolve/{args.revision}/{shard}"
        if shard not in cache:
            cache[shard] = read_header(url)
        n, h, total = cache[shard]
        if name not in h:
            raise Refused(f"{name!r} is not in {shard} (it has {len(h)} tensors)")
        e = h[name]
        lo, hi = e["data_offsets"]
        rows.append({"shard": shard, "name": name, "dtype": e["dtype"], "shape": e["shape"], "bytes": hi - lo, "url": url, "abs_lo": 8 + n + lo})
    names = [r["name"] for r in rows]
    if len(set(names)) != len(names):
        raise Refused("the same tensor name is requested twice (the output file keys tensors by name)")
    return rows


def write_safetensors_header(rows: list[dict]) -> bytes:
    off = 0
    h = {}
    for r in rows:
        h[r["name"]] = {"dtype": r["dtype"], "shape": r["shape"], "data_offsets": [off, off + r["bytes"]]}
        off += r["bytes"]
    jb = json.dumps(h, separators=(",", ":")).encode()
    jb += b" " * (-len(jb) % 8)
    return struct.pack("<Q", len(jb)) + jb


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dest", required=True)
    ap.add_argument("--revision", required=True)
    ap.add_argument("--tensor", action="append", required=True, metavar="SHARD:NAME")
    ap.add_argument("--out", default="tensors.safetensors")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--max-bytes", type=float, default=None, help="refuse when the planned total exceeds this (accepts 3e9)")
    ap.add_argument("--min-free", type=float, default=30 * 2**30)
    ap.add_argument("--expect", action="append", default=[], metavar="NAME=SHA256")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    try:
        if not REV_RE.match(args.revision):
            raise Refused("--revision must be a 40-hex commit sha")
        if not OUT_RE.match(args.out):
            raise Refused("--out must be a plain *.safetensors file name")
        expect = {}
        for e in args.expect:
            k, _, v = e.partition("=")
            if not re.fullmatch(r"[0-9a-f]{64}", v):
                raise Refused(f"--expect {e!r}: NAME=64-hex expected")
            expect[k] = v
        dest = Path(args.dest)
        if dest.exists():
            if not dest.is_dir():
                raise Refused(f"{dest} is not a directory")
            if any(dest.iterdir()) and not (dest / MARKER).exists():
                raise Refused(f"{dest} holds files this script did not create")
        rows = plan(args)
        total = sum(r["bytes"] for r in rows)
        for r in rows:
            print(f"{r['shard']}:{r['name']:<16} {r['dtype']:<8} {r['shape']} {r['bytes']:>14,} B  at byte {r['abs_lo']}")
        print(f"total {total:,} B")
        if args.max_bytes is not None and total > args.max_bytes:
            raise Refused(f"the plan is {total:,} B, over --max-bytes {int(args.max_bytes):,}")
        probe = dest if dest.exists() else dest.parent
        free = shutil.disk_usage(probe).free
        if free - total < args.min_free:
            raise Refused(f"free space {free:,} B minus the plan {total:,} B is under --min-free {int(args.min_free):,}")
        if args.dry_run:
            return 0
        dest.mkdir(parents=True, exist_ok=True)
        (dest / MARKER).write_text("fetch_tensors\n")
        out = dest / args.out
        tmp = dest / (args.out + ".part")
        report = []
        with open(tmp, "wb") as f:
            f.write(write_safetensors_header(rows))
            for r in rows:
                hsh = hashlib.sha256()

                def sink(b, hsh=hsh):
                    hsh.update(b)
                    f.write(b)

                read_exact(r["url"], r["abs_lo"], r["bytes"], sink=sink)
                d = hsh.hexdigest()
                if r["name"] in expect and expect[r["name"]] != d:
                    raise VerifyError(f"{r['name']}: sha256 {d} != expected {expect[r['name']]}")
                report.append({k: r[k] for k in ("shard", "name", "dtype", "shape", "bytes")} | {"sha256": d, "revision": args.revision})
                print(f"fetched {r['name']}: {r['bytes']:,} B sha256 {d}")
        os.replace(tmp, out)
        (dest / "fetch_tensors.json").write_text(json.dumps(report, indent=1))
        print(f"wrote {out} ({out.stat().st_size:,} B)")
        return 0
    except Refused as e:
        print(f"REFUSED: {e}", file=sys.stderr)
        return 2
    except VerifyError as e:
        print(f"VERIFICATION FAILED: {e}", file=sys.stderr)
        return 3
    except (OSError, ValueError, urllib.error.URLError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
