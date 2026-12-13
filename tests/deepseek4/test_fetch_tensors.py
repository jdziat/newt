"""Offline tests of tests/deepseek4/fetch_tensors.py against a local fake Hugging Face server that serves synthetic safetensors shards with HTTP Range support.
No real network. Covers: exact byte-range reads (the output holds the right bytes of the right tensors, header re-based), the request log proves no byte outside the
requested tensors is ever asked for, --max-bytes / --min-free refusals BEFORE any data byte is requested, foreign dest refusal, unknown tensor, a server that ignores
Range (HTTP 200) or answers a different Content-Range / a short body (verification failure), a header whose offsets run past the file, the sha256 expectation.

Run: /tmp/dsv4venv/bin/python -I -m pytest tests/deepseek4/test_fetch_tensors.py
"""
from __future__ import annotations

import hashlib
import json
import re
import struct
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SCRIPT = HERE / "fetch_tensors.py"
REPO = "org/tiny"
REV = "0123456789abcdef0123456789abcdef01234567"


def make_shard(path: Path, tensors: dict[str, np.ndarray], dtype_names: dict[str, str]) -> dict[str, bytes]:
    """write a safetensors file; returns name -> raw bytes"""
    header, blobs, off = {}, {}, 0
    for n, a in tensors.items():
        b = a.tobytes()
        header[n] = {"dtype": dtype_names[n], "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs[n] = b
        off += len(b)
    jb = json.dumps(header).encode()
    jb += b" " * (-len(jb) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(jb)) + jb)
        for b in blobs.values():
            f.write(b)
    return blobs


class Fake:
    def __init__(self, root: Path):
        self.root = root
        self.log: list[tuple[int, int]] = []   # served (lo, hi) ranges
        self.mode = "ok"                        # ok | no_range | wrong_range | short
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                m = re.fullmatch(rf"/{REPO}/resolve/{REV}/([A-Za-z0-9._-]+)", self.path)
                f = outer.root / m[1] if m else None
                if not f or not f.exists():
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                data = f.read_bytes()
                rng = re.fullmatch(r"bytes=(\d+)-(\d+)", self.headers.get("Range", ""))
                if not rng or outer.mode == "no_range":
                    # a server (or proxy) that ignores Range answers 200 with the whole file; a lying one even claims the range it was asked for
                    self.send_response(200)
                    if rng:
                        self.send_header("Content-Range", f"bytes {rng[1]}-{rng[2]}/{len(data)}")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return
                lo, hi = int(rng[1]), int(rng[2])
                outer.log.append((lo, hi))
                body = data[lo:hi + 1]
                if outer.mode == "short" and hi - lo > 100:
                    body = body[:-5]
                self.send_response(206)
                shown = (lo + 1, hi + 1) if outer.mode == "wrong_range" else (lo, hi)
                self.send_header("Content-Range", f"bytes {shown[0]}-{shown[1]}/{len(data)}")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.close_connection = True

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()


@pytest.fixture()
def world(tmp_path):
    root = tmp_path / "srv"
    root.mkdir()
    rng = np.random.default_rng(1)
    t1 = {"embed.weight": rng.integers(0, 65535, (50, 16), dtype=np.uint16), "other.a": rng.integers(0, 65535, (70, 32), dtype=np.uint16)}
    t2 = {"x.b": rng.standard_normal((9, 9)).astype(np.float32), "head.weight": rng.integers(0, 65535, (50, 16), dtype=np.uint16), "y.c": np.arange(40, dtype=np.uint8)}
    dn = {"embed.weight": "BF16", "other.a": "BF16", "x.b": "F32", "head.weight": "BF16", "y.c": "U8"}
    b1 = make_shard(root / "s1.safetensors", t1, dn)
    b2 = make_shard(root / "s2.safetensors", t2, dn)
    fake = Fake(root)
    yield fake, {**b1, **b2}, tmp_path
    fake.close()


def run(fake, dest, *extra, tensors=("s1.safetensors:embed.weight", "s2.safetensors:head.weight")):
    cmd = [sys.executable, "-I", str(SCRIPT), "--dest", str(dest), "--revision", REV, "--repo", REPO, "--base-url", fake.url, "--min-free", "0"]
    for t in tensors:
        cmd += ["--tensor", t]
    return subprocess.run(cmd + list(extra), capture_output=True, text=True)


def read_back(path: Path) -> dict[str, tuple[dict, bytes]]:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    h = json.loads(raw[8:8 + n])
    return {k: (v, raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]) for k, v in h.items()}


def test_exact_ranges_and_output_file(world):
    fake, blobs, tmp = world
    r = run(fake, tmp / "d")
    assert r.returncode == 0, r.stderr
    got = read_back(tmp / "d" / "tensors.safetensors")
    assert list(got) == ["embed.weight", "head.weight"]
    assert got["embed.weight"][1] == blobs["embed.weight"] and got["head.weight"][1] == blobs["head.weight"]
    assert got["embed.weight"][0]["dtype"] == "BF16" and got["embed.weight"][0]["shape"] == [50, 16]
    rep = json.loads((tmp / "d" / "fetch_tensors.json").read_text())
    assert rep[0]["sha256"] == hashlib.sha256(blobs["embed.weight"]).hexdigest() and rep[1]["bytes"] == len(blobs["head.weight"])
    # only the two headers of the two shards and the two tensors were requested: the biggest served range is a tensor (1600 B), never a whole shard
    tensor_ranges = [(lo, hi) for lo, hi in fake.log if hi - lo + 1 > 1000]
    assert len(tensor_ranges) == 2 and all(hi - lo + 1 == 1600 for lo, hi in tensor_ranges), fake.log
    assert sum(hi - lo + 1 for lo, hi in fake.log) < 1600 * 2 + 4 * 200


def test_refusals_happen_before_any_data_byte(world):
    fake, _, tmp = world
    r = run(fake, tmp / "d1", "--max-bytes", "3000")
    assert r.returncode == 2 and "max-bytes" in r.stderr
    assert not (tmp / "d1" / "tensors.safetensors").exists() and all(hi - lo + 1 < 1000 for lo, hi in fake.log)
    r = run(fake, tmp / "d2", "--min-free", str(10**15))
    assert r.returncode == 2 and "min-free" in r.stderr
    r = run(fake, tmp / "d3", tensors=("s1.safetensors:nope",))
    assert r.returncode == 2 and "nope" in r.stderr
    (tmp / "foreign").mkdir()
    (tmp / "foreign" / "x").write_text("x")
    r = run(fake, tmp / "foreign")
    assert r.returncode == 2 and "did not create" in r.stderr
    r = run(fake, tmp / "d4", tensors=("../etc/passwd:embed.weight",))
    assert r.returncode == 2
    r = run(fake, tmp / "d5", tensors=("s1.safetensors:embed.weight", "s1.safetensors:embed.weight"))
    assert r.returncode == 2 and "twice" in r.stderr


@pytest.mark.parametrize("mode", ["no_range", "wrong_range", "short"])
def test_a_misbehaving_server_is_a_verification_failure(world, mode):
    fake, _, tmp = world
    fake.mode = mode
    r = run(fake, tmp / "d")
    assert r.returncode == 3, (r.returncode, r.stderr)
    assert not (tmp / "d" / "tensors.safetensors").exists()


def test_sha_expectation(world):
    fake, blobs, tmp = world
    good = hashlib.sha256(blobs["embed.weight"]).hexdigest()
    assert run(fake, tmp / "a", "--expect", f"embed.weight={good}").returncode == 0
    r = run(fake, tmp / "b", "--expect", "embed.weight=" + "0" * 64)
    assert r.returncode == 3 and "sha256" in r.stderr and not (tmp / "b" / "tensors.safetensors").exists()


def test_header_running_past_the_file_is_refused(world):
    fake, _, tmp = world
    p = fake.root / "bad.safetensors"
    hdr = json.dumps({"t": {"dtype": "U8", "shape": [100], "data_offsets": [0, 100]}}).encode()
    p.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\0" * 10)     # promises 100 bytes, carries 10
    r = run(fake, tmp / "d", tensors=("bad.safetensors:t",))
    assert r.returncode == 3 and "inconsistent" in r.stderr
