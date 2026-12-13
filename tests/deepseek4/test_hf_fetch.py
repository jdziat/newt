"""Offline tests of tests/deepseek4/hf_fetch.py against a local fake Hugging Face server (python http.server serving the TINY checkpoint's files plus a
generated tree listing with LFS sha256). No real network. Covers: dry run (no shard requested, byte totals), refusal over --max-bytes, selective fetch,
resume of an interrupted download (Range), hash mismatch detection, concurrency bound, dest ownership, index with hostile shard names, --delete-after and the
layer-at-a-time streaming mode.

Run: /tmp/dsv4venv/bin/python -I -m pytest tests/deepseek4/test_hf_fetch.py
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "gguf-py"))

import hf_fetch  # noqa: E402
import make_tiny_checkpoint as mtc  # noqa: E402

REPO = "org/tiny"


class Fake:
    """serves root/*: GET /api/models/REPO/tree/main (sizes + LFS sha256), GET|HEAD /REPO/resolve/main/<file> with Range support"""

    def __init__(self, root: Path):
        self.root = root
        self.log = []                 # (method, path, range header)
        self.no_model_info = False    # the model-info endpoint (commit sha of main) fails: offline-ish
        self.no_oid = set()           # shards listed without an LFS oid
        self.sha = "0123456789abcdef0123456789abcdef01234567"
        self.corrupt = set()          # shards served with one flipped byte (the listing keeps the pristine sha256)
        self.drop_once = {}           # shard -> bytes sent before the first response is cut off
        self.delay = 0.0
        self.inflight = self.max_inflight = 0
        self.lock = threading.Lock()
        outer = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_HEAD(self):
                self.serve(False)

            def do_GET(self):
                self.serve(True)

            def serve(self, body):
                with outer.lock:
                    outer.log.append((self.command, self.path, self.headers.get("Range")))
                path = self.path
                if path == f"/api/models/{REPO}":
                    if outer.no_model_info:
                        self.send_error(503)
                        return
                    return self.send_bytes(json.dumps({"sha": outer.sha}).encode(), body)
                if re.fullmatch(rf"/api/models/{REPO}/tree/[^/]+", path):
                    out = []
                    for f in sorted(outer.root.iterdir()):
                        d = f.read_bytes()
                        e = dict(type="file", path=f.name, size=len(d))
                        if f.suffix == ".safetensors" and f.name not in outer.no_oid:
                            e["lfs"] = dict(oid=hashlib.sha256(d).hexdigest(), size=len(d))
                        out.append(e)
                    return self.send_bytes(json.dumps(out).encode(), body)
                m = re.fullmatch(rf"/{REPO}/resolve/[^/]+/(.+)", path)
                if not m or not (outer.root / m[1]).is_file():
                    self.send_error(404)
                    return
                name = m[1]
                data = bytearray((outer.root / name).read_bytes())
                if name in outer.corrupt:
                    data[len(data) // 2] ^= 0x01
                start = 0
                rng = self.headers.get("Range")
                if rng:
                    start = int(re.fullmatch(r"bytes=(\d+)-", rng)[1])
                with outer.lock:
                    outer.inflight += 1
                    outer.max_inflight = max(outer.max_inflight, outer.inflight)
                try:
                    if outer.delay and body:
                        time.sleep(outer.delay)
                    chunk = bytes(data[start:])
                    self.send_response(206 if rng else 200)
                    self.send_header("Content-Length", str(len(chunk)))
                    if rng:
                        self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.end_headers()
                    if body:
                        cut = outer.drop_once.pop(name, None) if not rng else None
                        if cut is not None:
                            self.wfile.write(chunk[:cut])
                            self.wfile.flush()
                            self.close_connection = True
                            return
                        self.wfile.write(chunk)
                finally:
                    with outer.lock:
                        outer.inflight -= 1

            def send_bytes(self, b, body):
                self.send_response(200)
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                if body:
                    self.wfile.write(b)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def shard_gets(self):
        return [p for (m, p, r) in self.log if m == "GET" and "/resolve/" in p and "safetensors" in p and not p.endswith("index.json")]

    def close(self):
        self.srv.shutdown()


@pytest.fixture(scope="module")
def ckpt(tmp_path_factory):
    d = tmp_path_factory.mktemp("hf-ck")
    mtc.make_checkpoint(d)
    return d


@pytest.fixture()
def fake(ckpt):
    f = Fake(ckpt)
    yield f
    f.close()


def fetch(fake, dest, *args, expect=0):
    r = subprocess.run([sys.executable, "-I", str(HERE / "hf_fetch.py"), "--base-url", fake.url, "--repo", REPO, "--min-free", "0", "--dest", str(dest), *args],
                       capture_output=True, text=True)
    assert r.returncode == expect, (r.returncode, r.stdout, r.stderr)
    return r


def shard_of(ckpt, tensor):
    return json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"][tensor]


def size_of(ckpt, name):
    return (ckpt / name).stat().st_size


def test_dry_run_requests_no_shard_and_prints_the_plan(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    r = fetch(fake, dest, "--layers", "0,2", "--dry-run")
    wm = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    need = sorted({s for n, s in wm.items() if n.startswith(("layers.0.", "layers.2."))})
    total = sum(size_of(ckpt, s) for s in need)
    for s in need:
        assert s in r.stdout
    assert f"{len(need)} shard(s), {total:,} bytes" in r.stdout and "dry run: no shard was requested" in r.stdout
    assert fake.shard_gets() == [] and not any(m == "HEAD" for m, _, _ in fake.log)        # index + listing only
    assert not dest.exists()                                                                 # a dry run creates nothing
    assert shard_of(ckpt, "layers.1.attn_norm.weight") not in r.stdout or shard_of(ckpt, "layers.1.attn_norm.weight") in need   # layer 1's shard only if shared


def test_max_bytes_refuses_before_any_request(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    r = fetch(fake, dest, "--layers", "0-2", "--max-bytes", "1000", expect=2)
    assert "refusing to start" in r.stderr and fake.shard_gets() == [] and not dest.exists()
    fetch(fake, dest, "--layers", "0", "--max-bytes", str(10 ** 9))      # a sufficient bound goes through


def test_selective_fetch_gets_only_the_needed_shards_and_verifies(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    fetch(fake, dest, "--layers", "1")
    wm = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    need = sorted({s for n, s in wm.items() if n.startswith("layers.1.")})
    got = sorted(p.name for p in dest.glob("*.safetensors"))
    assert got == need and len(need) < len(set(wm.values()))
    for s in need:
        assert (dest / s).read_bytes() == (ckpt / s).read_bytes()
    assert sorted(Path(p).name for p in fake.shard_gets()) == need
    assert not list(dest.glob("*.part"))
    # a second run is a no-op: nothing is requested again
    n = len(fake.shard_gets())
    fetch(fake, dest, "--layers", "1")
    assert len(fake.shard_gets()) == n
    # include-top adds the embedding shard
    fetch(fake, dest, "--layers", "1", "--include-top")
    assert (dest / shard_of(ckpt, "embed.weight")).exists()


def test_patterns_select_tensors(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    fetch(fake, dest, "--patterns", "mtp.1.*")
    assert (dest / shard_of(ckpt, "mtp.1.attn_norm.weight")).exists() and not (dest / shard_of(ckpt, "layers.0.attn_norm.weight")).exists()


def test_interrupted_download_resumes_with_a_range_request(fake, ckpt, tmp_path, monkeypatch):
    dest = tmp_path / "d"
    victim = shard_of(ckpt, "layers.0.attn_norm.weight")
    fake.drop_once[victim] = 3000
    fetch(fake, dest, "--layers", "0", "--concurrency", "1")
    assert (dest / victim).read_bytes() == (ckpt / victim).read_bytes()
    reqs = [(p, r) for m, p, r in fake.log if m == "GET" and p.endswith("/" + victim)]
    assert len(reqs) == 2 and reqs[0][1] is None and reqs[1][1] and reqs[1][1].startswith("bytes=") and int(reqs[1][1][6:-1]) > 0, reqs
    # bytes already on disk are not fetched again: the second request starts where the first one stopped (at most the length received)
    assert int(reqs[1][1][6:-1]) <= 3000


def test_hash_mismatch_is_detected_and_leaves_no_file(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    victim = shard_of(ckpt, "layers.0.ffn.experts.0.w1.weight")
    fake.corrupt.add(victim)
    r = fetch(fake, dest, "--layers", "0", "--concurrency", "1", expect=3)
    assert "sha256 mismatch" in r.stderr and victim in r.stderr
    assert not (dest / victim).exists() and not (dest / (victim + ".part")).exists()


def test_corrupted_existing_file_is_refetched(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    fetch(fake, dest, "--layers", "0")
    victim = shard_of(ckpt, "layers.0.attn_norm.weight")
    b = bytearray((dest / victim).read_bytes())
    b[100] ^= 0xFF
    (dest / victim).write_bytes(bytes(b))            # same size, new mtime: the cached verification does not apply
    n = len(fake.shard_gets())
    fetch(fake, dest, "--layers", "0")
    assert (dest / victim).read_bytes() == (ckpt / victim).read_bytes() and len(fake.shard_gets()) == n + 1


def test_concurrency_is_bounded(fake, ckpt, tmp_path):
    fake.delay = 0.3
    fetch(fake, tmp_path / "a", "--layers", "0-2", "--concurrency", "2")
    assert fake.max_inflight == 2, fake.max_inflight
    fake.max_inflight = 0
    fetch(fake, tmp_path / "b", "--layers", "0-2", "--concurrency", "1")
    assert fake.max_inflight == 1


def test_dest_must_be_empty_or_ours(fake, tmp_path):
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "precious.txt").write_text("keep")
    r = fetch(fake, foreign, "--layers", "0", expect=2)
    assert "not empty" in r.stderr and (foreign / "precious.txt").read_text() == "keep" and fake.shard_gets() == []
    empty = tmp_path / "empty"
    empty.mkdir()
    fetch(fake, empty, "--layers", "0")                       # an empty directory is fine and now carries the marker
    assert (empty / hf_fetch.MARKER).exists()
    fetch(fake, empty, "--layers", "1")                       # ... and a directory the script owns can be reused


def test_hostile_shard_names_in_the_index_are_refused(fake, tmp_path):
    evil = tmp_path / "evil.json"
    evil.write_text(json.dumps({"weight_map": {"layers.0.x": "../escape.safetensors", "layers.1.x": "/abs/escape.safetensors", "layers.2.x": ".hf_fetch_owner"}}))
    for layer in ("0", "1", "2"):
        dest = tmp_path / f"d{layer}"
        r = subprocess.run([sys.executable, "-I", str(HERE / "hf_fetch.py"), "--base-url", fake.url, "--repo", REPO, "--index", str(evil), "--dest", str(dest),
                            "--layers", layer, "--dry-run"], capture_output=True, text=True)
        assert r.returncode == 2 and "refusing shard name" in r.stderr, (layer, r.stdout, r.stderr)
    assert not (tmp_path / "escape.safetensors").exists() and fake.shard_gets() == []


def test_delete_after_removes_what_it_downloaded(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    seen = tmp_path / "seen.txt"
    dest.mkdir()
    (dest / "keepme.txt").write_text("x")                      # not ours: (the dest would be refused) -> use a fresh dest below
    dest2 = tmp_path / "d2"
    cmd = f"{sys.executable} -I -c \"import os,sys;open(r'{seen}','a').write(' '.join(sorted(f for f in os.listdir(os.environ['HF_FETCH_DEST']) if f.endswith('.safetensors')))+chr(10))\""
    fetch(fake, dest2, "--layers", "0", "--exec", cmd, "--delete-after")
    listed = seen.read_text().split()
    assert shard_of(ckpt, "layers.0.attn_norm.weight") in listed                       # present while the command ran
    assert not list(dest2.glob("*.safetensors"))                                       # gone afterwards
    assert (dest2 / hf_fetch.MARKER).exists()


def test_layer_at_a_time_streams_and_keeps_only_shared_shards(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    seen = tmp_path / "seen.txt"
    cmd = (f"{sys.executable} -I -c \"import os;"
           f"open(r'{seen}','a').write(os.environ['HF_FETCH_LAYER']+' '+' '.join(sorted(f for f in os.listdir(os.environ['HF_FETCH_DEST']) if f.endswith('.safetensors')))+chr(10))\"")
    r = fetch(fake, dest, "--layers", "0-2", "--layer-at-a-time", "--delete-after", "--exec", cmd)
    lines = [l.split() for l in seen.read_text().strip().splitlines()]
    assert [l[0] for l in lines] == ["0", "1", "2"]
    wm = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    per = {L: {s for n, s in wm.items() if n.startswith(f"layers.{L}.")} for L in range(3)}
    for L, l in enumerate(lines):
        assert set(l[1:]) == per[L], (L, l)                    # exactly this layer's shards are on disk when its command runs (shared ones are kept)
    assert not list(dest.glob("*.safetensors"))
    shared = per[0] & per[1]
    assert shared                                              # the scales shard is shared by every layer
    for s in shared:
        # fetched once for layers 0 and 1 (kept in between), once more for layer 2 only if layer 1 did not need it: it did, so once in total
        assert sum(1 for p in fake.shard_gets() if p.endswith("/" + s)) == 1
    assert "peak on disk" in r.stdout


def test_layer_at_a_time_peak_guard(fake, ckpt, tmp_path):
    wm = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    one = {s for n, s in wm.items() if n.startswith("layers.0.")}
    peak_one = sum(size_of(ckpt, s) for s in one)
    fetch(fake, tmp_path / "ok", "--layers", "0", "--layer-at-a-time", "--delete-after", "--exec", "true", "--max-bytes", str(peak_one))
    r = fetch(fake, tmp_path / "bad", "--layers", "0", "--layer-at-a-time", "--delete-after", "--exec", "true", "--max-bytes", str(peak_one - 1), expect=2)
    assert "refusing to start" in r.stderr


def test_exec_failure_stops_and_keeps_the_shards(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    fetch(fake, dest, "--layers", "0-1", "--layer-at-a-time", "--delete-after", "--exec", "false", expect=1)
    assert list(dest.glob("*.safetensors"))                     # kept for inspection


def test_missing_sha256_is_refused_unless_allowed(fake, ckpt, tmp_path):
    victim = shard_of(ckpt, "layers.0.attn_norm.weight")
    fake.no_oid.add(victim)
    dest = tmp_path / "d"
    r = fetch(fake, dest, "--layers", "0", expect=2)
    assert "no sha256 is published" in r.stderr and victim in r.stderr and fake.shard_gets() == [] and not dest.exists()
    r = fetch(fake, tmp_path / "dry", "--layers", "0", "--dry-run", expect=2)               # a dry run says it too: the plan would not be runnable
    assert "UNVERIFIED" in r.stdout
    r = fetch(fake, dest, "--layers", "0", "--allow-unverified")
    assert (dest / victim).read_bytes() == (ckpt / victim).read_bytes()
    # the HEAD fallback (a shard missing from the listing) yields a size and no hash: still unverified
    r = fetch(fake, tmp_path / "d3", "--layers", "1", "--allow-unverified", "--dry-run")


def test_head_fallback_never_supplies_a_hash(fake, ckpt, tmp_path, monkeypatch):
    import argparse
    monkeypatch.setattr(hf_fetch, "get_json", lambda url: (_ for _ in ()).throw(RuntimeError("no listing")))
    a = argparse.Namespace(base_url=fake.url, repo=REPO, revision="main")
    info = hf_fetch.file_listing(a, [shard_of(ckpt, "layers.0.attn_norm.weight")])
    (size, sha), = info.values()
    assert size > 0 and sha is None


def test_revision_is_pinned_and_recorded(fake, ckpt, tmp_path):
    dest = tmp_path / "d"
    r = fetch(fake, dest, "--layers", "0")
    assert f"revision: {fake.sha}" in r.stdout
    assert json.loads((dest / hf_fetch.MARKER).read_text())["revision"] == fake.sha
    assert all(f"/resolve/{fake.sha}/" in p for p in fake.shard_gets()) and fake.shard_gets()
    assert any(f"/tree/{fake.sha}" in p for _, p, _ in fake.log)
    r = fetch(fake, dest, "--layers", "1", "--revision", "othersha", expect=2)             # another commit into the same dest: refused
    assert "holds shards of revision" in r.stderr
    fetch(fake, tmp_path / "e", "--layers", "0", "--revision", "main")                      # an explicit override is honoured
    assert any("/resolve/main/" in p for p in fake.shard_gets())


class _Usage:
    def __init__(self, free):
        self.free = free


def test_min_free_guard(fake, ckpt, tmp_path, monkeypatch, capsys):
    wm = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    need = sum(size_of(ckpt, s) for s in {s for n, s in wm.items() if n.startswith("layers.0.")})
    base = ["--base-url", fake.url, "--repo", REPO]
    assert hf_fetch.main([*base, "--dest", str(tmp_path / "x"), "--layers", "0", "--min-free", "1000", "--dry-run"]) == 0
    # not enough room for the fetch + the margin: refused before ANY shard request, dest not created
    monkeypatch.setattr(hf_fetch.shutil, "disk_usage", lambda p: _Usage(need + 999))
    rc = hf_fetch.main([*base, "--dest", str(tmp_path / "d"), "--layers", "0", "--min-free", "1000"])
    assert rc == 2 and "--min-free" in capsys.readouterr().err and fake.shard_gets() == [] and not (tmp_path / "d").exists()
    monkeypatch.setattr(hf_fetch.shutil, "disk_usage", lambda p: _Usage(need + 1000))
    assert hf_fetch.main([*base, "--dest", str(tmp_path / "d"), "--layers", "0", "--min-free", "1000"]) == 0
    # the default margin is 30 GiB
    assert hf_fetch.argparse.ArgumentParser  # (module imported)
    monkeypatch.setattr(hf_fetch.shutil, "disk_usage", lambda p: _Usage(10 * 2**30))
    assert hf_fetch.main([*base, "--dest", str(tmp_path / "e"), "--layers", "0"]) == 2
    # re-checked before every shard: the disk fills up after the start check
    calls = {"n": 0}

    def shrinking(p):
        calls["n"] += 1
        return _Usage(10 ** 12 if calls["n"] <= 1 else 5)
    monkeypatch.setattr(hf_fetch.shutil, "disk_usage", shrinking)
    rc = hf_fetch.main([*base, "--dest", str(tmp_path / "f"), "--layers", "0", "--min-free", "1000"])
    assert rc == 2 and "before model-" in capsys.readouterr().err


def test_unresolvable_main_aborts_unless_revision_is_given(fake, ckpt, tmp_path):
    fake.no_model_info = True
    r = fetch(fake, tmp_path / "d", "--layers", "0", expect=2)
    assert "refusing to fall back to the moving name 'main'" in r.stderr and "--revision" in r.stderr and fake.shard_gets() == [] and not (tmp_path / "d").exists()
    fetch(fake, tmp_path / "e", "--layers", "0", "--revision", fake.sha)
    assert json.loads((tmp_path / "e" / hf_fetch.MARKER).read_text())["revision"] == fake.sha


def test_revision_mismatch_message_names_the_markers_revision(fake, ckpt, tmp_path):
    fetch(fake, tmp_path / "d", "--layers", "0")
    r = fetch(fake, tmp_path / "d", "--layers", "1", "--revision", "other", expect=2)
    assert f"--revision {fake.sha}" in r.stderr


def test_concurrent_shards_reserve_their_bytes(fake, ckpt, tmp_path, monkeypatch, capsys):
    """two workers must not both count the same free bytes: free space fits ONE shard (+ margin) but not two at once; a fixed (not shrinking) reading of the free
    space is the worst case for a check without reservation (both pass), with the shared reservation the second worker is refused"""
    wm = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    shards = sorted({s for n, s in wm.items() if n.startswith("layers.0.")})
    assert len(shards) == 2
    a, b = (size_of(ckpt, s) for s in shards)
    fake.delay = 0.3
    calls = {"n": 0}

    def usage(p):
        calls["n"] += 1
        return _Usage(10 ** 12 if calls["n"] == 1 else a + b + 1000 - 1)       # the start check sees plenty, the per-shard checks the tight figure
    monkeypatch.setattr(hf_fetch.shutil, "disk_usage", usage)
    rc = hf_fetch.main(["--base-url", fake.url, "--repo", REPO, "--dest", str(tmp_path / "d"), "--layers", "0", "--min-free", "1000", "--concurrency", "2"])
    assert rc == 2 and "reserved by shards in flight" in capsys.readouterr().err
    # sequentially the same free figure is enough for each shard in turn
    calls["n"] = 0
    rc = hf_fetch.main(["--base-url", fake.url, "--repo", REPO, "--dest", str(tmp_path / "e"), "--layers", "0", "--min-free", "1000", "--concurrency", "1"])
    assert rc == 0
