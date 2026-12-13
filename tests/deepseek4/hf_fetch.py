#!/usr/bin/env python3
"""Selective, resumable, verified download of the shards of a Hugging Face safetensors checkpoint that a set of layers needs (Task 9 step 0a).

  hf_fetch.py --dest DIR --layers 0-3,21,40-42 [--dry-run] [--max-bytes N] [--concurrency 2] [--delete-after] [--layer-at-a-time --exec CMD]

* Reads model.safetensors.index.json (tests/deepseek4/hf/ when present, else fetched: it is small), maps the tensors that --layers / --patterns select to
  their shards and fetches ONLY those shards. Top-level tensors (embed, head, norm, hc_head_*) come along with --include-top.
* Revision: --revision defaults to the commit sha of the repo's main branch AT START (HF model-info JSON), printed and recorded in the dest marker, and used for the
  index, the file listing and every shard, so one run never mixes commits; a dest that holds shards of another revision is refused.
* Verification is mandatory: a shard whose LFS sha256 the tree listing does not give is REFUSED (exit 2) unless --allow-unverified (the plan table then says
  UNVERIFIED). The HEAD fallback for sizes goes through HF's redirect to the CDN and cannot see X-Linked-Etag, so it never supplies a hash.
* --min-free BYTES (default 30 GiB): refuses to start unless the free space on --dest's filesystem covers the bytes still to fetch plus this margin, and checks
  again before every shard.
* --dry-run prints the plan (shard, bytes, sha256, layers) and the byte total and exits. It fetches the index and the repo's file listing (HF tree API: JSON
  with the size and the LFS sha256 of every file) and NEVER requests a shard.
* --max-bytes N: the run refuses to start (exit 2) when the plan exceeds N bytes (with --layer-at-a-time: when its PEAK on disk would).
* --dest must not exist, be empty, or carry this script's marker (.hf_fetch_owner): a directory with foreign content is refused. Nothing is ever written
  outside --dest (shard names from the index are checked against ^[A-Za-z0-9._-]+$ and may not start with a dot); --delete-after removes only files
  this script downloaded.
* Downloads resume (name.part + Range), are verified (size and sha256 from the LFS listing; a mismatch deletes the partial file and fails, exit 3),
  and run with bounded concurrency (--concurrency). Retries with backoff on network errors. HF_TOKEN, when set, is sent to the base host only (stripped on
  cross-host redirects, e.g. to the CDN).
* --layer-at-a-time (streaming): for every layer in order fetch its shards, run --exec CMD (no shell; env HF_FETCH_DEST, HF_FETCH_LAYER), then with
  --delete-after delete the shards the NEXT layer does not need. Peak disk = the largest set of shards present at once.

Exit codes: 0 ok, 1 usage / network / exec failure, 2 refused (--max-bytes, dest not owned), 3 verification failure.
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_REPO = "deepseek-ai/DeepSeek-V4-Flash-0731"
DEFAULT_BASE = "https://huggingface.co"
INDEX_NAME = "model.safetensors.index.json"
MARKER = ".hf_fetch_owner"
STATE = ".hf_fetch_state.json"
SHARD_RE = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9._-]*$")
TOP_LEVEL_RE = re.compile(r"^(embed\.weight|head\.weight|norm\.weight|hc_head_(base|fn|scale))$")
CHUNK = 1 << 20


class Refused(Exception):
    pass


class VerifyError(Exception):
    pass


def parse_layers(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if re.fullmatch(r"\d+-\d+", part):
            a, b = map(int, part.split("-"))
            if b < a:
                raise ValueError(f"invalid range {part!r}")
            out.extend(range(a, b + 1))
        elif re.fullmatch(r"\d+", part):
            out.append(int(part))
        else:
            raise ValueError(f"invalid layer spec {part!r}")
    if not out:
        raise ValueError("empty --layers")
    return out


# ---------------------------------------------------------------------------------------------------------------------------------- http
class _Redirect(urllib.request.HTTPRedirectHandler):
    """never forward the token to another host"""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and (urllib.parse.urlparse(newurl).netloc != urllib.parse.urlparse(req.full_url).netloc
                                or urllib.parse.urlparse(newurl).scheme != "https"):  # also drop it on an https -> http downgrade
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_opener = urllib.request.build_opener(_Redirect)


def http_open(url, headers=None, method="GET", timeout=60):
    h = {"User-Agent": "hf_fetch/1"}
    tok = os.environ.get("HF_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    h.update(headers or {})
    return _opener.open(urllib.request.Request(url, headers=h, method=method), timeout=timeout)


def get_json(url):
    last = None
    for attempt in range(3):
        try:
            with http_open(url) as r:
                return json.loads(r.read())
        except (urllib.error.URLError, OSError) as e:
            last = e
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(f"cannot fetch {url}: {last}")


# ---------------------------------------------------------------------------------------------------------------------------------- the plan
def load_index(args, dest):
    """-> weight_map {tensor: shard}: --index (a local file), else the index of the pinned revision (small JSON, fetched into memory)."""
    if args.index:
        cand = Path(args.index)
        if not cand.exists():
            raise ValueError(f"--index {cand} does not exist")
        return json.loads(cand.read_text())["weight_map"]
    url = f"{args.base_url}/{args.repo}/resolve/{args.revision}/{INDEX_NAME}"
    wm = get_json(url)
    return wm["weight_map"]


def resolve_revision(args):
    """the commit sha of main (one small JSON) unless --revision was given"""
    if args.revision:
        rev = args.revision
    else:
        try:
            rev = get_json(f"{args.base_url}/api/models/{args.repo}")["sha"]
        except (RuntimeError, KeyError, TypeError) as e:
            raise Refused(f"cannot resolve the commit sha of main ({e}); refusing to fall back to the moving name 'main': pass --revision <sha> explicitly")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", rev):
        raise Refused(f"refusing revision {rev!r}")
    return rev


def file_listing(args, shards):
    """{shard: (size, sha256 or None)} from the HF tree API (one small JSON, with the LFS sha256 of every file); a HEAD per shard (headers only, no body) when the
    listing lacks a shard: it yields the SIZE only (HEAD follows the redirect to the CDN, where X-Linked-Etag is gone), never a hash."""
    info = {}
    try:
        tree = get_json(f"{args.base_url}/api/models/{args.repo}/tree/{args.revision}")
        for e in tree:
            if e.get("type") == "file":
                lfs = e.get("lfs") or {}
                info[e["path"]] = (int(lfs.get("size", e.get("size", 0))), lfs.get("oid"))
    except RuntimeError:
        pass
    for s in shards:
        if s not in info:
            try:
                with http_open(f"{args.base_url}/{args.repo}/resolve/{args.revision}/{s}", method="HEAD") as r:
                    info[s] = (int(r.headers["Content-Length"]), None)
            except (urllib.error.URLError, OSError, KeyError) as e:
                raise RuntimeError(f"cannot size shard {s}: {e}")
    return {s: info[s] for s in shards}


def select_tensors(weight_map, layers, patterns, include_top):
    sel = {}
    lay = {f"layers.{l}." for l in layers}
    for name in weight_map:
        if any(name.startswith(p) for p in lay):
            sel[name] = weight_map[name]
        elif include_top and TOP_LEVEL_RE.match(name):
            sel[name] = weight_map[name]
        elif any(fnmatch.fnmatch(name, p) for p in patterns):
            sel[name] = weight_map[name]
    return sel


def check_shard_name(s):
    if not SHARD_RE.match(s) or s in (MARKER, STATE) or s.endswith(".part"):
        raise Refused(f"refusing shard name {s!r} from the index (not a plain file name)")


def build_plan(args, weight_map):
    layers = parse_layers(args.layers) if args.layers else []
    patterns = args.patterns or []
    if not layers and not patterns:
        raise ValueError("give --layers and/or --patterns")
    sel = select_tensors(weight_map, layers, patterns, args.include_top)
    if not sel:
        raise ValueError("the selection matches no tensor of the index")
    shards = sorted(set(sel.values()))
    for s in shards:
        check_shard_name(s)
    info = file_listing(args, shards)
    users = {s: sorted({int(m.group(1)) for n, sh in sel.items() if sh == s and (m := re.match(r"layers\.(\d+)\.", n))}) for s in shards}
    plan = [dict(shard=s, size=info[s][0], sha256=info[s][1], layers=users[s]) for s in shards]
    steps = None
    if args.layer_at_a_time:
        top = sorted({s for n, s in sel.items() if TOP_LEVEL_RE.match(n)})
        steps = []
        for l in layers:
            need = sorted({weight_map[n] for n in weight_map if n.startswith(f"layers.{l}.")} | set(top))
            for s in need:
                check_shard_name(s)
            steps.append(dict(layer=l, shards=need))
    return plan, steps, sel


def peak_bytes(plan, steps, delete_after):
    sizes = {p["shard"]: p["size"] for p in plan}
    if not steps:
        return sum(sizes.values())
    if not delete_after:
        return sum(sizes.get(s, 0) for s in {s for st in steps for s in st["shards"]})
    peak, present = 0, set()
    for i, st in enumerate(steps):
        present |= set(st["shards"])
        peak = max(peak, sum(sizes.get(s, 0) for s in present))
        nxt = set(steps[i + 1]["shards"]) if i + 1 < len(steps) else set()
        present &= nxt
    return peak


def fmt_plan(plan, steps, total, peak):
    lines = [f"{'shard':<32} {'bytes':>16} {'sha256':<14} layers"]
    for p in plan:
        lines.append(f"{p['shard']:<32} {p['size']:>16,} {(p['sha256'] or 'UNVERIFIED')[:12]:<14} {','.join(map(str, p['layers'])) or '(top-level / pattern)'}")
    lines.append(f"{len(plan)} shard(s), {total:,} bytes ({total / 2**30:.2f} GiB)")
    if steps:
        lines.append(f"layer-at-a-time: {len(steps)} step(s), peak on disk {peak:,} bytes ({peak / 2**30:.2f} GiB)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------------------- dest
def claim_dest(dest: Path, repo, revision):
    if dest.exists():
        if not dest.is_dir():
            raise Refused(f"--dest {dest} is not a directory")
        entries = [e.name for e in dest.iterdir()]
        marker = dest / MARKER
        if entries and not marker.exists():
            raise Refused(f"--dest {dest} is not empty and was not created by hf_fetch (no {MARKER}): refusing to touch it")
        if marker.exists():
            m = json.loads(marker.read_text())
            if m.get("repo") != repo:
                raise Refused(f"--dest {dest} belongs to {m.get('repo')}, not {repo}")
            if m.get("revision") != revision:
                raise Refused(f"--dest {dest} holds shards of revision {m.get('revision')}, this run is {revision}: continue this directory with --revision {m.get('revision')} or use a new directory (shards of two commits must not mix)")
    else:
        dest.mkdir(parents=True)
    (dest / MARKER).write_text(json.dumps(dict(repo=repo, revision=revision, tool="hf_fetch")))


def load_state(dest):
    p = dest / STATE
    return json.loads(p.read_text()) if p.exists() else {}


def save_state(dest, st):
    tmp = dest / (STATE + ".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    os.replace(tmp, dest / STATE)


def free_bytes(path: Path):
    p = path
    while not p.exists():
        p = p.parent
    return shutil.disk_usage(p).free


def need_free(path, need, min_free, what, reserved=0):
    free = free_bytes(path)
    if need + reserved + min_free > free:
        raise Refused(f"{what}: {need:,} bytes to fetch (+ {reserved:,} reserved by shards in flight) + --min-free {min_free:,} > {free:,} bytes free on the filesystem of {path}")


class Reserver:
    """bytes the shards in flight still have to write. A shard checks the free space and reserves its remaining bytes under one lock, so two workers cannot both
    count the same free bytes; the reservation shrinks as the shard writes (the written bytes are already gone from the free space) and is released at the end."""

    def __init__(self):
        self.lock = threading.Lock()
        self.reserved = 0

    def reserve(self, dest, need, min_free, what):
        with self.lock:
            need_free(dest, need, min_free, what, self.reserved)
            self.reserved += need

    def wrote(self, n):
        with self.lock:
            self.reserved -= n

    def release(self, rest):
        with self.lock:
            self.reserved -= rest


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------------------- download
RESERVER = Reserver()


def fetch_shard(args, dest: Path, item, state):
    name, size, want = item["shard"], item["size"], item["sha256"]
    final, part = dest / name, dest / (name + ".part")
    assert final.parent == dest
    if final.exists() and final.stat().st_size == size:
        st = state.get(name)
        if st and st.get("verified") and st.get("size") == size and st.get("mtime_ns") == final.stat().st_mtime_ns:
            return "kept"
        if want is None or sha256_file(final) == want:
            state[name] = dict(size=size, verified=True, mtime_ns=final.stat().st_mtime_ns, sha256=want)
            return "verified"
        final.unlink()   # ours but corrupt: fetch again
    url = f"{args.base_url}/{args.repo}/resolve/{args.revision}/{name}"
    last = None
    for attempt in range(args.retries):
        have = part.stat().st_size if part.exists() else 0
        if have > size:
            part.unlink()
            have = 0
        RESERVER.reserve(dest, size - have, args.min_free, f"before {name}")
        left = size - have            # what this attempt still holds in the shared reservation
        try:
            if have < size:
                with http_open(url, {"Range": f"bytes={have}-"} if have else None, timeout=args.timeout) as r:
                    if have and r.status != 206:
                        RESERVER.wrote(-have)   # the server ignored the Range header: the file is rewritten from 0 (its bytes are freed by the truncation)
                        left += have
                        have = 0
                    mode = "ab" if have else "wb"
                    with open(part, mode) as f:
                        while True:
                            try:
                                chunk = r.read(CHUNK)
                            except http.client.IncompleteRead as e:   # the connection dropped mid-body: keep what arrived, resume from there
                                f.write(e.partial)
                                RESERVER.wrote(len(e.partial))
                                left -= len(e.partial)
                                raise OSError(f"connection closed after {len(e.partial)} more bytes")
                            if not chunk:
                                break
                            f.write(chunk)
                            RESERVER.wrote(len(chunk))
                            left -= len(chunk)
            got = part.stat().st_size
            if got != size:
                raise OSError(f"short read: {got} of {size} bytes")
            break
        except (urllib.error.URLError, http.client.HTTPException, OSError) as e:
            last = e
            time.sleep(min(0.2 * 2 ** attempt, 5))
        finally:
            RESERVER.release(left)
    else:
        raise RuntimeError(f"{name}: download failed after {args.retries} attempts: {last}")
    if want is not None:
        got = sha256_file(part)
        if got != want:
            part.unlink()
            raise VerifyError(f"{name}: sha256 mismatch (got {got}, expected {want}); the partial file was deleted")
    os.replace(part, final)
    state[name] = dict(size=size, verified=want is not None, mtime_ns=final.stat().st_mtime_ns, sha256=want, downloaded=True)
    return "downloaded"


def fetch_all(args, dest, items, state):
    done = {}
    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
        futs = {it["shard"]: ex.submit(fetch_shard, args, dest, it, state) for it in items}
        err = None
        for s, f in futs.items():
            try:
                done[s] = f.result()
                print(f"  {s}: {done[s]}", flush=True)
            except Exception as e:   # collect, let the others finish their file, raise the first
                err = err or e
        if err:
            raise err
    save_state(dest, state)
    return done


def delete_shards(dest, names, state):
    for n in names:
        p = dest / n
        if p.parent == dest and p.exists() and state.get(n, {}).get("downloaded"):
            p.unlink()
            print(f"  deleted {n}", flush=True)
        state.pop(n, None)
    save_state(dest, state)


def run_exec(cmd, dest, layer=None):
    env = dict(os.environ, HF_FETCH_DEST=str(dest))
    if layer is not None:
        env["HF_FETCH_LAYER"] = str(layer)
    r = subprocess.run(shlex.split(cmd), env=env)
    return r.returncode


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dest", required=True)
    ap.add_argument("--layers", default=None, help="checkpoint layers, e.g. 0-3,21,40-42")
    ap.add_argument("--patterns", action="append", default=None, help="extra tensor-name globs (repeatable), e.g. 'mtp.0.*'")
    ap.add_argument("--include-top", action="store_true", help="also the shards of embed / head / norm / hc_head_*")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=None, help="commit sha / tag / branch; default: the sha of main at start, pinned for the whole run")
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--index", default=None, help="a local model.safetensors.index.json (default: tests/deepseek4/hf/ or fetched)")
    ap.add_argument("--fetch-index", action="store_true", help="(no-op, kept for old command lines: the index of the pinned revision is always fetched unless --index is given)")
    ap.add_argument("--allow-unverified", action="store_true", help="accept shards without a published sha256 (their plan rows say UNVERIFIED)")
    ap.add_argument("--min-free", type=int, default=30 * 2**30, help="bytes that must stay free on --dest's filesystem after the fetch (default 30 GiB)")
    ap.add_argument("--max-bytes", type=int, default=None, help="refuse to start when the plan (its peak with --layer-at-a-time) exceeds this")
    ap.add_argument("--concurrency", type=int, default=2)
    ap.add_argument("--retries", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=60)
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the byte total; request no shard")
    ap.add_argument("--delete-after", action="store_true")
    ap.add_argument("--layer-at-a-time", action="store_true")
    ap.add_argument("--exec", dest="exec_cmd", default=None, help="command run after the shards are in place (per layer with --layer-at-a-time)")
    args = ap.parse_args(argv)
    args.base_url = args.base_url.rstrip("/")
    dest = Path(args.dest).resolve()
    try:
        RESERVER.reserved = 0
        args.revision = resolve_revision(args)
        print(f"revision: {args.revision}")
        weight_map = load_index(args, dest)
        plan, steps, sel = build_plan(args, weight_map)
        total = sum(p["size"] for p in plan)
        peak = peak_bytes(plan, steps, args.delete_after)
        print(fmt_plan(plan, steps, total, peak))
        if args.max_bytes is not None and (peak if steps else total) > args.max_bytes:
            raise Refused(f"the plan needs {(peak if steps else total):,} bytes, --max-bytes is {args.max_bytes:,}: refusing to start")
        unverified = [p["shard"] for p in plan if not p["sha256"]]
        if unverified and not args.allow_unverified:
            raise Refused(f"no sha256 is published for {unverified}: refusing to fetch unverifiable shards (--allow-unverified overrides)")
        if args.dry_run:
            print("dry run: no shard was requested")
            return 0
        have = lambda p: (dest / p["shard"]).exists() and (dest / p["shard"]).stat().st_size == p["size"]
        need_free(dest, (peak if steps else sum(p["size"] for p in plan if not have(p))), args.min_free, "refusing to start")
        if args.layer_at_a_time and not args.exec_cmd:
            raise ValueError("--layer-at-a-time needs --exec")
        claim_dest(dest, args.repo, args.revision)
        state = load_state(dest)
        sizes = {p["shard"]: p for p in plan}
        if steps:
            for i, st in enumerate(steps):
                print(f"layer {st['layer']}: {len(st['shards'])} shard(s)", flush=True)
                fetch_all(args, dest, [sizes[s] for s in st["shards"]], state)
                rc = run_exec(args.exec_cmd, dest, st["layer"])
                if rc != 0:
                    print(f"--exec failed for layer {st['layer']} (exit {rc}); shards left in place", file=sys.stderr)
                    return 1
                if args.delete_after:
                    nxt = set(steps[i + 1]["shards"]) if i + 1 < len(steps) else set()
                    delete_shards(dest, [s for s in st["shards"] if s not in nxt], state)
            return 0
        fetch_all(args, dest, plan, state)
        if args.exec_cmd:
            rc = run_exec(args.exec_cmd, dest)
            if rc != 0:
                print(f"--exec failed (exit {rc}); shards left in place", file=sys.stderr)
                return 1
        if args.delete_after:
            delete_shards(dest, [p["shard"] for p in plan], state)
        return 0
    except Refused as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    except VerifyError as e:
        print(f"verification failed: {e}", file=sys.stderr)
        return 3
    except (ValueError, RuntimeError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
