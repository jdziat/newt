"""
T6 — chronos_model_pool per-collection load-from-S3 + lease-safe LRU eviction.

Covers (per the Task-6 brief):
  1. A registered 'ready' collection model is downloaded, VALIDATED, loaded and
     leased; its forecast differs numerically from the base model and the
     response reports served_model == "collection:<model_id>".
  2. A deliberately CORRUPT registered GGUF falls back to the base model with a
     structured warning and HTTP 200 (never 500).
  3. Concurrency stress: many threads acquire/release across base + several
     collection ids with a LOW max_resident (=1) forcing constant eviction.
     Asserts no crash / no UAF — a leased entry is never erased mid-forecast
     (the process would SIGSEGV if the lease-safe invariant were broken).

Requires (skips cleanly otherwise):
  - build-cpu/bin/llama-server (T6 build)
  - tests/chronos/fixtures/chronos-2.gguf   (base)
  - tests/chronos/fixtures/chronos-2-ft.gguf (a genuine fine-tune of base;
    produced with `llama-chronos-cli --train`; see _ensure_ft_fixture)
  - Postgres at CHRONOS_TEST_DB_URI + MinIO at LLAMA_S3_* (podman infra;
    `source scratchpad/chronos-test-env.sh`)
  - boto3 (S3 upload) + a psql reachable via `podman exec <container> psql`
    (psycopg2 is not installed in this env; rows are inserted through psql).
"""

from __future__ import annotations

import concurrent.futures as cf
import json
import os
import pathlib
import socket
import subprocess
import time
import uuid
from urllib.parse import urlparse

import pytest
import requests

_ROOT    = pathlib.Path(__file__).resolve().parents[2]
_BIN     = _ROOT / "build-cpu" / "bin" / "llama-server"
_CLI     = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF    = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"
_FT_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2-ft.gguf"
_DATASET = _ROOT / "tests" / "chronos" / "fixtures" / "ft-dataset.jsonl"

_DB_URI = os.environ.get("CHRONOS_TEST_DB_URI",
                         "postgresql://postgres:test@127.0.0.1:5433/chronos_test")
_PG_CONTAINER = os.environ.get("CHRONOS_PG_CONTAINER", "chronos_pg")

_S3_ENDPOINT   = os.environ.get("LLAMA_S3_ENDPOINT",   "http://127.0.0.1:9000")
_S3_REGION     = os.environ.get("LLAMA_S3_REGION",     "us-east-1")
_S3_BUCKET     = os.environ.get("LLAMA_S3_BUCKET",     "llm-models")
_S3_ACCESS_KEY = os.environ.get("LLAMA_S3_ACCESS_KEY", "minioadmin")
_S3_SECRET_KEY = os.environ.get("LLAMA_S3_SECRET_KEY", "minioadmin")
_S3_KEY_PREFIX = os.environ.get("LLAMA_S3_KEY_PREFIX", "")

# A fixed target series used across base/collection forecasts.
_SERIES  = [{"id": "t", "role": "target",
             "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]}]
_HORIZON = 4


# ─────────────────────────────────────────────────────────────────────────────
# Skip guards + infra helpers
# ─────────────────────────────────────────────────────────────────────────────

def _tcp_ok(url: str) -> bool:
    try:
        p = urlparse(url)
        host = p.hostname or "127.0.0.1"
        port = p.port or (443 if p.scheme == "https" else 80)
        s = socket.create_connection((host, port), timeout=2)
        s.close()
        return True
    except OSError:
        return False


def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"server binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"base GGUF absent: {_GGUF}")
    if not _tcp_ok(_DB_URI.replace("postgresql://", "http://")):
        reasons.append(f"Postgres not reachable at {_DB_URI}")
    if not _tcp_ok(_S3_ENDPOINT):
        reasons.append(f"S3/minio not reachable at {_S3_ENDPOINT}")
    try:
        import boto3  # noqa: F401
    except Exception:
        reasons.append("boto3 not installed")
    if _psql_tool() is None:
        reasons.append("no psql reachable (podman exec or PATH)")
    if reasons:
        pytest.skip("; ".join(reasons))


def _psql_tool():
    """Return a callable runner(sql)->CompletedProcess, or None if no psql found.

    Prefers `psql` on PATH, else `podman exec <container> psql`.
    """
    p = urlparse(_DB_URI)
    db   = (p.path or "/postgres").lstrip("/") or "postgres"
    user = p.username or "postgres"

    def _run_path(sql: str):
        env = os.environ.copy()
        if p.password:
            env["PGPASSWORD"] = p.password
        return subprocess.run(
            ["psql", "-h", p.hostname or "127.0.0.1", "-p", str(p.port or 5432),
             "-U", user, "-d", db, "-v", "ON_ERROR_STOP=1", "-c", sql],
            capture_output=True, text=True, env=env, timeout=30)

    def _run_podman(sql: str):
        return subprocess.run(
            ["podman", "exec", "-e", f"PGPASSWORD={p.password or ''}", _PG_CONTAINER,
             "psql", "-U", user, "-d", db, "-v", "ON_ERROR_STOP=1", "-c", sql],
            capture_output=True, text=True, timeout=30)

    # Probe psql on PATH
    try:
        r = subprocess.run(["psql", "--version"], capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return _run_path
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    # Probe podman exec
    try:
        r = subprocess.run(["podman", "exec", _PG_CONTAINER, "psql", "--version"],
                           capture_output=True, text=True, timeout=10)
        if r.returncode == 0:
            return _run_podman
    except (FileNotFoundError, subprocess.SubprocessError):
        pass
    return None


def _psql(sql: str) -> None:
    runner = _psql_tool()
    assert runner is not None, "no psql available"
    r = runner(sql)
    assert r.returncode == 0, f"psql failed: {r.returncode}\nSQL: {sql}\nstderr: {r.stderr}"


def _s3():
    import boto3
    from botocore.client import Config
    return boto3.client(
        "s3",
        endpoint_url=_S3_ENDPOINT,
        aws_access_key_id=_S3_ACCESS_KEY,
        aws_secret_access_key=_S3_SECRET_KEY,
        region_name=_S3_REGION,
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def _ensure_ft_fixture() -> None:
    """Produce chronos-2-ft.gguf (a genuine fine-tune of base) if missing.

    Cached across runs. Uses the existing training CLI on a small synthetic
    dataset, then asserts it validates as a fine-tune of base.
    """
    if _FT_GGUF.exists():
        return
    if not _CLI.exists():
        pytest.skip(f"chronos CLI absent, cannot build FT fixture: {_CLI}")
    ds = _DATASET
    if not ds.exists():
        # 5 synthetic target series, length 200 (>= ctx 64 + horizon 48).
        import math
        rows = []
        for k, fn in enumerate([
            lambda i: 10 + 3 * math.sin(i / 3.0) + (2 if i % 6 < 3 else -1),
            lambda i: 100 + i * 0.7 + 3 * math.sin(i / 5.0),
            lambda i: 5 + math.sin(i / 2.0) * 0.8 + 0.3 * math.cos(i / 7.0),
            lambda i: 50 + 15 * math.sin(i / 4.0),
            lambda i: 20 + 0.1 * i + 5 * math.sin(i / 6.0),
        ]):
            rows.append({"id": f"s{k}", "role": "target",
                         "values": [round(float(fn(i)), 4) for i in range(200)]})
        ds = _ROOT / "tests" / "chronos" / "fixtures" / "ft-dataset.jsonl"
        ds.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    r = subprocess.run(
        [str(_CLI), "--model", str(_GGUF), "--train", "--dataset", str(ds),
         "--out", str(_FT_GGUF), "--epochs", "6", "--lr", "1e-3"],
        capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and _FT_GGUF.exists(), \
        f"FT training failed: {r.returncode}\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ready(port: int, proc: subprocess.Popen, timeout: float = 120.0) -> None:
    url = f"http://127.0.0.1:{port}/health"
    elapsed = 0.0
    while elapsed < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"Server exited early (code {proc.returncode})")
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
        elapsed += 0.5
    raise TimeoutError(f"Server not ready on {port} within {timeout}s")


@pytest.fixture(scope="module")
def pool_server():
    """llama-server with DB + S3 + a LOW resident cap (=1) to force eviction."""
    _skip_if_absent()
    _ensure_ft_fixture()
    port = _free_port()
    cmd = [
        str(_BIN),
        "--host", "127.0.0.1", "--port", str(port),
        "--chronos-model", str(_GGUF),
        "--chronos-backend", "cpu",
        "--db-connection", _DB_URI,
        "--no-webui", "--no-slots",
    ]
    env = os.environ.copy()
    env["LLAMA_S3_ENDPOINT"]   = _S3_ENDPOINT
    env["LLAMA_S3_REGION"]     = _S3_REGION
    env["LLAMA_S3_BUCKET"]     = _S3_BUCKET
    env["LLAMA_S3_ACCESS_KEY"] = _S3_ACCESS_KEY
    env["LLAMA_S3_SECRET_KEY"] = _S3_SECRET_KEY
    env["LLAMA_S3_KEY_PREFIX"] = _S3_KEY_PREFIX
    env["LLAMA_CHRONOS_MAX_RESIDENT"] = "1"   # force LRU eviction under stress
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        _wait_ready(port, proc)
        yield proc, f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


# ─────────────────────────────────────────────────────────────────────────────
# Fixture-model registration helpers
# ─────────────────────────────────────────────────────────────────────────────

def _create_collection(base: str, name: str) -> str:
    r = requests.post(f"{base}/v1/collections", json={"name": name}, timeout=15)
    assert r.status_code == 200, f"collection create failed: {r.status_code} {r.text}"
    return r.json()["collection_id"]


def _register_model(cid: str, body: bytes, *, status: str = "ready",
                    key: str | None = None) -> tuple[str, str]:
    """Upload `body` to S3 and INSERT a chronos_models row. Returns (model_id, s3_uri)."""
    jid = "job_" + uuid.uuid4().hex[:12]
    mid = "cm_" + uuid.uuid4().hex[:12]
    if key is None:
        key = f"chronos/collections/{cid}/models/{jid}/model.gguf"
    _s3().put_object(Bucket=_S3_BUCKET, Key=key, Body=body)
    s3_uri = f"s3://{_S3_BUCKET}/{key}"
    ts = int(time.time() * 1000)
    _psql(
        "INSERT INTO chronos_models "
        "(id, collection_id, training_job_id, s3_uri, base_model, status, created_at) "
        f"VALUES ('{mid}', '{cid}', '{jid}', '{s3_uri}', 'chronos-2', '{status}', {ts});"
    )
    return mid, s3_uri


def _forecast(base: str, *, collection: str | None = None):
    payload = {"horizon": _HORIZON, "series": _SERIES}
    if collection is not None:
        payload["collection"] = collection
    return requests.post(f"{base}/v1/forecast", json=payload, timeout=60)


def _point(resp_json) -> list[float]:
    return list(resp_json["forecasts"][0]["mean"])


# ─────────────────────────────────────────────────────────────────────────────
# Test 1 — registered ready model loads, validates, differs from base
# ─────────────────────────────────────────────────────────────────────────────

def test_registered_model_loads_validates_and_differs(pool_server):
    _proc, base = pool_server

    # Baseline forecast from the base model (no collection).
    rb = _forecast(base, collection=None)
    assert rb.status_code == 200, f"base forecast failed: {rb.status_code} {rb.text}"
    base_pt = _point(rb.json())
    assert rb.json().get("served_model") == "base", f"expected served_model=base: {rb.json()}"

    # Register the fine-tuned model as a 'ready' collection model.
    cid = _create_collection(base, f"t6-load-{uuid.uuid4()}")
    mid, _ = _register_model(cid, _FT_GGUF.read_bytes(), status="ready")

    # Forecast via the collection → must load+validate+serve the fine-tune.
    rc = _forecast(base, collection=cid)
    assert rc.status_code == 200, f"collection forecast failed: {rc.status_code} {rc.text}"
    body = rc.json()
    # served_model carries the COLLECTION id (not the model row id).
    # Gate-fix R1: server uses collection:{cid} — consistent with test_e2e_training.py fix.
    assert body.get("served_model") == f"collection:{cid}", \
        f"expected served_model=collection:{cid}, got: {body.get('served_model')}"
    coll_pt = _point(body)

    # The fine-tune must produce a numerically different forecast than base.
    max_abs = max(abs(a - b) for a, b in zip(base_pt, coll_pt))
    assert max_abs > 1e-4, \
        f"collection forecast identical to base (max|Δ|={max_abs}) — fine-tune not served?\n" \
        f"base={base_pt}\ncoll={coll_pt}"


# ─────────────────────────────────────────────────────────────────────────────
# Test 2 — corrupt registered model → base fallback, HTTP 200 (never 500)
# ─────────────────────────────────────────────────────────────────────────────

def test_corrupt_model_falls_back_to_base(pool_server):
    _proc, base = pool_server

    cid = _create_collection(base, f"t6-corrupt-{uuid.uuid4()}")
    # A truncated GGUF: valid magic prefix but incomplete → load/validate fails.
    corrupt = _FT_GGUF.read_bytes()[:4096]
    _register_model(cid, corrupt, status="ready")

    rc = _forecast(base, collection=cid)
    assert rc.status_code == 200, \
        f"corrupt model must fall back to base with 200, got: {rc.status_code} {rc.text}"
    body = rc.json()
    assert "forecasts" in body, f"missing forecasts on fallback: {body}"
    assert body.get("served_model") == "base", \
        f"corrupt model must be served by base fallback, got: {body.get('served_model')}"


# ─────────────────────────────────────────────────────────────────────────────
# Test 3 — concurrency stress: LRU eviction under load must not UAF/crash
# ─────────────────────────────────────────────────────────────────────────────

def test_pool_eviction_concurrency_stress(pool_server):
    proc, base = pool_server

    # Several collections all registering the (valid) fine-tune. With
    # max_resident=1 every cross-collection request forces a load+evict, so
    # forecasts on one collection overlap with eviction of another — exactly the
    # lease-vs-evict window the ref-count must protect.
    ft_bytes = _FT_GGUF.read_bytes()
    cids = []
    mids = {}
    for i in range(4):
        cid = _create_collection(base, f"t6-stress-{i}-{uuid.uuid4()}")
        mid, _ = _register_model(cid, ft_bytes, status="ready")
        cids.append(cid)
        mids[cid] = mid

    # Warm each collection once (serial) so the S3 file is cached locally; keeps
    # the concurrent phase about load/evict cycling, not 4x parallel downloads.
    for cid in cids:
        r = _forecast(base, collection=cid)
        assert r.status_code == 200, f"warmup failed for {cid}: {r.status_code} {r.text}"

    targets = [None] + cids  # None → base entry (never evicted)
    N_THREADS = 6
    ITERS_PER_THREAD = 20
    errors: list[str] = []

    def worker(tid: int):
        sess = requests.Session()
        for k in range(ITERS_PER_THREAD):
            tgt = targets[(tid + k) % len(targets)]
            try:
                payload = {"horizon": _HORIZON, "series": _SERIES}
                if tgt is not None:
                    payload["collection"] = tgt
                r = sess.post(f"{base}/v1/forecast", json=payload, timeout=60)
            except requests.RequestException as e:
                errors.append(f"request exception (thread {tid}): {e!r}")
                return
            # A busy single-flight entry may legitimately return 503 ("in progress");
            # accept 200 or 503, but never a crash / 500.
            if r.status_code not in (200, 503):
                errors.append(f"unexpected status {r.status_code} (thread {tid}, tgt={tgt}): {r.text[:200]}")
                return
            if r.status_code == 200 and tgt is not None:
                served = r.json().get("served_model")
                # served_model carries collection id, not model row id (gate-fix R1)
                if served != f"collection:{tgt}":
                    errors.append(f"wrong served_model for {tgt}: {served}")

    with cf.ThreadPoolExecutor(max_workers=N_THREADS) as ex:
        futs = [ex.submit(worker, t) for t in range(N_THREADS)]
        for f in futs:
            f.result()

    # The server must still be alive (a UAF would have SIGSEGV'd it mid-stress).
    assert proc.poll() is None, f"server crashed during eviction stress (code {proc.returncode})"
    assert not errors, "stress errors:\n" + "\n".join(errors[:20])

    # Final sanity: base + one collection still forecast cleanly post-stress.
    assert _forecast(base, collection=None).status_code == 200
    rc = _forecast(base, collection=cids[0])
    assert rc.status_code == 200
    # served_model carries collection id, not model row id (gate-fix R1)
    assert rc.json().get("served_model") == f"collection:{cids[0]}"
