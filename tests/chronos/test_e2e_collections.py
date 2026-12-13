"""
E2E CRUD tests for the Chronos-2 /v1/collections endpoints.

Requires:
  - build-cpu/bin/llama-server built with --db-connection support
  - A running PostgreSQL instance at CHRONOS_TEST_DB_URI
    (default: postgresql://postgres:test@127.0.0.1:5433/chronos_test)
  - tests/chronos/fixtures/chronos-2.gguf

Additional dataset-upload tests (test_dataset_*) also require:
  - A running MinIO/S3 instance at LLAMA_S3_ENDPOINT
    (default: http://127.0.0.1:9000, bucket llm-models, keys minioadmin/minioadmin)

The module skips cleanly if the binary, GGUF, or DB URI is unavailable.
"""

from __future__ import annotations

import json
import os
import pathlib
import socket
import subprocess
import time
import uuid

import pytest
import requests

_ROOT    = pathlib.Path(__file__).resolve().parents[2]
_BIN     = _ROOT / "build-cpu" / "bin" / "llama-server"
_GGUF    = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"

_DEFAULT_DB_URI = "postgresql://postgres:test@127.0.0.1:5433/chronos_test"
_DB_URI = os.environ.get("CHRONOS_TEST_DB_URI", _DEFAULT_DB_URI)

# S3/MinIO configuration (env vars or defaults matching chronos-test-env.sh)
_DEFAULT_S3_ENDPOINT   = "http://127.0.0.1:9000"
_DEFAULT_S3_REGION     = "us-east-1"
_DEFAULT_S3_BUCKET     = "llm-models"
_DEFAULT_S3_ACCESS_KEY = "minioadmin"
_DEFAULT_S3_SECRET_KEY = "minioadmin"
_DEFAULT_S3_KEY_PREFIX = ""

_S3_ENDPOINT   = os.environ.get("LLAMA_S3_ENDPOINT",   _DEFAULT_S3_ENDPOINT)
_S3_REGION     = os.environ.get("LLAMA_S3_REGION",     _DEFAULT_S3_REGION)
_S3_BUCKET     = os.environ.get("LLAMA_S3_BUCKET",     _DEFAULT_S3_BUCKET)
_S3_ACCESS_KEY = os.environ.get("LLAMA_S3_ACCESS_KEY", _DEFAULT_S3_ACCESS_KEY)
_S3_SECRET_KEY = os.environ.get("LLAMA_S3_SECRET_KEY", _DEFAULT_S3_SECRET_KEY)
_S3_KEY_PREFIX = os.environ.get("LLAMA_S3_KEY_PREFIX", _DEFAULT_S3_KEY_PREFIX)


def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"server binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF absent: {_GGUF}")
    if not _DB_URI:
        reasons.append("CHRONOS_TEST_DB_URI not set")
    if reasons:
        pytest.skip("; ".join(reasons))


def _skip_if_absent_no_db() -> None:
    """Skip guard for no-DB tests: requires only binary + GGUF (no DB URI needed)."""
    reasons = []
    if not _BIN.exists():
        reasons.append(f"server binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


def _skip_if_absent_with_s3() -> None:
    """Additional skip check that also verifies S3 endpoint is reachable."""
    _skip_if_absent()
    if not _S3_ENDPOINT:
        pytest.skip("LLAMA_S3_ENDPOINT not set")
    # TCP reachability probe — fail fast instead of waiting 120 s for server start
    try:
        from urllib.parse import urlparse
        parsed = urlparse(_S3_ENDPOINT)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        sock = socket.create_connection((host, port), timeout=2)
        sock.close()
    except OSError:
        pytest.skip(f"S3/minio not reachable at {_S3_ENDPOINT}")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ready(port: int, timeout: float = 120.0, proc: subprocess.Popen = None) -> None:
    url = f"http://127.0.0.1:{port}/health"
    elapsed = 0.0
    while elapsed < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server exited unexpectedly (code {proc.returncode})")
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
        elapsed += 0.5
    raise TimeoutError(f"Server not ready on port {port} within {timeout}s")


@pytest.fixture(scope="module")
def db_server():
    """Start llama-server with --db-connection; yield base URL; kill at end."""
    _skip_if_absent()
    port = _free_port()
    cmd = [
        str(_BIN),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--chronos-model", str(_GGUF),
        "--chronos-backend", "cpu",
        "--db-connection", _DB_URI,
        "--no-webui",
        "--no-slots",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(port, timeout=120, proc=proc)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@pytest.fixture(scope="module")
def db_s3_server():
    """Start llama-server with --db-connection AND S3 env vars; yield base URL."""
    _skip_if_absent_with_s3()
    port = _free_port()
    cmd = [
        str(_BIN),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--chronos-model", str(_GGUF),
        "--chronos-backend", "cpu",
        "--db-connection", _DB_URI,
        "--no-webui",
        "--no-slots",
    ]
    # Pass S3 config via environment variables (the server reads LLAMA_S3_* env vars)
    env = os.environ.copy()
    env["LLAMA_S3_ENDPOINT"]   = _S3_ENDPOINT
    env["LLAMA_S3_REGION"]     = _S3_REGION
    env["LLAMA_S3_BUCKET"]     = _S3_BUCKET
    env["LLAMA_S3_ACCESS_KEY"] = _S3_ACCESS_KEY
    env["LLAMA_S3_SECRET_KEY"] = _S3_SECRET_KEY
    env["LLAMA_S3_KEY_PREFIX"] = _S3_KEY_PREFIX

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    try:
        _wait_ready(port, timeout=120, proc=proc)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


@pytest.fixture(scope="module")
def no_db_server():
    """Start llama-server WITHOUT --db-connection (chronos model loaded, no DB).

    Used to verify that collection/forecast-with-collection endpoints respond 503
    while plain /v1/forecast (no collection field) still works.
    """
    _skip_if_absent_no_db()
    port = _free_port()
    cmd = [
        str(_BIN),
        "--host", "127.0.0.1",
        "--port", str(port),
        "--chronos-model", str(_GGUF),
        "--chronos-backend", "cpu",
        "--no-webui",
        "--no-slots",
        # intentionally NO --db-connection
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(port, timeout=120, proc=proc)
        yield f"http://127.0.0.1:{port}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


# ─────────────────────────────────────────────────────────────────────────────
# Existing collection CRUD tests (regression guard)
# ─────────────────────────────────────────────────────────────────────────────

def test_collection_crud(db_server):
    """Full CRUD lifecycle: create → read → list → delete → confirm 404."""
    base = db_server

    unique_name = f"demo-{uuid.uuid4()}"

    # POST /v1/collections — happy path
    r = requests.post(f"{base}/v1/collections", json={"name": unique_name}, timeout=15)
    assert r.status_code == 200, f"POST failed: {r.status_code} {r.text}"
    body = r.json()
    assert "collection_id" in body, f"Missing collection_id: {body}"
    col_id = body["collection_id"]
    assert col_id.startswith("col_"), f"Unexpected id format: {col_id}"

    # GET /v1/collections/:id — should return the created collection
    r = requests.get(f"{base}/v1/collections/{col_id}", timeout=15)
    assert r.status_code == 200, f"GET single failed: {r.status_code} {r.text}"
    col = r.json()
    assert col.get("name") == unique_name, f"Name mismatch: {col}"

    # GET /v1/collections — list should contain the created collection
    r = requests.get(f"{base}/v1/collections", timeout=15)
    assert r.status_code == 200, f"GET list failed: {r.status_code} {r.text}"
    listing = r.json()
    assert isinstance(listing, list), f"Expected array, got: {type(listing)}"
    ids_in_list = [item.get("id") for item in listing]
    assert col_id in ids_in_list, f"{col_id} not found in listing: {ids_in_list}"

    # DELETE /v1/collections/:id — should return 204
    r = requests.delete(f"{base}/v1/collections/{col_id}", timeout=15)
    assert r.status_code == 204, f"DELETE failed: {r.status_code} {r.text}"

    # GET /v1/collections/:id after delete — should return 404
    r = requests.get(f"{base}/v1/collections/{col_id}", timeout=15)
    assert r.status_code == 404, f"Expected 404 after delete, got: {r.status_code} {r.text}"


def test_collection_post_missing_name(db_server):
    """POST with missing name field must return 400."""
    base = db_server
    r = requests.post(f"{base}/v1/collections", json={}, timeout=15)
    assert r.status_code == 400, f"Expected 400, got: {r.status_code} {r.text}"
    assert "error" in r.json(), f"Expected error field: {r.json()}"


def test_collection_post_empty_name(db_server):
    """POST with empty name string must return 400."""
    base = db_server
    r = requests.post(f"{base}/v1/collections", json={"name": ""}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for empty name, got: {r.status_code} {r.text}"
    assert "error" in r.json(), f"Expected error field: {r.json()}"


# ─────────────────────────────────────────────────────────────────────────────
# Dataset upload tests (T4) — require S3
# ─────────────────────────────────────────────────────────────────────────────

def _make_jsonl_3_series() -> str:
    """Build a 3-series JSONL payload (15 + 20 + 10 points)."""
    lines = [
        json.dumps({"id": "series_A", "values": [1.0, 2.0, None, 4.0, 5.5] * 3}),
        json.dumps({"id": "series_B", "values": list(range(20)), "freq": "1D"}),
        json.dumps({
            "id": "series_C",
            "values": [float(i) * 0.5 for i in range(10)],
            "covariates": [{"id": "cov1", "role": "past_covariate",
                            "values": list(range(10))}],
        }),
    ]
    return "\n".join(lines) + "\n"


def test_dataset_upload(db_s3_server):
    """Happy path: POST 3-series JSONL → 200 {dataset_id, n_series:3, n_points, stats};
    GET /datasets → contains the new entry."""
    base = db_s3_server
    col_name = f"col-ds-{uuid.uuid4()}"

    # Create collection
    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    # Upload dataset
    payload = _make_jsonl_3_series()
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=payload,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=30,
    )
    assert r.status_code == 200, f"Dataset upload failed: {r.status_code} {r.text}"
    body = r.json()
    assert "dataset_id" in body, f"Missing dataset_id: {body}"
    assert body["dataset_id"].startswith("ds_"), f"Bad dataset_id format: {body['dataset_id']}"
    assert body["n_series"] == 3, f"Expected n_series=3, got: {body['n_series']}"
    assert body["n_points"] == 45, f"Expected n_points=45 (15+20+10), got: {body['n_points']}"

    stats = body.get("stats", {})
    assert stats.get("n_series") == 3, f"stats.n_series wrong: {stats}"
    assert stats.get("n_points") == 45, f"stats.n_points wrong: {stats}"
    assert stats.get("n_null") == 3, f"Expected 3 nulls (series_A has None*3), got: {stats}"
    assert stats.get("length_min") == 10, f"length_min should be 10 (series_C): {stats}"
    assert stats.get("length_max") == 20, f"length_max should be 20 (series_B): {stats}"

    dataset_id = body["dataset_id"]

    # GET /v1/collections/:id/datasets — should contain the new dataset
    r = requests.get(f"{base}/v1/collections/{col_id}/datasets", timeout=15)
    assert r.status_code == 200, f"GET datasets failed: {r.status_code} {r.text}"
    listing = r.json()
    assert isinstance(listing, list), f"Expected list: {listing}"
    ds_ids = [d.get("id") for d in listing]
    assert dataset_id in ds_ids, f"{dataset_id} not found in dataset listing: {ds_ids}"


def test_dataset_bad_jsonl(db_s3_server):
    """A malformed JSON line must return 400 with a line-number hint."""
    base = db_s3_server
    col_name = f"col-bad-{uuid.uuid4()}"

    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200
    col_id = r.json()["collection_id"]

    # First line OK, second line broken
    bad_payload = (
        '{"id":"s1","values":[1,2,3]}\n'
        'this is not json at all\n'
    )
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=bad_payload,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=15,
    )
    assert r.status_code == 400, f"Expected 400 for bad JSONL, got: {r.status_code} {r.text}"
    err = r.json()
    assert "error" in err, f"Expected error field: {err}"
    # Server should mention line number (line 2)
    msg = err["error"].get("message", "")
    assert "line 2" in msg or "2" in msg, f"Expected line-number in error: {msg}"


def test_dataset_oversize_series(db_s3_server):
    """Submitting > 10000 series must return 400 (checked incrementally, small per-series)."""
    base = db_s3_server
    col_name = f"col-big-{uuid.uuid4()}"

    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200
    col_id = r.json()["collection_id"]

    # 10001 tiny series (1 point each) — well under body-size cap but over series cap
    lines = [json.dumps({"id": f"s{i}", "values": [float(i)]}) for i in range(10001)]
    payload = "\n".join(lines) + "\n"

    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=payload,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=30,
    )
    assert r.status_code == 400, f"Expected 400 for >10000 series, got: {r.status_code} {r.text}"
    err = r.json()
    assert "error" in err
    msg = err["error"].get("message", "")
    assert "series" in msg.lower() or "10000" in msg, f"Unexpected error message: {msg}"


def test_dataset_unknown_collection(db_s3_server):
    """POSTing to a non-existent collection must return 404."""
    base = db_s3_server
    fake_id = "col_doesnotexist_" + uuid.uuid4().hex

    r = requests.post(
        f"{base}/v1/collections/{fake_id}/datasets",
        data='{"id":"s1","values":[1,2,3]}\n',
        headers={"Content-Type": "application/x-ndjson"},
        timeout=15,
    )
    assert r.status_code == 404, f"Expected 404 for unknown collection, got: {r.status_code} {r.text}"
    err = r.json()
    assert "error" in err, f"Expected error field: {err}"


def test_dataset_oversize_points(db_s3_server):
    """A single series with 5,000,001 points must return 400 (points cap enforcement)."""
    base = db_s3_server
    col_name = f"col-pts-{uuid.uuid4()}"

    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    # Build one series that exceeds MAX_TOTAL_POINTS (5,000,000)
    values = [0.0] * 5_000_001
    payload = json.dumps({"id": "big_series", "values": values}) + "\n"

    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=payload,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=60,
    )
    assert r.status_code == 400, f"Expected 400 for >5M points, got: {r.status_code} {r.text}"
    err = r.json()
    assert "error" in err, f"Expected error field: {err}"
    msg = err["error"].get("message", "")
    assert "point" in msg.lower() or "5000000" in msg, f"Unexpected error message: {msg}"


def test_forecast_collection_routing(db_server):
    """T6: /v1/forecast {collection} routing.

    - Known collection (no trained model in P1) → 200 served by base model.
    - Unknown collection → 404 with error body.
    - No 'collection' field → 200 (base path unchanged).
    """
    base = db_server

    _SERIES = [{"id": "t", "role": "target", "values": [1.0, 2.0, 3.0, 4.0, 5.0]}]
    _HORIZON = 3

    # Create a real collection
    col_name = f"test-routing-{uuid.uuid4()}"
    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    # 1. Known collection, no trained model in P1 → 200 served by base
    r = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_id, "horizon": _HORIZON, "series": _SERIES},
        timeout=30,
    )
    assert r.status_code == 200, f"Expected 200 for known collection, got {r.status_code}: {r.text}"
    body = r.json()
    assert "forecasts" in body, f"Missing 'forecasts' in response: {body}"
    assert len(body["forecasts"]) == 1, f"Expected 1 forecast: {body['forecasts']}"
    assert body["horizon"] == _HORIZON, f"horizon mismatch: {body}"

    # 2. Unknown collection → 404
    fake_id = "col_nonexistent_" + uuid.uuid4().hex
    r = requests.post(
        f"{base}/v1/forecast",
        json={"collection": fake_id, "horizon": _HORIZON, "series": _SERIES},
        timeout=30,
    )
    assert r.status_code == 404, f"Expected 404 for unknown collection, got {r.status_code}: {r.text}"
    err = r.json()
    assert "error" in err, f"Expected error field: {err}"
    assert fake_id in err["error"].get("message", ""), \
        f"Expected fake_id in error message: {err['error']}"

    # 3. No collection field → 200 (base path unaffected)
    r = requests.post(
        f"{base}/v1/forecast",
        json={"horizon": _HORIZON, "series": _SERIES},
        timeout=30,
    )
    assert r.status_code == 200, f"Expected 200 for base path (no collection), got {r.status_code}: {r.text}"
    body = r.json()
    assert "forecasts" in body, f"Missing 'forecasts' in base-path response: {body}"

    # 4. collection present but wrong type → 400
    r = requests.post(
        f"{base}/v1/forecast",
        json={"collection": 42, "horizon": _HORIZON, "series": _SERIES},
        timeout=30,
    )
    assert r.status_code == 400, f"Expected 400 for non-string collection, got {r.status_code}: {r.text}"
    err = r.json()
    assert "error" in err, f"Expected error field: {err}"


def test_dataset_missing_id(db_s3_server):
    """A series line lacking a string 'id' field must return 400."""
    base = db_s3_server
    col_name = f"col-noid-{uuid.uuid4()}"

    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    # Missing 'id' key entirely
    bad_payload = json.dumps({"values": [1.0, 2.0, 3.0]}) + "\n"
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=bad_payload,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=15,
    )
    assert r.status_code == 400, f"Expected 400 for missing 'id', got: {r.status_code} {r.text}"
    err = r.json()
    assert "error" in err, f"Expected error field: {err}"
    msg = err["error"].get("message", "")
    assert "id" in msg.lower(), f"Expected 'id' mentioned in error: {msg}"

    # 'id' present but not a string (numeric)
    bad_payload2 = json.dumps({"id": 42, "values": [1.0, 2.0, 3.0]}) + "\n"
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=bad_payload2,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=15,
    )
    assert r.status_code == 400, f"Expected 400 for non-string 'id', got: {r.status_code} {r.text}"
    err = r.json()
    assert "error" in err, f"Expected error field: {err}"

    # 'id' present but an EMPTY string — the client validator rejects this, so
    # the server must too (closes the client/server parity divergence).
    bad_payload3 = json.dumps({"id": "", "values": [1.0, 2.0, 3.0]}) + "\n"
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=bad_payload3,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=15,
    )
    assert r.status_code == 400, f"Expected 400 for empty 'id', got: {r.status_code} {r.text}"
    err = r.json()
    assert "error" in err, f"Expected error field: {err}"
    msg = err["error"].get("message", "")
    assert "empty" in msg.lower(), f"Expected 'empty' mentioned in error: {msg}"


def test_dataset_flat_role_rejected(db_s3_server):
    """A series line carrying a top-level 'role' key (the flat forecast format)
    must return 400 pointing at the nested 'covariates' array."""
    base = db_s3_server
    col_name = f"col-flatrole-{uuid.uuid4()}"

    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    payload = (
        json.dumps({"id": "t1", "values": [1.0, 2.0, 3.0]}) + "\n" +
        json.dumps({"id": "c1", "role": "past_covariate", "values": [4.0, 5.0, 6.0]}) + "\n"
    )
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=payload,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=15,
    )
    assert r.status_code == 400, f"Expected 400 for top-level 'role', got: {r.status_code} {r.text}"
    msg = r.json()["error"].get("message", "")
    assert "'role' is not valid on a series line" in msg, f"Unexpected message: {msg}"
    assert "covariates" in msg, f"Expected remedy mentioning 'covariates': {msg}"
    assert "line 2" in msg, f"Expected offending line number in error: {msg}"


def test_dataset_duplicate_id_rejected(db_s3_server):
    """Two series lines with the same 'id' in one upload must return 400
    naming the id and both line numbers."""
    base = db_s3_server
    col_name = f"col-dupid-{uuid.uuid4()}"

    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    payload = (
        json.dumps({"id": "s1", "values": [1.0, 2.0, 3.0]}) + "\n" +
        json.dumps({"id": "s2", "values": [4.0, 5.0, 6.0]}) + "\n" +
        json.dumps({"id": "s1", "values": [7.0, 8.0, 9.0]}) + "\n"
    )
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=payload,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=15,
    )
    assert r.status_code == 400, f"Expected 400 for duplicate id, got: {r.status_code} {r.text}"
    msg = r.json()["error"].get("message", "")
    assert "duplicate series id 's1'" in msg, f"Expected duplicate-id message: {msg}"
    assert "1" in msg and "3" in msg, f"Expected both line numbers (1, 3) in error: {msg}"


# ─────────────────────────────────────────────────────────────────────────────
# New T8 gap tests
# ─────────────────────────────────────────────────────────────────────────────

def test_collection_cascade_delete(db_s3_server):
    """Full cascade-delete loop: create → upload dataset → confirm 1 dataset →
    DELETE collection (204) → GET datasets for that id → 404 (proves ON DELETE CASCADE)."""
    base = db_s3_server
    col_name = f"col-cascade-{uuid.uuid4()}"

    # Create collection
    r = requests.post(f"{base}/v1/collections", json={"name": col_name}, timeout=15)
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    # Upload a minimal 1-series dataset
    payload = json.dumps({"id": "s1", "values": [1.0, 2.0, 3.0, 4.0, 5.0]}) + "\n"
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=payload,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=30,
    )
    assert r.status_code == 200, f"Dataset upload failed: {r.status_code} {r.text}"
    dataset_id = r.json()["dataset_id"]

    # GET datasets — confirm exactly 1 dataset exists
    r = requests.get(f"{base}/v1/collections/{col_id}/datasets", timeout=15)
    assert r.status_code == 200, f"GET datasets before delete failed: {r.status_code} {r.text}"
    listing = r.json()
    assert isinstance(listing, list), f"Expected list: {listing}"
    ds_ids = [d.get("id") for d in listing]
    assert dataset_id in ds_ids, f"Dataset {dataset_id} missing before cascade delete: {ds_ids}"

    # DELETE the collection — should return 204
    r = requests.delete(f"{base}/v1/collections/{col_id}", timeout=15)
    assert r.status_code == 204, f"DELETE collection failed: {r.status_code} {r.text}"

    # GET datasets for the (now deleted) collection — must return 404
    r = requests.get(f"{base}/v1/collections/{col_id}/datasets", timeout=15)
    assert r.status_code == 404, (
        f"Expected 404 after collection cascade-delete, got: {r.status_code} {r.text}"
    )


def test_forecast_via_collection_base_fallback(db_server):
    """T5 regression guard: the shared chronos_model_pool is wired to the DB so that
    /v1/forecast {collection:<id>} can verify the collection exists and fall back to
    the base model (no trained model yet).  Must return 200 with 'forecasts' key.

    If the pool is not wired (nullptr) or the DB is not forwarded to the pool this
    will fail with 503 or 404 respectively.
    """
    base = db_server

    # Create a collection so pool.acquire() can verify it exists in the DB.
    r = requests.post(
        f"{base}/v1/collections",
        json={"name": f"t5-pool-{uuid.uuid4()}"},
        timeout=15,
    )
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    # Forecast via that collection_id — must succeed (base fallback, no trained model).
    r = requests.post(
        f"{base}/v1/forecast",
        json={
            "collection": col_id,
            "horizon": 2,
            "series": [{"id": "t", "role": "target", "values": [1.0, 2.0, 3.0, 4.0, 5.0]}],
        },
        timeout=30,
    )
    assert r.status_code == 200, (
        f"Expected 200 for forecast via empty collection (base fallback), "
        f"got: {r.status_code} {r.text}"
    )
    body = r.json()
    assert "forecasts" in body, f"Missing 'forecasts' key in response: {body}"
    assert body["forecasts"][0]["id"] == "t", f"Wrong series id in response: {body}"


def test_forecast_served_model_base_fallback(db_server):
    """Gate-fix R1: served_model field is present in /v1/forecast responses.

    When a collection has no trained model the base fallback is used and
    served_model must equal 'base'.  The collection id must NOT appear in
    served_model (it would if the old code used model_id instead of
    collection_id, but that path doesn't apply when falling back to base).
    """
    base = db_server

    # Create a collection (no trained model → base fallback)
    r = requests.post(
        f"{base}/v1/collections",
        json={"name": f"t5-served-model-{uuid.uuid4()}"},
        timeout=15,
    )
    assert r.status_code == 200, f"Collection create failed: {r.status_code} {r.text}"
    col_id = r.json()["collection_id"]

    # 1. Forecast via collection (base fallback) — served_model must be "base"
    r = requests.post(
        f"{base}/v1/forecast",
        json={
            "collection": col_id,
            "horizon": 2,
            "series": [{"id": "t", "role": "target", "values": [1.0, 2.0, 3.0, 4.0, 5.0]}],
        },
        timeout=30,
    )
    assert r.status_code == 200, f"Expected 200 (base fallback), got {r.status_code}: {r.text}"
    body = r.json()
    assert "served_model" in body, f"Missing 'served_model' in response: {body}"
    assert body["served_model"] == "base", (
        f"Expected served_model='base' for collection with no trained model, "
        f"got: {body['served_model']!r}"
    )

    # 2. Forecast without collection — served_model must be "base"
    r = requests.post(
        f"{base}/v1/forecast",
        json={
            "horizon": 2,
            "series": [{"id": "t", "role": "target", "values": [1.0, 2.0, 3.0, 4.0, 5.0]}],
        },
        timeout=30,
    )
    assert r.status_code == 200, f"Expected 200 (no-collection base path), got {r.status_code}: {r.text}"
    body = r.json()
    assert "served_model" in body, f"Missing 'served_model' in no-collection response: {body}"
    assert body["served_model"] == "base", (
        f"Expected served_model='base' for no-collection forecast, got: {body['served_model']!r}"
    )


def test_collections_require_db(no_db_server):
    """T6 reviewer gap: server without --db-connection must 503 on collection/routed-forecast
    endpoints but still serve plain /v1/forecast (no collection field) with 200."""
    base = no_db_server

    _SERIES = [{"id": "t", "role": "target", "values": [1.0, 2.0, 3.0, 4.0, 5.0]}]
    _HORIZON = 3

    # POST /v1/collections → 503 (DB not configured)
    r = requests.post(f"{base}/v1/collections", json={"name": "x"}, timeout=15)
    assert r.status_code == 503, (
        f"Expected 503 for collections without DB, got: {r.status_code} {r.text}"
    )

    # POST /v1/forecast {collection: "anything"} → 503 (collection routing requires DB)
    r = requests.post(
        f"{base}/v1/forecast",
        json={"collection": "col_anything", "horizon": _HORIZON, "series": _SERIES},
        timeout=30,
    )
    assert r.status_code == 503, (
        f"Expected 503 for routed forecast without DB, got: {r.status_code} {r.text}"
    )

    # POST /v1/forecast with NO collection field → 200 (base forecast unaffected)
    r = requests.post(
        f"{base}/v1/forecast",
        json={"horizon": _HORIZON, "series": _SERIES},
        timeout=30,
    )
    assert r.status_code == 200, (
        f"Expected 200 for base forecast without DB, got: {r.status_code} {r.text}"
    )
    body = r.json()
    assert "forecasts" in body, f"Missing 'forecasts' in no-DB base-path response: {body}"
