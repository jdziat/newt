"""
Task 8: Hyperparameter caps, context-NaN rejection at upload, DELETE cleanup,
and served_model readiness signal.

Coverage:
  1. POST /train with out-of-range hyperparameters → 400 with a field-named error
  2. POST .../datasets with NaN/Inf in values → 400
  3. DELETE /v1/collections/:id → 204 + S3 prefix purged (via boto3)
  4. /v1/forecast base fallback → served_model:"base"
     /v1/forecast via empty collection → served_model:"base"

Requires:
  - build-cpu/bin/llama-server (--db-connection + S3 support)
  - PostgreSQL at CHRONOS_TEST_DB_URI  (podman: 127.0.0.1:5433)
  - MinIO/S3 at LLAMA_S3_ENDPOINT (podman: 127.0.0.1:9000, bucket llm-models)
  - tests/chronos/fixtures/chronos-2.gguf
  - boto3 (for S3 cleanup verification; test 3 is skipped without it)

Source scratchpad/chronos-test-env.sh before running.
"""

from __future__ import annotations

import json
import math
import os
import pathlib
import socket
import subprocess
import time
import uuid

import pytest
import requests

try:
    import boto3
    from botocore.config import Config as BotocoreConfig
    _HAS_BOTO3 = True
except ImportError:
    _HAS_BOTO3 = False

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN  = _ROOT / "build-cpu" / "bin" / "llama-server"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"

_DEFAULT_DB_URI = "postgresql://postgres:test@127.0.0.1:5433/chronos_test"
_DB_URI = os.environ.get("CHRONOS_TEST_DB_URI", _DEFAULT_DB_URI)

_S3_ENDPOINT   = os.environ.get("LLAMA_S3_ENDPOINT",   "http://127.0.0.1:9000")
_S3_REGION     = os.environ.get("LLAMA_S3_REGION",     "us-east-1")
_S3_BUCKET     = os.environ.get("LLAMA_S3_BUCKET",     "llm-models")
_S3_ACCESS_KEY = os.environ.get("LLAMA_S3_ACCESS_KEY", "minioadmin")
_S3_SECRET_KEY = os.environ.get("LLAMA_S3_SECRET_KEY", "minioadmin")
_S3_KEY_PREFIX = os.environ.get("LLAMA_S3_KEY_PREFIX", "")


# ─────────────────────────────────────────────────────────────────────────────
# Skip guards
# ─────────────────────────────────────────────────────────────────────────────

def _skip_if_absent_with_s3() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"server binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF absent: {_GGUF}")
    if not _DB_URI:
        reasons.append("CHRONOS_TEST_DB_URI not set")
    if reasons:
        pytest.skip("; ".join(reasons))
    if not _S3_ENDPOINT:
        pytest.skip("LLAMA_S3_ENDPOINT not set")
    try:
        from urllib.parse import urlparse
        parsed = urlparse(_S3_ENDPOINT)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        sock = socket.create_connection((host, port), timeout=2)
        sock.close()
    except OSError:
        pytest.skip(f"S3/minio not reachable at {_S3_ENDPOINT}")


# ─────────────────────────────────────────────────────────────────────────────
# Server fixture
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_collection(base: str, name_prefix: str) -> str:
    r = requests.post(f"{base}/v1/collections",
                      json={"name": f"{name_prefix}-{uuid.uuid4()}"}, timeout=15)
    assert r.status_code == 200, f"collection create failed: {r.status_code} {r.text}"
    return r.json()["collection_id"]


def _upload_dataset(base: str, col_id: str, jsonl: str) -> requests.Response:
    return requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=jsonl,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=30,
    )


def _tiny_jsonl(n_series: int = 3, length: int = 56) -> str:
    lines = []
    for s in range(n_series):
        vals = [round(10.0 + 5.0 * math.sin(0.3 * i + s) + 0.1 * i, 4) for i in range(length)]
        lines.append(json.dumps({"id": f"series_{s}", "values": vals}))
    return "\n".join(lines) + "\n"


def _upload_tiny(base: str, col_id: str) -> str:
    """Upload a small valid dataset; assert 200 and return dataset_id."""
    r = _upload_dataset(base, col_id, _tiny_jsonl())
    assert r.status_code == 200, f"dataset upload failed: {r.status_code} {r.text}"
    return r.json()["dataset_id"]


def _s3_list_prefix(prefix: str) -> list:
    """List all S3 object keys under a prefix using boto3."""
    if not _HAS_BOTO3:
        return []
    s3 = boto3.client(
        "s3",
        endpoint_url=_S3_ENDPOINT,
        region_name=_S3_REGION,
        aws_access_key_id=_S3_ACCESS_KEY,
        aws_secret_access_key=_S3_SECRET_KEY,
        config=BotocoreConfig(signature_version="s3v4"),
    )
    paginator = s3.get_paginator("list_objects_v2")
    keys = []
    full_prefix = (_S3_KEY_PREFIX.rstrip("/") + "/" + prefix.lstrip("/")) if _S3_KEY_PREFIX else prefix
    for page in paginator.paginate(Bucket=_S3_BUCKET, Prefix=full_prefix):
        for obj in page.get("Contents", []):
            keys.append(obj["Key"])
    return keys


# ─────────────────────────────────────────────────────────────────────────────
# 1. Hyperparameter bounds → 400
# ─────────────────────────────────────────────────────────────────────────────

def test_train_epochs_zero_400(db_s3_server):
    """epochs=0 must be rejected with 400; error message must mention 'epochs'."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-epochs-lo")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"epochs": 0}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for epochs=0, got {r.status_code}: {r.text}"
    err = r.json().get("error", {})
    assert err, f"Expected error object: {r.json()}"
    msg = err.get("message", "").lower()
    assert "epoch" in msg, f"Error message does not mention 'epoch': {err['message']!r}"


def test_train_epochs_over_limit_400(db_s3_server):
    """epochs=9999 (>1000 cap) must be rejected with 400."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-epochs-hi")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"epochs": 9999}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for epochs=9999, got {r.status_code}: {r.text}"
    assert "error" in r.json()


def test_train_lr_zero_400(db_s3_server):
    """lr=0 must be rejected with 400 (must be strictly > 0); error must mention 'lr'."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-lr-lo")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"lr": 0}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for lr=0, got {r.status_code}: {r.text}"
    err = r.json().get("error", {})
    assert err, f"Expected error object: {r.json()}"
    msg = err.get("message", "").lower()
    assert "lr" in msg, f"Error message does not mention 'lr': {err['message']!r}"


def test_train_lr_over_limit_400(db_s3_server):
    """lr=2.0 (> 1.0 cap) must be rejected with 400."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-lr-hi")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"lr": 2.0}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for lr=2.0, got {r.status_code}: {r.text}"
    assert "error" in r.json()


def test_train_context_length_over_limit_400(db_s3_server):
    """context_length=99999 (>8192 cap) must be rejected with 400."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-ctx")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"context_length": 99999}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for context_length=99999, got {r.status_code}: {r.text}"
    err = r.json().get("error", {})
    assert err
    msg = err.get("message", "").lower()
    assert "context" in msg, f"Error message does not mention 'context': {err['message']!r}"


def test_train_batch_over_limit_400(db_s3_server):
    """'batch' is reserved (Task 2 gate-fix): any value must be rejected with 400."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-batch")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"batch": 128}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for batch=128, got {r.status_code}: {r.text}"
    assert "error" in r.json()


def test_train_weight_decay_over_limit_400(db_s3_server):
    """weight_decay=5.0 (> 1.0 cap) must be rejected with 400."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-wd")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"weight_decay": 5.0}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for weight_decay=5.0, got {r.status_code}: {r.text}"
    assert "error" in r.json()


def test_train_max_grad_norm_over_limit_400(db_s3_server):
    """max_grad_norm=5000 (> 1000 cap) must be rejected with 400."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-mgn")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"max_grad_norm": 5000.0}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for max_grad_norm=5000.0, got {r.status_code}: {r.text}"
    assert "error" in r.json()


def test_train_eps_zero_400(db_s3_server):
    """eps=0 must be rejected with 400 (must be strictly > 0)."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-eps-lo")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"eps": 0}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for eps=0, got {r.status_code}: {r.text}"
    assert "error" in r.json()


def test_train_eps_over_limit_400(db_s3_server):
    """eps=5.0 (> 1.0 cap) must be rejected with 400."""
    base = db_s3_server
    col_id = _make_collection(base, "col-caps-eps-hi")
    _upload_tiny(base, col_id)
    r = requests.post(f"{base}/v1/collections/{col_id}/train",
                      json={"eps": 5.0}, timeout=15)
    assert r.status_code == 400, f"Expected 400 for eps=5.0, got {r.status_code}: {r.text}"
    assert "error" in r.json()


# ─────────────────────────────────────────────────────────────────────────────
# 2. Context-NaN / non-finite rejection at dataset upload
# ─────────────────────────────────────────────────────────────────────────────

def test_dataset_upload_nan_literal_400(db_s3_server):
    """JSONL with JavaScript NaN literal in values → 400 (invalid JSON or finite check)."""
    base = db_s3_server
    col_id = _make_collection(base, "col-nan-upload")
    # NaN is not valid JSON per RFC 8259; server must reject with 400
    nan_jsonl = '{"id": "s0", "values": [1.0, 2.0, NaN, 4.0]}\n'
    r = _upload_dataset(base, col_id, nan_jsonl)
    assert r.status_code == 400, f"Expected 400 for NaN in values, got {r.status_code}: {r.text}"


def test_dataset_upload_infinity_literal_400(db_s3_server):
    """JSONL with Infinity literal in values → 400."""
    base = db_s3_server
    col_id = _make_collection(base, "col-inf-upload")
    inf_jsonl = '{"id": "s0", "values": [1.0, 2.0, Infinity, 4.0]}\n'
    r = _upload_dataset(base, col_id, inf_jsonl)
    assert r.status_code == 400, f"Expected 400 for Infinity in values, got {r.status_code}: {r.text}"


def test_dataset_upload_valid_data_200(db_s3_server):
    """Sanity: a valid JSONL dataset uploads with 200."""
    base = db_s3_server
    col_id = _make_collection(base, "col-valid-upload")
    r = _upload_dataset(base, col_id, _tiny_jsonl())
    assert r.status_code == 200, f"Expected 200 for valid dataset, got {r.status_code}: {r.text}"
    assert "dataset_id" in r.json()


# ─────────────────────────────────────────────────────────────────────────────
# 3. DELETE /v1/collections/:id → 204 + S3 prefix purged
# ─────────────────────────────────────────────────────────────────────────────

def test_delete_collection_204(db_s3_server):
    """DELETE a collection returns 204."""
    base = db_s3_server
    col_id = _make_collection(base, "col-delete-basic")
    r = requests.delete(f"{base}/v1/collections/{col_id}", timeout=15)
    assert r.status_code == 204, f"Expected 204, got {r.status_code}: {r.text}"


def test_delete_collection_purges_s3(db_s3_server):
    """DELETE a collection with a dataset → 204 and S3 objects under the prefix are gone."""
    if not _HAS_BOTO3:
        pytest.skip("boto3 not installed; cannot verify S3 cleanup via direct boto3 listing")

    base = db_s3_server
    col_id = _make_collection(base, "col-delete-s3")
    _upload_tiny(base, col_id)

    # Confirm the dataset landed in S3 before deletion.
    prefix = f"chronos/collections/{col_id}/"
    keys_before = _s3_list_prefix(prefix)
    assert keys_before, (
        f"Expected S3 objects under {prefix!r} after upload, found none "
        f"(upload may have failed or S3 prefix mismatch)"
    )

    # Delete the collection.
    r = requests.delete(f"{base}/v1/collections/{col_id}", timeout=30)
    assert r.status_code == 204, f"Expected 204, got {r.status_code}: {r.text}"

    # Give the server a brief moment (the delete is synchronous in the handler).
    time.sleep(0.5)

    # Verify S3 prefix is empty.
    keys_after = _s3_list_prefix(prefix)
    assert not keys_after, (
        f"Expected S3 prefix {prefix!r} to be empty after DELETE, "
        f"but found: {keys_after}"
    )


def test_delete_collection_unknown_404(db_s3_server):
    """DELETE an unknown collection returns 404."""
    base = db_s3_server
    fake = "col_nonexistent_" + uuid.uuid4().hex
    r = requests.delete(f"{base}/v1/collections/{fake}", timeout=15)
    assert r.status_code == 404, f"Expected 404 for unknown collection, got {r.status_code}: {r.text}"


# ─────────────────────────────────────────────────────────────────────────────
# 4. served_model in /v1/forecast response
# ─────────────────────────────────────────────────────────────────────────────

_TINY_SERIES = [{"id": "t", "role": "target",
                 "values": [float(i) for i in range(1, 17)]}]


def test_forecast_no_collection_served_model_base(db_s3_server):
    """Forecast with no collection field → served_model must be 'base'."""
    base = db_s3_server
    r = requests.post(f"{base}/v1/forecast",
                      json={"horizon": 4, "series": _TINY_SERIES}, timeout=60)
    assert r.status_code == 200, f"forecast failed: {r.status_code} {r.text}"
    body = r.json()
    assert "forecasts" in body, f"missing 'forecasts' key: {body}"
    served = body.get("served_model", "MISSING")
    assert served == "base", (
        f"expected served_model='base' for no-collection forecast, got {served!r} "
        f"(response keys: {list(body)})"
    )


def test_forecast_empty_collection_fallback_base(db_s3_server):
    """Forecast via a collection with no trained model must fall back to served_model='base'."""
    base = db_s3_server
    col_id = _make_collection(base, "col-served-base-fallback")
    r = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_id, "horizon": 4, "series": _TINY_SERIES},
        timeout=60,
    )
    assert r.status_code == 200, (
        f"forecast via empty collection failed: {r.status_code} {r.text}"
    )
    body = r.json()
    served = body.get("served_model", "MISSING")
    assert served == "base", (
        f"expected served_model='base' for untrained collection, got {served!r} "
        f"(response keys: {list(body)})"
    )
