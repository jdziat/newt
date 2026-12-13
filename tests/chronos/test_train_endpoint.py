"""
Phase-3 Task 7: Chronos-2 collections train endpoint + async worker.

Two layers of coverage:

  1. Shape tests (fast, fire before any real work):
       - POST /v1/collections/<unknown>/train           → 404
       - POST /v1/collections/<real>/train (valid body)  → 202 {job_kind:"chronos", status:"queued"}
       - a second POST /train while the first runs        → 409 (is_training claimed)

  2. One real end-to-end train→register→serve cycle:
       create collection → upload a tiny multi-series JSONL dataset →
       POST /train (small epochs/context/horizon so it finishes fast on CPU) →
       poll GET /jobs/:jid until "completed" →
       POST /v1/forecast {collection} returns 200 with served_model == "collection:<id>".

Requires:
  - build-cpu/bin/llama-server built with --db-connection + S3 support
  - PostgreSQL at CHRONOS_TEST_DB_URI  (podman: 127.0.0.1:5433)
  - MinIO/S3 at LLAMA_S3_ENDPOINT (podman: 127.0.0.1:9000, bucket llm-models)
  - tests/chronos/fixtures/chronos-2.gguf

Source scratchpad/chronos-test-env.sh before running.  The module skips cleanly
if the binary, GGUF, DB, or S3 is unavailable.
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


def _make_collection(base: str, name_prefix: str) -> str:
    r = requests.post(f"{base}/v1/collections",
                      json={"name": f"{name_prefix}-{uuid.uuid4()}"}, timeout=15)
    assert r.status_code == 200, f"collection create failed: {r.status_code} {r.text}"
    return r.json()["collection_id"]


def _upload_dataset(base: str, col_id: str, jsonl: str) -> str:
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=jsonl,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=30,
    )
    assert r.status_code == 200, f"dataset upload failed: {r.status_code} {r.text}"
    return r.json()["dataset_id"]


def _tiny_multiseries_jsonl(n_series: int = 3, length: int = 56) -> str:
    """A few short numeric series (no nulls) long enough for a couple of
    (context=32, horizon=8) windows each."""
    import math
    lines = []
    for s in range(n_series):
        vals = [round(10.0 + 5.0 * math.sin(0.3 * i + s) + 0.1 * i, 4) for i in range(length)]
        lines.append(json.dumps({"id": f"series_{s}", "values": vals}))
    return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# 1. Shape tests: 404 / 202 / 409
# ─────────────────────────────────────────────────────────────────────────────

def test_train_unknown_collection_404(db_s3_server):
    base = db_s3_server
    fake = "col_doesnotexist_" + uuid.uuid4().hex
    r = requests.post(f"{base}/v1/collections/{fake}/train", json={}, timeout=15)
    assert r.status_code == 404, f"Expected 404 for unknown collection, got {r.status_code}: {r.text}"
    assert "error" in r.json(), f"Expected error field: {r.json()}"


def test_train_202_then_409(db_s3_server):
    base = db_s3_server
    col_id = _make_collection(base, "col-train-shape")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())

    # First train — modest epochs so is_training stays claimed while we fire the 2nd.
    body = {"context_length": 32, "horizon": 8, "epochs": 20}
    r1 = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r1.status_code == 202, f"Expected 202, got {r1.status_code}: {r1.text}"
    j1 = r1.json()
    assert j1.get("job_kind") == "chronos", f"job_kind not chronos: {j1}"
    assert j1.get("status") == "queued", f"status not queued: {j1}"
    assert j1.get("object") == "chronos.training.job", f"object wrong: {j1}"
    assert "job_id" in j1 and j1["job_id"], f"missing job_id: {j1}"
    assert j1.get("collection_id") == col_id, f"collection_id mismatch: {j1}"
    job_id = j1["job_id"]

    # Second train while the first is running → 409 busy.
    r2 = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r2.status_code == 409, f"Expected 409 while training busy, got {r2.status_code}: {r2.text}"
    assert "error" in r2.json(), f"Expected error field: {r2.json()}"

    # Clean up: cancel the first job so the slot frees promptly.
    requests.post(f"{base}/v1/collections/{col_id}/jobs/{job_id}/cancel", timeout=15)
    # Wait for the slot to free (job reaches a terminal state).
    deadline = time.time() + 120
    while time.time() < deadline:
        r = requests.get(f"{base}/v1/collections/{col_id}/jobs/{job_id}", timeout=15)
        if r.status_code == 200 and r.json().get("status") in ("cancelled", "completed", "failed"):
            break
        time.sleep(0.5)


def _cancel_and_wait(base: str, col_id: str, job_id: str, timeout: float = 120.0) -> None:
    """Cancel a running job and wait until it reaches a terminal state so the
    single global training slot frees before the next test."""
    requests.post(f"{base}/v1/collections/{col_id}/jobs/{job_id}/cancel", timeout=15)
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = requests.get(f"{base}/v1/collections/{col_id}/jobs/{job_id}", timeout=15)
        if r.status_code == 200 and r.json().get("status") in ("cancelled", "completed", "failed"):
            return
        time.sleep(0.5)


def _series_jsonl(lengths: list[int]) -> str:
    """One series per requested length (numeric, no nulls)."""
    import math
    lines = []
    for s, length in enumerate(lengths):
        vals = [round(10.0 + 5.0 * math.sin(0.3 * i + s) + 0.1 * i, 4) for i in range(length)]
        lines.append(json.dumps({"id": f"series_{s}", "values": vals}))
    return "\n".join(lines) + "\n"


# ─────────────────────────────────────────────────────────────────────────────
# 1b. Task 2 gate-fix: pre-spawn validation + hyperparameter honesty
# ─────────────────────────────────────────────────────────────────────────────

def test_train_batch_param_rejected(db_s3_server):
    """'batch' is reserved → 400 mentioning "reserved", no job spawned."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-batch")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())
    body = {"context_length": 32, "horizon": 8, "epochs": 2, "batch": 8}
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 400, f"Expected 400 for reserved 'batch', got {r.status_code}: {r.text}"
    assert "reserved" in r.text, f"Expected 'reserved' in error: {r.text}"


def test_train_default_epochs_is_10(db_s3_server):
    """Omitting 'epochs' → server default 10 (not the core/CLI default 100)."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-epochs")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())
    body = {"context_length": 32, "horizon": 8}   # no "epochs"
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 202, f"Expected 202, got {r.status_code}: {r.text}"
    job_id = r.json()["job_id"]
    try:
        r = requests.get(f"{base}/v1/collections/{col_id}/jobs/{job_id}", timeout=15)
        assert r.status_code == 200, f"job status failed: {r.status_code} {r.text}"
        total = r.json().get("progress", {}).get("total_epochs")
        assert total == 10, f"Expected default total_epochs == 10, got {total}: {r.json()}"
    finally:
        _cancel_and_wait(base, col_id, job_id)


def test_train_unequal_series_lengths_400(db_s3_server):
    """Series of length 40 and 60 in the same dataset → pre-spawn 400 naming dataset id + lengths."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-uneq")
    ds_id = _upload_dataset(base, col_id, _series_jsonl([40, 60]))
    body = {"context_length": 16, "horizon": 8, "epochs": 2}
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 400, \
        f"Expected pre-spawn 400 for unequal lengths, got {r.status_code}: {r.text}"
    assert "40" in r.text and "60" in r.text, f"Expected both lengths in error: {r.text}"
    assert "unequal" in r.text, f"Expected 'unequal' in error: {r.text}"
    assert ds_id in r.text, f"Expected dataset id {ds_id!r} in error: {r.text}"


def test_train_no_datasets_400(db_s3_server):
    """Empty collection (no datasets uploaded) → pre-spawn 400 mentioning upload path."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-empty")
    body = {"context_length": 32, "horizon": 8, "epochs": 2}
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 400, \
        f"Expected 400 for empty collection, got {r.status_code}: {r.text}"
    assert "no datasets" in r.text, f"Expected 'no datasets' in error: {r.text}"
    assert col_id in r.text, f"Expected collection id in upload hint: {r.text}"


def test_train_series_too_short_400(db_s3_server):
    """length 30 < context_length 64 + horizon 16 → pre-spawn 400 naming numbers."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-short")
    _upload_dataset(base, col_id, _series_jsonl([30, 30]))
    body = {"context_length": 64, "horizon": 16, "epochs": 2}
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 400, \
        f"Expected pre-spawn 400 for too-short series, got {r.status_code}: {r.text}"
    for token in ("64", "16", "30"):
        assert token in r.text, f"Expected '{token}' in error: {r.text}"


def test_train_holdout_fraction_validation_and_accept(db_s3_server):
    """holdout_fraction outside [0, 0.5] → 400; 0.0, 0.25, and 0.5 → 202."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-holdout")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl(n_series=3, length=56))

    for bad in (0.75, -0.1, "half"):
        body = {"context_length": 32, "horizon": 8, "epochs": 1, "holdout_fraction": bad}
        r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
        assert r.status_code == 400, \
            f"Expected 400 for holdout_fraction={bad!r}, got {r.status_code}: {r.text}"
        assert "holdout_fraction" in r.text, f"Expected field name in error: {r.text}"

    # Boundary values 0.0 and 0.5 must be accepted (inclusive bounds).
    for boundary in (0.0, 0.5):
        body = {"context_length": 32, "horizon": 8, "epochs": 1, "holdout_fraction": boundary}
        r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
        assert r.status_code in (202, 409), \
            f"Expected 202/409 for holdout_fraction={boundary}, got {r.status_code}: {r.text}"
        if r.status_code == 202:
            _cancel_and_wait(base, col_id, r.json()["job_id"])

    body = {"context_length": 32, "horizon": 8, "epochs": 1, "seed": 7,
            "holdout_fraction": 0.25}
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 202, f"Expected 202 for holdout_fraction=0.25, got {r.status_code}: {r.text}"
    job_id = r.json()["job_id"]

    deadline = time.time() + 300
    status, last = None, {}
    while time.time() < deadline:
        r = requests.get(f"{base}/v1/collections/{col_id}/jobs/{job_id}", timeout=15)
        assert r.status_code == 200, f"job status failed: {r.status_code} {r.text}"
        last = r.json()
        status = last.get("status")
        if status in ("completed", "failed", "cancelled"):
            break
        time.sleep(1.0)
    assert status == "completed", \
        f"training with holdout_fraction=0.25 did not complete: status={status} job={last}"


# ─────────────────────────────────────────────────────────────────────────────
# 1c. Task 3 gate-fix: worker-side data validation (deep layer, post-S3-parse)
# ─────────────────────────────────────────────────────────────────────────────

def _wait_terminal(base: str, col_id: str, job_id: str, timeout: float = 300.0) -> dict:
    """Poll the job until it reaches a terminal state; return the final job JSON."""
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        r = requests.get(f"{base}/v1/collections/{col_id}/jobs/{job_id}", timeout=15)
        assert r.status_code == 200, f"job status failed: {r.status_code} {r.text}"
        last = r.json()
        if last.get("status") in ("completed", "failed", "cancelled"):
            return last
        time.sleep(0.5)
    raise TimeoutError(f"job {job_id} not terminal within {timeout}s: {last}")


def _post_train_202(base: str, col_id: str, body: dict, timeout: float = 30.0):
    """POST /train, retrying briefly on 409: a just-finished job reaches its
    terminal status a moment before the worker's RAII guard releases the global
    is_training slot, so an immediate follow-up train can transiently 409."""
    deadline = time.time() + timeout
    while True:
        r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
        if r.status_code != 409 or time.time() >= deadline:
            assert r.status_code == 202, f"Expected 202, got {r.status_code}: {r.text}"
            return r
        time.sleep(0.5)


def _null_target_jsonl(n_series: int = 3, length: int = 56) -> str:
    """Series with ~10% null target values (every 10th point is null)."""
    import math
    lines = []
    for s in range(n_series):
        vals = [
            None if i % 10 == 5 else
            round(10.0 + 5.0 * math.sin(0.3 * i + s) + 0.1 * i, 4)
            for i in range(length)
        ]
        lines.append(json.dumps({"id": f"series_{s}", "values": vals}))
    return "\n".join(lines) + "\n"


def test_train_null_targets_completes(db_s3_server):
    """Null target values are NaN-masked by the trainer — a dataset with ~10%
    nulls must train to completion, not fail with 'context contains null'."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-nulls")
    _upload_dataset(base, col_id, _null_target_jsonl())

    body = {"context_length": 32, "horizon": 8, "epochs": 1, "seed": 7}
    r = _post_train_202(base, col_id, body)
    last = _wait_terminal(base, col_id, r.json()["job_id"])
    assert last.get("status") == "completed", \
        f"training with null targets did not complete: {last}"


def test_train_duplicate_id_across_datasets_fails_friendly(db_s3_server):
    """The same series id in two selected datasets must fail the job with a
    message naming the id and both datasets — never 'engine returned 1'."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-dupid")
    jsonl = _tiny_multiseries_jsonl(n_series=2, length=56)
    ds_a = _upload_dataset(base, col_id, jsonl)
    ds_b = _upload_dataset(base, col_id, jsonl)   # same ids again

    body = {"context_length": 32, "horizon": 8, "epochs": 1}
    r = _post_train_202(base, col_id, body)
    last = _wait_terminal(base, col_id, r.json()["job_id"])
    assert last.get("status") == "failed", f"expected failed job: {last}"
    err = last.get("error") or ""
    assert "engine returned" not in err, f"opaque engine error leaked: {err}"
    assert "duplicate series id 'series_0'" in err, f"expected id in error: {err}"
    assert ds_a in err and ds_b in err, f"expected both dataset ids in error: {err}"
    assert "dataset_ids" in err, f"expected remedy mentioning 'dataset_ids': {err}"


def test_train_covariate_length_mismatch_capped_message(db_s3_server):
    """Covariates shorter than the target slip past the pre-spawn stats check
    (stats only cover targets) → the worker must fail with a friendly message
    listing the reference series + at most 5 offenders + '… and N more'."""
    base = db_s3_server
    col_id = _make_collection(base, "col-train-covlen")
    import math
    tgt = [round(10.0 + 5.0 * math.sin(0.3 * i), 4) for i in range(56)]
    covs = [{"id": f"cov{k}", "role": "past_covariate",
             "values": [float(i) for i in range(40)]} for k in range(1, 8)]
    jsonl = json.dumps({"id": "series_0", "values": tgt, "covariates": covs}) + "\n"
    _upload_dataset(base, col_id, jsonl)

    body = {"context_length": 32, "horizon": 8, "epochs": 1}
    r = _post_train_202(base, col_id, body)
    last = _wait_terminal(base, col_id, r.json()["job_id"])
    assert last.get("status") == "failed", f"expected failed job: {last}"
    err = last.get("error") or ""
    assert "engine returned" not in err, f"opaque engine error leaked: {err}"
    assert "series_0:56" in err, f"expected reference series id:len in error: {err}"
    for k in range(1, 6):
        assert f"cov{k}:40" in err, f"expected offender cov{k}:40 in error: {err}"
    assert "and 2 more" in err, f"expected '… and 2 more' cap in error: {err}"
    assert "cov6:40" not in err and "cov7:40" not in err, \
        f"enumeration not capped at 5 offenders: {err}"


# ─────────────────────────────────────────────────────────────────────────────
# 2. One real end-to-end train → register → serve cycle
# ─────────────────────────────────────────────────────────────────────────────

def test_train_e2e_completes_and_serves(db_s3_server):
    base = db_s3_server
    col_id = _make_collection(base, "col-train-e2e")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl(n_series=3, length=56))

    # Small run so it finishes fast on CPU.
    body = {"context_length": 32, "horizon": 8, "epochs": 2, "seed": 7}
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 202, f"Expected 202, got {r.status_code}: {r.text}"
    j = r.json()
    assert j["job_kind"] == "chronos"
    job_id = j["job_id"]

    # Poll until completed (or fail loudly on a failed/cancelled terminal state).
    deadline = time.time() + 300
    status = None
    last = {}
    while time.time() < deadline:
        r = requests.get(f"{base}/v1/collections/{col_id}/jobs/{job_id}", timeout=15)
        assert r.status_code == 200, f"job status failed: {r.status_code} {r.text}"
        last = r.json()
        status = last.get("status")
        if status in ("completed", "failed", "cancelled"):
            break
        time.sleep(1.0)

    assert status == "completed", f"training did not complete: status={status} job={last}"
    assert last.get("model_id"), f"completed job missing model_id: {last}"
    assert isinstance(last.get("s3_uri"), str) and last["s3_uri"].startswith("s3://"), \
        f"completed job missing s3_uri: {last}"
    model_id = last["model_id"]

    # Now a forecast routed through the collection must be served by the trained model.
    series = [{"id": "t", "role": "target", "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}]
    r = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_id, "horizon": 4, "series": series},
        timeout=60,
    )
    assert r.status_code == 200, f"forecast failed: {r.status_code} {r.text}"
    fbody = r.json()
    assert "forecasts" in fbody, f"missing forecasts: {fbody}"
    served = fbody.get("served_model", "")
    # Gate-fix R1: served_model now carries the COLLECTION id (not the model row id).
    # The model row id remains accessible via GET /v1/collections/{id}/jobs/{job_id}.
    assert served == f"collection:{col_id}", \
        f"expected served_model=collection:{col_id}, got {served!r} (body keys: {list(fbody)})"
