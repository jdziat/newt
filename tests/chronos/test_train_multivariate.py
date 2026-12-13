"""
Phase-3 Tasks 1 & 2 (covariate wiring + e2e proof): multivariate + covariate
training through the HTTP worker.

Seven cases:
  1. Upload equal-length (len=40) dataset where every line has a target +
     past_covariate + future_covariate → POST /train {cross_learning:false,
     epochs:2, context_length:16, horizon:8} → poll to job "completed".
     Proves the covariate/group path runs without crash.

  2. Upload a dataset where two target lines have DIFFERENT lengths (40 vs 50) →
     POST /train → job status "failed" (or POST → 400) with a message mentioning
     equal length.

  3. Upload a dataset where a covariate's length differs from its target (target
     len=40, covariate len=50 on the same line) → job "failed"/400 with a
     length-mismatch message.

  4. Upload equal-length multi-target dataset, POST /train {cross_learning:true}
     → job "completed".

  5. Covariate influence proof (Task 2): differential — train WITH an informative
     future_covariate vs WITHOUT on the SAME target series.  Assert the two models'
     forecasts DIFFER (max|diff| > 1e-5).  This proves influence-vs-no-influence:
     the covariate training path is exercised, not silently ignored.  Channel
     correctness (loss masking, group mask) is covered by the trainer unit tests
     (test_gradcheck.py, test_pinball_loss.py).

  6. cross_learning proof (Task 2): same multi-target dataset trained with
     cross_learning=False then True.  Assert the two models' forecasts DIFFER,
     proving the group-wiring is real.

  7. Training determinism (gate-fix R1): same dataset, same seed/config, two
     independent training runs → byte-identical forecasts (max|diff|==0).
     holdout_fraction=0 is used to keep the proof crisp (no data-split
     randomness).

Requires:
  - build-cpu/bin/llama-server with --db-connection + S3
  - PostgreSQL at CHRONOS_TEST_DB_URI
  - MinIO/S3 at LLAMA_S3_ENDPOINT (bucket llm-models)
  - tests/chronos/fixtures/chronos-2.gguf

Source scratchpad/chronos-test-env.sh before running.  Skips cleanly if any
pre-requisite is absent.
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


def _make_vals(length: int, seed: int = 0) -> list:
    """Generate deterministic numeric values of given length."""
    return [round(10.0 + 5.0 * math.sin(0.3 * i + seed) + 0.1 * i, 4) for i in range(length)]


def _jsonl_with_covariates(n_series: int = 3, length: int = 40) -> str:
    """Each line: target + past_covariate + future_covariate, all same length."""
    lines = []
    for s in range(n_series):
        obj = {
            "id": f"target_{s}",
            "values": _make_vals(length, seed=s),
            "covariates": [
                {
                    "id": f"past_cov_{s}",
                    "role": "past_covariate",
                    "values": _make_vals(length, seed=s + 100),
                },
                {
                    "id": f"future_cov_{s}",
                    "role": "future_covariate",
                    "values": _make_vals(length, seed=s + 200),
                },
            ],
        }
        lines.append(json.dumps(obj))
    return "\n".join(lines) + "\n"


def _jsonl_unequal_target_lengths(length_a: int = 40, length_b: int = 50) -> str:
    """Two target lines with different lengths (no covariates)."""
    lines = [
        json.dumps({"id": "t0", "values": _make_vals(length_a, seed=0)}),
        json.dumps({"id": "t1", "values": _make_vals(length_b, seed=1)}),
    ]
    return "\n".join(lines) + "\n"


def _jsonl_unequal_covariate_length(target_length: int = 40, cov_length: int = 50) -> str:
    """One target line where covariate has a different length than the target."""
    obj = {
        "id": "t0",
        "values": _make_vals(target_length, seed=0),
        "covariates": [
            {
                "id": "cov0",
                "role": "past_covariate",
                "values": _make_vals(cov_length, seed=100),
            },
        ],
    }
    return json.dumps(obj) + "\n"


def _jsonl_multi_target(n_series: int = 3, length: int = 40) -> str:
    """Plain multi-target dataset, no covariates (for cross_learning test)."""
    lines = []
    for s in range(n_series):
        lines.append(json.dumps({"id": f"t{s}", "values": _make_vals(length, seed=s)}))
    return "\n".join(lines) + "\n"


def _poll_job(base: str, col_id: str, job_id: str, timeout: float = 300.0) -> dict:
    """Poll GET /v1/collections/:id/jobs/:jid until terminal; return final state."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = requests.get(f"{base}/v1/collections/{col_id}/jobs/{job_id}", timeout=15)
        assert r.status_code == 200, f"job status poll failed: {r.status_code} {r.text}"
        j = r.json()
        if j.get("status") in ("completed", "failed", "cancelled"):
            return j
        time.sleep(1.0)
    raise TimeoutError(f"job {job_id} did not reach terminal state within {timeout}s")


# ─────────────────────────────────────────────────────────────────────────────
# Case 1: covariates + equal lengths → completed (cross_learning=false)
# ─────────────────────────────────────────────────────────────────────────────

def test_multivariate_with_covariates_completes(db_s3_server):
    """Target + past + future covariates (all equal length) → job completed."""
    base = db_s3_server
    col_id = _make_collection(base, "col-mv-cov")
    _upload_dataset(base, col_id, _jsonl_with_covariates(n_series=3, length=40))

    body = {
        "context_length": 16,
        "horizon": 8,
        "epochs": 2,
        "seed": 42,
        "cross_learning": False,
    }
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 202, f"Expected 202, got {r.status_code}: {r.text}"
    job_id = r.json()["job_id"]

    final = _poll_job(base, col_id, job_id)
    assert final["status"] == "completed", (
        f"Expected completed but got {final['status']!r}; "
        f"error={final.get('error')!r}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Case 2: two target lines with different lengths → failed/400
# ─────────────────────────────────────────────────────────────────────────────

def test_unequal_target_lengths_fails(db_s3_server):
    """Two target series with different lengths → job failed with equal-length message."""
    base = db_s3_server
    col_id = _make_collection(base, "col-mv-unequal-tgt")
    _upload_dataset(base, col_id, _jsonl_unequal_target_lengths(40, 50))

    body = {"context_length": 16, "horizon": 8, "epochs": 2}
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)

    if r.status_code == 400:
        # Validation caught at the handler level before spawning a worker.
        # The error field is an object: {"message": ..., "type": ..., "code": ...}
        err = r.json().get("error", {})
        msg = err.get("message", "") if isinstance(err, dict) else str(err)
        assert "length" in msg.lower(), f"400 error should mention 'length': {msg!r}"
        return

    assert r.status_code == 202, f"Expected 202 or 400, got {r.status_code}: {r.text}"
    job_id = r.json()["job_id"]

    final = _poll_job(base, col_id, job_id)
    assert final["status"] == "failed", (
        f"Expected failed but got {final['status']!r}"
    )
    err = final.get("error", "")
    assert "length" in err.lower(), (
        f"failure message should mention 'length'; got: {err!r}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Case 3: covariate length != target length → failed/400
# ─────────────────────────────────────────────────────────────────────────────

def test_covariate_length_mismatch_fails(db_s3_server):
    """Covariate whose length differs from its target's → job failed with length message."""
    base = db_s3_server
    col_id = _make_collection(base, "col-mv-cov-len-mismatch")
    _upload_dataset(base, col_id, _jsonl_unequal_covariate_length(target_length=40, cov_length=50))

    body = {"context_length": 16, "horizon": 8, "epochs": 2}
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)

    if r.status_code == 400:
        msg = r.json().get("error", "")
        assert "length" in msg.lower(), f"400 error should mention 'length': {msg!r}"
        return

    assert r.status_code == 202, f"Expected 202 or 400, got {r.status_code}: {r.text}"
    job_id = r.json()["job_id"]

    final = _poll_job(base, col_id, job_id)
    assert final["status"] == "failed", (
        f"Expected failed but got {final['status']!r}"
    )
    err = final.get("error", "")
    assert "length" in err.lower(), (
        f"failure message should mention 'length'; got: {err!r}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Case 4: cross_learning=true on multi-target equal-length dataset → completed
# ─────────────────────────────────────────────────────────────────────────────

def test_cross_learning_true_completes(db_s3_server):
    """cross_learning=true groups all targets into group_id=0 → job completed."""
    base = db_s3_server
    col_id = _make_collection(base, "col-mv-xlearn")
    _upload_dataset(base, col_id, _jsonl_multi_target(n_series=3, length=40))

    body = {
        "context_length": 16,
        "horizon": 8,
        "epochs": 2,
        "seed": 7,
        "cross_learning": True,
    }
    r = requests.post(f"{base}/v1/collections/{col_id}/train", json=body, timeout=15)
    assert r.status_code == 202, f"Expected 202, got {r.status_code}: {r.text}"
    job_id = r.json()["job_id"]

    final = _poll_job(base, col_id, job_id)
    assert final["status"] == "completed", (
        f"Expected completed but got {final['status']!r}; "
        f"error={final.get('error')!r}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Case 5 (Task 2): covariate influence — proves the covariate path is real
# ─────────────────────────────────────────────────────────────────────────────

def test_covariate_influence_changes_forecast(db_s3_server):
    """Differential proof that future covariates influence training (not silently ignored).

    Two collections use the SAME target series:
      - col_A: target + informative future_covariate (strongly correlated with target)
      - col_B: target only (no covariate)

    Both trained with the same seed/epochs/context/horizon, sequentially
    (second job starts only after first completes, avoiding 409 conflict).

    The two models' forecasts on the same query MUST differ (max|diff| > 1e-5).
    This is a DIFFERENTIAL (influence-vs-no-influence) proof: if the covariate
    were silently dropped, col_A and col_B would receive identical training
    signals → identical weights → identical forecasts → max|diff|==0, and this
    test would correctly FAIL.  A non-zero diff can only arise from the covariate
    entering the training path.

    Scope: this test proves the covariate *enters* training.  Channel correctness
    (loss masking per covariate type, group-mask application, per-label gradient
    flow) is verified separately by the trainer unit tests: test_gradcheck.py
    (gradient-based covariate channel checks) and test_pinball_loss.py (loss
    decomposition + label masking).

    Design note: we assert "forecasts differ" rather than "covariate model has
    lower RMSE" because RMSE improvement is flaky at only 2 training epochs on
    CPU.  Numerical divergence is sufficient and honest.

    Why the 1e-5 threshold is a valid proof (not sampling noise): the Chronos-2
    forecast path is DETERMINISTIC — there is no Monte-Carlo sampling anywhere
    (llama-chronos.cpp forecast), and the response 'mean' is a direct copy of
    the q=0.5 quantile column.  So identical model weights + identical query ⇒
    bit-identical forecast — as asserted by test_training_determinism_byte_identical.
    """
    base = db_s3_server

    LENGTH = 40
    CONTEXT = 16
    HORIZON = 4
    SEED = 42

    # Target series: smooth sinusoidal ramp
    target_vals = _make_vals(LENGTH, seed=0)

    # Future covariate: strongly correlated (target + 2.0 + slight phase shift).
    # Full-axis length (== target length) as required by the trainer contract.
    cov_vals = [round(v + 2.0 + 0.5 * math.sin(0.15 * i), 4)
                for i, v in enumerate(target_vals)]

    # ── Collection A: target + future_covariate ──────────────────────────────
    col_a = _make_collection(base, "col-cov-influence-a")
    jsonl_a = (json.dumps({
        "id": "t0",
        "values": target_vals,
        "covariates": [{
            "id": "future_cov",
            "role": "future_covariate",
            "values": cov_vals,
        }],
    }) + "\n")
    _upload_dataset(base, col_a, jsonl_a)

    train_body = {
        "context_length": CONTEXT,
        "horizon": HORIZON,
        "epochs": 2,
        "seed": SEED,
        "cross_learning": False,
    }

    # Train A first, then B (sequential to avoid 409 "already training")
    r_a = requests.post(f"{base}/v1/collections/{col_a}/train", json=train_body, timeout=15)
    assert r_a.status_code == 202, f"train A: {r_a.status_code} {r_a.text}"
    final_a = _poll_job(base, col_a, r_a.json()["job_id"], timeout=300)
    assert final_a["status"] == "completed", (
        f"col_A training failed: {final_a.get('status')!r} {final_a.get('error')!r}")

    # ── Collection B: target only ─────────────────────────────────────────────
    col_b = _make_collection(base, "col-cov-influence-b")
    jsonl_b = json.dumps({"id": "t0", "values": target_vals}) + "\n"
    _upload_dataset(base, col_b, jsonl_b)

    r_b = requests.post(f"{base}/v1/collections/{col_b}/train", json=train_body, timeout=15)
    assert r_b.status_code == 202, f"train B: {r_b.status_code} {r_b.text}"
    final_b = _poll_job(base, col_b, r_b.json()["job_id"], timeout=300)
    assert final_b["status"] == "completed", (
        f"col_B training failed: {final_b.get('status')!r} {final_b.get('error')!r}")

    # ── Forecast the same query through both trained models ───────────────────
    query_vals = _make_vals(CONTEXT, seed=99)
    series = [{"id": "q", "role": "target", "values": query_vals}]

    r_fa = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_a, "horizon": HORIZON, "series": series},
        timeout=60,
    )
    assert r_fa.status_code == 200, f"forecast A: {r_fa.status_code} {r_fa.text}"

    r_fb = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_b, "horizon": HORIZON, "series": series},
        timeout=60,
    )
    assert r_fb.status_code == 200, f"forecast B: {r_fb.status_code} {r_fb.text}"

    mean_a = r_fa.json()["forecasts"][0]["mean"]
    mean_b = r_fb.json()["forecasts"][0]["mean"]

    max_diff = max(abs((a or 0.0) - (b or 0.0)) for a, b in zip(mean_a, mean_b))
    assert max_diff > 1e-5, (
        f"Covariate did NOT change the forecast: max|diff|={max_diff:.2e}. "
        f"mean_A={mean_a}, mean_B={mean_b}. "
        "This likely means the covariate training path is silently ignored."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Case 6 (Task 2): cross_learning flag — proves the group wiring is real
# ─────────────────────────────────────────────────────────────────────────────

def test_cross_learning_changes_forecast(db_s3_server):
    """cross_learning=True vs False produces numerically different forecasts.

    Two collections use the SAME multi-target dataset:
      - col_false: trained with cross_learning=False  (each target = own group_id)
      - col_true:  trained with cross_learning=True   (all targets share group_id=0)

    Same seed/epochs/context/horizon; jobs run sequentially.

    The two models' forecasts on the same query MUST differ (max|diff| > 1e-5).
    Identical forecasts mean the cross_learning wiring is silently discarded.
    """
    base = db_s3_server

    CONTEXT = 16
    HORIZON = 4
    SEED = 77

    dataset_jsonl = _jsonl_multi_target(n_series=3, length=40)

    # ── Collection false (per-line groups) ───────────────────────────────────
    col_false = _make_collection(base, "col-xlearn-false2")
    _upload_dataset(base, col_false, dataset_jsonl)

    train_false = {
        "context_length": CONTEXT, "horizon": HORIZON, "epochs": 2,
        "seed": SEED, "cross_learning": False,
    }
    r_f = requests.post(f"{base}/v1/collections/{col_false}/train",
                        json=train_false, timeout=15)
    assert r_f.status_code == 202, f"train false: {r_f.status_code} {r_f.text}"
    final_f = _poll_job(base, col_false, r_f.json()["job_id"], timeout=300)
    assert final_f["status"] == "completed", (
        f"cross_learning=false training failed: "
        f"{final_f.get('status')!r} {final_f.get('error')!r}")

    # ── Collection true (all one group) ─────────────────────────────────────
    col_true = _make_collection(base, "col-xlearn-true2")
    _upload_dataset(base, col_true, dataset_jsonl)

    train_true = {
        "context_length": CONTEXT, "horizon": HORIZON, "epochs": 2,
        "seed": SEED, "cross_learning": True,
    }
    r_t = requests.post(f"{base}/v1/collections/{col_true}/train",
                        json=train_true, timeout=15)
    assert r_t.status_code == 202, f"train true: {r_t.status_code} {r_t.text}"
    final_t = _poll_job(base, col_true, r_t.json()["job_id"], timeout=300)
    assert final_t["status"] == "completed", (
        f"cross_learning=true training failed: "
        f"{final_t.get('status')!r} {final_t.get('error')!r}")

    # ── Forecast the same query through both trained models ───────────────────
    query_vals = _make_vals(CONTEXT, seed=55)
    series = [{"id": "q", "role": "target", "values": query_vals}]

    r_ff = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_false, "horizon": HORIZON, "series": series},
        timeout=60,
    )
    assert r_ff.status_code == 200, f"forecast false: {r_ff.status_code} {r_ff.text}"

    r_ft = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_true, "horizon": HORIZON, "series": series},
        timeout=60,
    )
    assert r_ft.status_code == 200, f"forecast true: {r_ft.status_code} {r_ft.text}"

    mean_f = r_ff.json()["forecasts"][0]["mean"]
    mean_t = r_ft.json()["forecasts"][0]["mean"]

    max_diff = max(abs((f or 0.0) - (t or 0.0)) for f, t in zip(mean_f, mean_t))
    assert max_diff > 1e-5, (
        f"cross_learning flag did NOT change the forecast: max|diff|={max_diff:.2e}. "
        f"mean_false={mean_f}, mean_true={mean_t}. "
        "This likely means the cross_learning group-wiring is silently ignored."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Case 7 (gate-fix R1): training determinism — byte-identical forecasts
# ─────────────────────────────────────────────────────────────────────────────

def test_training_determinism_byte_identical(db_s3_server):
    """Training determinism: same seed/config → byte-identical forecasts.

    Train the SAME dataset twice with identical hyperparameters (seed=42,
    holdout_fraction=0 for a crisp proof — no data-split randomness).  The two
    produced models must yield numerically identical (max|diff|==0) forecasts on
    the same query series.

    Why holdout_fraction=0: the holdout split itself is deterministic (temporal),
    but using 0 removes any ambiguity and focuses the proof on the optimizer's
    own determinism.  A companion unit test in test_train_callback.py trains
    twice with holdout_fraction=0.25 and asserts identical forecasts, proving
    the forward-only holdout evaluation is side-effect-free (does not perturb
    the trained weights).

    The two training jobs run sequentially (A completes first, then B starts) to
    avoid the 409 Conflict guard on the server's single training slot.

    This test moves the determinism CLAIM from the Case-5 docstring ("the forecast
    path is DETERMINISTIC") into a live assertion against the actual HTTP stack.
    """
    base = db_s3_server

    CONTEXT = 16
    HORIZON = 4
    SEED    = 42

    dataset_jsonl = _jsonl_multi_target(n_series=3, length=40)
    train_body = {
        "context_length":   CONTEXT,
        "horizon":          HORIZON,
        "epochs":           2,
        "seed":             SEED,
        "holdout_fraction": 0.0,
        "cross_learning":   False,
    }

    # ── Run A ─────────────────────────────────────────────────────────────────
    col_a = _make_collection(base, "col-determ-a")
    _upload_dataset(base, col_a, dataset_jsonl)
    r_a = requests.post(f"{base}/v1/collections/{col_a}/train",
                        json=train_body, timeout=15)
    assert r_a.status_code == 202, f"train A: {r_a.status_code} {r_a.text}"
    final_a = _poll_job(base, col_a, r_a.json()["job_id"], timeout=300)
    assert final_a["status"] == "completed", (
        f"run A failed: {final_a.get('status')!r} {final_a.get('error')!r}")

    # ── Run B (same data, same config, same seed) ─────────────────────────────
    col_b = _make_collection(base, "col-determ-b")
    _upload_dataset(base, col_b, dataset_jsonl)
    r_b = requests.post(f"{base}/v1/collections/{col_b}/train",
                        json=train_body, timeout=15)
    assert r_b.status_code == 202, f"train B: {r_b.status_code} {r_b.text}"
    final_b = _poll_job(base, col_b, r_b.json()["job_id"], timeout=300)
    assert final_b["status"] == "completed", (
        f"run B failed: {final_b.get('status')!r} {final_b.get('error')!r}")

    # ── Forecast the same query through both models ────────────────────────────
    query_vals = _make_vals(CONTEXT, seed=77)
    series = [{"id": "q", "role": "target", "values": query_vals}]

    r_fa = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_a, "horizon": HORIZON, "series": series},
        timeout=60,
    )
    assert r_fa.status_code == 200, f"forecast A: {r_fa.status_code} {r_fa.text}"

    r_fb = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_b, "horizon": HORIZON, "series": series},
        timeout=60,
    )
    assert r_fb.status_code == 200, f"forecast B: {r_fb.status_code} {r_fb.text}"

    mean_a = r_fa.json()["forecasts"][0]["mean"]
    mean_b = r_fb.json()["forecasts"][0]["mean"]

    max_diff = max(abs((a or 0.0) - (b or 0.0)) for a, b in zip(mean_a, mean_b))
    assert max_diff == 0.0, (
        f"Training is NOT deterministic: max|diff|={max_diff:.2e}. "
        f"Identical seed/config must produce identical weights → "
        f"bit-identical forecasts.  "
        f"mean_A={mean_a}, mean_B={mean_b}"
    )
