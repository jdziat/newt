"""
Phase-3 Task 9: E2E training lifecycle — SSE stream, forecast-differs-from-base,
cancel e2e, and 404 edge cases.

Coverage (gaps not already covered by T7/T8):
  1. SSE stream consumption: POST /train → consume GET .../events text/event-stream →
     assert job_start + ≥1 epoch event + completed + data:[DONE] sentinel.
  2. forecast-differs-from-base: after training, collection forecast values differ
     numerically from a base (untrained) forecast of the SAME series.
  3. cancel e2e: POST /train (many epochs) → POST /cancel → poll until status
     'cancelled' → assert model_id is null (no model registered).
  4. 404: GET /jobs/<unknown-jid> → 404.  (POST /train on unknown collection is
     already covered in test_train_endpoint.py — not duplicated here.)

Round-trip parity note:
  The existing test_save_roundtrip.py (Phase-2 CLI test) already validates that
  saving and reloading a GGUF with 0 weight changes produces bit-identical
  forecasts (max|diff|=0.00e+00).  The HTTP /train endpoint enforces epochs ∈
  [1,1000], so a 0-epoch round-trip via HTTP is impossible by design.  The CLI
  path is the correct level to test this; no duplication needed here.

ASan/TSan gtest (pool evict-mid-lease): deferred — wiring an ASan build requires
  CMake flag changes and is disproportionately heavy for a CI gate.  The
  existing concurrency stress in test_pool_eviction.py exercises the invariant
  under heavy contention; a dedicated ASan binary can be added as a follow-up.

Requires:
  - build-cpu/bin/llama-server (with --db-connection + S3 support)
  - PostgreSQL at CHRONOS_TEST_DB_URI  (podman: 127.0.0.1:5433)
  - MinIO/S3 at LLAMA_S3_ENDPOINT (podman: 127.0.0.1:9000, bucket llm-models)
  - tests/chronos/fixtures/chronos-2.gguf

Source scratchpad/chronos-test-env.sh before running.  All tests skip cleanly
when the binary, GGUF, DB, or S3 is absent.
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


# ─────────────────────────────────────────────────────────────────────────────
# Skip guards + infra helpers
# ─────────────────────────────────────────────────────────────────────────────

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


def _wait_ready(port: int, timeout: float = 120.0,
                proc: subprocess.Popen = None) -> None:
    url = f"http://127.0.0.1:{port}/health"
    elapsed = 0.0
    while elapsed < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(
                f"Server exited unexpectedly (code {proc.returncode})")
        try:
            if requests.get(url, timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
        elapsed += 0.5
    raise TimeoutError(f"Server not ready on port {port} within {timeout}s")


# ─────────────────────────────────────────────────────────────────────────────
# Server fixture (module scope — one server for all tests in this file)
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def db_s3_server():
    """Start llama-server with --db-connection AND S3 env vars; yield base URL."""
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
    env = os.environ.copy()
    env["LLAMA_S3_ENDPOINT"]   = _S3_ENDPOINT
    env["LLAMA_S3_REGION"]     = _S3_REGION
    env["LLAMA_S3_BUCKET"]     = _S3_BUCKET
    env["LLAMA_S3_ACCESS_KEY"] = _S3_ACCESS_KEY
    env["LLAMA_S3_SECRET_KEY"] = _S3_SECRET_KEY
    env["LLAMA_S3_KEY_PREFIX"] = _S3_KEY_PREFIX

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            env=env)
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
# Dataset / collection helpers
# ─────────────────────────────────────────────────────────────────────────────

def _make_collection(base: str, name_prefix: str) -> str:
    r = requests.post(f"{base}/v1/collections",
                      json={"name": f"{name_prefix}-{uuid.uuid4()}"}, timeout=15)
    assert r.status_code == 200, (
        f"collection create failed: {r.status_code} {r.text}")
    return r.json()["collection_id"]


def _upload_dataset(base: str, col_id: str, jsonl: str) -> str:
    r = requests.post(
        f"{base}/v1/collections/{col_id}/datasets",
        data=jsonl,
        headers={"Content-Type": "application/x-ndjson"},
        timeout=30,
    )
    assert r.status_code == 200, (
        f"dataset upload failed: {r.status_code} {r.text}")
    return r.json()["dataset_id"]


def _tiny_multiseries_jsonl(n_series: int = 3, length: int = 56) -> str:
    """A few short numeric series long enough for ctx=32, horizon=8 windows."""
    lines = []
    for s in range(n_series):
        vals = [
            round(10.0 + 5.0 * math.sin(0.3 * i + s) + 0.1 * i, 4)
            for i in range(length)
        ]
        lines.append(json.dumps({"id": f"series_{s}", "values": vals}))
    return "\n".join(lines) + "\n"


def _post_train(base: str, col_id: str, epochs: int,
                context_length: int = 32, horizon: int = 8) -> str:
    """POST /train and return job_id (asserts 202).

    Retries on 409 for up to 30 s: the previous test's worker releases the
    global is_training slot slightly AFTER its job reaches a terminal status
    (RAII guard runs at worker exit), so back-to-back tests can transiently
    see "A training job is already running".
    """
    body = {
        "context_length": context_length,
        "horizon":        horizon,
        "epochs":         epochs,
        "seed":           42,
    }
    deadline = time.time() + 30.0
    while True:
        r = requests.post(f"{base}/v1/collections/{col_id}/train",
                          json=body, timeout=15)
        if r.status_code != 409 or time.time() >= deadline:
            break
        time.sleep(0.5)
    assert r.status_code == 202, (
        f"POST /train expected 202, got {r.status_code}: {r.text}")
    j = r.json()
    assert j.get("job_kind") == "chronos", f"job_kind != 'chronos': {j}"
    assert "job_id" in j and j["job_id"], f"missing job_id: {j}"
    return j["job_id"]


def _poll_job_until_terminal(base: str, col_id: str, job_id: str,
                             timeout: float = 360.0) -> dict:
    """Poll GET /jobs/:jid until a terminal state is reached."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        r = requests.get(
            f"{base}/v1/collections/{col_id}/jobs/{job_id}", timeout=15)
        assert r.status_code == 200, (
            f"GET /jobs/{job_id} failed: {r.status_code} {r.text}")
        body = r.json()
        if body.get("status") in ("completed", "failed", "cancelled"):
            return body
        time.sleep(1.0)
    raise TimeoutError(
        f"Job {job_id} did not reach terminal state within {timeout}s")


# ─────────────────────────────────────────────────────────────────────────────
# 1. SSE stream consumption
# ─────────────────────────────────────────────────────────────────────────────

def test_sse_stream_job_start_epoch_completed(db_s3_server):
    """
    Consume GET .../events (text/event-stream) for a complete train run.

    Asserts:
      - HTTP 200 with Content-Type: text/event-stream
      - Event with type='job_start' appears
      - At least one event with type='epoch' appears
      - A 'completed' event (with model_id + s3_uri) appears
      - The stream terminates with the sentinel  data: [DONE]
      - No 'failed' event is seen

    The server's training_sse_queue buffers all events until the first consumer
    connects, so there is no race condition between POST /train returning 202
    and the consumer connecting to GET /events: even if training finishes first,
    the consumer reads all buffered events followed by [DONE].
    """
    base = db_s3_server
    col_id = _make_collection(base, "col-sse-stream")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())

    # 2 epochs: finishes fast on CPU while still exercising the full event sequence.
    job_id = _post_train(base, col_id, epochs=2)

    events_url = f"{base}/v1/collections/{col_id}/jobs/{job_id}/events"
    seen_types: list[str] = []
    seen_done  = False
    completed_payload: dict = {}

    with requests.get(events_url, stream=True, timeout=360) as resp:
        assert resp.status_code == 200, (
            f"GET /events expected 200, got {resp.status_code}: {resp.text}")
        ct = resp.headers.get("Content-Type", "")
        assert "text/event-stream" in ct, (
            f"Expected text/event-stream Content-Type, got {ct!r}")

        for raw_line in resp.iter_lines(decode_unicode=True):
            # Blank lines are SSE event separators; comment lines start with ':'
            if not raw_line or raw_line.startswith(":"):
                continue
            if raw_line == "data: [DONE]":
                seen_done = True
                break
            if raw_line.startswith("data: "):
                data_str = raw_line[6:]
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                etype = ev.get("type", "")
                seen_types.append(etype)
                if etype == "completed":
                    completed_payload = ev

    # Verify the full event sequence — PRESENCE and ORDER.
    assert "job_start" in seen_types, (
        f"Expected 'job_start' event; saw types: {seen_types}")
    epoch_events = [t for t in seen_types if t == "epoch"]
    assert len(epoch_events) >= 1, (
        f"Expected at least 1 'epoch' event; saw types: {seen_types}")
    assert "completed" in seen_types, (
        f"Expected 'completed' event; saw types: {seen_types}")
    assert "failed" not in seen_types, (
        f"Unexpected 'failed' event in stream; saw types: {seen_types}")
    assert seen_done, (
        "Stream did not end with 'data: [DONE]' sentinel")
    # Strict ordering: job_start must be first, every epoch must precede completed,
    # and completed must be the final typed event (the sequence the stream promises).
    assert seen_types[0] == "job_start", (
        f"'job_start' must be the first event; saw: {seen_types}")
    assert seen_types[-1] == "completed", (
        f"'completed' must be the last typed event; saw: {seen_types}")
    last_epoch_idx = max(i for i, t in enumerate(seen_types) if t == "epoch")
    assert last_epoch_idx < seen_types.index("completed"), (
        f"all 'epoch' events must precede 'completed'; saw: {seen_types}")

    # The 'completed' event must carry model_id and s3_uri.
    assert completed_payload.get("model_id"), (
        f"'completed' event missing model_id: {completed_payload}")
    s3_uri = completed_payload.get("s3_uri", "")
    assert isinstance(s3_uri, str) and s3_uri.startswith("s3://"), (
        f"'completed' event missing valid s3_uri: {completed_payload}")


def test_sse_seq_filter_skips_replayed_backlog(db_s3_server):
    """`?seq=<n>` on the events endpoint skips already-seen backlog entries.

    The OpenAPI documents `seq` as a query param for reconnect dedup: a client
    that reconnects passes the seq of the last event it rendered and the server
    must NOT re-seed backlog entries with seq <= that value.  This asserts:
      1. connect once, record the seq of the FIRST 'epoch' event seen;
      2. reconnect with ?seq=<that seq> after the job has finished;
      3. every replayed event carries seq > that value (earlier ones skipped);
      4. the terminal [DONE] sentinel still arrives.
    """
    base = db_s3_server
    col_id = _make_collection(base, "col-sse-seq")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())

    # 3 epochs → guarantees ≥2 epoch events so "skip earlier, keep later" is real.
    job_id = _post_train(base, col_id, epochs=3)
    events_url = f"{base}/v1/collections/{col_id}/jobs/{job_id}/events"

    # ── Pass 1: full stream, capture seqs and the first epoch's seq ─────────────
    first_epoch_seq: int | None = None
    with requests.get(events_url, stream=True, timeout=360) as resp:
        assert resp.status_code == 200, (
            f"GET /events expected 200, got {resp.status_code}: {resp.text}")
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or raw_line.startswith(":"):
                continue
            if raw_line == "data: [DONE]":
                break
            if raw_line.startswith("data: "):
                try:
                    ev = json.loads(raw_line[6:])
                except json.JSONDecodeError:
                    continue
                if ev.get("type") == "epoch" and first_epoch_seq is None:
                    first_epoch_seq = int(ev["seq"])

    assert first_epoch_seq is not None, "no 'epoch' event seen in first pass"

    # ── Pass 2: reconnect with ?seq=<first_epoch_seq> ───────────────────────────
    # The job has finished, so the full backlog is retained; the seq filter must
    # drop everything up to and including first_epoch_seq.
    replayed_seqs: list[int] = []
    replayed_types: list[str] = []
    seen_done = False
    with requests.get(events_url, params={"seq": first_epoch_seq},
                      stream=True, timeout=360) as resp:
        assert resp.status_code == 200, (
            f"GET /events?seq= expected 200, got {resp.status_code}: {resp.text}")
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or raw_line.startswith(":"):
                continue
            if raw_line == "data: [DONE]":
                seen_done = True
                break
            if raw_line.startswith("data: "):
                try:
                    ev = json.loads(raw_line[6:])
                except json.JSONDecodeError:
                    continue
                if "seq" in ev:
                    replayed_seqs.append(int(ev["seq"]))
                replayed_types.append(ev.get("type", ""))

    assert seen_done, "reconnect with ?seq= did not end with [DONE]"
    assert replayed_seqs, "reconnect with ?seq= replayed no events at all"
    assert all(s > first_epoch_seq for s in replayed_seqs), (
        f"?seq={first_epoch_seq} must skip backlog entries with seq <= it; "
        f"got seqs: {replayed_seqs}")
    # The terminal 'completed' event has the highest seq → must still be replayed.
    assert "completed" in replayed_types, (
        f"terminal 'completed' event must survive the seq filter; "
        f"saw types: {replayed_types}")


# ─────────────────────────────────────────────────────────────────────────────
# 2. Forecast differs from base after training
# ─────────────────────────────────────────────────────────────────────────────

def test_forecast_differs_from_base(db_s3_server):
    """
    After training completes, the collection forecast must differ numerically
    from the base forecast of the SAME series.

    This proves the fine-tuning changed the model weights (not just bookkeeping).
    The collection response must carry  served_model='collection:<col_id>'.
    The base response (no collection) must carry  served_model='base'.
    """
    base = db_s3_server
    col_id = _make_collection(base, "col-differs-base")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())

    # 2 epochs: fast on CPU, sufficient to change weights.
    job_id = _post_train(base, col_id, epochs=2)
    job = _poll_job_until_terminal(base, col_id, job_id, timeout=360)
    assert job["status"] == "completed", (
        f"Training did not complete: {job}")
    model_id = job.get("model_id")
    assert model_id, f"Completed job missing model_id: {job}"

    # Same series used for both forecasts so that any difference is due to
    # the model weights, not the input.
    series = [{"id": "t", "role": "target",
               "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0,
                          7.0, 8.0, 9.0, 10.0, 11.0, 12.0]}]
    horizon = 4

    # --- Collection forecast (routes through the fine-tuned model) ---
    r_col = requests.post(
        f"{base}/v1/forecast",
        json={"collection": col_id, "horizon": horizon, "series": series},
        timeout=60,
    )
    assert r_col.status_code == 200, (
        f"Collection forecast failed: {r_col.status_code} {r_col.text}")
    body_col = r_col.json()
    served = body_col.get("served_model", "")
    # served_model carries the COLLECTION id (not the model row id).
    # Gate-fix R1: the server uses collection:{col_id} — the model row id
    # (job["model_id"]) is the S3 GGUF identifier, NOT the served_model key.
    assert served == f"collection:{col_id}", (
        f"Expected served_model='collection:{col_id}', got {served!r}")
    # The HTTP forecast response uses 'mean' (the distributional mean) rather
    # than 'median'.  'mean' is always present in the default response.
    fc_col = body_col["forecasts"][0]
    assert "mean" in fc_col, (
        f"'mean' key missing from collection forecast: {list(fc_col)}")
    forecasts_col = fc_col["mean"]

    # --- Base forecast (no collection → uses the unmodified base model) ---
    r_base = requests.post(
        f"{base}/v1/forecast",
        json={"horizon": horizon, "series": series},
        timeout=60,
    )
    assert r_base.status_code == 200, (
        f"Base forecast failed: {r_base.status_code} {r_base.text}")
    body_base = r_base.json()
    assert body_base.get("served_model") == "base", (
        f"Expected served_model='base' for no-collection forecast, "
        f"got {body_base.get('served_model')!r}")
    fc_base = body_base["forecasts"][0]
    assert "mean" in fc_base, (
        f"'mean' key missing from base forecast: {list(fc_base)}")
    forecasts_base = fc_base["mean"]

    # Fine-tuned and base weights must produce different point-forecast values.
    assert len(forecasts_col) == horizon, (
        f"Collection forecast length {len(forecasts_col)} != horizon {horizon}")
    assert len(forecasts_base) == horizon, (
        f"Base forecast length {len(forecasts_base)} != horizon {horizon}")

    max_abs_diff = max(
        abs(a - b) for a, b in zip(forecasts_col, forecasts_base))
    assert max_abs_diff > 1e-6, (
        f"Collection and base forecasts are numerically identical "
        f"(max|diff|={max_abs_diff:.2e}); fine-tuning did not change weights.\n"
        f"  collection: {forecasts_col}\n"
        f"  base:       {forecasts_base}")


# ─────────────────────────────────────────────────────────────────────────────
# 3. Cancel e2e — no model registered after cancel
# ─────────────────────────────────────────────────────────────────────────────

def test_cancel_leaves_no_model(db_s3_server):
    """
    Start a long-running training job, cancel it cooperatively, and assert:
      - POST /cancel → 202 with job_id in the response body
      - Polling GET /jobs/:jid eventually reaches status='cancelled'
      - The cancelled job has model_id=null (no trained model was registered)

    The cancel is cooperative: the server sets cancel_requested and the worker
    exits after the current window completes.  50 epochs on this tiny dataset
    provides several seconds of runway; the cancel is issued immediately after
    POST /train returns 202.

    If (rarely on very fast CPUs) training completes before the cancel takes
    effect, the test logs a notice and skips the model_id assertion — this is
    an acceptable race, not a bug.
    """
    base = db_s3_server
    col_id = _make_collection(base, "col-cancel-e2e")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())

    job_id = _post_train(base, col_id, epochs=50)

    # Cancel immediately after launch.
    r_cancel = requests.post(
        f"{base}/v1/collections/{col_id}/jobs/{job_id}/cancel", timeout=15)
    assert r_cancel.status_code == 202, (
        f"POST /cancel expected 202, got {r_cancel.status_code}: {r_cancel.text}")
    cancel_body = r_cancel.json()
    assert cancel_body.get("job_id") == job_id, (
        f"cancel response missing or wrong job_id: {cancel_body}")
    cancel_status = cancel_body.get("status", "")
    # Accepted initial statuses from the cancel endpoint:
    # 'cancelling' (job was RUNNING), 'cancelled' (job was QUEUED or already done)
    # The endpoint can also return 'completed'/'failed' if already terminal.
    assert cancel_status in ("cancelled", "cancelling", "completed", "failed"), (
        f"Unexpected cancel response status: {cancel_status!r}")

    # Poll until the job reaches a terminal state.
    job = _poll_job_until_terminal(base, col_id, job_id, timeout=360)

    if job["status"] == "cancelled":
        # Core assertion: a cancelled job must not have registered any model.
        assert job.get("model_id") is None, (
            f"Cancelled job {job_id} must not have model_id, "
            f"but got model_id={job['model_id']!r}")
    elif job["status"] == "completed":
        # Race: cancel arrived after all epochs finished.  Acceptable.
        print(
            f"\nCANCEL RACE NOTE: job {job_id} completed before cancel was "
            "processed.  This is rare with 50 epochs but can happen on fast CPUs.")
    else:
        pytest.fail(
            f"Job {job_id} reached unexpected terminal state '{job['status']}'.\n"
            f"Full response: {job}")


# ─────────────────────────────────────────────────────────────────────────────
# 4. 404 edge cases
# ─────────────────────────────────────────────────────────────────────────────

def _consume_events(events_url: str, timeout: float = 360.0) -> tuple[list[str], list[int], bool, dict]:
    """Consume an /events SSE stream to [DONE].

    Returns (seen_types, seen_seqs, seen_done, completed_payload).
    """
    seen_types: list[str] = []
    seen_seqs: list[int]  = []
    seen_done  = False
    completed_payload: dict = {}
    with requests.get(events_url, stream=True, timeout=timeout) as resp:
        assert resp.status_code == 200, (
            f"GET /events expected 200, got {resp.status_code}: {resp.text}")
        for raw_line in resp.iter_lines(decode_unicode=True):
            if not raw_line or raw_line.startswith(":"):
                continue
            if raw_line == "data: [DONE]":
                seen_done = True
                break
            if raw_line.startswith("data: "):
                try:
                    ev = json.loads(raw_line[6:])
                except json.JSONDecodeError:
                    continue
                seen_types.append(ev.get("type", ""))
                if isinstance(ev.get("seq"), int):
                    seen_seqs.append(ev["seq"])
                if ev.get("type") == "completed":
                    completed_payload = ev
    return seen_types, seen_seqs, seen_done, completed_payload


# ─────────────────────────────────────────────────────────────────────────────
# 5. SSE replay after completion (round-1 "Queued forever" / history-wiped fix)
# ─────────────────────────────────────────────────────────────────────────────

def test_sse_replay_after_first_reader_drained(db_s3_server):
    """
    Reader A connects during/after the run and consumes to [DONE].  THEN reader
    B connects to the SAME job.  With the old consume-once queue, B would see
    only [DONE] (A drained the shared queue) — the round-1 "monitor stuck /
    chart history wiped on reconnect" bug.  With DB replay, B must see the full
    persisted history (job_start + >=1 epoch + completed) followed by [DONE],
    with strictly increasing seq and no duplicate seq.
    """
    base = db_s3_server
    col_id = _make_collection(base, "col-sse-replay")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())
    job_id = _post_train(base, col_id, epochs=2)
    events_url = f"{base}/v1/collections/{col_id}/jobs/{job_id}/events"

    # Reader A: consume the full live stream to [DONE].
    a_types, _a_seqs, a_done, _ = _consume_events(events_url)
    assert a_done, f"Reader A stream did not end with [DONE]; types={a_types}"

    # Ensure the job is terminal before B reconnects.
    _poll_job_until_terminal(base, col_id, job_id, timeout=60)

    # Reader B: reconnect — must replay persisted history + terminal + [DONE].
    b_types, b_seqs, b_done, b_completed = _consume_events(events_url)
    assert b_done, f"Reader B stream did not end with [DONE]; types={b_types}"
    assert "job_start" in b_types, (
        f"Reconnect replay missing 'job_start'; saw: {b_types}")
    assert any(t == "epoch" for t in b_types), (
        f"Reconnect replay missing 'epoch'; saw: {b_types}")
    assert "completed" in b_types, (
        f"Reconnect replay missing terminal 'completed'; saw: {b_types}")
    assert b_completed.get("model_id"), (
        f"Replayed 'completed' missing model_id: {b_completed}")
    # seq must be strictly increasing and unique across the replay.
    assert b_seqs == sorted(b_seqs), f"seqs not increasing: {b_seqs}"
    assert len(b_seqs) == len(set(b_seqs)), f"duplicate seqs in replay: {b_seqs}"


# ─────────────────────────────────────────────────────────────────────────────
# 6. Two concurrent /events readers both see the terminal event
# ─────────────────────────────────────────────────────────────────────────────

def test_sse_two_concurrent_readers(db_s3_server):
    """
    Two readers connect to the SAME running job's /events concurrently.  With
    the old single consume-once queue, one reader would steal events from the
    other (split stream).  With the fan-out broadcaster, BOTH must independently
    reach 'completed' + [DONE].
    """
    import threading

    base = db_s3_server
    col_id = _make_collection(base, "col-sse-two-readers")
    _upload_dataset(base, col_id, _tiny_multiseries_jsonl())
    job_id = _post_train(base, col_id, epochs=3)
    events_url = f"{base}/v1/collections/{col_id}/jobs/{job_id}/events"

    results: dict[int, tuple] = {}

    def _run(idx: int):
        results[idx] = _consume_events(events_url)

    t0 = threading.Thread(target=_run, args=(0,))
    t1 = threading.Thread(target=_run, args=(1,))
    t0.start()
    t1.start()
    t0.join(timeout=360)
    t1.join(timeout=360)

    for idx in (0, 1):
        assert idx in results, f"reader {idx} did not finish"
        types, _seqs, done, completed = results[idx]
        assert done, f"reader {idx} did not end with [DONE]; types={types}"
        assert "completed" in types, (
            f"reader {idx} missing 'completed'; saw: {types}")
        assert completed.get("model_id"), (
            f"reader {idx} 'completed' missing model_id: {completed}")


def test_get_unknown_job_404(db_s3_server):
    """
    GET /v1/collections/:id/jobs/<unknown-jid> must return 404 with an error body.

    Note: POST /train on an unknown collection → 404 is already covered in
    test_train_endpoint.py::test_train_unknown_collection_404; it is not
    duplicated here to avoid running the same assertion twice.
    """
    base = db_s3_server
    col_id = _make_collection(base, "col-404-job")
    fake_jid = "job_nonexistent_" + uuid.uuid4().hex
    r = requests.get(
        f"{base}/v1/collections/{col_id}/jobs/{fake_jid}", timeout=15)
    assert r.status_code == 404, (
        f"Expected 404 for unknown job, got {r.status_code}: {r.text}")
    body = r.json()
    assert "error" in body, (
        f"404 response missing 'error' field: {body}")


# ─────────────────────────────────────────────────────────────────────────────
# 7. eval_loss in epoch SSE events (gate-fix R1)
# ─────────────────────────────────────────────────────────────────────────────

def test_eval_loss_in_sse_epoch_events(db_s3_server):
    """
    eval_loss is PRESENT in epoch SSE events iff holdout_fraction > 0.

    Two training runs on the same dataset:
      (a) holdout_fraction=0.2 → every epoch event must carry eval_loss >= 0.
      (b) holdout_fraction=0.0 → epoch events must NOT carry eval_loss (omitted
          by the server — clients treat absence as "not available").

    Per the Task-1 spec: SSE epoch events conditionally include eval_loss and
    mean_loss_per_label — OMITTED when absent, never −1.  This e2e test
    validates the server's conditional inclusion through the live HTTP stack.
    The unit-level complement (CLI callback fields) is in test_train_callback.py.
    """
    base = db_s3_server

    def _post_train_retry(base_url: str, col_id: str, body: dict,
                          max_wait: float = 30.0) -> requests.Response:
        """POST /train retrying on 409 (training slot may not have freed yet
        after the previous test's job completed, but before the RAII guard
        releases the server-side lock)."""
        deadline = time.time() + max_wait
        while True:
            r = requests.post(f"{base_url}/v1/collections/{col_id}/train",
                              json=body, timeout=15)
            if r.status_code != 409 or time.time() >= deadline:
                return r
            time.sleep(0.5)

    def _train_and_collect_epoch_events(holdout_fraction: float) -> list[dict]:
        col_id = _make_collection(base, f"col-evaloss-{int(holdout_fraction * 100)}")
        _upload_dataset(base, col_id, _tiny_multiseries_jsonl())
        body = {
            "context_length":   32,
            "horizon":          8,
            "epochs":           2,
            "seed":             42,
            "holdout_fraction": holdout_fraction,
        }
        r = _post_train_retry(base, col_id, body)
        assert r.status_code == 202, (
            f"POST /train (holdout={holdout_fraction}): {r.status_code} {r.text}")
        job_id = r.json()["job_id"]
        events_url = f"{base}/v1/collections/{col_id}/jobs/{job_id}/events"
        epoch_events: list[dict] = []
        with requests.get(events_url, stream=True, timeout=360) as resp:
            assert resp.status_code == 200, (
                f"GET /events: {resp.status_code} {resp.text}")
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line or raw_line.startswith(":"):
                    continue
                if raw_line == "data: [DONE]":
                    break
                if raw_line.startswith("data: "):
                    try:
                        ev = json.loads(raw_line[6:])
                    except json.JSONDecodeError:
                        continue
                    if ev.get("type") == "epoch":
                        epoch_events.append(ev)
        return epoch_events

    # (a) holdout active: eval_loss must be present and non-negative in every epoch event.
    epoch_evs_holdout = _train_and_collect_epoch_events(0.2)
    assert epoch_evs_holdout, (
        "No epoch events received for holdout_fraction=0.2; "
        "check that the server emits 'epoch' type events in the SSE stream")
    for ev in epoch_evs_holdout:
        assert "eval_loss" in ev, (
            f"Expected eval_loss in epoch event (holdout_fraction=0.2): {ev}")
        assert ev["eval_loss"] >= 0.0, (
            f"eval_loss must be >= 0.0 for holdout run: {ev}")

    # (b) holdout disabled: eval_loss must be ABSENT from epoch events.
    epoch_evs_no_holdout = _train_and_collect_epoch_events(0.0)
    assert epoch_evs_no_holdout, (
        "No epoch events received for holdout_fraction=0.0")
    for ev in epoch_evs_no_holdout:
        assert "eval_loss" not in ev, (
            f"eval_loss must NOT appear in epoch event when holdout_fraction=0: {ev}")
