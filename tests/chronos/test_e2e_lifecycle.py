"""
E2E lifecycle + robustness tests for the Chronos-2 model-management endpoints.

Complements test_e2e_server.py (which tests numeric parity against a server started
with --chronos-model). This file starts an EMPTY server (no --chronos-model) and
drives the load/unload lifecycle through the HTTP API, locking behaviours that the
parity suite never exercises:

  - GET  /v1/chronos/models/status with no model        -> model_loaded:false
  - POST /v1/forecast with no model                     -> 503
  - POST /v1/chronos/models/load missing "model" field  -> 400
  - POST /v1/chronos/models/load {"model": <gguf>}       -> 200 (REGRESSION LOCK: the
        server must read the body field "model"; reading the wrong field 100% broke
        the web-UI load path — see the Phase-6 gate)
  - status after load reports model_path + backend
  - POST /v1/chronos/models/unload                      -> model_loaded:false

Skips cleanly if the binary or GGUF is absent.
"""

from __future__ import annotations

import pathlib
import socket
import subprocess
import time

import pytest
import requests

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN  = _ROOT / "build-cpu" / "bin" / "llama-server"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"


def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"server binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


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
def empty_server():
    """Start llama-server WITHOUT --chronos-model; yield base URL; kill at end."""
    _skip_if_absent()
    port = _free_port()
    cmd = [
        str(_BIN),
        "--host", "127.0.0.1",
        "--port", str(port),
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


def _status(base: str) -> dict:
    r = requests.get(f"{base}/v1/chronos/models/status", timeout=10)
    assert r.status_code == 200
    return r.json()


def test_chronos_model_lifecycle(empty_server):
    """Walk the full load/unload lifecycle through the HTTP API on an empty server.

    Single ordered test (one server) so we never depend on cross-test ordering of a
    shared, state-mutating resource.
    """
    base = empty_server

    # 1. No model loaded initially; status still reports the configured backend.
    #    (empty_server is started with the default backend, so this is "cpu".)
    st = _status(base)
    assert st["model_loaded"] is False
    assert st.get("backend") == "cpu"  # backend reported even with no model loaded

    # 2. Forecast with no model -> 503 (structured error).
    r = requests.post(
        f"{base}/v1/forecast",
        json={"horizon": 2, "series": [{"id": "t", "role": "target", "values": [1, 2, 3]}]},
        timeout=15,
    )
    assert r.status_code == 503
    assert "error" in r.json()

    # 3. Load with a missing "model" field -> 400.
    r = requests.post(f"{base}/v1/chronos/models/load", json={}, timeout=15)
    assert r.status_code == 400
    assert "error" in r.json()

    # 4. Load via the "model" body field -> 200, model_loaded true.
    #    REGRESSION LOCK for the Phase-6 blocker: the server reads body["model"].
    r = requests.post(
        f"{base}/v1/chronos/models/load", json={"model": str(_GGUF)}, timeout=120
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["model_loaded"] is True
    assert body["model_path"] == str(_GGUF)

    # 5. Status now reports the loaded model + backend.
    st = _status(base)
    assert st["model_loaded"] is True
    assert st["model_path"] == str(_GGUF)
    assert st.get("backend") == "cpu"

    # 6. Forecast now succeeds.
    r = requests.post(
        f"{base}/v1/forecast",
        json={"horizon": 2, "series": [{"id": "t", "role": "target", "values": [1, 2, 3, 4]}]},
        timeout=30,
    )
    assert r.status_code == 200, r.text
    assert r.json()["forecasts"][0]["id"] == "t"

    # 7. Unload -> model_loaded false.
    r = requests.post(f"{base}/v1/chronos/models/unload", timeout=15)
    assert r.status_code == 200, r.text
    assert r.json()["model_loaded"] is False

    # 8. Status confirms unloaded; forecast 503 again.
    assert _status(base)["model_loaded"] is False
    r = requests.post(
        f"{base}/v1/forecast",
        json={"horizon": 2, "series": [{"id": "t", "role": "target", "values": [1, 2, 3]}]},
        timeout=15,
    )
    assert r.status_code == 503
