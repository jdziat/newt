"""
Auth-consistency regression test for the Chronos-2 endpoints.

Locks the contract that /v1/forecast, /v1/chronos/models/*, and /v1/collections/*
participate in the server's standard global --api-key auth, identical to the other
inference endpoints:

  - With NO --api-key (the default): all endpoints are OPEN (no 401). "off by default".
  - With --api-key set: the endpoints require the key (401 without it, pass with it),
    while the documented public endpoints (/v1/models, /health) stay open.

Auth is enforced by a pre-routing middleware (tools/server/server-http.cpp), so the 401
fires BEFORE the route handler — we therefore do NOT need a model/DB loaded to test it
(a 503/400/404 from the handler simply proves auth was passed).

Skips cleanly if the server binary is absent.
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

_API_KEY = "test-key-abc123"


def _skip_if_absent() -> None:
    if not _BIN.exists():
        pytest.skip(f"server binary absent: {_BIN}")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ready(port: int, timeout: float = 60.0, proc=None) -> None:
    url = f"http://127.0.0.1:{port}/health"
    elapsed = 0.0
    while elapsed < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"server exited (code {proc.returncode})")
        try:
            # /health is public, so it answers even when an api-key is set
            if requests.get(url, timeout=2).status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
        elapsed += 0.5
    raise TimeoutError(f"server not ready on {port}")


def _launch(api_key: str | None):
    port = _free_port()
    cmd = [str(_BIN), "--host", "127.0.0.1", "--port", str(port), "--no-webui", "--no-slots"]
    if api_key:
        cmd += ["--api-key", api_key]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        _wait_ready(port, timeout=90, proc=proc)
    except Exception:
        proc.terminate()
        raise
    return proc, f"http://127.0.0.1:{port}"


# Endpoints under test (method, path, minimal body) — chronos + collections surface.
_CHRONOS_ENDPOINTS = [
    ("post", "/v1/forecast", {"horizon": 2, "series": [{"id": "t", "role": "target", "values": [1, 2, 3]}]}),
    ("get",  "/v1/chronos/models/status", None),
    ("post", "/v1/collections", {"name": "x"}),
]


def test_chronos_endpoints_open_without_api_key():
    """Default (no --api-key): chronos endpoints are reachable with NO auth header — never 401."""
    _skip_if_absent()
    proc, base = _launch(api_key=None)
    try:
        for method, path, body in _CHRONOS_ENDPOINTS:
            r = requests.request(method, base + path, json=body, timeout=15)
            # No model/DB loaded → expect a 503/400/404 from the handler, but NEVER 401.
            assert r.status_code != 401, f"{method.upper()} {path} returned 401 with NO api-key set (should be open)"
    finally:
        proc.terminate()
        proc.wait(timeout=10)


def test_chronos_endpoints_gated_when_api_key_set():
    """With --api-key set: chronos endpoints require the key (401 without, pass with),
    exactly like the other inference endpoints; public endpoints stay open."""
    _skip_if_absent()
    proc, base = _launch(api_key=_API_KEY)
    try:
        for method, path, body in _CHRONOS_ENDPOINTS:
            # No auth header → 401
            r = requests.request(method, base + path, json=body, timeout=15)
            assert r.status_code == 401, f"{method.upper()} {path} should 401 with key set + no header, got {r.status_code}"
            # With the key → auth passes (handler answers; NOT 401)
            r = requests.request(method, base + path, json=body,
                                 headers={"Authorization": f"Bearer {_API_KEY}"}, timeout=15)
            assert r.status_code != 401, f"{method.upper()} {path} should pass auth with the key, got 401"
        # Sanity: a documented public endpoint stays open even with a key set.
        r = requests.get(base + "/v1/models", timeout=10)
        assert r.status_code != 401, "/v1/models (public) should not require auth"
    finally:
        proc.terminate()
        proc.wait(timeout=10)
