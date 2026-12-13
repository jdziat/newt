"""
Router mode tests for Chronos-2 forecast endpoints.

Mirrors test_router_diffusion.py: verifies that /v1/forecast and
/v1/chronos/models/status are properly registered (not 404) and return a
structured error response (not a server crash) when no model is loaded.

NOTE: We use a per-test ephemeral port (rather than the router preset's
default 8080) to avoid the race in ServerProcess.stop() which doesn't wait
for the process to fully exit before returning.  Port 8080 may still be
held by a dying previous process when the next test starts.
"""

import socket
import pytest
from utils import *

server: ServerProcess


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(autouse=True)
def create_server():
    global server
    server = ServerPreset.router()
    server.server_port = _free_port()  # avoid port-reuse race from load_all cycle


def test_forecast_endpoint_exists():
    """Verify /v1/forecast endpoint exists in router mode (no chronos model)."""
    global server
    server.start()

    # POST without a model loaded; expect structured error, not 404/crash
    res = server.make_request(
        "POST",
        "/v1/forecast",
        data={
            "horizon": 8,
            "series": [
                {"id": "s0", "role": "target", "values": [1.0, 2.0, 3.0, 4.0]}
            ],
        },
    )

    # Endpoint must exist
    assert res.status_code != 404, "POST /v1/forecast must be registered (got 404)"

    # With no model loaded the server should return 503 with a structured error body
    assert res.status_code == 503, (
        f"Expected 503 (no model loaded), got {res.status_code}: {res.body}"
    )
    assert isinstance(res.body, dict), "Response body must be JSON"
    assert "error" in res.body, f"Expected 'error' key in response; got {res.body}"
    err = res.body["error"]
    assert "message" in err, f"error object must contain 'message'; got {err}"
    assert "code" in err, f"error object must contain 'code'; got {err}"


def test_chronos_models_status_endpoint_exists():
    """Verify GET /v1/chronos/models/status is registered and responds."""
    global server
    server.start()

    res = server.make_request("GET", "/v1/chronos/models/status")

    assert res.status_code != 404, "GET /v1/chronos/models/status must be registered"
    assert res.status_code == 200, (
        f"Status endpoint should return 200 when no model is loaded; "
        f"got {res.status_code}: {res.body}"
    )
    assert isinstance(res.body, dict), "Response body must be JSON"
    assert "model_loaded" in res.body, f"Expected 'model_loaded' key; got {res.body}"
    assert res.body["model_loaded"] is False, (
        "model_loaded must be false when no --chronos-model was given"
    )


def test_forecast_missing_horizon_returns_400():
    """Verify that missing 'horizon' gives a structured 400 (not crash)."""
    global server
    server.start()

    res = server.make_request(
        "POST",
        "/v1/forecast",
        data={
            "series": [
                {"id": "s0", "role": "target", "values": [1.0, 2.0, 3.0]}
            ],
        },
    )

    # With no model, 503 is acceptable too; but it must NOT be 404 or 5xx crash
    assert res.status_code != 404, "Endpoint must exist"
    assert res.status_code in (400, 503), (
        f"Expected 400 (bad request) or 503 (no model), got {res.status_code}"
    )
    assert isinstance(res.body, dict)
    assert "error" in res.body


def test_forecast_invalid_json_returns_error():
    """Verify that completely invalid JSON is rejected with a structured error."""
    global server
    server.start()

    # Send raw text that is not JSON
    import requests

    url = f"http://{server.server_host}:{server.server_port}/v1/forecast"
    response = requests.post(
        url,
        data="not json at all",
        headers={"Content-Type": "application/json"},
    )
    body = response.json()

    assert response.status_code != 404, "Endpoint must exist"
    assert response.status_code in (400, 503), (
        f"Expected 400 or 503, got {response.status_code}"
    )
    assert "error" in body, f"Expected error key in {body}"
