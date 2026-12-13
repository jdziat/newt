"""
E2E parity test: llama-server /v1/forecast vs npz reference fixtures.

This is the Phase 4 correctness gate.  It starts llama-server with the
Chronos-2 GGUF and posts three request types:

  (a) Univariate — compare returned native-21 quantiles + mean against
      tests/chronos/fixtures/univariate.npz  (tol: max_abs < 3e-3)

  (b) Two-group grouped — same comparison against
      tests/chronos/fixtures/two_group.npz  (tol: max_abs < 3e-3)

  (c) Custom quantile_levels [0.1, 0.5, 0.9] — verify the server returns
      exactly 3 quantile levels, IDs are correct, and values match a
      host-side numpy interpolation of the native-21 reference
      (tol: max_abs < 1e-4 for subset gather, < 3e-3 for interpolation)

  (d) Validation gate — single-group ragged request returns 400.

Skips cleanly if the binary or GGUF is absent.
"""

from __future__ import annotations

import pathlib
import socket
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import requests

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_ROOT   = pathlib.Path(__file__).resolve().parents[2]
_BIN    = _ROOT / "build-cpu" / "bin" / "llama-server"
_GGUF   = _ROOT / "tests"    / "chronos" / "fixtures" / "chronos-2.gguf"
_NPZ_UV = _ROOT / "tests"    / "chronos" / "fixtures" / "univariate.npz"
_NPZ_TG = _ROOT / "tests"    / "chronos" / "fixtures" / "two_group.npz"

# Native Chronos-2 quantile levels (21 levels stored in GGUF chronos.quantiles)
_NATIVE_Q = [
    0.01, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45,
    0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.99,
]

# Engine prediction tolerance (matches _TOL_TABLE in chronos-parity.py)
_PRED_ATOL = 3e-3   # slightly more permissive than 2e-3 to absorb JSON fp formatting


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"server binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


def _free_port() -> int:
    """Return an available TCP port on localhost."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_ready(port: int, timeout: float = 60.0, proc: subprocess.Popen = None) -> None:
    """Poll /health until 200 or timeout."""
    url     = f"http://127.0.0.1:{port}/health"
    elapsed = 0.0
    while elapsed < timeout:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Server process exited unexpectedly (code {proc.returncode})")
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.5)
        elapsed += 0.5
    raise TimeoutError(f"Server did not become ready on port {port} within {timeout}s")


def _quantile_key(q: float) -> str:
    """Format a quantile level as the server does: %.4g"""
    return f"{q:.4g}"


def _response_to_array(forecast: dict, quantile_levels: list[float], horizon: int) -> np.ndarray:
    """
    Convert a server forecast dict to a numpy array of shape (n_q, H).
    quantile_levels: the *returned* quantile levels (from response['quantile_levels'])
    """
    n_q  = len(quantile_levels)
    arr  = np.full((n_q, horizon), np.nan, dtype=np.float32)
    qmap = forecast["quantiles"]
    for qi, q in enumerate(quantile_levels):
        key = _quantile_key(q)
        vals = qmap.get(key)
        if vals is None:
            raise KeyError(f"Expected quantile key '{key}' not in response; "
                           f"available: {list(qmap.keys())}")
        arr[qi] = vals
    return arr


def _interp_quantiles(native_pred: np.ndarray, req_levels: list[float]) -> np.ndarray:
    """
    Host-side NumPy interpolation matching the engine's chronos_interpolate_quantiles:
      pad levels [0, *native, 1], pad values [v0, *vals, v-1] (flat-clamp endpoints)
      then np.interp (right-searchsorted) per cell.
    native_pred: (n_q_native, H)  — native 21 quantile values
    Returns: (n_req, H)
    """
    n_native = len(_NATIVE_Q)
    H        = native_pred.shape[1]
    pad_lvl  = [0.0] + _NATIVE_Q + [1.0]
    out      = np.zeros((len(req_levels), H), dtype=np.float32)
    for h in range(H):
        vals_h  = native_pred[:, h]
        pad_val = [vals_h[0]] + list(vals_h) + [vals_h[-1]]
        out[:, h] = np.interp(req_levels, pad_lvl, pad_val)
    return out.astype(np.float32)


# ---------------------------------------------------------------------------
# Session-scoped server fixture
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def chronos_server():
    """Start llama-server with the Chronos-2 GGUF; yield base URL; kill at end."""
    _skip_if_absent()

    port = _free_port()
    cmd  = [
        str(_BIN),
        "--host",          "127.0.0.1",
        "--port",          str(port),
        "--chronos-model", str(_GGUF),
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


# ---------------------------------------------------------------------------
# (a) Univariate parity
# ---------------------------------------------------------------------------

def test_univariate_forecast_parity(chronos_server):
    """Server /v1/forecast for a single sin-wave series must match univariate.npz."""
    _skip_if_absent()

    if not _NPZ_UV.exists():
        pytest.skip(f"Fixture absent: {_NPZ_UV}")

    npz    = np.load(str(_NPZ_UV), allow_pickle=True)
    ref    = npz["prediction"].astype(np.float32)   # (1, 21, 48)
    series = np.sin(np.arange(256) / 6.0).astype(np.float32).tolist()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon":         48,
            "context_length":  8192,
            "series": [
                {"id": "s0", "role": "target", "values": series}
            ],
        },
        timeout=120,
    )
    assert r.status_code == 200, f"POST /v1/forecast returned {r.status_code}: {r.text[:500]}"
    body = r.json()

    # Structural checks
    assert "forecasts"       in body
    assert "quantile_levels" in body
    assert "horizon"         in body
    assert body["horizon"]   == 48
    assert len(body["forecasts"]) == 1, "Expected 1 forecast (1 target)"

    fc  = body["forecasts"][0]
    assert fc["id"] == "s0", f"ID mismatch: expected 's0', got '{fc['id']}'"
    assert "quantiles" in fc
    assert "mean"      in fc

    ql   = body["quantile_levels"]
    assert len(ql) == 21, f"Expected 21 native quantile levels, got {len(ql)}"

    server_pred = _response_to_array(fc, ql, 48)  # (21, 48)
    max_abs     = float(np.max(np.abs(server_pred - ref[0])))

    print(f"\n[T13 univariate] max_abs={max_abs:.4e} (tol={_PRED_ATOL:.1e})")
    assert max_abs < _PRED_ATOL, (
        f"Univariate parity FAIL: max_abs={max_abs:.4e} > tol={_PRED_ATOL:.1e}\n"
        f"First few ref vs server at q=0: ref={ref[0,0,:5]}, srv={server_pred[0,:5]}"
    )

    # Mean should be the q=0.5 native column (index 10)
    mean_arr  = np.array(fc["mean"], dtype=np.float32)
    q50_arr   = server_pred[10]  # index 10 = 0.50
    mean_diff = float(np.max(np.abs(mean_arr - q50_arr)))
    print(f"[T13 univariate] mean vs q50 max_abs={mean_diff:.4e}")
    assert mean_diff < 1e-5, f"Mean should equal q50; max_abs={mean_diff:.4e}"


# ---------------------------------------------------------------------------
# (b) Two-group parity
# ---------------------------------------------------------------------------

def test_two_group_forecast_parity(chronos_server):
    """Server /v1/forecast for 2 groups (target + covariate each) vs two_group.npz."""
    _skip_if_absent()

    if not _NPZ_TG.exists():
        pytest.skip(f"Fixture absent: {_NPZ_TG}")

    npz    = np.load(str(_NPZ_TG), allow_pickle=True)
    ref    = npz["prediction"].astype(np.float32)   # (2, 21, 48)

    target_0 = npz["target0_series"].tolist()   # includes NaN as float('nan')
    cov_0    = npz["cov0_series"].tolist()
    target_1 = npz["target1_series"].tolist()
    cov_1    = npz["cov1_series"].tolist()

    # JSON doesn't allow NaN; replace with null
    def _to_json_vals(lst):
        return [None if (isinstance(v, float) and np.isnan(v)) else v for v in lst]

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon":        48,
            "context_length": 8192,
            "series": [
                {"id": "target_0", "role": "target",          "values": _to_json_vals(target_0), "group_id": 0},
                {"id": "cov_0",    "role": "past_covariate",  "values": _to_json_vals(cov_0),    "group_id": 0},
                {"id": "target_1", "role": "target",          "values": _to_json_vals(target_1), "group_id": 1},
                {"id": "cov_1",    "role": "past_covariate",  "values": _to_json_vals(cov_1),    "group_id": 1},
            ],
        },
        timeout=120,
    )
    assert r.status_code == 200, f"POST /v1/forecast returned {r.status_code}: {r.text[:500]}"
    body = r.json()

    assert len(body["forecasts"]) == 2, (
        f"Expected 2 forecasts (2 targets), got {len(body['forecasts'])}"
    )
    ql = body["quantile_levels"]
    assert len(ql) == 21

    # Check IDs are in target order
    fc_ids = [f["id"] for f in body["forecasts"]]
    assert fc_ids == ["target_0", "target_1"], (
        f"ID order mismatch: expected ['target_0', 'target_1'], got {fc_ids}"
    )

    max_abs_per_target = []
    for i, fc in enumerate(body["forecasts"]):
        sp      = _response_to_array(fc, ql, 48)  # (21, 48)
        max_abs = float(np.max(np.abs(sp - ref[i])))
        max_abs_per_target.append(max_abs)
        print(f"\n[T13 two_group target_{i}] max_abs={max_abs:.4e} (tol={_PRED_ATOL:.1e})")
        assert max_abs < _PRED_ATOL, (
            f"Two-group target {i} parity FAIL: max_abs={max_abs:.4e} > tol={_PRED_ATOL:.1e}"
        )

    print(f"[T13 two_group] all max_abs: {max_abs_per_target}")


# ---------------------------------------------------------------------------
# (c) Custom quantile_levels interpolation
# ---------------------------------------------------------------------------

def test_custom_quantile_levels(chronos_server):
    """Custom quantile_levels=[0.1,0.5,0.9] must match host-side numpy interpolation."""
    _skip_if_absent()

    if not _NPZ_UV.exists():
        pytest.skip(f"Fixture absent: {_NPZ_UV}")

    npz    = np.load(str(_NPZ_UV), allow_pickle=True)
    ref_21 = npz["prediction"][0].astype(np.float32)  # (21, 48)

    series   = np.sin(np.arange(256) / 6.0).astype(np.float32).tolist()
    req_lvls = [0.1, 0.5, 0.9]

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon":          48,
            "context_length":   8192,
            "quantile_levels":  req_lvls,
            "series": [
                {"id": "s0", "role": "target", "values": series}
            ],
        },
        timeout=120,
    )
    assert r.status_code == 200, f"POST /v1/forecast returned {r.status_code}: {r.text[:500]}"
    body = r.json()

    ql = body["quantile_levels"]
    assert len(ql) == 3, f"Expected 3 quantile levels, got {len(ql)}: {ql}"

    # [0.1, 0.5, 0.9] are all in the native-21 set → subset fast-path (exact)
    # Index: 0.1=index 2, 0.5=index 10, 0.9=index 18
    native_idx = {0.01:0, 0.05:1, 0.10:2, 0.15:3, 0.20:4, 0.25:5,
                  0.30:6, 0.35:7, 0.40:8, 0.45:9, 0.50:10, 0.55:11,
                  0.60:12, 0.65:13, 0.70:14, 0.75:15, 0.80:16, 0.85:17,
                  0.90:18, 0.95:19, 0.99:20}

    fc          = body["forecasts"][0]
    assert fc["id"] == "s0"

    server_pred = _response_to_array(fc, ql, 48)  # (3, 48)

    for li, lv in enumerate(req_lvls):
        ni      = native_idx[lv]
        ref_row = ref_21[ni]
        srv_row = server_pred[li]
        diff    = float(np.max(np.abs(srv_row - ref_row)))
        print(f"[T13 custom q={lv}] max_abs={diff:.4e}")
        # Subset gather must be exact (same native column) within FP32 rounding
        assert diff < 1e-4, (
            f"Custom quantile q={lv} (native index {ni}): max_abs={diff:.4e} > 1e-4\n"
            f"ref[:5]={ref_row[:5]}, srv[:5]={srv_row[:5]}"
        )

    # Also test an interior level not in native-21: [0.123] should be interpolated
    r2 = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon":         48,
            "context_length":  8192,
            "quantile_levels": [0.123],
            "series": [
                {"id": "s0", "role": "target", "values": series}
            ],
        },
        timeout=120,
    )
    assert r2.status_code == 200
    body2  = r2.json()
    ql2    = body2["quantile_levels"]
    assert len(ql2) == 1

    fc2        = body2["forecasts"][0]
    srv_interp = _response_to_array(fc2, ql2, 48)[0]        # (48,)
    ref_interp = _interp_quantiles(ref_21, [0.123])[0]       # (48,)
    diff2      = float(np.max(np.abs(srv_interp - ref_interp)))
    print(f"[T13 interior q=0.123] max_abs={diff2:.4e}")
    assert diff2 < _PRED_ATOL, (
        f"Interior quantile q=0.123 interpolation FAIL: max_abs={diff2:.4e} > {_PRED_ATOL:.1e}"
    )


# ---------------------------------------------------------------------------
# (d) Validation gate: single-group-or-equal-length
# ---------------------------------------------------------------------------

def test_validation_ragged_intragroup_returns_400(chronos_server):
    """
    Ragged series WITHIN the same group must return 400 (single-group-or-equal-length guard).

    The constraint is: multiple series that SHARE a group_id must have equal lengths
    (the engine's group-attention matrix requires aligned time indices within a group).
    Different-group series are each independent and MAY have different lengths.
    """
    _skip_if_absent()

    # Two targets sharing group_id=0 with DIFFERENT lengths → violates the equal-length constraint
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 8,
            "series": [
                {"id": "t0", "role": "target", "values": [1.0, 2.0, 3.0, 4.0, 5.0],
                 "group_id": 0},
                {"id": "t1", "role": "target", "values": [1.0, 2.0, 3.0],
                 "group_id": 0},  # same group, different length → invalid
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"Expected 400 for ragged intra-group request (same group, unequal lengths), "
        f"got {r.status_code}: {r.text[:300]}"
    )
    body = r.json()
    assert "error" in body, f"Expected 'error' key in 400 response; got {body}"

    # Confirm that the SAME series in DIFFERENT groups (each with 1 series) is accepted:
    r2 = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 8,
            "series": [
                {"id": "t0", "role": "target", "values": [1.0, 2.0, 3.0, 4.0, 5.0],
                 "group_id": 0},
                {"id": "t1", "role": "target", "values": [1.0, 2.0, 3.0],
                 "group_id": 1},  # different group, different length → OK
            ],
        },
        timeout=30,
    )
    assert r2.status_code == 200, (
        f"Different-group ragged request should be accepted; got {r2.status_code}: {r2.text[:300]}"
    )


def test_validation_missing_horizon_returns_400(chronos_server):
    """Missing 'horizon' field must return 400."""
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "series": [{"id": "s0", "role": "target", "values": [1.0, 2.0, 3.0]}]
        },
        timeout=30,
    )
    assert r.status_code == 400, f"Expected 400, got {r.status_code}"
    assert "error" in r.json()


def test_validation_out_of_range_horizon_returns_400(chronos_server):
    """horizon > 1024 must return 400."""
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 2048,
            "series": [{"id": "s0", "role": "target", "values": [1.0, 2.0, 3.0]}],
        },
        timeout=30,
    )
    assert r.status_code == 400, f"Expected 400, got {r.status_code}"


def test_validation_unknown_dtype_returns_400(chronos_server):
    """Unknown dtype must return 400 (hardening fix)."""
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 8,
            "series": [
                {"id": "s0", "role": "target", "dtype": "bogus",
                 "values": [1.0, 2.0, 3.0]}
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, f"Expected 400, got {r.status_code}"


def test_validation_context_length_out_of_range_returns_400(chronos_server):
    """context_length < 1 or > 8192 must return 400 (hardening fix)."""
    _skip_if_absent()

    for cl in [0, 8193, -1]:
        r = requests.post(
            f"{chronos_server}/v1/forecast",
            json={
                "horizon":        8,
                "context_length": cl,
                "series": [{"id": "s0", "role": "target", "values": [1.0, 2.0]}],
            },
            timeout=30,
        )
        assert r.status_code == 400, (
            f"Expected 400 for context_length={cl}, got {r.status_code}"
        )


def test_empty_quantile_levels_returns_native21(chronos_server):
    """quantile_levels=[] must fall back to native-21 (not error)."""
    _skip_if_absent()

    series = [float(x) for x in np.sin(np.arange(32) / 6.0)]
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon":         8,
            "quantile_levels": [],
            "series": [{"id": "s0", "role": "target", "values": series}],
        },
        timeout=30,
    )
    assert r.status_code == 200, f"Empty quantile_levels should be OK; got {r.status_code}"
    body = r.json()
    ql   = body["quantile_levels"]
    assert len(ql) == 21, f"Expected native 21 quantiles, got {len(ql)}"


def test_chronos_status_with_model_loaded(chronos_server):
    """GET /v1/chronos/models/status must report model_loaded=true after startup."""
    _skip_if_absent()

    r = requests.get(f"{chronos_server}/v1/chronos/models/status", timeout=10)
    assert r.status_code == 200
    body = r.json()
    assert body.get("model_loaded") is True, (
        f"Expected model_loaded=true after --chronos-model startup; got {body}"
    )
    assert "model_path" in body
    assert "chronos-2.gguf" in body["model_path"]


# ---------------------------------------------------------------------------
# (e) Malformed scalar types → 400  (T0 carry-forward from Phase-4 review)
# ---------------------------------------------------------------------------

def test_malformed_string_in_values_returns_400(chronos_server):
    """A string element inside a numeric values[] array must return HTTP 400, not 500."""
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 8,
            "series": [
                {
                    "id": "s0",
                    "role": "target",
                    # "bad" is a string inside what should be a float array → type_error
                    "values": [1.0, 2.0, "bad", 4.0, 5.0],
                }
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"Expected 400 for string inside numeric values[], got {r.status_code}: {r.text[:300]}"
    )
    body = r.json()
    assert "error" in body, f"Expected 'error' key in 400 response; got {body}"


def test_multi_series_string_past_covariate_returns_400(chronos_server):
    """Multi-series request: clean target + past_covariate with a string element → 400.

    This test exercises the numeric-past guard at server-chronos.cpp:384.
    The single-series tests above hit the n_targets==1 pre-pass (line 229), which
    short-circuits before reaching line 384.  Here, n_targets==1 passes cleanly
    (the target series is valid), so the per-series loop reaches the past_covariate
    entry whose 'values' contains a string — triggering the line-384 guard.
    """
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 8,
            "series": [
                {
                    "id": "target_clean",
                    "role": "target",
                    # Clean target: n_targets==1 pre-pass succeeds, no string here.
                    "values": [1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0],
                    "group_id": 0,
                },
                {
                    "id": "cov_bad",
                    "role": "past_covariate",
                    # String element inside numeric values[] → type error at line 384.
                    "values": [0.5, 0.6, "not-a-number", 0.8, 0.9, 0.8, 0.7, 0.6],
                    "group_id": 0,
                },
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"Expected 400 for string in past_covariate values[], "
        f"got {r.status_code}: {r.text[:300]}"
    )
    body = r.json()
    assert "error" in body, f"Expected 'error' key in 400 response; got {body}"


def test_malformed_string_group_id_returns_400(chronos_server):
    """A string group_id (not an integer) must return HTTP 400, not 500."""
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 8,
            "series": [
                {
                    "id": "s0",
                    "role": "target",
                    "values": [1.0, 2.0, 3.0, 4.0, 5.0],
                    # group_id must be an integer; a string should → 400
                    "group_id": "not-an-int",
                }
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"Expected 400 for string group_id, got {r.status_code}: {r.text[:300]}"
    )
    body = r.json()
    assert "error" in body, f"Expected 'error' key in 400 response; got {body}"


# ---------------------------------------------------------------------------
# DoS / resource caps (server-side; mirror the client-side MAX_SERIES / MAX_TOTAL_CELLS)
# ---------------------------------------------------------------------------

def test_dos_cap_too_many_series_returns_400(chronos_server):
    """> 64 series must be rejected 400 (a direct API caller must be bounded)."""
    _skip_if_absent()
    series = [{"id": "t", "role": "target", "values": [1, 2, 3, 4]}]
    series += [{"id": f"c{i}", "role": "past_covariate", "values": [1, 2, 3, 4]} for i in range(64)]
    r = requests.post(f"{chronos_server}/v1/forecast",
                      json={"horizon": 2, "series": series}, timeout=30)
    assert r.status_code == 400, f"Expected 400 for 65 series, got {r.status_code}: {r.text[:300]}"
    # Assert the CAP message specifically — a different 400 must not false-pass.
    assert "too many series" in r.json()["error"]["message"].lower()


def test_dos_cap_exactly_64_series_accepted(chronos_server):
    """Exactly 64 series (the boundary) must be ACCEPTED — locks the off-by-one accept
    side (a `>= 64` regression would wrongly reject this and fail the test)."""
    _skip_if_absent()
    series = [{"id": "t", "role": "target", "values": [1, 2, 3, 4]}]
    series += [{"id": f"c{i}", "role": "past_covariate", "values": [1, 2, 3, 4]} for i in range(63)]
    assert len(series) == 64
    r = requests.post(f"{chronos_server}/v1/forecast",
                      json={"horizon": 2, "series": series}, timeout=60)
    assert r.status_code == 200, f"64 series should be accepted, got {r.status_code}: {r.text[:300]}"


def test_dos_cap_too_many_cells_returns_400(chronos_server):
    """Total series cells over 200000 must be rejected 400."""
    _skip_if_absent()
    series = [
        {"id": "t", "role": "target", "values": [1.0] * 100001},
        {"id": "c", "role": "past_covariate", "values": [1.0] * 100000},
    ]
    r = requests.post(f"{chronos_server}/v1/forecast",
                      json={"horizon": 2, "series": series}, timeout=30)
    assert r.status_code == 400, f"Expected 400 for oversized payload, got {r.status_code}: {r.text[:300]}"
    assert "exceed" in r.json()["error"]["message"].lower()


def test_dos_cap_exactly_max_cells_accepted(chronos_server):
    """Exactly 200000 cells (the boundary) must be ACCEPTED — locks the off-by-one
    accept side (a `>= 200000` regression would wrongly reject this)."""
    _skip_if_absent()
    series = [{"id": "t", "role": "target", "values": [1.0] * 200000}]
    r = requests.post(f"{chronos_server}/v1/forecast",
                      json={"horizon": 2, "series": series}, timeout=60)
    assert r.status_code == 200, f"200000 cells should be accepted, got {r.status_code}: {r.text[:300]}"


# ---------------------------------------------------------------------------
# HTTP-layer covariate / categorical / cross_learning (engine paths through the endpoint)
# ---------------------------------------------------------------------------

def _median(server: str, payload: dict, horizon: int) -> np.ndarray:
    r = requests.post(f"{server}/v1/forecast", json=payload, timeout=60)
    assert r.status_code == 200, f"forecast failed {r.status_code}: {r.text[:300]}"
    body = r.json()
    fc   = body["forecasts"][0]
    return _response_to_array(fc, body["quantile_levels"], horizon)[_NATIVE_Q.index(0.50)]


def test_http_future_covariate_requires_cross_learning(chronos_server):
    """Through POST /v1/forecast: a future_covariate only changes the target when it
    shares a group (cross_learning:true). In its own default (arange) group it is
    fully masked -> identical to a target-only forecast. This exercises the HTTP
    future-covariate dispatch AND locks the 'covariate-in-own-group has zero effect'
    semantic at the endpoint layer."""
    _skip_if_absent()
    H   = 3
    tgt = [10, 12, 11, 13, 12, 14, 13, 15, 14, 16, 15, 17]
    cov = [1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    fut = [9, 9, 9]
    target_only = {"horizon": H, "series": [{"id": "sales", "role": "target", "values": tgt}]}
    with_cov    = lambda cl: {
        "horizon": H, "cross_learning": cl,
        "series": [
            {"id": "sales", "role": "target", "values": tgt},
            {"id": "promo", "role": "future_covariate", "values": cov, "future": fut},
        ],
    }
    m_alone = _median(chronos_server, target_only, H)
    m_own   = _median(chronos_server, with_cov(False), H)   # covariate masked (own group)
    m_cross = _median(chronos_server, with_cov(True), H)    # covariate active (shared group)

    # Control: cross_learning on a LONE target (no covariate) must be a no-op — this
    # isolates the m_cross delta to the covariate itself, not to the cross_learning flag.
    target_only_cl = {"horizon": H, "cross_learning": True,
                      "series": [{"id": "sales", "role": "target", "values": tgt}]}
    m_alone_cl = _median(chronos_server, target_only_cl, H)
    assert np.allclose(m_alone, m_alone_cl, atol=1e-5), (
        f"cross_learning changed a lone-target forecast (should be a no-op): {m_alone} vs {m_alone_cl}")

    # Covariate in its own group: zero effect -> identical to target-only.
    assert np.allclose(m_alone, m_own, atol=1e-5), (
        f"covariate without cross_learning changed the forecast: {m_alone} vs {m_own}")
    # Covariate in a shared group: it actually moves the forecast (and since cross_learning
    # alone is a no-op above, the delta is attributable to the covariate).
    assert not np.allclose(m_alone, m_cross, atol=1e-3), (
        f"cross_learning covariate had no effect: {m_alone} vs {m_cross}")


def test_http_categorical_covariate_forecast(chronos_server):
    """A categorical (string-labelled) future_covariate is accepted and forecast over
    the HTTP API (dtype:categorical, string values + future), with cross_learning so
    it is in-group. Asserts a structurally valid, finite forecast."""
    _skip_if_absent()
    H = 2
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": H, "cross_learning": True,
            "series": [
                {"id": "sales", "role": "target", "values": [100, 110, 105, 120]},
                {"id": "weekday", "role": "future_covariate", "dtype": "categorical",
                 "values": ["Mon", "Tue", "Wed", "Thu"], "future": ["Fri", "Sat"]},
            ],
        },
        timeout=60,
    )
    assert r.status_code == 200, f"categorical forecast failed {r.status_code}: {r.text[:300]}"
    body = r.json()
    assert len(body["forecasts"]) == 1
    fc = body["forecasts"][0]
    assert fc["id"] == "sales"  # covariate row excluded; target id returned
    med = _response_to_array(fc, body["quantile_levels"], H)[_NATIVE_Q.index(0.50)]
    assert np.all(np.isfinite(med)), f"non-finite categorical forecast median: {med}"


# ---------------------------------------------------------------------------
# Concurrency / single-flight (per-ctx mutex serializes; concurrent => 503)
# ---------------------------------------------------------------------------

def test_concurrent_forecasts_single_flight(chronos_server):
    """The per-ctx mutex serializes forecasts: a request arriving while another is in
    flight is fast-rejected 503 'forecast in progress'. Fire N concurrent forecasts and
    assert at least one succeeds, at least one is 503-rejected, NONE error 500, every
    503 carries a structured error, and a successful response is numerically valid."""
    _skip_if_absent()
    N = 8
    # Heavy-ish request so the in-flight window reliably overlaps the others.
    series = [{"id": f"s{i}", "role": "target",
               "values": [float((i * 7 + j) % 50) for j in range(400)]} for i in range(6)]
    payload = {"horizon": 256, "cross_learning": True, "series": series}

    def fire(_):
        r = requests.post(f"{chronos_server}/v1/forecast", json=payload, timeout=120)
        return r.status_code, r

    with ThreadPoolExecutor(max_workers=N) as ex:
        results = list(ex.map(fire, range(N)))

    codes = Counter(code for code, _ in results)
    assert codes.get(500, 0) == 0, f"a concurrent forecast 500'd: {dict(codes)}"
    assert codes.get(200, 0) >= 1, f"no forecast succeeded under concurrency: {dict(codes)}"
    assert codes.get(503, 0) >= 1, f"single-flight 503 never triggered: {dict(codes)}"
    # Every non-200 must be a clean 503 with a structured error body.
    for code, r in results:
        if code != 200:
            assert code == 503, f"unexpected status under concurrency: {code}: {r.text[:200]}"
            assert "error" in r.json()
    # A successful response is structurally + numerically valid.
    ok = next(r for code, r in results if code == 200)
    body = ok.json()
    assert len(body["quantile_levels"]) == 21
    fc = body["forecasts"][0]
    med = _response_to_array(fc, body["quantile_levels"], body["horizon"])[_NATIVE_Q.index(0.50)]
    assert np.all(np.isfinite(med))


# ---------------------------------------------------------------------------
# Torture-round-1 fixes: blockers 1, 3, 4, 5
# ---------------------------------------------------------------------------

def test_all_null_target_returns_400(chronos_server):
    """Fix 1: A target series whose every value is null must return 400 before
    the engine is called, with a message that names the series and says
    'no observed values'.
    """
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 4,
            "series": [
                {"id": "broken_target", "role": "target",
                 "values": [None, None, None, None, None]},
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"All-null target must return 400, got {r.status_code}: {r.text[:400]}"
    )
    body = r.json()
    assert "error" in body
    msg = body["error"]["message"].lower()
    # Must name the series and say "no observed values" (or equivalent phrasing)
    assert "broken_target" in msg, (
        f"Error message should name the series; got: {body['error']['message']!r}"
    )
    assert "no observed" in msg or "all null" in msg or "all nan" in msg or "no finite" in msg, (
        f"Error message should describe zero-observed constraint; got: {body['error']['message']!r}"
    )


def test_all_nan_target_via_numbers_returns_400(chronos_server):
    """Fix 1 (variant): A numeric target where every value is a JSON null is
    equivalent to all-NaN and must be rejected 400.  Same check, different label.
    """
    _skip_if_absent()

    # JSON nulls decode to NaN via the server's float conversion
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "series": [
                {"id": "all_nan_series", "role": "target",
                 "values": [None, None, None, None]},
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"All-NaN (null) target must return 400, got {r.status_code}: {r.text[:400]}"
    )
    assert "error" in r.json()


# ---------------------------------------------------------------------------
# Torture-round-4 fixes
# ---------------------------------------------------------------------------

def test_all_null_categorical_target_returns_400(chronos_server):
    """Round-4 MEDIUM: a categorical (dtype:"categorical") target whose every
    value is null/absent has no observed category and must be rejected 400 —
    the same contract as the numeric all-null target.

    Before the fix, the all-null-target guard lived inside the numeric
    `v.is_number()` branch, so a categorical all-null target skipped it and
    returned HTTP 200 with a garbage forecast.

    REPRO: curl -X POST /v1/forecast -d '{"horizon":4,"series":[
      {"id":"c","role":"target","dtype":"categorical",
       "values":[null,null,null,null,null,null]}]}'
    """
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 4,
            "series": [
                {"id": "cat_broken", "role": "target", "dtype": "categorical",
                 "values": [None, None, None, None, None, None]},
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"All-null categorical target must return 400, got {r.status_code}: {r.text[:400]}"
    )
    body = r.json()
    assert "error" in body
    msg = body["error"]["message"].lower()
    assert "cat_broken" in msg, (
        f"Error message should name the series; got: {body['error']['message']!r}"
    )
    assert "no observed" in msg or "all null" in msg or "all nan" in msg or "no finite" in msg, (
        f"Error message should describe zero-observed constraint; got: {body['error']['message']!r}"
    )


def test_nonfinite_covariate_message_names_role(chronos_server):
    """Round-4 LOW: the isfinite rejection message hardcoded "target series" for
    every role.  A non-finite value in a past_covariate must be reported as a
    past_covariate, and a non-finite value in a 'future' array as a future
    array of that series — not mislabeled "target series".
    """
    _skip_if_absent()

    # past_covariate 'values' with 1e300 → message must say past_covariate.
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "series": [
                {"id": "cov", "role": "past_covariate",
                 "values": [1.0, 2.0, 1e300, 4.0, 5.0, 6.0]},
                {"id": "t", "role": "target",
                 "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"Expected 400 for 1e300 in past_covariate, got {r.status_code}: {r.text[:400]}"
    )
    msg = r.json()["error"]["message"]
    assert "past_covariate" in msg, (
        f"Message should name role 'past_covariate', not 'target'; got: {msg!r}"
    )
    assert "target series" not in msg, (
        f"Message must not mislabel a past_covariate as 'target series'; got: {msg!r}"
    )
    assert "cov" in msg, f"Message should name series 'cov'; got: {msg!r}"

    # future array with 1e300 → message must say 'future array of series'.
    r2 = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "series": [
                {"id": "fc", "role": "future_covariate",
                 "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                 "future": [1e300, 2.0, 3.0]},
                {"id": "t2", "role": "target",
                 "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]},
            ],
        },
        timeout=30,
    )
    assert r2.status_code == 400, (
        f"Expected 400 for 1e300 in future[], got {r2.status_code}: {r2.text[:400]}"
    )
    msg2 = r2.json()["error"]["message"]
    assert "future array" in msg2, (
        f"Message should say 'future array of series'; got: {msg2!r}"
    )
    assert "fc" in msg2, f"Message should name series 'fc'; got: {msg2!r}"

    # Target 'values' with 1e300 → message must still say 'target series'.
    r3 = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "series": [
                {"id": "tgt", "role": "target",
                 "values": [1.0, 2.0, 1e300, 4.0, 5.0, 6.0]},
            ],
        },
        timeout=30,
    )
    assert r3.status_code == 400, (
        f"Expected 400 for 1e300 in target values, got {r3.status_code}: {r3.text[:400]}"
    )
    msg3 = r3.json()["error"]["message"]
    assert "target series" in msg3, (
        f"Target non-finite message should keep 'target series' wording; got: {msg3!r}"
    )


def test_quantile_values_monotone_per_horizon_step(chronos_server):
    """Fix 3: Isotonic sort — for each horizon step, quantile values must be
    non-decreasing across quantile levels (no crossing).

    Uses a split-discontinuity-style series (flat then jump) to provoke
    potential crossings.  The response must satisfy q_i <= q_{i+1} for every
    (series, horizon-step) after isotonic post-processing.
    """
    _skip_if_absent()

    # Flat values then a jump — known to provoke quantile crossing in Chronos.
    values = [1.0] * 50 + [100.0] * 50

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 12,
            "series": [{"id": "jump", "role": "target", "values": values}],
        },
        timeout=60,
    )
    assert r.status_code == 200, f"forecast failed {r.status_code}: {r.text[:300]}"
    body = r.json()

    ql   = body["quantile_levels"]   # should be 21 native levels
    fc   = body["forecasts"][0]
    H    = body["horizon"]
    n_q  = len(ql)

    pred = _response_to_array(fc, ql, H)   # (n_q, H)

    crossings = 0
    for h in range(H):
        for qi in range(n_q - 1):
            if pred[qi, h] > pred[qi + 1, h] + 1e-6:
                crossings += 1

    assert crossings == 0, (
        f"Quantile crossing detected: {crossings} crossing(s) across {n_q} levels x {H} steps.\n"
        f"q levels: {ql}\n"
        f"pred[:,0]: {pred[:, 0].tolist()}"
    )


def test_near_duplicate_quantile_levels_returns_400(chronos_server):
    """Fix 4: quantile_levels entries that collapse to the same %.4g key
    (e.g. 0.50001 and 0.50002 both format to '0.5') must be rejected 400
    with a message mentioning 'duplicate' or 'near-duplicate'.
    """
    _skip_if_absent()

    # 0.50001 and 0.50002 both format via %.4g as "0.5001" (4 significant digits),
    # and 0.5 formats as "0.5".  All three collide.
    near_dup_cases = [
        [0.1, 0.5, 0.50001],     # 0.5 and 0.50001 → "0.5" vs "0.5"? Let's see: 0.50001 → "0.5"
        [0.1, 0.50001, 0.50002], # 0.50001 → "0.5", 0.50002 → "0.5"
    ]

    for levels in near_dup_cases:
        r = requests.post(
            f"{chronos_server}/v1/forecast",
            json={
                "horizon": 4,
                "quantile_levels": levels,
                "series": [{"id": "s0", "role": "target", "values": [1.0, 2.0, 3.0]}],
            },
            timeout=30,
        )
        assert r.status_code == 400, (
            f"Near-duplicate levels {levels!r} must return 400, "
            f"got {r.status_code}: {r.text[:400]}"
        )
        body = r.json()
        assert "error" in body
        msg = body["error"]["message"].lower()
        assert "duplicate" in msg or "near-duplicate" in msg or "collision" in msg, (
            f"Error message should mention duplicate/near-duplicate; "
            f"got: {body['error']['message']!r}"
        )


def test_role_typo_returns_unknown_role_error(chronos_server):
    """Fix 5: Role-validation ordering — a series with an unknown role (e.g.
    'Target' with capital T) must return 400 'Unknown role' BEFORE the
    'must contain at least one target' check fires.

    Before the fix, the target-count pre-pass counted role='Target' as 0
    targets (parse_role returns -1), so n_targets==0 triggered the generic
    'must contain at least one target' error instead of the accurate
    'Unknown role' error.
    """
    _skip_if_absent()

    typo_cases = [
        "Target",           # capital T
        "TARGET",           # all caps
        "tArGeT",           # mixed case
        "past_Covariate",   # partial caps
        "Future",           # alias capital
    ]

    for bad_role in typo_cases:
        r = requests.post(
            f"{chronos_server}/v1/forecast",
            json={
                "horizon": 4,
                "series": [
                    {"id": f"s_{bad_role}", "role": bad_role,
                     "values": [1.0, 2.0, 3.0, 4.0]},
                ],
            },
            timeout=30,
        )
        assert r.status_code == 400, (
            f"Unknown role '{bad_role}' must return 400, got {r.status_code}: {r.text[:300]}"
        )
        body = r.json()
        assert "error" in body
        msg = body["error"]["message"].lower()
        # Must say "unknown role" (not "must contain at least one target")
        assert "unknown role" in msg, (
            f"Expected 'Unknown role' error for role={bad_role!r}; "
            f"got: {body['error']['message']!r}"
        )
        # Must name the bad role value
        assert bad_role.lower() in msg or bad_role in body["error"]["message"], (
            f"Error message should include the bad role value '{bad_role}'; "
            f"got: {body['error']['message']!r}"
        )


# ---------------------------------------------------------------------------
# Torture-round-2 fixes
# ---------------------------------------------------------------------------

def test_unsorted_quantile_levels_correctly_labeled(chronos_server):
    """Round-1 critical regression: isotonic sort must preserve the label→value
    mapping regardless of the ORDER the user sends quantile_levels.

    For any permutation of [0.05, 0.5, 0.95] the response must satisfy:
       q['0.05'] <= q['0.5'] <= q['0.95']
    (i.e., the LABEL always carries its correct, monotone quantile value).

    Before the fix the sort rearranged VALUES in positional order, so
    quantile_levels=[0.5, 0.05, 0.95] returned q0.05 > q0.5 (inverted labels).
    """
    _skip_if_absent()

    # All meaningful permutations of three ascending levels
    permutations = [
        [0.05, 0.5, 0.95],   # ascending (baseline — must still work)
        [0.5, 0.05, 0.95],   # median-first (repro from task brief)
        [0.95, 0.5, 0.05],   # descending
        [0.95, 0.05, 0.5],   # arbitrary
        [0.5, 0.95, 0.05],   # arbitrary
    ]

    # Use the same series as the task repro
    series_vals = list(range(20))

    for perm in permutations:
        r = requests.post(
            f"{chronos_server}/v1/forecast",
            json={
                "horizon": 1,
                "quantile_levels": perm,
                "series": [{"id": "s", "values": series_vals}],
            },
            timeout=30,
        )
        assert r.status_code == 200, (
            f"levels={perm} → {r.status_code}: {r.text[:300]}"
        )
        body = r.json()
        fc = body["forecasts"][0]
        q = fc["quantiles"]

        v05  = q[_quantile_key(0.05)][0]
        v50  = q[_quantile_key(0.5)][0]
        v95  = q[_quantile_key(0.95)][0]

        assert v05 is not None and v50 is not None and v95 is not None, (
            f"levels={perm}: got null quantile values: q0.05={v05} q0.5={v50} q0.95={v95}"
        )
        assert v05 <= v50, (
            f"levels={perm}: q0.05={v05} > q0.5={v50} — label/value inversion bug "
            f"(isotonic sort scattered values to wrong label slots)"
        )
        assert v50 <= v95, (
            f"levels={perm}: q0.5={v50} > q0.95={v95} — label/value inversion bug"
        )


def test_nonfinite_value_in_target_returns_400(chronos_server):
    """Round-2 medium 1: a numeric value that overflows to inf on float32
    (e.g. 1e300) must be rejected 400 with a message naming the series and
    the index, not silently poison the forecast to all-null.
    """
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 4,
            "series": [
                {
                    "id": "poison_series",
                    "role": "target",
                    # 1e300 overflows to inf when cast to float32
                    "values": [1.0, 2.0, 3.0, 1e300, 5.0],
                }
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"Expected 400 for non-finite value (1e300), got {r.status_code}: {r.text[:400]}"
    )
    body = r.json()
    assert "error" in body
    msg = body["error"]["message"].lower()
    assert "poison_series" in msg or "non-finite" in msg or "inf" in msg, (
        f"Error message should mention the series or the non-finite issue; "
        f"got: {body['error']['message']!r}"
    )
    # Must also reject negative overflow (-1e300)
    r2 = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 2,
            "series": [
                {"id": "neg_inf_series", "role": "target",
                 "values": [1.0, -1e300, 3.0]},
            ],
        },
        timeout=30,
    )
    assert r2.status_code == 400, (
        f"Expected 400 for -1e300 (negative overflow), got {r2.status_code}: {r2.text[:300]}"
    )


def test_context_length_string_type_returns_400(chronos_server):
    """Round-2 medium 2: a 'context_length' field whose value is a JSON string
    (rather than an integer) must return 400, not silently use the default.
    """
    _skip_if_absent()

    for bad_val in ["512", "2048", "not-a-number"]:
        r = requests.post(
            f"{chronos_server}/v1/forecast",
            json={
                "horizon": 4,
                "context_length": bad_val,
                "series": [{"id": "s", "role": "target", "values": [1.0, 2.0, 3.0]}],
            },
            timeout=30,
        )
        assert r.status_code == 400, (
            f"Expected 400 for context_length={bad_val!r} (string), "
            f"got {r.status_code}: {r.text[:300]}"
        )
        body = r.json()
        assert "error" in body
        msg = body["error"]["message"].lower()
        assert "context_length" in msg or "integer" in msg, (
            f"Error should mention 'context_length' or 'integer'; "
            f"got: {body['error']['message']!r}"
        )


# ---------------------------------------------------------------------------
# Torture-round-3 fixes
# ---------------------------------------------------------------------------

def test_nonfinite_value_in_future_covariate_returns_400(chronos_server):
    """Round-3 HIGH 1: a numeric value that overflows to inf on float32 (e.g.
    1e300) inside a 'future' covariate array must be rejected with HTTP 400,
    NOT silently null-poison the entire forecast (HTTP 200, all-null mean +
    quantiles).

    The 'values' parse loop already rejects inf; the 'future' array parse loop
    was missing the symmetric isfinite check.

    REPRO: curl -X POST /v1/forecast -d '{"horizon":3,"series":[
      {"id":"c","values":[1,2,3,4,5,6],"role":"future_covariate","future":[1e300,1e300,1e300]},
      {"id":"t","values":[1,2,3,4,5,6]}]}'
    Before fix: HTTP 200, all-null quantiles + mean (inf poisons normalization).
    After fix:  HTTP 400, error message naming the series id and index.
    """
    _skip_if_absent()

    # Positive overflow: 1e300 → inf on float32
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "series": [
                {
                    "id": "c",
                    "role": "future_covariate",
                    "values": [1, 2, 3, 4, 5, 6],
                    "future": [1e300, 1e300, 1e300],
                },
                {
                    "id": "t",
                    "values": [1, 2, 3, 4, 5, 6],
                },
            ],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"Expected 400 for 1e300 in future[] (overflows to inf on float32), "
        f"got {r.status_code}: {r.text[:400]}"
    )
    body = r.json()
    assert "error" in body, f"Expected 'error' key in 400 body; got {body}"
    msg = body["error"]["message"]
    # Must name the series id and say something about non-finite / inf
    assert "c" in msg or "non-finite" in msg.lower() or "inf" in msg.lower(), (
        f"Error message should name series 'c' or mention non-finite/inf; got: {msg!r}"
    )

    # Negative overflow: -1e300 → -inf on float32
    r2 = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "series": [
                {
                    "id": "neg_future",
                    "role": "future_covariate",
                    "values": [1, 2, 3, 4, 5, 6],
                    "future": [-1e300, 0, 0],
                },
                {
                    "id": "t2",
                    "values": [1, 2, 3, 4, 5, 6],
                },
            ],
        },
        timeout=30,
    )
    assert r2.status_code == 400, (
        f"Expected 400 for -1e300 in future[] (overflows to -inf), "
        f"got {r2.status_code}: {r2.text[:300]}"
    )

    # Null in future[] must still be ALLOWED (→ NaN missing-value path)
    r3 = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "cross_learning": True,
            "series": [
                {
                    "id": "c_null",
                    "role": "future_covariate",
                    "values": [1, 2, 3, 4, 5, 6],
                    "future": [None, 2.0, 3.0],
                },
                {
                    "id": "t3",
                    "role": "target",
                    "values": [1, 2, 3, 4, 5, 6],
                },
            ],
        },
        timeout=60,
    )
    assert r3.status_code == 200, (
        f"null in future[] must be accepted (→ NaN missing-value); "
        f"got {r3.status_code}: {r3.text[:300]}"
    )


# ---------------------------------------------------------------------------
# Torture-round-3: opt-in forecast robustness flags
#   robust_scaling  — winsorize inputs (median/MAD 5-sigma clamp) before engine
#   non_negative    — floor final forecast outputs at 0 after isotonic sort
# Both default OFF; OFF must be byte-identical to a request without the flags.
# ---------------------------------------------------------------------------

def _median_row(body: dict) -> np.ndarray:
    """Return the q=0.50 median row of forecast 0 as an ndarray."""
    fc = body["forecasts"][0]
    return _response_to_array(fc, body["quantile_levels"], body["horizon"])[
        _NATIVE_Q.index(0.50)
    ]


def test_robust_scaling_off_is_absurd_on_is_bounded(chronos_server):
    """A single finite 1e12 outlier among values in the 90s blows the forecast to
    an absurd scale via instance-normalization. robust_scaling:true winsorizes the
    input (median/MAD 5-sigma clamp) so the forecast stays near the ~90 level.
    OFF must remain absurd (unchanged engine behaviour)."""
    _skip_if_absent()

    rng = np.random.default_rng(0)
    base = (90.0 + rng.standard_normal(120) * 2.0).astype(np.float32)
    base[60] = 1e12  # single finite outlier tick
    series = base.tolist()

    def forecast(extra):
        payload = {"horizon": 24, "series": [{"id": "s0", "role": "target",
                                              "values": series}]}
        payload.update(extra)
        r = requests.post(f"{chronos_server}/v1/forecast", json=payload, timeout=120)
        assert r.status_code == 200, f"{extra} -> {r.status_code}: {r.text[:300]}"
        return _median_row(r.json())

    med_off = forecast({})
    med_off2 = forecast({"robust_scaling": False})
    med_on = forecast({"robust_scaling": True})

    # OFF (absent) and OFF (explicit false) must be identical + absurdly large.
    assert np.array_equal(med_off, med_off2), "robust_scaling:false changed output"
    off_scale = float(np.max(np.abs(med_off)))
    print(f"\n[robust_scaling] off_scale={off_scale:.4e}")
    assert off_scale > 1e5, (
        f"expected absurd forecast with flag OFF (1e12 outlier), got max|med|={off_scale:.4e}"
    )

    # ON: winsorized → forecast bounded near the ~90 level (finite, no blow-up).
    on_scale = float(np.max(np.abs(med_on)))
    print(f"[robust_scaling] on_scale={on_scale:.4e}")
    assert np.all(np.isfinite(med_on)), f"non-finite forecast with robust_scaling: {med_on}"
    assert on_scale < 1000.0, (
        f"robust_scaling:true should tame the forecast near ~90; got max|med|={on_scale:.4e}"
    )
    assert on_scale < off_scale / 100.0, (
        f"robust_scaling:true should be dramatically smaller than OFF; "
        f"on={on_scale:.4e} off={off_scale:.4e}"
    )


def test_non_negative_off_may_go_negative_on_floors_at_zero(chronos_server):
    """A steeply declining series forecasts negative medians. non_negative:true floors
    every forecast output (median + quantiles + mean) at 0 AFTER the isotonic sort so
    monotonicity is preserved. OFF must remain unchanged (may go negative)."""
    _skip_if_absent()

    # Steep linear decline ending just above zero → extrapolates negative.
    series = [float(200 - 2 * i) for i in range(100)]  # 200 -> 2

    def forecast(extra):
        payload = {"horizon": 48, "series": [{"id": "s0", "role": "target",
                                              "values": series}]}
        payload.update(extra)
        r = requests.post(f"{chronos_server}/v1/forecast", json=payload, timeout=120)
        assert r.status_code == 200, f"{extra} -> {r.status_code}: {r.text[:300]}"
        return r.json()

    off = forecast({})
    off2 = forecast({"non_negative": False})
    on = forecast({"non_negative": True})

    med_off = _median_row(off)
    med_off2 = _median_row(off2)
    assert np.array_equal(med_off, med_off2), "non_negative:false changed output"

    print(f"\n[non_negative] off min median={float(np.min(med_off)):.4f}")
    assert float(np.min(med_off)) < 0.0, (
        f"expected a negative median with flag OFF on a declining series; "
        f"min={float(np.min(med_off)):.4f}"
    )

    # ON: every quantile column AND the mean must be floored at 0.
    fc_on = on["forecasts"][0]
    all_q = _response_to_array(fc_on, on["quantile_levels"], on["horizon"])  # (n_q, H)
    assert np.nanmin(all_q) >= 0.0, (
        f"non_negative:true left a negative quantile value: min={np.nanmin(all_q):.4f}"
    )
    mean_on = np.array(fc_on["mean"], dtype=np.float32)
    assert np.nanmin(mean_on) >= 0.0, (
        f"non_negative:true left a negative mean value: min={np.nanmin(mean_on):.4f}"
    )

    # Monotonicity across levels must survive the floor (no crossing after clamp).
    H = on["horizon"]
    for h in range(H):
        col = all_q[:, h]
        assert np.all(np.diff(col) >= -1e-6), (
            f"non_negative broke isotonic order at step {h}: {col.tolist()}"
        )


def test_robustness_flags_off_are_byte_identical(chronos_server):
    """Parity guard: a normal series with both flags explicitly OFF must return
    quantiles + mean byte-identical to the same request with the flags absent.
    This locks the 'default off => reference-parity-equivalent' contract."""
    _skip_if_absent()

    series = np.sin(np.arange(200) / 6.0).astype(np.float32).tolist()
    base = {"horizon": 32, "series": [{"id": "s0", "role": "target", "values": series}]}

    r_absent = requests.post(f"{chronos_server}/v1/forecast", json=base, timeout=120)
    r_flags = requests.post(
        f"{chronos_server}/v1/forecast",
        json={**base, "robust_scaling": False, "non_negative": False},
        timeout=120,
    )
    assert r_absent.status_code == 200 and r_flags.status_code == 200

    fc_a = r_absent.json()["forecasts"][0]
    fc_b = r_flags.json()["forecasts"][0]
    assert fc_a["quantiles"] == fc_b["quantiles"], (
        "flags-OFF quantiles diverged from flags-absent (parity broken)"
    )
    assert fc_a["mean"] == fc_b["mean"], (
        "flags-OFF mean diverged from flags-absent (parity broken)"
    )


def test_robustness_flags_reject_non_bool(chronos_server):
    """Both flags must 400 when present-but-not-bool (mirroring bool parsing)."""
    _skip_if_absent()

    for flag in ("robust_scaling", "non_negative"):
        for bad in ("yes", 1, [True]):
            r = requests.post(
                f"{chronos_server}/v1/forecast",
                json={
                    "horizon": 4,
                    flag: bad,
                    "series": [{"id": "s0", "role": "target", "values": [1.0, 2.0, 3.0]}],
                },
                timeout=30,
            )
            assert r.status_code == 400, (
                f"{flag}={bad!r} (non-bool) must return 400, got {r.status_code}: {r.text[:200]}"
            )
            assert flag in r.json()["error"]["message"]


# ---------------------------------------------------------------------------
# Torture-round-5 fixes
# ---------------------------------------------------------------------------

def test_robust_scaling_flat_series_lone_spike_is_bounded(chronos_server):
    """Round-5 HIGH: the robust_scaling MAD==0 fallback must genuinely contain a
    lone outlier. A flat halted series (39x $50 + one 5000 tick) has MAD==0 (>=50%
    identical values), so the old [p1,p99] fallback interpolated p99 TOWARD the
    5000 spike — the clamp failed and the forecast still exploded (~q0.95 ~5e4)
    WITH robust_scaling:true. The IQR / absolute-band fallback must clamp the lone
    spike to ~50 so the forecast stays near the flat level."""
    _skip_if_absent()

    series = [50.0] * 39 + [5000.0]  # flat halted level + one lone spike
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 8,
            "robust_scaling": True,
            "series": [{"id": "flat", "role": "target", "values": series}],
        },
        timeout=120,
    )
    assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
    body = r.json()
    fc   = body["forecasts"][0]
    pred = _response_to_array(fc, body["quantile_levels"], body["horizon"])  # (21, H)
    assert np.all(np.isfinite(pred)), f"non-finite forecast with robust_scaling: {pred}"

    q95 = pred[_NATIVE_Q.index(0.95)]
    q95_max = float(np.max(q95))
    print(f"\n[robust_scaling MAD=0] q0.95 max={q95_max:.2f} (was ~51198 with p99 fallback)")
    # Was ~51198 with the broken p99 fallback; must now sit near the flat ~50 level.
    assert q95_max < 200.0, (
        f"robust_scaling MAD==0 fallback failed to contain the lone 5000 spike: "
        f"q0.95 max={q95_max:.1f} (expected ~50)"
    )


def test_single_categorical_target_accepted(chronos_server):
    """Round-5 MEDIUM: a single dtype:'categorical' target with string values must
    NOT be rejected with the numeric 'entries must be numbers or null' error. The
    single-target numeric pre-pass assumed numeric values; the SAME categorical
    data as 2+ targets is accepted, so a single categorical target must be handled
    consistently."""
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "series": [
                {"id": "cat", "role": "target", "dtype": "categorical",
                 "values": ["a", "b", "a", "c", "b", "a", "c", "a"]},
            ],
        },
        timeout=60,
    )
    assert r.status_code == 200, (
        f"single categorical target must be accepted (not 400'd with the numeric "
        f"message); got {r.status_code}: {r.text[:400]}"
    )
    body = r.json()
    assert len(body["forecasts"]) == 1, f"expected 1 forecast, got {len(body['forecasts'])}"
    assert body["forecasts"][0]["id"] == "cat"


# ---------------------------------------------------------------------------
# Torture-round-7 fixes
# ---------------------------------------------------------------------------

# ── FIX 1: response amplification — quantile_levels count + output-cell cap ──

def test_quantile_levels_129_rejected(chronos_server):
    """Round-7 MEDIUM: quantile_levels count is unbounded — 129 distinct levels
    must be rejected with a 400 naming the 128-level cap (response-amplification
    guard; 4000 levels x horizon 1024 forced a 78MB response)."""
    _skip_if_absent()

    levels = [(i + 1) / 130.0 for i in range(129)]
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 4,
            "quantile_levels": levels,
            "series": [{"id": "s", "role": "target",
                        "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]}],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"129 quantile levels must return 400, got {r.status_code}: {r.text[:300]}"
    )
    msg = r.json()["error"]["message"]
    assert "128" in msg and "quantile_levels" in msg, (
        f"error must name the 128-level cap; got: {msg!r}"
    )


def test_quantile_levels_4000_rejected(chronos_server):
    """Round-7 MEDIUM: the original amplification repro — 4000 levels must hit
    the count guard (not the near-duplicate guard, not a 78MB 200 response)."""
    _skip_if_absent()

    levels = [i / 4000.0 for i in range(4000)]
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 1024,
            "quantile_levels": levels,
            "series": [{"id": "s", "role": "target",
                        "values": [float(v) for v in range(32)]}],
        },
        timeout=30,
    )
    assert r.status_code == 400, (
        f"4000 quantile levels must return 400, got {r.status_code} "
        f"({len(r.content)} bytes)"
    )
    msg = r.json()["error"]["message"]
    assert "128" in msg, f"error must name the 128-level cap; got: {msg!r}"


def test_output_cells_native_64x21x1024_accepted(chronos_server):
    """Round-7 guard calibration: the largest legitimate native-21 request —
    64 targets x 21 native levels x horizon 1024 = 1,376,256 output cells —
    must still pass (stays under the 2,000,000-cell cap)."""
    _skip_if_absent()

    series = [{"id": f"s{i}", "role": "target",
               "values": [float(10 + (i + t) % 7) for t in range(32)]}
              for i in range(64)]
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={"horizon": 1024, "series": series},
        timeout=300,
    )
    assert r.status_code == 200, (
        f"64 targets x native-21 x horizon 1024 must stay accepted; "
        f"got {r.status_code}: {r.text[:300]}"
    )
    body = r.json()
    assert len(body["forecasts"]) == 64
    assert len(body["quantile_levels"]) == 21
    assert len(body["forecasts"][0]["mean"]) == 1024


def test_output_cells_custom_levels_over_cap_rejected(chronos_server):
    """Round-7 MEDIUM: a custom-levels combination crossing the 2,000,000
    output-cell cap (16 targets x 128 levels x horizon 1024 = 2,097,152) must
    400 with a message naming the product and the cap."""
    _skip_if_absent()

    levels = [(i + 1) / 130.0 for i in range(128)]  # 128 distinct %.4g keys
    series = [{"id": f"s{i}", "role": "target",
               "values": [float(10 + (i + t) % 7) for t in range(32)]}
              for i in range(16)]
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={"horizon": 1024, "quantile_levels": levels, "series": series},
        timeout=30,
    )
    assert r.status_code == 400, (
        f"16 targets x 128 levels x horizon 1024 (=2,097,152 cells) must 400; "
        f"got {r.status_code} ({len(r.content)} bytes)"
    )
    msg = r.json()["error"]["message"]
    assert "2097152" in msg and "2000000" in msg, (
        f"error must name the cell product and the 2000000 cap; got: {msg!r}"
    )


# ── FIX 3: robust_scaling outlier-isolation gate ─────────────────────────────

def test_robust_scaling_lone_mid_spike_still_clamped(chronos_server):
    """Round-7 isolation gate must NOT regress the core contract: a lone
    mid-series 1e6 spike in a noisy ~90 base (MAD>0 path, 1 out-of-band point
    <= max(1, 5% of n)) is still winsorized — the forecast stays near ~90."""
    _skip_if_absent()

    # Deterministic 'noise' (sin mixture) so the outlier count is stable.
    series = [90.0 + 2.0 * np.sin(t * 1.7) + 1.3 * np.sin(t * 0.37)
              for t in range(120)]
    series[60] = 1e6  # lone bad tick
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={"horizon": 8, "robust_scaling": True,
              "series": [{"id": "n", "role": "target", "values": series}]},
        timeout=120,
    )
    assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
    med = _median_row(r.json())
    assert np.all(np.isfinite(med)), f"non-finite forecast: {med}"
    assert np.all(np.abs(med - 90.0) < 30.0), (
        f"lone 1e6 spike must still be clamped (forecast near ~90); got {med}"
    )


def test_robust_scaling_binary_event_covariate_not_flattened(chronos_server):
    """Round-7 HIGH: a sparse event covariate (16 event bars in 272, ~5.9% of
    the window) hits the MAD=0/IQR=0 tight-band fallback, which clamped every
    event to a ±1e-6 constant — destroying the event *intensity* signal. The
    isolation gate must SKIP winsorization when >5% of finite points are
    out-of-band (they are signal, not outliers).

    Strongest cheap assertion: with the gate, robust_scaling:true leaves the
    covariate (and the clean target) untouched, so the forecast is EXACTLY the
    flag-off forecast. Under the old collapse the forecasts diverged.

    NOTE the covariate is graded {0,1,2} (event + intensity), not pure {0,1}:
    a 2-point series is affine-equivalent after per-series instance
    normalization, so the old clamp was coincidentally harmless for pure
    binary; >=3 distinct values expose the collapse (1 and 2 both clamp to
    the same band edge)."""
    _skip_if_absent()

    tgt = [100.0 + 5.0 * np.sin(t / 6.0) for t in range(272)]
    cov = [0.0] * 272
    for i in range(8):
        cov[i * 30 + 5]  = 1.0   # 8 ordinary events
        cov[i * 30 + 20] = 2.0   # 8 high-intensity events
    fut = [0.0] * 16
    fut[3], fut[9] = 1.0, 2.0

    base = {"horizon": 16, "cross_learning": True,
            "series": [{"id": "t", "role": "target", "values": tgt},
                       {"id": "ev", "role": "future_covariate",
                        "values": cov, "future": fut}]}

    r_off = requests.post(f"{chronos_server}/v1/forecast", json=base, timeout=120)
    r_on = requests.post(f"{chronos_server}/v1/forecast",
                         json={**base, "robust_scaling": True}, timeout=120)
    assert r_off.status_code == 200 and r_on.status_code == 200

    assert r_on.json()["forecasts"] == r_off.json()["forecasts"], (
        "robust_scaling flattened the sparse event covariate (or clamped the "
        "clean target): with the isolation gate the forecast must be exactly "
        "the flag-off forecast"
    )

    # And the covariate keeps a real effect on the forecast with the flag ON:
    # zeroing its known future must still move the median.
    zf = {**base, "robust_scaling": True,
          "series": [base["series"][0],
                     {**base["series"][1], "future": [0.0] * 16}]}
    r_zf = requests.post(f"{chronos_server}/v1/forecast", json=zf, timeout=120)
    assert r_zf.status_code == 200
    m_on = _median_row(r_on.json())
    m_zf = _median_row(r_zf.json())
    assert float(np.max(np.abs(m_on - m_zf))) > 0.01, (
        "event covariate future has no effect with robust_scaling:true — "
        "the covariate appears flattened"
    )


def test_robust_scaling_post_split_tracks_new_level(chronos_server):
    """Round-7: post-split series 30x100 + 8x50 — the 8 new-regime bars are
    21% of the window (> 5%), so the isolation gate must SKIP winsorization:
    with robust_scaling:true the forecast now tracks ~50 instead of reverting
    to the stale ~99 level (the previously documented regime-shift reversion
    is GONE for this case)."""
    _skip_if_absent()

    series = [100.0] * 30 + [50.0] * 8
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={"horizon": 8, "robust_scaling": True,
              "series": [{"id": "split", "role": "target", "values": series}]},
        timeout=120,
    )
    assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
    med = _median_row(r.json())
    assert np.all(np.isfinite(med)), f"non-finite forecast: {med}"
    # Old behavior: ~99 (winsorized toward stale level). New: tracks ~50.
    assert np.all(med < 75.0), (
        f"robust_scaling still reverts a >5%-of-window regime shift to the "
        f"stale pre-split level; median={med.tolist()}"
    )
    assert np.all(np.abs(med - 50.0) < 15.0), (
        f"post-split forecast should track the new ~50 level; median={med.tolist()}"
    )


# ── FIX 4+5: conditional response 'warnings' array ───────────────────────────

def test_warnings_nonfinite_output_cells(chronos_server):
    """Round-7: alternating ±3.0e38 values are finite float32 (pass the input
    guard) but overflow the engine's internal float32 math, producing output
    cells serialized as null with NO indication. The 200 response must now
    carry a top-level 'warnings' array naming the series and the non-finite
    cell count. The null serialization itself is unchanged."""
    _skip_if_absent()

    vals = [3.0e38 if i % 2 == 0 else -3.0e38 for i in range(64)]
    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={"horizon": 8,
              "series": [{"id": "big", "role": "target", "values": vals}]},
        timeout=120,
    )
    assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
    body = r.json()

    # The repro really produces nulls (guards the premise of the warning).
    fc = body["forecasts"][0]
    n_null = sum(1 for arr in fc["quantiles"].values() for v in arr if v is None)
    n_null += sum(1 for v in fc.get("mean", []) if v is None)
    assert n_null > 0, "repro no longer produces non-finite cells; update the test"

    assert "warnings" in body, (
        f"200 response with null forecast cells must carry 'warnings'; "
        f"keys={list(body.keys())}"
    )
    warn = [w for w in body["warnings"] if "big" in w and "non-finite" in w]
    assert warn, f"expected a non-finite-cells warning naming 'big'; got {body['warnings']}"
    assert str(n_null) in warn[0], (
        f"warning should carry the null cell count {n_null}; got {warn[0]!r}"
    )


def test_warnings_covariate_without_target_group(chronos_server):
    """Round-7: a covariate whose group contains no target silently has NO
    effect on the forecast (each series defaults to its own group). The 200
    response must warn per such covariate, naming the series, its role, and
    the remedy (group_id / cross_learning)."""
    _skip_if_absent()

    r = requests.post(
        f"{chronos_server}/v1/forecast",
        json={
            "horizon": 3,
            "series": [
                {"id": "sales", "role": "target",
                 "values": [10, 12, 11, 13, 12, 14, 13, 15]},
                {"id": "promo", "role": "future_covariate",
                 "values": [1, 0, 1, 0, 1, 0, 1, 0], "future": [1, 0, 1]},
            ],
        },
        timeout=60,
    )
    assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
    body = r.json()
    assert "warnings" in body, (
        f"covariate in its own group must produce a warning; keys={list(body.keys())}"
    )
    warn = [w for w in body["warnings"]
            if "promo" in w and "future_covariate" in w and "group" in w.lower()]
    assert warn, (
        f"expected a no-effect warning naming 'promo' (future_covariate); "
        f"got {body['warnings']}"
    )
    assert "no effect" in warn[0].lower(), f"warning should say NO effect; got {warn[0]!r}"


def test_warnings_absent_on_normal_requests(chronos_server):
    """Round-7 parity guard: requests that trigger neither warning condition
    must NOT carry a 'warnings' key (byte-identical to before the feature).
    Covers: plain target-only, and covariate correctly grouped with a target
    (via cross_learning and via matching group_id)."""
    _skip_if_absent()

    plain = {"horizon": 4,
             "series": [{"id": "s0", "role": "target",
                         "values": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}]}
    grouped_cl = {"horizon": 3, "cross_learning": True,
                  "series": [
                      {"id": "t", "role": "target",
                       "values": [10, 12, 11, 13, 12, 14]},
                      {"id": "c", "role": "future_covariate",
                       "values": [1, 0, 1, 0, 1, 0], "future": [1, 0, 1]}]}
    grouped_gid = {"horizon": 3,
                   "series": [
                       {"id": "t", "role": "target", "group_id": 7,
                        "values": [10, 12, 11, 13, 12, 14]},
                       {"id": "c", "role": "past_covariate", "group_id": 7,
                        "values": [1, 0, 1, 0, 1, 0]}]}
    for payload in (plain, grouped_cl, grouped_gid):
        r = requests.post(f"{chronos_server}/v1/forecast", json=payload, timeout=60)
        assert r.status_code == 200, f"{r.status_code}: {r.text[:300]}"
        body = r.json()
        assert "warnings" not in body, (
            f"'warnings' must be absent when nothing is warned about; "
            f"payload={payload}, warnings={body.get('warnings')}"
        )
