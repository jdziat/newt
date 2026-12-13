"""Bit-parity test for chronos_cat_derive_codes (T6).

Tests that the C++ string→code derivation in llama-chronos-categorical.cpp is
bit-for-bit identical to the pandas `astype("category")` / `.cat.codes` /
`categories.get_indexer(future)` path used by chronos-forecasting preprocess.py.

All edge cases required by the Phase-4 plan:
  - None / null past and future values
  - Empty string "" as a real category (distinct from null)
  - Mixed case (uppercase sorts before lowercase — byte order, not locale)
  - Numeric-looking strings (lexicographic sort, NOT numeric)
  - Unicode strings (é, €, ñ — UTF-8 byte-lexicographic == code-point order)
  - Unseen future category (→ n_real+1 sentinel, NaN in ordinal encoding)
  - All-null past (n_real=0)

Parity requirements:
  - codes: INTEGER-EXACT vs pandas reference
  - ordinal encoding: exact float32 (integer→float cast, no rounding)
  - target encoding: max_abs < 1e-6 (fp64 accumulation → near-exact fp32 output)
"""
from __future__ import annotations

import math
import pathlib
import subprocess
import tempfile
from typing import Optional

import numpy as np
import pandas as pd
import pytest

_ROOT    = pathlib.Path(__file__).resolve().parents[2]
_CAT_BIN = _ROOT / "build-cpu" / "bin" / "llama-chronos-cat-cli"


# ---------------------------------------------------------------------------
# Skip guards
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=False)
def _guards():
    if not _CAT_BIN.exists():
        pytest.skip(f"binary absent: {_CAT_BIN}")
    try:
        import importlib
        importlib.import_module("chronos.chronos2.preprocess")
    except ImportError:
        pytest.skip("chronos.chronos2.preprocess not importable (venv not active?)")


# ---------------------------------------------------------------------------
# Python oracle: pandas-based string→code derivation + encoding
# ---------------------------------------------------------------------------

def _py_derive_codes(
    past_vals: list[Optional[str]],
    future_vals: list[Optional[str]],
) -> tuple[int, list[int], list[int]]:
    """Reproduce pandas category derivation + code assignment.

    Returns (n_real, past_codes, future_codes).
    """
    past_series = pd.Series(past_vals, dtype="category")
    n_real = len(past_series.dtype.categories)
    nan_slot  = n_real
    sentinel  = n_real + 1

    # Past codes: .cat.codes = -1 for NaN → remap to nan_slot
    raw = past_series.cat.codes.to_numpy(dtype=np.intp)
    past_codes = np.where(raw < 0, nan_slot, raw).tolist()

    # Future codes via get_indexer + isna disambiguation
    future_series = pd.Series(future_vals)
    codes = past_series.dtype.categories.get_indexer(future_series).astype(np.intp)
    is_nan = future_series.isna().to_numpy()
    future_codes = np.where(
        codes < 0,
        np.where(is_nan, nan_slot, sentinel),
        codes,
    ).tolist()

    return n_real, [int(c) for c in past_codes], [int(c) for c in future_codes]


def _py_encode_strings(
    past_vals: list[Optional[str]],
    future_vals: Optional[list[Optional[str]]],
    past_target: Optional[list[float]],
    past_id_codes: list[int],
    future_id_codes: list[int],
    n_items: int,
    target_encode: bool,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Full Python reference: string series → encoded float32 arrays.

    Uses chronos.chronos2.preprocess._encode_categorical as the oracle.
    """
    import importlib
    pp = importlib.import_module("chronos.chronos2.preprocess")

    past_series = pd.Series(past_vals, dtype="category")
    future_series = pd.Series(future_vals) if future_vals else None
    id_codes        = np.array(past_id_codes,  dtype=np.intp)
    fut_id_codes    = np.array(future_id_codes, dtype=np.intp) if future_id_codes else np.array([], dtype=np.intp)
    n_past          = len(past_vals)

    # _encode_categorical expects target shape (1, n_past) for target_encode
    if past_target is None:
        target_arr = np.zeros((1, n_past), dtype=np.float32)
    else:
        target_arr = np.array(past_target, dtype=np.float32).reshape(1, -1)

    enc_past, enc_future = pp._encode_categorical(
        past=past_series,
        future=future_series,
        target=target_arr,
        id_codes=id_codes,
        future_id_codes=fut_id_codes,
        n_series=n_items,
        target_encode=target_encode,
    )
    ep = np.asarray(enc_past, dtype=np.float32)
    ef = np.asarray(enc_future, dtype=np.float32) if enc_future is not None else None
    return ep, ef


# ---------------------------------------------------------------------------
# C++ driver via subprocess
# ---------------------------------------------------------------------------

def _make_derive_request(
    past_vals: list[Optional[str]],
    future_vals: list[Optional[str]],
    mode: str,
    n_items: int = 1,
    past_id_codes: Optional[list[int]] = None,
    future_id_codes: Optional[list[int]] = None,
    past_target: Optional[list[float]] = None,
) -> str:
    """Build the text-format request for the derive/derive_ordinal/derive_target modes."""
    n_past   = len(past_vals)
    n_future = len(future_vals)

    lines = [f"mode {mode}"]
    if n_items != 1:
        lines.append(f"n_items {n_items}")
    lines.append(f"n_future {n_future}")

    if mode == "derive_target":
        # id codes (default all zeros = single item)
        pids = past_id_codes if past_id_codes is not None else [0] * n_past
        fids = future_id_codes if future_id_codes is not None else [0] * n_future
        lines.append("past_id_codes " + " ".join(str(x) for x in pids))
        if n_future > 0:
            lines.append("future_id_codes " + " ".join(str(x) for x in fids))
        if past_target is not None:
            tgt_strs = [
                "nan" if (v is None or (isinstance(v, float) and math.isnan(v))) else repr(float(v))
                for v in past_target
            ]
            lines.append("past_target " + " ".join(tgt_strs))

    # Past value block
    lines.append(f"past_values_begin {n_past}")
    for v in past_vals:
        if v is None:
            lines.append("0")
        else:
            lines.append(f"1 {v}")
    lines.append("past_values_end")

    # Future value block (always emit, even if empty)
    if n_future > 0:
        lines.append(f"future_values_begin {n_future}")
        for v in future_vals:
            if v is None:
                lines.append("0")
            else:
                lines.append(f"1 {v}")
        lines.append("future_values_end")

    return "\n".join(lines) + "\n"


def _run_derive(
    past_vals: list[Optional[str]],
    future_vals: list[Optional[str]],
    mode: str = "derive",
    n_items: int = 1,
    past_id_codes: Optional[list[int]] = None,
    future_id_codes: Optional[list[int]] = None,
    past_target: Optional[list[float]] = None,
) -> dict:
    """Invoke C++ cat-cli in a derive mode; return parsed outputs as a dict."""
    request_text = _make_derive_request(
        past_vals, future_vals, mode,
        n_items=n_items,
        past_id_codes=past_id_codes,
        future_id_codes=future_id_codes,
        past_target=past_target,
    )
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(request_text)
        fname = f.name

    result = subprocess.run(
        [str(_CAT_BIN), fname],
        capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, (
        f"llama-chronos-cat-cli failed (rc={result.returncode}):\n"
        f"--- request ---\n{request_text}\n"
        f"--- stdout ---\n{result.stdout}\n"
        f"--- stderr ---\n{result.stderr}"
    )

    out = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0]
        vals = parts[1:]
        if key == "n_real":
            out["n_real"] = int(vals[0])
        elif key in ("past_codes", "future_codes"):
            out[key] = [int(v) for v in vals]
        elif key in ("encoded_past", "encoded_future"):
            out[key] = np.array(
                [np.nan if v == "nan" else float(v) for v in vals],
                dtype=np.float32,
            )
    return out


# ---------------------------------------------------------------------------
# Edge-case test data
# ---------------------------------------------------------------------------

# Each case is a dict with:
#   past_vals    list[Optional[str]]
#   future_vals  list[Optional[str]]
#   name         str  (for parametrize display)
#   past_target  Optional[list[float]]   (used for derive_target)

_CASES = [
    {
        "name": "basic_abc",
        "past_vals":   ["c", "a", None, "b", "a", "c"],
        "future_vals": ["a", "d", None, "b"],
    },
    {
        "name": "null_mixed",
        "past_vals":   [None, "x", None, "y", "x"],
        "future_vals": ["x", None, "z"],
    },
    {
        "name": "empty_string_category",
        "past_vals":   ["", "apple", None, ""],
        "future_vals": ["apple", "", None, "unknown"],
    },
    {
        "name": "mixed_case",
        # pandas/numpy sort: UPPERCASE < uppercase (byte order)
        "past_vals":   ["Apple", "apple", "APPLE", "banana"],
        "future_vals": ["apple", "APPLE", "Cherry"],  # Cherry unseen
    },
    {
        "name": "numeric_looking_strings",
        # Lexicographic: "1"<"10"<"2"<"20"
        "past_vals":   ["1", "10", "2", "20"],
        "future_vals": ["2", "100", "1"],  # "100" is unseen
    },
    {
        "name": "unicode",
        # UTF-8 byte order: Z(0x5A) < a(0x61) < z(0x7A) < é(0xC3A9) < €(0xE282AC)
        "past_vals":   ["a", "z", "é", "€", "Z"],
        "future_vals": ["é", "ñ", None],  # ñ is unseen
    },
    {
        "name": "unseen_future_only",
        "past_vals":   ["p", "q", "r"],
        "future_vals": ["s", "t"],   # all unseen
    },
    {
        "name": "all_null_past",
        # n_real=0; nan_slot=0, sentinel=1
        "past_vals":   [None, None, None],
        "future_vals": ["anything", None],   # "anything" → sentinel=1; None → nan_slot=0
    },
    {
        "name": "single_category",
        "past_vals":   ["only", "only", None],
        "future_vals": ["only", None, "other"],
    },
    {
        "name": "no_future",
        "past_vals":   ["a", "b", "a", None, "c"],
        "future_vals": [],
    },
]


# ---------------------------------------------------------------------------
# T6 Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_derive_codes_exact(_guards, case):
    """codes must be INTEGER-EXACT vs pandas reference (via _py_derive_codes oracle)."""
    past_vals   = case["past_vals"]
    future_vals = case["future_vals"]

    py_n_real, py_past_codes, py_future_codes = _py_derive_codes(past_vals, future_vals)

    cpp = _run_derive(past_vals, future_vals, mode="derive")

    assert cpp["n_real"] == py_n_real, (
        f"[{case['name']}] n_real mismatch: cpp={cpp['n_real']} py={py_n_real}"
    )
    assert cpp["past_codes"] == py_past_codes, (
        f"[{case['name']}] past_codes mismatch:\n"
        f"  cpp={cpp['past_codes']}\n"
        f"  py ={py_past_codes}"
    )
    if future_vals:
        assert cpp["future_codes"] == py_future_codes, (
            f"[{case['name']}] future_codes mismatch:\n"
            f"  cpp={cpp['future_codes']}\n"
            f"  py ={py_future_codes}"
        )
    else:
        assert "future_codes" not in cpp


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_derive_ordinal_exact(_guards, case):
    """derive_ordinal full chain (string→code→float) must be exact vs pandas reference."""
    past_vals   = case["past_vals"]
    future_vals = case["future_vals"]

    py_past, py_future = _py_encode_strings(
        past_vals, future_vals if future_vals else None,
        past_target=None,
        past_id_codes=[0] * len(past_vals),
        future_id_codes=[0] * len(future_vals),
        n_items=1,
        target_encode=False,
    )

    cpp = _run_derive(past_vals, future_vals, mode="derive_ordinal")
    cpp_past   = cpp["encoded_past"]
    cpp_future = cpp.get("encoded_future")

    # Past: exact (integer→float32, no rounding possible).
    # equal_nan=True handles any NaN slots (e.g. all_null_past where nan_slot=0.0 floated
    # identically from both paths; also guards future encoders that may emit NaN).
    assert len(cpp_past) == len(py_past), (
        f"[{case['name']}] ordinal past length mismatch: {len(cpp_past)} vs {len(py_past)}"
    )
    assert np.array_equal(cpp_past, py_past, equal_nan=True), (
        f"[{case['name']}] ordinal past mismatch:\n"
        f"  cpp={cpp_past}\n"
        f"  py ={py_past}"
    )

    if future_vals:
        assert cpp_future is not None
        assert len(cpp_future) == len(py_future), (
            f"[{case['name']}] ordinal future length mismatch"
        )
        py_nan  = np.isnan(py_future)
        cpp_nan = np.isnan(cpp_future)
        assert np.array_equal(cpp_nan, py_nan), (
            f"[{case['name']}] ordinal future NaN pattern mismatch:\n"
            f"  cpp={cpp_future}\n"
            f"  py ={py_future}"
        )
        mask = ~py_nan
        assert np.array_equal(cpp_future[mask], py_future[mask]), (
            f"[{case['name']}] ordinal future non-NaN mismatch:\n"
            f"  cpp={cpp_future}\n"
            f"  py ={py_future}"
        )


@pytest.mark.parametrize("case", _CASES, ids=[c["name"] for c in _CASES])
def test_derive_target_parity(_guards, case):
    """derive_target full chain (string→code→target-encoded float) must have max_abs < 1e-6."""
    past_vals   = case["past_vals"]
    future_vals = case["future_vals"]
    n_past      = len(past_vals)
    n_future    = len(future_vals)

    # Use a fixed deterministic target (zeros for simplicity — exercises formula paths
    # identically to the reference; a seeded non-trivial target is tested separately).
    past_target = list(range(n_past))  # [0, 1, 2, ...]

    # For n_real=0 (all-null past) item_mean=0.0 and all target-encoded values = 0.0
    # regardless of past_target.  That is correct; verify it still round-trips.
    py_past, py_future = _py_encode_strings(
        past_vals, future_vals if future_vals else None,
        past_target=past_target,
        past_id_codes=[0] * n_past,
        future_id_codes=[0] * n_future,
        n_items=1,
        target_encode=True,
    )

    cpp = _run_derive(
        past_vals, future_vals, mode="derive_target",
        n_items=1,
        past_id_codes=[0] * n_past,
        future_id_codes=[0] * n_future,
        past_target=past_target,
    )
    cpp_past   = cpp["encoded_past"]
    cpp_future = cpp.get("encoded_future")

    assert len(cpp_past) == len(py_past), (
        f"[{case['name']}] target past length mismatch"
    )
    assert np.all(np.isfinite(cpp_past)), f"[{case['name']}] C++ target-past has non-finite"
    assert np.all(np.isfinite(py_past)),  f"[{case['name']}] py target-past has non-finite"

    err_past = float(np.max(np.abs(cpp_past.astype(np.float64) - py_past.astype(np.float64))))
    assert err_past < 1e-6, (
        f"[{case['name']}] target past max_abs={err_past:.3e} (want < 1e-6)\n"
        f"  cpp={cpp_past}\n"
        f"  py ={py_past}"
    )

    if future_vals:
        assert cpp_future is not None
        assert len(cpp_future) == len(py_future), (
            f"[{case['name']}] target future length mismatch"
        )
        assert np.all(np.isfinite(cpp_future)), f"[{case['name']}] C++ target-future has NaN"
        assert np.all(np.isfinite(py_future)),  f"[{case['name']}] py target-future has NaN"
        err_fut = float(np.max(np.abs(cpp_future.astype(np.float64) - py_future.astype(np.float64))))
        assert err_fut < 1e-6, (
            f"[{case['name']}] target future max_abs={err_fut:.3e} (want < 1e-6)\n"
            f"  cpp={cpp_future}\n"
            f"  py ={py_future}"
        )


# ---------------------------------------------------------------------------
# Seeded multi-item test (mirrors test_categorical.py _make_toy_data but
# exercises the string-in derive path end-to-end)
# ---------------------------------------------------------------------------

def _make_toy_derive_data(seed: int = 42) -> dict:
    """Multi-item, multi-category toy dataset with NaN targets and unseen future."""
    rng = np.random.default_rng(seed)
    cats = ["A", "B", "C", "D"]

    # item 0: 12 past, item 1: 18 past
    past_cat_0: list = rng.choice(cats, size=10).tolist() + [None, "B"]
    past_tgt_0 = rng.standard_normal(12).astype(np.float32)
    past_tgt_0[0] = np.nan  # 1 NaN target

    past_cat_1: list = rng.choice(cats, size=17).tolist() + [None]
    past_tgt_1 = rng.standard_normal(18).astype(np.float32)

    # future: 4 rows per item; item 1 row 0 has unseen "Z"
    future_cat_0: list = ["A", None, "B", "C"]
    future_cat_1: list = ["Z", "A", None, "D"]  # "Z" is unseen

    past_cat   = past_cat_0 + past_cat_1
    past_tgt   = np.concatenate([past_tgt_0, past_tgt_1])
    past_iids  = [0] * 12 + [1] * 18
    future_cat = future_cat_0 + future_cat_1
    future_iids = [0] * 4 + [1] * 4

    return {
        "past_cat":    past_cat,
        "past_tgt":    past_tgt.tolist(),
        "past_iids":   past_iids,
        "future_cat":  future_cat,
        "future_iids": future_iids,
    }


def test_derive_codes_multiitem(_guards):
    """Multi-item derive codes match pandas (with NaN and unseen)."""
    toy = _make_toy_derive_data()
    py_n_real, py_past_codes, py_future_codes = _py_derive_codes(toy["past_cat"], toy["future_cat"])

    cpp = _run_derive(toy["past_cat"], toy["future_cat"], mode="derive")

    assert cpp["n_real"] == py_n_real
    assert cpp["past_codes"]   == py_past_codes
    assert cpp["future_codes"] == py_future_codes


def test_derive_target_multiitem(_guards):
    """Multi-item derive_target chain (string→code→target-encode) max_abs < 1e-6."""
    toy = _make_toy_derive_data()
    n_past   = len(toy["past_cat"])
    n_future = len(toy["future_cat"])
    n_items  = 2

    py_past, py_future = _py_encode_strings(
        toy["past_cat"], toy["future_cat"],
        past_target=toy["past_tgt"],
        past_id_codes=toy["past_iids"],
        future_id_codes=toy["future_iids"],
        n_items=n_items,
        target_encode=True,
    )

    cpp = _run_derive(
        toy["past_cat"], toy["future_cat"],
        mode="derive_target",
        n_items=n_items,
        past_id_codes=toy["past_iids"],
        future_id_codes=toy["future_iids"],
        past_target=toy["past_tgt"],
    )
    cpp_past   = cpp["encoded_past"]
    cpp_future = cpp["encoded_future"]

    err_past = float(np.max(np.abs(cpp_past.astype(np.float64) - py_past.astype(np.float64))))
    assert err_past < 1e-6, f"target-encode (multi-item) past max_abs={err_past:.3e}"

    err_fut  = float(np.max(np.abs(cpp_future.astype(np.float64) - py_future.astype(np.float64))))
    assert err_fut < 1e-6, f"target-encode (multi-item) future max_abs={err_fut:.3e}"
