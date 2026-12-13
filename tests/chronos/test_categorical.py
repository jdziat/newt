"""C++↔Python unit test for the Chronos-2 categorical covariate encoder.

Tests BOTH ordinal and target-encoding against the Python reference implementation
(chronos-forecasting/src/chronos/chronos2/preprocess.py : _encode_categorical /
_target_encode) using a seeded toy dataset.

The C++ encoder (llama-chronos-categorical.cpp) is invoked via subprocess
through the llama-chronos-cat-cli binary.  No pybind/FFI required.

Parity requirements
-------------------
  target-encoding : max_abs < 1e-6  (fp64 accumulation → near-exact fp32 output)
  ordinal         : exact (integer→float32 cast, no rounding)

Seeded toy dataset
------------------
  2 items:
    item 0: 15 past rows, 5 future rows
    item 1: 20 past rows, 5 future rows
  4 real categories: "A", "B", "C", "D"
  NaN categories: 1 per item in past
  NaN target: first 2 rows of item 0
  Unseen future category: "X" in future for item 1 (→ item_mean in target-enc, NaN in ordinal)
"""
from __future__ import annotations

import math
import pathlib
import subprocess
import tempfile

import numpy as np
import pandas as pd
import pytest

_ROOT    = pathlib.Path(__file__).resolve().parents[2]
_CAT_BIN = _ROOT / "build-cpu" / "bin" / "llama-chronos-cat-cli"


# ---------------------------------------------------------------------------
# Skip guard
# ---------------------------------------------------------------------------

def _skip_if_absent() -> None:
    if not _CAT_BIN.exists():
        pytest.skip(f"binary absent: {_CAT_BIN}")


# ---------------------------------------------------------------------------
# Python reference loader
# ---------------------------------------------------------------------------

def _load_preprocess():
    """Load chronos.chronos2.preprocess — raises ImportError if unavailable."""
    import importlib
    return importlib.import_module("chronos.chronos2.preprocess")


def _skip_if_no_chronos() -> None:
    try:
        _load_preprocess()
    except ImportError:
        pytest.skip("chronos.chronos2.preprocess not importable (venv not active?)")


# ---------------------------------------------------------------------------
# Seeded toy dataset (deterministic)
# ---------------------------------------------------------------------------

def _make_toy_data(seed: int = 7) -> dict:
    """Return deterministic toy data for encoding tests.

    Returns
    -------
    dict with keys:
      past_cat    list[str|None]  length 35 (item0: 15, item1: 20)
      past_tgt    np.ndarray(35,) float32, with 2 NaN in item0
      past_iids   list[int]       item IDs for past rows
      future_cat  list[str|None]  length 10 (5 per item)
      future_iids list[int]       item IDs for future rows
    """
    rng = np.random.default_rng(seed)
    cats = ["A", "B", "C", "D"]

    # item 0: 15 past rows — 1 NaN category, 2 NaN target
    past_cat_0: list = rng.choice(cats, size=13).tolist() + [None, "B"]
    past_tgt_0 = rng.standard_normal(15).astype(np.float32)
    past_tgt_0[:2] = np.nan

    # item 1: 20 past rows — 1 NaN category, all finite target
    past_cat_1: list = rng.choice(cats, size=18).tolist() + [None, "C"]
    past_tgt_1 = rng.standard_normal(20).astype(np.float32)

    # future: 5 rows per item; item 1 row 1 has unseen category "X"
    future_cat_0: list = ["A", "B", None, "C", "D"]
    future_cat_1: list = ["A", "X", "B", None, "C"]

    return {
        "past_cat":   past_cat_0 + past_cat_1,
        "past_tgt":   np.concatenate([past_tgt_0, past_tgt_1]),
        "past_iids":  [0] * 15 + [1] * 20,
        "future_cat": future_cat_0 + future_cat_1,
        "future_iids":[0] * 5 + [1] * 5,
    }


# ---------------------------------------------------------------------------
# Python reference encoder
# ---------------------------------------------------------------------------

def _py_encode(toy: dict, encoding: str) -> tuple[np.ndarray, np.ndarray]:
    """Run the Python reference _encode_categorical and return (past, future)."""
    pp = _load_preprocess()

    # pandas category series: inferred from past values, sorted alphabetically
    past_series   = pd.Series(toy["past_cat"], dtype="category")
    future_series = pd.Series(toy["future_cat"])

    id_codes        = np.array(toy["past_iids"],  dtype=np.intp)
    future_id_codes = np.array(toy["future_iids"], dtype=np.intp)
    n_series        = 2

    # _encode_categorical expects target shape (n_targets, n_past)
    target = toy["past_tgt"].reshape(1, -1)  # (1, 35)

    enc_past, enc_future = pp._encode_categorical(
        past=past_series,
        future=future_series,
        target=target,
        id_codes=id_codes,
        future_id_codes=future_id_codes,
        n_series=n_series,
        target_encode=(encoding == "target"),
    )
    return np.asarray(enc_past, dtype=np.float32), np.asarray(enc_future, dtype=np.float32)


# ---------------------------------------------------------------------------
# C++ encoder wrapper (subprocess)
# ---------------------------------------------------------------------------

def _build_request(toy: dict, encoding: str) -> str:
    """Build the text-format request for llama-chronos-cat-cli.

    Category codes are computed here using pandas (sorted order) so the C++
    encoder receives pre-computed integer codes — bypassing any string-sort
    discrepancy between Python and C++.
    """
    past_series = pd.Series(toy["past_cat"], dtype="category")
    n_real      = len(past_series.dtype.categories)
    nan_slot    = n_real          # pandas assigns -1 to NaN; we remap → n_real
    sentinel    = n_real + 1     # unseen-future → n_categories (= n_real + 1)

    # Past codes: .cat.codes gives -1 for NaN → fold into nan_slot
    raw_codes      = past_series.cat.codes.to_numpy(dtype=np.intp)
    past_cat_codes = np.where(raw_codes < 0, nan_slot, raw_codes).tolist()

    # Future codes: get_indexer returns -1 for NaN and unseen;
    # distinguish by future.isna()
    future_series  = pd.Series(toy["future_cat"])
    codes          = past_series.dtype.categories.get_indexer(future_series).astype(np.intp)
    is_nan         = future_series.isna().to_numpy()
    future_cat_codes = np.where(
        codes < 0,
        np.where(is_nan, nan_slot, sentinel),
        codes,
    ).tolist()

    n_past   = len(toy["past_iids"])
    n_future = len(toy["future_iids"])

    lines = [
        f"mode {encoding}",
        f"n_items 2",
        f"n_real {n_real}",
        f"n_past {n_past}",
        "past_id_codes "  + " ".join(str(x) for x in toy["past_iids"]),
        "past_cat_codes " + " ".join(str(x) for x in past_cat_codes),
    ]
    if encoding == "target":
        tgt_strs = [
            "nan" if math.isnan(float(v)) else repr(float(v))
            for v in toy["past_tgt"]
        ]
        lines.append("past_target " + " ".join(tgt_strs))
    lines += [
        f"n_future {n_future}",
        "future_id_codes "  + " ".join(str(x) for x in toy["future_iids"]),
        "future_cat_codes " + " ".join(str(x) for x in future_cat_codes),
    ]
    return "\n".join(lines) + "\n"


def _run_cpp(toy: dict, encoding: str) -> tuple[np.ndarray, np.ndarray]:
    """Invoke C++ encoder via subprocess; return (enc_past, enc_future) as float32."""
    request_text = _build_request(toy, encoding)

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

    enc_past = enc_future = None
    for line in result.stdout.splitlines():
        if line.startswith("encoded_past "):
            vals     = line.split()[1:]
            enc_past = np.array(
                [np.nan if v == "nan" else float(v) for v in vals],
                dtype=np.float32,
            )
        elif line.startswith("encoded_future "):
            vals       = line.split()[1:]
            enc_future = np.array(
                [np.nan if v == "nan" else float(v) for v in vals],
                dtype=np.float32,
            )

    assert enc_past  is not None, f"C++ output missing 'encoded_past'\n{result.stdout}"
    assert enc_future is not None, f"C++ output missing 'encoded_future'\n{result.stdout}"
    return enc_past, enc_future


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session", autouse=False)
def _guards():
    """Session-level skip guards (binary + chronos package)."""
    _skip_if_absent()
    _skip_if_no_chronos()


def test_target_encoding_parity(_guards):
    """Target-encoding: C++ vs Python reference — max_abs < 1e-6.

    fp64 accumulation with the same sequential scan order means the float32
    output should be bit-for-bit identical.  We allow 1e-6 for any residual
    platform float rounding.

    Exercises:
      - Item-level smoothed mean (item_mean)
      - Per-(item, category) accumulation
      - NaN target exclusion (first 2 rows of item 0 are NaN target)
      - NaN category slot (rows with category=None → nan_slot=n_real)
      - Unseen future category ("X") → mapped to item_mean via sentinel slot
    """
    toy = _make_toy_data()

    py_past,  py_future  = _py_encode(toy, "target")
    cpp_past, cpp_future = _run_cpp(toy, "target")

    assert len(cpp_past) == len(py_past),   f"past length mismatch: {len(cpp_past)} vs {len(py_past)}"
    assert len(cpp_future) == len(py_future), f"future length mismatch"

    # Past: target encoding never produces NaN
    assert np.all(np.isfinite(cpp_past)),  "C++ past has non-finite values"
    assert np.all(np.isfinite(py_past)),   "Python past has non-finite values"

    err_past = float(np.max(np.abs(cpp_past.astype(np.float64) - py_past.astype(np.float64))))
    assert err_past < 1e-6, (
        f"target-encoding PAST mismatch: max_abs={err_past:.3e} (want < 1e-6)\n"
        f"  py[:5] = {py_past[:5]}\n"
        f"  cpp[:5]= {cpp_past[:5]}"
    )

    # Future: unseen "X" maps to item_mean (finite) in target-encode → no NaN
    assert np.all(np.isfinite(cpp_future)),  "C++ target-enc future has non-finite values"
    assert np.all(np.isfinite(py_future)),   "Python target-enc future has non-finite values"

    err_future = float(np.max(np.abs(cpp_future.astype(np.float64) - py_future.astype(np.float64))))
    assert err_future < 1e-6, (
        f"target-encoding FUTURE mismatch: max_abs={err_future:.3e} (want < 1e-6)\n"
        f"  py  = {py_future}\n"
        f"  cpp = {cpp_future}"
    )

    print(
        f"\n  target-encoding PASS: "
        f"past max_abs={err_past:.3e}, future max_abs={err_future:.3e}"
    )


def test_ordinal_encoding_parity(_guards):
    """Ordinal-encoding: C++ must be EXACT vs Python (integer→float32 cast).

    Exercises:
      - Direct code→float32 cast for past rows (0..n_real = NaN slot)
      - Sentinel (unseen future category) → NaN in output
      - NaN in future_cat (mapped to nan_slot) → finite float in ordinal
    """
    toy = _make_toy_data()

    py_past,  py_future  = _py_encode(toy, "ordinal")
    cpp_past, cpp_future = _run_cpp(toy, "ordinal")

    assert len(cpp_past)   == len(py_past),   "past length mismatch"
    assert len(cpp_future) == len(py_future),  "future length mismatch"

    # Past: exact match (integer→float32, no rounding)
    assert np.array_equal(cpp_past, py_past), (
        f"ordinal-encoding PAST mismatch:\n"
        f"  py  = {py_past}\n"
        f"  cpp = {cpp_past}\n"
        f"  diff= {cpp_past - py_past}"
    )

    # Future: NaN positions must agree
    py_nan  = np.isnan(py_future)
    cpp_nan = np.isnan(cpp_future)
    assert np.array_equal(cpp_nan, py_nan), (
        f"ordinal-encoding FUTURE NaN pattern mismatch:\n"
        f"  py  = {py_future}\n"
        f"  cpp = {cpp_future}"
    )

    # Non-NaN positions: exact
    mask = ~py_nan
    assert np.array_equal(cpp_future[mask], py_future[mask]), (
        f"ordinal-encoding FUTURE non-NaN mismatch:\n"
        f"  py  = {py_future}\n"
        f"  cpp = {cpp_future}"
    )

    print(
        f"\n  ordinal-encoding PASS: "
        f"past exact, future exact (NaN at sentinel positions)"
    )


def test_nan_target_rows_excluded(_guards):
    """NaN target rows must be excluded from item_mean and pair_sum/count.

    Item 0 has 2 NaN target values in past_tgt[:2].  The target-encoded value
    for those rows (cat 0 and cat 0; let's check) must reflect that they
    contributed 0 to both sum and count in the encoding formula.
    """
    toy = _make_toy_data()
    py_past, _  = _py_encode(toy, "target")
    cpp_past, _ = _run_cpp(toy, "target")

    # The NaN-target rows are rows 0 and 1 of item 0.
    # After encoding they receive a finite smoothed mean value.
    for i in (0, 1):
        assert np.isfinite(cpp_past[i]), f"row {i} should be finite even with NaN target"
        assert np.isfinite(py_past[i]),  f"row {i} should be finite (reference)"
        assert abs(cpp_past[i] - py_past[i]) < 1e-6, (
            f"NaN-target row {i}: cpp={cpp_past[i]:.6f} py={py_past[i]:.6f}"
        )


def test_unseen_future_category_ordinal(_guards):
    """Unseen future category 'X' must become NaN in ordinal encoding.

    item 1, future row 1 has category 'X' which was not seen in past.
    After remapping to the sentinel, ordinal encoding should emit NaN.
    The row index in the combined future array is 5+1=6 (item0:5 rows, then item1 row1).
    """
    toy  = _make_toy_data()
    _, py_future  = _py_encode(toy, "ordinal")
    _, cpp_future = _run_cpp(toy, "ordinal")

    unseen_idx = 6  # item1, future row1 ('X')
    assert np.isnan(py_future[unseen_idx]),  "Python: unseen cat should map to NaN in ordinal"
    assert np.isnan(cpp_future[unseen_idx]), "C++: unseen cat should map to NaN in ordinal"


def test_unseen_future_category_target(_guards):
    """Unseen future category 'X' must become item_mean in target encoding.

    In target encoding, sentinel maps to lookup[item * n_slots + n_categories]
    which always has sum=0, count=0, so lookup = item_mean.
    """
    toy  = _make_toy_data()
    py_past,  py_future  = _py_encode(toy, "target")
    cpp_past, cpp_future = _run_cpp(toy, "target")

    unseen_idx = 6  # item1, future row1 ('X')
    # Should be finite (= item1 mean)
    assert np.isfinite(py_future[unseen_idx]),  "Python: unseen cat should be item_mean in target-enc"
    assert np.isfinite(cpp_future[unseen_idx]), "C++: unseen cat should be item_mean in target-enc"
    assert abs(cpp_future[unseen_idx] - py_future[unseen_idx]) < 1e-6, (
        f"Unseen-cat target value mismatch: cpp={cpp_future[unseen_idx]:.6f} py={py_future[unseen_idx]:.6f}"
    )
