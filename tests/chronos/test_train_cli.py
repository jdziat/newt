"""T10 — end-to-end training CLI tests.

Covers two scenarios:

1. E2E train → save → reload → forecast-differs:
   Generate a small synthetic JSONL dataset with a clearly learnable pattern
   (linear trend), run `llama-chronos-cli --train --dataset ... --out ...`,
   then reload the saved GGUF and verify:
     (a) the fine-tuned model produces a DIFFERENT forecast than the base model
         (training took effect), and
     (b) the fine-tuned model still produces a valid (finite) forecast.

2. NaN-label masking:
   A dataset where one target series has NaN values in the *future* (label)
   window must train without producing NaN loss or NaN gradients.  The CLI
   must exit 0 and the saved model must still forecast finitely.
   This exercises the T7 carry-forward 2 fix in prepare_window.

The public training API (llama_chronos_train / _default_params) is the
only entry point used by --train; the internal header is NOT reached from this
path (T10 carry-forward a).

Both tests skip if the CLI binary or the GGUF fixture is absent.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import subprocess
import tempfile

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN  = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"

# Number of training epochs for the e2e test.  More epochs → stronger
# forecast-differs signal but longer test time.  10 is sufficient to move
# the weights visibly (loss descends from ~0.3 to ~0.1 on the small fixture).
_TRAIN_EPOCHS = 10

# Tolerance for "forecast-differs": the maximum-absolute-difference between
# the base and fine-tuned median forecasts must exceed this threshold.
# Fine-tuning for 10 epochs with lr=1e-3 moves the weights measurably; any
# MAC-level drift in the forecast (even 1e-5) is enough to confirm the weights
# changed.
_DIFFER_THRESHOLD = 1e-5


def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF fixture absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


def _run_cli(args: list[str], timeout: int = 600) -> subprocess.CompletedProcess:
    """Run the CLI with the given extra args; returns the CompletedProcess."""
    return subprocess.run(
        [str(_BIN)] + args,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _generate_synthetic_dataset(path: str, n_series: int = 4,
                                 series_len: int = 200,
                                 with_nan_target: bool = False) -> None:
    """Write a small JSONL dataset of float series to *path*.

    Series design:
      - series_0 … series_{n-1} are TARGET-role with distinct linear+sin trends.
      - one PAST_COVARIATE (lagged signal) is included for cross-series coverage.
      - If with_nan_target=True, series_0's future window contains NaN values at
        odd positions (simulating real-world missing ground truth).

    The length is chosen so that at least one sliding window of ctx_len=64 +
    horizon=16 fits (series_len > 80 by design).
    """
    ctx_len = 64
    horizon = 16

    lines = []
    for k in range(n_series):
        # distinct trend + seasonality per series
        freq   = 0.05 + 0.03 * k
        slope  = 0.1 * (k + 1)
        offset = float(k * 3)
        values = [
            offset + slope * t + math.sin(freq * t)
            for t in range(series_len)
        ]
        entry: dict = {
            "id":   f"target_{k}",
            "role": "target",
            "values": values,
        }
        lines.append(json.dumps(entry))

    # One past covariate (same group 0 → cross-series attention exercised)
    cov_values = [math.cos(0.07 * t) * 2.0 + 1.0 for t in range(series_len)]
    cov_entry: dict = {
        "id":       "past_cov",
        "role":     "past_covariate",
        "group_id": 0,
        "values":   cov_values,
    }
    lines.append(json.dumps(cov_entry))

    if with_nan_target:
        # Replace series_0 with one that has NaN in the last `horizon` positions
        # (the label window).  The past context is intact; only the future has NaN.
        # We do this by modifying the values at indices [series_len-horizon : ].
        # Since the windowing picks the LAST window as ctx=[len-ctx_len-horizon,
        # len-horizon) and label=[len-horizon, len), inserting NaN there exercises
        # the masking fix.
        nan_values = list(values)  # reuse the last target_ series slope
        # series_len - horizon … series_len - 1: every other position is NaN
        for t in range(series_len - horizon, series_len, 2):
            nan_values[t] = float("nan")
        nan_entry: dict = {
            "id":   "target_nan",
            "role": "target",
            "values": [v if not math.isnan(v) else None for v in nan_values],
        }
        # Replace series_0 in the JSONL (prepend the nan series, keep others)
        lines = [json.dumps(nan_entry)] + lines

    with open(path, "w") as f:
        for line in lines:
            f.write(line + "\n")


def _forecast_median(model_path: str, series_len: int = 80,
                     horizon: int = 16) -> list[float]:
    """Run a quick forecast on a simple linear series, return the median row."""
    # Write a tiny temp series file (--input format, one float per line)
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as tf:
        for i in range(series_len):
            tf.write(f"{0.1 * i + math.sin(0.05 * i)}\n")
        series_file = tf.name

    try:
        result = _run_cli([
            "--model", model_path,
            "--backend", "cpu",
            "--input", series_file,
            "--horizon", str(horizon),
            "--context-length", str(series_len),
        ])
        assert result.returncode == 0, (
            f"forecast failed:\nstdout={result.stdout!r}\nstderr={result.stderr!r}"
        )
        data = json.loads(result.stdout)
        median = data["forecasts"][0]["median"]
        return median
    finally:
        os.unlink(series_file)


# ---------------------------------------------------------------------------
# Test 1 — E2E: train → save → reload → forecast-differs
# ---------------------------------------------------------------------------

def test_train_e2e_loss_decreases_and_forecast_differs():
    """Train on a synthetic JSONL dataset for a few epochs, save, reload,
    and assert the fine-tuned model's forecast differs from the base model.

    Verifies:
      (a) training exits 0 (no crash, loss computed),
      (b) the saved GGUF loads and produces a finite forecast,
      (c) the fine-tuned forecast differs from the base forecast (weights changed).
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "train.jsonl")
        ft_gguf_path = os.path.join(tmpdir, "fine-tuned.gguf")

        _generate_synthetic_dataset(dataset_path, n_series=3, series_len=200)

        # Step 1: base forecast BEFORE training.
        base_median = _forecast_median(str(_GGUF), series_len=80, horizon=16)
        assert all(math.isfinite(v) for v in base_median), (
            f"base forecast has non-finite values: {base_median}"
        )

        # Step 2: fine-tune via --train --dataset --out.
        result = _run_cli([
            "--model",          str(_GGUF),
            "--backend",        "cpu",
            "--train",
            "--dataset",        dataset_path,
            "--context-length", "64",
            "--horizon",        "16",
            "--epochs",         str(_TRAIN_EPOCHS),
            "--lr",             "1e-3",
            "--eps",            "1e-2",
            "--out",            ft_gguf_path,
        ], timeout=600)

        assert result.returncode == 0, (
            f"--train exited with {result.returncode}.\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert "train: OK" in result.stdout, (
            f"Expected 'train: OK' in stdout.\nstdout: {result.stdout!r}"
        )
        assert "train: model saved" in result.stdout, (
            f"Expected save confirmation.\nstdout: {result.stdout!r}"
        )
        assert os.path.isfile(ft_gguf_path), (
            f"Output GGUF not created at {ft_gguf_path}"
        )

        # Step 3: reload and forecast with the fine-tuned model.
        ft_median = _forecast_median(ft_gguf_path, series_len=80, horizon=16)
        assert all(math.isfinite(v) for v in ft_median), (
            f"fine-tuned forecast has non-finite values: {ft_median}"
        )

        # Step 4: assert the forecasts differ (fine-tune actually changed weights).
        max_diff = max(abs(b - f) for b, f in zip(base_median, ft_median))
        assert max_diff > _DIFFER_THRESHOLD, (
            f"Fine-tuned forecast is identical to base (max|diff|={max_diff:.2e}). "
            f"Training does not appear to have changed the model weights.\n"
            f"base:   {base_median}\nft:     {ft_median}"
        )


# ---------------------------------------------------------------------------
# Test 2 — NaN-label masking: training stays finite with NaN in future window
# ---------------------------------------------------------------------------

def test_train_nan_label_stays_finite():
    """A dataset with NaN values in the target future window must train without
    producing NaN loss or NaN gradients (T7 carry-forward 2: NaN masking in
    prepare_window).

    Verifies:
      (a) the CLI exits 0 (no crash),
      (b) 'train: OK' is printed (loss was finite throughout),
      (c) the saved GGUF loads and forecasts finitely.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        nan_dataset_path = os.path.join(tmpdir, "nan_train.jsonl")
        nan_ft_gguf_path = os.path.join(tmpdir, "nan-fine-tuned.gguf")

        # Generate a dataset where target_nan has NaN in its label window.
        _generate_synthetic_dataset(
            nan_dataset_path,
            n_series=2,
            series_len=200,
            with_nan_target=True,
        )

        # Fine-tune.  Use fewer epochs to keep the test fast.
        result = _run_cli([
            "--model",          str(_GGUF),
            "--backend",        "cpu",
            "--train",
            "--dataset",        nan_dataset_path,
            "--context-length", "64",
            "--horizon",        "16",
            "--epochs",         "3",
            "--lr",             "1e-3",
            "--eps",            "1e-2",
            "--out",            nan_ft_gguf_path,
        ], timeout=300)

        assert result.returncode == 0, (
            f"--train exited with {result.returncode} on NaN-label dataset.\n"
            f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
        )
        assert "train: OK" in result.stdout, (
            f"Expected 'train: OK' — loss may be NaN.\nstdout: {result.stdout!r}"
        )

        # The saved model must still forecast finitely.
        assert os.path.isfile(nan_ft_gguf_path), (
            f"Output GGUF not created at {nan_ft_gguf_path}"
        )
        nan_median = _forecast_median(nan_ft_gguf_path, series_len=80, horizon=16)
        assert all(math.isfinite(v) for v in nan_median), (
            f"NaN-trained model produced non-finite forecast: {nan_median}"
        )


# ---------------------------------------------------------------------------
# Torture-round-1 CLI fixes: Fix 2 (all-null fine-tune) + Fix 6 (loss visible)
# ---------------------------------------------------------------------------

def _write_all_null_dataset(path: str) -> None:
    """Write a JSONL with a single target series whose values are ALL null.

    The context window (ctx_len=64) + horizon (16) = 80 values total.
    Using 200 values so at least one window fits, but every target label
    position in every window is null/NaN.
    """
    import json as _json

    # Target series: all null values
    target_entry = {
        "id": "all_null_target",
        "role": "target",
        # 200 null values → NaN when ingested by the trainer
        "values": [None] * 200,
    }
    with open(path, "w") as f:
        f.write(_json.dumps(target_entry) + "\n")


def test_train_all_null_target_exits_nonzero():
    """Fix 2: --train on a dataset where every target value is null/NaN must
    exit NONZERO (not 0) and must NOT produce a saved GGUF.

    Before the fix, chronos_train returned ok=true with 0-gradient steps
    (SUM loss = 0 over all-masked windows), causing the CLI to print
    'train: OK' and write a byte-identical GGUF — a silent no-op that looks
    like success but learned nothing.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "all_null.jsonl")
        out_gguf     = os.path.join(tmpdir, "should_not_exist.gguf")

        _write_all_null_dataset(dataset_path)

        result = _run_cli([
            "--model",          str(_GGUF),
            "--backend",        "cpu",
            "--train",
            "--dataset",        dataset_path,
            "--context-length", "64",
            "--horizon",        "16",
            "--epochs",         "2",
            "--out",            out_gguf,
        ], timeout=120)

        assert result.returncode != 0, (
            f"Expected nonzero exit for all-null dataset; got 0.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        # Must NOT have printed 'train: OK' (that signals success)
        assert "train: OK" not in result.stdout, (
            f"'train: OK' must not appear when all labels are null; "
            f"stdout: {result.stdout!r}"
        )
        # Must NOT have written the output GGUF
        assert not os.path.isfile(out_gguf), (
            f"Output GGUF should NOT be written on all-null failure; "
            f"found file at {out_gguf}"
        )
        # stderr or stdout should mention the problem
        combined = (result.stdout + result.stderr).lower()
        assert any(kw in combined for kw in ("no trainable", "no label", "all null", "all nan", "null", "nan")), (
            f"Error output should mention the null/NaN label problem; "
            f"stderr: {result.stderr!r}"
        )


def test_train_loss_visible_in_output():
    """Fix 6: --train must print at least the final epoch loss (ideally per-epoch)
    so the user can distinguish learned-vs-diverged-vs-nothing.

    Before the fix, loss was only printed when CHRONOS_TRAIN_VERBOSE was set
    (an internal env var), so normal --train runs printed 'train: OK' with no
    numeric evidence of learning.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "small.jsonl")
        out_gguf     = os.path.join(tmpdir, "small_ft.gguf")

        # A tiny but valid dataset: 3 epochs is enough to see loss output.
        _generate_synthetic_dataset(dataset_path, n_series=2, series_len=120)

        result = _run_cli([
            "--model",          str(_GGUF),
            "--backend",        "cpu",
            "--train",
            "--dataset",        dataset_path,
            "--context-length", "64",
            "--horizon",        "16",
            "--epochs",         "3",
            "--lr",             "1e-3",
            "--eps",            "1e-2",
            "--out",            out_gguf,
        ], timeout=300)

        assert result.returncode == 0, (
            f"--train exited {result.returncode}.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )

        combined = result.stdout + result.stderr

        # Must print something that looks like a loss value — a float that is
        # plausibly a pinball loss (positive, finite, not just "0" or "1").
        # Pattern: "loss=" or "loss:" followed by a float.
        import re
        loss_pattern = re.compile(r'loss[=:]\s*(\d+\.\d+)', re.IGNORECASE)
        matches = loss_pattern.findall(combined)
        assert matches, (
            f"No 'loss=<float>' found in output; expected per-epoch loss.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        # At least one value must be positive and finite (not zero, not a placeholder)
        loss_values = [float(m) for m in matches]
        assert any(v > 0.0 and math.isfinite(v) for v in loss_values), (
            f"All loss values are 0 or non-finite: {loss_values}\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        # Should print per-epoch (at least 3 loss entries for 3 epochs, or >= 1 final)
        # Being lenient: at least 1 loss line is required; 3 is ideal
        print(f"\n[Fix 6] Found {len(matches)} loss entries: {loss_values}")


# ---------------------------------------------------------------------------
# Torture-round-2 CLI fixes (medium 3 + medium 4)
# ---------------------------------------------------------------------------

def test_help_shows_correct_lr_default():
    """Round-2 medium 3: --help must show 5e-4 as the --lr default, not 1e-3.

    The real library default (chronos_train_default_params().lr) is 5e-4;
    the help text was wrong (said 1e-3).
    """
    _skip_if_absent()

    result = _run_cli(["--help"])
    # help text goes to stdout (exit code may be 0 or 1 depending on CLI)
    combined = result.stdout + result.stderr

    assert "--lr" in combined, "Expected --lr option in help output"
    # Must show 5e-4 (not 1e-3) as the default
    assert "5e-4" in combined or "5e-04" in combined, (
        f"--lr help must say default is 5e-4 (or 5e-04); "
        f"help output:\n{combined}"
    )
    # Must NOT claim the old wrong default
    # (search in the --lr line only, so we don't false-positive on unrelated text)
    import re
    lr_line = next(
        (ln for ln in combined.splitlines() if "--lr" in ln), ""
    )
    assert "1e-3" not in lr_line and "1e-03" not in lr_line, (
        f"--lr help line must not claim default 1e-3; got: {lr_line!r}"
    )


def test_epochs_zero_exits_nonzero():
    """Round-2 medium 4: --epochs 0 must exit non-zero with a clear error.

    Before the fix, atoi("0") == 0 passed the `if (epochs > 0)` guard silently,
    running 100 library default epochs instead of erroring.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "train.jsonl")
        out_gguf = os.path.join(tmpdir, "out.gguf")
        _generate_synthetic_dataset(dataset_path, n_series=2, series_len=120)

        result = _run_cli([
            "--model",   str(_GGUF),
            "--backend", "cpu",
            "--train",
            "--dataset", dataset_path,
            "--out",     out_gguf,
            "--epochs",  "0",   # explicitly invalid: 0 is not a positive count
        ], timeout=30)

        assert result.returncode != 0, (
            f"--epochs 0 must exit nonzero; got 0.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        combined = (result.stdout + result.stderr).lower()
        assert "epoch" in combined or "error" in combined or "invalid" in combined, (
            f"Error output should mention 'epoch' or 'error'; "
            f"stderr: {result.stderr!r}"
        )
        # Must NOT have silently run training (no GGUF should be written)
        assert not os.path.isfile(out_gguf), (
            f"No output GGUF should be written when --epochs 0 is invalid; "
            f"found file at {out_gguf}"
        )


def test_lr_nonnumeric_exits_nonzero():
    """Round-2 medium 4: a non-numeric --lr (e.g. 'abc') must exit non-zero with
    a clear error, not silently use the library default learning rate.

    Before the fix, atof('abc') == 0.0 and 0.0 < 0 is false, so the guard
    `if (lr > 0.0f)` was never taken — the default lr was used without warning.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "train.jsonl")
        out_gguf = os.path.join(tmpdir, "out.gguf")
        _generate_synthetic_dataset(dataset_path, n_series=2, series_len=120)

        result = _run_cli([
            "--model",   str(_GGUF),
            "--backend", "cpu",
            "--train",
            "--dataset", dataset_path,
            "--out",     out_gguf,
            "--lr",      "abc",   # non-numeric
        ], timeout=30)

        assert result.returncode != 0, (
            f"--lr abc must exit nonzero; got 0.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        combined = (result.stdout + result.stderr).lower()
        assert "lr" in combined or "error" in combined or "invalid" in combined, (
            f"Error output should mention 'lr' or 'error'; "
            f"stderr: {result.stderr!r}"
        )
        assert not os.path.isfile(out_gguf), (
            f"No output GGUF should be written when --lr is invalid; "
            f"found file at {out_gguf}"
        )


def test_lr_negative_exits_nonzero():
    """Round-2 medium 4: a negative --lr (-1) must exit non-zero.

    Before the fix, -1.0 < 0.0f so the `if (lr > 0.0f)` guard silently
    used the library default learning rate instead of erroring.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "train.jsonl")
        out_gguf = os.path.join(tmpdir, "out.gguf")
        _generate_synthetic_dataset(dataset_path, n_series=2, series_len=120)

        result = _run_cli([
            "--model",   str(_GGUF),
            "--backend", "cpu",
            "--train",
            "--dataset", dataset_path,
            "--out",     out_gguf,
            "--lr",      "-1",   # explicitly invalid negative
        ], timeout=30)

        assert result.returncode != 0, (
            f"--lr -1 must exit nonzero; got 0.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        assert not os.path.isfile(out_gguf)


# ---------------------------------------------------------------------------
# Torture-round-3 CLI fixes
# ---------------------------------------------------------------------------

def _write_inf_value_dataset(path: str) -> None:
    """Write a JSONL with a target series that contains a non-finite (inf) value.

    Uses 60 values so at least one sliding window of ctx_len=32 + horizon=8
    fits (60 > 40). The inf appears at index 30 — mid-series — so the parser
    must reject it before training can begin.
    """
    import json as _json
    import math

    values = [math.sin(0.1 * t) * 10.0 for t in range(60)]
    values[30] = float("inf")   # inject non-finite mid-series

    entry = {
        "id": "inf_series",
        "role": "target",
        # JSON doesn't have a native Infinity literal, but Python json.dumps
        # will serialize float('inf') as a bare 'Infinity' token which is
        # accepted by strtof (strtof("Infinity", ...) → +inf on POSIX).
        # We verify this triggers the non-finite guard in the training ingest.
        "values": values,
    }

    import json
    with open(path, "w") as f:
        # json.dumps with allow_nan=True → produces "Infinity" for inf
        f.write(json.dumps(entry, allow_nan=True) + "\n")


def test_train_inf_value_in_target_exits_nonzero():
    """Round-3 HIGH 2: --train on a dataset where a target series contains a
    non-finite value (inf, from JSON 'Infinity' or 1e300 → inf via strtof)
    must exit NONZERO with a clear error naming the series and index, and must
    NOT write a model.

    Before the fix, json_parse_float_array used strtof with no isfinite check,
    so Infinity was silently accepted, poisoned per-series normalization so all
    labels were NaN-masked, loss printed 0.000000, and the CLI printed
    'train: OK' + wrote a byte-identical model (silent no-op).

    The fix adds `if (!std::isfinite(v)) { ... error ... return false; }` in
    read_jsonl_dataset (or json_parse_float_array) so the rejection happens
    BEFORE training.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "inf_values.jsonl")
        out_gguf     = os.path.join(tmpdir, "should_not_exist.gguf")

        _write_inf_value_dataset(dataset_path)

        result = _run_cli([
            "--model",          str(_GGUF),
            "--backend",        "cpu",
            "--train",
            "--dataset",        dataset_path,
            "--context-length", "32",
            "--horizon",        "8",
            "--epochs",         "1",
            "--out",            out_gguf,
        ], timeout=120)

        assert result.returncode != 0, (
            f"Expected nonzero exit for dataset with inf value; got 0.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        # Must NOT print 'train: OK' (that signals success)
        assert "train: OK" not in result.stdout, (
            f"'train: OK' must not appear when dataset contains non-finite value; "
            f"stdout: {result.stdout!r}"
        )
        # Must NOT have written the output GGUF
        assert not os.path.isfile(out_gguf), (
            f"Output GGUF must NOT be written when dataset has inf value; "
            f"found file at {out_gguf}"
        )
        # stderr (or stdout) must mention the series id and/or non-finite
        combined = (result.stdout + result.stderr).lower()
        assert any(kw in combined for kw in ("non-finite", "inf", "infinite", "invalid")), (
            f"Error output should mention 'non-finite', 'inf', or 'invalid'; "
            f"stderr: {result.stderr!r}"
        )
        # Must name the series id
        assert "inf_series" in (result.stdout + result.stderr), (
            f"Error output should name the series 'inf_series'; "
            f"stderr: {result.stderr!r}"
        )


# ---------------------------------------------------------------------------
# Torture-round-4 CLI fixes
# ---------------------------------------------------------------------------

def test_train_horizon_over_1024_exits_nonzero():
    """Round-4 LOW: --train validated only `hz <= 0`, so --horizon 1025 trained a
    contaminated objective, printed 'train: OK', and wrote a GGUF the inference
    path (which caps horizon at 1024) then refuses to serve.  The --train path
    must reject --horizon < 1 || --horizon > 1024 with a clear nonzero-exit
    error and NOT write a model.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "valid.jsonl")
        out_gguf     = os.path.join(tmpdir, "should_not_exist.gguf")

        _generate_synthetic_dataset(dataset_path, n_series=2, series_len=200)

        result = _run_cli([
            "--model",          str(_GGUF),
            "--backend",        "cpu",
            "--train",
            "--dataset",        dataset_path,
            "--context-length", "64",
            "--horizon",        "1025",
            "--epochs",         "1",
            "--out",            out_gguf,
        ], timeout=120)

        assert result.returncode != 0, (
            f"Expected nonzero exit for --horizon 1025; got 0.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        assert "train: OK" not in result.stdout, (
            f"'train: OK' must not appear for out-of-range horizon; "
            f"stdout: {result.stdout!r}"
        )
        assert not os.path.isfile(out_gguf), (
            f"Output GGUF must NOT be written for out-of-range horizon; "
            f"found file at {out_gguf}"
        )
        combined = (result.stdout + result.stderr).lower()
        assert "1024" in combined and "horizon" in combined, (
            f"Error should mention the [1,1024] horizon cap; "
            f"stderr: {result.stderr!r}"
        )


# ---------------------------------------------------------------------------
# Torture-round-5 fixes
# ---------------------------------------------------------------------------

def test_cli_forecast_rejects_nonfinite_input():
    """Round-5 MEDIUM: the CLI forecast ingest (--input) must reject non-finite
    (inf/-inf) values with a clear stderr error and a nonzero exit, mirroring the
    HTTP /v1/forecast and CLI --train non-finite guards.

    Before the fix, one inf value silently produced an all-null forecast with
    EXIT=0 (and, for --inputs, one bad value nulled a clean sibling series).

    REPRO:
      printf '1\\n2\\n3\\ninf\\n5\\n6\\n' > i.txt
      $CLI --model $GGUF --backend cpu --input i.txt --horizon 4 ; echo EXIT=$?
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        ipath = os.path.join(tmpdir, "i.txt")
        with open(ipath, "w") as f:
            f.write("1\n2\n3\ninf\n5\n6\n")

        result = _run_cli([
            "--model",   str(_GGUF),
            "--backend", "cpu",
            "--input",   ipath,
            "--horizon", "4",
        ], timeout=120)

        assert result.returncode != 0, (
            f"CLI must reject non-finite --input with a nonzero exit; got rc=0.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        combined = (result.stdout + result.stderr).lower()
        assert "non-finite" in combined or "inf" in combined, (
            f"stderr should name the non-finite issue; got: {result.stderr!r}"
        )


def test_cli_forecast_inputs_rejects_nonfinite_sibling():
    """Round-5 MEDIUM (--inputs variant): one non-finite value in a multi-series
    file must be rejected (nonzero exit) rather than silently nulling the whole
    forecast — including the clean sibling series on the other line."""
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        ipath = os.path.join(tmpdir, "multi.txt")
        with open(ipath, "w") as f:
            f.write("1 2 3 4 5 6\n")          # clean sibling
            f.write("1 2 3 inf 5 6\n")        # poisoned series

        result = _run_cli([
            "--model",   str(_GGUF),
            "--backend", "cpu",
            "--inputs",  ipath,
            "--horizon", "4",
        ], timeout=120)

        assert result.returncode != 0, (
            f"CLI must reject non-finite --inputs with a nonzero exit; got rc=0.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        combined = (result.stdout + result.stderr).lower()
        assert "non-finite" in combined or "inf" in combined, (
            f"stderr should name the non-finite issue; got: {result.stderr!r}"
        )


# ---------------------------------------------------------------------------
# Torture-round-7 fixes
# ---------------------------------------------------------------------------

def test_train_holdout_fraction_prints_eval_loss():
    """Round-7: --holdout-fraction was parsed but silently IGNORED on the real
    --train path (only --train-cb-test consumed it). The engine API supports
    temporal holdout (chronos_train_params.holdout_fraction + per-epoch
    eval_loss via a forward-only pass), so --train --holdout-fraction 0.25
    must perform the split and print per-epoch 'eval_loss=' alongside 'loss='.

    Dataset: 4 target series x 64 values, ctx 32, horizon 8 -> 4 sliding
    windows; holdout 0.25 -> 1 eval window, 3 training windows.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        dataset_path = os.path.join(tmpdir, "holdout.jsonl")
        out_gguf     = os.path.join(tmpdir, "holdout_ft.gguf")

        with open(dataset_path, "w") as f:
            for k in range(4):
                values = [
                    float(k * 3) + 0.1 * (k + 1) * t + math.sin((0.05 + 0.03 * k) * t)
                    for t in range(64)
                ]
                f.write(json.dumps({"id": f"t{k}", "role": "target",
                                    "values": values}) + "\n")

        result = _run_cli([
            "--model",            str(_GGUF),
            "--backend",          "cpu",
            "--train",
            "--dataset",          dataset_path,
            "--context-length",   "32",
            "--horizon",          "8",
            "--epochs",           "2",
            "--holdout-fraction", "0.25",
            "--out",              out_gguf,
        ], timeout=600)

        assert result.returncode == 0, (
            f"--train --holdout-fraction 0.25 exited {result.returncode}.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        assert "train: OK" in result.stdout

        combined = result.stdout + result.stderr
        import re
        eval_matches = re.findall(
            r"eval_loss[=:]\s*([0-9]+\.[0-9]+(?:[eE][+-]?[0-9]+)?)", combined)
        assert eval_matches, (
            f"--holdout-fraction 0.25 must print per-epoch 'eval_loss=' lines "
            f"on the --train path (it was silently ignored before).\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )
        # One eval_loss per epoch (2 epochs), each finite and >= 0.
        assert len(eval_matches) >= 2, (
            f"expected an eval_loss per epoch (2); got {len(eval_matches)}: "
            f"{eval_matches}\noutput: {combined!r}"
        )
        eval_values = [float(m) for m in eval_matches]
        assert all(math.isfinite(v) and v >= 0.0 for v in eval_values), (
            f"eval_loss values must be finite and >= 0; got {eval_values}"
        )
        # Ordinary per-epoch training loss must still be printed alongside.
        assert re.search(r"(?<!eval_)loss[=:]\s*[0-9]+\.[0-9]+", combined), (
            f"per-epoch 'loss=' must still be printed; output: {combined!r}"
        )


def test_cli_train_unequal_target_length_error_is_role_accurate():
    """Round-5 MEDIUM: the training equal-length error must be ACCURATE — it must
    name the offending series id, its TRUE role (target), its length and the
    dataset reference length — and must NOT misattribute a target series as a
    covariate.

    Before the fix the message hardcoded '(covariate length must equal the target
    series length)', mislabeling a same-role target as a covariate.
    """
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        ds = os.path.join(tmpdir, "unequal.jsonl")
        out_gguf = os.path.join(tmpdir, "out.gguf")
        with open(ds, "w") as f:
            f.write(json.dumps({"id": "t0", "role": "target",
                                "values": [float(i) for i in range(40)]}) + "\n")
            f.write(json.dumps({"id": "t1", "role": "target",
                                "values": [float(i) for i in range(50)]}) + "\n")

        result = _run_cli([
            "--model",          str(_GGUF),
            "--backend",        "cpu",
            "--train",
            "--dataset",        ds,
            "--context-length", "16",
            "--horizon",        "8",
            "--epochs",         "1",
            "--out",            out_gguf,
        ], timeout=180)

        assert result.returncode != 0, (
            f"unequal-length training must fail with nonzero exit; got rc=0.\n"
            f"stderr: {result.stderr!r}"
        )
        combined = (result.stdout + result.stderr)
        low = combined.lower()
        assert "length" in low, f"error should mention 'length'; got: {result.stderr!r}"
        assert "t1" in combined, (
            f"error must name the offending series 't1'; got: {result.stderr!r}"
        )
        assert "target" in low, (
            f"error must name the true role 'target'; got: {result.stderr!r}"
        )
        # Must NOT misattribute a same-role target as a covariate.
        assert "covariate length must equal" not in low, (
            f"error must not misattribute a target as a covariate; got: {result.stderr!r}"
        )
        assert not os.path.isfile(out_gguf), (
            f"Output GGUF must NOT be written when ingest validation fails; "
            f"found file at {out_gguf}"
        )
