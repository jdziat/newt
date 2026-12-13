"""Phase-3 Task 1: progress/loss callback + cooperative cancel.

The ``--train-cb-test`` CLI smoke trains a synthetic overfit dataset for N epochs
with a callback that:
  (a) records every invocation, printing ``CB epoch <e> window <w> ...`` lines, and
  (b) requests cancellation after the K-th epoch (by returning false when epoch >= K).

Assertions:
  - At least one ``CB ...`` line was emitted per epoch that ran.
  - Epoch indices are monotonic non-decreasing.
  - The run stopped early: ``RESULT cancelled=1`` present and ``epochs_run < n_epochs``.
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN  = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"


def _parse_cb_lines(stdout: str) -> list[dict]:
    """Parse ``CB epoch <e> window <w> mean=<m> wl=<l> nw=<n> eval=<v> mpl=<v> wpl=<v>``
    lines into dicts.  Positional fields (epoch/window) + key=value fields."""
    out = []
    for l in stdout.splitlines():
        if not l.startswith("CB "):
            continue
        toks = l.split()
        d = {"epoch": int(toks[2]), "window": int(toks[4])}
        for t in toks[5:]:
            if "=" in t:
                k, v = t.split("=", 1)
                d[k] = float(v)
        out.append(d)
    return out


def _run_cb_test(extra: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run([str(_BIN), "--model", str(_GGUF), "--backend", "cpu",
                           "--train-cb-test"] + extra,
                          capture_output=True, text=True, timeout=600)


def test_holdout_eval_loss_reported():
    """Gate-fix R1: in-loop temporal holdout eval + per-label loss reporting.

    (a) with holdout_fraction=0.25 end-of-epoch callbacks carry eval_loss >= 0
        and mean_loss_per_label >= 0;
    (b) per-window callbacks carry eval_loss == -1 (and mpl == -1, wpl >= 0);
    (c) with holdout_fraction=0.0 every callback has eval_loss == -1;
    (d) determinism: two holdout_fraction=0 runs with the same seed produce
        identical final forecasts (reporting-only — no dynamics change).
    """
    if not _BIN.exists() or not _GGUF.exists():
        pytest.skip("cli or fixture absent")

    # (a) + (b): holdout active.
    out = _run_cb_test(["--epochs", "2", "--holdout-fraction", "0.25"])
    assert out.returncode == 0, out.stderr
    cbs = _parse_cb_lines(out.stdout)
    assert cbs, "no callback lines emitted"
    assert all("nw" in d and "eval" in d and "mpl" in d and "wpl" in d for d in cbs), \
        f"callback lines missing holdout fields: {out.stdout}"
    epoch_end = [d for d in cbs if d["window"] == int(d["nw"])]
    per_win   = [d for d in cbs if d["window"] <  int(d["nw"])]
    assert epoch_end, "no end-of-epoch callbacks"
    assert per_win,   "no per-window callbacks"
    for d in epoch_end:
        assert d["eval"] >= 0.0, f"end-of-epoch eval_loss must be >= 0 with holdout: {d}"
        assert d["mpl"]  >= 0.0, f"end-of-epoch mean_loss_per_label must be >= 0: {d}"
        assert d["wpl"]  == -1.0, f"end-of-epoch last_window_loss_per_label must be -1: {d}"
    for d in per_win:
        assert d["eval"] == -1.0, f"per-window eval_loss must be -1: {d}"
        assert d["mpl"]  == -1.0, f"per-window mean_loss_per_label must be -1: {d}"
        assert d["wpl"]  >= 0.0,  f"per-window last_window_loss_per_label must be >= 0: {d}"

    # (c): holdout disabled — every callback has eval_loss == -1.
    out0 = _run_cb_test(["--epochs", "2", "--holdout-fraction", "0.0"])
    assert out0.returncode == 0, out0.stderr
    cbs0 = _parse_cb_lines(out0.stdout)
    assert cbs0, "no callback lines emitted (holdout=0)"
    assert all(d["eval"] == -1.0 for d in cbs0), \
        f"holdout_fraction=0 must never report eval_loss: {out0.stdout}"

    # (d): determinism — same seed, holdout=0, identical final forecasts.
    out0b = _run_cb_test(["--epochs", "2", "--holdout-fraction", "0.0"])
    assert out0b.returncode == 0, out0b.stderr
    fc_a = [l for l in out0.stdout.splitlines()  if l.startswith("FORECAST ")]
    fc_b = [l for l in out0b.stdout.splitlines() if l.startswith("FORECAST ")]
    assert fc_a and fc_b, "no FORECAST fingerprint lines emitted"
    assert fc_a == fc_b, "same seed + holdout=0 must produce identical forecasts"


def test_holdout_eval_is_side_effect_free():
    """Forward-only holdout evaluation must not perturb the trained weights.

    The end-of-epoch holdout eval runs a forward pass over held-out windows to
    report eval_loss.  Train twice with an identical seed + holdout_fraction=0.25
    and assert byte-identical FORECAST fingerprints.

    Scope of this proof: it catches NONDETERMINISTIC side effects of the eval
    pass (stray RNG advances, buffer races, iteration-order leaks).  A
    deterministic leak (e.g. the eval pass consistently updating weights the
    same way in both runs) would perturb both runs identically and still pass —
    that case is excluded by code inspection of ggml_opt_set_forward_only
    (identity AdamW: alpha=0, beta1=beta2=1, wd=0; iter/opt_i frozen), not by
    this test.

    This complements the holdout=0 determinism check in (d) above and the live
    holdout=0 e2e in test_train_multivariate.py::test_training_determinism_byte_identical.
    """
    if not _BIN.exists() or not _GGUF.exists():
        pytest.skip("cli or fixture absent")

    out_a = _run_cb_test(["--epochs", "2", "--holdout-fraction", "0.25"])
    assert out_a.returncode == 0, out_a.stderr
    out_b = _run_cb_test(["--epochs", "2", "--holdout-fraction", "0.25"])
    assert out_b.returncode == 0, out_b.stderr

    fc_a = [l for l in out_a.stdout.splitlines() if l.startswith("FORECAST ")]
    fc_b = [l for l in out_b.stdout.splitlines() if l.startswith("FORECAST ")]
    assert fc_a and fc_b, "no FORECAST fingerprint lines emitted"
    assert fc_a == fc_b, (
        "same seed + holdout_fraction=0.25 must produce identical forecasts — "
        "the forward-only holdout eval must be side-effect-free")


def test_train_callback_fires_and_cancels():
    if not _BIN.exists() or not _GGUF.exists():
        pytest.skip("cli or fixture absent")
    out = subprocess.run([str(_BIN), "--model", str(_GGUF), "--backend", "cpu",
                          "--train-cb-test", "--epochs", "6", "--cancel-after-epoch", "2"],
                         capture_output=True, text=True, timeout=600)
    assert out.returncode == 0, out.stderr
    lines = [l for l in out.stdout.splitlines() if l.startswith("CB ")]
    assert lines, "no callback lines emitted"
    # Parse epoch indices in EMISSION order ("CB epoch <e> window <w> ...") and assert
    # the callback observed epochs monotonically non-decreasing (a real ordering check,
    # not a tautology over a pre-sorted set).
    seq = [int(l.split()[2]) for l in lines]
    assert all(b >= a for a, b in zip(seq, seq[1:])), f"epoch indices not monotonic: {seq}"
    assert seq[0] == 0, f"first observed epoch should be 0, got {seq[0]}"
    assert max(seq) <= 2, f"cancel-after-epoch=2 should not observe epoch >2: {seq}"
    assert "RESULT cancelled=1" in out.stdout
    run = int([l for l in out.stdout.splitlines() if l.startswith("RESULT")][0].split("epochs_run=")[1].split()[0])
    assert run < 6, f"expected early stop, ran {run} epochs"
