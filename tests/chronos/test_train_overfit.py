"""T7 test: overfit-convergence proof (the optimizer actually LEARNS).

The ``--train-overfit`` CLI path builds a small synthetic dataset with a clearly
learnable trend+seasonality pattern (3 TARGET + 1 PAST_COVARIATE series), enumerates
exactly ONE window (one batch), and trains it for many AdamW steps through the T7
``chronos_train`` driver (static-shape graph reuse, target-only row mask, context-
derived loc/scale + arcsinh target normalization).

Unlike the T6 ``--train-smoke`` (which only proved the graph RUNS — one step, loss
finite & weights changed), this asserts the loss DECREASES substantially across the
run, proving the gradients drive the model toward the data.

On success the CLI prints (and returns exit 0):
  ``train overfit: loss <init> -> <final> (ratio X), windows=1, B=4``
with ratio = final/init < 0.5.

This test runs that path on the CPU backend and asserts exit 0, the printed ratio
< 0.5, and that the final loss is strictly below the initial loss.

Skips if either the CLI binary or the GGUF fixture is absent.
"""
from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN  = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"


def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


def _run_train_overfit() -> str:
    _skip_if_absent()
    result = subprocess.run(
        [str(_BIN), "--model", str(_GGUF), "--backend", "cpu", "--train-overfit"],
        capture_output=True,
        text=True,
        timeout=300,
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, (
        f"CLI exited with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return combined


def test_train_overfit_loss_decreases():
    """One batch trained many steps: the loss must drop to < 0.5x its initial value."""
    output = _run_train_overfit()
    m = re.search(
        r"train overfit: loss ([0-9.eE+-]+) -> ([0-9.eE+-]+) \(ratio ([0-9.eE+-]+)\)",
        output,
    )
    assert m, f"could not parse train-overfit summary from output:\n{output}"

    init, final, ratio = float(m.group(1)), float(m.group(2)), float(m.group(3))

    # The model must actually LEARN: final loss strictly and substantially below init.
    assert final < init, f"loss did not decrease: init={init} final={final}"
    assert ratio < 0.5, f"loss did not halve: ratio={ratio} (init={init} final={final})"
