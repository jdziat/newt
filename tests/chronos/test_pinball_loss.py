"""T5 test: chronos_pinball_loss subgraph vs an independent numpy oracle.

The ``--pinball-test`` CLI path builds the pinball-loss subgraph with
``chronos_pinball_loss`` on a known ``out_pred`` [H, n_q, B] input leaf, computes
it on a CPU backend, and compares the result element-wise (max|diff| < 1e-5) to a
C host oracle.  This test:

  1. Runs ``llama-chronos-cli --pinball-test`` and asserts exit 0 +
     "pinball loss test: OK".
  2. Independently recomputes the expected pinball loss in numpy using the SAME
     deterministic host-data formulas the CLI uses, and checks the loss value the
     CLI prints agrees with the numpy oracle.

The standard pinball / quantile loss implemented is
    L[h,i,b] = q_i * relu(y - y_hat) + (1 - q_i) * relu(y_hat - y)
             = q_i * under + (1 - q_i) * over.

Skips if the CLI binary is absent.  (No GGUF fixture needed — the test path is
fully self-contained and requires no model.)
"""
from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np
import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"


def _skip_if_absent() -> None:
    if not _BIN.exists():
        pytest.skip(f"binary absent: {_BIN}")


# These constants MUST mirror run_pinball_test() in tools/llama-chronos/main.cpp.
_H, _N_Q, _B = 4, 21, 2


def _numpy_pinball_oracle() -> float:
    """Recompute the pinball loss in numpy from the same deterministic host data."""
    # out_pred[h,i,b] = 0.7*h - 1.3*b + 0.05*i - 1.0
    h = np.arange(_H, dtype=np.float32)[:, None, None]
    i = np.arange(_N_Q, dtype=np.float32)[None, :, None]
    b = np.arange(_B, dtype=np.float32)[None, None, :]
    pred = 0.7 * h - 1.3 * b + 0.05 * i - 1.0  # [H, n_q, B]

    # target[h,b] = 0.5*h + 0.2*b, broadcast over quantiles (ne1)
    target = (0.5 * h + 0.2 * b)  # [H, 1, B]

    # q[i] = (i+1)/(n_q+1); q1 = 1 - q
    q = (np.arange(_N_Q, dtype=np.float32) + 1.0) / (_N_Q + 1.0)
    q = q[None, :, None]  # [1, n_q, 1]
    q1 = 1.0 - q

    diff = pred - target
    over = np.maximum(diff, 0.0)    # relu(y_hat - y)
    under = np.maximum(-diff, 0.0)  # relu(y - y_hat)
    elems = q * under + q1 * over   # [H, n_q, B]
    return float(elems.astype(np.float64).sum())


def _run_pinball_test() -> str:
    _skip_if_absent()
    result = subprocess.run(
        [str(_BIN), "--pinball-test"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, (
        f"CLI exited with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return combined


def test_pinball_loss_ok():
    """The CLI's own (C host oracle) check passes."""
    output = _run_pinball_test()
    assert "pinball loss test: OK" in output, (
        f"'pinball loss test: OK' not found in output:\n{output}"
    )


def test_pinball_loss_matches_numpy_oracle():
    """The loss the CLI prints agrees with an independent numpy pinball oracle."""
    output = _run_pinball_test()
    m = re.search(r"pinball loss test: OK \(loss=([0-9.eE+-]+)", output)
    assert m, f"could not parse loss from output:\n{output}"
    cli_loss = float(m.group(1))

    expected = _numpy_pinball_oracle()
    assert abs(cli_loss - expected) < 1e-3, (
        f"CLI loss {cli_loss} != numpy oracle {expected} "
        f"(|diff|={abs(cli_loss - expected):.3e})"
    )
