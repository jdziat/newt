"""T6 test: one-step training eval through ggml_opt (optimizer-integration milestone).

The ``--train-smoke`` CLI path builds the full Chronos-2 forward + pinball-loss
graph at a small fixed shape (context_length=64, horizon=16, B=2), wires it through
``chronos_opt_init`` (AdamW, SUM loss, gradient clipping), and runs TWO eval steps.
It asserts internally that:
  - the reported loss is finite and > 0 on both steps, and
  - a sampled trainable weight (final RMSNorm) changes across the AdamW step.

On success the CLI prints:
  ``train smoke: OK (loss step1=..., step2=..., max|dW|=..., params=170)``

This test runs that path on the CPU backend and asserts exit 0 + the OK line, and
parses the printed values to independently confirm finite/positive loss, a non-zero
weight change, and the expected 170 trainable params.

Skips if either the CLI binary or the GGUF fixture is absent.
"""
from __future__ import annotations

import math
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


def _run_train_smoke() -> str:
    _skip_if_absent()
    result = subprocess.run(
        [str(_BIN), "--model", str(_GGUF), "--backend", "cpu", "--train-smoke"],
        capture_output=True,
        text=True,
        timeout=120,
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, (
        f"CLI exited with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}"
    )
    return combined


def test_train_smoke_ok():
    """The full forward+pinball+backward graph runs one eval step through ggml_opt."""
    output = _run_train_smoke()
    assert "train smoke: OK" in output, (
        f"'train smoke: OK' not found in output:\n{output}"
    )


def test_train_smoke_loss_finite_and_weights_change():
    """Loss is finite and > 0 on both steps; a sampled weight changes; 170 params marked."""
    output = _run_train_smoke()
    m = re.search(
        r"train smoke: OK \(loss step1=([0-9.eE+-]+), step2=([0-9.eE+-]+), "
        r"max\|dW\|=([0-9.eE+-]+), params=(\d+)\)",
        output,
    )
    assert m, f"could not parse train-smoke summary from output:\n{output}"

    loss1, loss2, max_dw, params = (
        float(m.group(1)),
        float(m.group(2)),
        float(m.group(3)),
        int(m.group(4)),
    )

    assert math.isfinite(loss1) and loss1 > 0.0, f"loss step1 not finite/positive: {loss1}"
    assert math.isfinite(loss2) and loss2 > 0.0, f"loss step2 not finite/positive: {loss2}"
    # The AdamW step must perturb the sampled weight well above f32 noise.
    assert max_dw > 1e-6, f"sampled weight did not change across the optimizer step: max|dW|={max_dw}"
    # A fully-loaded Chronos-2 marks all 170 weight tensors trainable.
    assert params == 170, f"expected 170 trainable params, got {params}"
