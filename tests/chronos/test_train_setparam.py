"""T3/T4 tests: training support for Chronos-2.

T3 — chronos_mark_params:
  Runs ``llama-chronos-cli --model <gguf> --count-trainable-params`` and
  asserts:
    - the printed trainable-param count is in range [160, 200]   (sanity bounds)
    - the output contains "all F32: yes"

T4 — chronos_create_train_sched smoke test:
  Runs ``llama-chronos-cli --model <gguf> --backend cpu --train-sched-smoke``
  and asserts the output contains "train sched smoke: OK".

Skips if either the CLI binary or the GGUF fixture is absent.
"""
from __future__ import annotations

import pathlib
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


def _run_count_trainable_params() -> str:
    _skip_if_absent()
    result = subprocess.run(
        [str(_BIN), "--model", str(_GGUF), "--count-trainable-params"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"CLI exited with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return result.stdout + result.stderr


def test_trainable_param_count():
    """chronos_mark_params should mark ~170 tensors (all Chronos-2 weights are F32)."""
    output = _run_count_trainable_params()

    # Extract the count from "trainable params: N (all F32: ...)"
    import re
    m = re.search(r"trainable params:\s*(\d+)", output)
    assert m, f"'trainable params: N' not found in output:\n{output}"
    count = int(m.group(1))
    assert 160 <= count <= 200, (
        f"Unexpected trainable param count {count} (expected 160–200):\n{output}"
    )


def test_all_f32():
    """All Chronos-2 tensors must be F32 — no skipped non-F32 tensors."""
    output = _run_count_trainable_params()
    assert "all F32: yes" in output, (
        f"'all F32: yes' not found in output:\n{output}"
    )


# ---------------------------------------------------------------------------
# T4 — chronos_create_train_sched smoke test
# ---------------------------------------------------------------------------

def test_train_sched_smoke():
    """T4: chronos_create_train_sched constructs a valid sched; trivial graph computes correctly.

    Runs --train-sched-smoke on the CPU backend and asserts the CLI prints
    "train sched smoke: OK" with exit code 0.
    """
    _skip_if_absent()
    result = subprocess.run(
        [str(_BIN), "--model", str(_GGUF), "--backend", "cpu", "--train-sched-smoke"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    combined = result.stdout + result.stderr
    assert result.returncode == 0, (
        f"CLI exited with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    assert "train sched smoke: OK" in combined, (
        f"'train sched smoke: OK' not found in output:\n{combined}"
    )
