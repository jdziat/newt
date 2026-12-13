"""Integration test for the Chronos-2 C++ GGUF loader.

Skips if either the CLI binary or the GGUF fixture is absent — that is
the expected RED state before the binary is built.  Once built, the test
runs ``llama-chronos-cli --model <gguf> --print-hparams`` and asserts:
  - tensors_bound=170
  - d_model=768 n_layers=12 n_heads=12 d_kv=64 d_ff=3072
  - num_quantiles=21
  - instance_norm_eps=1e-05  layer_norm_epsilon=1e-06
  - context_length=8192  time_encoding_scale=8192
  - quantiles[10]=0.5
"""

import pathlib
import re
import subprocess

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN  = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"


# ---------------------------------------------------------------------------
# Skip guards (RED state before build)
# ---------------------------------------------------------------------------

def _skip_if_absent():
    reasons = []
    if not _BIN.exists():
        reasons.append(f"binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"fixture absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _run_hparams():
    _skip_if_absent()
    result = subprocess.run(
        [str(_BIN), "--model", str(_GGUF), "--print-hparams"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, (
        f"CLI exited with code {result.returncode}\n"
        f"stdout:\n{result.stdout}\n"
        f"stderr:\n{result.stderr}"
    )
    return result.stdout + result.stderr  # hparams may go to stdout or stderr


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_tensors_bound():
    output = _run_hparams()
    assert "tensors_bound=170" in output, (
        f"tensors_bound=170 not found in output:\n{output}"
    )


def test_core_hparams():
    output = _run_hparams()
    expected = [
        "d_model=768",
        "n_layers=12",
        "n_heads=12",
        "d_kv=64",
        "d_ff=3072",
        "num_quantiles=21",
        "context_length=8192",
        "time_encoding_scale=8192",
    ]
    missing = [kv for kv in expected if kv not in output]
    assert not missing, (
        f"Missing hparam fields {missing} in output:\n{output}"
    )


def test_epsilons():
    output = _run_hparams()
    # Allow minor floating-point formatting differences (1e-05 or 1e-5)
    assert re.search(r"instance_norm_eps=1e-0?5", output), (
        f"instance_norm_eps=1e-05 not found in output:\n{output}"
    )
    assert re.search(r"layer_norm_epsilon=1e-0?6", output), (
        f"layer_norm_epsilon=1e-06 not found in output:\n{output}"
    )


def test_quantile_midpoint():
    output = _run_hparams()
    # quantiles[10] should be 0.5 (median)
    assert re.search(r"quantiles\[10\]=0\.5", output), (
        f"quantiles[10]=0.5 not found in output:\n{output}"
    )
