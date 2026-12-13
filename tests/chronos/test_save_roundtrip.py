"""T9 — GGUF save/reload round-trip parity test.

Invokes the CLI --save-roundtrip flag which:
  1. Loads the model.
  2. Forecasts a fixed synthetic series → F_base.
  3. Saves to a temporary GGUF (no training — weights unchanged).
  4. Reloads from the temporary GGUF.
  5. Forecasts the SAME series → F_reload.
  6. Asserts F_reload == F_base bit-identically (max|diff| < 1e-6).

Skips if the CLI binary or the GGUF fixture is absent.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import tempfile

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN  = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"


def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF fixture absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


def test_save_roundtrip_bit_identical() -> None:
    """save-roundtrip: OK (max|diff|=0.00e+00) — weights unchanged round-trip."""
    _skip_if_absent()

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = os.path.join(tmpdir, "chronos-rt.gguf")

        result = subprocess.run(
            [
                str(_BIN),
                "--model", str(_GGUF),
                "--save-roundtrip", out_path,
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )

        # Print stderr for diagnostics on failure.
        if result.returncode != 0:
            print("STDERR:", result.stderr)
            print("STDOUT:", result.stdout)

        assert result.returncode == 0, (
            f"CLI exited with {result.returncode}.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )

        # The CLI prints "save-roundtrip: OK (max|diff|=...)" to stdout.
        assert "save-roundtrip: OK" in result.stdout, (
            f"Expected 'save-roundtrip: OK' in stdout.\n"
            f"stdout: {result.stdout!r}\nstderr: {result.stderr!r}"
        )

        # Verify bit-identical: the max|diff| must be 0.00e+00.
        assert "max|diff|=0.00e+00" in result.stdout, (
            f"Expected bit-identical result (max|diff|=0.00e+00).\n"
            f"stdout: {result.stdout!r}"
        )

        # The temporary GGUF should be cleaned up with tmpdir — verify it was created.
        # (The CLI already deleted its handle to it; tmpdir cleanup handles the file.)
