"""Phase-3 Task 2 — GGUF pre-serve validation gate.

Three cases:
  (a) base validates against itself                   → exit 0, "VALIDATE ok"
  (b) 0-epoch save round-trip (save-roundtrip)       → exit 0, "VALIDATE ok"
  (c) truncated file (first 1 MiB of base)           → exit !=0, "VALIDATE fail"

CLI convention:
  --model <cand.gguf>  -- candidate (fine-tune to validate)
  --validate-against <base.gguf>  -- reference base model

Skips if the CLI binary or the GGUF fixture is absent.
"""
from __future__ import annotations

import pathlib
import subprocess

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN  = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"

BASE = str(_GGUF)


def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF fixture absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


def run_cli(*args: str):
    return subprocess.run(
        [str(_BIN), *args],
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_validate_passes_base_and_fails_truncated(tmp_path: pathlib.Path) -> None:
    _skip_if_absent()

    # (a) base validates against itself — must pass
    ok = run_cli("--model", BASE, "--backend", "cpu", "--validate-against", BASE)
    assert ok.returncode == 0, (
        f"Expected exit 0; got {ok.returncode}\n"
        f"stdout: {ok.stdout!r}\nstderr: {ok.stderr!r}"
    )
    assert "VALIDATE ok" in ok.stdout, (
        f"Expected 'VALIDATE ok' in stdout\nstdout: {ok.stdout!r}\nstderr: {ok.stderr!r}"
    )

    # (b) 0-epoch save round-trip: save weights (no training) then validate against base
    rt_path = str(tmp_path / "roundtrip.gguf")
    save_r = run_cli("--model", BASE, "--backend", "cpu", "--save-roundtrip", rt_path)
    assert save_r.returncode == 0, (
        f"save-roundtrip failed: rc={save_r.returncode}\nstderr: {save_r.stderr!r}"
    )
    rt_ok = run_cli("--model", rt_path, "--backend", "cpu", "--validate-against", BASE)
    assert rt_ok.returncode == 0, (
        f"round-trip validate failed: rc={rt_ok.returncode}\n"
        f"stdout: {rt_ok.stdout!r}\nstderr: {rt_ok.stderr!r}"
    )
    assert "VALIDATE ok" in rt_ok.stdout, (
        f"Expected 'VALIDATE ok' in stdout\nstdout: {rt_ok.stdout!r}\nstderr: {rt_ok.stderr!r}"
    )

    # (c) truncated copy (first 1 MiB) must fail with a message mentioning
    #     tensors or metadata
    bad = tmp_path / "bad.gguf"
    bad.write_bytes(pathlib.Path(BASE).read_bytes()[: 1 << 20])
    r = run_cli("--model", BASE, "--backend", "cpu", "--validate-against", str(bad))
    assert r.returncode != 0, (
        f"Expected non-zero exit; got {r.returncode}\n"
        f"stdout: {r.stdout!r}\nstderr: {r.stderr!r}"
    )
    assert "VALIDATE fail" in r.stdout, (
        f"Expected 'VALIDATE fail' in stdout\nstdout: {r.stdout!r}\nstderr: {r.stderr!r}"
    )
