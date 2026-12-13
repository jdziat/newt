"""P3-T3: GPU-vs-CPU gradient parity smoke (the GPU-default training gate).

The ``--gradparity BACKEND`` CLI path compares the analytic ggml gradient vector
(snapshot weights -> one ggml_opt eval -> read raw grad-acc -> restore) on a CPU
reference context against a second context loaded on BACKEND.  It exercises the
same B=2 smooth-linear-loss fixture and weight-class sample set as gradcheck (T8).

Purpose: verify that the GPU backward pass agrees with CPU within a defensible
tolerance (atol=1e-2, rtol=1e-1).  The CPU-self case (``--gradparity cpu``) must
yield max rel ~0, proving the harness itself is sound regardless of GPU availability.

Exit codes: 0 = all within tolerance, 1 = tolerance failure, 2 = backend unavailable
(treat as SKIP, not FAIL), 3 = setup/compute error.
"""
from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_CPU_BIN    = _ROOT / "build-cpu"    / "bin" / "llama-chronos-cli"
_VULKAN_BIN = _ROOT / "build-vulkan" / "bin" / "llama-chronos-cli"
_CUDA_BIN   = _ROOT / "build-cuda"   / "bin" / "llama-chronos-cli"

# Per-target binary: each GPU build links the CPU backend too, so a single
# process loads the CPU reference ctx and the GPU ctx and compares gradients.
_TARGET_BIN = {"vulkan": _VULKAN_BIN, "cuda": _CUDA_BIN}

# Backend-specific max-rel ceilings for the gradparity summary.
# cuda: with GGML_PREC_F32 honored end-to-end (no TF32), measured max_rel is
#       ~4e-6 on the RTX PRO 6000 (2026-07-02); 1e-4 gives 25x headroom while
#       still failing hard if any F32 matmul regresses to TF32 (measured
#       TF32 max_rel: 1.4e-1, five orders of magnitude above this ceiling).
# vulkan: FP16 accumulation in the forward feeds the backward; only the CLI's
#       built-in atol=1e-2/rtol=1e-1 gate applies (no extra ceiling).
_MAX_REL_CEILING = {"cuda": 1e-4}
_GGUF       = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"

_WITHIN_TOL_RE = re.compile(
    r"gradparity\[([^\]]+)\]:\s+(\d+)/(\d+)\s+within tol\s+\(max rel=([\d.e+\-]+)\s+max abs=([\d.e+\-]+)"
)


def _run_gradparity(binary: pathlib.Path, target_backend: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(binary), "--model", str(_GGUF), "--backend", "cpu",
         "--gradparity", target_backend],
        capture_output=True,
        text=True,
        timeout=600,
    )


# ---------------------------------------------------------------------------
# CPU-self case: always run, proves harness soundness.
# Two independently-loaded CPU ctxes execute the same deterministic f32 ops
# and must produce bit-identical gradients (max rel ~ 0).
# ---------------------------------------------------------------------------

def test_gradparity_cpu_self():
    """CPU-vs-CPU parity must pass with max rel ~0 (harness soundness proof).

    This test does NOT require a GPU and is always run.  If the binary is absent
    (build-cpu not compiled) the test is skipped.
    """
    if not _CPU_BIN.exists():
        pytest.skip(f"build-cpu binary absent: {_CPU_BIN}")
    if not _GGUF.exists():
        pytest.skip(f"GGUF fixture absent: {_GGUF}")

    r = _run_gradparity(_CPU_BIN, "cpu")
    combined = r.stdout + r.stderr

    # Exit code 2 = backend unavailable (CPU always available — would be a bug)
    assert r.returncode != 2, (
        "gradparity[cpu] reported CPU as unavailable — that is a bug:\n" + combined
    )
    assert r.returncode == 0, (
        f"gradparity[cpu] failed (exit {r.returncode}); expected max rel ~0:\n{combined}"
    )
    assert "within tol" in combined, (
        f"'within tol' not found in output:\n{combined}"
    )

    m = _WITHIN_TOL_RE.search(combined)
    assert m, f"could not parse gradparity summary from output:\n{combined}"
    passed, total = int(m.group(2)), int(m.group(3))
    max_rel  = float(m.group(4))
    max_abs  = float(m.group(5))

    assert passed == total, f"CPU-self: {total - passed}/{total} checks failed:\n{combined}"
    # CPU-vs-CPU: same deterministic f32 computation → expect exact match (< 1e-6).
    assert max_rel < 1e-5, (
        f"CPU-self max rel={max_rel:.3e} is unexpectedly large (expected ~0 for "
        f"two CPU ctxes from the same gguf):\n{combined}"
    )
    assert max_abs < 1e-5, (
        f"CPU-self max abs={max_abs:.3e} is unexpectedly large:\n{combined}"
    )


# ---------------------------------------------------------------------------
# GPU parity cases: skip gracefully when backend unavailable.
# These use the Vulkan binary (links both CPU and Vulkan backends) so a single
# process loads the CPU reference and the Vulkan ctx and compares them.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("target_backend", ["vulkan", "cuda"])
def test_gradparity_gpu_matches_cpu(target_backend: str):
    """GPU analytic grads must match CPU within atol=1e-2/rtol=1e-1.

    Skips automatically when:
    - The build-vulkan binary is absent (backend not compiled), OR
    - The binary reports "backend unavailable" (no device present at runtime).

    A tolerance FAILURE is reported as a REAL finding (GPU backward discrepancy)
    and should be escalated as DONE_WITH_CONCERNS, not silenced.
    """
    target_bin = _TARGET_BIN[target_backend]
    if not target_bin.exists():
        pytest.skip(f"{target_bin.parent.parent.name} binary absent: {target_bin}")
    if not _GGUF.exists():
        pytest.skip(f"GGUF fixture absent: {_GGUF}")

    r = _run_gradparity(target_bin, target_backend)
    combined = r.stdout + r.stderr

    if r.returncode == 2 or "backend unavailable" in combined:
        pytest.skip(f"{target_backend} backend not present on this host")

    assert r.returncode == 0, (
        f"gradparity[{target_backend}] failed (exit {r.returncode}) — GPU backward "
        f"discrepancy detected.  Escalate as DONE_WITH_CONCERNS with the numbers below.\n"
        f"{combined}"
    )
    assert "within tol" in combined, (
        f"'within tol' not found in output for {target_backend}:\n{combined}"
    )

    m = _WITHIN_TOL_RE.search(combined)
    assert m, f"could not parse gradparity summary:\n{combined}"
    passed, total = int(m.group(2)), int(m.group(3))
    assert passed == total, (
        f"gradparity[{target_backend}]: {total - passed}/{total} elements outside "
        f"atol+rtol — GPU backward discrepancy:\n{combined}"
    )

    ceiling = _MAX_REL_CEILING.get(target_backend)
    if ceiling is not None:
        max_rel = float(m.group(4))
        assert max_rel < ceiling, (
            f"gradparity[{target_backend}]: max rel={max_rel:.3e} exceeds the "
            f"{ceiling:.0e} ceiling — an F32 matmul likely regressed to reduced "
            f"precision (TF32). Training on this backend would silently degrade; "
            f"see the GGML_PREC_F32 plumbing in ggml_cuda_mul_mat / out-prod.cu "
            f"and chronos_mul_mat in llama-chronos.cpp.\n{combined}"
        )
