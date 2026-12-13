"""T8 test: numerical gradient check (the Phase-2 backward correctness gate).

The ``--gradcheck`` CLI path element-wise compares the analytic ggml gradient
(read from the proven ggml_opt OPT-build path: snapshot weights -> one eval ->
read the raw grad-accumulator -> restore weights, so neither path updates the
weights) against a central finite difference of the SAME scalar loss, evaluated
on a separate forward-only graph that shares the model weight buffer.  By default
the loss is a SMOOTH deterministic linear projection of the prediction (rather
than the pinball loss) so the deep DiT backward is well conditioned for FD;
``CHRONOS_GRADCHECK_PINBALL=1`` drives the real pinball loss instead.  See
the Chronos gradient check notes.

This gate found and (root-caused to ggml, then fixed) a real backward bug: the
CPU ``ggml_rms_norm`` backward (``GGML_OP_RMS_NORM_BACK``) corrupted its upstream
gradient under output<->src0 in-place aliasing, producing wrong input gradients
for every rms_norm in a training graph and thus collapsing all gradients upstream
of the last normalization.  With the fix (ggml-cpu/ops.cpp) the full sampled set
passes.

Pass criterion is torch.autograd.gradcheck style: |g_fd - g_an| <= atol + rtol*|g|
with atol = 5e-3 (the f32 FD noise floor) and rtol = 5e-2 (f32 backward-through-12-
layers precision).  Both bounds are far inside any real-bug signal (the rms_norm
bug showed abs errors 0.1..1.7 / rel 100%+).
"""
from __future__ import annotations

import pathlib
import re
import subprocess

import pytest

_ROOT = pathlib.Path(__file__).resolve().parents[2]
_BIN = _ROOT / "build-cpu" / "bin" / "llama-chronos-cli"
_GGUF = _ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"


def _skip_if_absent() -> None:
    reasons = []
    if not _BIN.exists():
        reasons.append(f"binary absent: {_BIN}")
    if not _GGUF.exists():
        reasons.append(f"GGUF absent: {_GGUF}")
    if reasons:
        pytest.skip("; ".join(reasons))


def _run_gradcheck() -> subprocess.CompletedProcess:
    _skip_if_absent()
    return subprocess.run(
        [str(_BIN), "--model", str(_GGUF), "--backend", "cpu", "--gradcheck"],
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_gradcheck_harness_self_consistent():
    """Output-head/final-norm validity subset must agree -> FD machinery is sound.

    Exit code 2 means the harness itself is broken (validity subset disagreed); that
    must never happen.  We also positively require the validity summary to be a full
    pass exercising at least one non-trivial gradient.
    """
    result = _run_gradcheck()
    combined = result.stdout + result.stderr

    assert result.returncode != 2, (
        "gradcheck reported the HARNESS itself invalid (output-head validity subset "
        f"disagreed) -- the FD/analytic machinery is broken:\n{combined}"
    )

    m = re.search(
        r"gradcheck: validity\(output-head\) (\d+)/(\d+) passed \(non-trivial=(\d+)\)",
        combined,
    )
    assert m, f"could not parse validity summary from output:\n{combined}"
    passed, total, nontrivial = int(m.group(1)), int(m.group(2)), int(m.group(3))

    assert total > 0, f"no validity (output-head) checks were sampled:\n{combined}"
    assert nontrivial > 0, (
        f"validity subset exercised no non-trivial gradients (vacuous):\n{combined}"
    )
    assert passed == total, (
        f"output-head validity subset disagreed ({passed}/{total}) -- the FD-vs-"
        f"analytic machinery is unsound:\n{combined}"
    )


def test_gradcheck_full_within_tolerance():
    """Every sampled parameter element must match FD within atol+rtol (exit 0).

    Verifies the chronos training-graph backward element-wise, prioritising the
    group-attention path (group q/k/v/o + group rms-norm: the permute(0,2,3,1)/back,
    reg-token repeat and group-mask backward).  A non-zero exit here is a REAL backward
    discrepancy (a Phase-2 blocker), not noise: the output-head validity subset and the
    eps-stable large-gradient checks all pass.
    """
    result = _run_gradcheck()
    combined = result.stdout + result.stderr
    assert result.returncode == 0, (
        "gradcheck reported sampled elements outside atol+rtol (real backward "
        f"discrepancy):\n{combined}"
    )

    # Positively assert the headline + group-attention-path summary are a full pass.
    m = re.search(
        r"gradcheck: (\d+)/(\d+) passed .*group-attn path: (\d+)/(\d+) passed",
        combined,
    )
    assert m, f"could not parse gradcheck summary from output:\n{combined}"
    passed, total, gpassed, gtotal = (int(m.group(i)) for i in range(1, 5))
    assert passed == total, f"{total - passed}/{total} sampled checks failed:\n{combined}"
    assert gtotal > 0 and gpassed == gtotal, (
        f"group-attention path failed ({gpassed}/{gtotal}):\n{combined}"
    )
