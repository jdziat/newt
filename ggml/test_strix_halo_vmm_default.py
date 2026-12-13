"""Regression test: GGML_HIP_NO_VMM should stay ON until the
multi-mapping HIP VMM bug on RDNA3.5 (gfx1151 / Strix Halo) is fixed.

This test replaces an earlier (incorrect) version that asserted the
default should be OFF based on the attribute query reporting VMM
support. End-to-end testing on Strix Halo (Ryzen AI Max+ 395, ROCm
7.1.1) revealed that ggml_cuda_pool_vmm crashes at runtime:

    ggml/src/ggml-cuda/ggml-cuda.cu:502: HipVMM Failure: invalid argument

at the cuMemSetAccess call on the *second* chunk allocated through
the pool. The basic VMM API works (single reserve + map + setAccess
+ memset succeeds; see rocm-systems/projects/clr/strix_halo_vmm_smoke.cpp),
but the pool's pattern of "one large reservation + multiple maps at
offsets within it" does not. Standalone reproducer at
rocm-systems/projects/clr/strix_halo_vmm_pool_repro.cpp hits the same
failure in ~50 lines.

Until the underlying ROCm/HIP issue is resolved, GGML_HIP_NO_VMM must
stay ON. Setting it OFF crashes the process during normal inference.

Run with: python3 -m pytest test_strix_halo_vmm_default.py
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CMAKELISTS = ROOT / "CMakeLists.txt"


def _option_default(name: str) -> str:
    text = CMAKELISTS.read_text()
    pattern = re.compile(
        rf'^\s*option\(\s*{re.escape(name)}\s+"[^"]*"\s+(\w+)\s*\)',
        re.MULTILINE,
    )
    m = pattern.search(text)
    assert m is not None, f"option({name} ...) not found in {CMAKELISTS}"
    return m.group(1)


def test_ggml_hip_no_vmm_defaults_on_until_strix_halo_bug_fixed():
    """If this fails (default flipped to OFF), HIP builds will compile
    in the VMM pool path; on RDNA3.5 silicon the pool will crash on
    the second pool chunk via cuMemSetAccess returning invalid argument.
    Before changing this default to OFF, verify the multi-mapping
    pattern works on gfx1151 by running:
        rocm-systems/projects/clr/strix_halo_vmm_pool_repro
    Exit 0 from that reproducer is the prerequisite.
    """
    default = _option_default("GGML_HIP_NO_VMM")
    assert default == "ON", (
        f"GGML_HIP_NO_VMM default is {default}; expected ON. With it OFF "
        "on RDNA3.5 (Strix Halo / gfx1151), ggml_cuda_pool_vmm at "
        "ggml-cuda.cu:502 crashes the process at runtime with "
        "'HipVMM Failure: invalid argument' on the second pool chunk's "
        "cuMemSetAccess. Re-enable only after running "
        "strix_halo_vmm_pool_repro and getting exit 0."
    )
