"""Cross-backend parity tests for Chronos-2 CLI.

For each GPU backend that advertises itself via ``--list-backends``, runs the
same input series through both the CPU reference binary and the GPU binary,
captures all intermediate stage dumps, and asserts:

  1. All stage tensors are finite (NaN-free — bands can never mask NaN).
  2. Per-row parity within the ``_XTOL[backend]`` tolerance bands defined
     in ``scripts/chronos-parity.py``.
  3. Sentinel: ``allmasked_group`` fixture (all-NaN context patch) produces
     finite output on both CPU and GPU.
  4. allmasked_group uniform-mean invariant: ``block_00_group[b=0, l=0] -
     block_00_time[b=0, l=0]`` equals the same delta for b=1 (all-masked
     GroupSelfAttention → uniform attention → identical cross-series delta).
  5. Contiguity: running group 0 and group 1 of the two_group fixture
     independently gives predictions that match rows 0 and 2 from the
     combined run (cross-group isolation).
  6. B=1 vs B>1: univariate (B=1) prediction on Vulkan matches CPU reference.

Backends are discovered at runtime; tests are skipped if the binary or
backend is not available.
"""
from __future__ import annotations

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent.parent
BUILD_CPU = ROOT / "build-cpu" / "bin"
BUILD_GPU: dict[str, Path] = {
    "vulkan": ROOT / "build-vulkan" / "bin",
    "rocm":   ROOT / "build-rocm"   / "bin",
    "cuda":   ROOT / "build-cuda"   / "bin",  # validated 2026-07-02 (RTX PRO 6000, GGML_PREC_F32 fix)
}

# ---------------------------------------------------------------------------
# Child environment: strip HSA_OVERRIDE_GFX_VERSION so the gfx1151-compiled
# ROCm binary finds its own kernels.  The override is set system-wide on this
# Strix Halo box to work around older ROCm userspace; the native gfx1151 build
# does NOT need it and fails with "no kernel image available" if it is present.
# Stripping it for ALL child processes is safe: Vulkan and CPU ignore it.
# ---------------------------------------------------------------------------
_CHILD_ENV: dict[str, str] = {
    k: v for k, v in os.environ.items() if k != "HSA_OVERRIDE_GFX_VERSION"
}
GGUF = ROOT / "tests" / "chronos" / "fixtures" / "chronos-2.gguf"

# ---------------------------------------------------------------------------
# Load scripts/chronos-parity.py (compare_cpp_dumps lives there).
# ---------------------------------------------------------------------------
_spec = importlib.util.spec_from_file_location(
    "chronos_parity", ROOT / "scripts" / "chronos-parity.py"
)
_parity = importlib.util.module_from_spec(_spec)  # type: ignore[arg-type]
_spec.loader.exec_module(_parity)  # type: ignore[union-attr]


# ---------------------------------------------------------------------------
# Series file helpers
# ---------------------------------------------------------------------------

def _write_series(path: Path, values: np.ndarray) -> None:
    """Write past values as a single space-separated line; NaN → 'nan'."""
    line = " ".join(
        "nan" if np.isnan(v) else f"{float(v):.8g}" for v in values
    )
    path.write_text(line + "\n")


def _write_future_series(path: Path, past: np.ndarray, future: np.ndarray) -> None:
    """Write past on line 1, future on line 2 (ROLE=future CLI format)."""
    past_line = " ".join(f"{float(v):.8g}" for v in past)
    fut_line  = " ".join(f"{float(v):.8g}" for v in future)
    path.write_text(past_line + "\n" + fut_line + "\n")


# ---------------------------------------------------------------------------
# CLI runner
# ---------------------------------------------------------------------------

def _run_cli(cli: Path, args: list[str], timeout: int = 240) -> None:
    """Run Chronos CLI; suppress ggml device lines (stderr); raise on failure."""
    result = subprocess.run(
        [str(cli)] + args,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=_CHILD_ENV,
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"CLI returned {result.returncode}: {result.stderr[:600]}"
        )


# ---------------------------------------------------------------------------
# Session fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def series_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Write all fixture series text files; return base dir."""
    base = tmp_path_factory.mktemp("chronos_series")

    # 1. univariate: 256-element sin wave
    t256 = np.arange(256, dtype=np.float32)
    _write_series(base / "uv.txt", np.sin(t256 / 6.0))

    # 2. two_group: sin + cos waves, two groups with a NaN prefix on target_0.
    #    Matches dump_two_group_fixture(seed=42) in chronos-parity.py.
    rng = np.random.default_rng(42)
    target_0 = np.sin(t256 / 6.0).astype(np.float32)
    target_0[:10] = np.nan
    cov_0 = (0.5 + 0.1 * rng.standard_normal(256)).astype(np.float32)
    target_1 = np.cos(t256 / 6.0).astype(np.float32)
    cov_1 = (0.3 + 0.1 * rng.standard_normal(256)).astype(np.float32)
    _write_series(base / "tg_target0.txt", target_0)
    _write_series(base / "tg_cov0.txt", cov_0)
    _write_series(base / "tg_target1.txt", target_1)
    _write_series(base / "tg_cov1.txt", cov_1)

    # 3. covariate_numeric: regenerated from the same seed/formula as
    #    dump_covariate_fixture(seed=42) in scripts/chronos-parity.py.
    #    Avoids a dependency on the gitignored covariate_numeric.npz.
    rng_cn = np.random.default_rng(42)
    t_fut  = np.arange(48, dtype=np.float32)
    cn_target = np.sin(t256 / 6.0).astype(np.float32)
    cn_load   = (0.5 + 0.1 * rng_cn.standard_normal(256)).astype(np.float32)
    cn_t_past = (20.0 + 5.0 * np.sin(t256 / 20.0)
                 + 0.5 * rng_cn.standard_normal(256)).astype(np.float32)
    cn_t_fut  = (20.0 + 5.0 * np.sin(t_fut / 20.0 + 256.0 / 20.0)
                 + 0.5 * rng_cn.standard_normal(48)).astype(np.float32)
    _write_series(base / "cn_target.txt", cn_target)
    _write_series(base / "cn_load.txt", cn_load)
    _write_future_series(base / "cn_temp.txt", cn_t_past, cn_t_fut)

    # 4. allmasked_group: two series, both all-NaN in context patch 0.
    #    Matches dump_allmasked_group_fixture(history_length=250, seed=42).
    t250 = np.arange(250, dtype=np.float32)
    s0 = np.sin(t250 / 6.0).astype(np.float32); s0[:10] = np.nan
    s1 = np.cos(t250 / 6.0).astype(np.float32); s1[:10] = np.nan
    _write_series(base / "am_s0.txt", s0)
    _write_series(base / "am_s1.txt", s1)

    return base


def _fixture_args(fname: str, sd: Path, extra: list[str] | None = None) -> list[str]:
    """Return CLI args (without --dump-stages) for a named fixture."""
    s = str  # shorthand
    args_map: dict[str, list[str]] = {
        "univariate": [
            "-m", s(GGUF),
            "--series", f"{s(sd / 'uv.txt')}:target:0",
            "--horizon", "48",
        ],
        "two_group": [
            "-m", s(GGUF),
            "--series", f"{s(sd / 'tg_target0.txt')}:target:0",
            "--series", f"{s(sd / 'tg_cov0.txt')}:past:0",
            "--series", f"{s(sd / 'tg_target1.txt')}:target:1",
            "--series", f"{s(sd / 'tg_cov1.txt')}:past:1",
            "--horizon", "48",
        ],
        "covariate_numeric": [
            "-m", s(GGUF),
            "--series", f"{s(sd / 'cn_target.txt')}:target:0",
            "--series", f"{s(sd / 'cn_load.txt')}:past:0",
            "--series", f"{s(sd / 'cn_temp.txt')}:future:0",
            "--horizon", "48",
        ],
        "allmasked_group": [
            "-m", s(GGUF),
            "--series", f"{s(sd / 'am_s0.txt')}:target:0",
            "--series", f"{s(sd / 'am_s1.txt')}:target:0",
            "--horizon", "48",
        ],
    }
    a = args_map[fname]
    if extra:
        a = a + extra
    return a


FIXTURE_NAMES = ("univariate", "two_group", "covariate_numeric", "allmasked_group")


@pytest.fixture(scope="session")
def cpu_dumps(
    tmp_path_factory: pytest.TempPathFactory,
    series_dir: Path,
) -> dict[str, str]:
    """Run CPU dumps for all fixtures once per session. Returns {fixture: dump_dir}."""
    cli = BUILD_CPU / "llama-chronos-cli"
    if not cli.exists():
        pytest.skip(f"CPU binary not found: {cli}")

    base = tmp_path_factory.mktemp("cpu_dumps")
    dirs: dict[str, str] = {}

    for fname in FIXTURE_NAMES:
        out = base / fname
        out.mkdir()
        args = _fixture_args(fname, series_dir)
        _run_cli(cli, args + ["--dump-stages", str(out)])
        dirs[fname] = str(out)

    return dirs


@pytest.fixture(scope="session")
def available_backends() -> dict[str, Path]:
    """Return {backend: bin_dir} for backends present in --list-backends output."""
    found: dict[str, Path] = {}
    for backend, bin_dir in BUILD_GPU.items():
        cli = bin_dir / "llama-chronos-cli"
        if not cli.exists():
            continue
        try:
            out = subprocess.run(
                [str(cli), "--list-backends"],
                capture_output=True,
                text=True,
                timeout=10,
                env=_CHILD_ENV,
            )
            text = (out.stdout + out.stderr).lower()
            if backend in text:
                found[backend] = bin_dir
        except Exception:  # noqa: BLE001
            pass
    return found


# ---------------------------------------------------------------------------
# Parametrize: backend × fixture
# ---------------------------------------------------------------------------

_PARAM_IDS = [
    f"{b}-{f}" for b in BUILD_GPU for f in FIXTURE_NAMES
]
_PARAM_VALS = [(b, f) for b in BUILD_GPU for f in FIXTURE_NAMES]


@pytest.mark.parametrize("backend,fixture_name", _PARAM_VALS, ids=_PARAM_IDS)
def test_backend_parity(
    backend: str,
    fixture_name: str,
    available_backends: dict[str, Path],
    cpu_dumps: dict[str, str],
    series_dir: Path,
    tmp_path: Path,
) -> None:
    """GPU dump must match CPU reference within _XTOL[backend] bands."""
    if backend not in available_backends:
        pytest.skip(f"{backend} backend not available")

    gpu_cli = available_backends[backend] / "llama-chronos-cli"
    gpu_dump = tmp_path / "gpu_dump"
    gpu_dump.mkdir()

    args = _fixture_args(fixture_name, series_dir, extra=["--backend", backend])
    _run_cli(gpu_cli, args + ["--dump-stages", str(gpu_dump)])

    ref_dir  = cpu_dumps[fixture_name]
    test_dir = str(gpu_dump)

    print(f"\n--- compare_cpp_dumps: {backend} vs CPU | fixture={fixture_name} ---")
    results = _parity.compare_cpp_dumps(ref_dir, test_dir, backend)

    failures = [k for k, v in results.items() if not v["pass"]]
    nan_keys  = [k for k, v in results.items() if not v.get("finite", True)]

    assert not nan_keys, (
        f"{backend}/{fixture_name}: NaN in GPU stages: {nan_keys}"
    )
    assert not failures, (
        f"{backend}/{fixture_name}: {len(failures)} stage(s) failed parity:\n"
        + "\n".join(
            f"  {k}: max_abs={results[k]['max_abs']:.3e} (atol={results[k]['atol']:.0e}), "
            f"max_rel={results[k]['max_rel']:.3e} (rtol={results[k]['rtol']:.0e}), "
            f"worst_row={results[k]['worst_row']}"
            for k in failures
        )
    )


# ---------------------------------------------------------------------------
# Sentinel: allmasked_group finiteness on all backends
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", list(BUILD_GPU), ids=list(BUILD_GPU))
def test_allmasked_group_finite(
    backend: str,
    available_backends: dict[str, Path],
    series_dir: Path,
    tmp_path: Path,
) -> None:
    """allmasked_group: all-NaN context patch must produce finite output (no NaN leak)."""
    if backend not in available_backends:
        pytest.skip(f"{backend} backend not available")

    gpu_cli = available_backends[backend] / "llama-chronos-cli"
    dump = tmp_path / "dump"
    dump.mkdir()

    args = _fixture_args("allmasked_group", series_dir, extra=["--backend", backend])
    _run_cli(gpu_cli, args + ["--dump-stages", str(dump)])

    with open(dump / "manifest.json") as fh:
        manifest = json.load(fh)

    raw_keys = {"target_series", "cov_series"}  # raw inputs — NaN by design
    for stage in manifest["stages"]:
        key  = stage["key"]
        if key in raw_keys:
            continue
        data = np.fromfile(dump / stage["file"], dtype="<f4")
        assert np.all(np.isfinite(data)), (
            f"{backend}/allmasked_group: NaN in stage '{key}' "
            f"({int(np.sum(~np.isfinite(data)))} of {len(data)} elements)"
        )


# ---------------------------------------------------------------------------
# Sentinel: allmasked_group uniform-mean invariant (CPU)
#
# For GroupSelfAttention with PRE-NORM + residual:
#   output = hidden + attn_out
#   delta[b] = block_00_group[b, l=0] - block_00_time[b, l=0]
#            = attn_out[b, l=0]
#
# When patch l=0 is ALL-masked for ALL series in the group, GroupSelfAttention
# reduces to uniform average of V, which is the same for every query position
# and every batch row.  Therefore delta[b=0] ≈ delta[b=1] (max_abs < 1e-5).
# ---------------------------------------------------------------------------

def test_allmasked_group_uniform_mean_cpu(cpu_dumps: dict[str, str]) -> None:
    """CPU dump: uniform-mean invariant holds at l=0 for the allmasked_group fixture."""
    dump = Path(cpu_dumps["allmasked_group"])

    with open(dump / "manifest.json") as fh:
        manifest = json.load(fh)

    stages = {s["key"]: s for s in manifest["stages"]}

    def _load_3d(key: str) -> np.ndarray:
        """Load [ne0=C, ne1=L, ne2=B] binary and return (B, L, C) view."""
        sh = stages[key]["shape"]           # [C, L, B]
        C, L, B = sh[0], sh[1], sh[2]
        flat = np.fromfile(dump / stages[key]["file"], dtype="<f4")
        # ggml column-major: index = c + C*l + C*L*b
        # rows as per compare_cpp_dumps: row b = flat[C*L*b : C*L*(b+1)]
        rows = flat.reshape(B, L * C)      # (B, L*C)
        return rows.reshape(B, L, C)       # (B, L, C)

    g = _load_3d("block_00_group")   # (B=2, L, C=768)
    t = _load_3d("block_00_time")    # (B=2, L, C=768)

    # delta[b, l] = group[b, l] - time[b, l]  (= attn_out, no post-LN in PRE-NORM)
    delta = g - t                            # (2, L, 768)

    # At l=0 the full-group mask is all-SENTINEL → uniform attention
    # → same attn_out for every query → delta[0, l=0] ≈ delta[1, l=0]
    diff_l0 = np.abs(delta[0, 0] - delta[1, 0])     # (768,)
    diff_l1 = np.abs(delta[0, 1] - delta[1, 1])     # (768,) — non-zero expected

    max_abs_l0 = float(diff_l0.max())
    max_abs_l1 = float(diff_l1.max())

    assert max_abs_l0 < 1e-4, (
        f"Uniform-mean invariant violated at l=0: "
        f"max|delta[0]-delta[1]| = {max_abs_l0:.3e} (expected < 1e-4). "
        f"l=1 diff (non-uniform, reference only) = {max_abs_l1:.3e}."
    )
    # Sanity: l=1 is non-trivially different (confirms we're reading the right data)
    assert max_abs_l1 > 1e-6, (
        f"l=1 delta was trivially zero ({max_abs_l1:.3e}); "
        "check that l=0 vs l=1 indexing is correct."
    )


# ---------------------------------------------------------------------------
# Contiguity 1: cross-group isolation (CPU self-check)
#
# When two series belong to DIFFERENT groups (group_ids 0 vs 1), the
# GroupSelfAttention mask is ALL-SENTINEL for cross-group pairs.  Running
# the groups independently should therefore yield identical predictions.
# ---------------------------------------------------------------------------

def test_cross_group_isolation_cpu(
    cpu_dumps: dict[str, str],
    series_dir: Path,
    tmp_path: Path,
) -> None:
    """Predictions for each group run alone match those from the combined run."""
    cli = BUILD_CPU / "llama-chronos-cli"
    if not cli.exists():
        pytest.skip(f"CPU binary not found: {cli}")

    # Combined two_group prediction (from session-scope dump)
    combined_dump = Path(cpu_dumps["two_group"])
    with open(combined_dump / "manifest.json") as fh:
        m_combined = json.load(fh)
    combined_stages = {s["key"]: s for s in m_combined["stages"]}
    pred_combined = np.fromfile(
        combined_dump / combined_stages["prediction"]["file"], dtype="<f4"
    )
    pred_shape = combined_stages["prediction"]["shape"]  # [H=48, nQ=21, n_targets=2]
    # B = n_targets (last dim)
    n_targets = pred_shape[-1]
    n_per = len(pred_combined) // n_targets
    pred_rows = pred_combined.reshape(n_targets, n_per)  # (2, H*nQ)

    # Run group 0 alone
    g0_dump = tmp_path / "g0"
    g0_dump.mkdir()
    _run_cli(cli, [
        "-m", str(GGUF),
        "--series", f"{series_dir / 'tg_target0.txt'}:target:0",
        "--series", f"{series_dir / 'tg_cov0.txt'}:past:0",
        "--horizon", "48",
        "--dump-stages", str(g0_dump),
    ])
    with open(g0_dump / "manifest.json") as fh:
        m0 = {s["key"]: s for s in json.load(fh)["stages"]}
    pred_g0 = np.fromfile(g0_dump / m0["prediction"]["file"], dtype="<f4")  # (H*nQ,)

    # Run group 1 alone
    g1_dump = tmp_path / "g1"
    g1_dump.mkdir()
    _run_cli(cli, [
        "-m", str(GGUF),
        "--series", f"{series_dir / 'tg_target1.txt'}:target:1",
        "--series", f"{series_dir / 'tg_cov1.txt'}:past:1",
        "--horizon", "48",
        "--dump-stages", str(g1_dump),
    ])
    with open(g1_dump / "manifest.json") as fh:
        m1 = {s["key"]: s for s in json.load(fh)["stages"]}
    pred_g1 = np.fromfile(g1_dump / m1["prediction"]["file"], dtype="<f4")  # (H*nQ,)

    # Group 0 combined-row vs solo: should match exactly (same CPU, no cross-group)
    diff_g0 = np.abs(pred_rows[0] - pred_g0)
    diff_g1 = np.abs(pred_rows[1] - pred_g1)

    assert diff_g0.max() < 1e-5, (
        f"Cross-group isolation violated for group 0: "
        f"combined-row vs solo max_abs={diff_g0.max():.3e}"
    )
    assert diff_g1.max() < 1e-5, (
        f"Cross-group isolation violated for group 1: "
        f"combined-row vs solo max_abs={diff_g1.max():.3e}"
    )


# ---------------------------------------------------------------------------
# Contiguity 2: B=1 univariate CPU vs GPU (explicit single-series regression)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("backend", list(BUILD_GPU), ids=list(BUILD_GPU))
def test_univariate_b1_gpu_vs_cpu(
    backend: str,
    available_backends: dict[str, Path],
    cpu_dumps: dict[str, str],
    series_dir: Path,
    tmp_path: Path,
) -> None:
    """B=1 univariate prediction on GPU matches CPU within prediction _XTOL band."""
    if backend not in available_backends:
        pytest.skip(f"{backend} backend not available")

    gpu_cli = available_backends[backend] / "llama-chronos-cli"
    gpu_dump = tmp_path / "gpu"
    gpu_dump.mkdir()

    _run_cli(gpu_cli, [
        "-m", str(GGUF),
        "--series", f"{series_dir / 'uv.txt'}:target:0",
        "--horizon", "48",
        "--backend", backend,
        "--dump-stages", str(gpu_dump),
    ])

    # Load prediction from CPU dump
    cpu_dump = Path(cpu_dumps["univariate"])
    with open(cpu_dump / "manifest.json") as fh:
        m_cpu = {s["key"]: s for s in json.load(fh)["stages"]}
    pred_cpu = np.fromfile(cpu_dump / m_cpu["prediction"]["file"], dtype="<f4")

    # Load prediction from GPU dump
    with open(gpu_dump / "manifest.json") as fh:
        m_gpu = {s["key"]: s for s in json.load(fh)["stages"]}
    pred_gpu = np.fromfile(gpu_dump / m_gpu["prediction"]["file"], dtype="<f4")

    assert np.all(np.isfinite(pred_gpu)), f"{backend}: NaN in univariate prediction"

    atol, rtol = _parity._get_xtol("prediction", backend)
    diff = np.abs(pred_gpu - pred_cpu)
    rel  = diff / np.maximum(np.abs(pred_cpu), 1e-8)
    max_abs = float(diff.max())
    max_rel = float(rel.max())

    assert (max_abs <= atol) or (max_rel <= rtol), (
        f"{backend} univariate B=1 prediction parity failed: "
        f"max_abs={max_abs:.3e} (atol={atol:.0e}), "
        f"max_rel={max_rel:.3e} (rtol={rtol:.0e})"
    )
