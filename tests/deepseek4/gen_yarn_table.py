"""YaRN rotary reference tables at the PRODUCTION values of DeepSeek-V4-Flash-0731 (Task 12.5 step 2). No weights.

A port of `precompute_freqs_cis` + `apply_rotary_emb` of the reference inference/model.py (HF text, lines ~206-235; read, never executed):
rope_head_dim 64, original_max_position_embeddings 65536, factor 16, beta_fast 32, beta_slow 1, base compress_rope_theta 160000 for the compressed layers
(model.py:482-485: YaRN on), rope_theta 10000 and NO YaRN (original_seq_len 0) for the ratio-0 layers.

Output for tests/test-deepseek4-yarn.cpp:
  OUT_DIR/yarn_table.json   a fixed probe vector (64 floats) rotated at the positions below by the reference table of each layer class, in float32
                            (torch semantics: float32 freqs, float32 outer product, torch.polar) and float64 (the exact value), plus the angle of every pair
  OUT_DIR/dsv4-prodrope.gguf   (only with SRC_GGUF) the tiny f32 GGUF with deepseek4.rope.scaling.original_context_length = 65536 (and context_length
                            1048576): the C++ test loads it through the real loader, so the key -> hparams mapping is part of the check

Usage: gen_yarn_table.py OUT_DIR [SRC_GGUF]
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

# the production values (asserted against hf/config.json when it is present)
PROD = dict(rope_head_dim=64, original_seq_len=65536, rope_theta=10000.0, compress_rope_theta=160000.0, factor=16.0, beta_fast=32.0, beta_slow=1.0,
            max_position_embeddings=1048576)
POSITIONS = [0, 1, 255, 65535, 65536, 262143]


def freqs_of(dim: int, original_seq_len: int, base: float, factor: float, beta_fast: float, beta_slow: float, dtype) -> "torch.Tensor":
    """The frequency vector of precompute_freqs_cis, in `dtype` (float32 = what the reference runs, float64 = the exact value)."""

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim - 1)

    def linear_ramp_factor(min_, max_, n):
        if min_ == max_:
            max_ += 0.001
        linear_func = (torch.arange(n, dtype=dtype) - min_) / (max_ - min_)
        return torch.clamp(linear_func, 0, 1)

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=dtype) / dim))
    if original_seq_len > 0:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth
    return freqs


def ggml_rotate(x32: np.ndarray, pos: int, dim: int, n_ctx_orig: int, base: float, factor: float, beta_fast: float, beta_slow: float, dt) -> tuple[np.ndarray, list]:
    """What ggml's CPU rope does (ggml/src/ggml-cpu/ops.cpp rope_yarn + ggml_rope_yarn_corr_dims + the cache loop, NORMAL pairs), evaluated in `dt`
    (float32 = op for op, float64 = the same formulas without rounding) with the parameters our graph passes (dsv4_rope_for): freq_scale = 1/factor,
    ext_factor 1, attn_factor = 1 / (1 + 0.1 ln(factor)) (cancels ggml's mscale). n_ctx_orig 0 = a layer without YaRN (ext_factor 0, freq_scale 1, mscale 1)."""
    f = dt
    yarn = n_ctx_orig > 0
    freq_scale = f(1.0) / f(factor) if yarn else f(1.0)
    ext = f(1.0) if yarn else f(0.0)
    attn = f(1.0) / (f(1.0) + f(0.1) * f(math.log(factor))) if yarn else f(1.0)
    corr = [0.0, float(dim - 1)]
    if yarn:
        def corr_dim(n_rot):
            return f(dim) * f(math.log(float(f(n_ctx_orig)) / (float(f(n_rot)) * 2 * math.pi))) / (f(2.0) * f(math.log(base)))
        corr = [max(0.0, math.floor(corr_dim(beta_fast))), min(float(dim - 1), math.ceil(corr_dim(beta_slow)))]
    theta_scale = f(base) ** f(-2.0 / dim)
    theta_extrap = f(pos)
    out = np.zeros(dim, dtype=np.float64)
    angles = []
    for i0 in range(0, dim, 2):
        theta_interp = freq_scale * theta_extrap
        theta = theta_interp
        mscale = attn
        if ext != 0:
            y = f(i0 // 2 - corr[0]) / max(f(0.001), f(corr[1] - corr[0]))
            ramp_mix = (f(1.0) - min(f(1.0), max(f(0.0), y))) * ext
            theta = theta_interp * (f(1.0) - ramp_mix) + theta_extrap * ramp_mix
            mscale = mscale * (f(1.0) + f(0.1) * f(math.log(1.0 / float(freq_scale))))
        c, sn = f(np.cos(theta)) * mscale, f(np.sin(theta)) * mscale
        a, b = f(x32[i0]), f(x32[i0 + 1])
        out[i0], out[i0 + 1] = float(a * c - b * sn), float(a * sn + b * c)
        angles.append(float(theta))
        theta_extrap = theta_extrap * theta_scale
    return out, angles


def probe_vector(dim: int) -> np.ndarray:
    # deterministic, non-degenerate (no zero pairs), magnitude ~1 per pair
    i = np.arange(dim, dtype=np.float64)
    return (np.sin(0.7 * i + 0.3) + 0.5 * np.cos(1.9 * i)).astype(np.float32)


def rotate(x32: np.ndarray, freqs: "torch.Tensor", pos: int, dtype) -> tuple[np.ndarray, np.ndarray]:
    """x rotated at position pos like apply_rotary_emb (complex pairs): returns (rotated, angle per pair)."""
    t = torch.tensor([pos])                        # int64, promoted by torch.outer like torch.arange(seqlen)
    ang = torch.outer(t, freqs)                    # [1, dim/2] in dtype
    fc = torch.polar(torch.ones_like(ang), ang)    # complex64 (float32) / complex128 (float64)
    x = torch.view_as_complex(torch.tensor(x32, dtype=dtype).unflatten(-1, (-1, 2)))
    y = torch.view_as_real(x * fc[0]).flatten(-2)
    return y.numpy().astype(np.float64), ang[0].numpy().astype(np.float64)


def check_against_config():
    cfg = ROOT / "tests" / "deepseek4" / "hf" / "config.json"
    if not cfg.exists():
        print(f"gen_yarn_table: {cfg} not present: using the constants of dsv4-reference-notes.md")
        return
    c = json.loads(cfg.read_text())
    rs = c["rope_scaling"]
    got = dict(rope_head_dim=c["qk_rope_head_dim"], original_seq_len=rs["original_max_position_embeddings"], rope_theta=float(c["rope_theta"]),
               compress_rope_theta=float(c["compress_rope_theta"]), factor=float(rs["factor"]), beta_fast=float(rs["beta_fast"]), beta_slow=float(rs["beta_slow"]),
               max_position_embeddings=c["max_position_embeddings"])
    assert got == PROD, f"hf/config.json {got} differs from the constants {PROD}"
    print("gen_yarn_table: constants match hf/config.json")


def patch_gguf(src: Path, dst: Path):
    import gguf
    rd = gguf.GGUFReader(str(src))
    arch = rd.fields["general.architecture"].contents()
    w = gguf.GGUFWriter(str(dst), arch)
    over = {f"{arch}.rope.scaling.original_context_length": PROD["original_seq_len"], f"{arch}.context_length": PROD["max_position_embeddings"]}
    seen = set()
    for name, f in rd.fields.items():
        if name.startswith("GGUF.") or name == "general.architecture":
            continue
        t = f.types[0]
        if name in over:
            w.add_key_value(name, over[name], t)
            seen.add(name)
        elif t == gguf.GGUFValueType.ARRAY:
            w.add_array(name, f.contents())
        else:
            w.add_key_value(name, f.contents(), t)
    assert seen == set(over), f"keys not found in {src}: {set(over) - seen}"
    for t in rd.tensors:
        w.add_tensor(t.name, np.asarray(t.data), raw_dtype=t.tensor_type)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    check_against_config()
    rd = PROD["rope_head_dim"]
    x = probe_vector(rd)
    table = {"rope_head_dim": rd, "positions": POSITIONS, "probe": x.tolist(), "classes": {}}
    for cls, (orig, base) in {"ratio0": (0, PROD["rope_theta"]), "compressed": (PROD["original_seq_len"], PROD["compress_rope_theta"])}.items():
        rec = {"ref32": [], "ref64": [], "angle64": [], "freqs32": [], "freqs64": [], "ggml32": [], "ggml64": []}
        for dt, key in ((torch.float32, "32"), (torch.float64, "64")):
            fr = freqs_of(rd, orig, base, PROD["factor"], PROD["beta_fast"], PROD["beta_slow"], dt)
            rec["freqs" + key] = fr.numpy().astype(np.float64).tolist()
            for p in POSITIONS:
                y, ang = rotate(x, fr, p, dt)
                rec["ref" + key].append(y.tolist())
                if key == "64":
                    rec["angle64"].append(ang.tolist())
        yarn_orig = orig
        for p in POSITIONS:
            g32, _ = ggml_rotate(x, p, rd, yarn_orig, base, PROD["factor"], PROD["beta_fast"], PROD["beta_slow"], np.float32)
            g64, _ = ggml_rotate(x, p, rd, yarn_orig, base, PROD["factor"], PROD["beta_fast"], PROD["beta_slow"], np.float64)
            rec["ggml32"].append(g32.tolist())
            rec["ggml64"].append(g64.tolist())
        # (A) the SAME MATH: ggml's formulas in float64 reproduce the reference's float64 table (no formula difference, only float32 evaluation order differs)
        worst = max(float(np.abs(np.array(rec["ggml64"][i]) - np.array(rec["ref64"][i])).max()) for i in range(len(POSITIONS)))
        print(f"gen_yarn_table: {cls}: ggml formulas in float64 vs reference float64: worst abs diff {worst:.3e} over {len(POSITIONS)} positions")
        assert worst < 1e-7, f"{cls}: ggml's YaRN formulation differs from the reference's: {worst}"
        table["classes"][cls] = rec
    # the table is what the test compares against: sanity of the port itself (the rope must differ between the classes and YaRN must change the low frequencies)
    f0 = np.array(table["classes"]["ratio0"]["freqs64"])
    fc = np.array(table["classes"]["compressed"]["freqs64"])
    assert not np.allclose(f0, fc)
    print(f"gen_yarn_table: compressed/ratio0 freq ratio per pair (first, last): {fc[0] / f0[0]:.4g}, {fc[-1] / f0[-1]:.4g} (compress theta 16x the base, YaRN 1/16 on the slow pairs)")
    (out / "yarn_table.json").write_text(json.dumps(table))
    print(f"gen_yarn_table: wrote {out / 'yarn_table.json'}")
    if len(sys.argv) > 2:
        patch_gguf(Path(sys.argv[2]), out / "dsv4-prodrope.gguf")
        print(f"gen_yarn_table: wrote {out / 'dsv4-prodrope.gguf'}")


if __name__ == "__main__":
    main()
