#!/usr/bin/env python3
"""Emit PyTorch reference values for the LTX-2.5 C++ implementation.

Run once; the output is committed as tests/ltx2-reference.json and the C++
unit tests assert against it. Reference values come from the real weights,
so a mismatch means our implementation is wrong, not that the fixture drifted.
"""
import argparse, json, math, sys
from pathlib import Path

# Force the repo-vendored gguf-py package instead of any site-packages
# shadow copy (bit this repo last week — verify with gguf.__file__ if in doubt).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gguf-py"))

import torch
from safetensors import safe_open

ENCODER = "/path/to/models/ltx25/text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
DIT = "/path/to/models/ltx25/LTX-2.5-Distilled-Q4_K_M.gguf"


def load(path, keys):
    out = {}
    with safe_open(path, "pt") as f:
        for k in keys:
            out[k] = f.get_tensor(k).float()
    return out


def aggregate_reference(seed: int = 0):
    """The aggregate projection maps 49 stacked hidden states to per-modality
    conditioning. We do not run Gemma here — we feed a deterministic synthetic
    hidden stack so the C++ side can reproduce it exactly."""
    w = load(ENCODER, [
        "text_embedding_projection.video_aggregate_embed.weight",
        "text_embedding_projection.video_aggregate_embed.bias",
        "text_embedding_projection.audio_aggregate_embed.weight",
        "text_embedding_projection.audio_aggregate_embed.bias",
    ])
    n_layers, hidden = 49, 3840
    g = torch.Generator().manual_seed(seed)
    stack = torch.randn(n_layers, hidden, generator=g)      # [49, 3840]
    flat = stack.reshape(-1)                                 # [188160]
    vid = w["text_embedding_projection.video_aggregate_embed.weight"] @ flat \
        + w["text_embedding_projection.video_aggregate_embed.bias"]
    aud = w["text_embedding_projection.audio_aggregate_embed.weight"] @ flat \
        + w["text_embedding_projection.audio_aggregate_embed.bias"]
    return stack, vid, aud


def gated_attention_reference(seed: int = 1):
    """gate = 2*sigmoid(x @ Wg + bg); out = attn_out * gate. Uses real block-0
    gate weights so the C++ path is checked against actual values.

    The DiT GGUF is Q4_K_M-quantized: the raw ReaderTensor.data for
    to_gate_logits.weight is packed Q4_K blocks (uint8), not floats. We must
    dequantize via gguf.quants.dequantize before use — the C++ side must
    compare against these same dequantized values, not the original bf16."""
    import gguf as _gguf
    assert "gguf-py" in str(Path(_gguf.__file__)), (
        f"loaded gguf from unexpected location: {_gguf.__file__} "
        "(expected the repo-vendored gguf-py copy)"
    )
    from gguf.gguf_reader import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(DIT, "r")
    by = {t.name: t for t in r.tensors}
    wg_t = by["transformer_blocks.0.attn1.to_gate_logits.weight"]
    bg_t = by["transformer_blocks.0.attn1.to_gate_logits.bias"]
    wg = torch.from_numpy(dequantize(wg_t.data, wg_t.tensor_type).copy()).float()
    bg = torch.from_numpy(dequantize(bg_t.data, bg_t.tensor_type).copy()).float()
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(wg.shape[-1], generator=g)
    logits = wg.reshape(-1, wg.shape[-1]) @ x + bg
    # 2 * sigmoid, not sigmoid: diffusers 0.40 LTX2AudioVideoAttnProcessor
    # centres the gate on 1 ("so that if the gate logits are zero-initialized the
    # initial gates are all 1"), not on 0.5.
    return x, 2.0 * torch.sigmoid(logits), wg, bg


# ---------------------------------------------------------------------------
# Embeddings connector (Task 5)
#
# `{video,audio}_embeddings_connector` is an 8-layer 1-D transformer over 128
# learnable registers. The checkpoint carries, per block, ONLY `attn1` (gated
# self-attention, with q_norm/k_norm) and `ff` (net.0.proj -> GELU -> net.2).
# There are no norm1/norm2 weights and no scale_shift_table, so the pre-norms
# are parameter-free -- RMSNorm(dim, eps, elementwise_affine=False), which is
# what LTXVideoTransformerBlock uses in diffusers
# (site-packages/diffusers/models/transformers/transformer_ltx.py:316), and the
# feed-forward is diffusers' default `activation_fn="gelu-approximate"`, i.e.
# tanh-approximated GELU (= ggml_gelu). Both are inferred from the tensor
# inventory plus the LTX-Video lineage, not from an LTX-2.5 reference
# implementation -- there is none on this box. See the task-5 report.
# ---------------------------------------------------------------------------

CONNECTOR_PREFIX = "video_embeddings_connector"


def transformer_config():
    """The upstream AVTransformer3DModel config, verbatim, out of the DiT GGUF's
    `config` KV. Nothing was consulting it before; every architectural constant
    below now comes from here rather than from a guess."""
    from gguf.gguf_reader import GGUFReader
    r = GGUFReader(DIT, "r")
    cfg = json.loads(r.fields["config"].contents())["transformer"]
    # Assumptions this script encodes. If a re-conversion changes any of them the
    # reference is silently wrong, so fail here instead.
    assert cfg["standardization_norm"] == "rms_norm", cfg["standardization_norm"]
    assert cfg["norm_elementwise_affine"] is False, cfg["norm_elementwise_affine"]
    assert cfg["activation_fn"] == "gelu-approximate", cfg["activation_fn"]
    assert cfg["positional_embedding_type"] == "rope", cfg["positional_embedding_type"]
    assert cfg["connector_apply_gated_attention"] is True

    # SETTLED IN TASK 7F ROUND 2 -- and the library now DOES act on this key.
    #
    # `rope_type: "split"` names the rotary PAIRING -- NeoX split-half
    # (x[j], x[j+d/2]) versus GPT-J interleaved (x[2j], x[2j+1]) -- and NOT the
    # axis split (each *_positional_embedding_max_pos list already fixes that by
    # its length) nor inner-dim-vs-head-dim (which would be named differently).
    # The ltx2_ctx default is now SPLIT_HALF, and ltx2_config_parse warns if a
    # checkpoint declares anything else.
    #
    # The old note here said "no test can tell the two apart". That was true only
    # while task 7e's modulation-order bug held every configuration at the noise
    # floor; on post-7e code SPLIT_HALF wins on partial_corr at every
    # mid-schedule timestep and on raw_corr at every timestep. See
    # LTX-2.5 parity measurements.
    #
    # See PAIRING below, which is the single switch point and now defaults to
    # the library value, and its twin `enum ltx2_rope_pairing` in the C++.
    assert cfg["rope_type"] == "split", cfg["rope_type"]
    return cfg


def ltx_1d_rope(n_pos: int, freq_dim: int, max_pos: float, theta: float,
                dtype=torch.float64):
    """LTX's fractional RoPE, one axis.

    The geometry is LTXVideoRotaryPosEmbed.forward in the installed diffusers
    (site-packages/diffusers/models/transformers/transformer_ltx.py, class at
    :179, forward at :226-278, in diffusers 0.36.0 -- VERIFIED against the copy
    on disk by `diffusers_rope_crosscheck()` below, which asserts this function
    reproduces theirs BIT-EXACTLY at dtype=torch.float32; earlier revisions of
    this docstring cited :145-171, which is a different version's numbering):
    positions are normalized by max_pos and mapped to [-1, 1], and the
    frequencies are theta**linspace(0,1,n_freqs) * pi/2 -- NOT the usual
    1/theta**(2i/d) schedule. Computed in float64 per the config's
    `frequencies_precision: float64`; diffusers hard-codes float32 at :263, so
    the two agree exactly only when `dtype` is float32 (see the crosscheck).

    `freq_dim` is the width the schedule is spread over. In diffusers the rope
    module is constructed with dim=inner_dim (transformer_ltx.py:460-468) and
    applied to the flat [B, S, inner_dim] vector BEFORE the head unflatten
    (LTXAttnProcessor, :89-95: norm_q/norm_k, then apply_rotary_emb, then
    unflatten), so each head sees a different slice of the spectrum. Returns
    (cos, sin), each [n_pos, freq_dim//2], float32.

    NOTE: diffusers has no 1-D LTX rope -- LTXVideoRotaryPosEmbed is 3-D only.
    The crosscheck compares this against the axis-0 slice of a diffusers table
    built at dim = 3*freq_dim (so dim//6 == freq_dim//2) with the other two axes
    pinned to zero; that is an exact identity, not an approximation.
    """
    n_freqs = freq_dim // 2
    idx = torch.linspace(0.0, 1.0, n_freqs, dtype=dtype)   # log_theta(1) .. log_theta(theta)
    freqs = (theta ** idx) * (math.pi / 2.0)
    pos = torch.arange(n_pos, dtype=dtype) / torch.tensor(max_pos, dtype=dtype)
    ang = freqs[None, :] * (pos[:, None] * 2.0 - 1.0)
    return ang.cos().float(), ang.sin().float()


def ltx_3d_rope(n_frames: int, height: int, width: int, freq_dim: int,
                max_pos, theta: float, dtype=torch.float64):
    """LTX's fractional RoPE over a (frame, height, width) grid.

    The geometry is LTXVideoRotaryPosEmbed.forward (transformer_ltx.py:226-278
    in the installed diffusers 0.36.0 -- the frequency schedule is :256-267 and
    the identity padding is :272-276. Earlier revisions of this docstring cited
    :253-277, which does not match the copy on disk). `diffusers_rope_crosscheck()`
    below asserts this function reproduces theirs BIT-EXACTLY at
    dtype=torch.float32, so the three non-obvious choices below are no longer
    transcription -- they are checked against the library.

    freq_dim//6 frequencies per axis; the axes are INTERLEAVED in the table
    (diffusers builds [S, 3, n_per], transposes to [S, n_per, 3] and flattens,
    :266-267), so channel (j, a) sits at j*3 + a. When freq_dim % 6 != 0 the
    remainder is prepended as identity pairs (:272-276 prepends `dim % 6`
    FULL-width channels, i.e. `rem//2` half-width columns here) -- for the video
    stream freq_dim=4096 and 4096 % 6 == 4, so two leading pairs are unrotated.

    Positions run frame-major, matching meshgrid(..., indexing="ij") + flatten.
    Returns (cos, sin), each [n_frames*height*width, freq_dim//2], float32.
    """
    n_per = freq_dim // 6
    rem = freq_dim % 6
    assert n_per >= 2 and rem % 2 == 0, (freq_dim, n_per, rem)
    pad = rem // 2

    idx = torch.linspace(0.0, 1.0, n_per, dtype=dtype)
    freqs = (theta ** idx) * (math.pi / 2.0)                       # [n_per]

    gf, gh, gw = torch.meshgrid(torch.arange(n_frames, dtype=dtype),
                                torch.arange(height,   dtype=dtype),
                                torch.arange(width,    dtype=dtype),
                                indexing="ij")
    grid = torch.stack([gf, gh, gw], dim=-1).reshape(-1, 3)        # [S, 3]
    grid = grid / torch.tensor(max_pos, dtype=dtype)
    ang = freqs[None, None, :] * (grid[:, :, None] * 2.0 - 1.0)    # [S, 3, n_per]
    ang = ang.transpose(-1, -2).reshape(grid.shape[0], -1)         # [S, n_per*3], axis fastest

    cos, sin = ang.cos(), ang.sin()
    if pad:
        cos = torch.cat([torch.ones(cos.shape[0], pad, dtype=dtype), cos], dim=-1)
        sin = torch.cat([torch.zeros(sin.shape[0], pad, dtype=dtype), sin], dim=-1)
    return cos.float(), sin.float()


# THE PAIRING SWITCH. One place, mirrored by `enum ltx2_rope_pairing` and the
# `split_half` branch in ltx2_apply_rope (src/llama-ltx2.cpp).
#
# SETTLED IN TASK 7F ROUND 2, and the library default is now `split_half`:
# `rope_type: "split"` does name the rotary pairing, and switching to it
# improves partial_corr at every mid-schedule timestep, raw_corr at every
# timestep, and corr_xt at every timestep against the physics. See
# LTX-2.5 parity measurements. The old comment
# here said the reading "has not been able to be confirmed"; it has.
#
# THIS DEFAULT NOW TRACKS THE LIBRARY, so a regenerated fixture cannot silently
# encode a convention the library no longer uses -- which is exactly what would
# have happened between round 2 and this change. Override with --pairing when
# deliberately generating a reference for the other convention; the value is
# recorded in every emitted *_cfg and in `note`, so a fixture always says which
# one it is.
#
# ============================ READ BEFORE REGENERATING ======================
# THE FIXTURE AND THIS DEFAULT ARE NOW BOTH AT `split_half`, WHICH IS WHAT THE
# LIBRARY SHIPS. A bare `python3 scripts/ltx2-reference.py` is a refresh again.
#
# The C++ tests that consume tests/ltx2-reference.json build their RoPE with
# ltx2_build_3d_rope / ltx2_build_1d_rope. Those stamp a pairing explicitly and
# do NOT read the ctx default, so the consuming tests must pass
# LTX2_ROPE_PAIR_SPLIT_HALF to match this fixture. Changing --pairing is
# therefore always a DELIBERATE TWO-SIDED change:
#
#   --pairing split_half  (current)  <-> tests build with LTX2_ROPE_PAIR_SPLIT_HALF
#   --pairing interleaved            <-> tests build with LTX2_ROPE_PAIR_INTERLEAVED
#
# Flipping one side without the other makes every block_* / block_hermetic_* /
# connector_* comparison fail. Loud, not silent, which is the intended trade.
# `"pairing"` is recorded at the top level of the JSON and in block_cfg and
# block_hermetic_cfg, so a fixture always says which one it is; the C++ side
# should read that key rather than assume.
# ============================================================================
#
# WHAT IS AND IS NOT CROSS-CHECKED. `diffusers_rope_crosscheck()` below proves,
# against the installed diffusers 0.36.0, that the rotary GEOMETRY here (the
# frequency schedule, the [-1,1] position mapping, the axis interleave, the
# frame-major order, the identity padding) is bit-exact with
# LTXVideoRotaryPosEmbed, and that `apply_rope` at PAIRING="interleaved" is
# bit-exact with their `apply_rotary_emb`. It also RECORDS, as an assertion,
# that `split_half` disagrees with diffusers by O(1) -- i.e. the two really are
# different conventions and this file is not quietly computing one while
# claiming the other. What it CANNOT settle is which convention LTX-2.5 uses:
# diffusers has no AVTransformer3DModel, so transformer_ltx.py is LTX-Video v1,
# the predecessor architecture. The evidence for split_half is the checkpoint's
# own `rope_type: "split"` plus the correlation measurements in
# LTX-2.5 parity measurements; the nearest
# external implementation is interleaved. That disagreement is real, quantified
# by the crosscheck, and open.
PAIRING = "split_half"           # or "interleaved"; --pairing overrides


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, head_dim: int = None):
    """x [seq, width]; cos/sin [seq, width/2].

    `interleaved` pairs (x[2j], x[2j+1]) -- GPT-J style, matching diffusers'
    repeat_interleave(2). `split_half` pairs (x[j], x[j+head_dim/2]) WITHIN each
    head -- NeoX style; the pairing is per head, not across the flat vector,
    which is what the C++ reshape does and is only observable when the table is
    full-width. `head_dim` defaults to the whole width (a single head).
    """
    seq, width = x.shape
    if PAIRING == "split_half":
        hd = head_dim or width
        h = width // hd
        v = x.reshape(seq, h, 2, hd // 2)                      # [seq, heads, 2, hd/2]
        re, im = v[:, :, 0, :], v[:, :, 1, :]
        c = cos.reshape(seq, -1, hd // 2)                      # [seq, heads or 1, hd/2]
        s = sin.reshape(seq, -1, hd // 2)
        out = torch.stack([re * c - im * s, re * s + im * c], dim=2)
        return out.reshape(seq, width)
    if PAIRING != "interleaved":
        raise ValueError(f"unknown PAIRING {PAIRING!r}")
    pair = x.reshape(seq, width // 2, 2)
    re, im = pair[..., 0], pair[..., 1]
    out = torch.stack([re * cos - im * sin, re * sin + im * cos], dim=-1)
    return out.reshape(seq, width)


def _diffusers_3d_table(coords: torch.Tensor, dim: int, base, theta: float):
    """Run the INSTALLED diffusers LTXVideoRotaryPosEmbed on a raw integer grid.

    `coords` is [3, S] (frame, height, width) in raw grid units; `base` is the
    3-list this script calls max_pos. We take the `video_coords` branch
    (transformer_ltx.py:246-254), which divides by base_{num_frames,height,width}
    with no patch-size or interpolation scaling -- exactly the normalization
    ltx_3d_rope performs. Returns full-width (repeat_interleave'd) cos, sin,
    each [S, dim].
    """
    from diffusers.models.transformers.transformer_ltx import LTXVideoRotaryPosEmbed
    mod = LTXVideoRotaryPosEmbed(dim=dim, base_num_frames=float(base[0]),
                                 base_height=float(base[1]), base_width=float(base[2]),
                                 theta=theta)
    dummy = torch.zeros(1, coords.shape[-1], dim)
    cos, sin = mod(dummy, video_coords=coords[None].float())
    return cos[0], sin[0]


# Measured, not guessed: diffusers hard-codes float32 for the frequency schedule
# (transformer_ltx.py:258-264) while this script and the C++ use float64 per the
# checkpoint's `frequencies_precision`. At theta=1e4 the largest angle is
# theta*pi/2 ~= 1.57e4 rad and the linspace exponent carries a relative fp32
# error of ~6e-8 amplified by ln(theta)=9.2, so the angle error reaches
# ~1.6e4 * 9.2 * 6e-8 ~= 9e-3. The worst observed over the geometries checked
# below is 5.0e-3. This tolerance therefore admits dtype rounding and nothing
# else: any pairing, axis-order, padding or schedule error is O(1) (the
# split_half-vs-diffusers assertion below measures ~6 on unit-variance input).
DIFFUSERS_FP32_ANGLE_TOL = 2e-2


def diffusers_rope_crosscheck(verbose: bool = True):
    """HARD cross-implementation check of the rotary geometry.

    Every statement here is an assertion, not a print. Failure raises.

    This is the one place the transformer reference stops being a transcription
    of our own C++: `ltx_3d_rope`, `ltx_1d_rope` and `apply_rope` are compared
    against symbols IMPORTED from the installed diffusers, not read out of it.
    See the PAIRING block above for what this does and does not settle.
    """
    global PAIRING
    from diffusers.models.transformers.transformer_ltx import apply_rotary_emb
    import diffusers as _d
    results = {}

    def _grid(nf, h, w):
        gf, gh, gw = torch.meshgrid(torch.arange(nf), torch.arange(h), torch.arange(w),
                                    indexing="ij")
        return torch.stack([gf.reshape(-1), gh.reshape(-1), gw.reshape(-1)], dim=0)

    # ---- 1. ltx_3d_rope vs LTXVideoRotaryPosEmbed -------------------------
    # dim=64 is the hermetic block's video width (64 % 6 == 4, so the identity
    # padding is exercised); dim=4096 is the real video stream.
    geoms_3d = [(2, 2, 3,   64, [20.0, 2048.0, 2048.0], 10000.0),
                (1, 2, 2, 4096, [20.0, 2048.0, 2048.0], 10000.0),
                (3, 1, 2,   64, [20.0, 2048.0, 2048.0],   100.0)]
    for nf, h, w, dim, mp, theta in geoms_3d:
        coords = _grid(nf, h, w)
        cd, sd = _diffusers_3d_table(coords, dim, mp, theta)
        # (a) BIT-EXACT at diffusers' own dtype. This is the load-bearing check:
        #     it can only pass if the schedule, the [-1,1] mapping, the axis
        #     interleave, the frame-major order and the padding all agree.
        c32, s32 = ltx_3d_rope(nf, h, w, dim, mp, theta, dtype=torch.float32)
        c32 = c32.repeat_interleave(2, dim=-1)
        s32 = s32.repeat_interleave(2, dim=-1)
        assert c32.shape == cd.shape, (c32.shape, cd.shape, dim)
        assert torch.equal(c32, cd) and torch.equal(s32, sd), (
            f"ltx_3d_rope(dtype=float32) does not reproduce diffusers "
            f"LTXVideoRotaryPosEmbed bit-exactly for "
            f"(frames={nf}, h={h}, w={w}, dim={dim}, theta={theta}): "
            f"max|dcos|={(c32 - cd).abs().max():.6e} "
            f"max|dsin|={(s32 - sd).abs().max():.6e}")
        # (b) the SHIPPED float64 table, within the dtype budget above.
        c64, s64 = ltx_3d_rope(nf, h, w, dim, mp, theta)
        c64 = c64.repeat_interleave(2, dim=-1)
        s64 = s64.repeat_interleave(2, dim=-1)
        dc = (c64 - cd).abs().max().item()
        ds = (s64 - sd).abs().max().item()
        assert max(dc, ds) < DIFFUSERS_FP32_ANGLE_TOL, (
            f"ltx_3d_rope(float64) vs diffusers exceeds the fp32 rounding "
            f"budget {DIFFUSERS_FP32_ANGLE_TOL:.1e} for (frames={nf}, h={h}, "
            f"w={w}, dim={dim}, theta={theta}): max|dcos|={dc:.6e} max|dsin|={ds:.6e}")
        results[f"3d_dim{dim}_theta{theta:g}_f{nf}h{h}w{w}"] = (dc, ds)

    # ---- 2. ltx_1d_rope vs the axis-0 slice of a 3-D diffusers table -------
    # diffusers has no 1-D LTX rope. dim = 3*freq_dim makes dim//6 == freq_dim//2,
    # so axis 0 of their table carries exactly our 1-D schedule; the other two
    # axes are pinned to position 0 and dropped. Channel (j, axis) sits at
    # j*3 + axis half-width, i.e. j*6 + 2*axis full-width.
    for n_pos, fd, mp, theta in [(5, 32, 20.0, 10000.0), (4, 32, 2048.0, 10000.0),
                                 (7, 64, 64.0, 10000.0), (3, 4096, 2048.0, 10000.0)]:
        dim3 = 3 * fd
        assert dim3 % 6 == 0, fd
        pos = torch.arange(n_pos)
        coords = torch.stack([pos, torch.zeros(n_pos, dtype=pos.dtype),
                              torch.zeros(n_pos, dtype=pos.dtype)], dim=0)
        cd, sd = _diffusers_3d_table(coords, dim3, [mp, 1.0, 1.0], theta)
        cd = cd.reshape(n_pos, -1, 3, 2)[:, :, 0, 0]
        sd = sd.reshape(n_pos, -1, 3, 2)[:, :, 0, 0]
        c32, s32 = ltx_1d_rope(n_pos, fd, mp, theta, dtype=torch.float32)
        assert c32.shape == cd.shape, (c32.shape, cd.shape, fd)
        assert torch.equal(c32, cd) and torch.equal(s32, sd), (
            f"ltx_1d_rope(dtype=float32) does not reproduce the axis-0 slice of "
            f"diffusers LTXVideoRotaryPosEmbed(dim={dim3}) bit-exactly for "
            f"(n_pos={n_pos}, freq_dim={fd}, max_pos={mp}, theta={theta}): "
            f"max|dcos|={(c32 - cd).abs().max():.6e} "
            f"max|dsin|={(s32 - sd).abs().max():.6e}")
        c64, s64 = ltx_1d_rope(n_pos, fd, mp, theta)
        dc = (c64 - cd).abs().max().item()
        ds = (s64 - sd).abs().max().item()
        assert max(dc, ds) < DIFFUSERS_FP32_ANGLE_TOL, (
            f"ltx_1d_rope(float64) vs diffusers exceeds the fp32 rounding budget "
            f"{DIFFUSERS_FP32_ANGLE_TOL:.1e} for (n_pos={n_pos}, freq_dim={fd}, "
            f"max_pos={mp}, theta={theta}): max|dcos|={dc:.6e} max|dsin|={ds:.6e}")
        results[f"1d_fd{fd}_mp{mp:g}"] = (dc, ds)

    # ---- 3. apply_rope vs diffusers apply_rotary_emb -----------------------
    # Both sides are fed the SAME cos/sin, so dtype cancels and the only thing
    # under test is the PAIRING. interleaved must be exact; split_half must not.
    saved = PAIRING
    try:
        for seq, width, head_dim in [(12, 64, 16), (5, 32, 8), (4, 4096, 128)]:
            g = torch.Generator().manual_seed(9000 + width)
            x = torch.randn(seq, width, generator=g)
            cos, sin = ltx_1d_rope(seq, width, 20.0, 10000.0)
            theirs = apply_rotary_emb(
                x[None], (cos.repeat_interleave(2, dim=-1)[None],
                          sin.repeat_interleave(2, dim=-1)[None]))[0]

            PAIRING = "interleaved"
            ours_int = apply_rope(x, cos, sin, width)
            PAIRING = "split_half"
            ours_split = apply_rope(x, cos, sin, head_dim)

            assert torch.equal(ours_int, theirs), (
                f"apply_rope(PAIRING='interleaved') does not match diffusers "
                f"apply_rotary_emb bit-exactly at seq={seq}, width={width}: "
                f"max|d|={(ours_int - theirs).abs().max():.6e}")
            gap = (ours_split - theirs).abs().max().item()
            # Records the disagreement the branch actually ships, as a number.
            # If this ever falls to ~0, `split_half` has silently become
            # `interleaved` and the pairing knob is dead.
            assert gap > 1.0, (
                f"apply_rope(PAIRING='split_half', head_dim={head_dim}) is "
                f"indistinguishable from diffusers' interleaved apply_rotary_emb "
                f"at seq={seq}, width={width}: max|d|={gap:.6e}. The two pairings "
                f"must differ; if they do not, the split_half branch is not doing "
                f"what it claims.")
            results[f"pairing_gap_w{width}"] = gap
    finally:
        PAIRING = saved

    if verbose:
        print(f"diffusers rope crosscheck OK (diffusers {_d.__version__} at "
              f"{Path(_d.__file__).parent})")
        print("  3d/1d tables: BIT-EXACT vs LTXVideoRotaryPosEmbed at float32; "
              "float64 residual (dtype only):")
        for k, v in results.items():
            if k.startswith(("3d_", "1d_")):
                print(f"    {k:36s} max|dcos|={v[0]:.3e} max|dsin|={v[1]:.3e}")
        print("  apply_rope: interleaved BIT-EXACT vs apply_rotary_emb; "
              "split_half differs by:")
        for k, v in results.items():
            if k.startswith("pairing_gap"):
                print(f"    {k:36s} max|d|={v:.4f}")
    return results


def _rms_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    """Parameter-free RMSNorm, matching ggml_rms_norm: x / sqrt(mean(x^2)+eps)."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def _lcg_fill(shape, seed: int, scale: float) -> torch.Tensor:
    """Bit-for-bit twin of fill_deterministic() in tests/test-ltx2.cpp.

    Fills in ggml memory order (ne[0] fastest), which for a torch tensor of
    shape [out, in] is plain row-major -- so a ggml weight [in, out] and this
    tensor hold the same bytes in the same order.
    """
    import numpy as np
    n = int(np.prod(shape))
    vals = np.empty(n, dtype=np.float32)
    s = int(seed) & 0xFFFFFFFF          # plain ints: the C++ side wraps mod 2^32
    for i in range(n):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        vals[i] = np.float32(scale) * (np.float32(((s >> 8) & 0xFFFF) / 32768.0) - np.float32(1.0))
    return torch.from_numpy(vals.reshape(shape))


def _gated_attention(hq, hkv, blk, n_heads: int, head_dim: int, eps: float, rope=None):
    """Mirror of ltx2_build_gated_attention. hq is the query source, hkv the
    key/value source; pass hkv is hq for self-attention.

    `head_dim` is given rather than derived: the cross-modal modules project a
    4096-wide video stream into a 2048-wide (32 x 64) attention, so dim//n_heads
    on the query source is the wrong number there.
    """
    seq_q = hq.shape[0]
    seq_kv = hkv.shape[0]
    inner = n_heads * head_dim
    q = hq  @ blk["to_q.weight"].T + blk["to_q.bias"]
    k = hkv @ blk["to_k.weight"].T + blk["to_k.bias"]
    v = hkv @ blk["to_v.weight"].T + blk["to_v.bias"]
    # full-width (Wan-style) qk RMSNorm, as the [inner] q_norm/k_norm shapes imply
    if blk.get("q_norm.weight") is not None:
        q = _rms_norm(q, eps) * blk["q_norm.weight"]
    if blk.get("k_norm.weight") is not None:
        k = _rms_norm(k, eps) * blk["k_norm.weight"]

    # RoPE goes between the qk norm and the head reshape, as in LTXAttnProcessor.
    if rope is not None:
        q = apply_rope(q, rope[0], rope[1], head_dim)
        k = apply_rope(k, rope[0], rope[1], head_dim)

    q = q.reshape(seq_q,  n_heads, head_dim).transpose(0, 1)   # [heads, seq, hd]
    k = k.reshape(seq_kv, n_heads, head_dim).transpose(0, 1)
    v = v.reshape(seq_kv, n_heads, head_dim).transpose(0, 1)
    attn = torch.softmax((q @ k.transpose(1, 2)) / math.sqrt(head_dim), dim=-1)
    o = (attn @ v).transpose(0, 1)                             # [seq_q, heads, hd]

    # per-head gate, computed from the attention's QUERY source
    gate = 2.0 * torch.sigmoid(hq @ blk["to_gate_logits.weight"].T + blk["to_gate_logits.bias"])
    o = o * gate.unsqueeze(-1)
    o = o.reshape(seq_q, inner)
    return o @ blk["to_out.0.weight"].T + blk["to_out.0.bias"]


def _gated_self_attention(h, blk, n_heads: int, eps: float, rope=None):
    """Self-attention special case, kept for the connector references."""
    return _gated_attention(h, h, blk, n_heads, h.shape[1] // n_heads, eps, rope)


def _connector_forward(registers, cond, blocks, n_heads: int, eps: float,
                       max_pos=None, theta: float = 10000.0, norm_output: bool = True,
                       pad_seq_len: int = None):
    """registers [n_reg, dim], cond [seq, dim] -> [pad_seq_len, dim].

    THE REGISTERS REPLACE THE PADDING. The text is tokenized at a fixed
    `max_length` (1024 in every diffusers 0.40 LTX-2.x pipeline); the valid
    tokens sit at the FRONT and every remaining position p carries
    learnable_registers[p % n_reg]. The WHOLE padded sequence comes back out --
    the prompt rows are conditioning the DiT cross-attends to directly, not
    context to be summarized into the register block.

    Transcribed from diffusers 0.40
    `LTX2ConnectorTransformer1d.forward` (pipelines/ltx2/connectors.py). The
    previous version of this function prepended the registers and returned only
    them; that is what drove two unrelated captions to cos 0.998.

    `max_pos=None` disables RoPE -- used by the tests to show the positional
    path is actually load-bearing, never by the shipped configuration.
    """
    n_reg = registers.shape[0]
    L = pad_seq_len if pad_seq_len is not None else n_reg + cond.shape[0]
    T = cond.shape[0]
    assert L % n_reg == 0, (L, n_reg)
    assert T <= L, (T, L)
    tail = registers[torch.arange(T, L) % n_reg]
    x = torch.cat([cond, tail], dim=0)
    rope = None
    if max_pos is not None:
        rope = ltx_1d_rope(x.shape[0], x.shape[1], max_pos, theta)
    for blk in blocks:
        x = x + _gated_self_attention(_rms_norm(x, eps), blk, n_heads, eps, rope)
        h = _rms_norm(x, eps)
        h = torch.nn.functional.gelu(
            h @ blk["ff.net.0.proj.weight"].T + blk["ff.net.0.proj.bias"], approximate="tanh")
        x = x + (h @ blk["ff.net.2.weight"].T + blk["ff.net.2.bias"])
    out = x
    # connector_norm_output: true -- parameter-free, like every other norm here.
    return _rms_norm(out, eps) if norm_output else out


def connector_reference(seed: int = 5, n_cond: int = 4, n_layers: int = None):
    """The REAL video connector: all `connector_num_layers` blocks over the REAL
    128 learnable registers, on a fixed-seed conditioning sequence.

    Every architectural constant comes from the GGUF's `config` KV.
    """
    from gguf.gguf_reader import GGUFReader
    from gguf.quants import dequantize
    cfg = transformer_config()
    r = GGUFReader(DIT, "r")
    by = {t.name: t for t in r.tensors}

    def get(name):
        t = by[f"{CONNECTOR_PREFIX}.{name}"]
        # dequantize() returns [ne1, ne0] (torch/row-major) for 2-D tensors,
        # i.e. exactly torch's [out_dim, in_dim] Linear layout.
        return torch.from_numpy(dequantize(t.data, t.tensor_type).copy()).float()

    n_heads    = cfg["connector_num_attention_heads"]
    n_reg      = cfg["connector_num_learnable_registers"]
    eps        = cfg["norm_eps"]
    theta      = cfg["positional_embedding_theta"]
    max_pos    = cfg["connector_positional_embedding_max_pos"][0]
    norm_out   = cfg["connector_norm_output"]
    if n_layers is None:
        n_layers = cfg["connector_num_layers"]

    registers = get("learnable_registers")            # [128, 4096]
    assert registers.shape[0] == n_reg, (registers.shape, n_reg)
    names = ["attn1.to_q.weight", "attn1.to_q.bias",
             "attn1.to_k.weight", "attn1.to_k.bias",
             "attn1.to_v.weight", "attn1.to_v.bias",
             "attn1.to_out.0.weight", "attn1.to_out.0.bias",
             "attn1.q_norm.weight", "attn1.k_norm.weight",
             "attn1.to_gate_logits.weight", "attn1.to_gate_logits.bias",
             "ff.net.0.proj.weight", "ff.net.0.proj.bias",
             "ff.net.2.weight", "ff.net.2.bias"]
    blocks = []
    for i in range(n_layers):
        blk = {n: get(f"transformer_1d_blocks.{i}.{n}") for n in names}
        blocks.append({k.replace("attn1.", ""): v for k, v in blk.items()})
    assert blocks[0]["to_gate_logits.bias"].shape[0] == n_heads

    dim = registers.shape[1]
    assert dim == n_heads * cfg["connector_attention_head_dim"]
    g = torch.Generator().manual_seed(seed)
    cond = torch.randn(n_cond, dim, generator=g)

    # 2 register tiles rather than the shipped 8: the fixture only has to
    # exercise the tail tiling (cond rows, then registers 4..127 and 0..127
    # again), and 1024 would make this a multi-minute torch forward.
    pad_seq_len = 2 * n_reg
    out = _connector_forward(registers, cond, blocks, n_heads, eps,
                             max_pos=max_pos, theta=theta, norm_output=norm_out,
                             pad_seq_len=pad_seq_len)
    # Rows spanning both halves: the prompt rows, the first register row, one
    # from the second tile, and the last.
    rows = [0, 1, 2, 3, n_cond, n_reg, pad_seq_len - 1]
    meta = dict(n_heads=n_heads, dim=dim, n_registers=n_reg, n_layers=n_layers,
                n_cond=n_cond, eps=eps, theta=theta, max_pos=max_pos,
                norm_output=norm_out, head_dim=cfg["connector_attention_head_dim"],
                pad_seq_len=pad_seq_len)
    return cond, out[rows], rows, meta


def connector_hermetic_reference(eps: float = 1e-6):
    """A small connector with LCG-generated weights, so the multi-layer path is
    pinned on machines without the 9 GB DiT GGUF. The C++ side regenerates the
    identical weights with fill_deterministic(); only the expected OUTPUT is
    committed."""
    n_heads, head_dim, n_layers = 4, 8, 3
    dim, ff_dim = n_heads * head_dim, 3 * n_heads * head_dim
    n_reg, n_cond = 3, 5

    registers = _lcg_fill((n_reg, dim), 401, 1.0)
    cond = _lcg_fill((n_cond, dim), 402, 1.0)
    blocks = []
    for i in range(n_layers):
        s = 410 + 10 * i
        blocks.append({
            "to_q.weight": _lcg_fill((dim, dim), s + 0, 0.2),
            "to_q.bias": _lcg_fill((dim,), s + 1, 0.05),
            "to_k.weight": _lcg_fill((dim, dim), s + 2, 0.2),
            "to_k.bias": _lcg_fill((dim,), s + 3, 0.05),
            "to_v.weight": _lcg_fill((dim, dim), s + 4, 0.2),
            "to_v.bias": _lcg_fill((dim,), s + 5, 0.05),
            "to_out.0.weight": _lcg_fill((dim, dim), s + 6, 0.2),
            "to_out.0.bias": _lcg_fill((dim,), s + 7, 0.05),
            "q_norm.weight": _lcg_fill((dim,), s + 8, 0.3) + 1.0,
            "k_norm.weight": _lcg_fill((dim,), s + 9, 0.3) + 1.0,
            "to_gate_logits.weight": _lcg_fill((n_heads, dim), s + 100, 0.4),
            "to_gate_logits.bias": _lcg_fill((n_heads,), s + 101, 1.0),
            "ff.net.0.proj.weight": _lcg_fill((ff_dim, dim), s + 102, 0.2),
            "ff.net.0.proj.bias": _lcg_fill((ff_dim,), s + 103, 0.05),
            "ff.net.2.weight": _lcg_fill((dim, ff_dim), s + 104, 0.2),
            "ff.net.2.bias": _lcg_fill((dim,), s + 105, 0.05),
        })
    # The shipped configuration, plus two ablations. The C++ test asserts it
    # matches `out` AND is far from both ablations, so neither the RoPE nor the
    # output norm can be dropped without a test noticing.
    max_pos, theta = 64.0, 10000.0
    pad_seq_len = 12                              # 4 tiles of n_reg=3, > n_cond=5
    out         = _connector_forward(registers, cond, blocks, n_heads, eps, max_pos, theta, True,  pad_seq_len)
    out_norope  = _connector_forward(registers, cond, blocks, n_heads, eps, None,    theta, True,  pad_seq_len)
    out_nonorm  = _connector_forward(registers, cond, blocks, n_heads, eps, max_pos, theta, False, pad_seq_len)
    return out, out_norope, out_nonorm, dict(
        n_heads=n_heads, head_dim=head_dim, n_layers=n_layers, ff_dim=ff_dim,
        n_registers=n_reg, n_cond=n_cond, max_pos=max_pos, theta=theta, eps=eps,
        pad_seq_len=pad_seq_len)


# ---------------------------------------------------------------------------
# The AV block (Task 6)
#
# `transformer_blocks.N`, 48 of them. Two streams (video 4096, audio 2048), six
# attention modules, two feed-forwards, five modulation tables. Every constant
# below comes from the DiT GGUF's `config` KV or from the checkpoint's own
# tensor shapes; see the task-6 report for the accounting.
# ---------------------------------------------------------------------------


def _mod_norm(x, shift, scale, eps):
    """Parameter-free RMSNorm then adaLN: x*(1+scale)+shift. None is identity."""
    h = _rms_norm(x, eps)
    if scale is not None:
        h = h * (1.0 + scale)
    if shift is not None:
        h = h + shift
    return h


def _mod_affine(x, shift, scale):
    """adaLN with NO norm in front: x*(1+scale)+shift.

    This is what the TEXT CONDITIONING gets on its way into attn2. diffusers
    0.40 LTX2VideoTransformerBlock.forward norms the QUERY side
    (`self.norm2(hidden_states)`) and leaves the key/value side alone:

        encoder_hidden_states = encoder_hidden_states * (1 + scale_text_kv) + shift_text_kv

    `cross_attention_norm: true` in the config names that modulation, not an
    extra RMSNorm -- LTX2Attention has no norm_cross. Using _mod_norm here is
    invisible when the conditioning sits at unit rms and is a 0.29 rms-relative
    error on the block output when it sits at rms 3.
    """
    h = x
    if scale is not None:
        h = h * (1.0 + scale)
    if shift is not None:
        h = h + shift
    return h


def _ff(x, f):
    """net.0.proj -> gelu-approximate -> net.2. Biases are optional: config
    ff_bias=false and the video `ff` has none, while `audio_ff` carries them."""
    h = x @ f["in"].T
    if f.get("in_bias") is not None:
        h = h + f["in_bias"]
    h = torch.nn.functional.gelu(h, approximate="tanh")
    h = h @ f["out"].T
    if f.get("out_bias") is not None:
        h = h + f["out_bias"]
    return h


def _av_block_forward(video, audio, text_v, text_a, w, mod, geom,
                      rope_v=None, rope_a=None,
                      drop_a2v=False, drop_v2a=False, drop_mod=False):
    """One AV block. video [seq_v, 4096], audio [seq_a, 2048].

    Order per stream: modulated self-attention -> cross-attention to the text
    conditioning (whose own [dim,2] modulation is what cross_attention_norm=true
    buys) -> the bidirectional cross-modal pair -> feed-forward.

    THE CROSS-MODAL STEP IS SIMULTANEOUS: both directions read the streams as
    they stand after the text cross-attention, and only then are the two deltas
    added. `drop_a2v` / `drop_v2a` / `drop_mod` produce the ablation references
    the C++ test compares against, so a build that quietly loses a cross-modal
    branch or ignores the modulation cannot pass.
    """
    eps = geom["eps"]
    mv, ma = mod["video"], mod["audio"]
    if drop_mod:
        ident = dict(self=(None, None, None), cross=(None, None, None), ff=(None, None, None),
                     prompt=(None, None), av_a2v=(None, None), av_v2a=(None, None), av_gate=None)
        mv = ma = ident

    v, a = video, audio

    # 1. self-attention -- the only two modules with positions.
    sh, sc, gt = mv["self"]
    hv = _mod_norm(v, sh, sc, eps)
    d = _gated_attention(hv, hv, w["attn1"],
                         geom["v_heads"], geom["v_head_dim"], eps, rope_v)
    v = v + (d if gt is None else d * gt)
    sh, sc, gt = ma["self"]
    ha = _mod_norm(a, sh, sc, eps)
    d = _gated_attention(ha, ha, w["audio_attn1"],
                         geom["a_heads"], geom["a_head_dim"], eps, rope_a)
    a = a + (d if gt is None else d * gt)

    # 2. cross-attention to text. No RoPE: query and key sequences differ.
    if text_v is not None:
        sh, sc, gt = mv["cross"]
        psh, psc = mv["prompt"]
        d = _gated_attention(_mod_norm(v, sh, sc, eps), _mod_affine(text_v, psh, psc),
                             w["attn2"], geom["v_heads"], geom["v_head_dim"], eps)
        v = v + (d if gt is None else d * gt)
    if text_a is not None:
        sh, sc, gt = ma["cross"]
        psh, psc = ma["prompt"]
        d = _gated_attention(_mod_norm(a, sh, sc, eps), _mod_affine(text_a, psh, psc),
                             w["audio_attn2"], geom["a_heads"], geom["a_head_dim"], eps)
        a = a + (d if gt is None else d * gt)

    # 3. cross-modal, both directions from the SAME snapshot.
    # DIRECTION-INDEXED. diffusers 0.40 transformer_ltx2.py unpacks the [dim, 5]
    # table's first four rows as (a2v_scale, a2v_shift, v2a_scale, v2a_shift) for
    # BOTH the video and the audio table, so the a2v step reads pair 0 on both
    # sides and the v2a step reads pair 1 on both sides. This used to be indexed
    # by the stream's q/kv ROLE, which is the same thing for the video table and
    # exactly backwards for the audio one.
    v_q = _mod_norm(v, *mv["av_a2v"], eps)
    a_kv = _mod_norm(a, *ma["av_a2v"], eps)
    a_q = _mod_norm(a, *ma["av_v2a"], eps)
    v_kv = _mod_norm(v, *mv["av_v2a"], eps)
    dv = _gated_attention(v_q, a_kv, w["a2v"], geom["x_heads"], geom["x_head_dim"], eps)
    da = _gated_attention(a_q, v_kv, w["v2a"], geom["x_heads"], geom["x_head_dim"], eps)
    if not drop_a2v:
        v = v + (dv if mv["av_gate"] is None else dv * mv["av_gate"])
    if not drop_v2a:
        a = a + (da if ma["av_gate"] is None else da * ma["av_gate"])

    # 4. feed-forward. share_ff=false, so one per stream.
    sh, sc, gt = mv["ff"]
    d = _ff(_mod_norm(v, sh, sc, eps), w["ff"])
    v = v + (d if gt is None else d * gt)
    sh, sc, gt = ma["ff"]
    d = _ff(_mod_norm(a, sh, sc, eps), w["audio_ff"])
    a = a + (d if gt is None else d * gt)

    return v, a


def _lcg_mod(seed: int, dim: int, keys):
    """Deterministic stand-in for adaln_single(t) + the block's scale_shift
    table. Task 7 computes the real thing; here the block only has to be handed
    *some* modulation it cannot ignore. Scales are centred near 0 and gates near
    1 so the block stays in a sane numeric range.
    """
    out = {}
    s = seed
    for k in keys:
        if k == "av_gate":
            out[k] = _lcg_fill((dim,), s, 0.3) + 1.0
            s += 1
        elif k in ("prompt", "av_a2v", "av_v2a"):
            out[k] = (_lcg_fill((dim,), s, 0.2), _lcg_fill((dim,), s + 1, 0.2))
            s += 2
        else:
            out[k] = (_lcg_fill((dim,), s, 0.2),
                      _lcg_fill((dim,), s + 1, 0.2),
                      _lcg_fill((dim,), s + 2, 0.3) + 1.0)
            s += 3
    return out


MOD_KEYS = ["self", "cross", "ff", "prompt", "av_a2v", "av_v2a", "av_gate"]


def block_hermetic_reference(eps: float = 1e-6):
    """A small AV block with LCG weights, so the whole unit is pinned on
    machines without the 9 GB DiT GGUF. The C++ side regenerates the identical
    weights with fill_deterministic(); only the expected outputs are committed.

    Dimensions mirror the real ones structurally: the video stream is twice the
    audio width, and BOTH cross-modal modules run at the audio head geometry
    (audio_to_video_attn.to_q is [4096, 2048] = 32 heads x 64 in the checkpoint).
    dim_v = 64 is chosen so 64 % 6 == 4, exercising the identity padding the
    real freq_dim = 4096 also needs.
    """
    v_heads, v_head_dim = 4, 16          # dim_v = 64, 64 % 6 == 4 -> 2 identity pairs
    a_heads, a_head_dim = 4, 8           # dim_a = 32
    x_heads, x_head_dim = 4, 8           # cross-modal inner = 32
    dim_v, dim_a, inner_x = 64, 32, 32
    ffv, ffa = 2 * dim_v, 2 * dim_a
    n_frames, height, width = 2, 2, 3    # seq_v = 12
    seq_v, seq_a, n_cond = n_frames * height * width, 5, 3
    v_max_pos, a_max_pos, theta = [20.0, 2048.0, 2048.0], 20.0, 10000.0

    def attn(seed, dq, dkv, inner, dout, heads):
        return {
            "to_q.weight": _lcg_fill((inner, dq), seed + 0, 0.2),
            "to_q.bias": _lcg_fill((inner,), seed + 1, 0.05),
            "to_k.weight": _lcg_fill((inner, dkv), seed + 2, 0.2),
            "to_k.bias": _lcg_fill((inner,), seed + 3, 0.05),
            "to_v.weight": _lcg_fill((inner, dkv), seed + 4, 0.2),
            "to_v.bias": _lcg_fill((inner,), seed + 5, 0.05),
            "to_out.0.weight": _lcg_fill((dout, inner), seed + 6, 0.2),
            "to_out.0.bias": _lcg_fill((dout,), seed + 7, 0.05),
            "q_norm.weight": _lcg_fill((inner,), seed + 8, 0.3) + 1.0,
            "k_norm.weight": _lcg_fill((inner,), seed + 9, 0.3) + 1.0,
            "to_gate_logits.weight": _lcg_fill((heads, dq), seed + 10, 0.4),
            "to_gate_logits.bias": _lcg_fill((heads,), seed + 11, 1.0),
        }

    w = {
        "attn1":       attn(1000, dim_v, dim_v, dim_v, dim_v, v_heads),
        "attn2":       attn(1020, dim_v, dim_v, dim_v, dim_v, v_heads),
        "audio_attn1": attn(1040, dim_a, dim_a, dim_a, dim_a, a_heads),
        "audio_attn2": attn(1060, dim_a, dim_a, dim_a, dim_a, a_heads),
        # q from video (4096-wide there), k/v from audio, out back to video.
        "a2v":         attn(1080, dim_v, dim_a, inner_x, dim_v, x_heads),
        # q from audio, k/v from video, out back to audio.
        "v2a":         attn(1100, dim_a, dim_v, inner_x, dim_a, x_heads),
        # ff has NO bias (config ff_bias=false); audio_ff does.
        "ff": {"in": _lcg_fill((ffv, dim_v), 1120, 0.2), "in_bias": None,
               "out": _lcg_fill((dim_v, ffv), 1121, 0.2), "out_bias": None},
        "audio_ff": {"in": _lcg_fill((ffa, dim_a), 1130, 0.2),
                     "in_bias": _lcg_fill((ffa,), 1131, 0.05),
                     "out": _lcg_fill((dim_a, ffa), 1132, 0.2),
                     "out_bias": _lcg_fill((dim_a,), 1133, 0.05)},
    }
    mod = {"video": _lcg_mod(1200, dim_v, MOD_KEYS),
           "audio": _lcg_mod(1240, dim_a, MOD_KEYS)}
    geom = dict(eps=eps, v_heads=v_heads, v_head_dim=v_head_dim,
                a_heads=a_heads, a_head_dim=a_head_dim,
                x_heads=x_heads, x_head_dim=x_head_dim)

    video = _lcg_fill((seq_v, dim_v), 1300, 1.0)
    audio = _lcg_fill((seq_a, dim_a), 1301, 1.0)
    text_v = _lcg_fill((n_cond, dim_v), 1302, 1.0)
    text_a = _lcg_fill((n_cond, dim_a), 1303, 1.0)

    rope_v = ltx_3d_rope(n_frames, height, width, dim_v, v_max_pos, theta)
    rope_a = ltx_1d_rope(seq_a, dim_a, a_max_pos, theta)

    def run(**kw):
        return _av_block_forward(video, audio, text_v, text_a, w, mod, geom,
                                 rope_v, rope_a, **kw)

    out_v, out_a = run()
    na_v, na_a = run(drop_a2v=True)
    nv_v, nv_a = run(drop_v2a=True)
    nm_v, nm_a = run(drop_mod=True)

    cfg = dict(v_heads=v_heads, v_head_dim=v_head_dim, a_heads=a_heads,
               a_head_dim=a_head_dim, x_heads=x_heads, x_head_dim=x_head_dim,
               dim_v=dim_v, dim_a=dim_a, inner_x=inner_x, ff_v=ffv, ff_a=ffa,
               n_frames=n_frames, height=height, width=width,
               seq_v=seq_v, seq_a=seq_a, n_cond=n_cond,
               v_max_pos=v_max_pos, a_max_pos=a_max_pos, theta=theta, eps=eps,
               pairing=PAIRING)
    return dict(video_in=video, audio_in=audio, text_video=text_v, text_audio=text_a,
                video_out=out_v, audio_out=out_a,
                video_out_no_a2v=na_v, audio_out_no_a2v=na_a,
                video_out_no_v2a=nv_v, audio_out_no_v2a=nv_a,
                video_out_no_mod=nm_v, audio_out_no_mod=nm_a, cfg=cfg)


def block_reference(seed: int = 7, n_frames: int = 1, height: int = 2, width: int = 2,
                    seq_a: int = 3, n_cond: int = 2, block: int = 0):
    """The REAL transformer_blocks.0, on a fixed-seed input. ~1.5 GB of F32
    weights, so the grid is deliberately tiny; the hermetic twin above covers
    the same code path everywhere else."""
    from gguf.gguf_reader import GGUFReader
    from gguf.quants import dequantize
    cfg = transformer_config()
    r = GGUFReader(DIT, "r")
    by = {t.name: t for t in r.tensors}
    P = f"transformer_blocks.{block}."

    def get(name, optional=False):
        t = by.get(P + name)
        if t is None:
            assert optional, f"missing {P + name}"
            return None
        return torch.from_numpy(dequantize(t.data, t.tensor_type).copy()).float()

    def attn(prefix):
        return {n: get(f"{prefix}.{n}") for n in (
            "to_q.weight", "to_q.bias", "to_k.weight", "to_k.bias",
            "to_v.weight", "to_v.bias", "to_out.0.weight", "to_out.0.bias",
            "q_norm.weight", "k_norm.weight",
            "to_gate_logits.weight", "to_gate_logits.bias")}

    w = {"attn1": attn("attn1"), "attn2": attn("attn2"),
         "audio_attn1": attn("audio_attn1"), "audio_attn2": attn("audio_attn2"),
         "a2v": attn("audio_to_video_attn"), "v2a": attn("video_to_audio_attn"),
         "ff": {"in": get("ff.net.0.proj.weight"),
                "in_bias": get("ff.net.0.proj.bias", optional=True),
                "out": get("ff.net.2.weight"),
                "out_bias": get("ff.net.2.bias", optional=True)},
         "audio_ff": {"in": get("audio_ff.net.0.proj.weight"),
                      "in_bias": get("audio_ff.net.0.proj.bias", optional=True),
                      "out": get("audio_ff.net.2.weight"),
                      "out_bias": get("audio_ff.net.2.bias", optional=True)}}
    # config says ff_bias=false; the checkpoint agrees for `ff` and contradicts
    # it for `audio_ff`. Pin both so a re-conversion cannot flip them unnoticed.
    assert cfg["ff_bias"] is False
    assert w["ff"]["in_bias"] is None and w["ff"]["out_bias"] is None
    assert w["audio_ff"]["in_bias"] is not None and w["audio_ff"]["out_bias"] is not None
    assert cfg["use_audio_video_cross_attention"] is True
    assert cfg["share_ff"] is False and cfg["double_self_attention"] is False
    assert cfg["only_cross_attention"] is False and cfg["cross_attention_norm"] is True
    assert cfg["av_cross_ada_norm"] is True and cfg["cross_attention_adaln"] is True

    v_heads, v_head_dim = cfg["num_attention_heads"], cfg["attention_head_dim"]
    a_heads, a_head_dim = cfg["audio_num_attention_heads"], cfg["audio_attention_head_dim"]
    dim_v, dim_a = v_heads * v_head_dim, a_heads * a_head_dim
    inner_x = w["a2v"]["to_q.weight"].shape[0]
    x_heads = w["a2v"]["to_gate_logits.bias"].shape[0]
    x_head_dim = inner_x // x_heads
    eps, theta = cfg["norm_eps"], cfg["positional_embedding_theta"]
    v_max_pos = cfg["positional_embedding_max_pos"]
    a_max_pos = cfg["audio_positional_embedding_max_pos"][0]
    assert len(v_max_pos) == 3 and dim_v == cfg["cross_attention_dim"]
    assert dim_a == cfg["audio_cross_attention_dim"]

    seq_v = n_frames * height * width
    g = torch.Generator().manual_seed(seed)
    video = torch.randn(seq_v, dim_v, generator=g)
    audio = torch.randn(seq_a, dim_a, generator=g)
    text_v = torch.randn(n_cond, dim_v, generator=g)
    text_a = torch.randn(n_cond, dim_a, generator=g)

    mod = {"video": _lcg_mod(2000, dim_v, MOD_KEYS),
           "audio": _lcg_mod(2040, dim_a, MOD_KEYS)}
    geom = dict(eps=eps, v_heads=v_heads, v_head_dim=v_head_dim,
                a_heads=a_heads, a_head_dim=a_head_dim,
                x_heads=x_heads, x_head_dim=x_head_dim)

    rope_v = ltx_3d_rope(n_frames, height, width, dim_v, v_max_pos, theta)
    rope_a = ltx_1d_rope(seq_a, dim_a, a_max_pos, theta)
    out_v, out_a = _av_block_forward(video, audio, text_v, text_a, w, mod, geom,
                                     rope_v, rope_a)

    meta = dict(block=block, v_heads=v_heads, v_head_dim=v_head_dim,
                a_heads=a_heads, a_head_dim=a_head_dim,
                x_heads=x_heads, x_head_dim=x_head_dim,
                dim_v=dim_v, dim_a=dim_a, inner_x=inner_x,
                n_frames=n_frames, height=height, width=width,
                seq_v=seq_v, seq_a=seq_a, n_cond=n_cond,
                v_max_pos=v_max_pos, a_max_pos=a_max_pos, theta=theta, eps=eps,
                mod_seed_video=2000, mod_seed_audio=2040, seed=seed,
                pairing=PAIRING)
    return dict(video_in=video, audio_in=audio, text_video=text_v, text_audio=text_a,
                video_out=out_v, audio_out=out_a, cfg=meta)


def write_gate_weights(path: Path, wg: torch.Tensor, bg: torch.Tensor):
    """Commit the DEQUANTIZED block-0 gate weights as a small binary fixture.

    Without this the C++ gate check can only run on a box that has the 9 GB
    DiT GGUF, and everywhere else test-ltx2 reports success on structural
    checks alone. 4096*32*4 = 512 KB is a cheap price for a check that runs
    in CI.

    Layout (little-endian, matching ggml order with ne[0] = in_dim fastest,
    which is exactly torch's row-major [out_dim, in_dim]):
        char[8]  "LTX2GATE"
        u32      version = 1
        u32      ne0 (in_dim), u32 ne1 (out_dim = n_heads)
        f32[ne0*ne1]  weight
        u32      n_bias
        f32[n_bias]   bias
    """
    import struct
    wg = wg.reshape(-1, wg.shape[-1]).contiguous()   # [out, in]
    bg = bg.reshape(-1).contiguous()
    blob = b"LTX2GATE"
    blob += struct.pack("<III", 1, wg.shape[1], wg.shape[0])
    blob += wg.numpy().astype("<f4").tobytes()
    blob += struct.pack("<I", bg.shape[0])
    blob += bg.numpy().astype("<f4").tobytes()
    path.write_bytes(blob)
    print(f"wrote {path}: weight[{wg.shape[1]}x{wg.shape[0]}] bias[{bg.shape[0]}] "
          f"({len(blob)} bytes)")


def main():
    global PAIRING
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/ltx2-reference.json")
    ap.add_argument("--gate-weights-out", default="tests/ltx2-gate-block0.bin")
    ap.add_argument("--pairing", choices=("split_half", "interleaved"), default=PAIRING,
                    help="rotary pairing to generate the reference at; defaults to the "
                         "library default (%(default)s), which is also what the "
                         "committed fixture is at -- see the PAIRING note above "
                         "before changing it, it is a two-sided change.")
    ap.add_argument("--check-only", action="store_true",
                    help="run diffusers_rope_crosscheck() and exit without touching "
                         "any fixture (needs neither the DiT GGUF nor the encoder).")
    args = ap.parse_args()

    # Cross-implementation check FIRST, and unconditionally: a fixture must never
    # be regenerated from a rotary this box cannot reconcile with diffusers.
    diffusers_rope_crosscheck()
    if args.check_only:
        return

    PAIRING = args.pairing
    print(f"generating at PAIRING={PAIRING!r}")

    stack, vid, aud = aggregate_reference()
    gx, ggate, wg, bg = gated_attention_reference()
    write_gate_weights(Path(args.gate_weights_out), wg, bg)
    cond, crows, rows, cmeta = connector_reference()
    herm, herm_norope, herm_nonorm, hcfg = connector_hermetic_reference()
    bh = block_hermetic_reference()
    br = block_reference()

    out = {
        "note": ("Generated by scripts/ltx2-reference.py from the real LTX-2.5 weights "
                 f"at rotary pairing {PAIRING!r}."),
        "pairing": PAIRING,
        "hidden_concat_shape": list(stack.shape),
        "aggregate_seed": 0,
        "aggregate_video": vid.tolist(),
        "aggregate_audio": aud.tolist(),
        "gated_attn_seed": 1,
        "gated_attn_input": gx.tolist(),
        "gated_attn_gate": ggate.tolist(),

        # Connector, real block-0 video-connector weights + real registers.
        # connector_input is the [n_cond, dim] conditioning sequence (row-major,
        # dim fastest); connector_output holds only the register rows listed in
        # connector_output_rows, since all 128x4096 would be a 7 MB fixture.
        "connector_seed": 5,
        "connector_cfg": cmeta,
        "connector_output_rows": rows,
        "connector_input": cond.reshape(-1).tolist(),
        "connector_output": crows.reshape(-1).tolist(),

        # Hermetic small connector: weights are regenerated on the C++ side by
        # fill_deterministic(), so only the expected outputs are committed.
        # The two ablations exist so the C++ side can prove the RoPE and the
        # output norm are load-bearing, not just present.
        "connector_hermetic_cfg": hcfg,
        "connector_hermetic_output": herm.reshape(-1).tolist(),
        "connector_hermetic_output_norope": herm_norope.reshape(-1).tolist(),
        "connector_hermetic_output_nonorm": herm_nonorm.reshape(-1).tolist(),

        # ---- Task 6: the AV block ----
        #
        # Hermetic: weights, modulation and inputs are all regenerated on the
        # C++ side by fill_deterministic() from the same seeds, so only the
        # expected outputs are committed. The three ablations are what make the
        # test bite -- our output has to be far from each of them, so a build
        # that loses the a2v branch, loses the v2a branch, or ignores the
        # modulation tables cannot pass while still producing finite numbers.
        "block_hermetic_cfg": bh["cfg"],
        "block_hermetic_video_out": bh["video_out"].reshape(-1).tolist(),
        "block_hermetic_audio_out": bh["audio_out"].reshape(-1).tolist(),
        "block_hermetic_video_out_no_a2v": bh["video_out_no_a2v"].reshape(-1).tolist(),
        "block_hermetic_audio_out_no_v2a": bh["audio_out_no_v2a"].reshape(-1).tolist(),
        "block_hermetic_video_out_no_mod": bh["video_out_no_mod"].reshape(-1).tolist(),
        "block_hermetic_audio_out_no_mod": bh["audio_out_no_mod"].reshape(-1).tolist(),

        # Real transformer_blocks.0. Inputs are committed (they are small); the
        # ~1.5 GB of weights are read from the DiT GGUF by the C++ side, which
        # is why that test skips when the model is absent.
        "block_cfg": br["cfg"],
        "block_video_in":  br["video_in"].reshape(-1).tolist(),
        "block_audio_in":  br["audio_in"].reshape(-1).tolist(),
        "block_text_video": br["text_video"].reshape(-1).tolist(),
        "block_text_audio": br["text_audio"].reshape(-1).tolist(),
        "block_video_out": br["video_out"].reshape(-1).tolist(),
        "block_audio_out": br["audio_out"].reshape(-1).tolist(),
    }
    Path(args.out).write_text(json.dumps(out))
    print(f"wrote {args.out}: video[{len(out['aggregate_video'])}] "
          f"audio[{len(out['aggregate_audio'])}] gate[{len(out['gated_attn_gate'])}] "
          f"connector_in[{len(out['connector_input'])}] "
          f"connector_out[{len(out['connector_output'])}] "
          f"connector_hermetic[{len(out['connector_hermetic_output'])}]\n"
          f"  connector cfg: {cmeta}\n"
          f"  block hermetic cfg: {bh['cfg']}\n"
          f"  block real cfg: {br['cfg']}")


if __name__ == "__main__":
    main()
