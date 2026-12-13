#!/usr/bin/env python3
"""Reference encode AND decode for the LTX-2.5 *conv* video VAE, and the
generator for the `k_vae_golden` / `k_vae_enc_golden` tables in
tests/test-ltx2.cpp.

WHY THIS IS COMMITTED. The C++ decoder in src/llama-ltx2-vae.cpp was
verified numerically against this, and a one-time measurement in a scratch
directory is not a check. This file is the artifact that reproduces it. The
ENCODER half was added with img2vid and is verified the same way, per stage.

WHAT IT IS, PRECISELY. It INSTANTIATES diffusers' own LTX modules --
LTXVideoCausalConv3d, LTXVideoResnetBlock3d, LTXVideoUpsampler3d and RMSNorm
from diffusers.models.autoencoders.autoencoder_kl_ltx for the decoder, and
LTX2VideoCausalConv3d, LTX2VideoResnetBlock3d, LTX2VideoDownsampler3d and
PerChannelRMSNorm from ...autoencoder_kl_ltx2 for the encoder -- and loads the
RAW safetensors weights into them. It is deliberately NOT a retyping of their
source: a hand-written transliteration shares the author's reading of the
architecture with the C++ under test, and would agree with it for the wrong
reasons.

WHY THE ENCODER IS WIRED BY HAND RATHER THAN VIA LTX2VideoEncoder3d.
`LTX2VideoEncoder3d` is a fixed `conv_in -> N x LTX2VideoDownBlock3D ->
mid_block`, where each down block is `num_layers` resnets FOLLOWED BY one
downsampler. This checkpoint is the LTX-native FLAT layout:
`encoder.down_blocks.0 .. .8`, alternating pure-res stages and pure-downsample
stages, with no `encoder.mid_block.*` at all (down_blocks.8 IS the mid block).
`load_state_dict(strict=True)` on the class would not resolve a single name.
This is the same reason vae-roundtrip.md gives for hand-wiring the decoder.
The MODULES are still diffusers'; only the wiring is ours, and it comes from
the checkpoint's own `encoder_blocks` config, not from our C++.

WHAT PARITY WITH THIS DOES AND DOES NOT ESTABLISH:

  * IT DOES falsify the conversion end of the pipeline. This script reads
    safetensors with PyTorch; the C++ reads GGUF with GGML. Nothing is shared.
    So agreement independently validates the rank-5 -> rank-4 conv weight fold,
    the bf16 round trip, the tensor name mapping, and the geometry carried in
    the `ltx2.vae.*` KV.
  * IT DOES validate the primitives -- padding, pixel_norm, depth-to-space,
    unpatchify, space-to-depth and the downsampler's grouped-mean residual --
    against the ones diffusers ships.
  * IT DOES NOT falsify the block plan or the stride table. Those come from the
    checkpoint's config (`decoder_blocks` / `encoder_blocks`), and both this
    script and the C++ descend from the same reading of it, including the
    name -> axis mapping (`compress_time_res` -> (2,1,1) and so on) which the
    config does not state, and the multiplier -> CHANNEL (not stride) reading.
    Parity cannot detect an error shared by both. What DOES falsify those two is
    the round trip: a wrong stride table or a wrong multiplier reading cannot
    reconstruct an image through the independently-verified decoder.

Usage:
    # decode reference + k_vae_golden
    python3 tests/ltx2-vae-conv-reference.py \
        /path/to/models/ltx25/vae/ltx-2.5-video-vae-conv-bf16.safetensors

    # encode reference: per-stage dumps for the C++ parity test
    python3 tests/ltx2-vae-conv-reference.py <safetensors> --encode W H T --dump DIR

    # round trip: encode then decode, report PSNR
    python3 tests/ltx2-vae-conv-reference.py <safetensors> --roundtrip IMAGE.png
"""
import json
import os
import sys

import numpy as np
import torch
from safetensors import safe_open

from diffusers.models.autoencoders.autoencoder_kl_ltx import (
    LTXVideoCausalConv3d,
    LTXVideoResnetBlock3d,
    LTXVideoUpsampler3d,
)
from diffusers.models.autoencoders.autoencoder_kl_ltx2 import (
    LTX2VideoCausalConv3d,
    LTX2VideoDownsampler3d,
    LTX2VideoResnetBlock3d,
    PerChannelRMSNorm,
)
from diffusers.models.normalization import RMSNorm

# `encoder_blocks` kind -> the (stride_t, stride_h, stride_w) it downsamples by.
# THE CONFIG DOES NOT STATE THIS MAPPING; it is the same reading the converter
# and the C++ loader use, and §"what parity does not establish" above says so.
#
# THE OTHER HALF OF EACH ENTRY IS `multiplier`, AND IT IS A CHANNEL MULTIPLIER,
# NOT A STRIDE. Entry 7 of this checkpoint is `compress_all_res` with
# multiplier 1: it downsamples 2x in all three axes while keeping the channel
# count. Reading the multiplier as a stride builds a tower that loads cleanly,
# runs, and emits a latent of exactly the right shape -- see risk 10 in the
# img2vid design spec.
ENC_STRIDES = {
    "compress_space_res": (1, 2, 2),
    "compress_time_res": (2, 1, 1),
    "compress_all_res": (2, 2, 2),
}

# The flat `decoder.up_blocks.N` list. Derived from the checkpoint config's
# `decoder_blocks` walked in reverse (it is written in encoder order); the
# name -> stride mapping is documented in convert_ltx2_to_gguf.py.
PLAN = [
    ("res", 0, 2, None),
    ("up",  1, None, ((2, 2, 2), 2)),
    ("res", 2, 2, None),
    ("up",  3, None, ((2, 2, 2), 1)),
    ("res", 4, 4, None),
    ("up",  5, None, ((2, 1, 1), 2)),
    ("res", 6, 6, None),
    ("up",  7, None, ((1, 2, 2), 2)),
    ("res", 8, 4, None),
]


def xorshift_latent(n):
    """Bit-for-bit identical to vae_fill_xorshift in tests/test-ltx2.cpp."""
    s = np.uint32(0x12345678)
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s ^= np.uint32(s << np.uint32(13))
        s ^= np.uint32(s >> np.uint32(17))
        s ^= np.uint32(s << np.uint32(5))
        out[i] = (float(s >> np.uint32(8)) / 16777216.0) * 2.0 - 1.0
    return out


def build(src):
    f = safe_open(src, framework="pt")
    cfg = json.loads(f.metadata()["config"])["vae"]
    assert cfg["_class_name"] == "CausalVideoAutoencoder", cfg["_class_name"]
    assert not cfg["causal_decoder"], "this reference wires the non-causal decoder"
    assert not cfg["timestep_conditioning"]
    assert cfg["norm_layer"] == "pixel_norm"
    causal = bool(cfg["causal_decoder"])
    w = {k: f.get_tensor(k).float() for k in f.keys()}

    def load(mod, prefix):
        sd = {k[len(prefix) + 1:]: v for k, v in w.items() if k.startswith(prefix + ".")}
        missing, unexpected = mod.load_state_dict(sd, strict=True), None
        return mod

    ch = w["decoder.conv_in.conv.weight"].shape[0]
    mods = [load(LTXVideoCausalConv3d(cfg["latent_channels"], ch, 3, is_causal=causal),
                 "decoder.conv_in")]
    for kind, idx, n_res, up in PLAN:
        if kind == "res":
            for j in range(n_res):
                mods.append(load(
                    LTXVideoResnetBlock3d(ch, ch, eps=1e-6, elementwise_affine=False,
                                          is_causal=causal),
                    f"decoder.up_blocks.{idx}.res_blocks.{j}"))
        else:
            stride, factor = up
            m = LTXVideoUpsampler3d(ch, stride=stride, is_causal=causal, residual=False,
                                    upscale_factor=factor)
            mods.append(load(m, f"decoder.up_blocks.{idx}"))
            ch = ch * stride[0] * stride[1] * stride[2] // factor
            ch //= stride[0] * stride[1] * stride[2]
    norm_out = RMSNorm(ch, eps=1e-8, elementwise_affine=False)
    p = int(cfg["patch_size"])
    conv_out = load(LTXVideoCausalConv3d(ch, cfg["out_channels"] * p * p, 3, is_causal=causal),
                    "decoder.conv_out")
    stats = (w["per_channel_statistics.mean-of-means"].numpy(),
             w["per_channel_statistics.std-of-means"].numpy())
    return cfg, mods, norm_out, conv_out, stats


@torch.no_grad()
def decode(latent, cfg, mods, norm_out, conv_out):
    x = latent
    for m in mods:
        x = m(x)
    x = norm_out(x.movedim(1, -1)).movedim(-1, 1)
    x = torch.nn.functional.silu(x)
    x = conv_out(x)
    p, p_t = int(cfg["patch_size"]), 1
    b, _, t, h, wd = x.shape
    x = x.reshape(b, -1, p_t, p, p, t, h, wd)
    return x.permute(0, 1, 5, 2, 6, 4, 7, 3).flatten(6, 7).flatten(4, 5).flatten(2, 3)


def build_encoder(src):
    """Wire the flat `encoder.down_blocks.N` tower out of diffusers' LTX2 modules.

    Returns (cfg, stages, norm_out, conv_out, conv_in) where `stages` is a list of
    ("res", [modules]) / ("down", module, (st, sh, sw)) in file order.
    """
    f = safe_open(src, framework="pt")
    cfg = json.loads(f.metadata()["config"])["vae"]
    assert cfg["_class_name"] == "CausalVideoAutoencoder", cfg["_class_name"]
    assert cfg["norm_layer"] == "pixel_norm"
    assert not cfg["timestep_conditioning"]
    assert cfg["latent_log_var"] == "uniform", cfg["latent_log_var"]
    w = {k: f.get_tensor(k).float() for k in f.keys()}

    def load(mod, prefix):
        sd = {k[len(prefix) + 1:]: v for k, v in w.items() if k.startswith(prefix + ".")}
        mod.load_state_dict(sd, strict=True)
        return mod

    p = int(cfg["patch_size"])
    ch = int(cfg["encoder_base_channels"])
    # conv_in consumes the patchified image: in_channels * p * p.
    conv_in = load(LTX2VideoCausalConv3d(int(cfg["in_channels"]) * p * p, ch, 3),
                   "encoder.conv_in")

    stages = []
    for n, (kind, params) in enumerate(cfg["encoder_blocks"]):
        prefix = f"encoder.down_blocks.{n}"
        if kind == "res_x":
            mods = [load(LTX2VideoResnetBlock3d(ch, ch, eps=1e-6, elementwise_affine=False),
                         f"{prefix}.res_blocks.{j}")
                    for j in range(int(params["num_layers"]))]
            stages.append(("res", mods, None))
        elif kind in ENC_STRIDES:
            stride = ENC_STRIDES[kind]
            out_ch = ch * int(params["multiplier"])
            m = load(LTX2VideoDownsampler3d(ch, out_ch, stride=stride), prefix)
            stages.append(("down", m, stride))
            ch = out_ch
        else:
            raise ValueError(f"unknown encoder block kind {kind!r}")

    norm_out = PerChannelRMSNorm()
    # conv_out emits latent_channels + 1: the mean, plus ONE shared logvar channel
    # (`latent_log_var: uniform`). Only the first latent_channels are ever read on
    # the `mode()` path the img2vid pipeline uses.
    conv_out = load(LTX2VideoCausalConv3d(ch, int(cfg["latent_channels"]) + 1, 3),
                    "encoder.conv_out")
    return cfg, stages, norm_out, conv_out, conv_in


def _s2d(t, stride):
    """The reference downsampler's space-to-depth, lifted verbatim so the tapped
    copy below cannot drift from LTX2VideoDownsampler3d.forward."""
    y = t.unflatten(4, (-1, stride[2])).unflatten(3, (-1, stride[1])).unflatten(2, (-1, stride[0]))
    return y.permute(0, 1, 3, 5, 7, 2, 4, 6).flatten(1, 4)


def _downsample_tapped(mod, x, causal, sub):
    """LTX2VideoDownsampler3d.forward with its four halves exposed.

    THE ORDER IS LOAD-BEARING AND IS PRESERVED: the residual and the conv are
    both taken from the PRE-PADDED input, and the pre-pad duplicates the FIRST
    (stride_t - 1) frames rather than replicating frame 0.
    """
    st = mod.stride
    x = torch.cat([x[:, :, : st[0] - 1], x], dim=2)
    sub("prepad", x)
    residual = _s2d(x, st)
    sub("res_s2d", residual)
    residual = residual.unflatten(1, (-1, mod.group_size)).mean(dim=2)
    sub("residual", residual)
    h = mod.conv(x, causal=causal)
    sub("conv", h)
    h = _s2d(h, st)
    sub("conv_s2d", h)
    out = h + residual
    # Equality with the module's own forward, not just a re-reading of it.
    ref = mod(torch.cat([x[:, :, st[0] - 1:]], dim=2) if st[0] > 1 else x, causal=causal)
    assert torch.allclose(out, ref, atol=1e-4), "the tapped downsampler drifted from the module"
    return out


@torch.no_grad()
def encode(video, cfg, stages, norm_out, conv_out, conv_in, tap=None):
    """video: [B, 3, T, H, W] in [-1, 1]. Returns the latent MEAN, [B, 128, Tl, Hl, Wl].

    `tap(name, tensor)` is called after every stage boundary the C++ parity test
    checks. STAGE BY STAGE IS THE POINT: an end-to-end-only check on a 9-block
    tower tells you it is broken without telling you which block.
    """
    def emit(name, t):
        if tap is not None:
            tap(name, t)

    p, p_t = int(cfg["patch_size"]), 1
    b, c, t, h, wd = video.shape
    assert t % p_t == 0 and h % p == 0 and wd % p == 0, (t, h, wd, p)

    # The reference's own patchify, permutation copied literally. Its comment in
    # autoencoder_kl_ltx2.py is "Thanks for driving me insane with the weird
    # patching order :(" -- do not "simplify" it.
    x = video.reshape(b, c, t // p_t, p_t, h // p, p, wd // p, p)
    x = x.permute(0, 1, 3, 7, 5, 2, 4, 6).flatten(1, 4)
    emit("patchify", x)

    # The encoder is CAUSAL. The checkpoint config carries `causal_decoder: false`
    # and says nothing about the encoder; diffusers' AutoencoderKLLTX2Video
    # defaults `encoder_causal=True`, and LTX2VideoEncoder3d.forward resolves
    # `causal = causal or self.is_causal`, so an unspecified call is causal.
    # (At T=1 -- the img2vid case -- causal and non-causal padding are the same
    # numbers: both fill the whole kernel with copies of the one frame. The
    # multi-frame parity run below is what actually pins this.)
    causal = True

    x = conv_in(x, causal=causal)
    emit("conv_in", x)
    for n, (kind, mod, _stride) in enumerate(stages):
        if kind == "res":
            for m in mod:
                x = m(x, None, None, causal=causal)
        else:
            x = _downsample_tapped(mod, x, causal, lambda s, t: emit(f"down_blocks.{n}.{s}", t))
        emit(f"down_blocks.{n}", x)

    x = norm_out(x)
    emit("norm_out", x)
    x = torch.nn.functional.silu(x)
    x = conv_out(x, causal=causal)
    emit("conv_out", x)

    mean = x[:, : int(cfg["latent_channels"])]
    emit("mean", mean)
    return mean


def xorshift_video(n):
    """Same generator as xorshift_latent; used for a deterministic input image."""
    return xorshift_latent(n)


def cmd_encode(src, argv):
    W, H, T = (int(a) for a in argv[:3])
    dump = None
    if "--dump" in argv:
        dump = argv[argv.index("--dump") + 1]
        os.makedirs(dump, exist_ok=True)
    cfg, stages, norm_out, conv_out, conv_in = build_encoder(src)
    C = int(cfg["in_channels"])
    vid = xorshift_video(C * T * H * W).reshape(1, C, T, H, W)
    x = torch.from_numpy(np.ascontiguousarray(vid)).float()

    def tap(name, t):
        a = t[0].contiguous().numpy().astype(np.float32)
        print(f"  {name:16s} {tuple(t.shape)}  rms {float(np.sqrt((a.astype(np.float64)**2).mean())):.6f}"
              f"  min {a.min():+.5f} max {a.max():+.5f}")
        if dump:
            # C-contiguous [C, T, H, W] IS the ggml [W, H, T, C] memory layout.
            a.tofile(os.path.join(dump, f"enc-{name}.bin"))

    out = encode(x, cfg, stages, norm_out, conv_out, conv_in, tap=tap)
    print("latent", tuple(out.shape))
    return out


def _psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse <= 0 else 10.0 * np.log10(255.0 * 255.0 / mse)


def cmd_roundtrip(src, path):
    from PIL import Image
    img = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    h, w, _ = img.shape
    x = torch.from_numpy((img / 127.5 - 1.0).transpose(2, 0, 1)[None, :, None]).float()

    cfg, stages, norm_out, conv_out, conv_in = build_encoder(src)
    lat = encode(x, cfg, stages, norm_out, conv_out, conv_in)
    print("latent", tuple(lat.shape), "rms", float(lat.pow(2).mean().sqrt()))

    dcfg, mods, dnorm, dconv, _stats = build(src)
    rec = decode(lat, dcfg, mods, dnorm, dconv)
    out = np.clip(rec[0, :, 0].numpy().transpose(1, 2, 0) * 0.5 + 0.5, 0, 1) * 255.0
    out = np.floor(out + 0.5).astype(np.uint8)
    print(f"round trip {w}x{h}: PSNR {_psnr(img, out):.2f} dB")
    return out


def main():
    src = sys.argv[1]
    if "--encode" in sys.argv:
        cmd_encode(src, sys.argv[sys.argv.index("--encode") + 1:])
        return
    if "--roundtrip" in sys.argv:
        cmd_roundtrip(src, sys.argv[sys.argv.index("--roundtrip") + 1])
        return
    Wl, Hl, Tl = (int(a) for a in sys.argv[2:5]) if len(sys.argv) > 4 else (4, 4, 2)
    cfg, mods, norm_out, conv_out, (mean, std) = build(src)
    C = int(cfg["latent_channels"])

    z = xorshift_latent(C * Wl * Hl * Tl).reshape(Tl, Hl, Wl, C) * std + mean
    latent = torch.from_numpy(np.ascontiguousarray(z.transpose(3, 0, 1, 2))[None]).float()
    out = decode(latent, cfg, mods, norm_out, conv_out)
    print("out", tuple(out.shape), "min", float(out.min()), "max", float(out.max()))

    img = np.floor(np.clip(out[0].numpy() / 2 + 0.5, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    img = img.transpose(1, 2, 3, 0)  # [T, H, W, C]
    for t in range(img.shape[0]):
        sd = float(np.mean([img[t, :, :, c].std() for c in range(3)]))
        print(f"  frame {t}: mean per-channel stddev {sd:.3f}")

    flat = img.reshape(-1)
    plane = img.shape[1] * img.shape[2] * 3
    print("\nstatic const unsigned char k_vae_golden[48] = {\n   ", end="")
    for i in range(48):
        print(" %3d," % flat[(i * 7919 * 131) % (plane * img.shape[0])], end="")
        if i % 12 == 11:
            print("\n   ", end="")
    print("\n};")


main()
