#!/usr/bin/env python3
"""PyTorch reference for the LTX-2.5 audio decode chain (Task 8b).

Reads the RAW safetensors with PyTorch; the C++ under test reads the converted
GGUF with GGML. Nothing is shared between the two paths, so agreement falsifies
an error on either side of the conversion AND in every GGML primitive.

    python3 tests/ltx2-audio-reference.py <ltx-2.5-audio-vae-bf16.safetensors> \
        [--frames N] [--sweep] [--dump-dir DIR]

WHAT THIS ARTIFACT VALIDATES, AND WHAT IT CANNOT

  conversion (bf16 round trip, name mapping, `ltx2.audio.*` KV)
      INDEPENDENTLY VALIDATED -- different reader, different file, different
      numeric library.
  primitives (anti-aliased resample, snakebeta, transposed-conv trim, causal
  2-D padding, pixel_norm, the STFT/mel)
      VALIDATED against torch's own conv/interpolate.
  the block plan (LDM decoder walk, AMPBlock1 layout)
      SHARED REASONING. Both sides descend from one reading of the config;
      parity cannot falsify it. The `--sweep` measurements below are the
      independent evidence for the parts of that reading that could go either
      way, because they score conventions against the WEIGHTS rather than
      against another transcription of my reading.

MEASUREMENTS (`--sweep`), all reproduced by this script:

  * VAE image layout / padding: encode->decode reconstruction of a real
    log-mel, over {H=time,H=mel} x {causal,symmetric} x {resample mel,
    resample time, resample BOTH}. [H=time, causal, both axes] wins at
    +0.9691, mel-axis-only is +0.9664 and everything else is <= +0.8204.
    Both-axes is also the only reading that reconciles the transformer's
    audio RoPE clock with the decoder's -- see `clock-and-colour.md`.
  * snake alpha_logscale: vocoder(mel) vs its own input mel, +0.8575 with the
    exp and +0.6786 without.
  * the BWE is a residual: the fraction of its output energy per octave.
  * latent channel order: `per_channel_statistics` is ~5x smoother along the
    mel axis under c*16+m than under m*8+c.
"""
import argparse
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open


# ---------------------------------------------------------------- weights
class W:
    def __init__(self, path):
        self.f = safe_open(path, framework="pt")
        self.cfg = json.loads(self.f.metadata()["config"])
        self.keys = set(self.f.keys())

    def __call__(self, k):
        return self.f.get_tensor(k).float()

    def has(self, k):
        return k in self.keys


# ---------------------------------------------------------------- audio VAE
# Layout [B, C, H=time, W=mel]; causal along H, zeros along W. BOTH axes are
# resampled by 2 per level, i.e. 4x on time and 4x on mel over two levels --
# see `clock-and-colour.md`. The checkpoint's ddconfig says
# `downsample_time: false`, and that key is NOT what the weights want: scored
# by encode->decode reconstruction of a real log-mel, resample=(2,2) beats
# (1,2) at +0.9691 vs +0.9664 while producing the SAME 128-wide latent, and
# only (2,2) reconciles the transformer's audio RoPE clock (25 latents/s) with
# the decoder's.
def pixel_norm(x, eps=1e-8):
    return x * torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + eps)


def swish(x):
    return x * torch.sigmoid(x)


def cconv2d(x, weight, bias, causal=True):
    kh, kw = weight.shape[2], weight.shape[3]
    ph = (kh - 1, 0) if causal else ((kh - 1) // 2, (kh - 1) // 2)
    x = F.pad(x, (kw // 2, kw // 2, ph[0], ph[1]))
    return F.conv2d(x, weight, bias)


def resblock(g, x, p, causal=True):
    h = swish(pixel_norm(x))
    h = cconv2d(h, g(p + ".conv1.conv.weight"), g(p + ".conv1.conv.bias"), causal)
    h = swish(pixel_norm(h))
    h = cconv2d(h, g(p + ".conv2.conv.weight"), g(p + ".conv2.conv.bias"), causal)
    if g.has(p + ".nin_shortcut.conv.weight"):
        x = cconv2d(x, g(p + ".nin_shortcut.conv.weight"),
                    g(p + ".nin_shortcut.conv.bias"), causal)
    return x + h


def vae_decode(g, z, causal=True, up_dims=(2, 2)):
    dd = g.cfg["audio_vae"]["model"]["params"]["ddconfig"]
    nres, nlev = dd["num_res_blocks"], len(dd["ch_mult"])
    x = cconv2d(z, g("audio_vae.decoder.conv_in.conv.weight"),
                g("audio_vae.decoder.conv_in.conv.bias"), causal)
    x = resblock(g, x, "audio_vae.decoder.mid.block_1", causal)
    x = resblock(g, x, "audio_vae.decoder.mid.block_2", causal)
    for lev in reversed(range(nlev)):
        for b in range(nres + 1):
            x = resblock(g, x, f"audio_vae.decoder.up.{lev}.block.{b}", causal)
        if lev != 0:
            x = F.interpolate(x, scale_factor=up_dims, mode="nearest")
            x = cconv2d(x, g(f"audio_vae.decoder.up.{lev}.upsample.conv.conv.weight"),
                        g(f"audio_vae.decoder.up.{lev}.upsample.conv.conv.bias"), causal)
            if causal and up_dims[0] == 2:
                # LTX2AudioUpsample, causality_axis="height": the nearest-2x on
                # the time axis emits one frame that the causal conv cannot have
                # seen, and the reference drops it (`x[:, :, 1:, :]`). Two levels
                # therefore take T -> 4T - 3, which is exactly the decoder's
                # own `max(T * 4 - (4 - 1), 1)`.
                x = x[:, :, 1:, :]
    x = swish(pixel_norm(x))
    return cconv2d(x, g("audio_vae.decoder.conv_out.conv.weight"),
                   g("audio_vae.decoder.conv_out.conv.bias"), causal)


def vae_encode(g, x, causal=True, dims=(2, 2)):
    """Only used by --sweep; the decode path never runs an encoder."""
    dd = g.cfg["audio_vae"]["model"]["params"]["ddconfig"]
    nres, nlev = dd["num_res_blocks"], len(dd["ch_mult"])
    h = cconv2d(x, g("audio_vae.encoder.conv_in.conv.weight"),
                g("audio_vae.encoder.conv_in.conv.bias"), causal)
    for lev in range(nlev):
        for b in range(nres):
            h = resblock(g, h, f"audio_vae.encoder.down.{lev}.block.{b}", causal)
        if lev != nlev - 1:
            sh, sw = dims
            ph = (2, 0) if (causal and sh == 2) else (1, 1)
            pw = (0, 1) if sw == 2 else (1, 1)
            h = F.pad(h, (pw[0], pw[1], ph[0], ph[1]))
            h = F.conv2d(h, g(f"audio_vae.encoder.down.{lev}.downsample.conv.weight"),
                         g(f"audio_vae.encoder.down.{lev}.downsample.conv.bias"), stride=(sh, sw))
    h = resblock(g, h, "audio_vae.encoder.mid.block_1", causal)
    h = resblock(g, h, "audio_vae.encoder.mid.block_2", causal)
    h = swish(pixel_norm(h))
    return cconv2d(h, g("audio_vae.encoder.conv_out.conv.weight"),
                   g("audio_vae.encoder.conv_out.conv.bias"), causal)


# ---------------------------------------------------------------- generator
def snakebeta(x, alpha, beta, logscale=True):
    a, b = alpha.view(1, -1, 1), beta.view(1, -1, 1)
    if logscale:
        a, b = torch.exp(a), torch.exp(b)
    return x + (1.0 / (b + 1e-9)) * torch.sin(x * a).pow(2)


def up_sample1d(x, filt, ratio=2):
    C, k = x.shape[1], filt.numel()
    pad = k // ratio - 1
    pl = pad * ratio + (k - ratio) // 2
    pr = pad * ratio + (k - ratio + 1) // 2
    x = F.pad(x, (pad, pad), mode="replicate")
    x = ratio * F.conv_transpose1d(x, filt.view(1, 1, k).expand(C, -1, -1),
                                   stride=ratio, groups=C)
    return x[..., pl:-pr]


def down_sample1d(x, filt, ratio=2):
    C, k = x.shape[1], filt.numel()
    even = (k % 2 == 0)
    x = F.pad(x, (k // 2 - int(even), k // 2), mode="replicate")
    return F.conv1d(x, filt.view(1, 1, k).expand(C, -1, -1), stride=ratio, groups=C)


def act1d(g, x, p, logscale=True):
    x = up_sample1d(x, g(p + ".upsample.filter").flatten())
    x = snakebeta(x, g(p + ".act.alpha"), g(p + ".act.beta"), logscale)
    return down_sample1d(x, g(p + ".downsample.lowpass.filter").flatten())


def get_padding(k, d):
    return (k * d - d) // 2


def generator(g, x, prefix, cfg, logscale=True):
    rates, uks = cfg["upsample_rates"], cfg["upsample_kernel_sizes"]
    rks, dils = cfg["resblock_kernel_sizes"], cfg["resblock_dilation_sizes"]
    nk = len(rks)
    x = F.conv1d(x, g(prefix + ".conv_pre.weight"), g(prefix + ".conv_pre.bias"), padding=3)
    for i, (u, uk) in enumerate(zip(rates, uks)):
        x = F.conv_transpose1d(x, g(f"{prefix}.ups.{i}.weight"), g(f"{prefix}.ups.{i}.bias"),
                               stride=u, padding=(uk - u) // 2)
        xs = None
        for j in range(nk):
            r, h = i * nk + j, x
            for l, d in enumerate(dils[j]):
                t = act1d(g, h, f"{prefix}.resblocks.{r}.acts1.{l}", logscale)
                t = F.conv1d(t, g(f"{prefix}.resblocks.{r}.convs1.{l}.weight"),
                             g(f"{prefix}.resblocks.{r}.convs1.{l}.bias"),
                             dilation=d, padding=get_padding(rks[j], d))
                t = act1d(g, t, f"{prefix}.resblocks.{r}.acts2.{l}", logscale)
                t = F.conv1d(t, g(f"{prefix}.resblocks.{r}.convs2.{l}.weight"),
                             g(f"{prefix}.resblocks.{r}.convs2.{l}.bias"),
                             dilation=1, padding=get_padding(rks[j], 1))
                h = h + t
            xs = h if xs is None else xs + h
        x = xs / nk
    x = act1d(g, x, f"{prefix}.act_post", logscale)
    x = F.conv1d(x, g(f"{prefix}.conv_post.weight"),
                 g(f"{prefix}.conv_post.bias") if g.has(f"{prefix}.conv_post.bias") else None,
                 padding=3)
    # NO final activation when use_tanh_at_final is 0. `LTX2Vocoder.forward`
    # (diffusers pipelines/ltx2/vocoder.py) applies tanh for final_act_fn
    # "tanh", clamp for "clamp", and nothing otherwise, and LTX2VocoderWithBWE
    # passes None for both generators. The only clamp in the chain is the one
    # on `residual + skip` at the end of the BWE forward.
    return torch.tanh(x) if cfg.get("use_tanh_at_final") else x


# ---------------------------------------------------------------- mel (BWE)
def bwe_mel(g, wav, hop=80, n_fft=512, clip=1e-5):
    """wav: [C, N] -> [C, n_mels, T], CAUSAL left-only zero pad, log(clamp(mag)).

    `CausalSTFT.forward` pads `max(0, window_length - hop_length)` = 432 zeros
    on the LEFT only. This used to be the ordinary centred reflect pad, which
    is the same signal shifted by two frames -- see the comment in
    `aud_mel_of_pcm` for the measured relative L2 that identified it.
    """
    fb, mb = g("vocoder.mel_stft.stft_fn.forward_basis"), g("vocoder.mel_stft.mel_basis")
    x = F.pad(wav.unsqueeze(1), (max(0, n_fft - hop), 0))
    ft = F.conv1d(x, fb, stride=hop)
    cut = n_fft // 2 + 1
    mag = torch.sqrt(ft[:, :cut] ** 2 + ft[:, cut:] ** 2)
    return torch.log(torch.clamp(torch.matmul(mb, mag), min=clip))


def interpolate(x, ratio, half=16):
    """`UpSample1d(ratio=ratio, window_type="hann")` from diffusers, verbatim.

    No longer an open binary and no longer a transcription of the C function:
    `LTX2VocoderWithBWE.__init__` names this resampler, so the pcm48 parity now
    measures LTX's filter on both halves.

    `--fingerprint` prints this filter's impulse response; tests/test-ltx2.cpp
    pins the same twelve numbers, so swapping the filter forces both the
    fingerprint and k_audio_pcm48_golden to be regenerated together.
    """
    rolloff, lpw = 0.99, 6
    width = math.ceil(lpw / rolloff)
    ksize = 2 * width * ratio + 1
    pad, pad_left, pad_right = width, 2 * width * ratio, ksize - ratio
    ta = (torch.arange(ksize, dtype=torch.float64) / ratio - width) * rolloff
    win = torch.cos(ta.clamp(-lpw, lpw) * math.pi / lpw / 2) ** 2
    filt = (torch.sinc(ta) * win * rolloff / ratio).view(1, 1, -1)

    C = x.shape[0]
    y = F.pad(x.double().unsqueeze(0), (pad, pad), mode="replicate")
    y = ratio * F.conv_transpose1d(y, filt.expand(C, -1, -1), stride=ratio, groups=C)
    return y[0, :, pad_left:-pad_right].float()


# ---------------------------------------------------------------- the chain
def xorshift(n):
    """Bit-identical to vae_fill_xorshift in tests/test-ltx2.cpp."""
    s = 0x12345678
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        s ^= (s << 13) & 0xFFFFFFFF
        s ^= s >> 17
        s ^= (s << 5) & 0xFFFFFFFF
        out[i] = (s >> 8) / 16777216.0 * 2.0 - 1.0
    return out


def fixed_latent(g, frames):
    """[128, T] normalised, then z*std + mean, then to the VAE's [1, 8, T, 16]."""
    dd = g.cfg["audio_vae"]["model"]["params"]["ddconfig"]
    zc = dd["z_channels"]
    ml = dd["mel_bins"] // (1 << (len(dd["ch_mult"]) - 1))
    lc = zc * ml
    z = torch.from_numpy(xorshift(lc * frames).reshape(frames, lc))
    mean = g("audio_vae.per_channel_statistics.mean-of-means")
    std = g("audio_vae.per_channel_statistics.std-of-means")
    z = z * std + mean                                   # [T, 128]
    return z.view(frames, zc, ml).permute(1, 0, 2).unsqueeze(0), z


def run_chain(g, frames, bwe=True):
    zin, flat = fixed_latent(g, frames)
    with torch.no_grad():
        mel = vae_decode(g, zin)[0]                       # [C, T, mel]
        mel_cm = mel.permute(0, 2, 1)                     # [C, mel, T]
        x = mel_cm.reshape(1, -1, mel_cm.shape[2])
        pcm16 = generator(g, x, "vocoder.vocoder", g.cfg["vocoder"]["vocoder"])[0]
        out = {"latent": flat, "mel": mel_cm, "pcm16": pcm16}
        if bwe:
            m2 = bwe_mel(g, pcm16)
            r = generator(g, m2.reshape(1, -1, m2.shape[2]),
                          "vocoder.bwe_generator", g.cfg["vocoder"]["bwe"])[0]
            ratio = g.cfg["vocoder"]["bwe"]["output_sampling_rate"] // \
                g.cfg["vocoder"]["bwe"]["input_sampling_rate"]
            lo = interpolate(pcm16, ratio)
            n = min(lo.shape[1], r.shape[1])
            out["pcm48"] = torch.clamp(lo[:, :n] + r[:, :n], -1.0, 1.0)
            out["bwe_residual"] = r
    return out


def golden_table(x, n, stride, name):
    v = x.flatten()
    idx = [(i * stride) % v.numel() for i in range(n)]
    print(f"// {name}: {n} samples of {tuple(x.shape)} at stride {stride}")
    print(f"static const float {name}[{n}] = {{")
    for i in range(0, n, 6):
        print("    " + ", ".join(f"{v[j].item():+.6f}f" for j in idx[i:i + 6]) + ",")
    print("};")


def sweep(g):
    import itertools
    torch.manual_seed(0)
    n = 16000
    t = torch.arange(n).float() / 16000

    def chan(f0, ph):
        y = sum((1.0 / (k + 1)) * torch.sin(2 * math.pi * f0 * (k + 1) * t + ph +
                                            0.3 * torch.sin(2 * math.pi * 5 * t)) for k in range(6))
        return 0.4 * y * torch.exp(-12 * ((t - 0.5) ** 2)) + 0.02 * torch.randn(n)

    wav = torch.stack([chan(220.0, 0.0), chan(277.2, 1.1)])
    mel = bwe_mel(g, wav)[:, :, :200]

    def corr(a, b):
        m, k = min(a.shape[2], b.shape[2]), min(a.shape[3], b.shape[3])
        a, b = a[:, :, :m, :k].flatten().double(), b[:, :, :m, :k].flatten().double()
        a, b = a - a.mean(), b - b.mean()
        return (a @ b / (a.norm() * b.norm())).item()

    print("=== VAE layout / padding, by encode->decode reconstruction ===")
    for lname, img in (("H=time,W=mel", mel.permute(0, 2, 1).unsqueeze(0)),
                       ("H=mel,W=time", mel.unsqueeze(0))):
        for causal, dims in itertools.product([True, False], [(1, 2), (2, 1), (2, 2)]):
            with torch.no_grad():
                mu = vae_encode(g, img, causal, dims)[:, :8]
                rec = vae_decode(g, mu, causal, dims)
            per = mu.shape[1] * (mu.shape[3] if lname.startswith("H=time") else mu.shape[2])
            print(f"  {lname:14s} causal={str(causal):5s} resample={dims} "
                  f"latent={tuple(mu.shape)} per-step={per:4d} corr={corr(img, rec):+.4f}")

    print("\n=== latent channel order, by smoothness of per_channel_statistics ===")
    for nm in ("mean-of-means", "std-of-means"):
        v = g("audio_vae.per_channel_statistics." + nm)
        a = (v.view(8, 16)[:, 1:] - v.view(8, 16)[:, :-1]).abs().mean()
        b = (v.view(16, 8)[1:, :] - v.view(16, 8)[:-1, :]).abs().mean()
        print(f"  {nm}: mean |delta| along mel  c*16+m={a:.4f}  m*8+c={b:.4f}  ratio={b/a:.2f}")

    print("\n=== snake alpha_logscale, by vocoder(mel) vs its own input mel ===")
    n2 = 4000
    t2 = torch.arange(n2).float() / 16000
    w2 = torch.stack([0.4 * sum((1.0 / (k + 1)) * torch.sin(2 * math.pi * 220 * (k + 1) * t2)
                                for k in range(6)) * torch.exp(-40 * ((t2 - 0.12) ** 2)),
                      0.4 * sum((1.0 / (k + 1)) * torch.sin(2 * math.pi * 277 * (k + 1) * t2 + 1.1)
                                for k in range(6)) * torch.exp(-40 * ((t2 - 0.12) ** 2))])
    m1024 = mel_1024(g, w2)
    for ls in (True, False):
        with torch.no_grad():
            y = generator(g, m1024.reshape(1, -1, m1024.shape[2]), "vocoder.vocoder",
                          g.cfg["vocoder"]["vocoder"], logscale=ls)
        m2 = mel_1024(g, y[0][:, :n2])
        mm = min(m2.shape[2], m1024.shape[2])
        p, q = m2[:, :, :mm].flatten(), m1024[:, :, :mm].flatten()
        p, q = p - p.mean(), q - q.mean()
        print(f"  logscale={str(ls):5s} out RMS {y.pow(2).mean().sqrt():.4f} "
              f"mel corr {((p @ q) / (p.norm() * q.norm())).item():+.4f}")

    print("\n=== is the BWE a residual? energy of its output per band ===")
    mb = bwe_mel(g, w2[:, :3200])
    with torch.no_grad():
        r = generator(g, mb.reshape(1, -1, mb.shape[2]), "vocoder.bwe_generator",
                      g.cfg["vocoder"]["bwe"])[0]
    S = torch.fft.rfft(r[0] * torch.hann_window(r.shape[1]))
    f = torch.fft.rfftfreq(r.shape[1], 1 / 48000)
    p = S.abs() ** 2
    for lo, hi in ((0, 1000), (1000, 4000), (4000, 8000), (8000, 16000), (16000, 24000)):
        m = (f >= lo) & (f < hi)
        print(f"  {lo:6d}-{hi:6d} Hz: {100 * p[m].sum() / p.sum():6.2f}%")


def mel_1024(g, wav, sr=16000, n_fft=1024, hop=160, n_mels=64, fmax=8000):
    """The VAE's own training mel. NOT used by the decode path -- the decoder
    emits this directly -- only by --sweep, which needs a way to measure the
    vocoder. The filterbank code below reproduces the checkpoint's STORED
    512-point mel_basis to bf16 precision, which is what makes it trustworthy
    at 1024."""
    win = torch.hann_window(n_fft)
    fb = np.fft.fft(np.eye(n_fft))
    cut = n_fft // 2 + 1
    basis = torch.from_numpy(np.vstack([np.real(fb[:cut]), np.imag(fb[:cut])])).float()
    basis = basis[:, None, :] * win.view(1, 1, -1)
    x = F.pad(wav.unsqueeze(1), (n_fft // 2, n_fft // 2), mode="reflect")
    ft = F.conv1d(x, basis, stride=hop)
    mag = torch.sqrt(ft[:, :cut] ** 2 + ft[:, cut:] ** 2)
    return torch.log(torch.clamp(torch.from_numpy(
        mel_filterbank(sr, n_fft, n_mels, 0, fmax)).float() @ mag, min=1e-5))


def hz_to_mel(f):
    f = np.asarray(f, dtype=float)
    m = f / (200.0 / 3)
    hi = f >= 1000.0
    m[hi] = 15.0 + np.log(f[hi] / 1000.0) / (np.log(6.4) / 27.0)
    return m


def mel_to_hz(m):
    m = np.asarray(m, dtype=float)
    f = m * (200.0 / 3)
    hi = m >= 15.0
    f[hi] = 1000.0 * np.exp((m[hi] - 15.0) * (np.log(6.4) / 27.0))
    return f


def mel_filterbank(sr, n_fft, n_mels, fmin, fmax):
    """librosa's slaney-normalised mel. Verified against the checkpoint's own
    `vocoder.mel_stft.mel_basis` -- max abs difference 5.6e-5, which is the
    bf16 quantisation of the stored copy."""
    ff = np.linspace(0, sr / 2, 1 + n_fft // 2)
    mels = np.linspace(hz_to_mel([fmin])[0], hz_to_mel([fmax])[0], n_mels + 2)
    freqs = mel_to_hz(mels)
    fdiff = np.diff(freqs)
    ramps = freqs[:, None] - ff[None, :]
    out = np.zeros((n_mels, len(ff)))
    for i in range(n_mels):
        out[i] = np.maximum(0, np.minimum(-ramps[i] / fdiff[i], ramps[i + 2] / fdiff[i + 1]))
    return out * (2.0 / (freqs[2:n_mels + 2] - freqs[:n_mels]))[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--fingerprint", action="store_true",
                    help="print the interpolation filter's impulse response and exit")
    ap.add_argument("--no-bwe", action="store_true")
    ap.add_argument("--dump-dir")
    a = ap.parse_args()
    if a.fingerprint:
        imp = torch.zeros(1, 33)
        imp[0, 16] = 1.0
        r = interpolate(imp, 3)[0]
        print("interpolation filter impulse response, 12 taps around the centre:")
        print("    " + ", ".join(f"{v:+.6f}f" for v in r[16 * 3 - 6:16 * 3 + 6].tolist()))
        print(f"    sum = {r.sum().item():.6f} (the reference filter is NOT renormalised: "
              f"3.001398 at ratio 3, not 3)")
        return
    g = W(a.checkpoint)

    # THE ONE GENUINELY INDEPENDENT VALIDATION IN THIS FILE, AND IT IS ASSERTED.
    #
    # Everything else here is torch mirroring our own C++. This is not: the
    # filterbank is computed from the Slaney mel formula and compared against the
    # basis the CHECKPOINT stores. If they disagree, our mel scale is not the
    # model's, and every golden minted below -- the mel golden and both pcm
    # goldens, which the C++ suite then asserts against -- would be minted from
    # the wrong scale and would agree with a wrong implementation forever.
    #
    # It used to PRINT the difference and continue. A drifted basis printed
    # `1e+00` and main() went on to mint the goldens from it. The tolerance is
    # set from the observed agreement, not chosen to accommodate a failure.
    # DERIVED, not chosen. The stored basis is bf16: 8 mantissa bits, so a
    # relative 2^-9 = 0.20%. Its largest entry is ~0.0295, which puts the
    # expected max abs disagreement at ~5.8e-5 -- and 5.60e-5 is what is
    # measured, i.e. the agreement is already AT the storage precision and no
    # tolerance below it can ever be met. The 1e-5 this used to carry was
    # therefore unsatisfiable: it contradicted mel_filterbank's own docstring
    # ("max abs difference 5.6e-5, which is the bf16 quantisation of the stored
    # copy") and refused every mint. Set at 2x the bf16 bound so a real change
    # of scale, limits, FFT size or normalisation -- all of which move this by
    # orders of magnitude, not by a factor of two -- still fails.
    MEL_BASIS_TOL = 1.2e-4
    stored = g("vocoder.mel_stft.mel_basis").numpy()
    mine = mel_filterbank(16000, 512, 64, 0, 8000)
    diff = float(np.abs(stored - mine).max())
    bf16_bound = float(np.abs(stored).max()) * 2.0 ** -9
    print(f"mel filterbank vs the checkpoint's stored basis: max abs diff {diff:.2e} "
          f"(bf16 storage bound {bf16_bound:.2e}, tolerance {MEL_BASIS_TOL:.1e})")
    if not (diff <= MEL_BASIS_TOL):
        raise SystemExit(
            f"REFUSING TO MINT GOLDENS: the mel filterbank computed here differs from the "
            f"checkpoint's stored vocoder.mel_stft.mel_basis by {diff:.3e}, above the "
            f"{MEL_BASIS_TOL:.0e} tolerance. The mel scale, its frequency limits, the FFT size "
            f"or the normalisation convention no longer match the model. Goldens minted from "
            f"this basis would pin the wrong scale, and the C++ suite would then assert against "
            f"it indefinitely."
        )

    if a.sweep:
        sweep(g)
        return

    out = run_chain(g, a.frames, bwe=not a.no_bwe)
    for k, v in out.items():
        print(f"{k:13s} {tuple(v.shape)}  rms {v.pow(2).mean().sqrt():.6f}  "
              f"min {v.min():+.4f} max {v.max():+.4f}")
    # Emitted in the C++ side's OWN layout so the golden table can be compared
    # against ltx2_audio_decode_mel / _vocode output with no re-indexing in the
    # test -- a re-index in the test is one more place for the two sides to
    # agree for the wrong reason.
    mel_cpp = out["mel"].permute(2, 0, 1).contiguous()      # [T, C, mel]
    golden_table(mel_cpp, 24, 977, "k_audio_mel_golden")
    golden_table(out["pcm16"].t().contiguous(), 24, 1009, "k_audio_pcm16_golden")
    if "pcm48" in out:
        golden_table(out["pcm48"].t().contiguous(), 24, 3011, "k_audio_pcm48_golden")
    if a.dump_dir:
        for k, v in out.items():
            v.contiguous().numpy().astype(np.float32).tofile(f"{a.dump_dir}/{k}.f32")
        print("dumped to", a.dump_dir)


if __name__ == "__main__":
    sys.exit(main())
