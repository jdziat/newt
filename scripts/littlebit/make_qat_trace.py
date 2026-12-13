#!/usr/bin/env python3
"""Pin the Python reference trace of the LittleBit QAT step (plan P6a), for the native trainer (P6c).

A two-layer toy student (two LBLinear with the residual path, a frozen dense head) is distilled from a dense
teacher with the recipe of scripts/littlebit/qat.py: KL(teacher || student) on the logits plus 10 * the mean
of the per-tap MSE of the hidden states, MeqMuon on the latent factors U, V (matrix lr), AdamW on the scales
h, g, l (scale lr), global-norm gradient clipping, the cosine schedule with 2 % warm-up (`_lr_at`), 100 steps, F32 on CPU.

It records everything the native implementation has to reproduce:
  * SmoothSign: forward values and backward factors on a probe vector (including 0 and values past saturation),
  * the initial latents and scales, the dense teacher, the batches,
  * step 0: hidden taps, logits, KL, MSE, total loss, the gradient of every parameter, the global gradient norm,
  * the learning rate of every step (the schedule),
  * after step 1 and after step 100: every parameter, the optimizer state (MeqMuon momentum, AdamW m / v),
    the global gradient norm of those steps, and the number of sign flips of the latents since the start.

File (little endian, tests/data/littlebit-qat-trace.bin): magic "LBQT0001", then named float32 blobs:
  u32 n_blobs, per blob: char name[40], u32 ndim, u32 dims[4] (row major as in PyTorch), f32 data.
Run:  python3 scripts/littlebit/make_qat_trace.py [out]      (needs torch and numpy)
"""
import argparse
import os
import struct
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qat  # noqa: E402
import qat_opt as qo  # noqa: E402

STEPS, T, D_IN, D_HID, RANK, VOCAB = 100, 8, 40, 24, 6, 16
LAM, CLIP, WARMUP = 10.0, 24.0, 0.02   # clip at the median gradient norm of the run: half the steps clip, half do not
MATRIX_LR, SCALE_LR = 3e-3, 2e-3


class Student(torch.nn.Module):
    def __init__(self, l1, l2, head):
        super().__init__()
        self.l1, self.l2, self.head = l1, l2, head

    def forward(self, x):
        h1 = self.l1(x)
        h2 = self.l2(h1)
        return h2 @ self.head.t(), [h1, h2]


def teacher_forward(w1, w2, head, x):
    h1 = x @ w1.t()
    h2 = h1 @ w2.t()
    return h2 @ head.t(), [h1, h2]


def build():
    g = torch.Generator().manual_seed(1234)
    w1 = torch.randn(D_HID, D_IN, generator=g) / np.sqrt(D_IN)
    w2 = torch.randn(D_HID, D_HID, generator=g) / np.sqrt(D_HID)
    head = torch.randn(VOCAB, D_HID, generator=g) / np.sqrt(D_HID)
    l1 = qat.LBLinear.from_dense(w1, RANK, residual=True)
    l2 = qat.LBLinear.from_dense(w2, RANK, residual=True)
    xs = [torch.randn(T, D_IN, generator=g) for _ in range(STEPS)]
    return w1, w2, head, l1, l2, xs


def named_params(st):
    return [(n, p) for n, p in st.named_parameters() if p.requires_grad]


def loss_fn(st, w1, w2, head, x):
    s_logits, s_hid = st(x)
    with torch.no_grad():
        t_logits, t_hid = teacher_forward(w1, w2, head, x)
    return qat.distill_loss(s_logits, s_hid, t_logits, t_hid, lam=LAM), (s_logits, s_hid, t_logits, t_hid)


def main(out):
    blobs = []

    def put(name, t):
        # a COPY: np.asarray of a CPU tensor shares its memory, and the optimizer updates the parameters in place later
        a = np.array(t.detach().cpu() if torch.is_tensor(t) else t, dtype=np.float32, copy=True, order="C")
        blobs.append((name, a))

    w1, w2, head, l1, l2, xs = build()
    st = Student(l1, l2, head)
    # the head is a frozen dense matrix: a buffer, not a parameter
    head_buf = head.clone()
    st.head = head_buf
    for n, p in named_params(st):
        put("init." + n, p)
    put("teacher.w1", w1), put("teacher.w2", w2), put("head", head_buf)
    put("x", torch.stack(xs))

    # SmoothSign probe: forward and backward factor on values incl. 0, +-1e-4 (inside the transition) and +-0.5 (saturated)
    probe = torch.tensor([-0.5, -0.05, -0.01, -1e-4, 0.0, 1e-4, 0.003, 0.01, 0.05, 0.5, 1.0], dtype=torch.float32, requires_grad=True)
    y = qat.SmoothSign.apply(probe, qat.SMOOTHSIGN_K)
    y.sum().backward()
    put("ss.x", probe), put("ss.y", y), put("ss.dydx", probe.grad)

    # step 0: forward and gradients
    (loss, parts), (s_logits, s_hid, t_logits, t_hid) = loss_fn(st, w1, w2, head_buf, xs[0])
    loss.backward()
    put("s0.logits", s_logits), put("s0.t_logits", t_logits)
    for i, (a, b) in enumerate(zip(s_hid, t_hid)):
        put(f"s0.h{i + 1}", a), put(f"s0.t_h{i + 1}", b)
    put("s0.kl", parts["kl"].reshape(1)), put("s0.mse", parts["mse"].reshape(1)), put("s0.loss", loss.detach().reshape(1))
    for n, p in named_params(st):
        put("s0.grad." + n, p.grad)
    params = [p for _, p in named_params(st)]
    put("s0.gnorm", torch.sqrt(sum((p.grad.double() ** 2).sum() for p in params)).float().reshape(1))
    for p in params:
        p.grad = None

    # training: exactly the loop of qat.train (per-group lr from _lr_at with the step before the increment, clip, step)
    opt = qo.build_optimizer("meqmuon", named_params(st), SCALE_LR, matrix_lr=MATRIX_LR)
    for gp in opt.param_groups:
        gp["base_lr"] = gp["lr"]
    init_signs = {n: (p.detach() >= 0).clone() for n, p in named_params(st) if p.ndim >= 2 and not qo.is_scale(n)}
    lrs, gnorms, losses = [], [], []
    for step in range(STEPS):
        for gp in opt.param_groups:
            gp["lr"] = qat._lr_at(step, STEPS, gp["base_lr"], WARMUP)
        lrs.append([gp["lr"] for gp in opt.param_groups])
        opt.zero_grad(set_to_none=True)
        (loss, parts), _ = loss_fn(st, w1, w2, head_buf, xs[step])
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(params, CLIP)
        gnorms.append(float(gn))
        losses.append(float(loss))
        opt.step()
        if step + 1 in (1, STEPS):
            tag = f"t{step + 1}"
            for n, p in named_params(st):
                put(f"{tag}.param." + n, p)
                for k, v in opt.state[p].items():
                    if torch.is_tensor(v) and v.ndim > 0:
                        put(f"{tag}.state.{n}.{k}", v)
            flips = {n: int(((p.detach() >= 0) != init_signs[n]).sum()) for n, p in named_params(st) if n in init_signs}
            put(f"{tag}.flips", np.array([sum(flips.values())], dtype=np.float32))
    put("lrs", np.array(lrs, dtype=np.float32)), put("gnorms", np.array(gnorms, dtype=np.float32)), put("losses", np.array(losses, dtype=np.float32))
    put("hp", np.array([LAM, CLIP, WARMUP, MATRIX_LR, SCALE_LR, qat.SMOOTHSIGN_K, STEPS], dtype=np.float32))
    names = sorted(n for n, _ in named_params(st))
    with open(out, "wb") as f:
        f.write(b"LBQT0001" + struct.pack("<I", len(blobs)))
        for name, a in blobs:
            dims = list(a.shape) + [1] * (4 - a.ndim)
            f.write(struct.pack("<40sI4I", name.encode(), a.ndim, *dims))
            f.write(a.astype("<f4").tobytes())
    n_gn_clipped = sum(1 for g in gnorms if g > CLIP)
    print(f"{out}: {len(blobs)} blobs, {os.path.getsize(out)} bytes; loss {losses[0]:.4f} -> {losses[-1]:.4f}; "
          f"clipped on {n_gn_clipped}/{STEPS} steps; sign flips in {STEPS} steps: {blobs[[b[0] for b in blobs].index(f't{STEPS}.flips')][1][0]:.0f}; params {names}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", default=os.path.join(HERE, "..", "..", "tests", "data", "littlebit-qat-trace.bin"))
    main(ap.parse_args().out)
