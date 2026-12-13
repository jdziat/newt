"""GPU-streamed host-offload exact FP32-master AdamW for LittleBit QAT.

Ported from littlebit-biteme/scripts/qwen4_qat/bf16_adamw.py and extended with optional Cautious
sign-alignment update masking (arXiv:2411.16085).

Why: at low polish learning rates (~4e-6..2e-5), BF16 latents without an FP32 master hit the BF16 ULP
dead-zone (updates smaller than ~|x| * 2^-8 are silently dropped), while FP8 moments + SR introduce sign
jitter. Keeping full 24-bit FP32 masters + BF16 moments in host RAM and streaming one parameter shard
(~60 MB) at a time onto the GPU for HBM-speed FP32 Adam math eliminates the dead-zone and jitter at
0 persistent GPU optimizer VRAM (<0.5 GiB transient) and ~30x faster than CPU Adam.
"""
from __future__ import annotations

import torch


def sr_to_bf16(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Stochastic rounding from float32 to bfloat16 (preserves NaN/Inf/overflow safely)."""
    xf = x.float().contiguous()
    bits = xf.view(torch.int32)
    rand = torch.randint(0, 1 << 16, xf.shape, dtype=torch.int32, device=xf.device, generator=generator)
    is_fin = (bits & 0x7F800000) < 0x7F800000
    rounded = bits + rand
    no_ovf = (rounded & 0x7F800000) < 0x7F800000
    sr = (rounded & ~0xFFFF).view(torch.float32).to(torch.bfloat16)
    rn = xf.to(torch.bfloat16)
    return torch.where(is_fin & no_ovf, sr, rn)


def split_factor_params(named_params, scale_leaves=("pri_h", "pri_g", "pri_l", "res_h", "res_g", "res_l")):
    """Split [(name, param)] into (latents, scales) matching on the last dotted component (FSDP-safe)."""
    scales, latents = [], []
    for name, p in named_params:
        leaf = name.rsplit(".", 1)[-1]
        if leaf in scale_leaves or leaf.endswith(("_h", "_g", "_l")):
            scales.append(p)
        else:
            latents.append(p)
    return latents, scales


def _apply_cautious(upd: torch.Tensor, grad: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    mask = (upd * grad) > 0
    scale = 1.0 / mask.float().mean().clamp_min(eps)
    return torch.where(mask, upd * scale, torch.zeros_like(upd))


class OffloadMasterAdamW(torch.optim.Optimizer):
    """Per-param-group AdamW supporting on-GPU FP32 masters or GPU-streamed host-offloaded FP32 masters.

    Group keys:
      - `fp32_master` (bool): maintain a full float32 master copy of the parameter
      - `sr_write_back` (bool): stochastically round the updated master when writing back to bf16
      - `cpu_state` (bool): keep m, v, and master in host RAM; stream one tensor at a time to GPU for step math
      - `bf16_moments` (bool): store offloaded m, v as bfloat16 (halves host RAM & PCIe traffic)
      - `cautious` (bool): apply cautious sign-alignment update masking (arXiv:2411.16085)
    """

    def __init__(self, params, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
                 fp32_master=False, sr_write_back=False, cpu_state=False, bf16_moments=True,
                 cautious=False):
        super().__init__(params, dict(
            lr=lr, betas=betas, eps=eps, weight_decay=weight_decay,
            fp32_master=fp32_master, sr_write_back=sr_write_back,
            cpu_state=cpu_state, bf16_moments=bf16_moments, cautious=cautious,
        ))
        for g in self.param_groups:
            g["base_lr"] = g["lr"]
        self._cstate: dict[int, dict] = {}

    def state_bytes(self) -> int:
        n = sum(v.numel() * v.element_size() for st in self.state.values()
                for v in st.values() if torch.is_tensor(v))
        for plan in self._cstate.values():
            for k in ("hm", "hv", "master"):
                t = plan.get(k)
                if torch.is_tensor(t):
                    n += t.numel() * t.element_size()
        return n

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for g in self.param_groups:
            lr, (b1, b2), eps, wd = g["lr"], g["betas"], g["eps"], g["weight_decay"]
            master_mode = g["fp32_master"]
            cpu = g.get("cpu_state", False)
            cautious = g.get("cautious", False)
            if cpu and any(p.is_cuda for p in g["params"]):
                self._step_cpu_batched(g, lr, (b1, b2), eps, wd, master_mode, cautious)
                continue
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    mdt = torch.float32 if master_mode else torch.bfloat16
                    sdev = torch.device("cpu") if cpu else p.device
                    st["m"] = torch.zeros(p.shape, dtype=mdt, device=sdev)
                    st["v"] = torch.zeros_like(st["m"])
                    if master_mode:
                        st["master"] = p.detach().float().to(sdev).clone()
                st["step"] += 1
                t, m, v = st["step"], st["m"], st["v"]
                bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
                grad = p.grad.detach().to(m.device, torch.float32)
                grad = torch.where(torch.isfinite(grad), grad, torch.zeros_like(grad))
                if m.dtype == torch.float32:
                    m.mul_(b1).add_(grad, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    mf, vf = m, v
                else:
                    mf = m.float().mul_(b1).add_(grad, alpha=1.0 - b1)
                    vf = v.float().mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
                    m.copy_(mf.to(m.dtype))
                    v.copy_(vf.to(v.dtype))
                denom = (vf / bc2).sqrt_().add_(eps)
                upd = (mf / bc1).div_(denom)
                if cautious:
                    upd = _apply_cautious(upd, grad)
                if master_mode:
                    master = st["master"]
                    if wd:
                        master.mul_(1.0 - lr * wd)
                    master.add_(upd, alpha=-lr)
                    out = sr_to_bf16(master) if (g["sr_write_back"] and p.dtype == torch.bfloat16) else master.to(p.dtype)
                    p.copy_(out.to(p.device))
                else:
                    pf = p.detach().to(m.device, torch.float32)
                    if wd:
                        pf.mul_(1.0 - lr * wd)
                    pf.add_(upd, alpha=-lr)
                    out = sr_to_bf16(pf) if (g["sr_write_back"] and p.dtype == torch.bfloat16) else pf.to(p.dtype)
                    p.copy_(out.to(p.device))
        return loss

    @torch.no_grad()
    def _step_cpu_batched(self, g, lr, betas, eps, wd, master_mode, cautious):
        """Host-offloaded flat state + GPU-streamed FP32 AdamW (~30x faster than CPU Adam, <0.5 GiB transient VRAM)."""
        b1, b2 = betas
        plan = self._cstate.get(id(g))
        params = [p for p in g["params"] if p.is_cuda]
        if plan is None:
            n = sum(p.numel() for p in params)
            mdt = torch.bfloat16 if (g.get("bf16_moments", True) or not master_mode) else torch.float32
            offs, o = {}, 0
            for p in params:
                offs[p] = o
                o += p.numel()
            hm = torch.zeros(n, dtype=mdt)
            hv = torch.zeros(n, dtype=mdt)
            master = torch.zeros(n, dtype=torch.float32) if master_mode else None
            if master_mode:
                for p in params:
                    o, k = offs[p], p.numel()
                    master[o:o + k].copy_(p.detach().reshape(-1).to("cpu", torch.float32))
            plan = dict(params=params, offs=offs, hm=hm, hv=hv, master=master)
            self._cstate[id(g)] = plan
        hm, hv, mstr = plan["hm"], plan["hv"], plan["master"]
        t = max((self.state[p].get("step", 0) for p in params), default=0) + 1
        for p in params:
            self.state[p]["step"] = t
        bc1, bc2 = 1.0 - b1 ** t, 1.0 - b2 ** t
        sr_wb = g["sr_write_back"]
        for p in params:
            if p.grad is None:
                continue
            dev = p.device
            o, k = plan["offs"][p], p.numel()
            grad = p.grad.detach().reshape(-1).float()
            grad = torch.where(torch.isfinite(grad), grad, torch.zeros_like(grad))
            mg = hm[o:o + k].to(dev, non_blocking=False).float()
            vg = hv[o:o + k].to(dev, non_blocking=False).float()
            mg.mul_(b1).add_(grad, alpha=1.0 - b1)
            vg.mul_(b2).addcmul_(grad, grad, value=1.0 - b2)
            hm[o:o + k].copy_(mg.to(hm.dtype).to("cpu"))
            hv[o:o + k].copy_(vg.to(hv.dtype).to("cpu"))
            denom = (vg / bc2).sqrt_().add_(eps)
            upd = (mg / bc1).div_(denom)
            if cautious:
                upd = _apply_cautious(upd, grad)
            if master_mode:
                mst = mstr[o:o + k].to(dev, non_blocking=False)
                if wd:
                    mst.mul_(1.0 - lr * wd)
                mst.add_(upd, alpha=-lr)
                mstr[o:o + k].copy_(mst.to("cpu"))
                new_val = sr_to_bf16(mst) if (sr_wb and p.dtype == torch.bfloat16) else mst.to(p.dtype)
                p.detach().reshape(-1).copy_(new_val)
            else:
                pf = p.detach().reshape(-1).float()
                if wd:
                    pf.mul_(1.0 - lr * wd)
                pf.add_(upd, alpha=-lr)
                new_val = sr_to_bf16(pf) if (sr_wb and p.dtype == torch.bfloat16) else pf.to(p.dtype)
                p.detach().reshape(-1).copy_(new_val)
            p.grad = None
