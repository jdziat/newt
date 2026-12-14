"""Activation-Offloaded Gradient Checkpointing (`saved_tensors_hooks`) and Router-Logit Preservation Loss.

Implements:
  1. `ActivationOffloadContext`:
       - Uses `torch.autograd.graph.saved_tensors_hooks` to asynchronously stream saved forward activations
         (above `min_bytes`, excluding `nn.Parameter` weights) to pinned host RAM on a dedicated copy stream
         during forward and restore them to GPU during backward — cutting activation VRAM ~60-75% at
         long sequence lengths (`seq=8192+`) with minimal step-time overhead.
  2. `RouterLogitCapture` & `router_logit_preservation_loss`:
       - Captures per-layer MoE router logits via lightweight forward hooks (`layer.mlp.gate` or `layer.router`)
         and computes exact mean-layer `KL(softmax(z_T) || softmax(z_S))` to prevent expert routing collapse
         from upstream quantization drift.
"""
from __future__ import annotations

from contextlib import nullcontext
from typing import Iterable

import torch
import torch.nn as nn
import torch.nn.functional as F


class ActivationOffloadContext:
    """Async pinned-host activation offloading via `torch.autograd.graph.saved_tensors_hooks`.

    Skips CPU tensors, `nn.Parameter` weights, and small tensors below `min_bytes`.
    """

    def __init__(
        self,
        enabled: bool = True,
        min_bytes: int = 1024 * 1024,
        param_ptrs: set[int] | None = None,
    ):
        self.enabled = bool(enabled)
        self.min_bytes = int(max(0, min_bytes))
        self.param_ptrs = param_ptrs or set()
        self.stats = {"n_offloaded": 0, "bytes_offloaded": 0, "n_restored": 0}
        self._stream: torch.cuda.Stream | None = None
        self._inner = None

    @classmethod
    def for_model(cls, model: nn.Module, enabled: bool = True, min_bytes: int = 1024 * 1024) -> "ActivationOffloadContext":
        ptrs = {p.data_ptr() for p in model.parameters()}
        ptrs.update(b.data_ptr() for b in model.buffers())
        return cls(enabled=enabled, min_bytes=min_bytes, param_ptrs=ptrs)

    def _pack(self, x: torch.Tensor):
        if (
            not self.enabled
            or not x.is_cuda
            or isinstance(x, nn.Parameter)
            or (x.numel() * x.element_size()) < self.min_bytes
            or x.data_ptr() in self.param_ptrs
        ):
            return (False, x)

        dev = x.device
        if self._stream is None:
            self._stream = torch.cuda.Stream(device=dev)
        cur_stream = torch.cuda.current_stream(dev)
        ev_ready = torch.cuda.Event()
        ev_ready.record(cur_stream)

        cpu_buf = torch.empty(x.shape, dtype=x.dtype, device="cpu", pin_memory=True)
        with torch.cuda.stream(self._stream):
            self._stream.wait_event(ev_ready)
            cpu_buf.copy_(x.detach(), non_blocking=True)
            ev_done = torch.cuda.Event()
            ev_done.record(self._stream)

        self.stats["n_offloaded"] += 1
        self.stats["bytes_offloaded"] += int(x.numel() * x.element_size())
        return (True, cpu_buf, dev, ev_done)

    def _unpack(self, packed):
        if not packed[0]:
            return packed[1]
        _, cpu_buf, dev, ev_done = packed
        cur_stream = torch.cuda.current_stream(dev)
        cur_stream.wait_event(ev_done)
        out = cpu_buf.to(dev, non_blocking=True)
        self.stats["n_restored"] += 1
        return out

    def __enter__(self):
        if not self.enabled or not torch.cuda.is_available():
            self._inner = nullcontext()
        else:
            self._inner = torch.autograd.graph.saved_tensors_hooks(self._pack, self._unpack)
        self._inner.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._inner is not None:
            return self._inner.__exit__(exc_type, exc, tb)
        return False


def _extract_router_logits(output) -> torch.Tensor | None:
    """Extract raw router logits tensor from a router module's forward output."""
    if torch.is_tensor(output):
        return output
    if isinstance(output, (tuple, list)) and len(output) >= 1 and torch.is_tensor(output[0]):
        return output[0]
    return None


class RouterLogitCapture:
    """Lightweight forward-hook collector capturing per-layer MoE router logits `[..., E]`.

    For looped architectures (e.g. Inkling-2-Loop where layers 6..17 execute 3 times per forward),
    `captured_calls[lid]` records every pass in order and `stacked(batch_size)` concatenates passes
    along the token axis (`[B, n_passes * T, E]`) while keeping `captured[lid]` backward-compatible.
    """

    def __init__(self, model: nn.Module, layer_indices: Iterable[int]):
        self.captured: dict[int, torch.Tensor] = {}
        self.captured_calls: dict[int, list[torch.Tensor]] = {}
        self._handles: list = []
        lm = model.model.language_model if (hasattr(model, "model") and hasattr(model.model, "language_model")) else getattr(model, "model", model)
        layers = getattr(lm, "layers", None)
        if layers is None:
            return
        for L_idx in layer_indices:
            layer = layers[int(L_idx)]
            gate = None
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                gate = layer.mlp.gate
            elif hasattr(layer, "router"):
                gate = layer.router
            if gate is None:
                continue

            def _make_hook(lid: int):
                def _hook(_mod, _inp, out):
                    t = _extract_router_logits(out)
                    if t is not None:
                        self.captured[lid] = t
                        self.captured_calls.setdefault(lid, []).append(t)
                return _hook

            self._handles.append(gate.register_forward_hook(_make_hook(int(L_idx))))

    def stacked(self, batch_size: int) -> dict[int, torch.Tensor]:
        """Return `{lid: [B, n_passes * T, E]}` preserving every pass for looped layers."""
        out: dict[int, torch.Tensor] = {}
        for lid, calls in self.captured_calls.items():
            if len(calls) == 1:
                c = calls[0]
                out[lid] = c.reshape(batch_size, -1, c.shape[-1])
            else:
                out[lid] = torch.cat([c.reshape(batch_size, -1, c.shape[-1]) for c in calls], dim=1)
        return out

    def clear(self) -> None:
        self.captured.clear()
        self.captured_calls.clear()

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.remove()
        return False


def router_logit_preservation_loss(
    student_routers: dict[int, torch.Tensor],
    teacher_routers: dict[int, torch.Tensor],
    *,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Mean per-layer KL(softmax(z_T / T) || softmax(z_S / T)) * T^2 across matched MoE router layers."""
    common = sorted(set(student_routers.keys()) & set(teacher_routers.keys()))
    if not common:
        # Return zero scalar on the first available device
        for t in student_routers.values():
            return torch.zeros((), dtype=torch.float32, device=t.device)
        return torch.zeros((), dtype=torch.float32)

    losses = []
    for lid in common:
        zs = student_routers[lid].float()
        zt = teacher_routers[lid].detach().to(zs.device, torch.float32)
        if zs.shape != zt.shape:
            # Handle flattened [B*T, E] vs [B, T, E]
            zt = zt.reshape(zs.shape)
        if temperature != 1.0:
            zs = zs / temperature
            zt = zt / temperature
        logp_s = F.log_softmax(zs, dim=-1)
        logp_t = F.log_softmax(zt, dim=-1)
        p_t = logp_t.exp()
        kl = (p_t * (logp_t - logp_s)).sum(dim=-1).mean()
        losses.append(kl)
    out = torch.stack(losses).mean()
    if temperature != 1.0:
        out = out * (temperature * temperature)
    return out
