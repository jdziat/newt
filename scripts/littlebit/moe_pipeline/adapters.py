"""Architecture adapters for the unified two-stage MoE LittleBit QAT pipeline.

Isolates the ~5 model-specific details (backbone loading, sparse layer list, dense/FP8 expert weight
loading, pre-MLP forward + post-MLP residual/mHC composition, and Stage 2 expert module attachment)
so Stage 1 (`stage1.py`) and Stage 2 (`stage2.py`) stay completely architecture-agnostic.

Built-in adapters:
  - `glm53`:     zai-org/GLM-5.3-Flash (mHC 4-stream exact target projection, KDA/DSA masks, FP8 streaming)
  - `qwen4`:     Qwen/Qwen4-35B-A3B (all-sparse layers, OS-mmapped CPU PLE table offload, standard SwiGLU)
  - `granite`:   GraniteMoE (all-sparse layers, standard residual MoE)
  - `synthetic`: Tiny 2-layer PyTorch MoE for fast $0 end-to-end tests
"""
from __future__ import annotations

import gc
import json
import shutil
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

_LB_DIR = str(Path(__file__).resolve().parents[1])
if _LB_DIR not in sys.path:
    sys.path.insert(0, _LB_DIR)

import fp8_dequant as f8  # noqa: E402
import gsq_rco as gr  # noqa: E402
import littlebit as lb  # noqa: E402
import qat_dist as qd  # noqa: E402
from moe_pipeline.common import (  # noqa: E402
    EPShardedDenseExperts,
    EPShardedFP8Experts,
)


@dataclass
class PreMLPState:
    """Outputs of running frozen attention + pre-MLP norm + router + shared expert on a hidden stream."""
    x_moe: torch.Tensor       # [N, T, H] bf16/f32 CPU input to routed experts
    topk_idx: torch.Tensor    # [N, T, K] int32 CPU expert indices
    topk_w: torch.Tensor      # [N, T, K] fp32 CPU routing weights
    aux: dict[str, Any]       # arch-specific residual/mHC tensors needed to compose X_next and compute target


class MoEModelAdapter:
    """Base interface implemented per MoE architecture."""

    name: str = "base"
    prefix_base: str = "model.language_model"
    swiglu_limit: float | None = None

    def load_non_expert_backbone(self, model_dir: str, *, cache_dir: str = "", log=print) -> nn.Module:
        raise NotImplementedError

    def language_model(self, model: nn.Module) -> nn.Module:
        return model.model.language_model if hasattr(model, "model") and hasattr(model.model, "language_model") else model.model

    def text_config(self, model: nn.Module):
        lm = self.language_model(model)
        return lm.config

    def sparse_layer_indices(self, model: nn.Module) -> list[int]:
        raise NotImplementedError

    def n_experts(self, model: nn.Module) -> int:
        tc = self.text_config(model)
        for attr in ("num_local_experts", "n_routed_experts", "num_experts"):
            if hasattr(tc, attr):
                return int(getattr(tc, attr))
        raise AttributeError("Cannot determine routed expert count from config")

    def expert_dims(self, model: nn.Module) -> tuple[int, int]:
        """Return (hidden_size, moe_intermediate_size)."""
        tc = self.text_config(model)
        return int(tc.hidden_size), int(tc.moe_intermediate_size)

    def ranks_for_bpw(self, model: nn.Module, bpw: float, residual: bool = True, align: int = 8) -> tuple[int, int]:
        H, I = self.expert_dims(model)
        r_gu = lb.rank_for_bpw(bpw, 2 * I, H, residual=residual, align=align)
        r_dn = lb.rank_for_bpw(bpw, H, I, residual=residual, align=align)
        return r_gu, r_dn

    def embed_and_leading_dense(
        self, model: nn.Module, ids_cal: torch.Tensor, start_layer: int, device: torch.device, log=print,
    ) -> tuple[torch.Tensor, Any]:
        """Run frozen embeddings + dense layers `0 .. start_layer-1`, returning `(X_cpu, extra_state)`."""
        raise NotImplementedError

    def load_layer_experts_dense(
        self, model_dir: str, hf_fp8_dir: str | None, layer_idx: int, e0: int, e1: int, device: torch.device,
        keep_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Load dense BF16/FP32 expert slices `(gu [n_loc, 2I, H], dn [n_loc, H, I])` on `device`.
        If `keep_indices` is provided (RCO expert pruning), selects kept experts first, then `[e0:e1]`."""
        raise NotImplementedError

    def build_teacher_experts_module(
        self, model_dir: str, hf_fp8_dir: str | None, layer_idx: int, e0: int, e1: int, device: torch.device,
        keep_indices: torch.Tensor | None = None,
    ) -> nn.Module:
        """Build an EP-sharded teacher expert module (BF16 or HBM-resident FP8) for Stage 2 cache-teacher."""
        gu, dn = self.load_layer_experts_dense(
            model_dir, hf_fp8_dir, layer_idx, e0, e1, device, keep_indices=keep_indices,
        )
        return EPShardedDenseExperts(gu, dn, e0, e1, swiglu_limit=self.swiglu_limit)

    @torch.no_grad()
    def apply_rco_mask(self, model: nn.Module, keep_by_layer: dict[int, torch.Tensor]) -> int:
        """Slice every sparse layer's router gate to the RCO-kept expert indices and update config expert count."""
        lm = self.language_model(model)
        tc = self.text_config(model)
        n_kept = int(next(iter(keep_by_layer.values())).numel())
        for L_idx, keep in keep_by_layer.items():
            layer = lm.layers[L_idx]
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "gate"):
                gr.slice_router_gate(layer.mlp.gate, keep, parent_mlp=layer.mlp)
            elif hasattr(layer, "router"):
                gr.slice_router_gate(layer.router, keep, parent_mlp=getattr(layer, "mlp", None))
            else:
                raise AttributeError(f"Layer {L_idx} has neither mlp.gate nor router for RCO mask slicing")
        for attr in ("n_routed_experts", "num_local_experts", "num_experts"):
            if hasattr(tc, attr):
                setattr(tc, attr, n_kept)
        return n_kept

    def run_pre_mlp(
        self, model: nn.Module, layer_idx: int, X_cpu: torch.Tensor, extra_state: Any,
        device: torch.device, batch_seqs: int = 4,
    ) -> tuple[PreMLPState, Any]:
        """Run frozen attention + norm + router + shared expert on `X_cpu`; returns `(PreMLPState, next_extra)`."""
        raise NotImplementedError

    def compose_layer_output(self, state: PreMLPState, y_routed_cpu: torch.Tensor) -> torch.Tensor:
        """Combine routed-expert output `y_routed_cpu [N, T, H]` with `state.aux` to yield `X_next_cpu`."""
        return (state.aux["base"] + y_routed_cpu.to(state.aux["base"].dtype))

    def compute_error_comp_target(
        self, t_state: PreMLPState, y_t_cpu: torch.Tensor, s_state: PreMLPState,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(y_opt [N, T, H], w_tok [N, T])` such that minimizing `w_tok * ||y_s - y_opt||^2`
        matches `X_student_next` to `X_teacher_next` (compensating upstream quantization drift)."""
        x_t_next = self.compose_layer_output(t_state, y_t_cpu)
        y_opt = (x_t_next.float() - s_state.aux["base"].float()).to(y_t_cpu.dtype)
        w_tok = torch.ones(y_t_cpu.shape[:2], dtype=torch.float32)
        return y_opt, w_tok

    def set_layer_experts(self, model: nn.Module, layer_idx: int, mod: nn.Module) -> None:
        self.language_model(model).layers[layer_idx].mlp.experts = mod

    def get_layer_experts(self, model: nn.Module, layer_idx: int) -> nn.Module:
        return self.language_model(model).layers[layer_idx].mlp.experts


# ------------------------------------------------------------------------------------------------
# GLM-5.3-Flash Adapter (mHC 4-stream + KDA/DSA + direct FP8 streaming)
# ------------------------------------------------------------------------------------------------

class GLM53Adapter(MoEModelAdapter):
    name = "glm53"
    prefix_base = "model.language_model"
    swiglu_limit = 10.0

    def load_non_expert_backbone(self, model_dir: str, *, cache_dir: str = "", log=print) -> nn.Module:
        from transformers import Glm5NextForConditionalGeneration
        from transformers.models.glm5_next import modeling_glm5_next as _glm5_mod

        fused = Path(model_dir)
        idx_path = fused / "model.safetensors.index.json"
        wm = json.loads(idx_path.read_text())["weight_map"]
        non_exp_wm = {k: v for k, v in wm.items() if v == "non_expert.safetensors"}
        if not non_exp_wm:
            non_exp_wm = {k: v for k, v in wm.items() if ".mlp.experts." not in k}

        orig_init = _glm5_mod.Glm5NextTextExperts.__init__

        def _stub_init(self_m, config):
            nn.Module.__init__(self_m)
            self_m.gate_up_proj = nn.Parameter(torch.empty(0))
            self_m.down_proj = nn.Parameter(torch.empty(0))

        tmp_dir = Path(tempfile.mkdtemp(prefix="glm5_nonexp_"))
        try:
            (tmp_dir / "config.json").symlink_to(fused / "config.json")
            for shard in sorted(set(non_exp_wm.values())):
                (tmp_dir / shard).symlink_to(fused / shard)
            (tmp_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": non_exp_wm})
            )
            t0 = time.perf_counter()
            _glm5_mod.Glm5NextTextExperts.__init__ = _stub_init
            try:
                model, info = Glm5NextForConditionalGeneration.from_pretrained(
                    str(tmp_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True, output_loading_info=True,
                )
            finally:
                _glm5_mod.Glm5NextTextExperts.__init__ = orig_init
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        qd.assert_no_missing_non_expert_keys(info.get("missing_keys", []), expert_marker=".mlp.experts.")
        if hasattr(model.model, "visual"):
            model.model.visual = None
        for layer in model.model.language_model.layers:
            if hasattr(layer.mlp, "experts"):
                layer.mlp.experts = None
        gc.collect()
        log(f"[glm53] Loaded non-expert backbone in {time.perf_counter()-t0:.1f}s (0 missing non-expert keys)")
        return model

    def sparse_layer_indices(self, model: nn.Module) -> list[int]:
        tc = self.text_config(model)
        return [i for i, t in enumerate(tc.mlp_layer_types) if t == "sparse"]

    def _build_masks(self, tc, T: int, device: torch.device):
        from transformers.models.glm5_next.modeling_glm5_next import create_compression_mask, create_recurrent_attention_mask
        dummy = torch.zeros((4, T, tc.hidden_size), dtype=torch.bfloat16, device=device)
        return {
            "indexed_attention": create_compression_mask(config=tc, inputs_embeds=dummy, attention_mask=None, cache=None),
            "linear_attention": create_recurrent_attention_mask(config=tc, inputs_embeds=dummy, attention_mask=None, cache=None),
        }

    @torch.no_grad()
    def embed_and_leading_dense(self, model, ids_cal, start_layer, device, log=print):
        lm = self.language_model(model)
        tc = lm.config
        N_cal, T = ids_cal.shape
        position_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
        lm.embed_tokens.to(device)
        chunks = []
        for s0 in range(0, N_cal, 8):
            emb = lm.embed_tokens(ids_cal[s0: s0 + 8].to(device))
            chunks.append(emb.unsqueeze(2).expand(-1, -1, tc.hc_mult, -1).contiguous().cpu())
        lm.embed_tokens.to("cpu")
        X = torch.cat(chunks, 0)
        masks = self._build_masks(tc, T, device)
        prev_topk = None
        for L_idx in range(0, start_layer):
            layer = lm.layers[L_idx].to(device)
            X_next, tk_list = [], []
            for s0 in range(0, N_cal, 4):
                s1 = min(N_cal, s0 + 4)
                hs = X[s0:s1].to(device)
                ptk = prev_topk[s0:s1].to(device) if prev_topk is not None else None
                mk = masks[tc.layer_types[L_idx]]
                if mk is not None and mk.shape[0] > (s1 - s0):
                    mk = mk[: (s1 - s0)]
                out_hs, tk_out = layer(
                    hs, attention_mask=mk, position_ids=position_ids.expand(s1 - s0, -1).to(device),
                    cache=None, use_cache=False, position_embeddings=None, prev_topk_indices=ptk,
                )
                X_next.append(out_hs.cpu())
                if tk_out is not None:
                    tk_list.append(tk_out.cpu())
            layer.to("cpu")
            X = torch.cat(X_next, 0)
            if tk_list:
                prev_topk = torch.cat(tk_list, 0)
        return X, {"masks": masks, "position_ids": position_ids, "prev_topk": prev_topk}

    def _load_fp8_slice(self, hf_fp8_dir: Path, L_idx: int, e0: int, e1: int,
                        keep_indices: torch.Tensor | None = None):
        wm = json.loads((hf_fp8_dir / "model.safetensors.index.json").read_text())["weight_map"]
        base = f"model.language_model.layers.{L_idx}.mlp.experts"
        exp_ids = keep_indices[e0:e1].tolist() if keep_indices is not None else list(range(e0, e1))
        need = set()
        for e in exp_ids:
            for kind in ("gate_proj", "up_proj", "down_proj"):
                need.add(wm[f"{base}.{e}.{kind}.weight"])
                need.add(wm[f"{base}.{e}.{kind}.weight_scale_inv"])
        handles = {s: safe_open(str(hf_fp8_dir / s), framework="pt", device="cpu") for s in sorted(need)}
        try:
            gu_w, gu_s, dn_w, dn_s = [], [], [], []
            for e in exp_ids:
                gw = handles[wm[f"{base}.{e}.gate_proj.weight"]].get_tensor(f"{base}.{e}.gate_proj.weight")
                gs = handles[wm[f"{base}.{e}.gate_proj.weight_scale_inv"]].get_tensor(f"{base}.{e}.gate_proj.weight_scale_inv")
                uw = handles[wm[f"{base}.{e}.up_proj.weight"]].get_tensor(f"{base}.{e}.up_proj.weight")
                us = handles[wm[f"{base}.{e}.up_proj.weight_scale_inv"]].get_tensor(f"{base}.{e}.up_proj.weight_scale_inv")
                dw = handles[wm[f"{base}.{e}.down_proj.weight"]].get_tensor(f"{base}.{e}.down_proj.weight")
                ds = handles[wm[f"{base}.{e}.down_proj.weight_scale_inv"]].get_tensor(f"{base}.{e}.down_proj.weight_scale_inv")
                gu_w.append(torch.cat([gw, uw], dim=0))
                gu_s.append(torch.cat([gs, us], dim=0))
                dn_w.append(dw)
                dn_s.append(ds)
            return (
                torch.stack(gu_w, 0).contiguous(), torch.stack(gu_s, 0).float().contiguous(),
                torch.stack(dn_w, 0).contiguous(), torch.stack(dn_s, 0).float().contiguous(),
            )
        finally:
            for h in handles.values():
                h.__exit__(None, None, None)

    def load_layer_experts_dense(self, model_dir, hf_fp8_dir, layer_idx, e0, e1, device, keep_indices=None):
        fused = Path(model_dir)
        exp_file = fused / "experts" / f"experts_L{layer_idx}.safetensors"
        gu_key = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
        dn_key = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
        if exp_file.exists():
            with safe_open(str(exp_file), framework="pt", device="cpu") as f:
                if keep_indices is not None:
                    loc_ids = keep_indices[e0:e1].tolist()
                    gu = torch.stack([f.get_slice(gu_key)[i] for i in loc_ids], 0).to(device, torch.bfloat16)
                    dn = torch.stack([f.get_slice(dn_key)[i] for i in loc_ids], 0).to(device, torch.bfloat16)
                    return gu.contiguous(), dn.contiguous()
                return (
                    f.get_slice(gu_key)[e0:e1].to(device, torch.bfloat16),
                    f.get_slice(dn_key)[e0:e1].to(device, torch.bfloat16),
                )
        src = Path(hf_fp8_dir) if hf_fp8_dir else fused
        gu_w, gu_s, dn_w, dn_s = self._load_fp8_slice(src, layer_idx, e0, e1, keep_indices=keep_indices)
        gu = torch.stack([f8.dequant_fp8(gu_w[i].to(device), gu_s[i].to(device)).to(torch.bfloat16) for i in range(e1 - e0)], 0)
        dn = torch.stack([f8.dequant_fp8(dn_w[i].to(device), dn_s[i].to(device)).to(torch.bfloat16) for i in range(e1 - e0)], 0)
        return gu.contiguous(), dn.contiguous()

    def build_teacher_experts_module(self, model_dir, hf_fp8_dir, layer_idx, e0, e1, device, keep_indices=None):
        fused = Path(model_dir)
        exp_file = fused / "experts" / f"experts_L{layer_idx}.safetensors"
        if exp_file.exists():
            gu, dn = self.load_layer_experts_dense(model_dir, hf_fp8_dir, layer_idx, e0, e1, device, keep_indices=keep_indices)
            return EPShardedDenseExperts(gu, dn, e0, e1, swiglu_limit=self.swiglu_limit)
        src = Path(hf_fp8_dir) if hf_fp8_dir else fused
        gu_w, gu_s, dn_w, dn_s = self._load_fp8_slice(src, layer_idx, e0, e1, keep_indices=keep_indices)
        return EPShardedFP8Experts(gu_w, gu_s, dn_w, dn_s, e0, e1, swiglu_limit=self.swiglu_limit)

    @torch.no_grad()
    def run_pre_mlp(self, model, layer_idx, X_cpu, extra_state, device, batch_seqs=4):
        lm = self.language_model(model)
        tc = lm.config
        layer = lm.layers[layer_idx]
        N, T, _M, _H = X_cpu.shape
        is_lin = (layer.block_type == "linear_attention")
        attn_mask = extra_state["masks"][tc.layer_types[layer_idx]]
        position_ids = extra_state["position_ids"]
        prev_topk = extra_state["prev_topk"]

        x_list, idx_list, w_list, post_list, base_list, topk_list = [], [], [], [], [], []
        for s0 in range(0, N, batch_seqs):
            s1 = min(N, s0 + batch_seqs)
            hs = X_cpu[s0:s1].to(device, non_blocking=True)
            dt = hs.dtype
            ptk = prev_topk[s0:s1].to(device, non_blocking=True) if prev_topk is not None else None
            pos = position_ids.expand(s1 - s0, -1).to(device)
            mk = attn_mask[: (s1 - s0)] if (attn_mask is not None and attn_mask.shape[0] >= s1 - s0) else attn_mask

            res = hs
            post_a, comb_a, h_a = layer.attn_hc(hs)
            h_a = layer.input_layernorm(h_a)
            tk_out = None
            if is_lin:
                h_a = layer.self_attn(hidden_states=h_a, cache=None, attention_mask=mk)
            else:
                h_a, _, tk_out = layer.self_attn(
                    hidden_states=h_a, attention_mask=mk, position_ids=pos,
                    cache=None, use_cache=False, position_embeddings=None, prev_topk_indices=ptk,
                )
            hs = post_a.to(dt).unsqueeze(-1) * h_a.unsqueeze(-2) + torch.matmul(comb_a.to(dt).transpose(-1, -2), res)

            res_f = hs
            post_f, comb_f, h_f = layer.ffn_hc(hs)
            x_m = layer.post_attention_layernorm(h_f)
            _, tk_w, tk_idx = layer.mlp.gate(x_m)
            tk_idx = tk_idx.view(s1 - s0, T, -1)
            tk_w = tk_w.view(s1 - s0, T, -1)
            sh_out = layer.mlp.shared_experts(x_m)
            base = post_f.to(dt).unsqueeze(-1) * sh_out.unsqueeze(-2) + torch.matmul(comb_f.to(dt).transpose(-1, -2), res_f)

            x_list.append(x_m.cpu())
            idx_list.append(tk_idx.to(torch.int32).cpu())
            w_list.append(tk_w.float().cpu())
            post_list.append(post_f.float().cpu())
            base_list.append(base.cpu())
            if tk_out is not None:
                topk_list.append(tk_out.cpu())

        state = PreMLPState(
            x_moe=torch.cat(x_list, 0),
            topk_idx=torch.cat(idx_list, 0),
            topk_w=torch.cat(w_list, 0),
            aux={"post_ffn": torch.cat(post_list, 0), "base": torch.cat(base_list, 0)},
        )
        next_extra = dict(extra_state)
        if topk_list:
            next_extra["prev_topk"] = torch.cat(topk_list, 0)
        return state, next_extra

    def compose_layer_output(self, state: PreMLPState, y_routed_cpu: torch.Tensor) -> torch.Tensor:
        post = state.aux["post_ffn"]
        base = state.aux["base"]
        return (post.to(base.dtype).unsqueeze(-1) * y_routed_cpu.to(base.dtype).unsqueeze(-2) + base)

    def compute_error_comp_target(self, t_state: PreMLPState, y_t_cpu: torch.Tensor, s_state: PreMLPState):
        # Algebraically exact mHC-projected target: minimizing ||post_s[..., None] * y_s + base_s - X_t_next||_F^2
        # over y_s gives y_opt = (sum_m post_s[m] * (X_t_next[m] - base_s[m])) / ||post_s||^2 with weight w_tok = ||post_s||^2.
        x_t_next = self.compose_layer_output(t_state, y_t_cpu).float()
        diff = x_t_next - s_state.aux["base"].float()
        ps = s_state.aux["post_ffn"].float()
        w_tok = ps.pow(2).sum(dim=-1).clamp_min(1e-8)
        y_opt = (ps.unsqueeze(-1) * diff).sum(dim=-2) / w_tok.unsqueeze(-1)
        return y_opt.to(y_t_cpu.dtype), w_tok


# ------------------------------------------------------------------------------------------------
# Qwen4-35B-A3B Adapter (all-sparse + OS-mmapped CPU PLE offload)
# ------------------------------------------------------------------------------------------------

class Qwen4Adapter(MoEModelAdapter):
    name = "qwen4"
    prefix_base = "model.language_model"
    swiglu_limit = None

    def load_non_expert_backbone(self, model_dir: str, *, cache_dir: str = "", log=print) -> nn.Module:
        from transformers import Qwen4MoeForConditionalGeneration
        from transformers.models.qwen4_moe import modeling_qwen4_moe as _q4_mod

        src = Path(model_dir)
        idx_path = src / "model.safetensors.index.json"
        wm = json.loads(idx_path.read_text())["weight_map"]
        non_exp_wm = {k: v for k, v in wm.items() if ".mlp.experts." not in k}

        orig_init = _q4_mod.Qwen4MoeTextExperts.__init__

        def _stub_init(self_m, config):
            nn.Module.__init__(self_m)
            self_m.gate_up_proj = nn.Parameter(torch.empty(0))
            self_m.down_proj = nn.Parameter(torch.empty(0))

        tmp_dir = Path(tempfile.mkdtemp(prefix="qwen4_nonexp_"))
        try:
            (tmp_dir / "config.json").symlink_to(src / "config.json")
            for shard in sorted(set(non_exp_wm.values())):
                (tmp_dir / shard).symlink_to(src / shard)
            (tmp_dir / "model.safetensors.index.json").write_text(
                json.dumps({"metadata": {}, "weight_map": non_exp_wm})
            )
            _q4_mod.Qwen4MoeTextExperts.__init__ = _stub_init
            try:
                model, info = Qwen4MoeForConditionalGeneration.from_pretrained(
                    str(tmp_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True, output_loading_info=True,
                )
            finally:
                _q4_mod.Qwen4MoeTextExperts.__init__ = orig_init
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

        qd.assert_no_missing_non_expert_keys(info.get("missing_keys", []), expert_marker=".mlp.experts.")
        # Offload frozen 41 GB n-gram PLE table to OS-mmapped CPU RAM (0.00 GB VRAM)
        if cache_dir:
            tables = qd.prepare_cpu_mmap_tables(
                model,
                lambda n, m: isinstance(m, nn.Embedding) and "ngram_embedding" in n,
                cache_dir,
                log=log,
            )
            for name, tbl in tables.items():
                parent, _, child = name.rpartition(".")
                setattr(model.get_submodule(parent), child, qd.CpuMmapEmbedding(tbl))
        for layer in model.model.language_model.layers:
            layer.mlp.experts = None
        gc.collect()
        return model

    def sparse_layer_indices(self, model: nn.Module) -> list[int]:
        return list(range(int(self.text_config(model).num_hidden_layers)))

    def load_layer_experts_dense(self, model_dir, hf_fp8_dir, layer_idx, e0, e1, device, keep_indices=None):
        src = Path(model_dir)
        wm = json.loads((src / "model.safetensors.index.json").read_text())["weight_map"]
        kg = f"model.language_model.layers.{layer_idx}.mlp.experts.gate_up_proj"
        kd = f"model.language_model.layers.{layer_idx}.mlp.experts.down_proj"
        with safe_open(str(src / wm[kg]), framework="pt", device="cpu") as f:
            if keep_indices is not None:
                gu = torch.stack([f.get_slice(kg)[i] for i in keep_indices[e0:e1].tolist()], 0).to(device, torch.bfloat16)
            else:
                gu = f.get_slice(kg)[e0:e1].to(device, torch.bfloat16)
        with safe_open(str(src / wm[kd]), framework="pt", device="cpu") as f:
            if keep_indices is not None:
                dn = torch.stack([f.get_slice(kd)[i] for i in keep_indices[e0:e1].tolist()], 0).to(device, torch.bfloat16)
            else:
                dn = f.get_slice(kd)[e0:e1].to(device, torch.bfloat16)
        return gu.contiguous(), dn.contiguous()

    @torch.no_grad()
    def embed_and_leading_dense(self, model, ids_cal, start_layer, device, log=print):
        lm = self.language_model(model)
        N_cal, T = ids_cal.shape
        position_ids = torch.arange(T, dtype=torch.long).unsqueeze(0)
        lm.embed_tokens.to(device)
        chunks = [lm.embed_tokens(ids_cal[s0: s0 + 8].to(device)).cpu() for s0 in range(0, N_cal, 8)]
        lm.embed_tokens.to("cpu")
        return torch.cat(chunks, 0), {"position_ids": position_ids}

    @torch.no_grad()
    def run_pre_mlp(self, model, layer_idx, X_cpu, extra_state, device, batch_seqs=4):
        lm = self.language_model(model)
        layer = lm.layers[layer_idx]
        N, T, _H = X_cpu.shape
        pos_base = extra_state["position_ids"]
        x_list, idx_list, w_list, base_list = [], [], [], []
        for s0 in range(0, N, batch_seqs):
            s1 = min(N, s0 + batch_seqs)
            hs = X_cpu[s0:s1].to(device, non_blocking=True)
            pos = pos_base.expand(s1 - s0, -1).to(device)
            res = hs
            h_norm = layer.input_layernorm(hs)
            attn_out = layer.self_attn(hidden_states=h_norm, position_ids=pos)
            if isinstance(attn_out, tuple):
                attn_out = attn_out[0]
            hs = res + attn_out
            res_f = hs
            x_m = layer.post_attention_layernorm(hs)
            gate_out = layer.mlp.gate(x_m)
            if isinstance(gate_out, tuple) and len(gate_out) == 3:
                _, tk_w, tk_idx = gate_out
            else:
                logits = gate_out
                probs = F.softmax(logits.float(), dim=-1)
                tk_w, tk_idx = torch.topk(probs, k=int(lm.config.num_experts_per_tok), dim=-1)
                tk_w = tk_w / tk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            tk_idx = tk_idx.view(s1 - s0, T, -1)
            tk_w = tk_w.view(s1 - s0, T, -1)
            sh = layer.mlp.shared_experts(x_m) if hasattr(layer.mlp, "shared_experts") and layer.mlp.shared_experts is not None else 0
            base = res_f + sh
            x_list.append(x_m.cpu())
            idx_list.append(tk_idx.to(torch.int32).cpu())
            w_list.append(tk_w.float().cpu())
            base_list.append(base.cpu())
        return PreMLPState(
            x_moe=torch.cat(x_list, 0),
            topk_idx=torch.cat(idx_list, 0),
            topk_w=torch.cat(w_list, 0),
            aux={"base": torch.cat(base_list, 0)},
        ), extra_state


# ------------------------------------------------------------------------------------------------
# Synthetic 2-Layer MoE Adapter (for fast $0 end-to-end integration tests)
# ------------------------------------------------------------------------------------------------

class _SyntheticMoELayer(nn.Module):
    def __init__(self, hidden: int, inter: int, n_experts: int, top_k: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden)
        self.attn_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = nn.LayerNorm(hidden)
        self.router = nn.Linear(hidden, n_experts, bias=False)
        self.top_k = top_k
        self.mlp = nn.Module()
        self.mlp.experts = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_proj(self.norm1(x))
        xm = self.norm2(x)
        probs = F.softmax(self.router(xm).float(), dim=-1)
        tk_w, tk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        tk_w = tk_w / tk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        y = self.mlp.experts(xm, tk_idx, tk_w)
        return x + y


class _SyntheticMoEModel(nn.Module):
    def __init__(self, vocab: int = 128, hidden: int = 64, inter: int = 32, n_layers: int = 2, n_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.config = type("Cfg", (), dict(
            vocab_size=vocab, hidden_size=hidden, moe_intermediate_size=inter,
            num_hidden_layers=n_layers, num_local_experts=n_experts, num_experts_per_tok=top_k,
        ))()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.config = self.config
        self.model.language_model.embed_tokens = nn.Embedding(vocab, hidden)
        self.model.language_model.layers = nn.ModuleList([
            _SyntheticMoELayer(hidden, inter, n_experts, top_k) for _ in range(n_layers)
        ])
        self.model.language_model.norm = nn.LayerNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False):
        x = self.model.language_model.embed_tokens(input_ids)
        for layer in self.model.language_model.layers:
            x = layer(x)
        logits = self.lm_head(self.model.language_model.norm(x))
        return type("Out", (), {"logits": logits})()


class SyntheticMoEAdapter(MoEModelAdapter):
    """Self-contained tiny MoE adapter backed by a directory with `backbone.pt` + `experts_L{i}.pt`."""

    name = "synthetic"
    prefix_base = "model.language_model"
    swiglu_limit = None

    @staticmethod
    def create_fixture(out_dir: str | Path, *, seed: int = 0, vocab: int = 128, hidden: int = 64,
                       inter: int = 32, n_layers: int = 2, n_experts: int = 4, top_k: int = 2) -> Path:
        torch.manual_seed(seed)
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        model = _SyntheticMoEModel(vocab=vocab, hidden=hidden, inter=inter, n_layers=n_layers, n_experts=n_experts, top_k=top_k)
        meta = dict(vocab=vocab, hidden=hidden, inter=inter, n_layers=n_layers, n_experts=n_experts, top_k=top_k)
        torch.save({"meta": meta, "state_dict": model.state_dict()}, d / "backbone.pt")
        for L_idx in range(n_layers):
            gu = torch.randn(n_experts, 2 * inter, hidden, dtype=torch.float32) * 0.2
            dn = torch.randn(n_experts, hidden, inter, dtype=torch.float32) * 0.2
            torch.save({"gate_up": gu, "down": dn}, d / f"experts_L{L_idx}.pt")
        return d

    def load_non_expert_backbone(self, model_dir: str, *, cache_dir: str = "", log=print) -> nn.Module:
        ck = torch.load(Path(model_dir) / "backbone.pt", map_location="cpu", weights_only=True)
        model = _SyntheticMoEModel(**ck["meta"])
        model.load_state_dict(ck["state_dict"], strict=True)
        return model

    def sparse_layer_indices(self, model: nn.Module) -> list[int]:
        return list(range(int(self.text_config(model).num_hidden_layers)))

    def load_layer_experts_dense(self, model_dir, hf_fp8_dir, layer_idx, e0, e1, device, keep_indices=None):
        d = torch.load(Path(model_dir) / f"experts_L{layer_idx}.pt", map_location="cpu", weights_only=True)
        if keep_indices is not None:
            idx = keep_indices[e0:e1].to(torch.long)
            return d["gate_up"].index_select(0, idx).to(device), d["down"].index_select(0, idx).to(device)
        return d["gate_up"][e0:e1].to(device), d["down"][e0:e1].to(device)

    @torch.no_grad()
    def embed_and_leading_dense(self, model, ids_cal, start_layer, device, log=print):
        lm = self.language_model(model)
        lm.embed_tokens.to(device)
        x = lm.embed_tokens(ids_cal.to(device)).cpu()
        lm.embed_tokens.to("cpu")
        return x, {}

    @torch.no_grad()
    def run_pre_mlp(self, model, layer_idx, X_cpu, extra_state, device, batch_seqs=4):
        layer = self.language_model(model).layers[layer_idx]
        x = X_cpu.to(device)
        x = x + layer.attn_proj(layer.norm1(x))
        xm = layer.norm2(x)
        probs = F.softmax(layer.router(xm).float(), dim=-1)
        tk_w, tk_idx = torch.topk(probs, k=layer.top_k, dim=-1)
        tk_w = tk_w / tk_w.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        return PreMLPState(
            x_moe=xm.cpu(),
            topk_idx=tk_idx.to(torch.int32).cpu(),
            topk_w=tk_w.float().cpu(),
            aux={"base": x.cpu()},
        ), extra_state


ADAPTERS: dict[str, type[MoEModelAdapter]] = {
    "glm53": GLM53Adapter,
    "qwen4": Qwen4Adapter,
    "synthetic": SyntheticMoEAdapter,
}


def get_adapter(name: str) -> MoEModelAdapter:
    if name not in ADAPTERS:
        raise ValueError(f"unknown MoE adapter {name!r}; choose from {sorted(ADAPTERS)}")
    return ADAPTERS[name]()
