#!/usr/bin/env python3
"""Krea-2-Turbo DiT reference dumps for the llama parity harness.

Runs the diffusers `Krea2Transformer2DModel` (the ground truth) on the synthetic
inputs written by `tests/krea2-parity-gen.py` and dumps the velocity plus every
block-internal intermediate the llama side tags with `dit_krea2_tag()`.

    python3 tests/krea2-parity-gen.py /tmp/k2parity
    KREA2_REF_SRC=/path/to/transformer_krea2.py \
      KREA2_CKPT=~/models/krea2-turbo/diffusers/transformer \
      NBLOCKS=28 TVAL=0.5 python3 tests/krea2-parity-ref.py /tmp/k2parity
    LLAMA_KREA2_GGUF=~/models/krea2-turbo/krea2-turbo-bf16.gguf \
      LLAMA_KREA2_PARITY_DIR=/tmp/k2parity LLAMA_DIT_FORCE_CPU=1 \
      build/bin/test-dit

`NBLOCKS` truncates the transformer stack; pass the same value to llama as
`LLAMA_MAX_BLOCKS` to bisect the divergence block by block. Everything runs
in float32 on the CPU so the oracle carries no precision confound.

The checkpoint uses the ORIGINAL Krea parameter names (`first`, `tmlp`, `tproj`,
`txtmlp`, `blocks.N.mod.lin`, `last.*`), which is also the GGUF tensor-name
contract; `mapname()` below is the checkpoint -> diffusers-module translation.
`Krea2RMSNorm` applies `weight + 1`, so the checkpoint's zero-centered `.scale`
values load verbatim (the GGUF stores them pre-baked as `1 + w` instead).

Provenance of `KREA2_REF_SRC` (default `/tmp/transformer_krea2.py`): it is the
`transformer_krea2.py` module -- i.e. `diffusers/src/diffusers/models/
transformers/transformer_krea2.py` -- taken from the
`CalamitousFelicitousness/Krea-2-Turbo-Diffusers` Hugging Face mirror, whose
diffusers pin is 0.36.0. The file carries no version/commit line of its own;
its only header is the Apache-2.0 notice "Copyright 2026 Krea AI and The
HuggingFace Team". It is deliberately NOT vendored into this repo: it is a
third-party oracle used only by this gated harness, and `_load_reference_module()`
below already shims the two helpers (`apply_lora_scale`,
`maybe_adjust_dtype_for_device`) that exist only on diffusers main and not on
the 0.36 pin. Point `KREA2_REF_SRC` at your own copy if `/tmp` has been cleared.
"""
import json, os, re, sys, collections
import numpy as np, torch
from safetensors import safe_open

import importlib.util, types

def _load_reference_module():
    """Import the diffusers Krea2 transformer source, shimming the two helpers
    that only exist on diffusers main (this repo pins 0.36)."""
    path = os.environ.get("KREA2_REF_SRC", "/tmp/transformer_krea2.py")
    src = open(path).read()
    src = src.replace("from ...configuration_utils import", "from diffusers.configuration_utils import")
    src = src.replace("from ...loaders import", "from diffusers.loaders import")
    src = src.replace("from ...utils import apply_lora_scale, logging",
                      "from diffusers.utils import logging\n"
                      "def apply_lora_scale(*a, **k):\n"
                      "    def deco(fn):\n"
                      "        return fn\n"
                      "    return deco")
    src = src.replace("from ...utils.torch_utils import maybe_adjust_dtype_for_device",
                      "def maybe_adjust_dtype_for_device(dtype, device):\n    return dtype")
    src = src.replace("from ..attention import", "from diffusers.models.attention import")
    src = src.replace("from ..attention_dispatch import", "from diffusers.models.attention_dispatch import")
    src = src.replace("from ..embeddings import", "from diffusers.models.embeddings import")
    src = src.replace("from ..modeling_outputs import", "from diffusers.models.modeling_outputs import")
    src = src.replace("from ..modeling_utils import", "from diffusers.models.modeling_utils import")
    mod = types.ModuleType("krea2_ref")
    exec(compile(src, path, "exec"), mod.__dict__)
    return mod

_K = _load_reference_module()
Krea2Transformer2DModel = _K.Krea2Transformer2DModel

CKPT = os.path.expanduser(os.environ.get("KREA2_CKPT", "~/models/krea2-turbo/diffusers/transformer"))
DATA = sys.argv[1]
NBLOCKS = int(os.environ.get("NBLOCKS", "28"))
TVAL = float(os.environ.get("TVAL", "0.5"))
OUTDIR = os.environ.get("REFOUT", DATA)

def mapname(k):
    def blk(rest, pre):
        rest = rest.replace("prenorm.scale", "norm1.weight")
        rest = rest.replace("postnorm.scale", "norm2.weight")
        rest = rest.replace("attn.qknorm.qnorm.scale", "attn.norm_q.weight")
        rest = rest.replace("attn.qknorm.knorm.scale", "attn.norm_k.weight")
        rest = rest.replace("attn.wq.", "attn.to_q.")
        rest = rest.replace("attn.wk.", "attn.to_k.")
        rest = rest.replace("attn.wv.", "attn.to_v.")
        rest = rest.replace("attn.wo.", "attn.to_out.0.")
        rest = rest.replace("attn.gate.", "attn.to_gate.")
        rest = rest.replace("mlp.gate.", "ff.gate.")
        rest = rest.replace("mlp.up.", "ff.up.")
        rest = rest.replace("mlp.down.", "ff.down.")
        rest = rest.replace("mod.lin", "scale_shift_table")
        return pre + rest
    m = re.match(r"^blocks\.(\d+)\.(.*)$", k)
    if m: return blk(m.group(2), f"transformer_blocks.{m.group(1)}.")
    m = re.match(r"^txtfusion\.(layerwise_blocks|refiner_blocks)\.(\d+)\.(.*)$", k)
    if m: return blk(m.group(3), f"text_fusion.{m.group(1)}.{m.group(2)}.")
    if k == "txtfusion.projector.weight": return "text_fusion.projector.weight"
    if k.startswith("first."): return k.replace("first.", "img_in.")
    if k.startswith("tmlp.0."): return k.replace("tmlp.0.", "time_embed.linear_1.")
    if k.startswith("tmlp.2."): return k.replace("tmlp.2.", "time_embed.linear_2.")
    if k.startswith("tproj.1."): return k.replace("tproj.1.", "time_mod_proj.")
    if k == "txtmlp.0.scale": return "txt_in.norm.weight"
    if k.startswith("txtmlp.1."): return k.replace("txtmlp.1.", "txt_in.linear_1.")
    if k.startswith("txtmlp.3."): return k.replace("txtmlp.3.", "txt_in.linear_2.")
    if k == "last.norm.scale": return "final_layer.norm.weight"
    if k == "last.modulation.lin": return "final_layer.scale_shift_table"
    if k.startswith("last.linear."): return k.replace("last.linear.", "final_layer.linear.")
    return None  # last.down / last.up: dead

wm = json.load(open(os.path.join(CKPT, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
files = collections.defaultdict(list)
for k, v in wm.items(): files[v].append(k)
sd = {}
for f in sorted(files):
    with safe_open(os.path.join(CKPT, f), "pt") as sf:
        for k in files[f]:
            n = mapname(k)
            if n is None: continue
            t = sf.get_tensor(k).float()
            if n.endswith("scale_shift_table") and t.ndim == 1:
                t = t.reshape(6, -1)
            sd[n] = t
print("mapped", len(sd), "tensors", flush=True)

with torch.device("meta"):
    model = Krea2Transformer2DModel(
        in_channels=64, num_layers=28, attention_head_dim=128, num_attention_heads=48,
        num_key_value_heads=12, intermediate_size=16384, timestep_embed_dim=256,
        text_hidden_dim=2560, num_text_layers=12, text_num_attention_heads=20,
        text_num_key_value_heads=20, text_intermediate_size=6912,
        num_layerwise_text_blocks=2, num_refiner_text_blocks=2,
        axes_dims_rope=(32, 48, 48), rope_theta=1000.0, norm_eps=1e-5)
missing, unexpected = model.load_state_dict(sd, assign=True, strict=False)
print("missing:", missing, "unexpected:", unexpected, flush=True)
assert not missing and not unexpected
model.eval()

meta = dict(l.split() for l in open(os.path.join(DATA, "meta.txt")))
LAT, CH, TXT, TAPS, RDIM = (int(meta[x]) for x in ("lat", "ch", "txt", "taps", "rdim"))
P = 2
latent = torch.from_numpy(np.fromfile(os.path.join(DATA, "latent.bin"), dtype=np.float32)).reshape(1, CH, LAT, LAT)
taps = torch.from_numpy(np.fromfile(os.path.join(DATA, "taps.bin"), dtype=np.float32)).reshape(1, TXT, TAPS, RDIM)

def pack(l):
    b, c, h, w = l.shape
    l = l.view(b, c, h // P, P, w // P, P).permute(0, 2, 4, 1, 3, 5)
    return l.reshape(b, (h // P) * (w // P), c * P * P)

hs = pack(latent)
gh, gw = LAT // P, LAT // P
text_ids = torch.zeros(TXT, 3)
image_ids = torch.zeros(gh, gw, 3)
image_ids[..., 1] = torch.arange(gh)[:, None]
image_ids[..., 2] = torch.arange(gw)[None, :]
pos = torch.cat([text_ids, image_ids.reshape(gh * gw, 3)], dim=0)

model.transformer_blocks = model.transformer_blocks[:NBLOCKS]

dumps = {}
# --- block-internal capture (mirrors the llama k2dbg_ tags) -------------

def _proc_call(self, attn, hidden_states, attention_mask=None, image_rotary_emb=None):
    tag = getattr(attn, "_dbg", None)
    query = attn.to_q(hidden_states).unflatten(-1, (attn.num_heads, attn.head_dim))
    key = attn.to_k(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    value = attn.to_v(hidden_states).unflatten(-1, (attn.num_kv_heads, attn.head_dim))
    gate = attn.to_gate(hidden_states)
    query = attn.norm_q(query); key = attn.norm_k(key)
    if tag is not None:
        dumps[f"{tag}_q_prerope"] = query.flatten(2, 3).detach()
        dumps[f"{tag}_k_prerope"] = key.flatten(2, 3).detach()
    if image_rotary_emb is not None:
        query = _K.apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
        key = _K.apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)
    if tag is not None:
        dumps[f"{tag}_q"] = query.flatten(2, 3).detach()
        dumps[f"{tag}_k"] = key.flatten(2, 3).detach()
    g = attn.num_heads // attn.num_kv_heads
    if g > 1:
        key = key.repeat_interleave(g, dim=2); value = value.repeat_interleave(g, dim=2)
    hs = _K.dispatch_attention_fn(query, key, value, attn_mask=attention_mask)
    hs = hs.flatten(2, 3)
    if tag is not None: dumps[f"{tag}_sdpa"] = hs.detach()
    hs = hs * torch.sigmoid(gate)
    if tag is not None: dumps[f"{tag}_gated"] = hs.detach()
    out = attn.to_out[0](hs)
    if tag is not None: dumps[f"{tag}_attn_out"] = out.detach()
    return out
_K.Krea2AttnProcessor.__call__ = _proc_call

def _blk_forward(self, hidden_states, temb, image_rotary_emb, attention_mask=None):
    tag = getattr(self, "_dbg", None)
    modulation = temb.unflatten(-1, (6, -1)) + self.scale_shift_table
    prescale, preshift, pregate, postscale, postshift, postgate = modulation.unbind(-2)
    ai = (1.0 + prescale) * self.norm1(hidden_states) + preshift
    if tag is not None: dumps[f"{tag}_attn_input"] = ai.detach()
    attn_out = self.attn(ai, attention_mask=attention_mask, image_rotary_emb=image_rotary_emb)
    hidden_states = hidden_states + pregate * attn_out
    if tag is not None: dumps[f"{tag}_after_attn"] = hidden_states.detach()
    fi = (1.0 + postscale) * self.norm2(hidden_states) + postshift
    if tag is not None: dumps[f"{tag}_ff_input"] = fi.detach()
    ff_out = self.ff(fi)
    if tag is not None: dumps[f"{tag}_ff_out"] = ff_out.detach()
    hidden_states = hidden_states + postgate * ff_out
    if tag is not None: dumps[f"{tag}_out"] = hidden_states.detach()
    return hidden_states
_K.Krea2TransformerBlock.forward = _blk_forward

def hook(name):
    def f(mod, inp, out):
        o = out[0] if isinstance(out, tuple) else out
        dumps[name] = o.detach().float()
    return f
model.text_fusion.register_forward_hook(hook("fused_text"))
model.txt_in.register_forward_hook(hook("txt_in"))
model.img_in.register_forward_hook(hook("img_in"))
model.time_embed.register_forward_hook(hook("t_emb"))
model.time_mod_proj.register_forward_hook(hook("t_mod"))
for i, b in enumerate(model.transformer_blocks):
    if i < 2:
        b._dbg = f"k2dbg_b{i}"; b.attn._dbg = f"k2dbg_b{i}"
    b.register_forward_hook(hook(f"block_{i}"))
    b.attn.register_forward_hook(hook(f"block_{i}_attn"))
    b.ff.register_forward_hook(hook(f"block_{i}_ff"))

with torch.no_grad():
    out = model(hidden_states=hs, encoder_hidden_states=taps,
                timestep=torch.tensor([TVAL]), position_ids=pos, return_dict=False)[0]

def unpack(x):
    b, n, c = x.shape
    x = x.view(b, gh, gw, c // (P * P), P, P).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(b, c // (P * P), LAT, LAT)

vel = unpack(out)
os.makedirs(OUTDIR, exist_ok=True)
tag = f"n{NBLOCKS}_t{TVAL}"
vel.numpy().astype(np.float32).tofile(os.path.join(OUTDIR, f"ref_vel_{tag}.bin"))
for k, v in dumps.items():
    v.numpy().astype(np.float32).tofile(os.path.join(OUTDIR, f"ref_{k}_{tag}.bin"))
def st(n, t):
    t = t.float()
    print(f"  {n:22s} shape={list(t.shape)} min={t.min():+.5f} max={t.max():+.5f} mean={t.mean():+.6f} std={t.std():.6f}", flush=True)
st("velocity(unpacked)", vel)
for k in ["t_emb", "t_mod", "fused_text", "txt_in", "img_in"] + [f"block_{i}" for i in range(min(NBLOCKS, 3))] + ([f"block_{NBLOCKS-1}"] if NBLOCKS > 3 else []):
    if k in dumps: st(k, dumps[k])
