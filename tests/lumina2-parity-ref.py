#!/usr/bin/env python3
"""Lumina-Image 2.0 DiT reference dumps for the llama parity harness.

Runs the diffusers `Lumina2Transformer2DModel` (the ground truth) in float32 on
the synthetic inputs written by `tests/lumina2-parity-gen.py` and dumps the
velocity plus the stage boundaries the llama side tags with
`dit_lumina2_tag()`, so a divergence localises to a stage instead of to "the
model".

    python3 tests/lumina2-parity-gen.py /tmp/l2parity
    LUMINA2_CKPT=~/models/lumina2/Lumina-Image-2.0/transformer \
      NBLOCKS=26 TVAL=0.5 python3 tests/lumina2-parity-ref.py /tmp/l2parity
    LLAMA_LUMINA2_GGUF=~/models/lumina2/lumina2-f16.gguf \
      LLAMA_LUMINA2_PARITY_DIR=/tmp/l2parity \
      LLAMA_LUMINA2_DUMP=/tmp/l2parity LLAMA_DIT_FORCE_CPU=1 \
      build/bin/test-dit

`NBLOCKS` truncates the main joint stack; pass the same value to llama as
`LLAMA_MAX_BLOCKS` to bisect block by block. The tag on every file is
`n<NBLOCKS>_t<TVAL>` so the two sides cannot silently compare different
configurations.

Two llama conventions are encoded here on purpose, so that this harness
measures the DiT GRAPH and not the sampler wrapper around it:

  * TVAL is the value handed to `llama_dit_forward`, and llama's
    Lumina2 path embeds `t * 1000`. `SAL_T_SCALE` below MIRRORS TWO SPECIFIC
    LINES OF src/llama-dit.cpp AND MUST MOVE WITH THEM:
      - :7765 puts LLAMA_DIT_LUMINA2 in the `is_flow_match_sigma` list, so
        :7772 `float t_scale = is_flow_match_sigma ? 1000.0f : 1.0f;` gives 1000;
      - :9915 `if (is_z_image_fwd)` applies the `1 - sigma` inversion to Z-Image
        ONLY, so Lumina2 currently gets no inversion at all.
    The ledgered sampler follow-up changes both (t_scale -> 1.0f for LUMINA2,
    inversion extended to is_lumina2_fwd). When it lands, llama will embed
    `1 - TVAL` while this oracle still embeds `TVAL * 1000` and the parity test
    will go red for a reason that has nothing to do with the graph. Fix it here
    in the same change: set SAL_T_SCALE = 1.0 and feed the reference
    `1.0 - TVAL`. The
    reference `Lumina2CombinedTimestepCaptionEmbedding` embeds its `timestep`
    argument unscaled, so the reference is fed `TVAL * SAL_T_SCALE` to make the
    two timestep embeddings identical. NOTE: the diffusers pipeline feeds the
    transformer `1 - t/1000` in [0, 1], i.e. llama's `t_scale=1000` and its
    missing `1 - sigma` inversion are a SEPARATE, real defect in the Lumina2
    sampler path; this harness deliberately does not conflate it with the graph.
  * llama folds the pipeline's `noise_pred = -noise_pred` into the graph
    (`ggml_neg` at the end of the Lumina2 build path), so the reference velocity
    is negated here before it is written.

Proportional attention: the reference calls the attention processor without
`base_sequence_length`, so its softmax scale is always `1/sqrt(head_dim)`.
llama applies `sqrt(log(seq)/log(256))` once the joint sequence exceeds 256
tokens. The parity grid is deliberately smaller than that (6 + 64 = 70 tokens)
so the two agree; a large-grid parity run would need that divergence resolved
first.
"""
import glob, json, os, sys
import numpy as np, torch
from safetensors import safe_open
from diffusers.models.transformers.transformer_lumina2 import Lumina2Transformer2DModel

CKPT = os.path.expanduser(os.environ.get(
    "LUMINA2_CKPT", "~/models/lumina2/Lumina-Image-2.0/transformer"))
DATA = sys.argv[1]
NBLOCKS = int(os.environ.get("NBLOCKS", "26"))
TVAL = float(os.environ.get("TVAL", "0.5"))
OUTDIR = os.environ.get("REFOUT", DATA)
SAL_T_SCALE = 1000.0  # llama's Lumina2 t_scale, src/llama-dit.cpp:7765+7772.
                      # Lockstep with that line AND with the missing 1-sigma inversion
                      # at :9915 -- see the module docstring before changing either.

# The upstream Lumina-Image-2.0 transformer directory ships two safetensors
# shards WITHOUT the index json diffusers' from_pretrained requires, so the
# state dict is assembled by hand from config.json + every shard.
cfg = json.load(open(os.path.join(CKPT, "config.json")))
cfg = {k: v for k, v in cfg.items() if not k.startswith("_")}
with torch.device("meta"):
    model = Lumina2Transformer2DModel(**cfg)
sd = {}
shards = sorted(glob.glob(os.path.join(CKPT, "*.safetensors")))
assert shards, f"no safetensors in {CKPT}"
for f in shards:
    with safe_open(f, "pt") as sf:
        for k in sf.keys():
            sd[k] = sf.get_tensor(k).float()
missing, unexpected = model.load_state_dict(sd, assign=True, strict=False)
print("missing:", missing, "unexpected:", unexpected, flush=True)
assert not missing and not unexpected
# freqs_cis is a plain python list built in __init__ -- under the meta device it
# holds meta tensors, so recompute it now that we are back on CPU.
_rp = model.rope_embedder
_rp.freqs_cis = _rp._precompute_freqs_cis(_rp.axes_dim, _rp.axes_lens, _rp.theta)
model.eval()
print("loaded", CKPT, "layers:", len(model.layers), flush=True)

meta = dict(l.split() for l in open(os.path.join(DATA, "meta.txt")))
LAT, CH, TXT, CAPDIM = (int(meta[x]) for x in ("lat", "ch", "txt", "capdim"))
P = model.config.patch_size
GH, GW = LAT // P, LAT // P

latent = torch.from_numpy(
    np.fromfile(os.path.join(DATA, "latent.bin"), dtype=np.float32)).reshape(1, CH, LAT, LAT)
text = torch.from_numpy(
    np.fromfile(os.path.join(DATA, "text.bin"), dtype=np.float32)).reshape(1, TXT, CAPDIM)
mask = torch.ones(1, TXT, dtype=torch.bool)

model.layers = model.layers[:NBLOCKS]

dumps = {}

def hook(name, idx=None):
    def f(mod, inp, out):
        o = out[idx] if idx is not None else (out[0] if isinstance(out, tuple) else out)
        dumps[name] = o.detach().float()
    return f

model.time_caption_embed.register_forward_hook(hook("t_emb", idx=0))
model.time_caption_embed.register_forward_hook(hook("cap_embed", idx=1))
model.x_embedder.register_forward_hook(hook("x_embed"))
model.context_refiner[-1].register_forward_hook(hook("ctx_refined"))
model.noise_refiner[-1].register_forward_hook(hook("noise_refined"))
if len(model.layers) > 0:
    model.layers[0].register_forward_hook(hook("block0"))
# norm_out's input is the joint stack output, so this tap works even at NBLOCKS=0
model.norm_out.register_forward_pre_hook(
    lambda m, inp: dumps.__setitem__("joint_full", inp[0].detach().float()))

with torch.no_grad():
    out = model(hidden_states=latent,
                timestep=torch.tensor([TVAL * SAL_T_SCALE], dtype=torch.float32),
                encoder_hidden_states=text,
                encoder_attention_mask=mask,
                return_dict=False)[0]

# llama folds the pipeline's `noise_pred = -noise_pred` into the graph
vel = -out

dumps["joint_out"] = dumps.pop("joint_full")[:, TXT:, :]

os.makedirs(OUTDIR, exist_ok=True)
tag = f"n{NBLOCKS}_t{TVAL}"
vel.numpy().astype(np.float32).tofile(os.path.join(OUTDIR, f"ref_vel_{tag}.bin"))
for k, v in dumps.items():
    v.numpy().astype(np.float32).tofile(os.path.join(OUTDIR, f"ref_{k}_{tag}.bin"))

def st(n, t):
    t = t.float()
    print(f"  {n:18s} shape={list(t.shape)} min={t.min():+.5f} max={t.max():+.5f} "
          f"mean={t.mean():+.6f} std={t.std():.6f}", flush=True)
st("velocity(neg)", vel)
for k in ["t_emb", "cap_embed", "x_embed", "ctx_refined", "noise_refined", "block0", "joint_out"]:
    if k in dumps: st(k, dumps[k])
print("wrote reference dumps to", OUTDIR, "tag", tag)
