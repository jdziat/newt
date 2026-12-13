#!/usr/bin/env python3
"""Krea-2 IN-CONTEXT reference-stream oracle (Oracle B, Task 26).

Drives the diffusers `Krea2Transformer2DModel` -- with the community
identity-edit LoRA merged into the weights by hand (PEFT-equivalent) -- over a
tiny synthetic `[text | ref_1..ref_N | target]` sequence built exactly the way
the ComfyUI `krea2edit` node builds it, and dumps both the INPUTS (so the
llama side reads identical bytes) and the target-slice velocity.

    KREA2_REF_SRC=/tmp/transformer_krea2.py \
      KREA2_CKPT=~/models/krea2-turbo/diffusers/transformer \
      KREA2_LORA=~/models/krea2-loras/krea2_identity_edit_v1_2_r64.safetensors \
      python3 tests/krea2-incontext-parity-ref.py /tmp/k2ic

    LLAMA_KREA2_GGUF=~/models/krea2-turbo/krea2-turbo-bf16.gguf \
      LLAMA_KREA2_LORA_GGUF=~/models/krea2-loras/krea2-identity-edit-r64.gguf \
      LLAMA_KREA2_IC_PARITY_DIR=/tmp/k2ic LLAMA_DIT_FORCE_CPU=1 \
      build/bin/test-dit

Everything runs float32 on the CPU. See `tests/krea2-parity-ref.py` for the
provenance of KREA2_REF_SRC and the checkpoint -> diffusers name map, which this
script imports rather than duplicating.

Stream facts reproduced here (see docs/krea2.md; 
2026-09-05-krea2-incontext-resolved-facts.md, `## Stream layout & ids`):
  * order is [text | refs... | target];
  * text ids are (0,0,0), target ids (0, r, c), ref i (1-based) ids
    (i, r + off_h, c + off_w) with off = max(0, (target_grid - ref_grid) / 2)
    -- a FLOAT, half-integer when the difference is odd;
  * refs are CLEAN latents, never noised, and share the target's single tvec;
  * only the target rows come out of the final layer.

Cases (all on the same 16x16 target latent = an 8x8 token grid):
  c1   one 8x8   ref latent -> 4x4 grid, off = (2.0, 2.0)   integer offsets
  c2   one 8x10  ref latent -> 4x5 grid, off = (2.0, 1.5)   FRACTIONAL off_w
  c3   two 8x8   refs                   -> frames 1 and 2
  c0   NO refs                                              n=0 identity anchor
"""
import importlib.util, json, os, re, sys, collections
import numpy as np, torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location(
    "krea2_parity_ref", os.path.join(os.path.dirname(os.path.abspath(__file__)), "krea2-parity-ref.py"))

# krea2-parity-ref.py runs a full forward at import time, so its helpers are
# re-created here instead of imported. Only `mapname` is shared logic; keeping a
# byte-identical copy would be a second source of truth, so it is read out of
# that file's source and exec'd in isolation.
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "krea2-parity-ref.py")).read()
_ns = {"os": os, "re": re, "types": __import__("types"), "importlib": importlib}
exec(compile(
    _src[_src.index("def _load_reference_module"):_src.index("_K = _load_reference_module()")],
    "krea2-parity-ref.py", "exec"), _ns)
exec(compile(
    _src[_src.index("def mapname(k):"):_src.index("wm = json.load(")],
    "krea2-parity-ref.py", "exec"), _ns)
_load_reference_module = _ns["_load_reference_module"]
mapname = _ns["mapname"]

_K = _load_reference_module()
Krea2Transformer2DModel = _K.Krea2Transformer2DModel

CKPT = os.path.expanduser(os.environ.get("KREA2_CKPT", "~/models/krea2-turbo/diffusers/transformer"))
LORA = os.path.expanduser(os.environ.get(
    "KREA2_LORA", "~/models/krea2-loras/krea2_identity_edit_v1_2_r64.safetensors"))
OUT = sys.argv[1]
NBLOCKS = int(os.environ.get("NBLOCKS", "28"))
TVAL = float(os.environ.get("TVAL", "0.5"))
os.makedirs(OUT, exist_ok=True)

P = 2
CH = 16          # VAE latent channels
LAT = 16         # target latent H = W  -> 8x8 token grid, 64 target tokens
TXT = 6          # text tokens
TAPS, RDIM = 12, 2560

# ---------------------------------------------------------------------------
# 1. base weights
# ---------------------------------------------------------------------------
wm = json.load(open(os.path.join(CKPT, "diffusion_pytorch_model.safetensors.index.json")))["weight_map"]
files = collections.defaultdict(list)
for k, v in wm.items():
    files[v].append(k)
sd = {}
for f in sorted(files):
    with safe_open(os.path.join(CKPT, f), "pt") as sf:
        for k in files[f]:
            n = mapname(k)
            if n is None:
                continue
            t = sf.get_tensor(k).float()
            if n.endswith("scale_shift_table") and t.ndim == 1:
                t = t.reshape(6, -1)
            sd[n] = t
print("mapped", len(sd), "base tensors", flush=True)

# ---------------------------------------------------------------------------
# 2. merge the in-context adapter (PEFT-equivalent: W += (B @ A) * alpha/rank)
#
# The checkpoint carries no alpha, so scripts/convert-lora.py uses alpha = rank
# -> scale 1.0, which is what the GGUF the C++ side loads was written with. Both
# sides therefore carry the SAME merged weights; a name that fails to map is a
# converter bug, so every pair is asserted rather than skipped.
# ---------------------------------------------------------------------------
pairs = collections.defaultdict(dict)
with safe_open(LORA, "pt") as sf:
    for k in sf.keys():
        m = re.match(r"^diffusion_model\.(.*)\.lora_([AB])\.weight$", k)
        assert m, f"unexpected LoRA tensor name {k}"
        pairs[m.group(1)][m.group(2)] = sf.get_tensor(k).float()
assert len(pairs) == 256, f"expected 256 LoRA pairs, got {len(pairs)}"
rank = next(iter(pairs.values()))["A"].shape[0]
scale = 1.0                      # alpha / rank with alpha == rank
merged = 0
for base, ab in sorted(pairs.items()):
    assert "A" in ab and "B" in ab, f"LoRA pair {base} is missing a side"
    name = mapname(base + ".weight")
    assert name is not None, f"LoRA target {base} does not map to a diffusers name"
    assert name in sd, f"LoRA target {base} -> {name} is not in the checkpoint"
    delta = (ab["B"] @ ab["A"]) * scale
    assert delta.shape == sd[name].shape, f"{name}: delta {tuple(delta.shape)} vs {tuple(sd[name].shape)}"
    sd[name] = sd[name] + delta
    merged += 1
print(f"merged {merged} LoRA pairs (rank={rank}, scale={scale})", flush=True)

with torch.device("meta"):
    model = Krea2Transformer2DModel(
        in_channels=64, num_layers=28, attention_head_dim=128, num_attention_heads=48,
        num_key_value_heads=12, intermediate_size=16384, timestep_embed_dim=256,
        text_hidden_dim=2560, num_text_layers=12, text_num_attention_heads=20,
        text_num_key_value_heads=20, text_intermediate_size=6912,
        num_layerwise_text_blocks=2, num_refiner_text_blocks=2,
        axes_dims_rope=(32, 48, 48), rope_theta=1000.0, norm_eps=1e-5)
missing, unexpected = model.load_state_dict(sd, assign=True, strict=False)
assert not missing and not unexpected, (missing, unexpected)
model.eval()
model.transformer_blocks = model.transformer_blocks[:NBLOCKS]

# ---------------------------------------------------------------------------
# 3. deterministic synthetic inputs, written out for the C++ side
# ---------------------------------------------------------------------------
rng = np.random.default_rng(1234)
latent = rng.standard_normal((CH, LAT, LAT), dtype=np.float32)     # torch [C,H,W] == ggml (W,H,C)
taps = (rng.standard_normal((TXT, TAPS, RDIM)) * 0.5).astype(np.float32)

# ref latents, in the order they appear in the stream. CLEAN: no noise is ever
# added to these, and the sampler's timestep does not touch them.
REFS = {
    "c0": [],
    "c1": [(8, 8)],
    "c2": [(8, 10)],                 # -> 4x5 grid: off_w = (8-5)/2 = 1.5
    "c3": [(8, 8), (8, 8)],
}
ref_lat = {}
for case, shapes in REFS.items():
    ref_lat[case] = [rng.standard_normal((CH, h, w), dtype=np.float32) for (h, w) in shapes]

latent.tofile(os.path.join(OUT, "latent.bin"))
taps.tofile(os.path.join(OUT, "taps.bin"))
for case, arrs in ref_lat.items():
    for i, a in enumerate(arrs):
        a.tofile(os.path.join(OUT, f"ref_{case}_{i}.bin"))

with open(os.path.join(OUT, "meta.txt"), "w") as f:
    f.write(f"lat {LAT}\nch {CH}\ntxt {TXT}\ntaps {TAPS}\nrdim {RDIM}\n")
    f.write("cases " + " ".join(sorted(REFS)) + "\n")
    for case in sorted(REFS):
        f.write(f"nrefs_{case} {len(REFS[case])}\n")
        for i, (h, w) in enumerate(REFS[case]):
            # latent dims AND the token grid the llama side must derive
            f.write(f"ref_{case}_{i} {w} {h} {w // P} {h // P}\n")

# ---------------------------------------------------------------------------
# 4. the forward, per case
# ---------------------------------------------------------------------------
def pack(l):
    b, c, h, w = l.shape
    l = l.view(b, c, h // P, P, w // P, P).permute(0, 2, 4, 1, 3, 5)
    return l.reshape(b, (h // P) * (w // P), c * P * P)

def imgids(frame, gh, gw, off_h=0.0, off_w=0.0):
    ids = torch.zeros(gh, gw, 3)
    ids[..., 0] = float(frame)
    ids[..., 1] = torch.arange(gh, dtype=torch.float32)[:, None] + off_h
    ids[..., 2] = torch.arange(gw, dtype=torch.float32)[None, :] + off_w
    return ids.reshape(gh * gw, 3)

th, tw = LAT // P, LAT // P
tgt = torch.from_numpy(latent).unsqueeze(0)
taps_t = torch.from_numpy(taps).unsqueeze(0)

def stats(n, t):
    t = t.float()
    print(f"  {n:24s} shape={list(t.shape)} min={t.min():+.5f} max={t.max():+.5f} "
          f"mean={t.mean():+.6f} std={t.std():.6f}", flush=True)

tag = f"n{NBLOCKS}_t{TVAL}"
for case in sorted(REFS):
    ref_tok, ref_ids, grids = [], [], []
    for i, a in enumerate(ref_lat[case]):
        r = torch.from_numpy(a).unsqueeze(0)
        gh, gw = r.shape[2] // P, r.shape[3] // P
        off_h = max(0.0, (th - gh) / 2.0)
        off_w = max(0.0, (tw - gw) / 2.0)
        ref_tok.append(pack(r))
        ref_ids.append(imgids(i + 1, gh, gw, off_h, off_w))
        grids.append((gh, gw, off_h, off_w))
    hs = torch.cat(ref_tok + [pack(tgt)], dim=1)
    n_ref_tok = sum(g[0] * g[1] for g in grids)
    pos = torch.cat([torch.zeros(TXT, 3)] + ref_ids + [imgids(0, th, tw)], dim=0)
    assert pos.shape[0] == TXT + hs.shape[1]

    with torch.no_grad():
        out = model(hidden_states=hs, encoder_hidden_states=taps_t,
                    timestep=torch.tensor([TVAL]), position_ids=pos, return_dict=False)[0]
    # Target rows only, exactly like the node's out[:, txtlen+srclen : ...].
    out = out[:, n_ref_tok:]
    b, n, c = out.shape
    vel = out.view(b, th, tw, c // (P * P), P, P).permute(0, 3, 1, 4, 2, 5).reshape(b, c // (P * P), LAT, LAT)

    vel.numpy().astype(np.float32).tofile(os.path.join(OUT, f"ref_vel_{case}_{tag}.bin"))
    pos.numpy().astype(np.float32).tofile(os.path.join(OUT, f"ref_pos_{case}.bin"))
    print(f"case {case}: {len(grids)} ref(s) {grids} n_ref_tok={n_ref_tok} seq={TXT + hs.shape[1]}")
    stats(f"velocity[{case}]", vel)

print("wrote", OUT)
