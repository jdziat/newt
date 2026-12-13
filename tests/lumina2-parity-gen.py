#!/usr/bin/env python3
"""Deterministic synthetic inputs for the Lumina-Image 2.0 DiT parity harness.

    python3 tests/lumina2-parity-gen.py <dir>

Writes latent.bin / text.bin / meta.txt in ggml order (ne[0] fastest) so the
C++ side can memcpy them straight into its tensors and the reference side can
`np.fromfile(...).reshape(...)` them into the equivalent torch layout. The
latent is small on purpose (16x16 latent -> an 8x8 patch grid -> 64 image
tokens) so a 26-layer float32 reference forward runs in seconds on the CPU,
and the joint sequence stays under 256 tokens (see the proportional-attention
note in tests/lumina2-parity-ref.py).

See tests/lumina2-parity-ref.py for the reference run and
`test_lumina2_reference_parity` in tests/test-dit.cpp for the llama side.
"""
import numpy as np, os, sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

LAT = 16          # latent H = W  (grid 8x8 with patch 2 -> 64 image tokens)
CH  = 16          # VAE latent channels (config.json in_channels)
TXT = 6           # caption tokens
CAPDIM = 2304     # config.json cap_feat_dim (Gemma-2-2B hidden dim)

rng = np.random.default_rng(1234)
# latent, torch layout [C,H,W]; the ggml tensor is ne=(W,H,C) -> same flat order
latent = rng.standard_normal((CH, LAT, LAT), dtype=np.float32)
# caption features, torch layout [TXT, CAPDIM]; ggml ne=(CAPDIM, TXT) -> same flat order
text = (rng.standard_normal((TXT, CAPDIM)) * 0.5).astype(np.float32)

latent.tofile(os.path.join(OUT, "latent.bin"))
text.tofile(os.path.join(OUT, "text.bin"))
with open(os.path.join(OUT, "meta.txt"), "w") as f:
    f.write(f"lat {LAT}\nch {CH}\ntxt {TXT}\ncapdim {CAPDIM}\n")
print("wrote inputs to", OUT)
