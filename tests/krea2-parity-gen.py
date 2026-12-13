#!/usr/bin/env python3
"""Deterministic synthetic inputs for the Krea-2 DiT reference parity harness.

    python3 tests/krea2-parity-gen.py <dir>

Writes latent.bin / taps.bin / meta.txt in ggml order (ne[0] fastest) so the
C++ side can memcpy them straight into its tensors, and the reference side can
`np.fromfile(...).reshape(...)` them into the equivalent torch layout. The
latent is small on purpose (16x16 latent -> an 8x8 patch grid -> 64 image
tokens) so a 28-layer float32 reference forward runs in seconds on the CPU.

See tests/krea2-parity-ref.py for the reference run and
`test_krea2_reference_parity` in tests/test-dit.cpp for the llama side.
"""
import numpy as np, os, sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)

LAT = 16          # latent H = W  (grid 8x8 with patch 2 -> 64 image tokens)
CH  = 16          # VAE latent channels
TXT = 6           # text tokens
TAPS = 12
RDIM = 2560

rng = np.random.default_rng(1234)
# latent in llama layout [W, H, C] (w fastest)
latent = rng.standard_normal((CH, LAT, LAT), dtype=np.float32)      # torch layout [C,H,W]
# taps in torch layout [TXT, TAPS, RDIM]
taps = (rng.standard_normal((TXT, TAPS, RDIM)) * 0.5).astype(np.float32)

# llama latent layout: index = w + h*W + c*W*H  -> transpose to [C,H,W] flat == same
latent.tofile(os.path.join(OUT, "latent.bin"))     # [C][H][W] == ggml ne=(W,H,C)
# llama taps layout: ne0 = tap*RDIM + d, ne1 = token  -> [TXT][TAPS][RDIM] flat
taps.tofile(os.path.join(OUT, "taps.bin"))
with open(os.path.join(OUT, "meta.txt"), "w") as f:
    f.write(f"lat {LAT}\nch {CH}\ntxt {TXT}\ntaps {TAPS}\nrdim {RDIM}\n")
print("wrote inputs to", OUT)
