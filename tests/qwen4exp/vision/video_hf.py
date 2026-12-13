"""The HF video preprocessing of a synthetic clip (W8d), the reference of the C++ clip_video_preprocess.
  video_hf.py OUT_DIR --frames N --width W --height H [--patch 16] [--min 4096] [--max 25165824] [--seed S] [--frames-file F.u8]
Writes OUT_DIR/frames.u8 (N RGB frames, W x H, uint8, one after the other: what q4v-dump-run --video reads; or reads --frames-file instead of synthesizing)
and OUT_DIR/ref/{pixel_values.bin (float32 [t*h*w, 3*2*p*p], the HF pixel_values_videos), grid.txt ("t h w" in patches)}.
The processor is transformers' Qwen3VLVideoProcessor with the checkpoint's video_preprocessor_config (patch_size / min / max overridable for the tiny tower), resize
on uint8 tensors by torchvision (bicubic, antialias), no frame sampling (the frames are the clip). Needs torchvision: run with the system python (python3 -P).
Frame k of the synthetic clip is a drifting texture, so consecutive frames DIFFER (a temporal patch that saw one frame twice would be wrong)."""
import argparse
from pathlib import Path

import numpy as np
from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor


def synth_clip(n, h, w, seed):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    frames = []
    for k in range(n):
        ch = [np.sin((xx + 3.0 * k) / 7.0 + c) * np.cos((yy - 2.0 * k) / 11.0 - c) for c in range(3)]
        f = (np.stack(ch, -1) * 0.5 + 0.5) * 255.0 + rng.normal(0, 12.0, (h, w, 3))
        frames.append(np.clip(f, 0, 255).astype(np.uint8))
    return np.stack(frames)   # [N, H, W, 3]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--frames", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--height", type=int, required=True)
    ap.add_argument("--patch", type=int, default=16)
    ap.add_argument("--min", type=int, default=4096)
    ap.add_argument("--max", type=int, default=25165824)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--frames-file")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "ref").mkdir(parents=True, exist_ok=True)
    if a.frames_file:
        clip = np.fromfile(a.frames_file, np.uint8).reshape(a.frames, a.height, a.width, 3)
    else:
        clip = synth_clip(a.frames, a.height, a.width, a.seed)
    clip.tofile(out / "frames.u8")
    vp = Qwen3VLVideoProcessor(size={"shortest_edge": a.min, "longest_edge": a.max}, patch_size=a.patch, temporal_patch_size=2, merge_size=2,
                               image_mean=[0.5] * 3, image_std=[0.5] * 3, do_sample_frames=False)
    res = vp(videos=[clip], return_tensors="pt", do_sample_frames=False)
    px = res["pixel_values_videos"].float().numpy()
    t, h, w = (int(v) for v in res["video_grid_thw"][0])
    px.astype("<f4").tofile(out / "ref" / "pixel_values.bin")
    (out / "ref" / "grid.txt").write_text(f"{t} {h} {w}\n")
    print(f"clip {a.frames} frames {a.width}x{a.height} -> grid t={t} h={h} w={w} patches, pixel_values {px.shape}")
