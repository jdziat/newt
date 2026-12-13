"""Qwen4 vision tower reference (W8): the transformers Qwen4MoeVisionModel in float32 on CPU, plus the pixel patchifier of the Qwen2VL image
processor, so that the C++ clip graph is compared on EXACTLY the same normalized image.

  vision_ref.py tiny OUT_DIR [--seed N] [--out-hidden N]   (--out-hidden: the projector width; 64 matches the tiny text fixtures of make_fixtures.py, for mtmd tests)
        builds a tiny random Qwen4 vision tower (real structure, small sizes), writes OUT_DIR/{config.json, preprocessor_config.json,
        model.safetensors} in the HF checkpoint layout (model.visual.*), and the reference dumps for two images
  vision_ref.py real CKPT_DIR OUT_DIR IMAGE_OR_SIZE [--layers-only N]
        loads model.visual.* of the real checkpoint (range reads, no other tensor), runs the reference on an image
  vision_ref.py pixels MODEL_DIR PX_DIR OUT_DIR [--layers-only N]
        the tower on the HF video processor's pixel_values.bin + grid.txt (video_hf.py), a whole clip in one call (t = number of temporal patches)
  Dumps (OUT/<tag>/): image_f32.bin (CHW float32, what clip is fed), grid.txt (t h w), and one float32 .bin per stage:
        patch.bin  (after patch embed, before pos embed)   pos.bin (after + pos embed)   blk_<i>.bin   merged.bin (the final embeddings)
  Everything is little-endian float32, row major [tokens, features] in the HF patch order (spatial-merge-block order).
Run with $QWEN4_REF_VENV/bin/python -I (the script only reads data files).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeVisionConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeVisionModel


def patchify(img_chw: np.ndarray, patch: int, merge: int, tpatch: int, img2_chw: np.ndarray | None = None) -> np.ndarray:
    """Qwen2VLImageProcessor._preprocess flatten: one frame repeated to the temporal patch, patches in merge-block order.
    img_chw [3, H, W] -> [(H/p)*(W/p), 3*tpatch*p*p]
    img2_chw (video, W8d): the second frame of the temporal patch (Qwen3VLVideoProcessor.patchify: frames 2g and 2g+1 are the two temporal slices)"""
    c, h, w = img_chw.shape
    assert tpatch == 2 or img2_chw is None
    frames = np.repeat(img_chw[None], tpatch, axis=0) if img2_chw is None else np.stack([img_chw, img2_chw])   # [T=tpatch, C, H, W]
    gt = 1
    gh, gw = h // patch, w // patch
    x = frames.reshape(gt, tpatch, c, gh // merge, merge, patch, gw // merge, merge, patch)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(gt * gh * gw, c * tpatch * patch * patch))


class GeluF16(torch.nn.Module):
    """ggml's CPU GELU (tanh) for F32 tensors is a table lookup indexed by the F16 rounding of the input and returns an F16 value (vec.h GGML_GELU_FP16).
    This module reproduces it, so a comparison can separate that known quantization (about 5e-4 per activation) from a defect in the graph."""
    def forward(self, x):
        xh = x.half().float()
        return torch.nn.functional.gelu(xh, approximate="tanh").half().float()


@torch.no_grad()
def run(model: Qwen4MoeVisionModel, img_chw: np.ndarray | None, out: Path, cfg, px: torch.Tensor | None = None, grid: torch.Tensor | None = None,
        img2_chw: np.ndarray | None = None) -> None:
    """img_chw: the normalized image (patchified here), or px + grid straight from the HF image processor.
    img2_chw: a video temporal patch: the second, DIFFERENT frame (image_f32.bin and image2_f32.bin are what the C++ side is fed)"""
    out.mkdir(parents=True, exist_ok=True)
    if px is None:
        h, w = img_chw.shape[1:]
        px = torch.from_numpy(patchify(img_chw, cfg.patch_size, cfg.spatial_merge_size, cfg.temporal_patch_size, img2_chw)).float()
        grid = torch.tensor([[1, h // cfg.patch_size, w // cfg.patch_size]])
        img_chw.astype("<f4").tofile(out / "image_f32.bin")
        if img2_chw is not None:
            img2_chw.astype("<f4").tofile(out / "image2_f32.bin")
    px.numpy().astype("<f4").tofile(out / "pixel_values.bin")
    (out / "grid.txt").write_text("%d %d %d\n" % (grid[0, 0], grid[0, 1], grid[0, 2]))

    from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids, get_vision_attention_seqlens
    interp_idx, interp_w = get_vision_interpolation_indices_and_weights(
        grid, num_grid_per_side=model.num_grid_per_side, mode=model.interpolation_mode,
        align_corners=model.interpolation_align_corners, spatial_merge_size=cfg.spatial_merge_size)
    pos_ids = get_vision_position_ids(grid, model.spatial_merge_size)
    cu, mx = get_vision_attention_seqlens(grid, cfg)

    if os.environ.get("Q4V_GELU_F16"):
        for blk in model.blocks:
            blk.mlp.act_fn = GeluF16()
    x = model.patch_embed(px)
    x.numpy().astype("<f4").tofile(out / "patch.bin")
    pe = (model.pos_embed(interp_idx) * interp_w[:, :, None]).sum(1)
    x = x + pe.to(x.dtype)
    x.numpy().astype("<f4").tofile(out / "pos.bin")
    pos_emb = model.rotary_emb(x, pos_ids)
    for i, blk in enumerate(model.blocks):
        x = blk(x, cu_seqlens=cu, position_embeddings=pos_emb, max_seqlen=mx)
        x.numpy().astype("<f4").tofile(out / f"blk_{i}.bin")
    model.merger(x).numpy().astype("<f4").tofile(out / "merged.bin")


def synth_image(h: int, w: int, seed: int) -> np.ndarray:
    """a smooth + textured image already normalized the way the processor does ((v/255 - 0.5) / 0.5), CHW float32"""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    img = np.stack([np.sin(xx / 7.0 + k) * np.cos(yy / 11.0 - k) for k in range(3)])
    img = img * 0.6 + rng.normal(0, 0.15, img.shape).astype(np.float32)
    return np.clip(img, -1, 1).astype(np.float32)


def tiny(out: Path, seed: int, out_hidden: int = 48) -> None:
    torch.manual_seed(seed)
    # head_dim 16 (rope sections d_head/4 = 4), 36 position embeddings = 6 x 6 grid, odd intermediate to catch layout mixups
    cfg = Qwen4MoeVisionConfig(depth=3, hidden_size=64, intermediate_size=96, num_heads=4, out_hidden_size=out_hidden,
                               num_position_embeddings=36, patch_size=4, temporal_patch_size=2, spatial_merge_size=2,
                               in_channels=3, deepstack_visual_indexes=[])
    model = Qwen4MoeVisionModel(cfg).float().eval()
    for n, p in model.named_parameters():       # non-trivial biases, norm gammas and scales, so a dropped bias or a swapped norm shows
        if "bias" in n or "norm" in n:
            p.data.normal_(0, 0.2)
        if "norm" in n and "weight" in n:
            p.data += 1.0
        if n.startswith("pos_embed") or n.startswith("patch_embed"):
            p.data.normal_(0, 0.5)
    out.mkdir(parents=True, exist_ok=True)
    sd = {"model.visual." + k: v.contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(out / "model.safetensors"))
    text = dict(hidden_size=cfg.out_hidden_size, rms_norm_eps=1e-6, model_type="qwen4_moe_text")
    (out / "config.json").write_text(json.dumps({
        "architectures": ["Qwen4MoeForConditionalGeneration"], "model_type": "qwen4_moe", "image_token_id": 248056, "video_token_id": 248057,
        "vision_start_token_id": 248053, "vision_end_token_id": 248054, "text_config": text,
        "vision_config": {**cfg.to_dict(), "model_type": "qwen4_moe_vision"}}, indent=1))
    (out / "preprocessor_config.json").write_text(json.dumps({
        "size": {"longest_edge": 4096 * 16 * 16, "shortest_edge": 64 * 16}, "patch_size": cfg.patch_size, "temporal_patch_size": 2,
        "merge_size": 2, "image_mean": [0.5] * 3, "image_std": [0.5] * 3}))
    # 24 x 24 pixels = 6 x 6 patches (the native grid: no resampling); 32 x 24 = 8 x 6 (bilinear align_corners resampling, up in h);
    # 16 x 16 = 4 x 4 (down)
    for tag, (h, w) in {"native": (24, 24), "resample_up": (32, 24), "resample_down": (16, 16), "wide": (16, 48)}.items():
        run(model, synth_image(h, w, seed + h), out / "ref" / tag, cfg)
    # video temporal patches (W8d): two DIFFERENT frames in the two temporal slices of the patch embedding
    for tag, (h, w) in {"vid_native": (24, 24), "vid_up": (32, 24), "vid_wide": (16, 48)}.items():
        run(model, synth_image(h, w, seed + h), out / "ref" / tag, cfg, img2_chw=synth_image(h, w, seed + h + 1000))


def pixels(ckpt: Path, out: Path, px_dir: Path, max_blocks: int | None) -> None:
    """The float32 tower on pixel_values.bin + grid.txt ("t h w") of px_dir (the HF video processor's output, video_hf.py), WHOLE clip in one call: the t temporal
    patches attend within themselves only (cu_seqlens), so merged.bin is the embeddings of the groups one after the other. ckpt: a tiny fixture directory
    (config.json + model.safetensors) or a real checkpoint (index.json)."""
    conf = json.loads((ckpt / "config.json").read_text())
    cfg = Qwen4MoeVisionConfig(**{k: v for k, v in conf["vision_config"].items() if k != "model_type"})
    model = Qwen4MoeVisionModel(cfg).float().eval()
    sd = {}
    if (ckpt / "model.safetensors.index.json").exists():
        idx = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
        by_file: dict[str, list[str]] = {}
        for k, f in idx.items():
            if k.startswith("model.visual."):
                by_file.setdefault(f, []).append(k)
        for f, keys in by_file.items():
            with safe_open(str(ckpt / f), framework="pt") as sf:
                for k in keys:
                    sd[k[len("model.visual."):]] = sf.get_tensor(k).float()
    else:
        with safe_open(str(ckpt / "model.safetensors"), framework="pt") as sf:
            for k in sf.keys():
                if k.startswith("model.visual."):
                    sd[k[len("model.visual."):]] = sf.get_tensor(k).float()
    model.load_state_dict(sd, strict=True)
    t, h, w = (int(v) for v in (px_dir / "grid.txt").read_text().split())
    px = torch.from_numpy(np.fromfile(px_dir / "pixel_values.bin", "<f4").reshape(t * h * w, -1))
    if max_blocks is not None:
        model.blocks = model.blocks[:max_blocks]
    run(model, None, out, cfg, px=px, grid=torch.tensor([[t, h, w]]))


def real(ckpt: Path, out: Path, image: str, max_blocks: int | None) -> None:
    conf = json.loads((ckpt / "config.json").read_text())
    cfg = Qwen4MoeVisionConfig(**{k: v for k, v in conf["vision_config"].items() if k != "model_type"})
    model = Qwen4MoeVisionModel(cfg).float().eval()
    idx = json.loads((ckpt / "model.safetensors.index.json").read_text())["weight_map"]
    by_file: dict[str, list[str]] = {}
    for k, f in idx.items():
        if k.startswith("model.visual."):
            by_file.setdefault(f, []).append(k)
    sd = {}
    for f, keys in by_file.items():
        with safe_open(str(ckpt / f), framework="pt") as sf:
            for k in keys:
                sd[k[len("model.visual."):]] = sf.get_tensor(k).float()
    missing = model.load_state_dict(sd, strict=True)
    print("loaded", len(sd), "visual tensors", missing)
    if image.startswith("hfproc:"):
        # the transformers image processor of the checkpoint (resize, rescale, normalize, patchify): the reference of the C++ preprocessing
        from PIL import Image
        from transformers import Qwen2VLImageProcessor as Qwen2VLImageProcessorFast   # the PIL (non-torchvision) twin of the checkpoint's Fast processor
        proc = Qwen2VLImageProcessorFast.from_pretrained(str(ckpt))
        feats = proc(images=Image.open(image[7:]).convert("RGB"), return_tensors="pt")
        if max_blocks is not None:
            model.blocks = model.blocks[:max_blocks]
        run(model, None, out, cfg, px=feats["pixel_values"].float(), grid=feats["image_grid_thw"])
        return
    if image.startswith("f32:"):
        # a CHW float32 image written by q4v-dump-run (the C++ preprocessing's output): "f32:PATH:WxH"
        _, path, wh = image.split(":")
        w, h = (int(v) for v in wh.split("x"))
        run(model, np.fromfile(path, "<f4").reshape(3, h, w), out, cfg)
        return
    if image.startswith("synth:"):
        h, w = (int(v) for v in image[6:].split("x"))
        img = synth_image(h, w, 7)
    else:
        from PIL import Image
        im = Image.open(image).convert("RGB")
        img = ((np.asarray(im).astype(np.float32) / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
    if max_blocks is not None:
        model.blocks = model.blocks[:max_blocks]
    run(model, img, out, cfg)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "tiny":
        tiny(Path(sys.argv[2]), int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 1,
             int(sys.argv[sys.argv.index("--out-hidden") + 1]) if "--out-hidden" in sys.argv else 48)
    elif mode == "pixels":   # pixels MODEL_DIR PX_DIR OUT_DIR [--layers-only N]
        mb = int(sys.argv[sys.argv.index("--layers-only") + 1]) if "--layers-only" in sys.argv else None
        pixels(Path(sys.argv[2]), Path(sys.argv[4]), Path(sys.argv[3]), mb)
    elif mode == "real":
        mb = int(sys.argv[sys.argv.index("--layers-only") + 1]) if "--layers-only" in sys.argv else None
        real(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], mb)
    else:
        raise SystemExit(__doc__)
