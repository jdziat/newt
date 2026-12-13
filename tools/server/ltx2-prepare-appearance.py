#!/usr/bin/env python3
"""Prepare captioned stills for upstream LTX appearance training, with held-out pixels.

This does not turn stills into motion training data. Identical decoded RGB images
are grouped before splitting, even when encoded differently or named differently.
"""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image, ImageOps


def prepare(source, output, media_root, seed):
    records = []
    seen = {}
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"} or not path.is_file():
            continue
        caption_path = path.with_suffix(".txt")
        if not caption_path.is_file():
            raise ValueError(f"missing caption: {path}")
        caption = caption_path.read_text().strip()
        if not caption:
            raise ValueError(f"empty caption: {caption_path}")
        data = path.read_bytes()
        with Image.open(path) as image:
            image = ImageOps.exif_transpose(image).convert("RGB")
            width, height = image.size
            pixel_hash = hashlib.sha256(f"{width}x{height}:".encode() + image.tobytes()).hexdigest()
        # Split by decoded source pixels, not filename or caption, to keep exact
        # duplicate images entirely on one side of the evaluation boundary.
        bucket = int(hashlib.sha256(f"{seed}:{pixel_hash}".encode()).hexdigest()[:8], 16) % 10
        split = "evaluation" if bucket == 0 else "train"
        record = {"source": str(path.relative_to(source)), "sha256": hashlib.sha256(data).hexdigest(),
                  "pixel_sha256": pixel_hash, "width": width, "height": height,
                  "caption": caption, "split": split}
        records.append(record)
        seen.setdefault(pixel_hash, record)
    if not records:
        raise ValueError("no captioned images found")
    train = [r for r in seen.values() if r["split"] == "train"]
    evaluation = [r for r in seen.values() if r["split"] == "evaluation"]
    if not train or not evaluation:
        raise ValueError("not enough distinct images for both training and evaluation")
    output.mkdir(parents=True, exist_ok=False)
    def rows(entries):
        return [{"video": str(media_root / r["source"]), "caption": r["caption"]} for r in entries]
    documents = {
        "inventory.json": {"schema_version": 1, "source_root": str(source), "split_seed": seed,
                           "training_kind": "still_image_appearance", "motion_learning_evidence": False,
                           "exact_duplicate_count": len(records) - len(seen), "assets": records},
        "train.json": rows(train), "evaluation.json": rows(evaluation), "smoke.json": rows(train[:4]),
    }
    for name, document in documents.items():
        (output / name).write_text(json.dumps(document, indent=2) + "\n")
    return {"images": len(records), "unique_pixels": len(seen), "train": len(train), "evaluation": len(evaluation)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True, help="Path the training host will use for originals")
    parser.add_argument("--seed", type=int, default=424242)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source.resolve(), args.output.resolve(), args.media_root, args.seed)))
