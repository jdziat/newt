#!/usr/bin/env python3
"""Encode reference media while naming outputs after their associated targets.

Uses the pinned upstream compute_latents main_media_column contract. The stock
CLI cannot select a different naming column, so using it directly would collapse
all targets sharing one reference into a single cached sample.
"""
import argparse
import importlib.util
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('upstream', 'dataset', 'output', 'base', 'vae'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('width', 'height'):
        parser.add_argument('--' + name, type=int, required=True)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    args = parser.parse_args()
    source = args.upstream / 'packages/ltx-trainer/scripts/process_videos.py'
    spec = importlib.util.spec_from_file_location('ltx_upstream_process_videos', source)
    processor = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = processor
    spec.loader.exec_module(processor)
    scale_factors = processor.read_video_scale_factors(str(args.vae))
    buckets = processor.parse_resolution_buckets(f'{args.width}x{args.height}x1', scale_factors)
    processor.compute_latents(dataset_file=args.dataset, video_column='reference', main_media_column='video',
        resolution_buckets=buckets, output_dir=str(args.output), model_path=str(args.base),
        video_vae_path=str(args.vae), reshape_mode='center', batch_size=1, device=args.device,
        with_audio=False, num_dataloader_workers=0)


if __name__ == '__main__':
    main()
