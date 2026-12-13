#!/usr/bin/env python3
"""Export a verified LTX LoRA into a new high-precision split transformer.

Uses the worker receipt, component fingerprints, and saved training alpha/rank.
The source checkpoint is never modified. Export does not imply a speedup or
native-GGUF compatibility; those require separate conversion/render benchmarks.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile

import torch
from safetensors import safe_open
import yaml


def load_archived_config(path):
    # Upstream YAML archives include !!python/tuple for video_dims. Support
    # that inert sequence tag without enabling arbitrary Python constructors.
    class ConfigLoader(yaml.SafeLoader):
        pass
    ConfigLoader.add_constructor('tag:yaml.org,2002:python/tuple',
                                 lambda loader, node: tuple(loader.construct_sequence(node)))
    return yaml.load(path.read_text(), Loader=ConfigLoader)


def merge_matrix(weight, a, b, alpha, scale):
    if not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(scale):
        raise ValueError('invalid adapter alpha or scale')
    if weight.ndim != 2 or a.ndim != 2 or b.ndim != 2 or a.shape[0] <= 0 or \
            a.shape[1] != weight.shape[1] or b.shape != (weight.shape[0], a.shape[0]):
        raise ValueError('adapter matrix shape mismatch')
    if scale == 0:
        return weight
    result = (weight.float() + (b.float() @ a.float()) * (scale * alpha / a.shape[0])).to(weight.dtype)
    if not torch.isfinite(result).all():
        raise ValueError('nonfinite merged weights')
    return result.contiguous()


def export(manifest_path, receipt_path, config_path, output, scale):
    spec = importlib.util.spec_from_file_location('ltx_worker', Path(__file__).with_name('ltx2-worker.py'))
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    manifest = json.loads(manifest_path.read_text())
    contract = worker.validate_manifest(manifest)
    receipt = json.loads(receipt_path.read_text())
    if receipt.get('status') != 'complete' or 'artifact' not in receipt:
        raise ValueError('a completed worker artifact receipt is required')
    if Path(receipt.get('manifest', '')).resolve() != manifest_path.resolve():
        raise ValueError('receipt belongs to a different training manifest')
    if config_path.resolve() != (receipt_path.parent / 'training_config.yaml').resolve():
        raise ValueError('use the training config archived in the completed job')
    adapter_path = Path(receipt['artifact']['path'])
    verified = worker.verify_checkpoint(adapter_path, contract)
    if verified['sha256'] != receipt['artifact']['sha256']:
        raise ValueError('adapter receipt hash mismatch')
    config = load_archived_config(config_path)
    if config['model']['training_mode'] != 'lora' or config['lora']['rank'] != contract['rank']:
        raise ValueError('training configuration does not match adapter contract')
    alpha = config['lora']['alpha']
    if not math.isfinite(scale) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError('invalid alpha/scale')
    if Path(config['output_dir']).resolve() != receipt_path.parent.resolve():
        raise ValueError('training config belongs to a different job')
    base_path = Path(manifest['component_files']['base'])
    if Path(config['model']['model_path']).resolve() != base_path.resolve():
        raise ValueError('training config names a different base')
    if output.exists():
        raise FileExistsError(output)
    worker.validate_component_files(manifest)
    output.parent.mkdir(parents=True, exist_ok=True)
    provenance = {'base_sha256': manifest['base_model_sha256'], 'adapter_sha256': verified['sha256'],
                  'encoder_sha256': manifest['encoder_sha256'], 'vae_sha256': manifest['vae_sha256'],
                  'rank': contract['rank'], 'alpha': alpha, 'scale': scale,
                  'merged_modules': len(contract['modules']), 'performance_validated': False}
    # Keep conditioning provenance when an adapter becomes part of a base file.
    # Absence in older manifests is unknown, never inferred as text-only.
    for key in ('training_kind', 'conditioning_contract', 'dataset_sha256', 'cache_key'):
        if key in manifest:
            provenance[key] = manifest[key]
    temporary = None
    try:
        with safe_open(str(base_path), framework='pt', device='cpu') as base, \
                safe_open(str(adapter_path), framework='pt', device='cpu') as adapter:
            metadata = dict(base.metadata() or {})
            metadata['llama_lora_merge'] = json.dumps(provenance, sort_keys=True)
            fd, name = tempfile.mkstemp(prefix='.ltx-merge-', suffix='.safetensors', dir=output.parent)
            os.close(fd)
            temporary = Path(name)
            # Keep original tensor order, shapes, dtypes and offsets. Updating
            # metadata changes only the header length; offsets are relative to
            # the data section. Copy unchanged bytes, then patch one adapted
            # matrix at a time. safetensors.save_file builds a complete bytes
            # copy of all tensors, exceeding RAM for a 42 GB model on this host.
            with base_path.open('rb') as source, temporary.open('w+b') as destination:
                length_bytes = source.read(8)
                if len(length_bytes) != 8:
                    raise ValueError('truncated safetensors header')
                header_size = struct.unpack('<Q', length_bytes)[0]
                if not 0 < header_size <= 100_000_000:
                    raise ValueError('invalid safetensors header size')
                header = json.loads(source.read(header_size))
                header['__metadata__'] = metadata
                encoded = json.dumps(header, separators=(',', ':'), ensure_ascii=False).encode()
                encoded += b' ' * (-len(encoded) % 8)
                destination.write(struct.pack('<Q', len(encoded)))
                destination.write(encoded)
                data_start = destination.tell()
                shutil.copyfileobj(source, destination, length=8 * 1024 * 1024)
                for name in contract['modules']:
                    base_key = f'model.diffusion_model.{name}.weight'
                    if base_key not in header:
                        raise ValueError('adapter target missing from base: ' + name)
                    weight = base.get_tensor(base_key)
                    if weight.dtype not in (torch.float32, torch.float16, torch.bfloat16):
                        raise ValueError('merge requires a high-precision base')
                    merged = merge_matrix(weight,
                        adapter.get_tensor(f'diffusion_model.{name}.lora_A.weight'),
                        adapter.get_tensor(f'diffusion_model.{name}.lora_B.weight'), alpha, scale)
                    start, end = header[base_key]['data_offsets']
                    payload = merged.contiguous().view(torch.uint8).numpy().tobytes()
                    if len(payload) != end - start:
                        raise ValueError('merged tensor size differs from source layout')
                    destination.seek(data_start + start)
                    destination.write(payload)
                    del weight, merged, payload
        with temporary.open('rb') as stream:
            os.fsync(stream.fileno())
        # Atomic no-overwrite publication on the same filesystem.
        os.link(temporary, output)
        print(json.dumps({'output': str(output), **provenance}))
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ('manifest', 'receipt', 'config', 'output'):
        parser.add_argument('--' + option, type=Path, required=True)
    parser.add_argument('--scale', type=float, default=1.0)
    args = parser.parse_args()
    export(args.manifest, args.receipt, args.config, args.output, args.scale)
