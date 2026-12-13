#!/usr/bin/env python3
"""Derive a worker adapter contract from an upstream LTX-2.5 split checkpoint.

This fingerprints actual files and target shapes. It does not qualify numerical
training or establish inference compatibility with a converted GGUF checkpoint.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

from safetensors import safe_open

TARGETS = [f'{attention}.{projection}' for attention in ('attn1', 'attn2')
           for projection in ('to_q', 'to_k', 'to_v', 'to_out.0')]


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def derive_modules(base, targets):
    if not targets or len(targets) != len(set(targets)):
        raise ValueError('target modules must be nonempty and unique')
    modules = {}
    coverage = {target: set() for target in targets}
    with safe_open(str(base), framework='pt', device='cpu') as checkpoint:
        metadata = checkpoint.metadata() or {}
        config = json.loads(metadata.get('config', '{}')).get('transformer', {})
        layers = config.get('num_layers')
        if not metadata.get('model_version', '').startswith('2.5') or type(layers) is not int or layers <= 0:
            raise ValueError('requires an LTX-2.5 checkpoint with explicit transformer num_layers')
        for key in checkpoint.keys():
            match = re.fullmatch(r'model\.diffusion_model\.(transformer_blocks\.(\d+)\.(.+))\.weight', key)
            if match is None or match[3] not in targets:
                continue
            tensor = checkpoint.get_slice(key)
            shape = tensor.get_shape()
            if len(shape) != 2 or min(shape) <= 0 or tensor.get_dtype() not in ('F32', 'F16', 'BF16'):
                raise ValueError('target is not a dense trainable matrix: ' + key)
            modules[match[1]] = {'input_features': shape[1], 'output_features': shape[0]}
            coverage[match[3]].add(int(match[2]))
        for target, blocks in coverage.items():
            if blocks != set(range(layers)):
                raise ValueError('incomplete layer coverage for target: ' + target)
    return modules


def build(base, encoder, vae, rank, steps, targets):
    if rank <= 0 or steps <= 0:
        raise ValueError('rank and expected steps must be positive')
    modules = derive_modules(base, targets)
    paths = [base, encoder, vae]
    with ThreadPoolExecutor(max_workers=3) as pool:
        hashes = list(pool.map(fingerprint, paths))
    return {'schema_version': 1, 'model_family': 'ltx-2.5',
            'base_model_sha256': hashes[0], 'encoder_sha256': hashes[1], 'vae_sha256': hashes[2],
            'component_files': {key: str(path.resolve()) for key, path in zip(('base', 'encoder', 'vae'), paths)},
            'adapter_contract': {'rank': rank, 'expected_step': steps, 'modules': modules},
            'numerical_training_qualified': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'encoder', 'vae', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--rank', type=int, required=True)
    parser.add_argument('--steps', type=int, required=True)
    parser.add_argument('--target-module', action='append', dest='targets')
    args = parser.parse_args()
    result = build(args.base, args.encoder, args.vae, args.rank, args.steps, args.targets or TARGETS)
    # Exclusive output prevents silently replacing a contract for an existing job.
    with args.out.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'modules': len(result['adapter_contract']['modules']),
                      'base_model_sha256': result['base_model_sha256'], 'out': str(args.out)}))
