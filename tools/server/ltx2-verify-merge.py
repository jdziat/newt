#!/usr/bin/env python3
"""Reopen a merged export and verify every matrix and every untouched tensor.

Verification is bounded to one tensor at a time. It proves saved tensor values,
not generation quality or performance equivalence after GGUF conversion.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import torch
from safetensors import safe_open


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify(manifest_path, receipt_path, output):
    manifest = json.loads(manifest_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    if receipt['status'] != 'complete' or Path(receipt['manifest']).resolve() != manifest_path.resolve():
        raise ValueError('completed receipt for this manifest required')
    spec = importlib.util.spec_from_file_location('ltx_merge', Path(__file__).with_name('ltx2-merge.py'))
    merge = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(merge)
    config = merge.load_archived_config(receipt_path.parent / 'training_config.yaml')
    base_path = Path(manifest['component_files']['base'])
    adapter_path = Path(receipt['artifact']['path'])
    if sha256(base_path) != manifest['base_model_sha256'] or sha256(adapter_path) != receipt['artifact']['sha256']:
        raise ValueError('source/adapter fingerprints changed')
    adapted = {f'model.diffusion_model.{name}.weight': name for name in manifest['adapter_contract']['modules']}
    changed_elements = changed_matrices = untouched = 0
    with safe_open(str(base_path), framework='pt', device='cpu') as base, \
            safe_open(str(adapter_path), framework='pt', device='cpu') as adapter, \
            safe_open(str(output), framework='pt', device='cpu') as merged:
        if set(base.keys()) != set(merged.keys()):
            raise ValueError('export tensor coverage differs from base')
        if not set(adapted).issubset(base.keys()):
            raise ValueError('contract includes absent base matrices')
        meta = merged.metadata() or {}
        if any(meta.get(key) != value for key, value in (base.metadata() or {}).items() if key != 'llama_lora_merge'):
            raise ValueError('base metadata was lost')
        provenance = json.loads(meta['llama_lora_merge'])
        for key in ('training_kind', 'conditioning_contract', 'dataset_sha256', 'cache_key'):
            if key in manifest and provenance.get(key) != manifest[key]:
                raise ValueError('merge provenance mismatch: ' + key)
        for key, expected in {
            'base_sha256': manifest['base_model_sha256'], 'adapter_sha256': receipt['artifact']['sha256'],
            'encoder_sha256': manifest['encoder_sha256'], 'vae_sha256': manifest['vae_sha256'],
            'rank': config['lora']['rank'], 'alpha': config['lora']['alpha'],
            'merged_modules': len(adapted),
        }.items():
            if provenance.get(key) != expected:
                raise ValueError('merge provenance mismatch: ' + key)
        for key in base.keys():
            before, after = base.get_tensor(key), merged.get_tensor(key)
            if before.dtype != after.dtype or before.shape != after.shape:
                raise ValueError('shape/dtype changed: ' + key)
            if key in adapted:
                name = adapted[key]
                a = adapter.get_tensor(f'diffusion_model.{name}.lora_A.weight').float()
                b = adapter.get_tensor(f'diffusion_model.{name}.lora_B.weight').float()
                delta = (b @ a) * (provenance['scale'] * config['lora']['alpha'] / config['lora']['rank'])
                expected = (before.float() + delta).to(before.dtype)
                if not torch.equal(expected, after):
                    raise ValueError('saved merged matrix differs from expected: ' + key)
                count = torch.count_nonzero(before != after).item()
                changed_matrices += int(count > 0)
                changed_elements += count
                del a, b, delta, expected
            else:
                if not torch.equal(before, after):
                    raise ValueError('unadapted tensor changed: ' + key)
                untouched += 1
            del before, after
        if provenance['scale'] != 0 and changed_elements == 0:
            raise ValueError('all adapter effects were lost when casting to the base dtype')
    return {'output': str(output), 'sha256': sha256(output), 'bytes': output.stat().st_size,
            'verified_adapted_matrices': len(adapted), 'changed_matrices': changed_matrices,
            'changed_elements': changed_elements, 'verified_untouched_tensors': untouched,
            'generation_quality_validated': False, 'performance_validated': False}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'receipt', 'output', 'report'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    report = verify(args.manifest, args.receipt, args.output)
    with args.report.open('x') as stream:
        stream.write(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))
