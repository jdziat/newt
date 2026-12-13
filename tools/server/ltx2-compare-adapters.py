#!/usr/bin/env python3
"""Compare actual LTX adapter tensors for resume/equivalence validation."""
import argparse
import json
import math
from pathlib import Path

import torch
from safetensors import safe_open


def compare(expected, actual):
    with safe_open(str(expected), framework='pt', device='cpu') as left, safe_open(str(actual), framework='pt', device='cpu') as right:
        if set(left.keys()) != set(right.keys()):
            raise ValueError('adapter tensor keys differ')
        if not left.keys():
            raise ValueError('empty adapters')
        mismatches = []
        squared_error = 0.0
        squared_reference = 0.0
        maximum = 0.0
        for key in left.keys():
            a, b = left.get_tensor(key), right.get_tensor(key)
            if a.shape != b.shape or a.dtype != b.dtype:
                raise ValueError('adapter shape/dtype differs: ' + key)
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError('nonfinite adapter tensor: ' + key)
            if not torch.equal(a, b):
                delta = a.double() - b.double()
                peak = delta.abs().max().item()
                mismatches.append({'tensor': key, 'max_abs_error': peak})
                maximum = max(maximum, peak)
                squared_error += delta.square().sum().item()
            squared_reference += a.double().square().sum().item()
        return {'expected': str(expected), 'actual': str(actual), 'tensor_count': len(left.keys()),
                'exact_match': not mismatches, 'mismatched_tensors': len(mismatches),
                'max_abs_error': maximum, 'l2_error': math.sqrt(squared_error),
                'relative_l2_error': math.sqrt(squared_error / squared_reference) if squared_reference else None,
                'differences': mismatches}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--expected', type=Path, required=True)
    parser.add_argument('--actual', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.expected, args.actual)
    with args.out.open('x') as stream:
        stream.write(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k != 'differences'}))
    raise SystemExit(0 if result['exact_match'] else 1)
