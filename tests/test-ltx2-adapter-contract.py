"""Test coverage derivation independently from expensive checkpoint hashing."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

path = Path(__file__).resolve().parents[1] / 'tools/server/ltx2-adapter-contract.py'
spec = importlib.util.spec_from_file_location('ltx_contract', path)
contract = importlib.util.module_from_spec(spec)
spec.loader.exec_module(contract)


def checkpoint(tmp_path, missing=False):
    tensors = {f'model.diffusion_model.transformer_blocks.{i}.attn1.to_q.weight': torch.ones(4, 3)
               for i in range(2)}
    tensors['model.diffusion_model.transformer_blocks.0.audio_attn1.to_q.weight'] = torch.ones(8, 6)
    if missing:
        del tensors['model.diffusion_model.transformer_blocks.1.attn1.to_q.weight']
    path = tmp_path / 'base.safetensors'
    save_file(tensors, path, metadata={'model_version': '2.5.0', 'config': json.dumps({'transformer': {'num_layers': 2}})})
    return path


def test_exact_video_targets_and_dimensions(tmp_path):
    modules = contract.derive_modules(checkpoint(tmp_path), ['attn1.to_q'])
    assert len(modules) == 2
    assert all('audio' not in name for name in modules)
    assert modules['transformer_blocks.1.attn1.to_q'] == {'input_features': 3, 'output_features': 4}


def test_missing_layer_rejected(tmp_path):
    with pytest.raises(ValueError, match='incomplete layer coverage'):
        contract.derive_modules(checkpoint(tmp_path, missing=True), ['attn1.to_q'])


def test_unmatched_target_rejected(tmp_path):
    with pytest.raises(ValueError, match='incomplete layer coverage'):
        contract.derive_modules(checkpoint(tmp_path), ['attn2.to_q'])
