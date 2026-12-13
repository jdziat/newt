import importlib.util
from pathlib import Path
import pytest
import torch

spec = importlib.util.spec_from_file_location('merge', Path(__file__).resolve().parents[1] / 'tools/server/ltx2-merge.py')
merge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(merge)


def test_rank_alpha_scale_and_identity():
    w = torch.tensor([[1., 2.], [3., 4.]])
    a = torch.tensor([[2., 3.]])
    b = torch.tensor([[4.], [5.]])
    assert torch.equal(merge.merge_matrix(w, a, b, 2, 0.5), torch.tensor([[9., 14.], [13., 19.]]))
    assert torch.equal(merge.merge_matrix(w, a, b, 2, 0), w)
    assert torch.equal(w, torch.tensor([[1., 2.], [3., 4.]]))


def test_invalid_scale_and_shapes():
    w = torch.ones(2, 2)
    with pytest.raises(ValueError):
        merge.merge_matrix(w, torch.ones(1, 3), torch.ones(2, 1), 1, 1)
    with pytest.raises(ValueError):
        merge.merge_matrix(w, torch.ones(1, 2), torch.ones(2, 1), 1, float('nan'))


@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_export_preserves_metadata_and_unadapted_weights(tmp_path, dtype):
    import hashlib
    import json
    from safetensors.torch import save_file, load_file
    from safetensors import safe_open
    import yaml
    job = tmp_path / 'job'
    job.mkdir()
    base = tmp_path / 'base.safetensors'
    key = 'model.diffusion_model.transformer_blocks.0.attn1.to_q.weight'
    save_file({key: torch.tensor([[1., 2.], [3., 4.]], dtype=dtype), 'unchanged': torch.tensor([7.])},
              base, metadata={'config': '{"transformer":{}}', 'model_version': '2.5.0'})
    adapter = job / 'adapter.safetensors'
    prefix = 'diffusion_model.transformer_blocks.0.attn1.to_q.'
    save_file({prefix + 'lora_A.weight': torch.tensor([[2., 3.]]),
               prefix + 'lora_B.weight': torch.tensor([[4.], [5.]])}, adapter)
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    original_hash = digest(base)
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({
        'training_kind': 'still_image_reference',
        'conditioning_contract': {'kind': 'reference', 'reference_count': 1},
        'dataset_sha256': 'd' * 64, 'cache_key': 'c' * 64,
        'component_files': {'base': str(base), 'encoder': str(base), 'vae': str(base)},
        'base_model_sha256': original_hash, 'encoder_sha256': original_hash, 'vae_sha256': original_hash,
        'adapter_contract': {'rank': 1, 'expected_step': 8, 'modules': {
            'transformer_blocks.0.attn1.to_q': {'input_features': 2, 'output_features': 2}}}}))
    receipt = job / 'state.json'
    receipt.write_text(json.dumps({'status': 'complete', 'manifest': str(manifest),
                                   'artifact': {'path': str(adapter), 'sha256': digest(adapter)}}))
    config = job / 'training_config.yaml'
    config.write_text(yaml.dump({'model': {'training_mode': 'lora', 'model_path': str(base)},
                                'lora': {'rank': 1, 'alpha': 2}, 'output_dir': str(job),
                                'validation': {'video_dims': (384, 384, 1)}}))
    output = tmp_path / 'merged.safetensors'
    merge.export(manifest, receipt, config, output, 0.5)
    # Detach from the file mapping before corruption tests rewrite its header.
    result = {key: tensor.clone() for key, tensor in load_file(output).items()}
    assert result[key].dtype == dtype
    assert torch.equal(result[key], torch.tensor([[9., 14.], [13., 19.]]))
    assert torch.equal(result['unchanged'], torch.tensor([7.]))
    assert digest(base) == original_hash
    with safe_open(output, framework='pt') as opened:
        assert opened.metadata()['model_version'] == '2.5.0'
        assert json.loads(opened.metadata()['llama_lora_merge'])['adapter_sha256'] == digest(adapter)
        assert json.loads(opened.metadata()['llama_lora_merge'])['conditioning_contract'] == {
            'kind': 'reference', 'reference_count': 1}
    with pytest.raises(FileExistsError):
        merge.export(manifest, receipt, config, output, 0.5)
    verification_spec = importlib.util.spec_from_file_location('verify_merge',
        Path(__file__).resolve().parents[1] / 'tools/server/ltx2-verify-merge.py')
    verifier = importlib.util.module_from_spec(verification_spec)
    verification_spec.loader.exec_module(verifier)
    report = verifier.verify(manifest, receipt, output)
    assert report['verified_adapted_matrices'] == 1
    assert report['verified_untouched_tensors'] == 1
    assert report['changed_elements'] == 4
    with safe_open(output, framework='pt') as opened:
        metadata = opened.metadata()
    wrong_metadata = dict(metadata)
    provenance = json.loads(wrong_metadata['llama_lora_merge'])
    provenance['conditioning_contract'] = {'kind': 'text_only'}
    wrong_metadata['llama_lora_merge'] = json.dumps(provenance)
    save_file(result, output, metadata=wrong_metadata)
    with pytest.raises(ValueError, match='merge provenance mismatch: conditioning_contract'):
        verifier.verify(manifest, receipt, output)
    result['unchanged'] = torch.tensor([8.])
    save_file(result, output, metadata=metadata)
    with pytest.raises(ValueError, match='unadapted tensor changed'):
        verifier.verify(manifest, receipt, output)


def test_archived_config_rejects_python_execution_tags(tmp_path):
    import yaml
    config = tmp_path / 'config.yaml'
    config.write_text('!!python/object/apply:builtins.sum [[1, 2]]')
    with pytest.raises(yaml.constructor.ConstructorError):
        merge.load_archived_config(config)
