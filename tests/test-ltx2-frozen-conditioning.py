import importlib.util
import json
from pathlib import Path
import torch
import pytest
from types import SimpleNamespace

spec = importlib.util.spec_from_file_location('ltx_train', Path(__file__).resolve().parents[1] / 'tools/server/ltx2-train.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_metrics_history_and_nonfinite_rejection(tmp_path):
    metrics = {'train/loss': .25, 'train/learning_rate': .001, 'train/step_time': .8}
    module.publish_training_progress(tmp_path, 1, 8, metrics)
    first = json.loads((tmp_path / 'progress.json').read_text())
    assert first['loss'] == .25 and first['step'] == 1
    module.publish_training_progress(tmp_path, 2, 8)
    module.publish_training_progress(tmp_path, 2, 8, dict(metrics, **{'train/loss': .125}))
    history = [json.loads(line) for line in (tmp_path / 'metrics.jsonl').read_text().splitlines()]
    assert [row['step'] for row in history] == [1, 2]
    assert [row['loss'] for row in history] == [.25, .125]
    before = (tmp_path / 'progress.json').read_bytes()
    for invalid in (float('nan'), float('inf'), -1, True):
        with pytest.raises(ValueError, match='invalid training metric'):
            module.publish_training_progress(tmp_path, 3, 8, dict(metrics, **{'train/loss': invalid}))
    assert (tmp_path / 'progress.json').read_bytes() == before
    assert len((tmp_path / 'metrics.jsonl').read_text().splitlines()) == 2


def test_frozen_conditioner_preserves_lora_gradient():
    torch.manual_seed(12)
    conditioner = torch.nn.Linear(3, 4)
    inputs = torch.randn(2, 3)
    before = conditioner(inputs).detach()
    assert module.freeze_conditioner(conditioner) == 16
    features = conditioner(inputs)
    assert torch.equal(before, features)
    assert not features.requires_grad
    adapter = torch.nn.Linear(4, 2)
    adapter(features).square().mean().backward()
    assert adapter.weight.grad is not None and adapter.weight.grad.abs().sum() > 0
    assert all(p.grad is None and not p.requires_grad for p in conditioner.parameters())


def test_sampler_resumes_mid_epoch_without_changing_noise_rng():
    torch.manual_seed(123)
    before = torch.random.get_rng_state().clone()
    sampler = module.ResumeSampler(11, 2, 41)
    full = list(sampler) + list(sampler) + list(sampler)
    # Three optimizer steps, each accumulating two batches of size two.
    resumed = module.ResumeSampler(11, 2, 41, completed_steps=3, accumulation=2)
    actual = list(resumed) + list(resumed)
    assert actual == full[12:]
    assert torch.equal(before, torch.random.get_rng_state())


def test_sampler_epoch_boundary_resume():
    sampler = module.ResumeSampler(4, 1, 424242)
    first, second = list(sampler), list(sampler)
    assert sorted(first) == [0, 1, 2, 3]
    assert list(module.ResumeSampler(4, 1, 424242, completed_steps=4)) == second


def test_cache_validation_rejects_silently_dropped_references(tmp_path):
    sources = {'latents': 'video', 'references_0': 'reference'}
    for directory in sources:
        (tmp_path / directory).mkdir()
        (tmp_path / directory / 'a.pt').touch()
    (tmp_path / 'latents/b.pt').touch()
    dataset = SimpleNamespace(data_sources=sources,
        source_paths={key: tmp_path / key for key in sources},
        sample_files={'video': [Path('a.pt')], 'reference': [Path('a.pt')]})
    with pytest.raises(ValueError, match='incomplete cache coverage'):
        module.validate_cache_coverage(dataset)
    (tmp_path / 'latents/b.pt').unlink()
    module.validate_cache_coverage(dataset, {'a.pt'})
    with pytest.raises(ValueError, match='immutable training manifest'):
        module.validate_cache_coverage(dataset, {'a.pt', 'b.pt'})
