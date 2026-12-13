#!/usr/bin/env python3
"""Check real reference VAE caches through pinned upstream input/loss preparation.

This does not load the transformer or claim learned identity/motion quality.
Run in the qualified LTX environment with freshly encoded reference caches and
an appearance job containing matching, previously verified target/text caches.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import default_collate
from ltx_trainer.training_strategies.flexible import FlexibleStrategy, FlexibleStrategyConfig
from ltx_trainer.timestep_samplers import UniformTimestepSampler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-job', type=Path, required=True)
    parser.add_argument('--target-job', type=Path, required=True)
    args = parser.parse_args()
    ref_job, target_job = args.reference_job, args.target_job
    ref_config = json.loads((ref_job / 'config.json').read_text())
    target_config = json.loads((target_job / 'config.json').read_text())
    ref_manifest = json.loads((ref_job / 'worker-manifest.json').read_text())
    target_manifest = json.loads((target_job / 'worker-manifest.json').read_text())
    for key in ('base_model_sha256', 'encoder_sha256', 'vae_sha256'):
        assert ref_manifest[key] == target_manifest[key], 'component mismatch: ' + key
    rows = json.loads((ref_job / 'train.json').read_text())
    assert rows == json.loads((target_job / 'train.json').read_text()), 'target association differs'
    ref_cache = Path(ref_config['data']['preprocessed_data_root'])
    target_cache = Path(target_config['data']['preprocessed_data_root'])
    config = FlexibleStrategyConfig(**ref_config['training_strategy'])
    strategy = FlexibleStrategy(config)
    sampler = UniformTimestepSampler()
    reference_names = [condition.latents_dir for condition in config.video.conditions]
    assert reference_names
    expected = {str(Path(row['video']).with_suffix('.pt')) for row in rows}
    for name in reference_names:
        actual = {str(path.relative_to(ref_cache / name)) for path in (ref_cache / name).rglob('*.pt')}
        assert actual == expected, 'reference cache target coverage mismatch'
    samples = []
    for row in rows:
        relative = Path(row['video']).with_suffix('.pt')
        def read(path):
            return torch.load(path, map_location='cpu', weights_only=True)
        sample = {'video_latents': read(target_cache / 'latents' / relative),
                  'conditions': read(target_cache / 'conditions' / relative)}
        sample.update({name: read(ref_cache / name / relative) for name in reference_names})
        batch = default_collate([sample])
        inputs = strategy.prepare_training_inputs(batch, sampler)
        target_tokens = strategy._video_patchifier.patchify(batch['video_latents']['latents']).shape[1]
        # Upstream prepends each reference; the final config entry comes first.
        clean = torch.cat([strategy._video_patchifier.patchify(batch[name]['latents'])
                           for name in reversed(reference_names)], dim=1)
        reference_tokens = clean.shape[1]
        assert inputs.video.latent.shape[1] == reference_tokens + target_tokens
        assert torch.equal(inputs.video.latent[:, :reference_tokens], clean)
        assert not inputs.video_loss_mask[:, :reference_tokens].any()
        assert inputs.video_loss_mask[:, reference_tokens:].all()
        assert torch.count_nonzero(inputs.video.timesteps[:, :reference_tokens]) == 0
        assert torch.isfinite(inputs.video.latent).all()
        # The model predicts every input token; targets contain only the target
        # suffix. Giving compute_loss a target-only prediction would not test
        # reference exclusion at all.
        prediction = torch.zeros_like(inputs.video.latent, requires_grad=True)
        loss = strategy.compute_loss(prediction, None, inputs).mean()
        assert torch.isfinite(loss) and loss > 0
        loss.backward()
        assert torch.count_nonzero(prediction.grad[:, :reference_tokens]) == 0
        assert torch.count_nonzero(prediction.grad[:, reference_tokens:]) > 0
        samples.append({'target': row['video'], 'reference_tokens': reference_tokens,
                        'target_tokens': target_tokens, 'loss': loss.item(),
                        'clean_reference': True, 'reference_loss_gradient_zero': True,
                        'target_loss_gradient_nonzero': True})
    report = {'samples': samples, 'transformer_training_validated': False,
              'inference_quality_validated': False, 'reference_cache_coverage_valid': True}
    (ref_job / 'reference-contract-validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
