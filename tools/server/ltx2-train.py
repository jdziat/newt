#!/usr/bin/env python3
"""Llama's pinned upstream LTX trainer entry point.

The embedding processor is frozen conditioning, not part of the LoRA optimizer.
Upstream currently leaves its parameters requiring gradients, retaining a large
unused backward graph and accumulating gradients that are never stepped.
"""
import argparse
import importlib.util
import json
import math
import os
from pathlib import Path
import time


def publish_training_progress(root, step, total_steps, metrics=None):
    record = {'step': step, 'total_steps': total_steps, 'updated_at': time.time()}
    if metrics is not None:
        for field, source in (('loss', 'train/loss'), ('learning_rate', 'train/learning_rate'),
                              ('step_time_seconds', 'train/step_time')):
            value = metrics[source]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('invalid training metric: ' + field)
            record[field] = value
        # Append only optimizer-step metrics; callback snapshots are not history.
        with (Path(root) / 'metrics.jsonl').open('a') as history:
            history.write(json.dumps(record, allow_nan=False) + '\n')
            history.flush()
            os.fsync(history.fileno())
    path = Path(root) / 'progress.json'
    temporary = path.with_suffix('.tmp')
    with temporary.open('w') as stream:
        json.dump(record, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def freeze_conditioner(module):
    module.requires_grad_(False)
    module.eval()
    return sum(parameter.numel() for parameter in module.parameters())


class ResumeSampler:
    """Single-process epoch permutation indexed by completed optimizer steps.

    Sampling uses its own RNG, so constructing a loader on resume cannot change
    diffusion-noise RNG state. Partial epochs resume at the next unused batch.
    """
    def __init__(self, size, batch_size, seed, completed_steps=0, accumulation=1):
        if min(size, batch_size, accumulation) <= 0 or completed_steps < 0:
            raise ValueError('invalid sampler geometry')
        self.usable = size // batch_size * batch_size
        if not self.usable:
            raise ValueError('dataset has no complete batch')
        self.size, self.seed = size, seed
        consumed = completed_steps * accumulation
        self.epoch, batch_offset = divmod(consumed, self.usable // batch_size)
        self.offset = batch_offset * batch_size

    def __iter__(self):
        import torch
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        indices = torch.randperm(self.size, generator=generator).tolist()
        offset = self.offset
        self.epoch += 1
        self.offset = 0
        return iter(indices[offset:self.usable])

    def __len__(self):
        return self.usable - self.offset


def make_resume_loader(config, completed_steps=0):
    import torch
    from torch.utils.data import DataLoader
    from ltx_trainer.datasets import PrecomputedDataset
    dataset = PrecomputedDataset(config.data.preprocessed_data_root,
                                 data_sources=config.training_strategy.get_data_sources())
    expected_path = Path(config.output_dir) / 'train.json'
    expected = None
    if expected_path.is_file():
        expected = {str(Path(row['video']).with_suffix('.pt')) for row in json.loads(expected_path.read_text())}
    validate_cache_coverage(dataset, expected)
    sampler = ResumeSampler(len(dataset), config.optimization.batch_size, config.seed,
                            completed_steps, config.optimization.gradient_accumulation_steps)
    loader = DataLoader(dataset, batch_size=config.optimization.batch_size,
                        sampler=sampler, drop_last=True,
                        num_workers=config.data.num_dataloader_workers,
                        generator=torch.Generator().manual_seed(config.seed))
    return dataset, loader


def validate_cache_coverage(dataset, expected=None):
    """Upstream skips unpaired files; a service job must reject that loss of data."""
    for directory, output_key in dataset.data_sources.items():
        root = dataset.source_paths[directory]
        discovered = {str(path.relative_to(root)) for path in root.rglob('*.pt')}
        loaded = {str(path) for path in dataset.sample_files[output_key]}
        if not loaded or discovered != loaded:
            raise ValueError(f'incomplete cache coverage in {directory}: '
                             f'{len(loaded)} paired of {len(discovered)} cached samples')
        if expected is not None and loaded != expected:
            raise ValueError(f'cache coverage in {directory} does not match the immutable training manifest')


def main():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    import yaml
    from ltx_trainer.config import LtxTrainerConfig
    from ltx_trainer.trainer import LtxvTrainer

    class LlamaLtxTrainer(LtxvTrainer):
        def _log_metrics(self, metrics):
            super()._log_metrics(metrics)
            if 'train/global_step' in metrics:
                publish_training_progress(self._config.output_dir, metrics['train/global_step'],
                                          self._config.optimization.steps, metrics)

        def _load_lora_checkpoint(self, checkpoint_path):
            super()._load_lora_checkpoint(checkpoint_path)
            from safetensors.torch import load_file
            expected = load_file(checkpoint_path)
            parameters = dict(self._transformer.get_base_model().named_parameters())
            for key, value in expected.items():
                name = key.removeprefix('diffusion_model.').replace('.lora_A.weight', '.lora_A.default.weight').replace('.lora_B.weight', '.lora_B.default.weight')
                actual = parameters.get(name)
                if actual is None or not torch.equal(actual.detach().cpu(), value):
                    raise ValueError('resume checkpoint did not load exactly: ' + key)
            print(f'Llama: verified exact loading of {len(expected)} adapter tensors', flush=True)

        def _restore_training_state(self, state):
            restored = super()._restore_training_state(state)
            self._llama_resume_step = state.global_step if restored else 0
            return restored

        def _init_dataloader(self):
            import torch
            from torch.utils.data import DataLoader
            from ltx_trainer.datasets import PrecomputedDataset
            if self._accelerator.num_processes != 1:
                raise ValueError('Llama deterministic resume currently requires one training process')
            self._dataset, loader = make_resume_loader(self._config, getattr(self, '_llama_resume_step', 0))
            self._dataloader = self._accelerator.prepare(loader)

        def _load_models(self):
            manifest_path = Path(self._config.output_dir) / 'worker-manifest.json'
            contract = json.loads(manifest_path.read_text()).get('conditioning_contract', {}) if manifest_path.exists() else {}
            keyframes = contract.get('kind') == 'timestamped_keyframes'
            if keyframes:
                spec = importlib.util.spec_from_file_location('ltx_keyframe_strategy',
                    Path(__file__).with_name('ltx2-keyframe-strategy.py'))
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                self._training_strategy = module.make_strategy(self._config.training_strategy,
                    contract['anchors'], contract['frames'], contract['fps'], self._training_strategy.video_scale_factors)
            super()._load_models()
            if keyframes:
                model = self._transformer.get_base_model()
                if not model.supports_keyframes_abs_pos_embedding:
                    raise ValueError('timestamped keyframes require a loaded, trained keyframe embedding')
            count = freeze_conditioner(self._embeddings_processor)
            print(f'Llama: froze {count} conditioning parameters outside the LoRA optimizer', flush=True)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--disable-progress-bars', action='store_true')
    parser.add_argument('--check-data', action='store_true')
    args = parser.parse_args()
    config = LtxTrainerConfig(**yaml.safe_load(args.config.read_text()))
    if args.check_data:
        dataset, loader = make_resume_loader(config)
        print(f'Data preflight: {len(dataset)} samples, {len(loader)} batches')
        return
    trainer = LlamaLtxTrainer(config)
    # The pinned upstream metrics hook runs once per completed optimizer step,
    # with that step's loss. Publish counts and metrics together so consumers
    # cannot accidentally associate the preceding step's loss with a new count.
    trainer.train(disable_progress_bars=args.disable_progress_bars)


if __name__ == '__main__':
    main()
