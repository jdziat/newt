import importlib.util
from pathlib import Path

import pytest
import torch

spec = importlib.util.spec_from_file_location('keyframe_strategy',
    Path(__file__).resolve().parents[1] / 'tools/server/ltx2-keyframe-strategy.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_causal_snap_and_rejections():
    points = module.resolve_anchors([{'timestamp': 1., 'latents_dir': 'a'},
                                     {'frame': 0, 'latents_dir': 'b'}], 33, 24, 8)
    assert [(p['resolved_frame'], p['latent_frame'], p['effective_frame']) for p in points] == [(0, 0, 0), (24, 3, 17)]
    for anchors in ([{'frame': 33, 'latents_dir': 'a'}],
                    [{'timestamp': float('inf'), 'latents_dir': 'a'}],
                    [{'frame': True, 'latents_dir': 'a'}],
                    [{'frame': 0, 'timestamp': 0, 'latents_dir': 'a'}],
                    [{'frame': 1, 'latents_dir': 'a'}, {'frame': 8, 'latents_dir': 'b'}]):
        with pytest.raises(ValueError):
            module.resolve_anchors(anchors, 33, 24, 8)


def setup_strategy(frames=33):
    pytest.importorskip('ltx_trainer')
    from ltx_trainer.training_strategies.flexible import FlexibleStrategyConfig
    from ltx_core.types import SpatioTemporalScaleFactors
    conditions = [{'type': 'reference', 'latents_dir': key, 'probability': 1.}
                  for key in ('identity', 'start', 'anchor')]
    config = FlexibleStrategyConfig(name='flexible', video={'is_generated': True,
        'latents_dir': 'latents', 'conditions': conditions}, audio=None)
    anchors = [{'frame': 0, 'latents_dir': 'start'}, {'frame': 24, 'latents_dir': 'anchor'}]
    if frames == 1:
        anchors = anchors[:1]
        config.video.conditions = config.video.conditions[:2]
    strategy = module.make_strategy(config, anchors, frames, 24, SpatioTemporalScaleFactors.default())
    def latent(n, value):
        return {'latents': torch.full((1, 128, n, 2, 2), value), 'num_frames': torch.tensor([n]),
                'height': torch.tensor([2]), 'width': torch.tensor([2]), 'fps': torch.tensor([24.])}
    batch = {'video_latents': latent(1 + (frames-1)//8, .5), 'identity': latent(1, 2.),
             'start': latent(1, 3.), 'anchor': latent(1, 4.),
             'conditions': {'video_prompt_embeds': torch.zeros(1, 2, 4096),
                            'prompt_attention_mask': torch.ones(1, 2)}}
    return strategy, batch


def test_upstream_keyframe_layout_positions_and_loss():
    strategy, batch = setup_strategy()
    from ltx_trainer.timestep_samplers import UniformTimestepSampler
    inputs = strategy.prepare_training_inputs(batch, UniformTimestepSampler())
    # Four identity prefix tokens, 20 target tokens, four timestamped tail tokens.
    assert inputs.video.latent.shape == (1, 28, 128)
    assert (inputs.video.latent[:, :4] == 2).all()
    assert (inputs.video.latent[:, 4:8] == 3).all()
    assert (inputs.video.latent[:, -4:] == 4).all()
    assert not inputs.video_loss_mask[:, :8].any()
    assert inputs.video_loss_mask[:, 8:24].all()
    assert not inputs.video_loss_mask[:, 24:].any()
    assert not inputs.video.keyframes_mask[:, :24].any()
    assert inputs.video.keyframes_mask[:, 24:].all()
    assert (inputs.video.timesteps[:, :8] == 0).all()
    assert (inputs.video.timesteps[:, 24:] == 0).all()
    assert torch.allclose(inputs.video.positions[:, 0, 24:, 0], torch.full((1,4), 17/24))
    assert torch.allclose(inputs.video.positions[:, 0, 24:, 1], torch.full((1,4), 18/24))
    prediction = torch.zeros_like(inputs.video.latent, requires_grad=True)
    loss = strategy.compute_loss(prediction, None, inputs).mean()
    loss.backward()
    assert torch.isfinite(loss) and loss > 0
    assert not prediction.grad[:, :8].any() and not prediction.grad[:, 24:].any()
    assert prediction.grad[:, 8:24].abs().sum() > 0
    # The actual upstream marker implementation must touch only appended tokens.
    from ltx_core.model.transformer.transformer_args import apply_keyframes_absolute_embedding
    marked = apply_keyframes_absolute_embedding(torch.zeros(1,28,4), inputs.video.keyframes_mask,
                                                lambda: torch.ones(1,4))
    assert not marked[:, :24].any() and (marked[:, 24:] == 1).all()


def test_upstream_rejects_all_conditioned_target():
    strategy, batch = setup_strategy(frames=1)
    from ltx_trainer.timestep_samplers import UniformTimestepSampler
    with pytest.raises(ValueError, match='no generated target tokens'):
        strategy.prepare_training_inputs(batch, UniformTimestepSampler())


def test_upstream_rejects_wrong_frame_cache_geometry():
    strategy, batch = setup_strategy()
    batch['anchor']['num_frames'] = torch.tensor([2])
    from ltx_trainer.timestep_samplers import UniformTimestepSampler
    with pytest.raises(ValueError, match='one finite frame'):
        strategy.prepare_training_inputs(batch, UniformTimestepSampler())
