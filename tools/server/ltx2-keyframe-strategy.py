"""Internal timestamped-frame strategy matching Llama's native token layout.

The planner must supply verified, independently encoded single-frame caches.
This does not enable the public keyframe-training recipe by itself.
"""
from dataclasses import replace
import math

import torch


def resolve_anchors(anchors, frames, fps, compression):
    if type(frames) is not int or frames < 1 or type(compression) is not int or compression < 1 or \
            type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise ValueError('invalid keyframe geometry')
    if not isinstance(anchors, list) or not 1 <= len(anchors) <= 4:
        raise ValueError('expected one to four keyframes')
    result, slots, directories = [], set(), set()
    for anchor in anchors:
        if ('frame' in anchor) == ('timestamp' in anchor):
            raise ValueError('keyframe needs exactly one frame or timestamp')
        if 'frame' in anchor:
            frame = anchor['frame']
            if type(frame) is not int:
                raise ValueError('keyframe frame must be an integer')
        else:
            seconds = anchor['timestamp']
            if type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0 or \
                    not math.isfinite(seconds * fps):
                raise ValueError('invalid keyframe timestamp')
            frame = math.floor(seconds * fps + .5)
        if not 0 <= frame < frames:
            raise ValueError('keyframe outside target clip')
        slot = 0 if frame == 0 else 1 + (frame - 1) // compression
        if slot in slots:
            raise ValueError('keyframes collide in the same latent frame')
        directory = anchor.get('latents_dir')
        if not isinstance(directory, str) or not directory or directory in directories:
            raise ValueError('keyframes require distinct cache sources')
        slots.add(slot)
        directories.add(directory)
        result.append(dict(anchor, resolved_frame=frame, latent_frame=slot,
                           effective_frame=0 if slot == 0 else 1 + (slot - 1) * compression))
    return sorted(result, key=lambda item: item['latent_frame'])


def make_strategy(config, anchors, frames, fps, scale_factors):
    from ltx_trainer.training_strategies.flexible import FlexibleStrategy, ReferenceConditionConfig
    points = resolve_anchors(anchors, frames, fps, scale_factors.time)
    directories = {point['latents_dir'] for point in points}
    sources = {condition.latents_dir for condition in config.video.conditions
               if isinstance(condition, ReferenceConditionConfig) and condition.probability == 1}
    if not directories.issubset(sources) or config.audio is not None:
        raise ValueError('keyframe caches require video-only probability-one reference sources')

    class KeyframeStrategy(FlexibleStrategy):
        def _apply_reference_condition(self, **kwargs):
            if kwargs['config'].latents_dir in directories:
                # The stock reference path prepends tokens at time zero. These
                # sources instead become a frame-zero pin or timestamped tail.
                return tuple(kwargs[key] for key in ('noisy_latents', 'positions', 'timesteps', 'loss_mask', 'targets'))
            return super()._apply_reference_condition(**kwargs)

        def prepare_training_inputs(self, batch, timestep_sampler):
            inputs = super().prepare_training_inputs(batch, timestep_sampler)
            video = inputs.video
            target = self._patchify_latent_data(batch['video_latents'], 'video')
            expected_frames = 1 + (frames - 1) // scale_factors.time
            if target.num_frames != expected_frames or target.fps != fps:
                raise ValueError('target cache timeline differs from keyframe contract')
            frame_tokens = target.height * target.width
            target_start = video.latent.shape[1] - inputs.video_targets.shape[1]
            latent, times, positions = video.latent.clone(), video.timesteps.clone(), video.positions
            mask = inputs.video_loss_mask.clone()
            marker = torch.zeros_like(times).unsqueeze(-1)
            for point in points:
                cache = self._patchify_latent_data(batch[point['latents_dir']], 'video')
                clean = cache.latents
                if cache.num_frames != 1 or (cache.height, cache.width) != (target.height, target.width) or \
                        clean.shape != (latent.shape[0], frame_tokens, latent.shape[2]) or not torch.isfinite(clean).all():
                    raise ValueError('keyframe cache must be one finite frame matching the target geometry')
                if point['latent_frame'] == 0:
                    stop = target_start + frame_tokens
                    latent[:, target_start:stop] = clean
                    times[:, target_start:stop] = 0
                    mask[:, target_start:stop] = False
                    continue
                pos = self._get_video_positions(1, target.height, target.width, latent.shape[0], fps, latent.device)
                pos[:, 0] += point['effective_frame'] / fps
                latent = torch.cat([latent, clean], dim=1)
                positions = torch.cat([positions, pos], dim=2)
                times = torch.cat([times, times.new_zeros(times.shape[0], frame_tokens)], dim=1)
                mask = torch.cat([mask, mask.new_zeros(mask.shape[0], frame_tokens)], dim=1)
                marker = torch.cat([marker, marker.new_ones(marker.shape[0], frame_tokens, 1)], dim=1)
            if not mask.any(dim=1).all():
                raise ValueError('keyframe conditioning leaves no generated target tokens')
            return replace(inputs, video=replace(video, latent=latent, timesteps=times,
                           positions=positions, keyframes_mask=marker), video_loss_mask=mask)

        def compute_loss(self, video_pred, audio_pred, inputs):
            # Remove the appended tail before upstream removes reference prefixes.
            tail = int(inputs.video.keyframes_mask[0].sum().item())
            head = inputs.video.latent.shape[1] - tail
            return super().compute_loss(video_pred[:, :head], audio_pred,
                replace(inputs, video_loss_mask=inputs.video_loss_mask[:, :head]))

        def get_checkpoint_metadata(self):
            return {**super().get_checkpoint_metadata(), 'llama_keyframe_contract': {
                'version': 1, 'frames': frames, 'fps': fps, 'anchors': points,
                'frame_zero': 'pinned_unmarked', 'later_frames': 'appended_marked'}}

    strategy = KeyframeStrategy(config)
    strategy.video_scale_factors = scale_factors
    return strategy
