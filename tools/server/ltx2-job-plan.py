#!/usr/bin/env python3
"""Prepare immutable inputs and argv for an administrator-selected LTX recipe.

Internal service helper: the profile is administrator-owned, never HTTP input.
This prepares work; it neither acquires a GPU lease nor executes the commands.
Reference mapping is available for explicit administrator experimental testing;
timestamped keyframe training still requires its own qualified data mapping.
"""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path
import re

from PIL import Image, ImageOps

REVISION = 'a95ab856bf29407b6b066ede0abe1846050db56c'
HASH_KEYS = ('base_model_sha256', 'encoder_sha256', 'vae_sha256')
TARGETS = [f'{attention}.{projection}' for attention in ('attn1', 'attn2')
           for projection in ('to_q', 'to_k', 'to_v', 'to_out.0')]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,128}', value):
        raise ValueError('invalid immutable record ID')
    return value


def read_record(root, record_id, filename):
    directory = root / identifier(record_id)
    path = directory / filename
    if directory.is_symlink() or path.is_symlink() or not path.is_file():
        raise ValueError('record missing or symlinked: ' + record_id)
    return path.read_bytes()


def integer(request, key, default, low, high):
    value = request.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'{key} must be an integer in [{low}, {high}]')
    return value


def prepare(models_dir, job_root, profile, request):
    allowed = {'dataset_id', 'steps', 'rank', 'learning_rate', 'seed', 'width', 'height', 'checkpoint_interval'}
    if not isinstance(request, dict) or set(request) - allowed:
        raise ValueError('unknown job fields; commands, paths and trainer overrides are not accepted')
    if profile.get('upstream_revision') != REVISION:
        raise ValueError('recipe requires the pinned upstream revision')
    dataset_id = identifier(request.get('dataset_id'))
    store = Path(models_dir) / 'training/ltx2'
    dataset = json.loads(read_record(store / 'datasets', dataset_id, 'manifest.json'))
    if dataset.get('schema_version') != 1 or dataset.get('id') != dataset_id:
        raise ValueError('unsupported or mismatched dataset manifest')
    manifest = json.loads(Path(profile['worker_manifest']).read_text())
    for key in HASH_KEYS:
        if not re.fullmatch('[0-9a-f]{64}', manifest.get(key, '')) or dataset.get(key) != manifest[key]:
            raise ValueError('dataset/recipe provenance mismatch: ' + key)
    reference_ids = dataset.get('reference_ids', [])
    if not isinstance(reference_ids, list) or len(reference_ids) > 4 or any(not isinstance(x, str) for x in reference_ids):
        raise ValueError('reference_ids must contain at most four asset IDs')
    if len(set(reference_ids)) != len(reference_ids):
        raise ValueError('duplicate reference asset ID')
    if dataset.get('conditioning') or (reference_ids and not profile.get('enable_experimental_reference_training', False)):
        raise ValueError('reference/keyframe training requires a qualified conditioning recipe')
    if dataset.get('frames') != 1:
        raise ValueError('this appearance recipe requires single-frame targets; it does not train motion')
    if not dataset.get('targets'):
        raise ValueError('dataset has no training targets')
    rank = integer(request, 'rank', 4, 1, 128)
    steps = integer(request, 'steps', 8, 1, 100000)
    seed = integer(request, 'seed', 424242, 0, 2**32 - 1)
    width = integer(request, 'width', 384, 64, 2048)
    height = integer(request, 'height', 384, 64, 2048)
    interval = integer(request, 'checkpoint_interval', min(steps, 100), 1, steps)
    if width % 32 or height % 32:
        raise ValueError('width and height must be multiples of 32')
    lr = request.get('learning_rate', 0.0001)
    if type(lr) not in (int, float) or not math.isfinite(lr) or not 0 < lr <= 0.01:
        raise ValueError('learning_rate must be finite and in (0, 0.01]')

    # Validate all inputs before reserving a job. Copy verified bytes rather than
    # passing client URIs or mutable store paths to the upstream data loader.
    media, rows, pixel_splits = {}, {'targets': [], 'evaluation': [], 'references': []}, {}
    inventory = []
    for split, expected_role in (('targets', 4), ('evaluation', 2), ('references', 0)):
        entries = [{'asset_id': aid, 'caption': ''} for aid in reference_ids] if split == 'references' else dataset.get(split, [])
        for entry in entries:
            asset_id = identifier(entry.get('asset_id'))
            meta = json.loads(read_record(store / 'assets', asset_id, 'metadata.json'))
            if meta.get('id') != asset_id or meta.get('role') != expected_role:
                raise ValueError('asset role or ID mismatch: ' + asset_id)
            if any(meta.get(key) != dataset[key] for key in HASH_KEYS):
                raise ValueError('asset provenance mismatch: ' + asset_id)
            payload = read_record(store / 'assets', asset_id, 'payload')
            if digest(payload) != meta.get('sha256'):
                raise ValueError('asset fingerprint mismatch: ' + asset_id)
            caption = entry.get('caption')
            if not isinstance(caption, str) or (split != 'references' and not caption.strip()):
                raise ValueError('every target/evaluation sample requires a caption')
            with Image.open(io.BytesIO(payload)) as image:
                if image.width * image.height > 16777216 or getattr(image, 'n_frames', 1) != 1:
                    raise ValueError('appearance asset must be one image of at most 16 megapixels')
                rgb = ImageOps.exif_transpose(image).convert('RGB')
                pixels = digest(f'{rgb.width}x{rgb.height}:'.encode() + rgb.tobytes())
                buffer = io.BytesIO()
                rgb.save(buffer, format='PNG')
            if pixels in pixel_splits and pixel_splits[pixels] != split and \
                    (pixel_splits[pixels] == 'evaluation' or split == 'evaluation'):
                raise ValueError('identical decoded image crosses training/evaluation split')
            if split == 'references' and pixel_splits.get(pixels) == 'references':
                raise ValueError('duplicate decoded reference image')
            pixel_splits[pixels] = split
            # The caption processor names outputs from the media path. Different
            # captions for the same pixels must not overwrite each other's cache.
            filename = digest(canonical({'pixels': pixels, 'caption': caption})) + '.png'
            media[filename] = buffer.getvalue()
            rows[split].append({'video': 'media/' + filename, 'caption': caption})
            inventory.append({'asset_id': asset_id, 'sha256': meta['sha256'],
                              'pixel_sha256': pixels, 'split': split, 'caption': caption})
    cache_identity = {'schema_version': 1, 'upstream_revision': REVISION,
                      'components': {key: dataset[key] for key in HASH_KEYS},
                      'dataset': dataset, 'assets': inventory,
                      'geometry': [width, height, 1], 'reshape_mode': 'center',
                      'caption_options': {'remove_llm_prefixes': False}, 'training_kind': 'still_image_appearance'}
    if reference_ids:
        cache_identity['training_kind'] = 'still_image_reference'
        cache_identity['reference_policy'] = {'probability': 1.0, 'loss': 'excluded', 'positions': 'intrinsic'}
    cache_key = digest(canonical(cache_identity))
    job_root = Path(job_root).absolute()
    cache = job_root / 'cache' / cache_key
    files = manifest['component_files']
    # Build a narrow, known-good config instead of accepting arbitrary upstream
    # options from a caller. Full optimizer state is required for real resume.
    config = {
        'model': {'model_path': files['base'], 'text_encoder_path': files['encoder'],
                  'video_vae_path': files['vae'], 'training_mode': 'lora', 'load_checkpoint': None},
        'lora': {'rank': rank, 'alpha': rank, 'dropout': 0.0, 'target_modules': TARGETS},
        'training_strategy': {'name': 'flexible', 'video': {'is_generated': True,
                              'latents_dir': 'latents', 'conditions': []}, 'audio': None},
        'optimization': {'learning_rate': lr, 'steps': steps, 'batch_size': 1,
                         'gradient_accumulation_steps': 1, 'max_grad_norm': 1.0,
                         'optimizer_type': 'adamw', 'enable_gradient_checkpointing': True},
        'acceleration': {'mixed_precision_mode': 'bf16', 'quantization': None},
        'data': {'preprocessed_data_root': str(cache), 'num_dataloader_workers': 0},
        'validation': {'samples': [], 'interval': None, 'skip_initial_validation': True,
                       'generate_audio': False, 'generate_video': False},
        'checkpoints': {'interval': interval, 'keep_last_n': -1, 'precision': 'float32',
                        'save_training_state': 'full'},
        'hub': {'push_to_hub': False}, 'wandb': {'enabled': False},
        'seed': seed, 'output_dir': str(job_root),
    }
    for index in range(len(reference_ids)):
        config['training_strategy']['video']['conditions'].append(
            {'type': 'reference', 'latents_dir': f'references_{index}', 'probability': 1.0})
    manifest['adapter_contract']['rank'] = rank
    manifest['adapter_contract']['expected_step'] = steps
    manifest['dataset_sha256'] = digest(canonical(dataset))
    manifest['cache_key'] = cache_key
    manifest['training_kind'] = cache_identity['training_kind']
    manifest['conditioning_contract'] = {'kind': 'reference' if reference_ids else 'text_only',
                                         'reference_count': len(reference_ids),
                                         'reference_asset_ids': reference_ids,
                                         'reference_positions': 'intrinsic',
                                         'reference_probability': 1.0 if reference_ids else 0.0}
    python = profile['python']
    scripts = Path(profile['upstream']) / 'packages/ltx-trainer/scripts'
    train_rows = str(job_root / 'train.json')
    commands = [
        {'phase': 'encoding_video', 'argv': [python, str(scripts / 'process_videos.py'), train_rows,
            '--resolution-buckets', f'{width}x{height}x1', '--output-dir', str(cache / 'latents'),
            '--model-path', files['base'], '--video-vae-path', files['vae'],
            '--video-column', 'video', '--batch-size', '1', '--device', 'cuda', '--reshape-mode', 'center']},
        {'phase': 'encoding_text', 'argv': [python, str(scripts / 'process_captions.py'), train_rows,
            '--output-dir', str(cache / 'conditions'), '--model-path', files['base'],
            '--text-encoder-path', files['encoder'], '--media-column', 'video', '--batch-size', '1', '--device', 'cuda']},
        {'phase': 'training', 'argv': [python, str(Path(__file__).with_name('ltx2-train.py')),
                                      str(job_root / 'config.json'), '--disable-progress-bars']},
    ]
    reference_documents = {}
    for index, reference in enumerate(rows['references']):
        name = f'reference-{index}.json'
        reference_documents[name] = [dict(target, reference=reference['video']) for target in rows['targets']]
        commands.insert(-1, {'phase': f'encoding_reference_{index}', 'argv': [
            python, str(Path(__file__).with_name('ltx2-preprocess-reference.py')),
            '--upstream', str(Path(profile['upstream'])), '--dataset', str(job_root / name),
            '--output', str(cache / f'references_{index}'), '--base', files['base'], '--vae', files['vae'],
            '--width', str(width), '--height', str(height)]})
    plan = {'schema_version': 1, 'dataset_id': dataset_id, 'cache_key': cache_key,
            'training_kind': cache_identity['training_kind'], 'motion_learning_evidence': False,
            'commands': commands, 'cwd': str(job_root)}
    job_root.mkdir(parents=True, exist_ok=False)
    for directory in ['latents', 'conditions'] + [f'references_{i}' for i in range(len(reference_ids))]:
        (cache / directory).mkdir(parents=True)
    (job_root / 'media').mkdir()
    for name, payload in media.items():
        (job_root / 'media' / name).write_bytes(payload)
    for name, value in {'request.json': request, 'dataset.json': dataset, 'inventory.json': inventory,
                        'cache-identity.json': cache_identity, 'train.json': rows['targets'],
                        'evaluation.json': rows['evaluation'], 'config.json': config,
                        'worker-manifest.json': manifest, **reference_documents, 'plan.json': plan}.items():
        with (job_root / name).open('x') as stream:
            stream.write(json.dumps(value, indent=2, allow_nan=False) + '\n')
    return plan


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('models-dir', 'job-root', 'profile', 'request'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    result = prepare(args.models_dir, args.job_root, json.loads(args.profile.read_text()),
                     json.loads(args.request.read_text()))
    print(json.dumps(result))
