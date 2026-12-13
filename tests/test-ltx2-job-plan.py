"""Job preparation uses real image decoding; no GPU/quality claims."""
import hashlib
import importlib.util
import io
import json
from pathlib import Path

from PIL import Image
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'tools/server/ltx2-job-plan.py'
spec = importlib.util.spec_from_file_location('ltx_plan', SCRIPT)
planner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(planner)


def setup_store(tmp_path):
    hashes = {key: hashlib.sha256(key.encode()).hexdigest() for key in planner.HASH_KEYS}
    manifest = dict(hashes, component_files={'base': '/models/base', 'encoder': '/models/encoder', 'vae': '/models/vae'},
                    adapter_contract={'rank': 4, 'expected_step': 8, 'modules': {'example': {}}})
    manifest_path = tmp_path / 'worker.json'
    manifest_path.write_text(json.dumps(manifest))
    profile = {'worker_manifest': str(manifest_path), 'python': '/venv/bin/python',
               'upstream': '/upstream', 'upstream_revision': planner.REVISION}
    def asset(name, color, role):
        directory = tmp_path / 'training/ltx2/assets' / name
        directory.mkdir(parents=True)
        buffer = io.BytesIO()
        Image.new('RGB', (64, 64), color).save(buffer, format='PNG')
        data = buffer.getvalue()
        (directory / 'payload').write_bytes(data)
        (directory / 'metadata.json').write_text(json.dumps(dict(hashes, id=name, role=role,
                                                 sha256=hashlib.sha256(data).hexdigest())))
    asset('target', 'red', 4)
    asset('heldout', 'blue', 2)
    dataset = dict(hashes, schema_version=1, id='dataset', frames=1, fps=24,
                   reference_ids=[], conditioning=[],
                   targets=[{'asset_id': 'target', 'caption': 'a red square'}],
                   evaluation=[{'asset_id': 'heldout', 'caption': 'a blue square'}])
    path = tmp_path / 'training/ltx2/datasets/dataset/manifest.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dataset))
    return profile, path


def test_real_media_snapshot_and_caption_geometry_cache_identity(tmp_path):
    profile, dataset = setup_store(tmp_path)
    request = {'dataset_id': 'dataset'}
    root = tmp_path / 'job'
    first = planner.prepare(tmp_path, root, profile, request)
    rows = json.loads((root / 'train.json').read_text())
    with Image.open(root / rows[0]['video']) as image:
        assert image.getpixel((0, 0)) == (255, 0, 0)
    assert len(rows) == 1
    assert json.loads((root / 'evaluation.json').read_text())[0]['caption'] == 'a blue square'
    assert all(isinstance(command['argv'], list) for command in first['commands'])
    assert planner.prepare(tmp_path, tmp_path / 'same', profile, request)['cache_key'] == first['cache_key']
    assert planner.prepare(tmp_path, tmp_path / 'wider', profile, dict(request, width=416))['cache_key'] != first['cache_key']
    data = json.loads(dataset.read_text())
    data['targets'][0]['caption'] = 'changed caption'
    dataset.write_text(json.dumps(data))
    assert planner.prepare(tmp_path, tmp_path / 'caption', profile, request)['cache_key'] != first['cache_key']
    with pytest.raises(FileExistsError):
        planner.prepare(tmp_path, root, profile, request)


@pytest.mark.parametrize('override', [{'command': 'touch /tmp/unsafe'}, {'dataset_id': '../escape'},
                                     {'rank': True}, {'learning_rate': float('nan')}, {'width': 385}])
def test_invalid_requests_do_not_reserve_job(tmp_path, override):
    profile, _ = setup_store(tmp_path)
    root = tmp_path / 'job'
    with pytest.raises(ValueError):
        planner.prepare(tmp_path, root, profile, {'dataset_id': 'dataset', **override})
    assert not root.exists()


def test_tampering_and_symlink_rejected(tmp_path):
    profile, _ = setup_store(tmp_path)
    path = tmp_path / 'training/ltx2/assets/target/payload'
    original = path.read_bytes()
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='fingerprint'):
        planner.prepare(tmp_path, tmp_path / 'job', profile, {'dataset_id': 'dataset'})
    other = tmp_path / 'external.png'
    other.write_bytes(original)
    path.unlink()
    path.symlink_to(other)
    with pytest.raises(ValueError, match='symlink'):
        planner.prepare(tmp_path, tmp_path / 'job', profile, {'dataset_id': 'dataset'})


def test_no_silent_conditioning_drop_or_heldout_leakage(tmp_path):
    profile, path = setup_store(tmp_path)
    data = json.loads(path.read_text())
    data['reference_ids'] = ['reference']
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match='conditioning recipe'):
        planner.prepare(tmp_path, tmp_path / 'job', profile, {'dataset_id': 'dataset'})
    data['reference_ids'] = []
    path.write_text(json.dumps(data))
    heldout = tmp_path / 'training/ltx2/assets/heldout'
    target = tmp_path / 'training/ltx2/assets/target'
    payload = (target / 'payload').read_bytes()
    (heldout / 'payload').write_bytes(payload)
    meta = json.loads((heldout / 'metadata.json').read_text())
    meta['sha256'] = hashlib.sha256(payload).hexdigest()
    (heldout / 'metadata.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='crosses training/evaluation'):
        planner.prepare(tmp_path, tmp_path / 'job', profile, {'dataset_id': 'dataset'})


def test_same_pixels_different_captions_have_distinct_cache_filenames(tmp_path):
    profile, path = setup_store(tmp_path)
    data = json.loads(path.read_text())
    data['targets'].append({'asset_id': 'target', 'caption': 'another caption'})
    path.write_text(json.dumps(data))
    root = tmp_path / 'job'
    planner.prepare(tmp_path, root, profile, {'dataset_id': 'dataset'})
    rows = json.loads((root / 'train.json').read_text())
    assert rows[0]['video'] != rows[1]['video']


def test_reference_targets_keep_aligned_cache_names_and_no_loss(tmp_path):
    profile, path = setup_store(tmp_path)
    ref = tmp_path / 'training/ltx2/assets/reference'
    ref.mkdir()
    buffer = io.BytesIO()
    Image.new('RGB', (64, 64), 'green').save(buffer, format='PNG')
    payload = buffer.getvalue()
    (ref / 'payload').write_bytes(payload)
    meta = json.loads((tmp_path / 'training/ltx2/assets/target/metadata.json').read_text())
    meta.update(id='reference', role=0, sha256=hashlib.sha256(payload).hexdigest())
    (ref / 'metadata.json').write_text(json.dumps(meta))
    data = json.loads(path.read_text())
    data['reference_ids'] = ['reference']
    data['targets'].append({'asset_id': 'target', 'caption': 'second caption'})
    path.write_text(json.dumps(data))
    profile['enable_experimental_reference_training'] = True
    root = tmp_path / 'job'
    plan = planner.prepare(tmp_path, root, profile, {'dataset_id': 'dataset'})
    targets = json.loads((root / 'train.json').read_text())
    references = json.loads((root / 'reference-0.json').read_text())
    assert [row['video'] for row in references] == [row['video'] for row in targets]
    assert len({row['reference'] for row in references}) == 1
    assert all(row['reference'] != row['video'] for row in references)
    assert plan['training_kind'] == 'still_image_reference'
    assert [stage['phase'] for stage in plan['commands']] == ['encoding_video', 'encoding_text', 'encoding_reference_0', 'training']
    config = json.loads((root / 'config.json').read_text())
    assert config['training_strategy']['video']['conditions'] == [
        {'type': 'reference', 'latents_dir': 'references_0', 'probability': 1.0}]
    # Held-out pixels must also be excluded from reference conditioning.
    heldout = tmp_path / 'training/ltx2/assets/heldout'
    (ref / 'payload').write_bytes((heldout / 'payload').read_bytes())
    meta['sha256'] = json.loads((heldout / 'metadata.json').read_text())['sha256']
    (ref / 'metadata.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='crosses training/evaluation'):
        planner.prepare(tmp_path, tmp_path / 'leaking', profile, {'dataset_id': 'dataset'})
