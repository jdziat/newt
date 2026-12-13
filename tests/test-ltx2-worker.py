"""Supervisor regressions; synthetic tensors test validation, not model quality."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest
import torch
from safetensors.torch import save_file

WORKER = Path(__file__).resolve().parents[1] / 'tools/server/ltx2-worker.py'
spec = importlib.util.spec_from_file_location('ltx_worker', WORKER)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def manifest(tmp_path):
    data = {'component_files': {}}
    for role, key in [('base', 'base_model_sha256'), ('encoder', 'encoder_sha256'), ('vae', 'vae_sha256')]:
        component = tmp_path / (role + '.bin')
        component.write_bytes(role.encode())
        data['component_files'][role] = str(component)
        data[key] = hashlib.sha256(role.encode()).hexdigest()
    data['adapter_contract'] = {'rank': 2, 'expected_step': 8,
                               'modules': {'transformer_blocks.0.attn1.to_q': {'input_features': 3, 'output_features': 4}}}
    path = tmp_path / 'manifest.json'
    path.write_text(json.dumps(data))
    return path, data['adapter_contract']


def test_successful_exit_without_artifact_fails(tmp_path):
    path, _ = manifest(tmp_path)
    job = tmp_path / 'job'
    result = subprocess.run([sys.executable, str(WORKER), str(job), str(path), sys.executable, '-c', 'pass'])
    assert result.returncode != 0
    state = json.loads((job / 'state.json').read_text())
    assert state['status'] == 'failed'
    assert 'expected checkpoint' in state['reason']


def test_spawn_failure_is_terminal(tmp_path):
    path, _ = manifest(tmp_path)
    job = tmp_path / 'job'
    assert worker.run(job, path, ['/nonexistent/ltx-trainer']) != 0
    assert json.loads((job / 'state.json').read_text())['status'] == 'failed'


def test_tensor_coverage_shape_finiteness_and_delta(tmp_path):
    _, contract = manifest(tmp_path)
    prefix = 'diffusion_model.transformer_blocks.0.attn1.to_q.'
    a, b = prefix + 'lora_A.weight', prefix + 'lora_B.weight'
    path = tmp_path / 'adapter.safetensors'
    tensors = {a: torch.ones(2, 3), b: torch.ones(4, 2)}
    save_file(tensors, path)
    assert worker.verify_checkpoint(path, contract)['tensor_count'] == 2
    for broken in ({a: tensors[a]}, {a: torch.ones(3, 2), b: tensors[b]},
                   {a: tensors[a], b: torch.full((4, 2), float('nan'))},
                   {a: tensors[a], b: torch.zeros(4, 2)}):
        save_file(broken, path)
        with pytest.raises(ValueError):
            worker.verify_checkpoint(path, contract)


def test_sigterm_cancels_and_reaps_trainer(tmp_path):
    path, _ = manifest(tmp_path)
    job = tmp_path / 'job'
    proc = subprocess.Popen([sys.executable, str(WORKER), str(job), str(path),
                             sys.executable, '-c', 'import time; time.sleep(120)'])
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state_path = job / 'state.json'
            if state_path.exists():
                state = json.loads(state_path.read_text())
                if state['status'] == 'running':
                    break
            assert proc.poll() is None
            time.sleep(0.05)
        else:
            pytest.fail('worker did not start')
        child_pid = state['pid']
        proc.send_signal(signal.SIGTERM)
        assert proc.wait(timeout=15) == 130
        assert json.loads(state_path.read_text())['status'] == 'cancelled'
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=15)


def test_changed_component_rejected_before_process_start(tmp_path):
    path, _ = manifest(tmp_path)
    (tmp_path / 'base.bin').write_bytes(b'changed')
    job = tmp_path / 'job'
    assert worker.run(job, path, [sys.executable, '-c', 'raise RuntimeError("must not run")']) != 0
    state = json.loads((job / 'state.json').read_text())
    assert 'component fingerprint mismatch: base' in state['reason']
    assert 'pid' not in state


def test_preprocess_failure_stops_pipeline_before_training(tmp_path):
    path, _ = manifest(tmp_path)
    job = tmp_path / 'job'
    sentinel = tmp_path / 'trainer-started'
    trainer = [sys.executable, '-c', f'from pathlib import Path; Path({str(sentinel)!r}).touch()']
    stages = [{'phase': 'encoding_video', 'argv': [sys.executable, '-c', 'raise SystemExit(7)']}]
    assert worker.run(job, path, trainer, preprocessing=stages) == 1
    state = json.loads((job / 'state.json').read_text())
    assert state['status'] == 'failed'
    assert state['phase'] == 'encoding_video'
    assert 'code 7' in state['reason']
    assert not sentinel.exists()


def test_stage_outputs_are_available_in_job_working_directory(tmp_path):
    path, _ = manifest(tmp_path)
    job = tmp_path / 'job'
    stages = [{'phase': 'encoding_video', 'argv': [sys.executable, '-c',
               'from pathlib import Path; Path("cache-ready").write_text("ready")']}]
    trainer = [sys.executable, '-c', 'from pathlib import Path; assert Path("cache-ready").read_text() == "ready"']
    assert worker.run(job, path, trainer, preprocessing=stages, cwd=job) == 1
    state = json.loads((job / 'state.json').read_text())
    # Both stages succeeded but output verification must still reject the job.
    assert 'expected checkpoint' in state['reason']
    assert (job / 'cache-ready').read_text() == 'ready'


def test_server_parent_loss_cancels_before_gpu_work(tmp_path):
    path, _ = manifest(tmp_path)
    job = tmp_path / 'job'
    assert worker.run(job, path, [sys.executable, '-c', 'raise RuntimeError("must not run")'],
                      parent_pid=-1) == 130
    state = json.loads((job / 'state.json').read_text())
    assert state['status'] == 'cancelled'
    assert 'pid' not in state


def test_admission_refusal_prevents_gpu_process(tmp_path):
    path, _ = manifest(tmp_path)
    job = tmp_path / 'job'
    def refuse(phase):
        raise RuntimeError('GPU admission refused: insufficient memory')
    assert worker.run(job, path, [sys.executable, '-c', 'raise RuntimeError("must not run")'],
                      admit_stage=refuse) == 1
    state = json.loads((job / 'state.json').read_text())
    assert state['status'] == 'failed'
    assert 'GPU admission refused' in state['reason']
    assert 'pid' not in state


def test_progress_rejects_regression_and_false_totals(tmp_path):
    path = tmp_path / 'progress.json'
    path.write_text(json.dumps({'step': 4, 'total_steps': 8, 'progress': 1.0}))
    assert worker.training_progress(path, 8, 2) == {'step': 4, 'total_steps': 8, 'progress': .5}
    path.write_text(json.dumps({'step': 4, 'total_steps': 8, 'loss': .25, 'learning_rate': .001}))
    assert worker.training_progress(path, 8, 2)['loss'] == .25
    for invalid in (float('nan'), float('inf'), -1, True):
        path.write_text(json.dumps({'step': 4, 'total_steps': 8, 'loss': invalid}))
        with pytest.raises(ValueError, match='invalid training metric'):
            worker.training_progress(path, 8, 2)
    for data in ({'step': 1, 'total_steps': 8}, {'step': 4, 'total_steps': 9},
                 {'step': True, 'total_steps': 8}, {'step': 9, 'total_steps': 8}):
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match='step contract'):
            worker.training_progress(path, 8, 2)


def test_running_supervisor_publishes_steps_without_claiming_success(tmp_path):
    path, _ = manifest(tmp_path)
    job = tmp_path / 'job'
    script = ('import json,time; from pathlib import Path; '
              f'Path({str(job / "progress.json")!r}).write_text(json.dumps({{"step":4,"total_steps":8}})); '
              'time.sleep(4); raise SystemExit(1)')
    process = subprocess.Popen([sys.executable, str(WORKER), str(job), str(path), sys.executable, '-c', script])
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            state_path = job / 'state.json'
            if state_path.exists():
                state = json.loads(state_path.read_text())
                if state.get('step') == 4:
                    assert state['status'] == 'running'
                    assert state['progress'] == .5
                    break
            assert process.poll() is None
            time.sleep(.05)
        else:
            pytest.fail('no live progress published')
        assert process.wait(timeout=10) == 1
        state = json.loads(state_path.read_text())
        assert state['status'] == 'failed' and state['step'] == 4
        assert 'artifact' not in state
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=15)
