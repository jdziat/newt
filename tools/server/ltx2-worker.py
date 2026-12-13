#!/usr/bin/env python3
"""Supervise a server-selected trainer command and verify its actual LoRA output.

This is an internal CLI, not a request-supplied command execution API. The server
must qualify and select the trainer, acquire the GPU lease and construct the
manifest's adapter_contract before invoking it. Those integrations are pending.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time


def _state(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w') as stream:
        stream.write(json.dumps(value, sort_keys=True) + '\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def training_progress(path, total_steps, previous_step=0):
    if path.is_symlink():
        raise ValueError('training progress cannot be symlinked')
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    step = data.get('step')
    if type(step) is not int or not previous_step <= step <= total_steps or \
            type(data.get('total_steps')) is not int or data['total_steps'] != total_steps:
        raise ValueError('training progress violates the step contract')
    # Derive the percentage from verified counts, not a trainer-supplied percent.
    result = {'step': step, 'total_steps': total_steps, 'progress': step / total_steps}
    for field in ('loss', 'learning_rate', 'step_time_seconds'):
        if field in data:
            value = data[field]
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError('invalid training metric: ' + field)
            result[field] = value
    return result


def verify_checkpoint(path, contract):
    import torch
    from safetensors import safe_open

    modules = contract['modules']
    rank = contract['rank']
    expected = {}
    for name, shape in modules.items():
        expected[f'diffusion_model.{name}.lora_A.weight'] = [rank, shape['input_features']]
        expected[f'diffusion_model.{name}.lora_B.weight'] = [shape['output_features'], rank]
    nonzero_delta = False
    with safe_open(str(path), framework='pt', device='cpu') as checkpoint:
        if set(checkpoint.keys()) != set(expected):
            raise ValueError('checkpoint tensor coverage does not match adapter contract')
        for name, shape in expected.items():
            tensor = checkpoint.get_tensor(name)
            if list(tensor.shape) != shape or not tensor.is_floating_point():
                raise ValueError('checkpoint tensor shape/dtype mismatch: ' + name)
            if not torch.isfinite(tensor).all().item():
                raise ValueError('nonfinite checkpoint tensor: ' + name)
        for name in modules:
            a = checkpoint.get_tensor(f'diffusion_model.{name}.lora_A.weight').double()
            b = checkpoint.get_tensor(f'diffusion_model.{name}.lora_B.weight').double()
            # Detect a real delta without constructing the potentially huge B@A.
            # ||BA||_F^2 = trace((B^T B)(A A^T)).
            delta_norm_sq = ((b.T @ b) * (a @ a.T).T).sum().item()
            if not math.isfinite(delta_norm_sq):
                raise ValueError("nonfinite adapter delta norm")
            if delta_norm_sq > 0:
                nonzero_delta = True
    if not nonzero_delta:
        raise ValueError('checkpoint has no nonzero adapter delta')
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path), 'sha256': digest.hexdigest(), 'tensor_count': len(expected),
            'step': contract['expected_step']}


def validate_manifest(data):
    for key in ('base_model_sha256', 'encoder_sha256', 'vae_sha256'):
        if not isinstance(data.get(key), str) or not re.fullmatch('[0-9a-f]{64}', data[key]):
            raise ValueError('missing or invalid provenance: ' + key)
    contract = data.get('adapter_contract', {})
    if type(contract.get('expected_step')) is not int or contract['expected_step'] <= 0:
        raise ValueError('adapter contract requires a positive expected_step')
    if type(contract.get('rank')) is not int or contract['rank'] <= 0:
        raise ValueError('adapter contract requires a positive rank')
    if not isinstance(contract.get('modules'), dict) or not contract['modules']:
        raise ValueError('adapter contract requires exact module shapes')
    for name, shape in contract['modules'].items():
        if not isinstance(name, str) or not re.fullmatch(r'[A-Za-z0-9_.]+', name):
            raise ValueError('invalid adapter module name')
        if not isinstance(shape, dict) or any(type(shape.get(k)) is not int or shape[k] <= 0
                                             for k in ('input_features', 'output_features')):
            raise ValueError('invalid adapter module dimensions')
    return contract


def validate_component_files(data, is_cancelled=lambda: False, progress=lambda role, count: None):
    files = data.get('component_files')
    if not isinstance(files, dict):
        raise ValueError('manifest requires component_files')
    for role, hash_key in (('base', 'base_model_sha256'), ('encoder', 'encoder_sha256'), ('vae', 'vae_sha256')):
        value = files.get(role)
        if not isinstance(value, str) or not value:
            raise ValueError('missing component path: ' + role)
        path = Path(value)
        if not path.is_file():
            raise ValueError('component file unavailable: ' + role)
        digest = hashlib.sha256()
        verified_bytes = 0
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                if is_cancelled():
                    raise InterruptedError('cancelled during component verification')
                digest.update(chunk)
                verified_bytes += len(chunk)
                progress(role, verified_bytes)
        if digest.hexdigest() != data[hash_key]:
            raise ValueError('component fingerprint mismatch: ' + role)


def run(root, manifest, command, *, preprocessing=(), cwd=None, parent_pid=None, admit_stage=lambda phase: None):
    root, manifest = Path(root), Path(manifest)
    root.mkdir(parents=True, exist_ok=True)
    # One immutable execution per root. A retry/resume must have a new job root
    # and explicitly reference its input checkpoint; never reuse stale output.
    lock = os.open(root / 'execution.lock', os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(lock)
    state_path = root / 'state.json'
    state = {'status': 'validating', 'started_at': time.time(), 'manifest': str(manifest)}
    proc = None
    cancelled = False
    previous_handlers = {}

    def publish(**values):
        state.update(values)
        _state(state_path, state)

    def cancel(signum, _frame):
        nonlocal cancelled
        cancelled = True

    def cancellation_requested():
        nonlocal cancelled
        if parent_pid is not None and os.getppid() != parent_pid:
            cancelled = True
        return cancelled

    def stop_child():
        if proc is not None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, cancel)
        publish()
        data = json.loads(manifest.read_text())
        contract = validate_manifest(data)
        last_hash_update = 0.0

        def hash_progress(role, count):
            nonlocal last_hash_update
            now = time.monotonic()
            if now - last_hash_update >= 2:
                publish(heartbeat_at=time.time(), phase='verifying_components',
                        component=role, component_bytes_verified=count)
                last_hash_update = now

        validate_component_files(data, cancellation_requested, hash_progress)
        if cancellation_requested():
            raise InterruptedError("cancelled before trainer start")
        if not command:
            raise ValueError('missing server-selected trainer command')
        if (root / 'checkpoints').exists():
            raise ValueError('job root already contains checkpoint outputs')
        stages = list(preprocessing) + [{'phase': 'training', 'argv': command}]
        for stage in stages:
            phase, argv = stage['phase'], stage['argv']
            if not re.fullmatch('[a-z_][a-z_0-9]*', phase) or not isinstance(argv, list) or not argv or \
                    any(not isinstance(arg, str) or '\0' in arg for arg in argv):
                raise ValueError('invalid server-selected stage')
            if cancellation_requested():
                raise InterruptedError('cancelled before ' + phase)
            publish(phase=phase, status='admitting')
            admit_stage(phase)
            log_path = root / ('trainer.log' if phase == 'training' else phase + '.log')
            with log_path.open('wb') as log:
                proc = subprocess.Popen(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                publish(status='running', phase=phase, pid=proc.pid, log=str(log_path))
                while proc.poll() is None:
                    if cancellation_requested():
                        stop_child()
                        break
                    progress = training_progress(root / 'progress.json', contract['expected_step'], state.get('step', 0)) \
                        if phase == 'training' else {}
                    publish(heartbeat_at=time.time(), **progress)
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
            if cancelled:
                publish(status='cancelled', returncode=proc.returncode, finished_at=time.time())
                return 130
            if proc.returncode != 0:
                raise RuntimeError(f'{phase} exited with code {proc.returncode}')
            if phase == 'training':
                publish(**training_progress(root / 'progress.json', contract['expected_step'], state.get('step', 0)))
        checkpoint = root / 'checkpoints' / f"lora_weights_step_{contract['expected_step']:05d}.safetensors"
        if not checkpoint.is_file() or checkpoint.is_symlink():
            raise ValueError('trainer exited without the expected checkpoint')
        publish(status='verifying', phase='verifying_checkpoint')
        receipt = verify_checkpoint(checkpoint, contract)
        if cancellation_requested():
            publish(status='cancelled', finished_at=time.time())
            return 130
        publish(status='complete', phase='complete', artifact=receipt, finished_at=time.time(), returncode=0,
                step=contract['expected_step'], total_steps=contract['expected_step'], progress=1.0)
        return 0
    except Exception as error:
        stop_child()
        publish(status='cancelled' if cancelled else 'failed', reason=str(error), finished_at=time.time(),
                returncode=proc.returncode if proc else None)
        return 130 if cancelled else 1
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == '--plan':
        try:
            plan_path = Path(sys.argv[2]).resolve()
            plan = json.loads(plan_path.read_text())
            stages = plan['commands']
            phases = [s['phase'] for s in stages]
            reference_phases = [f'encoding_reference_{i}' for i in range(max(0, len(phases) - 3))]
            if plan.get('schema_version') != 1 or len(reference_phases) > 4 or phases != \
                    ['encoding_video', 'encoding_text', *reference_phases, 'training'] or Path(plan['cwd']) != plan_path.parent:
                raise ValueError('invalid prepared job plan')
            raise SystemExit(run(plan_path.parent, plan_path.parent / 'worker-manifest.json',
                                 stages[-1]['argv'], preprocessing=stages[:-1], cwd=plan['cwd']))
        except (OSError, ValueError, KeyError, TypeError) as error:
            print(str(error), file=sys.stderr)
            raise SystemExit(2)
    if len(sys.argv) < 4:
        print('usage: ltx2-worker.py --plan PLAN | JOB_ROOT MANIFEST TRAINER [ARGS...]', file=sys.stderr)
        raise SystemExit(2)
    try:
        raise SystemExit(run(sys.argv[1], sys.argv[2], sys.argv[3:]))
    except (OSError, ValueError) as error:
        print(str(error), file=sys.stderr)
        raise SystemExit(2)
