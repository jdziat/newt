#!/usr/bin/env python3
"""Opt-in real CUDA training through an isolated server's public job endpoints.

Requires a qualified administrator profile and captioned smoke-data JSON. Keeps
all uploads, logs, cache, checkpoints and the verification receipt under --out.
Does not validate inference quality or the browser workflow.
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.error
import urllib.request


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('binary', 'profile', 'data', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--reference', type=Path,
                        help='Real reference image; requires an experimental reference-enabled administrator profile')
    args = parser.parse_args()
    root = args.out.resolve()
    root.mkdir(parents=True, exist_ok=False)
    models = root / 'models'
    models.mkdir()
    profile = json.loads(args.profile.read_text())
    manifest = json.loads(Path(profile['worker_manifest']).read_text())
    hashes = {key: manifest[key] for key in ('base_model_sha256', 'encoder_sha256', 'vae_sha256')}
    rows = json.loads(args.data.read_text())
    assert rows, 'no smoke data'
    env = dict(os.environ, LLAMA_LTX2_TRAINING_PROFILE=str(args.profile.resolve()))
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    base = f'http://127.0.0.1:{port}'
    prefix = '/v1/videos/training'
    process = None
    log = (root / 'server.log').open('wb')

    def request(method, path, body=None, statuses=(200,)):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(base + path, data, {'Content-Type': 'application/json'}, method=method)
        try:
            response = urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            result = json.loads(response.read())
            if response.status not in statuses:
                raise RuntimeError(f'{method} {path}: {response.status}: {result}')
            return result

    def start():
        nonlocal process
        process = subprocess.Popen([str(args.binary.resolve()), '--models-dir', str(models),
            '--no-models-autoload', '--host', '127.0.0.1', '--port', str(port)],
            env=env, stdout=log, stderr=subprocess.STDOUT)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError('server exited; see ' + str(root / 'server.log'))
            try:
                request('GET', '/health')
                return
            except OSError:
                time.sleep(.1)
        raise RuntimeError('server readiness timeout')

    def stop():
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
                raise RuntimeError('server did not stop gracefully; inspect worker cleanup')

    try:
        start()
        assert request('GET', prefix + '/capabilities')['training_enabled']
        targets = []
        for index, row in enumerate(rows):
            payload = Path(row['video']).read_bytes()
            aid = f'smoke-{index}'
            body = dict(hashes, id=aid, role='target_image', uri=Path(row['video']).name,
                        sha256=hashlib.sha256(payload).hexdigest(), payload=base64.b64encode(payload).decode())
            request('POST', prefix + '/assets', body, (201,))
            targets.append({'asset_id': aid, 'caption': row['caption']})
        references = []
        if args.reference:
            payload = args.reference.read_bytes()
            reference = dict(hashes, id='smoke-reference', role='reference_image',
                             uri=args.reference.name, sha256=hashlib.sha256(payload).hexdigest(),
                             payload=base64.b64encode(payload).decode())
            request('POST', prefix + '/assets', reference, (201,))
            references.append(reference['id'])
        dataset = dict(hashes, id='smoke-dataset', frames=1, fps=24,
                       reference_ids=references, conditioning=[], evaluation=[], targets=targets)
        request('POST', prefix + '/datasets', dataset, (201,))
        body = {'dataset_id': 'smoke-dataset', 'steps': 8, 'rank': 4,
                'checkpoint_interval': 2, 'idempotency_key': 'real-http-smoke'}
        job = request('POST', prefix + '/jobs', body, (202,))['id']
        (root / 'job-id').write_text(job)
        print('Accepted real training job: ' + job, flush=True)
        observed_steps = []
        with urllib.request.urlopen(base + prefix + '/jobs/' + job + '/events', timeout=1800) as stream:
            last_phase = None
            state = None
            with (root / 'events.sse').open('w') as events:
                for line in stream:
                    text = line.decode()
                    events.write(text)
                    events.flush()
                    if not text.startswith('data: ') or text.strip() == 'data: [DONE]':
                        continue
                    state = json.loads(text[6:])
                    if 'step' in state:
                        observed_steps.append(state['step'])
                    phase = state.get('phase', state['status'])
                    if phase != last_phase:
                        print('Phase: ' + phase, flush=True)
                        last_phase = phase
        assert state and state['status'] == 'complete', state
        # Wait for the supervisor to be reaped and terminal control state stored.
        # A worker receipt can appear just before the server finishes this step.
        deadline = time.monotonic() + 15
        control_path = models / 'training/ltx2/jobs' / job / 'control.json'
        while json.loads(control_path.read_text())['status'] != 'complete':
            assert time.monotonic() < deadline, 'server did not record completion'
            time.sleep(.1)
        artifact = state['artifact']
        checkpoint = Path(artifact['path'])
        assert checkpoint.is_file() and hashlib.sha256(checkpoint.read_bytes()).hexdigest() == artifact['sha256']
        run_manifest = json.loads((checkpoint.parent.parent / 'worker-manifest.json').read_text())
        assert run_manifest['conditioning_contract']['reference_asset_ids'] == references
        assert run_manifest['conditioning_contract']['reference_count'] == len(references)
        checkpoints = request('GET', prefix + '/jobs/' + job + '/checkpoints')['data']
        assert len(checkpoints) == 4, checkpoints
        assert sum(item['verified'] for item in checkpoints) == 1
        before = request('GET', prefix + '/jobs/' + job)
        stop()
        start()
        after = request('GET', prefix + '/jobs/' + job)
        assert after == before, 'completed job changed across restart'
        assert request('POST', prefix + '/jobs', body)['id'] == job
        receipt = {'job_id': job, 'status': 'complete', 'artifact': artifact,
                   'checkpoints': checkpoints, 'server_restart_persistence': True,
                   'idempotency_after_restart': True, 'training_kind': run_manifest['training_kind'],
                   'conditioning_contract': run_manifest['conditioning_contract'],
                   'observed_optimizer_steps': sorted(set(observed_steps)),
                   'inference_quality_validated': False, 'browser_validated': False}
        (root / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(receipt), flush=True)
    finally:
        stop()
        log.close()


if __name__ == '__main__':
    main()
