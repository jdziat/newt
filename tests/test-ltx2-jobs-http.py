#!/usr/bin/env python3
"""Real HTTP lifecycle/interlock tests with an explicitly synthetic supervisor.

This proves server process management, not LTX training or model quality.
"""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request


def run(binary):
    with tempfile.TemporaryDirectory(prefix='ltx-jobs-http-') as directory:
        root = Path(directory)
        (root / 'models').mkdir()
        helper = root / 'supervisor.py'
        helper.write_text('''import argparse, os, time
from pathlib import Path
p=argparse.ArgumentParser()
for key in ('models-dir', 'job-root', 'profile', 'request', 'parent-pid'):
    p.add_argument('--'+key)
a=p.parse_args()
root=Path(a.job_root)
root.mkdir()
(root/'child.pid').write_text(str(os.getpid()))
while os.getppid() == int(a.parent_pid):
    time.sleep(.05)
''')
        profile = root / 'profile.json'
        profile.write_text(json.dumps({'python': sys.executable, 'service_script': str(helper)}))
        env = {k: v for k, v in os.environ.items() if not k.startswith('LLAMA_')}
        env['LLAMA_LTX2_TRAINING_PROFILE'] = str(profile)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        base = f'http://127.0.0.1:{port}'
        prefix = '/v1/videos/training'
        log = (root / 'server.log').open('wb')
        proc = None

        def request(method, path, data=None, expected=200):
            body = None if data is None else json.dumps(data).encode()
            req = urllib.request.Request(base + path, body, {'Content-Type': 'application/json'}, method=method)
            try:
                response = urllib.request.urlopen(req, timeout=10)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                result = json.loads(response.read())
                assert response.status == expected, (method, path, response.status, result)
                return result

        def start():
            nonlocal proc
            proc = subprocess.Popen([binary, '--models-dir', str(root / 'models'), '--no-models-autoload',
                                     '--host', '127.0.0.1', '--port', str(port)],
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                assert proc.poll() is None, (root / 'server.log').read_text()
                try:
                    request('GET', '/health')
                    return
                except OSError:
                    time.sleep(.1)
            raise AssertionError('server readiness timeout')

        def stop(hard=False):
            if proc is not None and proc.poll() is None:
                proc.kill() if hard else proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                    raise

        def wait_for(job, terminal=False):
            deadline = time.monotonic() + 15
            while time.monotonic() < deadline:
                state = request('GET', prefix + '/jobs/' + job)
                if terminal and state['status'] in ('failed', 'cancelled', 'complete'):
                    return state
                child = root / 'models/training/ltx2/jobs' / job / 'run/child.pid'
                if not terminal and child.exists():
                    return int(child.read_text())
                time.sleep(.05)
            raise AssertionError('job state deadline: ' + job)

        try:
            start()
            assert request('GET', prefix + '/capabilities')['training_enabled']
            request('POST', prefix + '/jobs', {'dataset_id': '../bad'}, 400)
            request('POST', prefix + '/jobs', {'dataset_id': 'dataset', 'command': 'unsafe'}, 400)
            body = {'dataset_id': 'dataset', 'idempotency_key': 'request-one'}
            first = request('POST', prefix + '/jobs', body, 202)['id']
            child = wait_for(first)
            assert request('POST', prefix + '/jobs', body)['id'] == first
            request('POST', prefix + '/jobs', dict(body, steps=9), 409)
            request('POST', prefix + '/jobs', {'dataset_id': 'dataset'}, 409)
            request('POST', '/v1/images/generations', {'prompt': 'blocked'}, 503)
            request('POST', '/v1/diffusion/models/load', {'model': 'blocked'}, 503)
            request('POST', '/v1/diffusion/lora/load', {'name': 'blocked'}, 503)
            request('POST', '/v1/videos/generations', {'prompt': 'blocked'}, 503)
            assert request('GET', prefix + '/jobs/' + first + '/checkpoints')['data'] == []
            request('POST', prefix + '/jobs/' + first + '/cancel', {}, 202)
            assert wait_for(first, terminal=True)['status'] == 'cancelled'
            with urllib.request.urlopen(base + prefix + '/jobs/' + first + '/events', timeout=10) as response:
                stream = response.read().decode()
                assert '"status":"cancelled"' in stream and 'data: [DONE]' in stream
            try:
                os.kill(child, 0)
            except ProcessLookupError:
                pass
            else:
                raise AssertionError('supervisor was not reaped')
            stop()
            start()
            assert request('POST', prefix + '/jobs', body)['id'] == first
            assert request('GET', prefix + '/jobs/' + first)['status'] == 'cancelled'
            second = request('POST', prefix + '/jobs', {'dataset_id': 'dataset'}, 202)['id']
            wait_for(second)
            stop(hard=True)
            start()
            assert request('GET', prefix + '/jobs/' + second)['status'] == 'failed'
            assert len(request('GET', prefix + '/jobs')['data']) == 2
            request('GET', prefix + '/jobs/no-such-job', expected=404)
            print('PASS: HTTP submission, idempotency, interlock, cancellation/reaping, restart recovery')
        finally:
            stop()
            log.close()


if __name__ == '__main__':
    run(str(Path(sys.argv[1] if len(sys.argv) > 1 else 'build/bin/llama-server').resolve()))
