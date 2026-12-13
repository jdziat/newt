#!/usr/bin/env python3
"""Internal server child: prepare a recipe and supervise it in the same process."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import subprocess


def gpu_memory(device):
    output = subprocess.check_output(['nvidia-smi', '--id=' + str(device),
        '--query-gpu=uuid,memory.free', '--format=csv,noheader,nounits'], text=True, timeout=10).strip()
    uuid, free_mib = output.split(',')
    return uuid.strip(), int(free_mib.strip())


def memory_admission(profile):
    minimum = profile.get('minimum_free_gpu_mib', 44032)
    if type(minimum) is not int or minimum <= 0:
        raise ValueError('minimum_free_gpu_mib must be a positive integer')
    uuid, _ = gpu_memory(profile.get('gpu_device', '0'))
    # Bind CUDA to the same physical device that admission measures, even when
    # the inherited environment used a different logical CUDA device ordering.
    os.environ['CUDA_VISIBLE_DEVICES'] = uuid

    def admit(phase):
        current_uuid, free = gpu_memory(uuid)
        if current_uuid != uuid or free < minimum:
            raise RuntimeError(f'GPU admission refused before {phase}: {free} MiB free; '
                               f'recipe requires at least {minimum} MiB. No stage was started.')
    return admit


def module(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('models-dir', 'job-root', 'profile', 'request'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--parent-pid', type=int, required=True)
    args = parser.parse_args()
    profile = json.loads(args.profile.read_text())
    prepare = module('ltx_job_plan', 'ltx2-job-plan.py')
    worker = module('ltx_worker', 'ltx2-worker.py')
    # The server's in-process admission prevents local inference/training races.
    # This lock also excludes other LTX supervisors using the same models store.
    lock_path = args.models_dir / 'training/ltx2/service-gpu.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        revision = subprocess.check_output(['git', '-C', profile['upstream'], 'rev-parse', 'HEAD'], text=True).strip()
        if revision != prepare.REVISION:
            raise ValueError('installed upstream revision does not match the qualified recipe')
        environment = profile.get('environment', {})
        if not isinstance(environment, dict) or any(not isinstance(k, str) or not isinstance(v, str)
                                                   for k, v in environment.items()):
            raise ValueError('profile environment must map strings to strings')
        os.environ.update(environment)
        os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
        admit = memory_admission(profile)
        plan = prepare.prepare(args.models_dir, args.job_root, profile, json.loads(args.request.read_text()))
        if os.getppid() != args.parent_pid:
            raise RuntimeError('server exited during job preparation')
        stages = plan['commands']
        return worker.run(args.job_root, args.job_root / 'worker-manifest.json', stages[-1]['argv'],
                          preprocessing=stages[:-1], cwd=plan['cwd'], parent_pid=args.parent_pid, admit_stage=admit)


if __name__ == '__main__':
    raise SystemExit(main())
