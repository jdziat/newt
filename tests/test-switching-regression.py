#!/usr/bin/env python3
"""Reproduce and diagnose image/video switching quality regression.

Generates images and videos with fixed prompts/seeds in isolation and after
switching between pipelines, retaining all outputs for visual comparison.
A successful HTTP response is NOT a pass; actual output quality must be
compared visually and by decoded-pixel metrics.

Usage:
    python3 tests/test-switching-regression.py \
        --server http://127.0.0.1:8080 \
        --image-model krea2-turbo-q8_0.gguf \
        --video-model ltx2-22b-distilled-dit-q4_k_m.gguf \
        --out /tmp/switching-regression
"""
import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import urllib.error
import urllib.request

IMAGE_PROMPT = "A checkered wool coat on a mannequin, studio lighting, white background"
IMAGE_SEED = 42
IMAGE_STEPS = 8
IMAGE_SIZE = 512
IMAGE_CFG = 1.0

VIDEO_PROMPT = "A cat walking across a sunlit room, smooth motion"
VIDEO_SEED = 42
VIDEO_STEPS = 20
VIDEO_CFG = 3.0


def api(server, method, path, body=None, timeout=300):
    url = server.rstrip('/') + path
    data = json.dumps(body).encode() if body else None
    headers = {'Content-Type': 'application/json'} if data else {}
    req = urllib.request.Request(url, data, headers, method=method)
    try:
        resp = urllib.request.urlopen(req, timeout=timeout)
        return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read())
        except Exception:
            body = {'raw': e.reason}
        return e.code, body


def wait_idle(server, pipeline='image', timeout=120):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if pipeline == 'image':
            status, data = api(server, 'GET', '/v1/diffusion/models/status')
            if status == 200 and not data.get('is_generating') and not data.get('is_loading'):
                return True
        else:
            status, data = api(server, 'GET', '/v1/videos/status')
            if status == 200 and not data.get('is_generating'):
                return True
        time.sleep(1)
    return False


def load_image_model(server, model):
    status, data = api(server, 'GET', '/v1/diffusion/models/status')
    if status == 200 and data.get('model_loaded'):
        current = Path(data.get('model_path', '')).name
        if current == model:
            return True
    print(f"  Loading image model: {model}")
    status, data = api(server, 'POST', '/v1/diffusion/models/load',
                       {'model': model}, timeout=120)
    if status not in (200, 201, 202):
        print(f"  FAILED to load image model: {status} {data}")
        return False
    return wait_idle(server, 'image')


def load_video_model(server, model):
    status, data = api(server, 'GET', '/v1/videos/status')
    if status == 200 and data.get('model_loaded'):
        current = Path(data.get('model_path', '')).name
        if current == model:
            return True
    print(f"  Loading video model: {model}")
    status, data = api(server, 'POST', '/v1/videos/models/load',
                       {'model': model, 'wait': True}, timeout=600)
    if status not in (200, 202):
        print(f"  FAILED to load video model: {status} {data}")
        return False
    for _ in range(600):
        status, data = api(server, 'GET', '/v1/videos/models/status')
        if status == 200:
            state = data.get('lifecycle', data.get('state', ''))
            if state == 'ready' or data.get('model_loaded'):
                return True
            if state == 'failed':
                print(f"  Video model load FAILED: {data}")
                return False
        time.sleep(1)
    return False


def generate_image(server, label, out_dir):
    print(f"  Generating image: {label}")
    body = {
        'prompt': IMAGE_PROMPT, 'seed': IMAGE_SEED, 'steps': IMAGE_STEPS,
        'size': f'{IMAGE_SIZE}x{IMAGE_SIZE}', 'cfg_scale': IMAGE_CFG,
        'response_format': 'b64_json', 'n': 1,
    }
    t0 = time.time()
    status, data = api(server, 'POST', '/v1/images/generations', body, timeout=300)
    elapsed = time.time() - t0
    result = {'label': label, 'type': 'image', 'status': status,
              'elapsed_seconds': round(elapsed, 2)}
    if status != 200 or 'data' not in data or not data['data']:
        result['error'] = data.get('error', {}).get('message', str(data))
        print(f"    FAILED: {result['error']}")
    else:
        b64 = data['data'][0].get('b64_json', '')
        if b64:
            raw = base64.b64decode(b64)
            sha = hashlib.sha256(raw).hexdigest()
            filename = f"{label}.png"
            (out_dir / filename).write_bytes(raw)
            result['file'] = filename
            result['sha256'] = sha
            result['bytes'] = len(raw)
            print(f"    OK: {len(raw)} bytes, SHA256={sha[:16]}...")
    s, d = api(server, 'GET', '/v1/diffusion/models/status')
    if s == 200:
        result['model_status'] = d
    return result


def generate_video(server, label, out_dir):
    print(f"  Generating video: {label}")
    body = {
        'prompt': VIDEO_PROMPT, 'seed': VIDEO_SEED, 'steps': VIDEO_STEPS,
        'cfg_scale': VIDEO_CFG, 'response_format': 'b64_json',
    }
    t0 = time.time()
    status, data = api(server, 'POST', '/v1/videos/generations', body, timeout=600)
    elapsed = time.time() - t0
    result = {'label': label, 'type': 'video', 'status': status,
              'elapsed_seconds': round(elapsed, 2)}
    if status != 200 or 'data' not in data or not data['data']:
        result['error'] = data.get('error', {}).get('message', str(data))
        print(f"    FAILED: {result['error']}")
    else:
        entry = data['data'][0]
        b64 = entry.get('b64_json', '')
        if b64:
            raw = base64.b64decode(b64)
            sha = hashlib.sha256(raw).hexdigest()
            filename = f"{label}.mp4"
            (out_dir / filename).write_bytes(raw)
            result['file'] = filename
            result['sha256'] = sha
            result['bytes'] = len(raw)
            print(f"    OK: {len(raw)} bytes, SHA256={sha[:16]}...")
    s, d = api(server, 'GET', '/v1/videos/status')
    if s == 200:
        result['video_status'] = d
    s, d = api(server, 'GET', '/v1/diffusion/models/status')
    if s == 200:
        result['image_status'] = d
    return result


def capture_gpu(server):
    try:
        import subprocess
        from urllib.parse import urlparse
        host = urlparse(server).hostname
        out = subprocess.check_output(
            ['ssh', '-o', 'ConnectTimeout=3', host,
             'nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits'],
            timeout=10, text=True).strip()
        parts = out.split(',')
        return {'gpu_used_mib': int(parts[0].strip()), 'gpu_free_mib': int(parts[1].strip())}
    except Exception:
        return {}


def run(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    server = args.server
    results = []
    print(f"Output directory: {out}")
    print(f"Server: {server}")

    gpu0 = capture_gpu(server)
    if gpu0:
        print(f"GPU baseline: {gpu0['gpu_used_mib']} MiB used, {gpu0['gpu_free_mib']} MiB free")

    print("\n=== Phase 1: Image-only control (2 consecutive renders) ===")
    if not load_image_model(server, args.image_model):
        print("Cannot load image model; aborting"); return 1
    gpu1 = capture_gpu(server)
    results.append(generate_image(server, 'img_control_1', out))
    results.append(generate_image(server, 'img_control_2', out))

    print("\n=== Phase 2: Video-only control ===")
    if not load_video_model(server, args.video_model):
        print("Cannot load video model; aborting"); return 1
    gpu2 = capture_gpu(server)
    results.append(generate_video(server, 'vid_control_1', out))

    print("\n=== Phase 3: Video -> Image switch ===")
    if not load_image_model(server, args.image_model):
        print("Cannot reload image model; aborting"); return 1
    gpu3 = capture_gpu(server)
    results.append(generate_image(server, 'img_after_video_1', out))
    results.append(generate_image(server, 'img_after_video_2', out))

    print("\n=== Phase 4: Image -> Video -> Image ===")
    if not load_video_model(server, args.video_model):
        print("Cannot reload video model; aborting"); return 1
    gpu4a = capture_gpu(server)
    results.append(generate_video(server, 'vid_after_switch_1', out))
    if not load_image_model(server, args.image_model):
        print("Cannot reload image model after video; aborting"); return 1
    gpu4b = capture_gpu(server)
    results.append(generate_image(server, 'img_after_double_switch', out))

    print("\n=== Phase 5: Final image control ===")
    results.append(generate_image(server, 'img_final_control', out))

    print("\n=== Results Summary ===")
    report = {
        'server': server, 'image_model': args.image_model,
        'video_model': args.video_model,
        'gpu_snapshots': {
            'baseline': gpu0, 'after_image_load': gpu1,
            'after_video_load': gpu2, 'after_video_to_image': gpu3,
            'after_second_video_load': gpu4a, 'after_double_switch': gpu4b,
        },
        'results': results,
    }
    controls = [r for r in results if r['label'].startswith('img_control') and 'sha256' in r]
    switched = [r for r in results if r['label'].startswith('img_after') and 'sha256' in r]
    final = [r for r in results if r['label'] == 'img_final_control' and 'sha256' in r]
    if controls and switched:
        control_hash = controls[0]['sha256']
        mismatch = sum(1 for r in switched if r.get('sha256') != control_hash)
        report['image_hash_comparison'] = {
            'control_sha256': control_hash,
            'switched_match_control': len(switched) - mismatch,
            'switched_differ': mismatch,
        }
        if mismatch > 0:
            print(f"  WARNING: {mismatch} post-switch image(s) differ from control")
            for r in switched:
                if r.get('sha256') != control_hash:
                    print(f"    {r['label']}: {r['sha256'][:16]}...")
        else:
            print("  All post-switch images match control (byte-identical)")
    if controls and final:
        if final[0].get('sha256') == controls[0].get('sha256'):
            print("  Final control matches initial control")
        else:
            print("  WARNING: Final control differs from initial control")
    report_path = out / 'report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n')
    print(f"\nFull report: {report_path}")
    print("Visual inspection required for all generated outputs.")
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Image/video switching regression test')
    parser.add_argument('--server', required=True)
    parser.add_argument('--image-model', required=True)
    parser.add_argument('--video-model', required=True)
    parser.add_argument('--out', required=True)
    sys.exit(run(parser.parse_args()))
