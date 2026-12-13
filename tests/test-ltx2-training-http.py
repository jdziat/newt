#!/usr/bin/env python3
"""Real-process upload integrity and dataset restart regression test (no GPU)."""
import base64
import hashlib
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


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def run(binary):
    with tempfile.TemporaryDirectory(prefix="ltx-http-") as directory:
        root = Path(directory)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
        process = None
        log = (root / "server.log").open("wb")

        def request(method, path, data=None, expected=200):
            body = json.dumps(data).encode() if data is not None else None
            req = urllib.request.Request(url + path, body, {"Content-Type": "application/json"}, method=method)
            try:
                response = urllib.request.urlopen(req, timeout=10)
            except urllib.error.HTTPError as error:
                response = error
            with response:
                result = json.loads(response.read())
                check(response.code == expected, f"{method} {path}: {response.code}, {result}")
                return result

        def start():
            nonlocal process
            process = subprocess.Popen([binary, "--models-dir", str(root / "models"),
                "--no-models-autoload", "--host", "127.0.0.1", "--port", str(port)],
                env=env, stdout=log, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 30
            while time.monotonic() < deadline:
                check(process.poll() is None, "server exited: " + (root / "server.log").read_text())
                try:
                    request("GET", "/health")
                    return
                except (OSError, RuntimeError):
                    time.sleep(0.1)
            raise RuntimeError("server readiness timeout")

        def stop():
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)

        try:
            (root / "models").mkdir()
            start()
            prefix = "/v1/videos/training"
            payload = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=")
            asset = dict(id="reference", sha256=hashlib.sha256(payload).hexdigest(),
                uri='caption"\\\nsource', payload=base64.b64encode(payload).decode(),
                base_model_sha256="b" * 64, encoder_sha256="e" * 64, vae_sha256="a" * 64)
            request("POST", prefix + "/assets", dict(asset, sha256="0" * 64), 400)
            request("POST", prefix + "/assets", dict(asset, role="invalid"), 400)
            request("POST", prefix + "/assets", dict(asset, payload="!!!!"), 400)
            request("POST", prefix + "/assets", asset, 201)
            request("POST", prefix + "/assets", asset, 400)
            request("POST", prefix + "/assets", dict(asset, id="target", role="target_image"), 201)
            invalid_image = b"not an image"
            request("POST", prefix + "/assets", dict(asset, id="invalid-image",
                payload=base64.b64encode(invalid_image).decode(), sha256=hashlib.sha256(invalid_image).hexdigest()), 400)
            dataset = {k: asset[k] for k in ("base_model_sha256", "encoder_sha256", "vae_sha256")}
            dataset.update(id="roundtrip", frames=33, fps=8, reference_ids=["reference"],
                targets=[dict(asset_id="target", caption='pattern "quoted"\ncaption', frame=-1, timestamp_seconds=-1.0)],
                conditioning=[], evaluation=[])
            request("POST", prefix + "/datasets", dict(dataset, reference_ids=["target"]), 400)
            request("POST", prefix + "/datasets", dict(dataset, base_model_sha256="0" * 64), 400)
            request("POST", prefix + "/datasets", dict(dataset, reference_ids=[123]), 400)
            request("POST", prefix + "/datasets", dataset, 201)
            request("DELETE", prefix + "/assets/reference", expected=409)
            request("DELETE", prefix + "/assets/target", expected=409)
            before = request("GET", prefix + "/datasets/roundtrip")
            old_pid = process.pid
            stop()
            check(process.poll() is not None, "old server still live")
            start()
            check(process.pid != old_pid, "server did not restart")
            after = request("GET", prefix + "/datasets/roundtrip")
            check(before == after, "dataset changed across restart")
            for key, value in dataset.items():
                check(after[key] == value, f"lost dataset field: {key}")
            request("DELETE", prefix + "/assets/target", expected=409)
            retained = request("GET", prefix + "/assets/reference")
            check(retained["width"] == 1 and retained["height"] == 1, "image dimensions missing")
            check(retained["payload"] == asset["payload"] and retained["uri"] == asset["uri"], "asset changed")
            print("PASS: upload integrity, escaped metadata, real server restart, full dataset round trip")
        finally:
            stop()
            log.close()


if __name__ == "__main__":
    run(str(Path(sys.argv[1] if len(sys.argv) > 1 else "build/bin/llama-server").resolve()))
