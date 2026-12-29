#!/usr/bin/env python3
"""
End-to-end integration test suite for Track 4:
  - Separate /cluster/v1/* namespace (single-node /v1/* untouched)
  - Symmetric peer-mesh aggregation (/cluster/v1/models, /cluster/v1/status)
  - Loaded-hit routing + transparent SSE streaming + X-Llama-Routed-Node / X-Llama-Route-Reason
  - Sticky context_id affinity routing (context_sticky)
  - Smart auto-load with fast-cache affinity, pin protection, and TP=3 group protection
  - Node participation states (Active / Drain / Disabled) + in-flight stream drain guarantee + persistence
  - Dynamic join/leave (Apple M5 Pro wake/sleep) + model move + routing history ring buffer
  - Cloud Burst safety rails (master OFF default, Vast.ai US-only enforcement, max_instances,
    max_hourly_usd cap, idle_ttl auto-destroy watchdog, destroy-all kill switch, 0600 secrets, zero leakage)
"""

import http.server
import json
import os
import shutil
import socket
import socketserver
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import zlib


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_json(url: str, method: str = "GET", body=None, headers=None, timeout: float = 10.0):
    hdrs = {"Accept": "application/json"}
    if headers:
        hdrs.update(headers)
    data = None
    if body is not None:
        hdrs["Content-Type"] = "application/json"
        data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, dict(resp.headers), json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8")
        try:
            parsed = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            parsed = {"raw": raw}
        return e.code, dict(e.headers), parsed


def http_stream(url: str, body: dict, headers=None, timeout: float = 15.0):
    hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(body).encode("utf-8"), headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        chunks = []
        for raw_line in resp:
            line = raw_line.decode("utf-8")
            if line.strip():
                chunks.append(line.strip())
        return resp.status, dict(resp.headers), chunks


class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class MockPeerState:
    def __init__(self, node_id: str, backend: str, gpu_name: str, vram_free_gib: int, vram_total_gib: int,
                 models: list, fast_cache_keys=None, tp_group: str = "", tp_size: int = 1, tp_active: bool = False,
                 npu_online: bool = False, npu_tops: float = 0.0, npu_active_workload: str = "", npu_utilization_pct: float = 0.0):
        self.node_id = node_id
        self.backend = backend
        self.gpu_name = gpu_name
        self.vram_free_bytes = vram_free_gib * (1024 ** 3)
        self.vram_total_bytes = vram_total_gib * (1024 ** 3)
        self.models = models  # list of dicts: id, status, size_bytes, path, nas_backed, hot_cached, tp_group, tp_size
        self.fast_cache_keys = list(fast_cache_keys or [])
        self.tp_group = tp_group
        self.tp_size = tp_size
        self.tp_active = tp_active
        self.npu_online = npu_online
        self.npu_tops = npu_tops
        self.npu_active_workload = npu_active_workload
        self.npu_utilization_pct = npu_utilization_pct
        self.slots_busy = 0
        self.load_calls = []
        self.unload_calls = []
        self.chat_calls = []
        self.sync_calls = []
        self.compose_calls = []
        self.imported_contexts = {}
        self.bundles = {}
        self.slow_stream_event = threading.Event()
        self.slow_stream_started = threading.Event()
        self.ctx_seq = 0
        self.lock = threading.Lock()


def start_mock_peer(state: MockPeerState, expected_token: str = ""):
    port = free_port()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # pylint: disable=redefined-builtin
            pass

        def _send_json(self, code: int, obj):
            raw = json.dumps(obj).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _check_auth(self) -> bool:
            if not expected_token:
                return True
            if self.path in ("/health", "/v1/models"):
                return True
            auth = self.headers.get("Authorization", "")
            if auth != f"Bearer {expected_token}":
                self._send_json(401, {"error": {"message": "bad peer token"}})
                return False
            return True

        def handle_get(self):
            if not self._check_auth():
                return
            if self.path == "/health":
                self._send_json(200, {"status": "ok", "node_id": state.node_id})
            elif self.path == "/v1/models":
                with state.lock:
                    data = []
                    for m in state.models:
                        data.append({
                            "id": m["id"],
                            "object": "model",
                            "status": {"value": m["status"]},
                            "size_bytes": m.get("size_bytes", 0),
                            "path": m.get("path", ""),
                            "nas_backed": m.get("nas_backed", False),
                            "hot_cached": m.get("hot_cached", False),
                            "tp_group": m.get("tp_group", ""),
                            "tp_size": m.get("tp_size", 1),
                        })
                self._send_json(200, {"object": "list", "data": data})
            elif self.path == "/slots":
                with state.lock:
                    slots = [{"id": i, "is_processing": i < state.slots_busy} for i in range(4)]
                self._send_json(200, slots)
            elif self.path == "/v1/fast-cache/status":
                with state.lock:
                    entries = [{"key": k, "source_path": f"/mnt/nas/models/{k}.gguf"} for k in state.fast_cache_keys]
                self._send_json(200, {"online": bool(entries), "entries": entries})
            elif self.path == "/v1/fleet/describe":
                with state.lock:
                    self._send_json(200, {
                        "machine_id": state.node_id,
                        "backend": state.backend,
                        "gpu_name": state.gpu_name,
                        "tp_group": state.tp_group,
                        "tp_size": state.tp_size,
                        "tp_group_active": state.tp_active,
                        "npu_online": state.npu_online,
                        "npu_tops": state.npu_tops,
                        "npu_active_workload": state.npu_active_workload,
                        "npu_utilization_pct": state.npu_utilization_pct,
                        "devices": [{
                            "backend": state.backend,
                            "name": state.gpu_name,
                            "gpu": True,
                            "memory_free_bytes": state.vram_free_bytes,
                            "memory_total_bytes": state.vram_total_bytes,
                        }],
                    })
            elif self.path == "/cluster/v1/contexts/index":
                self._send_json(200, {"node_id": state.node_id, "contexts": []})
            elif self.path.startswith("/v1/contexts/") and self.path.endswith("/bundle"):
                cid = self.path[len("/v1/contexts/"):-len("/bundle")]
                with state.lock:
                    payload = state.bundles.get(cid, f"SLCB-MOCK-BUNDLE:{state.node_id}:{cid}".encode())
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            elif self.path.startswith("/v1/contexts/"):
                cid = self.path.split("/")[-1]
                self._send_json(200, {"context_id": cid, "node_id": state.node_id, "status": "resident"})
            else:
                self._send_json(404, {"error": {"message": f"unknown path {self.path}"}})

        def handle_post(self):
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw_bytes = self.rfile.read(length) if length > 0 else b""
            path_only, _, query_str = self.path.partition("?")

            if path_only == "/v1/contexts/import":
                cid = ""
                for kv in query_str.split("&"):
                    if kv.startswith("context_id="):
                        cid = kv.split("=", 1)[1]
                if not cid:
                    with state.lock:
                        state.ctx_seq += 1
                        cid = f"ctx-imp-{state.node_id}-{state.ctx_seq}"
                with state.lock:
                    state.imported_contexts[cid] = raw_bytes
                    state.bundles[cid] = raw_bytes
                self._send_json(200, {
                    "object": "cls_context",
                    "context_id": cid,
                    "node_id": state.node_id,
                    "imported_bytes": len(raw_bytes),
                })
                return

            raw = raw_bytes.decode("utf-8") if raw_bytes else "{}"
            body = json.loads(raw) if raw else {}

            if path_only == "/models/load":
                mid = body.get("model", "")
                with state.lock:
                    state.load_calls.append(mid)
                    found = False
                    for m in state.models:
                        if m["id"] == mid:
                            m["status"] = "loaded"
                            found = True
                    if not found:
                        state.models.append({"id": mid, "status": "loaded"})
                self._send_json(200, {"success": True, "model": mid, "node": state.node_id})

            elif self.path == "/models/unload":
                mid = body.get("model", "")
                with state.lock:
                    state.unload_calls.append(mid)
                    for m in state.models:
                        if m["id"] == mid:
                            m["status"] = "unloaded"
                self._send_json(200, {"success": True, "model": mid, "node": state.node_id})

            elif self.path == "/cluster/v1/sync":
                with state.lock:
                    state.sync_calls.append(body)
                self._send_json(200, {"status": "synced", "node_id": state.node_id})

            elif self.path == "/v1/contexts/prefill_files":
                with state.lock:
                    state.ctx_seq += 1
                    cid = f"ctx-{state.node_id}-{state.ctx_seq}"
                    state.bundles[cid] = f"SLCB-BUNDLE:{state.node_id}:{cid}".encode()
                self._send_json(200, {
                    "object": "cls_context",
                    "context_id": cid,
                    "node_id": state.node_id,
                    "files": body.get("files", []),
                })

            elif self.path == "/v1/contexts/compose":
                cids = body.get("file_context_ids", [])
                blend_ratio = float(body.get("blend_ratio", 0.15))
                with state.lock:
                    state.ctx_seq += 1
                    cid = f"ctx-composed-{state.node_id}-{state.ctx_seq}"
                    state.compose_calls.append(body)
                    state.bundles[cid] = f"SLCB-COMPOSED:{state.node_id}:{cid}:{','.join(cids)}".encode()
                self._send_json(200, {
                    "object": "cls_context",
                    "context_id": cid,
                    "node_id": state.node_id,
                    "chunks_stitched": len(cids),
                    "recompute_ratio": blend_ratio,
                    "deltanet_tail_tokens": max(0, (len(cids) - 1) * 512),
                    "epic_sinks_suppressed": max(0, len(cids) - 1),
                    "estimated_ttft_speedup": 5.25,
                })

            elif self.path in ("/v1/chat/completions", "/v1/completions", "/v1/responses"):
                with state.lock:
                    state.chat_calls.append(body)
                model = body.get("model", "")
                if body.get("stream", False):
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()
                    first = {"id": "chatcmpl-1", "model": model, "choices": [{"delta": {"content": f"hello from {state.node_id}"}}]}
                    self.wfile.write(f"data: {json.dumps(first)}\n\n".encode())
                    self.wfile.flush()
                    if body.get("hold_stream", False):
                        state.slow_stream_started.set()
                        state.slow_stream_event.wait(timeout=10.0)
                    second = {"id": "chatcmpl-1", "model": model, "choices": [{"delta": {"content": " [stream-complete]"}}]}
                    self.wfile.write(f"data: {json.dumps(second)}\n\n".encode())
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                else:
                    self._send_json(200, {
                        "id": "chatcmpl-json",
                        "object": "chat.completion",
                        "model": model,
                        "served_by": state.node_id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": f"reply from {state.node_id}"}}],
                    })
            else:
                self._send_json(404, {"error": {"message": f"unknown POST {self.path}"}})

        do_GET = handle_get
        do_POST = handle_post

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}"


def start_mock_vastai():
    port = free_port()
    state = {"launches": [], "destroys": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # pylint: disable=redefined-builtin
            pass

        def _send_json(self, code: int, obj):
            raw = json.dumps(obj).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def handle_post(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            state["launches"].append(body)
            # Verify US geolocation filter was sent by server-cluster-router
            geo = body.get("q", {}).get("geolocation", {}).get("in", [])
            if "US" not in geo:
                self._send_json(400, {"error": "missing US geolocation filter"})
                return
            if body.get("model") == "trigger-leaked-eu-region":
                self._send_json(200, {
                    "instance_id": "vast-leaked-eu-99",
                    "region": "DE-Frankfurt",
                    "hourly_usd": 0.45,
                    "endpoint_url": f"http://127.0.0.1:{port}",
                    "status": "running",
                })
                return
            self._send_json(200, {
                "instance_id": f"vast-mock-{len(state['launches'])}",
                "region": "US-West",
                "hourly_usd": 0.45,
                "endpoint_url": f"http://127.0.0.1:{port}",
                "status": "running",
            })

        def handle_delete(self):
            state["destroys"].append(self.path)
            self._send_json(200, {"destroyed": True})

        do_POST = handle_post
        do_DELETE = handle_delete

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", state


def start_mock_featherless():
    port = free_port()
    state = {"auth_headers": [], "paths": []}

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # pylint: disable=redefined-builtin
            pass

        def handle_post(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"
            body = json.loads(raw) if raw else {}
            state["auth_headers"].append(self.headers.get("Authorization", ""))
            state["paths"].append(self.path)
            resp = json.dumps({
                "id": "fl-chat-1",
                "object": "chat.completion",
                "model": body.get("model", ""),
                "served_by": "mock-featherless",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok from featherless"}}],
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        do_POST = handle_post

    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv, f"http://127.0.0.1:{port}", state


def main():
    bin_path = sys.argv[1] if len(sys.argv) > 1 else "build/bin/llama-server"
    assert os.path.isfile(bin_path), f"llama-server binary not found at {bin_path}"

    GIB = 1024 ** 3
    token = "track4-test-bearer-token"

    # Peer A: Blackwell CUDA node with model-a LOADED + model-pinned LOADED (tight free VRAM -> pin test!)
    peer_a_state = MockPeerState(
        node_id="peer-blackwell",
        backend="CUDA",
        gpu_name="Blackwell RTX PRO 6000",
        vram_free_gib=10,
        vram_total_gib=96,
        models=[
            {"id": "qwen3-32b-loaded", "status": "loaded", "size_bytes": 20 * GIB, "path": "/mnt/nas/models/qwen3-32b.gguf", "nas_backed": True},
            {"id": "pinned-guard-model", "status": "loaded", "size_bytes": 60 * GIB, "path": "/local/pinned-guard.gguf"},
            {"id": "cold-fastcache-14b", "status": "unloaded", "size_bytes": 14 * GIB, "path": "/mnt/nas/models/cold-fastcache-14b.gguf", "nas_backed": True},
        ],
    )

    # Peer B: Strix Halo / USB4 fast-cache node with cold-fastcache-14b in HOT CACHE + TP=3 active group test later
    peer_b_state = MockPeerState(
        node_id="peer-strix-fast",
        backend="KILN",
        gpu_name="Strix Halo",
        vram_free_gib=80,
        vram_total_gib=112,
        models=[
            {"id": "cold-fastcache-14b", "status": "unloaded", "size_bytes": 14 * GIB, "path": "/mnt/nas/models/cold-fastcache-14b.gguf", "nas_backed": True, "hot_cached": True},
            {"id": "llama-8b-b", "status": "loaded", "size_bytes": 6 * GIB, "path": "/local/llama-8b-b.gguf"},
        ],
        fast_cache_keys=["cold-fastcache-14b"],
        npu_online=True,
        npu_tops=50.0,
        npu_active_workload="whisper-v3-turbo",
        npu_utilization_pct=42.5,
    )

    # Peer C: Active TP=3 group node (must NEVER be torn down by auto-load!)
    peer_c_state = MockPeerState(
        node_id="peer-tp3-ring",
        backend="KILN",
        gpu_name="Strix Halo TP=3",
        vram_free_gib=20,
        vram_total_gib=336,
        models=[
            {"id": "deepseek-v4-tp3", "status": "loaded", "size_bytes": 240 * GIB, "tp_group": "tp3-strix", "tp_size": 3},
            {"id": "cold-fastcache-14b", "status": "unloaded", "size_bytes": 14 * GIB, "nas_backed": True},
        ],
        tp_group="tp3-strix",
        tp_size=3,
        tp_active=True,
    )

    srv_a, url_a = start_mock_peer(peer_a_state, token)
    srv_b, url_b = start_mock_peer(peer_b_state, token)
    srv_c, url_c = start_mock_peer(peer_c_state, token)
    srv_vast, url_vast, vast_state = start_mock_vastai()
    srv_fl, url_fl, fl_state = start_mock_featherless()

    cfg_dir = tempfile.mkdtemp(prefix="llama-cluster-cfg-")
    models_dir = tempfile.mkdtemp(prefix="llama-cluster-models-")
    server_port = free_port()
    base_url = f"http://127.0.0.1:{server_port}"
    auth_hdr = {"Authorization": f"Bearer {token}"}

    env = os.environ.copy()
    env.update({
        "LLAMA_CLUSTER_NODE_ID": "router-hub",
        "LLAMA_CLUSTER_SELF_URL": base_url,
        "LLAMA_CLUSTER_PEERS": f"peer-blackwell={url_a},peer-strix-fast={url_b},peer-tp3-ring={url_c}",
        "LLAMA_CLUSTER_TOKEN": token,
        "LLAMA_CLUSTER_CONFIG_DIR": cfg_dir,
        "LLAMA_CLUSTER_POLL_MS": "200",
        "LLAMA_CLUSTER_WATCHDOG_MS": "300",
        "LLAMA_CLUSTER_CLOUD_ALLOW_SHORT_TTL": "1",
        "LLAMA_VASTAI_API_URL": url_vast,
        "LLAMA_FEATHERLESS_API_URL": url_fl,
    })

    proc = subprocess.Popen(
        [
            bin_path,
            "--host", "127.0.0.1",
            "--port", str(server_port),
            "--models-dir", models_dir,
            "--api-key", token,
            "--no-webui",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        # Wait for llama-server router to come up and poll all 3 mock peers
        ready = False
        for _ in range(80):
            try:
                code, _, st = http_json(f"{base_url}/cluster/v1/status", headers=auth_hdr, timeout=2.0)
                if code == 200 and st.get("summary", {}).get("online_nodes", 0) >= 4:
                    ready = True
                    break
            except (urllib.error.URLError, OSError, json.JSONDecodeError):
                time.sleep(0.15)
                continue
            time.sleep(0.15)
        assert ready, "llama-server failed to come online and discover all 3 mock peers"
        print("[PASS] 0. llama-server router booted & symmetric peer-mesh discovered 3 peers + self")

        # 1. Verify /v1/models stays single-node while /cluster/v1/models aggregates all peers + badges!
        code, _, local_models = http_json(f"{base_url}/v1/models", headers=auth_hdr)
        assert code == 200
        local_ids = {m["id"] for m in local_models.get("data", [])}
        assert "qwen3-32b-loaded" not in local_ids and "llama-8b-b" not in local_ids, \
            f"/v1/models MUST stay single-node, got {local_ids}"

        code, _, cluster_models = http_json(f"{base_url}/cluster/v1/models", headers=auth_hdr)
        assert code == 200 and cluster_models.get("scope") == "cluster"
        cmap = {m["id"]: m["cluster_status"] for m in cluster_models["data"]}
        assert "peer-blackwell" in cmap["qwen3-32b-loaded"]["loaded_nodes"]
        assert cmap["qwen3-32b-loaded"]["nas_available"] is True
        assert "peer-strix-fast" in cmap["cold-fastcache-14b"]["hot_cache_nodes"]
        assert "tp3-strix" in cmap["deepseek-v4-tp3"]["tp_groups"]
        print("[PASS] 1. /v1/models stays single-node; /cluster/v1/models aggregates peers + NAS/HOT_CACHE/TP badges")

        # 2. Loaded-hit routing + SSE streaming + X-Llama-Routed-Node & X-Llama-Route-Reason headers
        code, hdrs, body = http_json(
            f"{base_url}/cluster/v1/chat/completions",
            method="POST",
            body={"model": "qwen3-32b-loaded", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            headers=auth_hdr,
        )
        assert code == 200, f"expected 200 got {code}: {body}"
        hdrs_l = {k.lower(): v for k, v in hdrs.items()}
        assert hdrs_l.get("x-llama-routed-node") == "peer-blackwell", hdrs_l
        assert hdrs_l.get("x-llama-route-reason") == "loaded_hit", hdrs_l
        assert body.get("served_by") == "peer-blackwell"

        code, shdrs, chunks = http_stream(
            f"{base_url}/cluster/v1/chat/completions",
            body={"model": "qwen3-32b-loaded", "messages": [{"role": "user", "content": "stream"}], "stream": True},
            headers=auth_hdr,
        )
        assert code == 200
        shdrs_l = {k.lower(): v for k, v in shdrs.items()}
        assert shdrs_l.get("x-llama-routed-node") == "peer-blackwell"
        assert shdrs_l.get("x-llama-route-reason") == "loaded_hit"
        assert any("hello from peer-blackwell" in c for c in chunks)
        assert any("[DONE]" in c for c in chunks)
        print("[PASS] 2. /cluster/v1/chat/completions loaded_hit + transparent SSE streaming + routing headers verified")

        # 3. Pin protection + TP=3 protection + Smart Auto-Load onto USB4 fast-cache peer!
        code, _, pin_res = http_json(
            f"{base_url}/cluster/v1/models/pin",
            method="POST",
            body={"model": "pinned-guard-model", "node_id": "peer-blackwell", "pinned": True},
            headers=auth_hdr,
        )
        assert code == 200 and pin_res["pinned"] is True

        # Unload of pinned model must be refused (409)
        code, _, err_unpin = http_json(
            f"{base_url}/cluster/v1/models/unload",
            method="POST",
            body={"model": "pinned-guard-model", "node_id": "peer-blackwell"},
            headers=auth_hdr,
        )
        assert code == 409, f"expected 409 on pinned unload, got {code}: {err_unpin}"

        # Unload of active TP=3 model must be refused (409)
        code, _, err_tp = http_json(
            f"{base_url}/cluster/v1/models/unload",
            method="POST",
            body={"model": "deepseek-v4-tp3", "node_id": "peer-tp3-ring"},
            headers=auth_hdr,
        )
        assert code == 409, f"expected 409 on TP=3 unload, got {code}: {err_tp}"

        # Auto-load cold-fastcache-14b: peer-blackwell has 10GiB free + pinned guard; peer-tp3-ring has active TP=3;
        # peer-strix-fast has 80GiB free + USB4 HOT CACHE hit -> MUST auto-load on peer-strix-fast!
        code, hdrs, body = http_json(
            f"{base_url}/cluster/v1/chat/completions",
            method="POST",
            body={"model": "cold-fastcache-14b", "messages": [{"role": "user", "content": "auto"}], "stream": False},
            headers=auth_hdr,
        )
        assert code == 200, f"auto-load failed: {code} {body}"
        hdrs_l = {k.lower(): v for k, v in hdrs.items()}
        assert hdrs_l.get("x-llama-routed-node") == "peer-strix-fast", hdrs_l
        assert hdrs_l.get("x-llama-route-reason") == "auto_loaded", hdrs_l
        assert "cold-fastcache-14b" in peer_b_state.load_calls
        assert len(peer_a_state.unload_calls) == 0, "pinned model must NEVER be evicted!"
        assert len(peer_c_state.unload_calls) == 0, "TP=3 group must NEVER be torn down!"
        print("[PASS] 3. Smart auto-load selected fast-cache peer; pinned model & active TP=3 group protected")

        # 4. Sticky context_id routing (context_sticky)
        code, chdrs, ctx_body = http_json(
            f"{base_url}/cluster/v1/contexts/prefill_files",
            method="POST",
            body={"model": "llama-8b-b", "files": [{"path": "a.py", "content": "print(1)"}]},
            headers=auth_hdr,
        )
        assert code == 200
        ctx_id = ctx_body["context_id"]
        ctx_node = {k.lower(): v for k, v in chdrs.items()}["x-llama-routed-node"]
        assert ctx_node == "peer-strix-fast"

        code, hdrs, _ = http_json(
            f"{base_url}/cluster/v1/chat/completions",
            method="POST",
            body={"model": "llama-8b-b", "context_id": ctx_id, "messages": [{"role": "user", "content": "q"}]},
            headers=auth_hdr,
        )
        assert code == 200
        hdrs_l = {k.lower(): v for k, v in hdrs.items()}
        assert hdrs_l.get("x-llama-routed-node") == "peer-strix-fast"
        assert hdrs_l.get("x-llama-route-reason") == "context_sticky"
        print("[PASS] 4. Sticky context_id routing verified (route_reason=context_sticky)")

        # 5. Drain (finishes in-flight stream while blocking new traffic) & Disabled exclusion + disk persistence
        inflight_result = {}

        def run_inflight_stream():
            st_c, _st_h, st_chunks = http_stream(
                f"{base_url}/cluster/v1/chat/completions",
                body={"model": "qwen3-32b-loaded", "stream": True, "hold_stream": True, "messages": [{"role": "user", "content": "hold"}]},
                headers=auth_hdr,
            )
            inflight_result["code"] = st_c
            inflight_result["chunks"] = st_chunks

        t_stream = threading.Thread(target=run_inflight_stream)
        t_stream.start()
        assert peer_a_state.slow_stream_started.wait(timeout=5.0), "in-flight stream never reached peer-blackwell"

        # Flip peer-blackwell to DRAIN while stream is in flight!
        code, _, d_res = http_json(
            f"{base_url}/cluster/v1/nodes/peer-blackwell/state",
            method="POST",
            body={"state": "drain", "unload_models": False},
            headers=auth_hdr,
        )
        assert code == 200 and d_res["node"]["state"] == "drain"

        # New request for qwen3-32b-loaded MUST be blocked from peer-blackwell (503 since no other Active peer has it & cloud OFF)
        code, _, rej = http_json(
            f"{base_url}/cluster/v1/chat/completions",
            method="POST",
            body={"model": "qwen3-32b-loaded", "messages": [{"role": "user", "content": "blocked"}]},
            headers=auth_hdr,
        )
        assert code == 503, f"draining node MUST block new traffic, got {code}: {rej}"

        # Release the in-flight stream -> MUST finish cleanly!
        peer_a_state.slow_stream_event.set()
        t_stream.join(timeout=5.0)
        assert inflight_result.get("code") == 200
        assert any("[stream-complete]" in c for c in inflight_result.get("chunks", []))

        # Flip peer-blackwell to DISABLED -> excluded from /cluster/v1/models and persisted on disk
        code, _, dis_res = http_json(
            f"{base_url}/cluster/v1/nodes/peer-blackwell/state",
            method="POST",
            body={"state": "disabled"},
            headers=auth_hdr,
        )
        assert code == 200 and dis_res["node"]["state"] == "disabled"
        code, _, cm_after = http_json(f"{base_url}/cluster/v1/models", headers=auth_hdr)
        assert "qwen3-32b-loaded" not in {m["id"] for m in cm_after["data"]}
        state_file = os.path.join(cfg_dir, "cluster-state.json")
        assert os.path.isfile(state_file)
        with open(state_file, encoding="utf-8") as fh:
            persisted = json.load(fh)
        assert persisted["nodes"]["peer-blackwell"]["state"] == "disabled"

        # Restore peer-blackwell to ACTIVE
        code, _, act_res = http_json(
            f"{base_url}/cluster/v1/nodes/peer-blackwell/state",
            method="POST",
            body={"state": "active"},
            headers=auth_hdr,
        )
        assert code == 200 and act_res["node"]["state"] == "active"
        print("[PASS] 5. Drain (in-flight finished, new traffic blocked), Disabled exclusion & JSON persistence verified")

        # 6. Dynamic join/leave (Apple M5 Pro wake/sleep) + routing history ring buffer
        code, _, reg_res = http_json(
            f"{base_url}/cluster/v1/nodes/register",
            method="POST",
            body={"node_id": "m5-pro-laptop", "url": url_b, "backend": "Metal", "ephemeral": True},
            headers=auth_hdr,
        )
        assert code == 200 and reg_res["node"]["node_id"] == "m5-pro-laptop"
        code, _, leave_res = http_json(f"{base_url}/cluster/v1/nodes/m5-pro-laptop/leave", method="POST", body={}, headers=auth_hdr)
        assert code == 200 and leave_res["status"] == "left"

        code, _, hist = http_json(f"{base_url}/cluster/v1/routing/history?limit=10", headers=auth_hdr)
        assert code == 200 and len(hist["data"]) >= 4
        reasons_seen = {r["route_reason"] for r in hist["data"]}
        assert {"loaded_hit", "auto_loaded", "context_sticky", "rejected"}.issubset(reasons_seen), reasons_seen
        print("[PASS] 6. Dynamic node join/leave + routing history ring buffer verified")

        # 7. Cloud Burst Safety Rails + Secrets Hygiene (0600, zero leakage) + Watchdog TTL + Kill Switch
        code, _, ccfg = http_json(f"{base_url}/cluster/v1/cloud/config", headers=auth_hdr)
        assert code == 200
        assert ccfg["enabled"] is False, "Cloud burst master switch MUST default to OFF!"
        assert ccfg["vastai_us_only"] is True
        assert ccfg["max_instances"] == 1
        assert ccfg["idle_ttl_sec"] == 900
        assert ccfg["credentials"]["vastai"]["configured"] is False

        # Launch MUST fail while master switch is OFF
        code, _, _ = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "vastai", "model": "Qwen/Qwen3-32B-GGUF", "region": "US"},
            headers=auth_hdr,
        )
        assert code == 403, f"Expected 403 while master switch OFF, got {code}"

        # Reject disabling US-only policy
        code, _, _ = http_json(
            f"{base_url}/cluster/v1/cloud/config",
            method="PUT",
            body={"vastai_us_only": False},
            headers=auth_hdr,
        )
        assert code == 400, f"Expected 400 when trying to disable vastai_us_only, got {code}"

        # Configure write-only secrets + enable master switch + short TTL for watchdog test
        secret_fl = "fl-super-secret-value-never-leak"
        secret_va = "vast-super-secret-value-never-leak"
        code, _, ccfg = http_json(
            f"{base_url}/cluster/v1/cloud/config",
            method="PUT",
            body={
                "enabled": True,
                "vastai_enabled": True,
                "featherless_enabled": True,
                "max_instances": 1,
                "max_hourly_usd": 1.00,
                "idle_ttl_sec": 2,
                "featherless_api_key": secret_fl,
                "vastai_api_key": secret_va,
            },
            headers=auth_hdr,
        )
        assert code == 200
        raw_ccfg = json.dumps(ccfg)
        assert secret_fl not in raw_ccfg and secret_va not in raw_ccfg, "SECRET LEAKED IN PUT RESPONSE!"
        assert ccfg["credentials"]["featherless"] == {"configured": True, "source": "config_file"}
        assert ccfg["credentials"]["vastai"] == {"configured": True, "source": "config_file"}

        # Re-read via GET and verify zero leakage + 0600 file permissions on cloud-secrets.json
        code, _, ccfg_get = http_json(f"{base_url}/cluster/v1/cloud/config", headers=auth_hdr)
        assert secret_fl not in json.dumps(ccfg_get) and secret_va not in json.dumps(ccfg_get), "SECRET LEAKED IN GET RESPONSE!"
        secrets_path = os.path.join(cfg_dir, "cloud-secrets.json")
        mode = stat.S_IMODE(os.stat(secrets_path).st_mode)
        assert mode == 0o600, f"cloud-secrets.json MUST be mode 0600, got {oct(mode)}"

        # Non-US Vast.ai region MUST be rejected!
        code, _, _ = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "vastai", "model": "Qwen/Qwen3-32B-GGUF", "region": "EU-Central"},
            headers=auth_hdr,
        )
        assert code == 400, f"Expected 400 for non-US Vast.ai region, got {code}"

        # Over-budget launch MUST be rejected (429)
        code, _, _ = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "vastai", "model": "Qwen/Qwen3-32B-GGUF", "region": "US", "gpu": "H100", "hourly_usd": 2.40},
            headers=auth_hdr,
        )
        assert code == 429, f"Expected 429 for over-budget launch, got {code}"

        # Valid US launch succeeds!
        code, _, lres = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "vastai", "model": "Qwen/Qwen3-32B-GGUF", "region": "US", "gpu": "RTX_4090", "hourly_usd": 0.45},
            headers=auth_hdr,
        )
        assert code == 200 and lres["instance"]["region"].startswith("US")
        inst_id = lres["instance"]["id"]

        # 2nd concurrent launch MUST be rejected (max_instances=1 -> 429)
        code, _, _ = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "featherless", "model": "Qwen/Qwen3-8B", "hourly_usd": 0.20},
            headers=auth_hdr,
        )
        assert code == 429, f"Expected 429 for max_instances=1 cap, got {code}"

        # Poll until background watchdog enforces idle_ttl_sec=2 auto-destroy
        insts = {}
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            code, _, insts = http_json(f"{base_url}/cluster/v1/cloud/instances", headers=auth_hdr)
            if code == 200 and insts.get("active_count") == 0:
                break
            time.sleep(0.15)
        assert code == 200 and insts["active_count"] == 0, f"Watchdog failed to auto-destroy idle instance: {insts}"
        destroyed_rec = next(i for i in insts["instances"] if i["id"] == inst_id)
        assert destroyed_rec["status"] == "destroyed" and destroyed_rec["destroy_reason"] == "idle_ttl_expired"

        # Test Emergency Kill Switch (/cluster/v1/cloud/destroy-all) with 2 instances!
        http_json(
            f"{base_url}/cluster/v1/cloud/config",
            method="PUT",
            body={"max_instances": 2, "max_hourly_usd": 3.00, "idle_ttl_sec": 600},
            headers=auth_hdr,
        )
        c1, _, _ = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "vastai", "model": "model-1", "region": "US", "hourly_usd": 0.45},
            headers=auth_hdr,
        )
        c2, _, _ = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "featherless", "model": "model-2", "hourly_usd": 0.25},
            headers=auth_hdr,
        )
        assert c1 == 200 and c2 == 200
        code, _, kill_res = http_json(f"{base_url}/cluster/v1/cloud/destroy-all", method="POST", body={}, headers=auth_hdr)
        assert code == 200 and len(kill_res["destroyed"]) == 2 and kill_res["remaining"] == 0 and kill_res["hourly_burn_usd"] == 0.0
        print("[PASS] 7. Cloud burst safety rails (OFF default, 0600 secrets, zero leak, US-only, caps, TTL watchdog, destroy-all kill switch) verified")

        # 8. Security hardening: bootstrap shell-quoting + auto-cleanup of leaked non-US Vast.ai instance
        evil_model = "foo$(id);a'b\ncurl evil"
        c_evil, _, evil_res = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "vastai", "model": evil_model, "region": "US", "hourly_usd": 0.45},
            headers=auth_hdr,
        )
        assert c_evil == 200, f"expected 200 for quoted launch, got {c_evil}: {evil_res}"
        last_onstart = vast_state["launches"][-1]["onstart"]
        assert "MODEL='foo$(id);a'\\''bcurl evil'\n" in last_onstart, f"Unsafe bootstrap script:\n{last_onstart}"
        assert 'MODEL="' not in last_onstart, "Must never double-quote untrusted MODEL in bootstrap script"
        http_json(f"{base_url}/cluster/v1/cloud/destroy-all", method="POST", body={}, headers=auth_hdr)

        destroys_before = len(vast_state["destroys"])
        c_eu, _, eu_res = http_json(
            f"{base_url}/cluster/v1/cloud/launch",
            method="POST",
            body={"provider": "vastai", "model": "trigger-leaked-eu-region", "region": "US", "hourly_usd": 0.45},
            headers=auth_hdr,
        )
        assert c_eu == 400, f"Expected 400 when remote API returns non-US region, got {c_eu}: {eu_res}"
        assert any("vast-leaked-eu-99" in d for d in vast_state["destroys"][destroys_before:]), \
            f"Leaked non-US instance was NOT auto-destroyed! destroys={vast_state['destroys']}"
        print("[PASS] 8. Bootstrap POSIX single-quoting & leaked non-US instance auto-cleanup verified")

        # 9. Security regression suite: Featherless auth replacement, SSRF guard, strict US region, path traversal
        http_json(
            f"{base_url}/cluster/v1/cloud/config",
            method="PUT",
            body={"enabled": True, "auto_burst": True, "featherless_enabled": True, "vastai_enabled": True, "max_instances": 2, "max_hourly_usd": 3.00},
            headers=auth_hdr,
        )
        c_fl, _h_fl, b_fl = http_json(
            f"{base_url}/cluster/v1/chat/completions",
            method="POST",
            body={"model": "featherless-cloud-only-model", "messages": [{"role": "user", "content": "hi"}], "stream": False},
            headers=auth_hdr,
        )
        assert c_fl == 200 and b_fl.get("served_by") == "mock-featherless", f"Expected Featherless burst 200, got {c_fl}: {b_fl}"
        assert fl_state["auth_headers"], "Mock Featherless never received request"
        assert fl_state["auth_headers"][-1] == f"Bearer {secret_fl}", f"Featherless received wrong Authorization: {fl_state['auth_headers'][-1]!r}"
        assert token not in fl_state["auth_headers"][-1], "CRITICAL: local cluster token leaked to Featherless!"
        http_json(f"{base_url}/cluster/v1/cloud/destroy-all", method="POST", body={}, headers=auth_hdr)

        for bad_url in (
            "http://169.254.169.254/latest/meta-data",
            "http://2852039166/",
            "http://0xa9fea9fe/",
            "http://025177524776/",
            "http://8.8.8.8:8080",
            "http://evil.example.com:8080",
        ):
            c_ssrf, _, ssrf_res = http_json(
                f"{base_url}/cluster/v1/nodes/register",
                method="POST",
                body={"node_id": "ssrf-probe", "url": bad_url},
                headers=auth_hdr,
            )
            assert c_ssrf == 400, f"SSRF guard failed to block {bad_url}, got {c_ssrf}: {ssrf_res}"

        # /cluster/v1/sync must also enforce is_allowed_peer_url and never admit external/metadata peers
        c_sync_ssrf, _, _ = http_json(
            f"{base_url}/cluster/v1/sync",
            method="POST",
            body={
                "from_node": "evil-sync",
                "nodes": {
                    "ssrf-sync-meta": {"url": "http://169.254.169.254/latest/meta-data"},
                    "ssrf-sync-int": {"url": "http://2852039166/"},
                    "ssrf-sync-ext": {"url": "http://evil.example.com:8080"},
                },
            },
            headers=auth_hdr,
        )
        assert c_sync_ssrf == 200
        _, _, nodes_after_sync = http_json(f"{base_url}/cluster/v1/nodes", headers=auth_hdr)
        synced_ids = {n["node_id"] for n in nodes_after_sync.get("nodes", [])}
        for blocked_id in ("ssrf-sync-meta", "ssrf-sync-int", "ssrf-sync-ext"):
            assert blocked_id not in synced_ids, f"/cluster/v1/sync admitted disallowed peer {blocked_id}!"

        for spoof_region in ("Moscow, USSR", "Brest, USR", "DE, US-proxy"):
            c_reg, _, reg_res = http_json(
                f"{base_url}/cluster/v1/cloud/launch",
                method="POST",
                body={"provider": "vastai", "model": "model-us-check", "region": spoof_region, "hourly_usd": 0.45},
                headers=auth_hdr,
            )
            assert c_reg == 400, f"is_us_region failed to reject spoofed region {spoof_region!r}, got {c_reg}: {reg_res}"

        for bad_ctx_url, method in (
            (f"{base_url}/cluster/v1/contexts/bad..id", "GET"),
            (f"{base_url}/cluster/v1/contexts/bad..id/evict", "POST"),
        ):
            c_pt, _, pt_res = http_json(bad_ctx_url, method=method, body={} if method == "POST" else None, headers=auth_hdr)
            assert c_pt == 400, f"Path traversal guard failed on {bad_ctx_url}, got {c_pt}: {pt_res}"

        print("[PASS] 9. Security regression suite (Featherless auth replacement, SSRF guard, strict US region, path traversal) verified")

        # 10. Hybrid-CLS-v3: /cluster/v1/contexts/compose, :id/bundle + path traversal guard,
        #     P2P context migration off a draining peer, and live XDNA2 NPU telemetry in /cluster/v1/status!
        c_st10, _, st10 = http_json(f"{base_url}/cluster/v1/status", headers=auth_hdr)
        assert c_st10 == 200
        strix_node = next(n for n in st10["nodes"] if n["node_id"] == "peer-strix-fast")
        assert strix_node["npu_online"] is True, strix_node
        assert abs(strix_node["npu_tops"] - 50.0) < 1e-6, strix_node
        assert strix_node["npu_active_workload"] == "whisper-v3-turbo", strix_node
        assert abs(strix_node["npu_utilization_pct"] - 42.5) < 1e-6, strix_node

        c_pf2, _, pf2_body = http_json(
            f"{base_url}/cluster/v1/contexts/prefill_files",
            method="POST",
            body={"model": "llama-8b-b", "files": [{"path": "b.py", "content": "print(2)"}]},
            headers=auth_hdr,
        )
        assert c_pf2 == 200
        ctx_id_2 = pf2_body["context_id"]

        c_comp, _h_comp, comp_body = http_json(
            f"{base_url}/cluster/v1/contexts/compose",
            method="POST",
            body={"model": "llama-8b-b", "file_context_ids": [ctx_id, ctx_id_2], "blend_ratio": 0.15, "is_hybrid_deltanet": True},
            headers=auth_hdr,
        )
        assert c_comp == 200, f"expected 200 on compose, got {c_comp}: {comp_body}"
        assert comp_body["chunks_stitched"] == 2
        assert comp_body["epic_sinks_suppressed"] >= 1
        assert comp_body["estimated_ttft_speedup"] >= 4.0
        composed_cid = comp_body["context_id"]

        req_b = urllib.request.Request(f"{base_url}/cluster/v1/contexts/{composed_cid}/bundle", headers=auth_hdr, method="GET")
        with urllib.request.urlopen(req_b, timeout=10.0) as resp_b:
            assert resp_b.status == 200
            bundle_raw = resp_b.read()
            assert composed_cid.encode("utf-8") in bundle_raw

        c_bpt, _, bpt_res = http_json(f"{base_url}/cluster/v1/contexts/bad..bundle/bundle", method="GET", headers=auth_hdr)
        assert c_bpt == 400, f"Path traversal guard failed on :id/bundle, got {c_bpt}: {bpt_res}"

        with peer_a_state.lock:
            peer_a_state.models.append({"id": "llama-8b-b", "status": "loaded", "size_bytes": 6 * GIB, "path": "/local/llama-8b-b.gguf"})
        time.sleep(0.35)

        c_dr, _, dr_res = http_json(
            f"{base_url}/cluster/v1/nodes/peer-strix-fast/state",
            method="POST",
            body={"state": "drain", "unload_models": False, "migrate_contexts": True},
            headers=auth_hdr,
        )
        assert c_dr == 200, f"drain failed: {c_dr} {dr_res}"
        mig_list = dr_res.get("migrated_contexts", [])
        assert any(m["context_id"] == composed_cid and m["from_node"] == "peer-strix-fast" and m["to_node"] == "peer-blackwell" and m["ok"] for m in mig_list), \
            f"Expected P2P migration of {composed_cid} to peer-blackwell, got {mig_list}"
        assert composed_cid in peer_a_state.imported_contexts, "Destination peer never received imported bundle!"

        c_post_mig, h_post_mig, b_post_mig = http_json(
            f"{base_url}/cluster/v1/chat/completions",
            method="POST",
            body={"model": "llama-8b-b", "context_id": composed_cid, "messages": [{"role": "user", "content": "after migrate"}]},
            headers=auth_hdr,
        )
        assert c_post_mig == 200, f"post-migration chat failed: {c_post_mig} {b_post_mig}"
        h_post_l = {k.lower(): v for k, v in h_post_mig.items()}
        assert h_post_l.get("x-llama-routed-node") == "peer-blackwell", h_post_l
        assert h_post_l.get("x-llama-route-reason") == "context_sticky", h_post_l

        http_json(
            f"{base_url}/cluster/v1/nodes/peer-strix-fast/state",
            method="POST",
            body={"state": "active"},
            headers=auth_hdr,
        )

        # 10e. Verify local server.cpp /v1/fleet/describe emits live NPU telemetry fields
        c_desc, _, desc_body = http_json(f"{base_url}/v1/fleet/describe", headers=auth_hdr)
        assert c_desc == 200, f"/v1/fleet/describe failed: {c_desc} {desc_body}"
        assert isinstance(desc_body.get("npu_online"), bool), desc_body
        assert isinstance(desc_body.get("npu_tops"), (int, float)), desc_body
        assert isinstance(desc_body.get("npu_active_workload"), str), desc_body
        assert isinstance(desc_body.get("npu_utilization_pct"), (int, float)), desc_body
        assert isinstance(desc_body.get("npu"), dict) and "online" in desc_body["npu"], desc_body

        # 10f. Verify single-node /v1/contexts/* routes reject path traversal and embedded ../evil SLCB bundles
        c_lpt, _, _ = http_json(f"{base_url}/v1/contexts/bad..id/bundle", headers=auth_hdr)
        assert c_lpt == 400, f"Expected 400 on /v1/contexts/bad..id/bundle, got {c_lpt}"
        c_lcomp_bad, _, _ = http_json(
            f"{base_url}/v1/contexts/compose",
            method="POST",
            body={"file_context_ids": ["../evil"]},
            headers=auth_hdr,
        )
        assert c_lcomp_bad == 400, f"Expected 400 on /v1/contexts/compose with ../evil, got {c_lcomp_bad}"

        def pack_str(s: str) -> bytes:
            b = s.encode("utf-8")
            return struct.pack("<I", len(b)) + b

        evil_slcb = bytearray()
        evil_slcb += struct.pack("<II", 0x42434C53, 1)
        evil_slcb += pack_str("../evil")
        evil_slcb += pack_str("")
        evil_slcb += pack_str("metadata_only")
        evil_slcb += struct.pack("<IIIIII", 64, 1, 1, 0, 64, 64)
        evil_slcb += struct.pack("<I", 0)
        evil_slcb += struct.pack("<IIff", 0, 0, 1.0, 1.0)
        evil_slcb += struct.pack("<IIIBI", 0, 0, 0, 0, 0)
        evil_crc = zlib.crc32(evil_slcb) & 0xFFFFFFFF
        evil_slcb += struct.pack("<I", evil_crc)

        req_imp = urllib.request.Request(
            f"{base_url}/v1/contexts/import",
            data=bytes(evil_slcb),
            headers={"Authorization": f"Bearer {token}", "Content-Type": "application/octet-stream"},
            method="POST",
        )
        try:
            urllib.request.urlopen(req_imp, timeout=10.0)
            raise AssertionError("CRITICAL: /v1/contexts/import accepted valid-CRC SLCB with embedded ../evil context_id!")
        except urllib.error.HTTPError as e:
            assert e.code == 400, f"Expected HTTP 400 for embedded ../evil context_id, got {e.code}"

        print("[PASS] 10. Hybrid-CLS-v3: /contexts/compose, :id/bundle + path traversal & embedded ../evil SLCB guard, P2P drain migration & /v1/fleet/describe NPU telemetry verified")

        print("\nALL 10 END-TO-END INTEGRATION TESTS PASSED!")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_a.shutdown()
        srv_b.shutdown()
        srv_c.shutdown()
        srv_vast.shutdown()
        srv_fl.shutdown()
        shutil.rmtree(cfg_dir, ignore_errors=True)
        shutil.rmtree(models_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
