"""Shared helpers of the tensor-parallel training process tests (test-tp-train-cli.py, test-tp-train-server.py): a CPU loopback TP group made of real
processes (llama-tp-worker ranks 1..N-1 + a rank 0), tiny DeepSeek V4 fixtures, adapter comparison through gguf-py."""
import os
import signal
import socket
import subprocess
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(REPO, "gguf-py"))
import gguf  # noqa: E402


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def read_adapter(path):
    r = gguf.GGUFReader(path)
    step = None
    if "llama.tp_train.step" in r.fields:
        step = int(r.fields["llama.tp_train.step"].parts[-1][0])
    tens = {t.name: np.array(t.data, dtype=np.float32).reshape(-1) for t in r.tensors}
    shapes = {t.name: tuple(int(x) for x in t.shape) for t in r.tensors}
    return tens, shapes, step


def adapter_gap(a, b):
    """worst over tensors of max|a-b| / max|b|"""
    ta, sa, _ = read_adapter(a)
    tb, sb, _ = read_adapter(b)
    assert set(ta) == set(tb), "different tensor names"
    worst = 0.0
    for k in ta:
        assert sa[k] == sb[k], "shape differs for %s" % k
        den = float(np.max(np.abs(tb[k]))) or 1e-30
        worst = max(worst, float(np.max(np.abs(ta[k] - tb[k]))) / den)
    return worst


def randomize_adapter(src, dst, seed=11, scale=0.05):
    """A full adapter with the shapes of `src` and N(0, scale) values: the common starting point of the single-process and the TP runs"""
    r = gguf.GGUFReader(src)
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(dst, "deepseek4")
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    for k, f in r.fields.items():
        if k == "adapter.lora.alpha":
            w.add_float32("adapter.lora.alpha", float(f.parts[-1][0]))
    for t in sorted(r.tensors, key=lambda t: t.name):
        w.add_tensor(t.name, rng.normal(0.0, scale, size=tuple(reversed([int(x) for x in t.shape]))).astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def make_corpus(path, n_lines=40, seed=5):
    import random
    random.seed(seed)
    words = "the quick brown fox jumps over lazy dog and cat sat on a mat with hat bat rat".split()
    with open(path, "w") as f:
        f.write("\n".join(" ".join(random.choice(words) for _ in range(12)) for _ in range(n_lines)))


class Group:
    """llama-tp-worker ranks 1..n-1 as processes. Rank 0 is started by the caller with the returned port."""

    def __init__(self, bin_dir, n_ranks=3, threads=2, log_dir="."):
        self.bin_dir = bin_dir
        self.n = n_ranks
        self.port = free_port()
        self.workers = []
        for r in range(1, n_ranks):
            log = open(os.path.join(log_dir, "worker%d-%d.log" % (r, self.port)), "w")
            p = subprocess.Popen([os.path.join(bin_dir, "llama-tp-worker"), "--tp", str(n_ranks), "--tp-rank", str(r), "--tp-hub", "127.0.0.1:%d" % self.port,
                                  "-ngl", "0", "-t", str(threads), "--tp-timeout-ms", "120000"], stdout=log, stderr=subprocess.STDOUT)
            self.workers.append(p)

    def tp_args(self):
        return ["--tp", str(self.n), "--tp-listen-port", str(self.port), "--tp-timeout-ms", "120000"]

    def kill_worker(self, i):
        self.workers[i].send_signal(signal.SIGKILL)

    def wait_all(self, timeout):
        """-> list of worker return codes (None = still running after the timeout)"""
        t0 = time.time()
        out = []
        for p in self.workers:
            left = max(0.1, timeout - (time.time() - t0))
            try:
                out.append(p.wait(timeout=left))
            except subprocess.TimeoutExpired:
                out.append(None)
        return out

    def cleanup(self):
        for p in self.workers:
            if p.poll() is None:
                p.kill()
        for p in self.workers:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass


def wait_for(path, timeout, proc=None):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if os.path.exists(path):
            return True
        if proc is not None and proc.poll() is not None:
            return os.path.exists(path)
        time.sleep(0.05)
    return False
