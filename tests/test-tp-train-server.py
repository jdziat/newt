#!/usr/bin/env python3
"""The training route of llama-server under tensor parallelism on the CPU loopback: rank 0 = llama-server --tp 3, ranks 1 and 2 = llama-tp-worker
processes, the tiny DeepSeek V4 fixture. POST /v1/fine-tuning/jobs fans the job out to every rank (the symmetric driver), status / cancel through the usual routes.
Needs DSV4_TEST_GGUF and BIN_DIR; SKIP without them.

  equals_single   the adapter of the route == the single-process llama-finetune adapter (same corpus, same initial adapter, same schedule)
  cancel_resume   POST .../cancel stops every rank at the same step (status cancelled, checkpoint at that step, the server keeps serving); a second job with
                  lora_init + resume finishes the schedule to the adapter of an uninterrupted job
  kill            SIGKILL a worker mid-job: the server and the other worker exit (the group is gone), no hang
  refusals        what the TP route cannot run is refused with its reason: other architectures' features (packing, auto_lr, embedding, ...), a window beyond the
                  micro-batch, a second concurrent job; sweeps stay refused
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tp_train_common import Group, adapter_gap, free_port, make_corpus, randomize_adapter, read_adapter, wait_for  # noqa: E402

GGUF_DIR = os.environ.get("DSV4_TEST_GGUF")
BIN = os.environ.get("BIN_DIR")
if not GGUF_DIR or not BIN:
    print("test-tp-train-server: SKIP (DSV4_TEST_GGUF / BIN_DIR not set)")
    sys.exit(0)
MODEL = os.path.join(GGUF_DIR, "dsv4-tiny-f32.gguf")
TMP = tempfile.mkdtemp(prefix="tp-train-server-")
ONLY = os.environ.get("TP_SERVER_ONLY", "")
os.environ["LLAMA_DSV4_ACT_SIM"] = "none"
os.environ.setdefault("LLAMA_DSV4_FUSED", "0")


def want(name):
    return not ONLY or ONLY in name


def http(method, url, body=None, timeout=60):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.loads(r.read().decode() or "null")
    except urllib.error.HTTPError as e:
        raw = e.read().decode()
        try:
            return e.code, json.loads(raw)
        except ValueError:
            return e.code, raw


class Server:
    def __init__(self, ub=256):
        self.group = Group(BIN, 3, 2, TMP)
        self.http_port = free_port()
        cmd = [os.path.join(BIN, "llama-server"), "-m", MODEL, "--host", "127.0.0.1", "--port", str(self.http_port), "-c", "256", "-b", "256", "-ub", str(ub), "-fa", "off",
               "-ngl", "0", "-t", "2", "-np", "1", "--no-webui"] + self.group.tp_args()
        self.log = os.path.join(TMP, "server-%d.log" % self.http_port)
        lf = open(self.log, "w")
        self.p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
        self.base = "http://127.0.0.1:%d" % self.http_port
        t0 = time.time()
        while time.time() - t0 < 300:
            if self.p.poll() is not None:
                raise RuntimeError("the server exited with %d:\n%s" % (self.p.returncode, self.tail()))
            try:
                st, _ = http("GET", self.base + "/health", timeout=5)
                if st == 200:
                    return
            except Exception:
                pass
            time.sleep(0.3)
        raise RuntimeError("the server did not come up:\n" + self.tail())

    def tail(self, n=3000):
        try:
            return open(self.log, errors="replace").read()[-n:]
        except OSError:
            return ""

    def job(self, body):
        return http("POST", self.base + "/v1/fine-tuning/jobs", body)

    def status(self, jid):
        return http("GET", self.base + "/v1/fine-tuning/jobs/" + jid)[1]

    def wait_status(self, jid, want_status, timeout=600):
        t0 = time.time()
        while time.time() - t0 < timeout:
            s = self.status(jid)
            if s["status"] in want_status:
                return s
            if self.p.poll() is not None:
                raise RuntimeError("the server died while job %s was %s:\n%s" % (jid, s["status"], self.tail()))
            time.sleep(0.2)
        raise RuntimeError("job %s still %s after %d s" % (jid, self.status(jid)["status"], timeout))

    def stop(self):
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGTERM)
            try:
                self.p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.p.kill()
        self.group.wait_all(30)
        self.group.cleanup()


def single_cli(corpus, out, init, epochs, lr):
    cmd = [os.path.join(BIN, "llama-finetune"), "-m", MODEL, "-f", corpus, "-c", "256", "-b", "256", "-ub", "256", "-fa", "off", "-ngl", "0", "-t", "2", "--lora-rank", "4",
           "--lora-alpha", "4", "--lora-out", out, "-epochs", str(epochs), "-opt", "sgd", "-lr", str(lr), "-val-split", "0", "--lora-init", init]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
    assert r.returncode == 0, r.stdout.decode(errors="replace")[-3000:]


def make_init():
    base = os.path.join(TMP, "init0.gguf")
    corpus = os.path.join(TMP, "c-init.txt")
    make_corpus(corpus, 30)
    cmd = [os.path.join(BIN, "llama-finetune"), "-m", MODEL, "-f", corpus, "-c", "256", "-b", "256", "-ub", "256", "-fa", "off", "-ngl", "0", "-t", "2", "--lora-rank", "4",
           "--lora-alpha", "4", "--lora-out", base, "-epochs", "0", "-opt", "sgd", "-lr", "1", "-val-split", "0"]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    assert r.returncode == 0, r.stdout.decode(errors="replace")[-2000:]
    init = os.path.join(TMP, "init.gguf")
    randomize_adapter(base, init)
    return init


def hp(epochs, lr, **kw):
    h = {"n_epochs": epochs, "learning_rate": lr, "optimizer": "sgd", "validation_split": 0.0, "lora_rank": 4, "lora_alpha": 4.0, "use_lora": True, "max_grad_norm": 1.0}
    h.update(kw)
    return h


def test_equals_single(init):
    print("equals_single: POST /v1/fine-tuning/jobs on llama-server --tp 3 vs single-process llama-finetune")
    corpus = os.path.join(TMP, "c-eq.txt")
    make_corpus(corpus, 22)
    single = os.path.join(TMP, "eq-single.gguf")
    single_cli(corpus, single, init, 1, 0.1)
    srv = Server()
    try:
        out = os.path.join(TMP, "eq-route.gguf")
        st, j = srv.job({"training_data": open(corpus).read(), "save_path": out, "lora_init": init, "hyperparameters": hp(1, 0.1)})
        assert st == 200 and j["status"] in ("pending", "running", "queued"), (st, j)
        done = srv.wait_status(j["id"], ("completed", "failed", "cancelled"))
        assert done["status"] == "completed", "job ended %s: %s\n%s" % (done["status"], done.get("error"), srv.tail())
        gap = adapter_gap(out, single)
        moved = adapter_gap(single, init)
        print("  job %s completed; route adapter vs single-process adapter: worst relative gap %.3e (the training moved the adapter by %.3e)" % (j["id"], gap, moved))
        assert moved > 0.05 and gap < 5e-3, (gap, moved)
        _, _, step = read_adapter(out)
        assert step == 3, step
        # the server serves after the job
        st, _ = http("GET", srv.base + "/health")
        assert st == 200
        print("  PASS")
    finally:
        srv.stop()


def test_cancel_resume(init):
    print("cancel_resume: POST .../cancel, then lora_init + resume")
    corpus = os.path.join(TMP, "c-cr.txt")
    make_corpus(corpus, 22)
    text = open(corpus).read()
    srv = Server()
    try:
        whole = os.path.join(TMP, "cr-whole.gguf")
        st, j = srv.job({"training_data": text, "save_path": whole, "lora_init": init, "hyperparameters": hp(8, 0.1)})
        assert st == 200, (st, j)
        assert srv.wait_status(j["id"], ("completed", "failed"))["status"] == "completed", srv.tail()
        total = read_adapter(whole)[2]

        part = os.path.join(TMP, "cr-part.gguf")
        st, j = srv.job({"training_data": text, "save_path": part, "lora_init": init, "hyperparameters": hp(8, 0.1, checkpoint_every_steps=2)})
        assert st == 200, (st, j)
        assert wait_for(part + ".ckpt", 300), srv.tail()
        st, _ = http("POST", srv.base + "/v1/fine-tuning/jobs/%s/cancel" % j["id"], {})
        assert st == 200
        s = srv.wait_status(j["id"], ("cancelled", "completed", "failed"))
        assert s["status"] == "cancelled", (s["status"], s.get("error"))
        k = read_adapter(part + ".ckpt")[2]
        ko = read_adapter(part)[2]
        print("  cancelled: checkpoint at step %s, export at step %s, of %d" % (k, ko, total))
        assert k == ko and 0 < k < total
        st, _ = http("GET", srv.base + "/health")
        assert st == 200

        resumed = os.path.join(TMP, "cr-resumed.gguf")
        st, j2 = srv.job({"training_data": text, "save_path": resumed, "lora_init": part + ".ckpt", "resume": True, "hyperparameters": hp(8, 0.1)})
        assert st == 200, (st, j2)
        assert srv.wait_status(j2["id"], ("completed", "failed"))["status"] == "completed", srv.tail()
        gap = adapter_gap(resumed, whole)
        print("  resumed job vs uninterrupted job (%d steps): worst relative gap %.3e" % (total, gap))
        assert gap < 1e-6 and read_adapter(resumed)[2] == total
        print("  PASS")
    finally:
        srv.stop()


def test_kill(init):
    print("kill: SIGKILL a worker while a job runs")
    corpus = os.path.join(TMP, "c-kill.txt")
    make_corpus(corpus, 22)
    srv = Server()
    try:
        out = os.path.join(TMP, "kill-route.gguf")
        st, j = srv.job({"training_data": open(corpus).read(), "save_path": out, "lora_init": init, "hyperparameters": hp(60, 0.1, checkpoint_every_steps=2)})
        assert st == 200, (st, j)
        assert wait_for(out + ".ckpt", 300), srv.tail()
        t0 = time.time()
        srv.group.kill_worker(1)
        try:
            rc = srv.p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            raise AssertionError("the server did not exit after a rank was killed:\n" + srv.tail())
        t_srv = time.time() - t0
        wrc = srv.group.wait_all(60)
        t_all = time.time() - t0
        print("  server exit %d after %.1f s, workers %s, all gone after %.1f s" % (rc, t_srv, wrc, t_all))
        assert rc != 0 and wrc[0] not in (None, 0) and wrc[1] == -signal.SIGKILL and t_all < 45, (rc, wrc, t_all)
        assert "FAILED" in srv.tail(20000) or "failed" in srv.tail(20000)
        print("  PASS")
    finally:
        srv.stop()


def test_refusals(init):
    print("refusals")
    corpus = os.path.join(TMP, "c-ref.txt")
    make_corpus(corpus, 22)
    text = open(corpus).read()
    srv = Server(ub=256)
    try:
        def refused(label, body, needle, code=None):
            st, r = srv.job(body)
            msg = json.dumps(r)
            print("  %s: HTTP %s: %s" % (label, st, msg[:160]))
            assert st >= 400 and needle in msg, (label, st, msg)
            if code:
                assert st == code, (label, st)
        base = {"training_data": text, "lora_init": init, "hyperparameters": hp(1, 0.1)}
        refused("packing", dict(base, hyperparameters=hp(1, 0.1, packing=True)), "packing")
        refused("auto_lr", dict(base, hyperparameters=hp(1, 0.1, auto_lr=True)), "auto_lr")
        refused("gradient_checkpointing", dict(base, hyperparameters=hp(1, 0.1, gradient_checkpointing=True)), "gradient_checkpointing")
        refused("embedding task", dict(base, task="embedding", training_file=corpus), "causal_lm")
        refused("window beyond the micro-batch", dict(base, hyperparameters=hp(1, 0.1, context_length=512)), "exceeds the server's", 400)
        refused("resume without lora_init", {"training_data": text, "resume": True, "hyperparameters": hp(1, 0.1)}, "lora_init")
        # accepted by the route, refused by every rank in the driver's setup (symmetric: the group stays alive); the job fails with the reason
        st, r = srv.job(dict(base, hyperparameters=hp(1, 0.1, lora_rank=8)))
        assert st == 200, (st, r)
        s = srv.wait_status(r["id"], ("failed", "completed", "cancelled"))
        print("  an init adapter of another rank: job %s: %s" % (s["status"], str(s.get("error"))[:150]))
        assert s["status"] == "failed" and "shape" in str(s.get("error")), s
        assert srv.p.poll() is None
        st, r = http("POST", srv.base + "/v1/fine-tuning/sweeps", {"base_params": {"training_data": text}, "sweep_params": {"learning_rate": [0.1]}})
        print("  sweeps: HTTP %s: %s" % (st, json.dumps(r)[:160]))
        assert st >= 400 and "tensor parallelism" in json.dumps(r)
        # one job at a time
        out = os.path.join(TMP, "ref-long.gguf")
        st, j = srv.job(dict(base, save_path=out, hyperparameters=hp(30, 0.1, checkpoint_every_steps=2)))
        assert st == 200, (st, j)
        assert wait_for(out + ".ckpt", 300)
        refused("a second job while one runs", dict(base), "one job at a time", 409)
        http("POST", srv.base + "/v1/fine-tuning/jobs/%s/cancel" % j["id"], {})
        assert srv.wait_status(j["id"], ("cancelled", "completed", "failed"))["status"] in ("cancelled", "completed")
        # the refusals left the group alive: the job that fits the init adapter ran, the group answers
        assert http("GET", srv.base + "/health")[0] == 200
        print("  PASS")
    finally:
        srv.stop()


def main():
    init = make_init()
    if want("equals_single"):
        test_equals_single(init)
    if want("cancel_resume"):
        test_cancel_resume(init)
    if want("kill"):
        test_kill(init)
    if want("refusals"):
        test_refusals(init)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
