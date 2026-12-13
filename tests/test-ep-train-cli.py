#!/usr/bin/env python3
"""llama-finetune --ep 3 on the CPU loopback: three real processes (the binary of the cluster), the tiny DeepSeek V4 fixture. Needs DSV4_TEST_GGUF (the
tests/deepseek4/make_tiny_gguf.py directory) and BIN_DIR (the build's bin directory); prints SKIP without them.

  equals_dp   the --ep 3 adapter == the adapter of the same 3 processes without --ep (data parallel, every rank holds the full model), same --lora-init, corpus and schedule
  kill        SIGKILL one rank mid-run: the other two exit non-zero within the bound (no hang)
  refusals    flags that cannot work say so: --ep with --tp, --ep without a matching --dp-world, --ep without --lora-rank, --ep on the server / chat programs
"""
import os
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tp_train_common import adapter_gap, free_port, make_corpus, randomize_adapter, read_adapter, wait_for  # noqa: E402

GGUF_DIR = os.environ.get("DSV4_TEST_GGUF")
BIN = os.environ.get("BIN_DIR")
if not GGUF_DIR or not BIN:
    print("test-ep-train-cli: SKIP (DSV4_TEST_GGUF / BIN_DIR not set)")
    sys.exit(0)
MODEL = os.path.join(GGUF_DIR, "dsv4-tiny-f32.gguf")
TMP = tempfile.mkdtemp(prefix="ep-train-cli-")
os.environ["LLAMA_DSV4_ACT_SIM"] = "none"
os.environ.setdefault("LLAMA_DSV4_FUSED", "0")
WORLD = 3


def finetune_args(corpus, out, extra=(), epochs=1, lr="1", opt="sgd", lora=True):
    a = [os.path.join(BIN, "llama-finetune"), "-m", MODEL, "-f", corpus, "-c", "256", "-b", "256", "-ub", "256", "-fa", "off", "-ngl", "0", "-t", "2",
         "--lora-out", out, "-epochs", str(epochs), "-opt", opt, "-lr", lr, "-val-split", "0"]
    if lora:
        a += ["--lora-rank", "4", "--lora-alpha", "4"]
    return a + list(extra)


def start_group(corpus, out, init, ep, epochs=1, lr="0.1", extra=(), tag="g"):
    """WORLD processes: rank 0 is the hub. -> (list of Popen, list of log paths)"""
    port = free_port()
    procs, logs = [], []
    for r in range(WORLD):
        dp = ["--dp-rank", str(r), "--dp-world", str(WORLD), "--dp-timeout-s", "120"] + (["--dp-port", str(port)] if r == 0 else ["--dp-hub", "127.0.0.1:%d" % port])
        cmd = finetune_args(corpus, out, ["--lora-init", init] + dp + (["--ep", str(WORLD)] if ep else []) + list(extra), epochs=epochs, lr=lr)
        lf = os.path.join(TMP, "%s-rank%d.log" % (tag, r))
        procs.append(subprocess.Popen(cmd, stdout=open(lf, "w"), stderr=subprocess.STDOUT))
        logs.append(lf)
        if r == 0:
            time.sleep(1.0)
    return procs, logs


def tail(path, n=2500):
    try:
        return open(path, errors="replace").read()[-n:]
    except OSError:
        return ""


def make_init():
    base = os.path.join(TMP, "init0.gguf")
    corpus = os.path.join(TMP, "c-init.txt")
    make_corpus(corpus, 30)
    r = subprocess.run(finetune_args(corpus, base, epochs=0), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    assert r.returncode == 0, r.stdout.decode(errors="replace")[-2000:]
    init = os.path.join(TMP, "init.gguf")
    randomize_adapter(base, init)
    return init


def test_equals_dp(init):
    print("equals_dp: llama-finetune --ep 3 (3 processes) vs the same 3 processes data parallel on the full model")
    corpus = os.path.join(TMP, "c-eq.txt")
    make_corpus(corpus, 40)
    outs = {}
    for name, ep in (("dp", False), ("ep", True)):
        out = os.path.join(TMP, "eq-%s.gguf" % name)
        procs, logs = start_group(corpus, out, init, ep, tag=name)
        try:
            rcs = [p.wait(timeout=900) for p in procs]
        finally:
            for p in procs:
                if p.poll() is None:
                    p.kill()
        assert rcs == [0] * WORLD, "%s run exited %s:\n%s" % (name, rcs, tail(logs[0]))
        outs[name] = out
    gap = adapter_gap(outs["ep"], outs["dp"])
    moved = adapter_gap(outs["dp"], init)
    print("  EP=3 adapter vs the data-parallel adapter: worst relative gap %.3e; the training moved the adapter by %.3e" % (gap, moved))
    assert moved > 0.01, "the run did not train (moved %.3e)" % moved
    assert gap < 5e-3, "EP adapter differs from the data-parallel adapter by %.3e" % gap
    print("  PASS")


def test_kill(init):
    print("kill: SIGKILL one rank mid-run")
    corpus = os.path.join(TMP, "c-kill.txt")
    make_corpus(corpus, 60)
    out = os.path.join(TMP, "kill-ep.gguf")
    steplog = os.path.join(TMP, "kill-steps.log")
    procs, logs = start_group(corpus, out, init, True, epochs=40, lr="0.1", extra=["--loss-log", steplog], tag="kill")
    try:
        t_start = time.time()
        while time.time() - t_start < 300 and procs[0].poll() is None:
            if os.path.exists(steplog) and sum(1 for l in open(steplog) if l.startswith("step ")) >= 3:
                break
            time.sleep(0.2)
        assert procs[0].poll() is None and os.path.exists(steplog), "the run did not get to step 3:\n" + tail(logs[0])
        t0 = time.time()
        procs[2].send_signal(signal.SIGKILL)
        rcs = []
        for p in procs[:2]:
            rcs.append(p.wait(timeout=60))
        dt = time.time() - t0
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    print("  ranks 0 and 1 exited %s after %.1f s (collective timeout 120 s)" % (rcs, dt))
    assert all(rc != 0 for rc in rcs), "a surviving rank reported success"
    assert dt < 45, "the group needed %.1f s to come down" % dt
    print("  PASS")


def refused(args, needle, what):
    r = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
    out = r.stdout.decode(errors="replace")
    assert r.returncode != 0, "%s: accepted (exit 0)" % what
    assert needle in out, "%s: refused but without %r in:\n%s" % (what, needle, out[-1500:])
    print("  refused: %s" % what)


def test_refusals(init):
    print("refusals")
    corpus = os.path.join(TMP, "c-ref.txt")
    make_corpus(corpus, 10)
    out = os.path.join(TMP, "ref.gguf")
    base = finetune_args(corpus, out, ["--lora-init", init])
    refused(base + ["--ep", "2", "--tp", "2"], "cannot be combined", "--ep with --tp")
    refused(base + ["--ep", "2"], "needs --dp-world 2", "--ep without --dp-world")
    refused(base + ["--ep", "0"], "at least 1", "--ep 0")
    refused(finetune_args(corpus, out, ["--lora-init", init, "--ep", "2", "--dp-world", "2", "--dp-rank", "0", "--dp-port", str(free_port())], lora=False), "--lora-rank", "--ep without --lora-rank")
    nolout = [x for i, x in enumerate(base) if x != "--lora-out" and base[i - 1] != "--lora-out"]   # --lora-rank without --lora-out: the run would exit 0 and keep nothing
    assert "--lora-rank" in nolout and "--lora-out" not in nolout
    refused(nolout, "needs --lora-out", "--lora-rank without --lora-out")
    for prog in ("llama-server", "llama-cli"):
        exe = os.path.join(BIN, prog)
        if os.path.exists(exe):
            refused([exe, "-m", MODEL, "--ep", "2"], "training layout", "%s --ep" % prog)


if __name__ == "__main__":
    only = os.environ.get("EP_CLI_ONLY", "")
    init = make_init()
    for name, fn in (("equals_dp", test_equals_dp), ("kill", test_kill), ("refusals", test_refusals)):
        if not only or only in name:
            fn(init)
    print("test-ep-train-cli: ALL PASSED")
