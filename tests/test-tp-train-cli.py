#!/usr/bin/env python3
"""llama-finetune --tp 3 on the CPU loopback: rank 0 = llama-finetune, ranks 1 and 2 = llama-tp-worker processes (the binaries of the cluster), the tiny
DeepSeek V4 fixture. Needs DSV4_TEST_GGUF (the tests/deepseek4/make_tiny_gguf.py directory) and BIN_DIR (the build's bin directory); SKIP without them.

  equals_single   the TP=3 adapter (CLI) == the single-process CLI adapter, both started from the same --lora-init, same corpus, same schedule
  kill_resume     SIGKILL one worker mid-run: rank 0 and the other worker exit non-zero within the bound (no hang); the periodic checkpoint resumes
                  (--lora-init CKPT --resume) in a fresh group to the adapter of an uninterrupted run
  cancel          SIGINT on rank 0: every rank stops at the same step, the exit code says "cancelled", the checkpoint + export hold that step, the workers exit 0
  clip_diverge    a deliberately too high SGD rate (10) does not learn without --grad-clip 0 -> on (loss ends above where it started) and trains with --grad-clip 1, under TP=3 and
                  single process; --warmup-steps scales the first steps (the reported rate of step 1 is lr / N)
  refusals        flags that cannot work say so (no --lora-out, --resume without --lora-init, a window longer than the micro-batch) and no worker is left behind
"""
import os
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tp_train_common import Group, adapter_gap, make_corpus, randomize_adapter, read_adapter, wait_for  # noqa: E402

GGUF_DIR = os.environ.get("DSV4_TEST_GGUF")
BIN = os.environ.get("BIN_DIR")
if not GGUF_DIR or not BIN:
    print("test-tp-train-cli: SKIP (DSV4_TEST_GGUF / BIN_DIR not set)")
    sys.exit(0)
MODEL = os.path.join(GGUF_DIR, "dsv4-tiny-f32.gguf")
TMP = tempfile.mkdtemp(prefix="tp-train-cli-")
ONLY = os.environ.get("TP_CLI_ONLY", "")
os.environ["LLAMA_DSV4_ACT_SIM"] = "none"
os.environ.setdefault("LLAMA_DSV4_FUSED", "0")


def want(name):
    return not ONLY or ONLY in name


def finetune_args(corpus, out, extra=(), epochs=1, lr="1", opt="sgd"):
    return [os.path.join(BIN, "llama-finetune"), "-m", MODEL, "-f", corpus, "-c", "256", "-b", "256", "-ub", "256", "-fa", "off", "-ngl", "0", "-t", "2",
            "--lora-rank", "4", "--lora-alpha", "4", "--lora-out", out, "-epochs", str(epochs), "-opt", opt, "-lr", lr, "-val-split", "0"] + list(extra)


def run_single(corpus, out, init, epochs=1, lr="0.1", log=None):
    cmd = finetune_args(corpus, out, ["--lora-init", init] + (["--loss-log", log] if log else []), epochs=epochs, lr=lr)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
    assert r.returncode == 0, "single-process run failed:\n" + r.stdout.decode(errors="replace")[-3000:]


def start_tp(corpus, out, init, epochs=1, lr="0.1", extra=(), log=None, threads=2):
    g = Group(BIN, 3, threads, TMP)
    cmd = finetune_args(corpus, out, ["--lora-init", init] + g.tp_args() + (["--loss-log", log] if log else []) + list(extra), epochs=epochs, lr=lr)
    lf = open(os.path.join(TMP, "rank0-%d.log" % g.port), "w")
    p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT)
    return g, p, lf.name


def tail(path, n=2500):
    try:
        return open(path, errors="replace").read()[-n:]
    except OSError:
        return ""


def make_init():
    base = os.path.join(TMP, "init0.gguf")
    corpus = os.path.join(TMP, "c-init.txt")
    make_corpus(corpus, 30)
    cmd = finetune_args(corpus, base, epochs=0)
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    assert r.returncode == 0, r.stdout.decode(errors="replace")[-2000:]
    init = os.path.join(TMP, "init.gguf")
    randomize_adapter(base, init)
    return init


def test_equals_single(init):
    print("equals_single: llama-finetune --tp 3 (+2 llama-tp-worker processes) vs single-process llama-finetune")
    corpus = os.path.join(TMP, "c-eq.txt")
    make_corpus(corpus, 22)
    single = os.path.join(TMP, "eq-single.gguf")
    run_single(corpus, single, init, log=os.path.join(TMP, "eq-single.log"))
    out = os.path.join(TMP, "eq-tp.gguf")
    g, p, lf = start_tp(corpus, out, init, log=os.path.join(TMP, "eq-tp.log"))
    try:
        rc = p.wait(timeout=900)
        assert rc == 0, "rank 0 exited %d:\n%s" % (rc, tail(lf))
        wrc = g.wait_all(60)
        assert wrc == [0, 0], "workers exited %s (SHUTDOWN is exit 0)" % wrc
    finally:
        g.cleanup()
    gap = adapter_gap(out, single)
    moved = adapter_gap(single, init)
    steps = sum(1 for l in open(os.path.join(TMP, "eq-tp.log")) if l.startswith("step "))
    sl = [float(l.split()[3]) for l in open(os.path.join(TMP, "eq-single.log")) if l.startswith("step ")]
    tl = [float(l.split()[3]) for l in open(os.path.join(TMP, "eq-tp.log")) if l.startswith("step ")]
    print("  %d steps, loss single %s, loss tp %s" % (steps, ["%.4f" % x for x in sl], ["%.4f" % x for x in tl]))
    print("  TP=3 CLI adapter vs single-process CLI adapter: worst relative gap %.3e; the training moved the adapter by %.3e" % (gap, moved))
    assert steps >= 2 and len(sl) == len(tl) == steps
    assert moved > 0.05, "the run did not train (adapter moved %.3e)" % moved
    assert gap < 5e-3, "TP adapter differs from the single-process adapter by %.3e" % gap
    ts, _, step = read_adapter(out)
    assert step == steps, "exported adapter says step %s, ran %d" % (step, steps)
    print("  PASS")


def test_kill_resume(init):
    print("kill_resume: SIGKILL a worker process mid-run")
    corpus = os.path.join(TMP, "c-kill.txt")
    make_corpus(corpus, 36)
    out = os.path.join(TMP, "kill-tp.gguf")
    ckpt = out + ".ckpt"
    for f in (out, ckpt):
        if os.path.exists(f):
            os.remove(f)
    epochs = 12
    g, p, lf = start_tp(corpus, out, init, epochs=epochs, lr="0.3", extra=["--ckpt-every", "2"], log=os.path.join(TMP, "kill-tp.log"))
    try:
        assert wait_for(ckpt, 300, p), "no checkpoint appeared:\n" + tail(lf)
        t0 = time.time()
        g.kill_worker(1)
        rc0 = p.wait(timeout=60)
        t_rank0 = time.time() - t0
        wrc = g.wait_all(60)
        t_all = time.time() - t0
    finally:
        g.cleanup()
    print("  rank 0 exit %d after %.1f s; workers exit %s (rank 1 saw the death, rank 2 was killed with SIGKILL = -%d); all gone after %.1f s" % (rc0, t_rank0, wrc, int(signal.SIGKILL), t_all))
    why = [l for l in tail(lf, 6000).splitlines() if "FAILED" in l or "failed" in l or "lost" in l]
    print("  rank 0 says: %s" % (why[-1].strip()[:200] if why else "(nothing)"))
    assert rc0 != 0, "rank 0 reported success although a rank was killed"
    assert why, "rank 0 exited without naming a failure:\n" + tail(lf)
    assert wrc[1] == -signal.SIGKILL and wrc[0] not in (None, 0), "workers: %s (the survivor, rank 1, must exit non-zero, not hang)" % wrc
    assert t_all < 45, "the group needed %.1f s to come down" % t_all
    _, _, k = read_adapter(ckpt)
    print("  the checkpoint left behind is at step %d" % k)
    assert k is not None and k >= 2 and k % 2 == 0
    # the uninterrupted run, and the resumed one
    whole = os.path.join(TMP, "kill-whole.gguf")
    g2, p2, lf2 = start_tp(corpus, whole, init, epochs=epochs, lr="0.3", log=os.path.join(TMP, "kill-whole.log"))
    try:
        assert p2.wait(timeout=900) == 0, tail(lf2)
        g2.wait_all(60)
    finally:
        g2.cleanup()
    total = read_adapter(whole)[2]
    assert k < total, "the kill came after the end of the run (step %d of %d)" % (k, total)
    kept = os.path.join(TMP, "kill-ckpt-kept.gguf")
    os.replace(ckpt, kept)
    resumed = os.path.join(TMP, "kill-resumed.gguf")
    g3 = Group(BIN, 3, 2, TMP)
    cmd = finetune_args(corpus, resumed, ["--lora-init", kept, "--resume"] + g3.tp_args(), epochs=epochs, lr="0.3")
    lf3 = open(os.path.join(TMP, "kill-resumed-r0.log"), "w")
    p3 = subprocess.Popen(cmd, stdout=lf3, stderr=subprocess.STDOUT)
    try:
        assert p3.wait(timeout=900) == 0, tail(lf3.name)
        g3.wait_all(60)
    finally:
        g3.cleanup()
    gap = adapter_gap(resumed, whole)
    print("  resumed from step %d (checkpoint of the killed run) vs the uninterrupted run of %d steps: worst relative gap %.3e" % (k, total, gap))
    assert read_adapter(resumed)[2] == total
    assert gap < 1e-6, "the resumed run differs from the uninterrupted one by %.3e" % gap
    print("  PASS")


def test_cancel(init):
    print("cancel: SIGINT on rank 0")
    corpus = os.path.join(TMP, "c-cancel.txt")
    make_corpus(corpus, 36)
    out = os.path.join(TMP, "cancel-tp.gguf")
    ckpt = out + ".ckpt"
    for f in (out, ckpt):
        if os.path.exists(f):
            os.remove(f)
    g, p, lf = start_tp(corpus, out, init, epochs=40, lr="0.3", extra=["--ckpt-every", "4"], log=os.path.join(TMP, "cancel-tp.log"))
    try:
        assert wait_for(ckpt, 300, p), "no checkpoint appeared:\n" + tail(lf)
        p.send_signal(signal.SIGINT)
        rc = p.wait(timeout=120)
        wrc = g.wait_all(60)
    finally:
        g.cleanup()
    print("  rank 0 exit %d, workers %s" % (rc, wrc))
    assert rc == 2, "rank 0 exit code %d, expected 2 (cancelled):\n%s" % (rc, tail(lf))
    assert wrc == [0, 0], "the workers must leave through SHUTDOWN: %s" % wrc
    _, _, k_ck = read_adapter(ckpt)
    _, _, k_out = read_adapter(out)
    steps = sum(1 for l in open(os.path.join(TMP, "cancel-tp.log")) if l.startswith("step "))
    print("  steps logged %d, checkpoint step %s, export step %s" % (steps, k_ck, k_out))
    assert k_ck == k_out == steps and steps >= 4
    print("  PASS")


def losses_of(path):
    return [float(l.split()[3]) for l in open(path) if l.startswith("step ")]


def run_tp_to_end(corpus, out, init, log, lr, extra, epochs):
    g, p, lf = start_tp(corpus, out, init, epochs=epochs, lr=lr, extra=extra, log=log, threads=4)
    try:
        rc = p.wait(timeout=900)
        assert rc == 0, "rank 0 exited %d:\n%s" % (rc, tail(lf))
        wrc = g.wait_all(60)
        assert wrc == [0, 0], "workers exited %s" % wrc
    finally:
        g.cleanup()
    return lf


def test_clip_diverge(init):
    print("clip_diverge: SGD lr 10 on the tiny model, 3 epochs: --grad-clip 0 vs 1 (TP=3 and single process), warmup")
    corpus = os.path.join(TMP, "c-clip.txt")
    make_corpus(corpus, 60)
    res = {}
    for clip in ("0", "1"):
        single_log = os.path.join(TMP, "clip%s-single.log" % clip)
        cmd = finetune_args(corpus, os.path.join(TMP, "clip%s-single.gguf" % clip), ["--lora-init", init, "--loss-log", single_log, "--grad-clip", clip], epochs=3, lr="10")
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
        assert r.returncode == 0, r.stdout.decode(errors="replace")[-2000:]
        tp_log = os.path.join(TMP, "clip%s-tp.log" % clip)
        run_tp_to_end(corpus, os.path.join(TMP, "clip%s-tp.gguf" % clip), init, tp_log, "10", ["--grad-clip", clip], 3)
        res[clip] = (losses_of(single_log), losses_of(tp_log))
    for clip, (sl, tl) in res.items():
        print("  --grad-clip %s: single %.3f -> last-6 mean %.3f (max %.3f); tp %.3f -> last-6 mean %.3f (max %.3f)" % (
            clip, sl[0], sum(sl[-6:]) / 6, max(sl), tl[0], sum(tl[-6:]) / 6, max(tl)))
    for i in (0, 1):
        sl = res["0"][i]
        assert sum(sl[-6:]) / 6 > 0.98 * sl[0] and max(sl) > 1.05 * sl[0], "the unclipped run was expected to diverge / not learn at lr 10: %s" % sl
        cl = res["1"][i]
        assert sum(cl[-6:]) / 6 < 0.9 * cl[0], "the clipped run was expected to train at lr 10: %s" % cl
    # clipping is the same computation single and TP: the first steps agree (the model is chaotic at lr 10: routing flips make the curves part after a few steps)
    for a, b in zip(res["1"][0][:3], res["1"][1][:3]):
        assert abs(a - b) < 0.03 * a, "clipped single vs TP loss differ: %s vs %s" % (res["1"][0][:6], res["1"][1][:6])
    # warmup: step 1 of a 12-step warmup at lr 10 runs at 10 / 12 = 0.833 (the rank 0 progress line prints the rate)
    lf = run_tp_to_end(corpus, os.path.join(TMP, "warm-tp.gguf"), init, os.path.join(TMP, "warm-tp.log"), "10", ["--grad-clip", "1", "--warmup-steps", "12"], 1)
    txt = open(lf, errors="replace").read()
    assert "step 1 / 12" in txt or "step 1 /" in txt
    assert "lr 0.833" in txt and "lr 10 " in txt, "the warmup rates 10/12 .. 10 are not in the progress output:\n" + txt[-1500:]
    print("  PASS")


def test_refusals(init):
    print("refusals")
    corpus = os.path.join(TMP, "c-ref.txt")
    make_corpus(corpus, 36)
    out = os.path.join(TMP, "ref.gguf")
    g = Group(BIN, 3, 2, TMP)
    base = finetune_args(corpus, out, g.tp_args())
    try:
        # no --lora-out
        cmd = [a for i, a in enumerate(base) if not (a == "--lora-out" or (i > 0 and base[i - 1] == "--lora-out"))]
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        s = r.stdout.decode(errors="replace")
        assert r.returncode != 0 and "needs --lora-out" in s, s[-1500:]
        print("  no --lora-out: refused (exit %d)" % r.returncode)
        wrc = g.wait_all(60)
        assert wrc == [0, 0], "workers must be sent home after a refused job: %s" % wrc
    finally:
        g.cleanup()
    g = Group(BIN, 3, 2, TMP)
    try:
        cmd = finetune_args(corpus, out, g.tp_args() + ["--resume"])
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        assert r.returncode != 0 and "--resume needs --lora-init" in r.stdout.decode(errors="replace"), r.stdout.decode(errors="replace")[-1500:]
        print("  --resume without --lora-init: refused")
        g.wait_all(60)
    finally:
        g.cleanup()
    g = Group(BIN, 3, 2, TMP)
    try:
        cmd = finetune_args(corpus, out, g.tp_args() + ["--lora-init", init])
        cmd[cmd.index("-ub") + 1] = "128"   # the window (-c 256) does not fit one micro-batch
        r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
        s = r.stdout.decode(errors="replace")
        assert r.returncode != 0 and "micro-batch" in s, s[-2500:]
        print("  window longer than the micro-batch: refused (exit %d); the group stayed alive and was shut down in order" % r.returncode)
        wrc = g.wait_all(60)
        assert wrc == [0, 0], "workers: %s" % wrc
    finally:
        g.cleanup()
    print("  PASS")


def main():
    init = make_init()
    if want("equals_single"):
        test_equals_single(init)
    if want("kill_resume"):
        test_kill_resume(init)
    if want("cancel"):
        test_cancel(init)
    if want("clip_diverge"):
        test_clip_diverge(init)
    if want("refusals"):
        test_refusals(init)
    print("ALL PASSED")


if __name__ == "__main__":
    main()
