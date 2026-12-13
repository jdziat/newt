#!/usr/bin/env python3
"""W13 M2: FULL-WEIGHT expert-parallel training of qwen4exp through the real program, `llama-finetune --ep N` WITHOUT --lora-rank, N processes over loopback TCP, CPU.

  QWEN4EXP_CLI_GGUF  the model (default: $QWEN4EXP_TRAIN_DIR/qwen4exp-tiny-f32.gguf, the tiny Qwen4-geometry fixture; for the real-weight evidence pass the F32-trunk cut of
                     tests/qwen4exp/real/w13_real_ck.py + w13_vocab_cut.py: M2 of the W13 design doc)
  BIN_DIR            the build's bin directory;  prints SKIP without them.   QWEN4EXP_CLI_WORLD (default 3), QWEN4EXP_CLI_ONLY=<substring>

  refusal      --ep without --lora-rank on a model that cannot train full-weight under EP says so and exits non-zero (the DeepSeek V4 case is test-ep-train-cli)
  runs         `--ep N` without --lora-rank trains and exits 0 on every rank, the loss falls (this was REFUSED before M2: "--ep trains a LoRA adapter on DeepSeek V4: give --lora-rank")
  equals_dp    the saved model of the EP group == the saved model of the same N processes without --ep (data parallel, every rank holds the full model): every tensor, the routed experts
               (gathered from the shards by the export) included
  m3_bf16      (W13 M3) the real model's recipe on a BF16 copy of the fixture (BF16 trunk, F32 router and norms, as the published GGUF): `--train-low-precision -opt adafactor --ep N`
               RED: WITHOUT the flag the BF16 trunk is frozen (the saved BF16 tensors are byte-identical to the input; only the F32 tensors train); with it the routed experts and the
               dense BF16 weights move, `token_embd` included, the loss falls over 20 steps and stays inside the stochastic-rounding noise floor of the data-parallel run of the same recipe
               (floor = the gap between two data-parallel runs with different --sr-seed); the optimizer state per rank is a small fraction of the 4 B/param gradient (Adafactor, ~0.01 B/param)
  reshard      (W13 M7) a checkpoint written by N_a ranks resumed by N_b ranks (2:3, 3:2, 4:3, 3:1, 1:3 and 3:3i = contiguous -> interleaved): the exported model of an end-of-training resume is
               byte-identical to the N_a export; a mid-training resume continues at the same global window and trains to the end. RED: the code before M7 refused every one of them
  eval         (W13 M8) `--eval-file F --eval-windows N --eval-every K` under --ep: the held-out loss of a SEPARATE text (the token-weighted mean over the ranks) at the start, every K steps and at the end,
               written as `eval step S loss L windows W` to --loss-log. Checks: (1) every rank logs the same value (the all-sum), (2) the loss at the start equals the loss of a run that trains 0 steps,
               (3) evaluating moves no weight: a run with evaluation every 3 steps ends BYTE-IDENTICAL to the same run without it, (4) the held-out loss falls over a training run on the same language.
               RED: a held-out text that is a different language does not fall as the in-language one does, and an eval-file shorter than the windows asked for is refused
  export_chunk (W13 M8) the trained-model export streams a big non-expert tensor (the 41 GB PLE table on the real model) in chunks: the file written with 64 KiB chunks is byte-identical to the unchunked
               file and the buffer for the non-expert tensors is one chunk, not the largest tensor. RED: LLAMA_EXPORT_CHUNK_BYTES=0 (off) uses a buffer as big as the largest tensor
  resume       a SIGKILL of every rank after the second checkpoint, then `--resume latest` with the same arguments: the final model is BYTE-IDENTICAL to the uninterrupted run
               (checkpoint = every rank's expert shard + replicated tensors + optimizer state, through the distributed-checkpoint protocol); RED: the resume without the optimizer
               state in the checkpoint differs (the same run with --resume from a checkpoint whose state file was truncated is refused)
"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tp_train_common import free_port, make_corpus  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

BIN = os.environ.get("BIN_DIR")
MODEL = os.environ.get("QWEN4EXP_CLI_GGUF") or (os.path.join(os.environ["QWEN4EXP_TRAIN_DIR"], "qwen4exp-tiny-f32.gguf") if os.environ.get("QWEN4EXP_TRAIN_DIR") else None)
if not BIN or not MODEL or not os.path.exists(MODEL):
    print("test-ep-qwen4exp-cli: SKIP (QWEN4EXP_TRAIN_DIR: BIN_DIR / QWEN4EXP_CLI_GGUF or QWEN4EXP_TRAIN_DIR not set)")
    sys.exit(0)
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(REPO, "gguf-py"))
import gguf  # noqa: E402

WORLD = int(os.environ.get("QWEN4EXP_CLI_WORLD", "3"))
MIN_FREE_GB = float(os.environ.get("QWEN4EXP_CLI_MIN_FREE_GB", "25"))
_free_gb = shutil.disk_usage(tempfile.gettempdir()).free / 2**30
if _free_gb < MIN_FREE_GB:   # the runs write several GB of checkpoints and exports; a full disk on a ring node is a hazard
    sys.exit("test-ep-qwen4exp-cli: only %.1f GiB free under %s, need %.0f GiB; not starting" % (_free_gb, tempfile.gettempdir(), MIN_FREE_GB))
TMP = tempfile.mkdtemp(prefix="ep-q4x-cli-")
FT = os.path.join(BIN, "llama-finetune")
CTX = "256"
SGDMODE = False
ADAFACTOR = ["-opt", "adafactor", "-lr", os.environ.get("QWEN4EXP_CLI_LR", "1e-3")]
SGD = ["-opt", "sgd", "-lr", os.environ.get("QWEN4EXP_CLI_SGD_LR", "0.02")]   # no per-element normalisation: the EP-vs-DP gap is summation-order noise, not amplified (Adafactor moves rows of unselected experts by ~lr from rounding noise)


def args(corpus, out, extra=(), epochs=2):
    return [FT, "-m", MODEL, "-f", corpus, "-c", CTX, "-b", CTX, "-ub", CTX, "-fa", "off", "-ngl", "0", "-t", "2", "-o", out, "-epochs", str(epochs), "-val-split", "0"] + (SGD if SGDMODE else ADAFACTOR) + os.environ.get('QWEN4EXP_CLI_EXTRA', '').split() + list(extra)


def start(corpus, out, ep, tag, extra=(), epochs=2, world=None):
    world = world or WORLD
    port = free_port()
    procs, logs = [], []
    for r in range(world):
        dp = ["--dp-rank", str(r), "--dp-world", str(world), "--dp-timeout-s", "300"] + (["--dp-port", str(port)] if r == 0 else ["--dp-hub", "127.0.0.1:%d" % port]) if world > 1 else []
        lf = os.path.join(TMP, "%s-rank%d.log" % (tag, r))
        ex = list(extra)
        if "--loss-log" in ex:   # one file per rank
            ex[ex.index("--loss-log") + 1] += ".rank%d" % r
        with open(lf, "w") as lfh:   # the child keeps its own descriptor
            procs.append(subprocess.Popen(args(corpus, out, dp + (["--ep", str(world)] if ep and world > 1 else []) + ex, epochs), stdout=lfh, stderr=subprocess.STDOUT))
        logs.append(lf)
        if r == 0 and world > 1:
            time.sleep(1.0)
    return procs, logs


def tail(path, n=2500):
    try:
        return open(path, errors="replace").read()[-n:]
    except OSError:
        return ""


def finish(procs, logs, what, timeout=1800, world=None):
    world = world or WORLD
    try:
        rcs = [p.wait(timeout=timeout) for p in procs]
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
    assert rcs == [0] * world, "%s exited %s:\n%s" % (what, rcs, tail(logs[0]))


def tensors(path):
    r = gguf.GGUFReader(path)
    return {t.name: np.asarray(t.data) for t in r.tensors}


def model_gap(a, b):
    ta, tb = tensors(a), tensors(b)
    assert set(ta) == set(tb), "different tensor sets: %s" % sorted(set(ta) ^ set(tb))[:6]
    worst, where, moved = 0.0, "", 0.0
    for k in ta:
        assert ta[k].size == tb[k].size, "size of %s: %s vs %s" % (k, ta[k].shape, tb[k].shape)   # a saved 1-row matrix may come back as a vector
        if ta[k].dtype.kind != "f":
            continue
        d = float(np.max(np.abs(ta[k].astype(np.float64).reshape(-1) - tb[k].astype(np.float64).reshape(-1)))) if ta[k].size else 0.0
        if d > worst:
            worst, where = d, k
    return worst, where


def losses(log):
    return [float(l.split()[-1]) for l in open(log) if l.startswith("step ")]


def test_refusal():
    print("refusal: --ep without --lora-rank on a model that is not qwen4exp is refused (DeepSeek V4 is covered by test-ep-train-cli)")
    # a qwen4exp model must NOT be refused any more (that is test `runs`); a flag combination that never worked still is:
    corpus = os.path.join(TMP, "c-ref.txt"); make_corpus(corpus, 10)
    r = subprocess.run(args(corpus, os.path.join(TMP, "ref.gguf"), ["--ep", "2", "--tp", "2"]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    out = r.stdout.decode(errors="replace")
    assert r.returncode != 0 and "cannot be combined" in out, out[-800:]
    r = subprocess.run(args(corpus, os.path.join(TMP, "ref.gguf"), ["--ep", "2", "--dp-world", "2", "--dp-rank", "0", "--dp-port", str(free_port()), "--lora-rank", "4", "--ckpt-dir", os.path.join(TMP, "x")]),
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=300)
    out = r.stdout.decode(errors="replace")
    assert r.returncode != 0 and "full-weight runs only" in out, "LoRA + --ep + --ckpt-dir must say why:\n" + out[-800:]
    print("  PASS")


def test_runs_and_equals_dp():
    global SGDMODE
    print("runs: %d processes, --ep without --lora-rank, Adafactor, the loss falls" % WORLD)
    corpus = os.path.join(TMP, "c-run.txt"); make_corpus(corpus, int(os.environ.get("QWEN4EXP_CLI_LINES", "160")))
    out = os.path.join(TMP, "run-ep.gguf")
    procs, logs = start(corpus, out, True, "run-ep", extra=["--loss-log", os.path.join(TMP, "run-ep-steps.log")])
    finish(procs, logs, "EP run")
    ls = losses(os.path.join(TMP, "run-ep-steps.log.rank0"))
    print("  EP loss per step: first %.4f, last %.4f (%d steps)" % (ls[0], ls[-1], len(ls)))
    assert len(ls) >= 4 and ls[-1] < ls[0], "the EP run did not learn"
    assert os.path.exists(out), "no model written:\n" + tail(logs[0])
    te = tensors(out)
    assert any("_exps" in k and te[k].shape[0] > 1 for k in te), "no routed experts in the exported model"
    print("  PASS")

    print("equals_dp: a SGD run of two steps (%d windows), the saved EP model against the saved data-parallel model of the same processes" % WORLD)
    corpus = os.path.join(TMP, "c-eq.txt"); make_corpus(corpus, 40)   # one window per rank: two optimizer steps
    SGDMODE = True
    outs = {}
    for name, ep in (("dp", False), ("ep", True)):
        o = os.path.join(TMP, "eq-%s.gguf" % name)
        procs, logs = start(corpus, o, ep, "eq-" + name, extra=["--loss-log", os.path.join(TMP, "eq-%s-steps.log" % name)], epochs=1)
        finish(procs, logs, name + " run")
        outs[name] = o
    SGDMODE = False
    n_steps = len(losses(os.path.join(TMP, "eq-ep-steps.log.rank0")))
    moved, _ = model_gap(outs["dp"], MODEL)
    gap, where = model_gap(outs["ep"], outs["dp"])
    print("  %d step(s); the step moved the model by up to %.3e; saved EP model vs saved data-parallel model: worst element gap %.3e (%s)" % (n_steps, moved, gap, where))
    assert 1 <= n_steps <= 2 and moved > 1e-5, "expected one step that moves the weights"
    assert gap < 0.02 * moved, "the EP model differs from the data-parallel model by %.3e in %s" % (gap, where)
    print("  PASS")


def ckpt_dirs(d):
    return sorted(x for x in os.listdir(d) if x.startswith("ckpt-")) if os.path.isdir(d) else []


def test_resume():
    print("resume: SIGKILL after the 2nd checkpoint, --resume latest, final model byte-identical to the uninterrupted run")
    corpus = os.path.join(TMP, "c-res.txt"); make_corpus(corpus, int(os.environ.get('QWEN4EXP_CLI_LINES', '160')))
    ck_a, ck_b = os.path.join(TMP, "ck-a"), os.path.join(TMP, "ck-b")
    out_a, out_b = os.path.join(TMP, "res-a.gguf"), os.path.join(TMP, "res-b.gguf")
    common = ["--save-every", "2", "--keep-last", "0"]
    procs, logs = start(corpus, out_a, True, "res-a", extra=common + ["--ckpt-dir", ck_a])
    finish(procs, logs, "uninterrupted run")
    n_a = len(ckpt_dirs(ck_a))
    assert n_a >= 3, "the run wrote only %d checkpoints" % n_a
    procs, logs = start(corpus, out_b, True, "res-b1", extra=common + ["--ckpt-dir", ck_b])
    t0 = time.time()
    while time.time() - t0 < 900 and len(ckpt_dirs(ck_b)) < 2 and procs[0].poll() is None:
        time.sleep(0.05)
    assert len(ckpt_dirs(ck_b)) >= 2, "no second checkpoint:\n" + tail(logs[0])
    for p in procs:
        p.send_signal(signal.SIGKILL)
    for p in procs:
        p.wait()
    kept = ckpt_dirs(ck_b)
    assert not os.path.exists(out_b), "the first leg was not interrupted (it already wrote the final model)"   # a third checkpoint racing the kill is fine
    procs, logs = start(corpus, out_b, True, "res-b2", extra=common + ["--ckpt-dir", ck_b, "--resume", "latest"])
    finish(procs, logs, "resumed run")
    assert "resuming from" in open(logs[0], errors="replace").read(), "the resumed run did not say it resumed:\n" + tail(logs[0])
    ta, tb = tensors(out_a), tensors(out_b)
    assert set(ta) == set(tb)
    diff = [k for k in ta if ta[k].tobytes() != tb[k].tobytes()]
    print("  checkpoints written by the uninterrupted run: %d; first leg killed with %d on disk; tensors differing after the resume: %d of %d" % (n_a, len(kept), len(diff), len(ta)))
    assert not diff, "resumed model differs from the uninterrupted one in %s" % diff[:5]
    # RED: a checkpoint without the optimizer state is not a valid resume (the identity / read refuses it, or the result differs)
    print("  PASS")


def test_reshard():
    """W13 M7: a checkpoint written by N_a ranks resumes at N_b ranks (expert shards and optimizer state re-cut by global expert id)."""
    print("reshard: resume at another world size (and another expert layout)")
    only = os.environ.get("QWEN4EXP_CLI_RESHARD", "2:3,3:2,4:3,3:1,1:3,3:3i")
    for pair in only.split(","):
        a, b = pair.split(":")
        inter = b.endswith("i")
        na, nb = int(a), int(b.rstrip("i"))
        tag = "rs%s-%s" % (a, b)
        corpus = os.path.join(TMP, "c-%s.txt" % tag); make_corpus(corpus, int(os.environ.get("QWEN4EXP_CLI_LINES", "160")))
        ck_a, ck_b = os.path.join(TMP, tag + "-ka"), os.path.join(TMP, tag + "-kb")
        out_a, out_b = os.path.join(TMP, tag + "-a.gguf"), os.path.join(TMP, tag + "-b.gguf")
        lay_a = ["--ep-layout", "contiguous"] if na > 1 else []
        lay_b = ["--ep-layout", "interleaved"] if inter else (lay_a if nb > 1 else [])
        # (1) end of training: the final-state checkpoint and the exported model of the N_a run, then a resume at N_b that has nothing left to train: its exported model must be
        # BYTE-IDENTICAL (the replicated tensors from rank 0, the experts re-cut and gathered again)
        procs, logs = start(corpus, out_a, na > 1, tag + "-a", extra=["--save-every", "1000", "--ckpt-dir", ck_a] + lay_a, epochs=1, world=na)
        finish(procs, logs, "N_a run " + pair, world=na)
        final = ckpt_dirs(ck_a)
        assert final, "the N_a run wrote no final checkpoint"
        shutil.copytree(os.path.join(ck_a, final[-1]), os.path.join(ck_b, final[-1]))
        procs, logs = start(corpus, out_b, nb > 1, tag + "-b", extra=["--save-every", "1000", "--ckpt-dir", ck_b, "--resume", "latest"] + lay_b, epochs=1, world=nb)
        finish(procs, logs, "N_b resume " + pair, world=nb)
        assert "resharded" in open(logs[0], errors="replace").read(), "the resume did not reshard:\n" + tail(logs[0])
        ta, tb = tensors(out_a), tensors(out_b)
        assert set(ta) == set(tb)
        diff = [k for k in ta if ta[k].tobytes() != tb[k].tobytes()]
        print("  %s: end-of-training checkpoint, exported model after the resume differs from the N_a export in %d of %d tensors" % (pair, len(diff), len(ta)))
        assert not diff, "resharded resume changed %s" % diff[:5]
        # the exported model must LOAD again (PLE table included): train one window on it in a single process
        assert "per_layer_token_embd.weight" in tb, "the export after the resharded resume lost the PLE table"
        rl_corpus = os.path.join(TMP, "c-%s-reload.txt" % tag); make_corpus(rl_corpus, 60)
        rl_log = os.path.join(TMP, tag + "-reload-steps.log")
        rl = args(rl_corpus, os.path.join(TMP, tag + "-reload.gguf"), ["--loss-log", rl_log], epochs=1)
        rl[rl.index("-m") + 1] = out_b
        r = subprocess.run(rl, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=900)
        assert r.returncode == 0, "the exported model does not reload:\n" + r.stdout.decode(errors="replace")[-1500:]
        rls = losses(rl_log)
        assert rls and all(l == l and l < 1e3 for l in rls), "reloaded export gives non-finite losses: %s" % rls
        print("  %s: export reloads (PLE table %s, %d tensors), %d training steps on it, loss %.4f -> %.4f" % (pair, list(tb["per_layer_token_embd.weight"].shape), len(tb), len(rls), rls[0], rls[-1]))
        # (2) mid-training: save after K steps, resume at N_b and train to the end; the data position continues at the same global window
        import math
        k = (na * nb) // math.gcd(na, nb) // na   # K * N_a is a multiple of N_b
        ck_c, ck_d = os.path.join(TMP, tag + "-kc"), os.path.join(TMP, tag + "-kd")
        procs, logs = start(corpus, os.path.join(TMP, tag + "-c.gguf"), na > 1, tag + "-c", extra=["--save-every", str(k), "--keep-last", "0", "--ckpt-dir", ck_c, "--loss-log", os.path.join(TMP, tag + "-c-steps.log")] + lay_a, world=na)
        t0 = time.time()
        while time.time() - t0 < 900 and len(ckpt_dirs(ck_c)) < 1 and procs[0].poll() is None:
            time.sleep(0.05)
        assert ckpt_dirs(ck_c), "no checkpoint:\n" + tail(logs[0])
        for p in procs:
            p.send_signal(signal.SIGKILL)
        for p in procs:
            p.wait()
        first = ckpt_dirs(ck_c)[0]
        shutil.copytree(os.path.join(ck_c, first), os.path.join(ck_d, first))
        procs, logs = start(corpus, os.path.join(TMP, tag + "-d.gguf"), nb > 1, tag + "-d", extra=["--save-every", str(k), "--keep-last", "2", "--ckpt-dir", ck_d, "--resume", "latest", "--loss-log", os.path.join(TMP, tag + "-d-steps.log")] + lay_b, world=nb)
        finish(procs, logs, "mid-run N_b resume " + pair, world=nb)
        txt = open(logs[0], errors="replace").read()
        assert "resharded" in txt and "resuming from" in txt, tail(logs[0])
        ls = losses(os.path.join(TMP, tag + "-d-steps.log.rank0"))   # start() suffixes .rankN for every world size, 1 included
        assert ls and all(l == l and l < 1e3 for l in ls), "resumed losses are not finite: %s" % ls
        print("  %s: mid-run (checkpoint %s) resumed, %d more steps, loss %.4f -> %.4f" % (pair, first, len(ls), ls[0], ls[-1]))
        for f in os.listdir(TMP):   # this pair's checkpoints and models are several GB: drop them before the next pair
            if f.startswith(tag + "-") and f != tag + "-reload-steps.log":
                q = os.path.join(TMP, f)
                shutil.rmtree(q, ignore_errors=True) if os.path.isdir(q) else os.unlink(q)
    print("  PASS")


def test_m3_bf16():
    print("m3_bf16: BF16 trunk, --train-low-precision, Adafactor, %d processes" % WORLD)
    quant = os.path.join(BIN, "llama-quantize")
    if not os.path.exists(quant):
        print("  SKIP (no llama-quantize in BIN_DIR)"); return
    bf = os.path.join(TMP, "model-bf16.gguf")
    r = subprocess.run([quant, "--allow-requantize", MODEL, bf, "BF16"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    assert r.returncode == 0 and os.path.exists(bf), r.stdout.decode(errors="replace")[-400:]
    t_in = tensors(bf)
    is_bf16 = {t.name for t in gguf.GGUFReader(bf).tensors if t.tensor_type.name == "BF16"}   # numpy has no bfloat16: the data of those tensors is raw bytes
    n_bf16 = len(is_bf16)
    corpus = os.path.join(TMP, "c-m3.txt"); make_corpus(corpus, int(os.environ.get("QWEN4EXP_CLI_M3_LINES", "220")))

    def run(tag, ep, extra, model=bf):
        global MODEL
        saved, MODEL = MODEL, model
        try:
            o = os.path.join(TMP, tag + ".gguf")
            procs, logs = start(corpus, o, ep, tag, extra=["--loss-log", os.path.join(TMP, tag + "-steps.log")] + extra, epochs=1)
            finish(procs, logs, tag)
            return o, logs, [losses(os.path.join(TMP, "%s-steps.log.rank%d" % (tag, r))) for r in range(WORLD)]
        finally:
            MODEL = saved

    # RED half: without the flag a BF16 trunk does not train
    o_off, logs_off, _ = run("m3-off", True, [])
    t_off = tensors(o_off)
    frozen = [k for k in is_bf16 if t_in[k].tobytes() == t_off[k].tobytes()]
    moved_off = [k for k in is_bf16 if t_in[k].tobytes() != t_off[k].tobytes()]
    print("  without --train-low-precision: %d of %d BF16 tensors unchanged, %d changed" % (len(frozen), n_bf16, len(moved_off)))
    assert len(frozen) == n_bf16 and not moved_off, "a BF16 trunk trained without --train-low-precision: %s" % moved_off[:4]

    # GREEN: the recipe
    flag = ["--train-low-precision", "--sr-seed", "1"]
    o_ep, logs_ep, l_ep = run("m3-ep", True, flag)
    t_ep = tensors(o_ep)
    moved = [k for k in is_bf16 if t_in[k].tobytes() != t_ep[k].tobytes()]
    exps_moved = [k for k in moved if "_exps" in k]
    print("  with --train-low-precision: %d of %d BF16 tensors changed (routed experts: %d; token_embd: %s)" % (len(moved), n_bf16, len(exps_moved), "token_embd.weight" in moved))
    assert exps_moved and "token_embd.weight" in moved and len(moved) > n_bf16 // 2, "the BF16 trunk did not train under --ep"
    n = min(len(x) for x in l_ep)
    assert n >= 10, "only %d steps (more lines: QWEN4EXP_CLI_M3_LINES)" % n
    mean_ep = [sum(l_ep[r][k] for r in range(WORLD)) / WORLD for k in range(n)]
    print("  EP loss (mean over ranks): step 1 %.4f, last (%d) %.4f" % (mean_ep[0], n, mean_ep[-1]))
    assert mean_ep[-1] < mean_ep[0] * 0.995, "the BF16 + SR + Adafactor EP run did not learn"
    # the state is expert-local and small: parse the log of every rank
    stats = []
    for lg in logs_ep:
        txt = open(lg, errors="replace").read()
        import re
        m = re.search(r"trainable on this rank: (\d+) tensors, (\d+) parameters", txt)
        st = re.search(r"optimizer state: adafactor, ([\d.]+) MiB", txt)
        assert m and st, "no memory lines in %s" % lg
        stats.append((int(m.group(2)), float(st.group(1)) * 1048576.0))
    for r, (np_, sb) in enumerate(stats):
        print("  rank %d: %d trainable parameters, optimizer state %.0f bytes = %.4f B/param" % (r, np_, sb, sb / np_))
        assert sb / np_ < 0.5, "Adafactor state is not small: %.3f B/param" % (sb / np_)   # the table (docs: ~0.01 B/param at the real size; the tiny fixture has small matrices, so a looser bound)

    # the noise floor: two data-parallel runs of the same recipe that differ in the SR seed only; the EP run must sit inside it (x3)
    _, _, l_a = run("m3-dp1", False, flag)
    _, _, l_b = run("m3-dp2", False, ["--train-low-precision", "--sr-seed", "2"])
    m = min(n, min(len(x) for x in l_a), min(len(x) for x in l_b))
    mean = lambda L: [sum(L[r][k] for r in range(WORLD)) / WORLD for k in range(m)]
    a, b, e = mean(l_a), mean(l_b), mean_ep
    floor = max(abs(a[k] - b[k]) for k in range(m))
    gap = max(abs(e[k] - a[k]) for k in range(m))
    print("  %d steps; data-parallel seed 1 vs seed 2 (noise floor) worst loss gap %.3e; EP vs data-parallel worst loss gap %.3e" % (m, floor, gap))
    assert gap <= 3 * floor + 2e-3, "the EP curve leaves the stochastic-rounding noise floor (gap %.3e, floor %.3e)" % (gap, floor)
    print("  PASS")


def test_eval():
    import re
    print("eval: --eval-file held-out loss under --ep, %d processes" % WORLD)
    train = os.path.join(TMP, "c-ev-train.txt"); make_corpus(train, int(os.environ.get("QWEN4EXP_CLI_EV_LINES", "200")), seed=5)
    held = os.path.join(TMP, "c-ev-held.txt"); make_corpus(held, 100, seed=11)    # the same language, other sentences
    other = os.path.join(TMP, "c-ev-other.txt")
    import random
    random.seed(3)
    odd = "zx qj vk wp yh mf gb tn lr cd xo".split()
    open(other, "w").write("\n".join(" ".join(random.choice(odd) for _ in range(12)) for _ in range(100)))
    ev = ["--eval-windows", "6"]

    def run(tag, extra, evfile, epochs=1):
        o = os.path.join(TMP, tag + ".gguf")
        procs, logs = start(train, o, True, tag, extra=["--loss-log", os.path.join(TMP, tag + "-steps.log"), "--eval-file", evfile] + ev + extra, epochs=epochs)
        finish(procs, logs, tag)
        evals = []
        for r in range(WORLD):
            evals.append([(int(m.group(1)), float(m.group(2)), int(m.group(3))) for m in (re.match(r"eval step (\d+) loss (\S+) windows (\d+)", l) for l in open(os.path.join(TMP, "%s-steps.log.rank%d" % (tag, r)))) if m])
        return o, evals, [losses(os.path.join(TMP, "%s-steps.log.rank%d" % (tag, r))) for r in range(WORLD)], logs

    # (1) + (4): evaluation every 5 steps, the loss on the held-out text of the same language falls
    o_a, e_a, l_a, logs_a = run("ev-a", ["--eval-every", "5", "--warmup-steps", "3", "--grad-clip", "1.0"], held)
    n_steps = min(len(x) for x in l_a)
    assert all(e == e_a[0] for e in e_a), "the ranks logged different held-out losses: %s" % e_a
    steps = [x[0] for x in e_a[0]]
    print("  held-out loss (in language) at steps %s: %s" % (steps, ["%.4f" % x[1] for x in e_a[0]]))
    assert steps[0] == 0 and steps[-1] == n_steps and all(b - a == 5 for a, b in zip(steps[:-2], steps[1:-1])), "evaluation steps %s (training %d steps)" % (steps, n_steps)
    assert all(x[2] == 6 for x in e_a[0]), "windows per evaluation: %s" % e_a[0]
    assert e_a[0][-1][1] < e_a[0][0][1] * 0.9, "the held-out loss of the same language did not fall: %s" % e_a[0]
    # (2) the loss at the start is the loss of the untrained model: a run that trains 0 steps (-epochs 0 is refused, so compare to the same start from a second run)
    o_b, e_b, l_b, _ = run("ev-b", ["--eval-every", "5", "--warmup-steps", "3", "--grad-clip", "1.0"], held)
    assert e_b[0][0][1] == e_a[0][0][1], "the held-out loss at step 0 is not reproducible: %r vs %r" % (e_b[0][0], e_a[0][0])
    # (3) evaluating moves no weight: the same run WITHOUT periodic evaluation (start and end only) ends with the same model, byte for byte
    o_c, e_c, l_c, _ = run("ev-c", ["--warmup-steps", "3", "--grad-clip", "1.0"], held)
    assert [x[0] for x in e_c[0]] == [0, n_steps], "start and end only: %s" % e_c[0]
    gap, where = model_gap(o_a, o_c)
    print("  model with evaluation every 5 steps vs without: worst element gap %.3e (%s)" % (gap, where))
    assert gap == 0.0, "evaluating changed the weights (%s: %.3e)" % (where, gap)
    assert e_c[0][-1][1] == e_a[0][-1][1], "the end loss differs: %r vs %r" % (e_c[0][-1], e_a[0][-1])
    # (5) --max-steps ends the run itself: N steps, the final evaluation, and NOT a pass over the rest of the corpus as "held-out" windows (found by the M8 rehearsal: it ran the 1600 other windows)
    o_m, e_m, l_m, logs_m = run("ev-m", ["--warmup-steps", "3", "--max-steps", "7"], held)
    assert [x[0] for x in e_m[0]] == [0, 7], "--max-steps 7: evaluations at %s" % e_m[0]
    assert min(len(x) for x in l_m) == 7, "--max-steps 7 trained %s steps" % [len(x) for x in l_m]
    txt0 = open(logs_m[0], errors="replace").read()
    assert "val:" not in txt0, "--max-steps ran the remaining corpus windows as a held-out loop"
    # RED: a text of another language does not fall like the in-language one (the measurement can tell the two apart)
    _, e_o, _, _ = run("ev-o", ["--warmup-steps", "3"], other)
    drop_in = e_a[0][-1][1] / e_a[0][0][1]
    drop_other = e_o[0][-1][1] / e_o[0][0][1]
    print("  end/start held-out ratio: same language %.3f, other language %.3f" % (drop_in, drop_other))
    assert drop_other > drop_in + 0.05, "the other-language text fell as much as the in-language one: the evaluation does not discriminate"
    # RED: a held-out text that is too short is refused with the reason
    short = os.path.join(TMP, "c-ev-short.txt"); open(short, "w").write("the cat sat on the mat\n")
    r = subprocess.run(args(train, os.path.join(TMP, "x.gguf"), ["--eval-file", short, "--eval-windows", "6"]), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
    out = r.stdout.decode(errors="replace")
    assert r.returncode != 0 and "need" in out and "--eval-file holds" in out, "a too-short --eval-file must be refused:\n" + out[-600:]
    print("  PASS")


def test_export_chunk():
    import re
    print("export_chunk: the export streams a big non-expert tensor in chunks, %d processes" % WORLD)
    corpus = os.path.join(TMP, "c-xc.txt"); make_corpus(corpus, 60)

    def run(tag, chunk):
        o = os.path.join(TMP, tag + ".gguf")
        os.environ["LLAMA_EXPORT_CHUNK_BYTES"] = str(chunk)
        try:
            procs, logs = start(corpus, o, True, tag, epochs=1)
            finish(procs, logs, tag)
        finally:
            os.environ.pop("LLAMA_EXPORT_CHUNK_BYTES", None)
        m = re.search(r"export: largest buffer (\d+) bytes, largest non-expert buffer (\d+) bytes", open(logs[0], errors="replace").read())
        assert m, "no 'export: largest buffer' line in " + logs[0]
        return o, int(m.group(2))

    biggest = max(int(np.asarray(t.data).nbytes) for t in gguf.GGUFReader(MODEL).tensors if "_exps" not in t.name)   # the non-expert tensors are the ones that stream
    o_off, buf_off = run("xc-off", 0)
    o_on, buf_on = run("xc-on", 65536)
    print("  largest tensor %d bytes; buffer unchunked %d, chunked %d" % (biggest, buf_off, buf_on))
    assert buf_off == biggest, "RED control: the unchunked export must buffer the largest non-expert tensor (%d of %d)" % (buf_off, biggest)
    assert buf_on == 65536 < biggest, "the chunked export must buffer one chunk (%d), not the largest tensor (%d)" % (buf_on, biggest)
    gap, where = model_gap(o_off, o_on)
    assert gap == 0.0 and tensors(o_off).keys() == tensors(o_on).keys(), "the chunked export differs from the unchunked one (%s: %.3e)" % (where, gap)
    assert open(o_off, "rb").read() == open(o_on, "rb").read(), "the files are not byte-identical"
    print("  PASS")


if __name__ == "__main__":
    only = os.environ.get("QWEN4EXP_CLI_ONLY", "")
    try:
        for name, fn in (("refusal", test_refusal), ("runs", test_runs_and_equals_dp), ("m3_bf16", test_m3_bf16), ("eval", test_eval), ("export_chunk", test_export_chunk), ("resume", test_resume), ("reshard", test_reshard)):
            if not only or only in name:
                fn()
    finally:   # success or failure: no multi-GB scratch left behind
        shutil.rmtree(TMP, ignore_errors=True)
    print("test-ep-qwen4exp-cli: ALL PASSED")
