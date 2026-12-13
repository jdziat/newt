#!/usr/bin/env python3
"""llama-finetune checkpoint / resume, end to end on the CPU with a tiny random llama (tests/ckpt/make_tiny_llama.py).

  1. bit-exact resume: train 2N steps in one run  vs  train to N (--save-every N), kill nothing, then --resume latest and continue to 2N: the loss of EVERY step
     and the final adapter CRC are identical (CPU: same bits)
  2. the SAME with a SIGKILL in the middle of the second leg: the last valid checkpoint resumes and the end state is still identical
  3. the refusals: a different learning rate / lora rank / corpus / model, a corrupted state file, a flipped manifest byte: a clear message, non-zero exit, nothing trained
  4. --keep-last keeps the newest K
  5. a checkpoint written by AdamW carries the moments: a resume WITHOUT them (mutation: CKPT_TEST_DROP_MOMENTS handled by test-ckpt-opt) is covered there; here the
     identity of the loss curves is the proof.
usage: test-train-ckpt-cli.py BUILD_BIN_DIR
"""
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ckpt"))
import make_tiny_llama  # noqa: E402

BIN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "build", "bin"))
FT = os.path.join(BIN, "llama-finetune")
if not os.path.exists(FT):
    print("test-train-ckpt-cli: SKIP (no %s)" % FT)
    sys.exit(0)

W = tempfile.mkdtemp(prefix="ckpt-cli-")
fails = []


def check(cond, msg):
    if not cond:
        fails.append(msg)
        print("FAIL:", msg)


def run(args, cwd=W, timeout=300, kill_after=None):
    cmd = [FT, "-m", "m.gguf", "-f", "c.txt", "-c", "32", "-b", "32", "-ub", "32", "-ngl", "0", "-t", "4", "-fa", "off",
           "--lora-rank", "4", "--epochs", "2", "--val-split", "0.0"] + args
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if kill_after is not None:
        # SIGKILL once the n-th checkpoint directory appears (a hard kill, no unwinding)
        deadline = time.time() + timeout
        while time.time() < deadline and p.poll() is None:
            n = len([d for d in os.listdir(os.path.join(cwd, kill_after[0])) if d.startswith("ckpt-")]) if os.path.isdir(os.path.join(cwd, kill_after[0])) else 0
            if n >= kill_after[1]:
                time.sleep(0.05)
                p.send_signal(signal.SIGKILL)
                break
            time.sleep(0.02)
    out, _ = p.communicate(timeout=timeout)
    return p.returncode, out


def steps(path):
    r = {}
    for line in open(path):
        m = re.match(r"step (\d+) loss (\S+)", line)
        if m:
            r[int(m.group(1))] = m.group(2)
    return r


def crc(path):
    for line in open(path):
        if line.startswith("adapter crc"):
            return line.split()[-1]
    return None


try:
    make_tiny_llama.make(os.path.join(W, "m.gguf"))
    make_tiny_llama.make_corpus(os.path.join(W, "c.txt"))

    # reference: uninterrupted
    rc, out = run(["--lora-out", "ref.gguf", "--loss-log", "ref.log"])
    check(rc == 0, "reference run failed: " + out[-400:])
    ref = steps(os.path.join(W, "ref.log"))
    total = max(ref)
    check(total >= 20, "the reference run has only %d steps" % total)
    half = total // 2
    print("reference: %d steps, adapter crc %s" % (total, crc(os.path.join(W, "ref.log"))))

    # 1. train to the half way point with saves, then resume to the end
    #    (the first leg is the SAME configuration with --epochs 2; it is stopped by a step budget via --save-every + kill below, so here it runs whole and we resume from the
    #    checkpoint at `half`, which the uninterrupted run with --save-every also wrote)
    rc, out = run(["--lora-out", "a.gguf", "--loss-log", "a.log", "--ckpt-dir", "ck1", "--save-every", str(half), "--keep-last", "5"])
    check(rc == 0, "run with --save-every failed: " + out[-400:])
    a = steps(os.path.join(W, "a.log"))
    check(a == ref, "saving checkpoints changed the loss curve")
    check(crc(os.path.join(W, "a.log")) == crc(os.path.join(W, "ref.log")), "saving checkpoints changed the adapter")
    names = sorted(d for d in os.listdir(os.path.join(W, "ck1")) if d.startswith("ckpt-"))
    check(names[0] == "ckpt-%010d" % half, "first checkpoint is %s, expected step %d" % (names[:1], half))
    # resume from the checkpoint at `half` (explicit path), leg 2 only
    shutil.copy(os.path.join(W, "a.log"), os.path.join(W, "b-first.log"))
    first = {k: v for k, v in a.items() if k <= half}
    rc, out = run(["--lora-out", "b.gguf", "--loss-log", "b.log", "--ckpt-dir", "ck2", "--resume", os.path.join(W, "ck1", "ckpt-%010d" % half)])
    check(rc == 0, "resume failed: " + out[-600:])
    b = steps(os.path.join(W, "b.log"))
    check(sorted(b) == list(range(half + 1, total + 1)), "resumed run logged steps %s..%s, expected %d..%d" % (min(b, default=None), max(b, default=None), half + 1, total))
    merged = dict(first); merged.update(b)
    check(merged == ref, "the resumed loss curve differs from the uninterrupted one at steps %s" % [k for k in ref if merged.get(k) != ref[k]][:5])
    check(crc(os.path.join(W, "b.log")) == crc(os.path.join(W, "ref.log")), "the resumed adapter differs from the uninterrupted one (crc %s vs %s)" % (crc(os.path.join(W, "b.log")), crc(os.path.join(W, "ref.log"))))
    # the exported adapter files are byte-identical too
    check(open(os.path.join(W, "b.gguf"), "rb").read() == open(os.path.join(W, "ref.gguf"), "rb").read(), "the resumed adapter file is not byte-identical")

    # 2. a hard kill in the middle, then --resume latest
    q = max(2, total // 8)
    rc, out = run(["--lora-out", "k.gguf", "--loss-log", "k.log", "--ckpt-dir", "ck3", "--save-every", str(q)], kill_after=("ck3", 2))
    check(rc != 0, "the killed run exited 0")
    got = [d for d in os.listdir(os.path.join(W, "ck3")) if d.startswith("ckpt-")]
    check(len(got) >= 2, "no checkpoints before the kill")
    rc, out = run(["--lora-out", "k2.gguf", "--loss-log", "k.log", "--ckpt-dir", "ck3", "--save-every", str(q), "--resume", "latest"])
    check(rc == 0, "resume latest after a SIGKILL failed: " + out[-600:])
    k = steps(os.path.join(W, "k.log"))
    check(all(k.get(s) == ref[s] for s in ref) , "the loss curve after kill + resume differs from the uninterrupted run")
    check(crc(os.path.join(W, "k.log")) == crc(os.path.join(W, "ref.log")), "adapter crc after kill + resume differs")

    # 3. refusals
    def refuses(extra, what, expect):
        rc, out = run(["--lora-out", "x.gguf", "--ckpt-dir", "ck4", "--resume", os.path.join(W, "ck1", "ckpt-%010d" % half)] + extra)
        check(rc != 0 and expect in out and "refusing to resume" in out, "%s: rc=%d, expected '%s' in: %s" % (what, rc, expect, out[-300:]))
        check(not os.path.exists(os.path.join(W, "ck4")) or not os.listdir(os.path.join(W, "ck4")), "%s: a refused resume wrote checkpoints" % what)
    refuses(["-lr", "0.0003"], "different learning rate", "configuration differs")
    refuses(["--warmup-steps", "3"], "different schedule", "configuration differs")
    refuses(["--grad-clip", "0.5"], "different clip", "configuration differs")
    # a different LoRA rank is a different trainable set: the first check that trips is the model id
    r = subprocess.run([FT, "-m", "m.gguf", "-f", "c.txt", "-c", "32", "-b", "32", "-ub", "32", "-ngl", "0", "-t", "4", "-fa", "off", "--lora-rank", "8", "--epochs", "2", "--val-split", "0.0",
                        "--lora-out", "x.gguf", "--resume", os.path.join(W, "ck1", "ckpt-%010d" % half)], cwd=W, capture_output=True, text=True)
    check(r.returncode != 0 and "different model" in (r.stdout + r.stderr), "a different lora rank must be refused as a different model: " + (r.stdout + r.stderr)[-300:])
    make_tiny_llama.make_corpus(os.path.join(W, "c2.txt"), seed=99)
    r = subprocess.run([FT, "-m", "m.gguf", "-f", "c2.txt", "-c", "32", "-b", "32", "-ub", "32", "-ngl", "0", "-t", "4", "-fa", "off", "--lora-rank", "4", "--epochs", "2", "--val-split", "0.0",
                        "--lora-out", "x.gguf", "--resume", os.path.join(W, "ck1", "ckpt-%010d" % half)], cwd=W, capture_output=True, text=True)
    check(r.returncode != 0 and ("configuration differs" in (r.stdout + r.stderr) or "windows per epoch" in (r.stdout + r.stderr)), "a different corpus must be refused: " + (r.stdout + r.stderr)[-300:])
    # a corrupted state file
    shutil.copytree(os.path.join(W, "ck1"), os.path.join(W, "ck5"))
    sp = os.path.join(W, "ck5", "ckpt-%010d" % half, "state-rank0000.sckp")
    data = bytearray(open(sp, "rb").read())
    data[len(data) // 2] ^= 0x10
    open(sp, "wb").write(bytes(data))
    rc, out = run(["--lora-out", "x.gguf", "--resume", os.path.join(W, "ck5", "ckpt-%010d" % half)])
    check(rc != 0 and "sha256 mismatch" in out, "a corrupted state file must be refused: " + out[-300:])
    # a flipped byte in the manifest
    mp = os.path.join(W, "ck5", "ckpt-%010d" % half, "manifest.json")
    data = bytearray(open(mp, "rb").read())
    data[40] ^= 0x01
    open(mp, "wb").write(bytes(data))
    rc, out = run(["--lora-out", "x.gguf", "--resume", os.path.join(W, "ck5", "ckpt-%010d" % half)])
    check(rc != 0 and "manifest" in out, "a corrupted manifest must be refused: " + out[-300:])
    # latest skips the broken newest checkpoint
    rc, out = run(["--lora-out", "x.gguf", "--ckpt-dir", "ck5", "--resume", "latest"])
    check(rc == 0 or "does not verify" in out or "skipping" in out, "latest with a broken newest checkpoint: " + out[-300:])

    # 4. keep-last
    rc, out = run(["--lora-out", "kl.gguf", "--ckpt-dir", "ck6", "--save-every", "3", "--keep-last", "2"])
    check(rc == 0, "keep-last run failed")
    kept = sorted(d for d in os.listdir(os.path.join(W, "ck6")) if d.startswith("ckpt-"))
    check(len(kept) == 2 and kept[-1] == "ckpt-%010d" % total, "keep-last 2 left %s" % kept)

    # 5. the optimizer matrix, end to end: every optimizer x {f32, bf16 + stochastic rounding, bf16 + fp32 master}: resume == uninterrupted, to the bit
    #    (loss of every step, adapter CRC). The state of Lion / Adafactor / 8-bit AdamW / SGDM, the master copies and the step counter are all in the checkpoint.
    for opt in ("adamw", "sgd", "lion", "adafactor", "adamw8bit", "sgdm"):
        for dt, master in (("f32", False), ("bf16", False), ("bf16", True)):
            tag = "%s-%s%s" % (opt, dt, "-master" if master else "")
            extra = ["--optimizer", opt, "--adapter-dtype", dt, "--sr-seed", "5"] + (["--master-weights", "fp32"] if master else [])
            rc, out = run(extra + ["--lora-out", tag + "-ref.gguf", "--loss-log", tag + "-ref.log"])
            if rc != 0:
                check(False, "%s: reference run failed: %s" % (tag, out[-300:]))
                continue
            rc, out = run(extra + ["--lora-out", tag + "-a.gguf", "--loss-log", tag + "-a.log", "--ckpt-dir", tag + "-ck", "--save-every", str(half)])
            check(rc == 0, "%s: run with --save-every failed: %s" % (tag, out[-300:]))
            rc, out = run(extra + ["--lora-out", tag + "-b.gguf", "--loss-log", tag + "-b.log", "--ckpt-dir", tag + "-ck2", "--resume", os.path.join(W, tag + "-ck", "ckpt-%010d" % half)])
            check(rc == 0, "%s: resume failed: %s" % (tag, out[-300:]))
            if rc != 0:
                continue
            r0, rb = steps(os.path.join(W, tag + "-ref.log")), steps(os.path.join(W, tag + "-b.log"))
            check(all(rb.get(k) == r0[k] for k in r0 if k > half), "%s: the resumed loss curve differs from the uninterrupted one" % tag)
            check(crc(os.path.join(W, tag + "-b.log")) == crc(os.path.join(W, tag + "-ref.log")), "%s: the resumed adapter differs (crc)" % tag)
            check(open(os.path.join(W, tag + "-b.gguf"), "rb").read() == open(os.path.join(W, tag + "-ref.gguf"), "rb").read(), "%s: the resumed adapter file is not byte-identical" % tag)
            print("matrix %s: resume is bit-exact" % tag)
    # settings that change the numerics but used to be missing from the checkpoint identity: refused, not resumed into a different run
    tag = "adamw-bf16"
    for what, extra in (("a different --sr-seed", ["--sr-seed", "6"]), ("master weights switched on", ["--master-weights", "fp32"]), ("another adapter dtype", ["--adapter-dtype", "f16"]),
                        ("another --q8-block", ["--q8-block", "64"]), ("another optimizer", ["--optimizer", "lion"])):
        base = ["--optimizer", "adamw", "--adapter-dtype", "bf16", "--sr-seed", "5"]
        for k in range(0, len(extra), 2):   # the changed flag replaces the one in `base`
            if extra[k] in base:
                i = base.index(extra[k]); del base[i:i + 2]
        rc, out = run(base + extra + ["--lora-out", "x.gguf", "--ckpt-dir", "ck-id", "--resume", os.path.join(W, "adamw-bf16-ck", "ckpt-%010d" % half)])
        check(rc != 0 and ("configuration differs" in out or "different model" in out or "differs" in out), "%s must be refused: rc=%d %s" % (what, rc, out[-300:]))
finally:
    shutil.rmtree(W, ignore_errors=True)

if fails:
    print("test-train-ckpt-cli: %d failure(s)" % len(fails))
    sys.exit(1)
print("test-train-ckpt-cli: ok")
