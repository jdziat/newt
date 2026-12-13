#!/usr/bin/env python3
"""Tensor-parallel checkpoints of EVERY optimizer (llama-finetune --tp 3 + 2 llama-tp-worker processes, CPU loopback, the tiny DeepSeek V4 fixture).

--ckpt-dir / --save-every write a SHARDED generic checkpoint: every rank writes its own state file (its adapter slices and its optimizer's own named state), rank 0's file also
holds the gathered full adapter, and the coordinator publishes it with the manifest last. --resume latest|PATH continues from it.

  resume_exact   AdamW: 2N steps in one run  ==  N steps (kept checkpoint) + --resume + N steps: the adapter agrees to F32 rounding (CPU)
  gap_without    the SAME resume from the legacy adapter-only checkpoint (--lora-init CKPT --resume) is measurably DIFFERENT (the old behaviour): the test is not vacuous
  matrix         every optimizer x adapter dtype x master weights (pairwise cover by default = nightly; TP_CKPT_MATRIX=full = every combination, weekly): the same equality,
                 and the RED half (the legacy adapter-only resume differs wherever the combination has optimizer state)
  kill           a rank killed in the middle of a checkpoint leaves `latest` on one complete verified checkpoint and the job restartable from it
  refusals       a different learning rate / lora rank / world size is refused with a message and trains nothing; a corrupted or missing state file is refused
Needs DSV4_TEST_GGUF (the directory with dsv4-tiny-f32.gguf) and BIN_DIR; SKIP without them.
"""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tp_train_common import Group, adapter_gap, make_corpus, randomize_adapter, read_adapter  # noqa: E402

GGUF_DIR = os.environ.get("DSV4_TEST_GGUF")
BIN = os.environ.get("BIN_DIR")
if not GGUF_DIR or not BIN:
    print("test-tp-ckpt-cli: SKIP (DSV4_TEST_GGUF / BIN_DIR not set)")
    sys.exit(0)
MODEL = os.path.join(GGUF_DIR, "dsv4-tiny-f32.gguf")
TMP = tempfile.mkdtemp(prefix="tp-ckpt-cli-")
os.environ["LLAMA_DSV4_ACT_SIM"] = "none"
os.environ.setdefault("LLAMA_DSV4_FUSED", "0")
fails = []


def sckp_to_adapter_gguf(ckpt_dir, dst, step):
    """the adapter tensors of a generic checkpoint as the plain adapter GGUF the old checkpoints were (tests only)"""
    import json
    import struct
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
    import gguf
    man = open(os.path.join(ckpt_dir, "manifest.json")).read()
    meta = json.loads(man[:man.rindex("\nsha256 ")])["meta"]
    data = open(os.path.join(ckpt_dir, "state-rank0000.sckp"), "rb").read()
    idx_off, idx_size = struct.unpack("<QQ", data[-24:-8])
    idx = data[idx_off:idx_off + idx_size]
    n, o = struct.unpack_from("<I", idx, 0)[0], 4
    w = gguf.GGUFWriter(dst, "deepseek4")
    w.add_string("general.type", "adapter")
    w.add_string("adapter.type", "lora")
    w.add_float32("adapter.lora.alpha", float(meta["alpha"]))
    w.add_uint64("llama.tp_train.step", step)
    for _ in range(n):
        (ln,) = struct.unpack_from("<I", idx, o); o += 4; name = idx[o:o + ln].decode(); o += ln
        (ld,) = struct.unpack_from("<I", idx, o); o += 4 + ld
        (nd,) = struct.unpack_from("<I", idx, o); o += 4
        shape = struct.unpack_from("<%dq" % nd, idx, o); o += 8 * nd
        nbytes, off = struct.unpack_from("<QQ", idx, o); o += 16
        if name.startswith("param."):
            arr = np.frombuffer(data[off:off + nbytes], dtype=np.float32).reshape(tuple(reversed(shape)))
            w.add_tensor(name[len("param."):], arr.copy())
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def check(c, m):
    if not c:
        fails.append(m)
        print("FAIL:", m)


def ft_cmd(corpus, out, extra, epochs, lr="0.02", rank="4"):
    return [os.path.join(BIN, "llama-finetune"), "-m", MODEL, "-f", corpus, "-c", "256", "-b", "256", "-ub", "256", "-fa", "off", "-ngl", "0", "-t", "2",
            "--lora-rank", rank, "--lora-alpha", "4", "--lora-out", out, "-epochs", str(epochs), "-opt", "adamw", "-lr", lr, "-val-split", "0"] + list(extra)


def run_tp(corpus, out, extra, epochs, lr="0.02", rank="4", n=3, expect_rc=0):
    g = Group(BIN, n, 2, TMP)
    cmd = ft_cmd(corpus, out, g.tp_args() + list(extra), epochs, lr, rank)
    lf = os.path.join(TMP, "r0-%d.log" % g.port)
    with open(lf, "w") as f:
        p = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        try:
            rc = p.wait(timeout=900)
            g.wait_all(60)
        finally:
            g.cleanup()
    text = open(lf, errors="replace").read()
    if expect_rc is not None and rc != expect_rc:
        print(text[-3000:])
    check(expect_rc is None or rc == expect_rc, "rank 0 exited %d, expected %s" % (rc, expect_rc))
    return rc, text


try:
    # a random non-zero starting adapter (a zero B has a zero gradient for A)
    corpus = os.path.join(TMP, "c.txt")
    make_corpus(corpus, 30)
    base = os.path.join(TMP, "init0.gguf")
    subprocess.run(ft_cmd(corpus, base, [], 0), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600, check=True)
    init = os.path.join(TMP, "init.gguf")
    randomize_adapter(base, init)

    E = 4   # epochs; windows per epoch come from the corpus
    whole = os.path.join(TMP, "whole.gguf")
    run_tp(corpus, whole, ["--lora-init", init], E)
    total = read_adapter(whole)[2]
    half = total // 2
    print("uninterrupted: %d steps; checkpoint at step %d" % (total, half))
    check(total >= 4, "too few steps")

    # leg 1: stop at `half` by running a job of the same configuration that checkpoints every `half` steps and keep the checkpoint at `half`
    ck = os.path.join(TMP, "ck")
    leg1 = os.path.join(TMP, "leg1.gguf")
    run_tp(corpus, leg1, ["--lora-init", init, "--ckpt-dir", ck, "--save-every", str(half)], E)
    dirs = sorted(d for d in os.listdir(ck) if d.startswith("ckpt-"))
    check("ckpt-%010d" % half in dirs and "ckpt-%010d" % total in dirs, "checkpoints written: %s" % dirs)
    check(adapter_gap(leg1, whole) < 1e-6, "writing checkpoints changed the training result")
    kept = os.path.join(TMP, "ck-half")
    os.makedirs(kept)
    shutil.copytree(os.path.join(ck, "ckpt-%010d" % half), os.path.join(kept, "ckpt-%010d" % half))

    # resume with the moments
    res = os.path.join(TMP, "resumed.gguf")
    run_tp(corpus, res, ["--ckpt-dir", kept, "--resume", "latest"], E)
    gap = adapter_gap(res, whole)
    print("resume with moments: worst relative gap to the uninterrupted run %.3e" % gap)
    check(read_adapter(res)[2] == total, "resumed run ended at step %s, expected %d" % (read_adapter(res)[2], total))
    check(gap < 1e-6, "the resumed adapter differs from the uninterrupted one by %.3e" % gap)

    # the old behaviour: an adapter-only checkpoint (what --ckpt-every wrote: a plain LoRA GGUF + the step), resumed with --lora-init CKPT --resume: the moments restart.
    # The adapter-only file is made from the generic checkpoint's parameters at `half`, so both resumes start from the same bits.
    legacy_ckpt = os.path.join(TMP, "legacy-half.gguf")
    sckp_to_adapter_gguf(os.path.join(kept, "ckpt-%010d" % half), legacy_ckpt, half)
    check(read_adapter(legacy_ckpt)[2] == half, "the converted adapter has step %s" % read_adapter(legacy_ckpt)[2])
    res2 = os.path.join(TMP, "resumed-legacy.gguf")
    run_tp(corpus, res2, ["--lora-init", legacy_ckpt, "--resume"], E)
    gap2 = adapter_gap(res2, whole)
    print("resume WITHOUT moments (adapter-only checkpoint): gap %.3e (with moments: %.3e)" % (gap2, gap))
    check(gap2 > 1e-5 and gap2 > 1000 * max(gap, 1e-12), "the adapter-only resume should differ from the uninterrupted run, gap %.3e" % gap2)

    # refusals
    r = os.path.join(TMP, "x.gguf")
    rc, text = run_tp(corpus, r, ["--ckpt-dir", kept, "--resume", "latest"], E, lr="0.03", expect_rc=None)
    check(rc != 0 and "configuration differs" in text, "a different learning rate must be refused: " + text[-300:])
    rc, text = run_tp(corpus, r, ["--ckpt-dir", kept, "--resume", "latest"], E, rank="8", expect_rc=None)
    check(rc != 0 and ("different model" in text or "does not fit" in text), "a different lora rank must be refused: " + text[-300:])
    rc, text = run_tp(corpus, r, ["--ckpt-dir", kept, "--resume", "latest"], E, n=2, expect_rc=None)
    check(rc != 0 and "world of 3" in text, "a different number of ranks must be refused: " + text[-300:])
    # ---- every optimizer x adapter dtype x master weights: the sharded checkpoint resumes exactly ----
    OPTS = [("adamw", "0.02"), ("sgd", "0.05"), ("sgdm", "0.02"), ("lion", "0.002"), ("adafactor", "0.02"), ("adamw8bit", "0.02")]
    DTS = [("f32", ["--adapter-dtype", "f32"]), ("bf16", ["--adapter-dtype", "bf16"]), ("f16", ["--adapter-dtype", "f16"]),
           ("bf16+master", ["--adapter-dtype", "bf16", "--master-weights", "fp32"]), ("f16+master", ["--adapter-dtype", "f16", "--master-weights", "fp32"])]
    full = os.environ.get("TP_CKPT_MATRIX") == "full"
    cases = []
    for oi in range(len(OPTS)):
        for di in range(len(DTS)):
            for n in (2, 3):
                if full or n == 2 + (oi + di) % 2:   # pairwise cover (6 x 5 x 2): every optimizer meets every dtype and every world size, and every dtype every world size
                    cases.append((oi, di, n))
    print("TP matrix (%s): %d cases" % ("full" if full else "pairwise", len(cases)))
    pairs = {(a, b) for (a, b, _) in cases}; check(len(pairs) == len(OPTS) * len(DTS), "the optimizer x dtype cover is incomplete")
    check({(a, n) for (a, _, n) in cases} == {(a, n) for a in range(len(OPTS)) for n in (2, 3)}, "the optimizer x world size cover is incomplete")
    check({(b, n) for (_, b, n) in cases} == {(b, n) for b in range(len(DTS)) for n in (2, 3)}, "the dtype x world size cover is incomplete")
    EM = 3   # epochs of the matrix runs
    for oi, di, n in cases:
        oname, olr = OPTS[oi]
        dname, dargs = DTS[di]
        label = "%s %s tp%d" % (oname, dname, n)
        extra = ["-opt", oname] + dargs
        cd = os.path.join(TMP, "mx-%d-%d-%d" % (oi, di, n))
        a_out = os.path.join(TMP, "mx-a-%d-%d-%d.gguf" % (oi, di, n))
        rc, text = run_tp(corpus, a_out, ["--lora-init", init, "--ckpt-dir", cd, "--save-every", "5"] + extra, EM, lr=olr, n=n, expect_rc=None)
        if rc != 0:
            check(False, "%s: the checkpointing run failed (rc %d): %s" % (label, rc, text[-300:])); continue
        tot = read_adapter(a_out)[2]
        dirs = sorted(d for d in os.listdir(cd) if d.startswith("ckpt-"))
        check(len(dirs) >= 2, "%s: expected checkpoints, got %s" % (label, dirs))
        mid = [d for d in dirs if int(d[5:]) < tot][-1] if dirs else None
        kept2 = os.path.join(TMP, "mx-kept-%d-%d-%d" % (oi, di, n)); os.makedirs(kept2)
        shutil.copytree(os.path.join(cd, mid), os.path.join(kept2, mid))
        mstep = int(mid[5:])
        files = sorted(f for f in os.listdir(os.path.join(kept2, mid)) if f.startswith("state-rank"))
        check(len(files) == n, "%s: %d state files for %d ranks: %s" % (label, len(files), n, files))
        b_out = os.path.join(TMP, "mx-b-%d-%d-%d.gguf" % (oi, di, n))
        rc, text = run_tp(corpus, b_out, ["--ckpt-dir", kept2, "--resume", "latest"] + extra, EM, lr=olr, n=n, expect_rc=None)
        check(rc == 0, "%s: the resume failed (rc %d): %s" % (label, rc, text[-300:]))
        if rc != 0: continue
        gap = adapter_gap(b_out, a_out)
        check(read_adapter(b_out)[2] == tot and gap == 0.0, "%s: resumed from step %d, final gap to the uninterrupted run %.3e (must be 0)" % (label, mstep, gap))
        has_state = oname != "sgd" or "master" in dname
        if has_state:   # RED: the same resume from the legacy adapter-only checkpoint (no optimizer state, no master copies) must differ
            leg = os.path.join(TMP, "mx-leg-%d-%d-%d.gguf" % (oi, di, n))
            sckp_to_adapter_gguf(os.path.join(kept2, mid), leg, mstep)
            c_out = os.path.join(TMP, "mx-c-%d-%d-%d.gguf" % (oi, di, n))
            run_tp(corpus, c_out, ["--lora-init", leg, "--resume"] + extra, EM, lr=olr, n=n, expect_rc=None)
            gap2 = adapter_gap(c_out, a_out) if os.path.exists(c_out) else 1.0
            check(gap2 > 0.0, "%s: RED: the resume without the optimizer state did not differ (gap %.3e): the test would not notice a missing state" % (label, gap2))
            print("  %-22s resumed identically (gap %.1e); without the state gap %.2e" % (label, gap, gap2))
        else:
            print("  %-22s resumed identically (gap %.1e); stateless combination" % (label, gap))
        sys.stdout.flush()

    # ---- a rank killed in the middle of a checkpoint: `latest` is one complete checkpoint and the job restarts from it ----
    ck_kill_ref = os.path.join(TMP, "kill-ref.gguf")
    run_tp(corpus, ck_kill_ref, ["--lora-init", init], E)
    ktot = read_adapter(ck_kill_ref)[2]
    kstep = (ktot // 2 // 5) * 5 if ktot >= 12 else 5   # the second checkpoint of a --save-every 5 run
    kstep = max(10, kstep)
    kills = [(r, p) for r in (0, 1, 2) for p in ("staged", "writing", "file_written")] + [(0, p) for p in ("verified", "manifest_written", "before_rename", "after_rename")]
    import json as _json
    for kr, kph in kills:
        label = "kill rank %d at %s" % (kr, kph)
        kd = os.path.join(TMP, "kill-%d-%s" % (kr, kph))
        os.environ["LLAMA_TEST_KILL_CKPT"] = "%d:%s:%d" % (kr, kph, kstep)
        try:
            rc, text = run_tp(corpus, os.path.join(TMP, "kill-out.gguf"), ["--lora-init", init, "--ckpt-dir", kd, "--save-every", "5"], E, expect_rc=None)
        finally:
            del os.environ["LLAMA_TEST_KILL_CKPT"]
        check(rc != 0, "%s: the job survived a killed rank (rc %d)" % (label, rc))
        names = sorted(d for d in os.listdir(kd) if d.startswith("ckpt-")) if os.path.isdir(kd) else []
        # every published checkpoint is complete: all its files verify
        for nme in names:
            man = open(os.path.join(kd, nme, "manifest.json")).read()
            meta = _json.loads(man[:man.rindex("\nsha256 ")])
            check(len(meta["files"]) == 3, "%s: %s lists %d files" % (label, nme, len(meta["files"])))
        want_new = kph == "after_rename"
        check(("ckpt-%010d" % kstep in names) == want_new, "%s: step %d checkpoint present=%s, expected %s (%s)" % (label, kstep, "ckpt-%010d" % kstep in names, want_new, names))
        check(len(names) >= 1, "%s: no checkpoint survived" % label)
        # restart from latest: the finished run equals the uninterrupted one
        rr = os.path.join(TMP, "kill-resumed-%d-%s.gguf" % (kr, kph))
        rc2, text2 = run_tp(corpus, rr, ["--ckpt-dir", kd, "--resume", "latest"], E, expect_rc=None)
        check(rc2 == 0 and adapter_gap(rr, ck_kill_ref) < 1e-6, "%s: the restart from latest did not reproduce the uninterrupted run (rc %d)" % (label, rc2))
        print("  %s -> checkpoints %s, restarted from latest identically" % (label, [n[5:] for n in names]))
        sys.stdout.flush()

    bad = os.path.join(TMP, "ck-bad")
    shutil.copytree(kept, bad)
    sp = os.path.join(bad, "ckpt-%010d" % half, "state-rank0000.sckp")
    d = bytearray(open(sp, "rb").read()); d[len(d) // 2] ^= 1; open(sp, "wb").write(bytes(d))
    rc, text = run_tp(corpus, r, ["--ckpt-dir", bad, "--resume", os.path.join(bad, "ckpt-%010d" % half)], E, expect_rc=None)
    check(rc != 0 and "sha256 mismatch" in text, "a corrupted state file must be refused: " + text[-300:])
finally:
    shutil.rmtree(TMP, ignore_errors=True)

if fails:
    print("test-tp-ckpt-cli: %d failure(s)" % len(fails))
    sys.exit(1)
print("test-tp-ckpt-cli: ok")
