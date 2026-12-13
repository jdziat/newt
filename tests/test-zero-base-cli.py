#!/usr/bin/env python3
"""llama-finetune --zero 3 of a FULL fine-tune (base weights sharded) end to end, CPU, 2 loopback ranks, on the tiny llama written by test-zero-base.

  1. plain data parallelism (--zero 0), --zero 3, and --zero 3 --zero-prefetch 1 train the same corpus: the loss of every step agrees (tolerance 1e-5), prefetch on/off give the
     identical loss log and the identical exported model, and the exported model differs from the starting one (the run trained)
  2. a sharded checkpoint written at step 20 and 40: a new group resumes from step 40 and ends with the byte-identical model of the uninterrupted run; the checkpoint holds no full
     parameter copy (each rank file is about shard + two optimizer moments)
  3. --zero 3 with --lora-rank and the base trainable is not reachable (the CLI freezes the base); --zero-prefetch without --zero 3 is refused

Device run: P4_NGL=<n> trains with n GPU layers (the base weights are then loaded shard-at-load: each rank uploads only its slice); P4_TOL sets the loss tolerance (default 1e-5, the CPU
one). With a CUDA build (LLAMA_NCCL=ON) and one GPU, two ranks share the device, which NCCL refuses: `--zero-comm nccl` must then fail with its reason on every rank and
`--zero-comm nccl-or-tcp` must fall back to the star and give the identical model. (A one-GPU-per-rank NCCL run is the rented session S5.)

usage: test-zero-base-cli.py <bin dir>
"""
import os
import re, random, subprocess, sys, tempfile, shutil

BIN = sys.argv[1] if len(sys.argv) > 1 else "build/bin"
NGL = os.environ.get("P4_NGL", "0")
TOL = float(os.environ.get("P4_TOL", "1e-5"))


def run_group(tag, world, work, extra, expect_fail=False):
    port = 20000 + random.randrange(10000)
    procs = []
    for r in range(world):
        cmd = [os.path.join(BIN, "llama-finetune"), "-m", f"{work}/tiny.gguf", "-f", f"{work}/corpus.txt", "-c", "32", "-ub", "32", "--epochs", "2", "-lr", "2e-3", "-ngl", NGL,
               "-t", "2", "-fa", "off", "--grad-clip", "0", "--dp-rank", str(r), "--dp-world", str(world), "--dp-port", str(port), "--dp-param-sync", "none",
               "--loss-log", f"{work}/{tag}.loss.{r}", "-o", f"{work}/{tag}.out.gguf"] + extra
        if r:
            cmd += ["--dp-hub", f"127.0.0.1:{port}"]
        procs.append(subprocess.Popen(cmd, stdout=open(f"{work}/{tag}.log.{r}", "w"), stderr=subprocess.STDOUT))
    codes = [p.wait() for p in procs]
    if not expect_fail and any(codes):
        sys.exit(f"{tag}: exit codes {codes}; see {work}/{tag}.log.0")
    return codes


def losses(path):
    return [float(l.split()[3]) for l in open(path) if l.startswith("step ")]


def main():
    work = tempfile.mkdtemp(prefix="zero-base-cli-")
    try:
        env = dict(os.environ, P4_WRITE_FIXTURE=f"{work}/tiny.gguf")
        subprocess.check_call([os.path.join(BIN, "test-zero-base")], env=env, stdout=subprocess.DEVNULL)
        rng = random.Random(3)
        words = "the quick brown fox jumps over a lazy dog and then sleeps by river bank while stars shine".split()
        open(f"{work}/corpus.txt", "w").write(" ".join(rng.choice(words) for _ in range(4000)))

        run_group("dp", 2, work, ["--zero", "0"])
        run_group("z3", 2, work, ["--zero", "3"])
        run_group("z3pf", 2, work, ["--zero", "3", "--zero-prefetch", "1"])
        a, b, c = (losses(f"{work}/{t}.loss.0") for t in ("dp", "z3", "z3pf"))
        assert len(a) == len(b) == len(c) > 100, (len(a), len(b), len(c))
        d = max(abs(x - y) for x, y in zip(a, b))
        print(f"max |loss(dp) - loss(zero3)| = {d:.3g} over {len(a)} steps")
        assert d <= TOL, (d, TOL)
        assert b == c, "prefetch changed the loss log"
        assert open(f"{work}/z3.out.gguf", "rb").read() == open(f"{work}/z3pf.out.gguf", "rb").read(), "prefetch changed the exported model"
        assert open(f"{work}/z3.out.gguf", "rb").read() != open(f"{work}/tiny.gguf", "rb").read(), "the model did not train"
        assert a[-1] < a[0] * 0.8, (a[0], a[-1])

        if NGL != "0":
            log = open(f"{work}/z3.log.0").read()
            assert "shard-at-load" in log, "the device run did not load shard-at-load"
            m = re.search(r"ggml_cuda_init: found \d+ CUDA devices", log)
            assert m, "the rank log shows no CUDA device: the device run silently used the CPU"
            print("backend: CUDA0 (rank 0 log: %s)" % m.group(0).strip())   # the nightly runner proves requested == actual from this line
            run_group("z3fb", 2, work, ["--zero", "3", "--zero-comm", "nccl-or-tcp"])
            assert open(f"{work}/z3fb.out.gguf", "rb").read() == open(f"{work}/z3.out.gguf", "rb").read(), "the nccl-or-tcp fallback changed the exported model"
            codes = run_group("z3nccl", 2, work, ["--zero", "3", "--zero-comm", "nccl"], expect_fail=True)
            assert all(codes), "NCCL on two ranks of one device must be refused"
            assert "--zero-comm" in open(f"{work}/z3nccl.log.0").read(), "the refusal does not name --zero-comm"
            print("device: shard-at-load logged; nccl-or-tcp falls back to the star (identical model); nccl on a shared device is refused with a reason")

        ck = f"{work}/ck"
        run_group("full", 2, work, ["--zero", "3", "--zero-prefetch", "1", "--ckpt-dir", ck, "--save-every", "20", "--epochs", "1"])
        shutil.rmtree(f"{ck}/ckpt-0000000060", ignore_errors=True)
        for n in os.listdir(ck):
            if n > "ckpt-0000000040":
                shutil.rmtree(f"{ck}/{n}")
        run_group("res", 2, work, ["--zero", "3", "--zero-prefetch", "1", "--ckpt-dir", ck, "--save-every", "20", "--epochs", "1", "--resume", "latest"])
        assert open(f"{work}/full.out.gguf", "rb").read() == open(f"{work}/res.out.gguf", "rb").read(), "the resumed model differs"
        sz = os.path.getsize(f"{ck}/ckpt-0000000040/state-rank0000.sckp")
        # 67904 parameters: a shard is 136 KB, two moments 272 KB; a full parameter copy would add 272 KB on rank 0
        assert sz < 440_000, sz
        print(f"sharded checkpoint: resume from step 40 is byte-identical; each rank file {sz} bytes")

        codes = run_group("bad", 2, work, ["--zero", "0", "--zero-prefetch", "1"], expect_fail=True)
        assert all(codes), "--zero-prefetch without --zero 3 must be refused"
        print("ok")
    finally:
        shutil.rmtree(work, ignore_errors=True)


main()
