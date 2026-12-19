#!/usr/bin/env python3
"""llama-finetune + S3 backup, end to end on the CPU against the LOCAL fake S3 server (tests/ckpt/fake_s3.py, 127.0.0.1). Nothing here contacts a real object store.

  1. --backup-s3 --backup-async: every checkpoint reaches the store (manifest last), the training exit code is 0, and the secret appears NOWHERE: not in the output of the
     program, not in the checkpoint directory, not in the loss log
  2. --restore-s3 on an empty directory: download + verify + resume gives the bit-identical adapter of an uninterrupted run
  3. --backup-keep N keeps the newest N at the store
  4. an unreachable endpoint / wrong credentials / missing credentials: training still finishes (exit 3, a clear message) or refuses to start (missing credentials); the
     secret is not in those messages either
usage: test-train-s3-cli.py BUILD_BIN_DIR
"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "ckpt"))
import make_tiny_llama  # noqa: E402

BIN = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "build", "bin"))
FT = os.path.join(BIN, "llama-finetune")
if not os.path.exists(FT):
    print("test-train-s3-cli: SKIP (no %s)" % FT)
    sys.exit(0)

ACCESS = "AKIACLITESTKEY0000"
SECRET = "cLi/SeCrEt+value=12345~abcdef"
W = tempfile.mkdtemp(prefix="s3-cli-")
fails = []


def check(c, m):
    if not c:
        fails.append(m)
        print("FAIL:", m)


class Server:
    def __init__(self, tls=None):
        extra = ["--tls-cert", tls[0], "--tls-key", tls[1]] if tls else []
        self.tls = bool(tls)
        self.p = subprocess.Popen([sys.executable, "-I", os.path.join(HERE, "ckpt", "fake_s3.py"), "--access-key", ACCESS, "--secret-key", SECRET, "--bucket", "bk", "--allow-small-parts"] + extra,
                                  stdout=subprocess.PIPE, text=True)
        self.port = int(self.p.stdout.readline().split()[1])

    def objects(self):
        if self.tls:
            import ssl
            ctx = ssl.create_default_context(cafile=os.path.join(W, "pki", "ca.pem"))
            return json.load(urllib.request.urlopen("https://127.0.0.1:%d/__objects" % self.port, context=ctx))
        return json.load(urllib.request.urlopen("http://127.0.0.1:%d/__objects" % self.port))

    def stop(self):
        self.p.terminate()
        self.p.wait()


def run(args, env_extra=None, drop_creds=False):
    env = dict(os.environ)
    for k in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "S3-compatible object storage_S3_ACCESS_KEY", "S3-compatible object storage_S3_SECRET_KEY"):
        env.pop(k, None)
    if not drop_creds:
        env["AWS_ACCESS_KEY_ID"] = ACCESS
        env["AWS_SECRET_ACCESS_KEY"] = SECRET
    env.update(env_extra or {})
    cmd = [FT, "-m", "m.gguf", "-f", "c.txt", "-c", "32", "-b", "32", "-ub", "32", "-ngl", "0", "-t", "4", "-fa", "off", "--lora-rank", "4", "--epochs", "2", "--val-split", "0.0"] + args
    p = subprocess.run(cmd, cwd=W, env=env, capture_output=True, text=True, timeout=600)
    return p.returncode, p.stdout + p.stderr


def crc(path):
    for line in open(path):
        if line.startswith("adapter crc"):
            return line.split()[-1]


def no_secret(text, what):
    check(SECRET not in text and ACCESS not in text, "%s contains a credential" % what)
    for form in (SECRET.replace("/", "%2F").replace("+", "%2B").replace("=", "%3D"),):
        check(form not in text, "%s contains the percent-encoded secret" % what)


srv = None
try:
    make_tiny_llama.make(os.path.join(W, "m.gguf"))
    make_tiny_llama.make_corpus(os.path.join(W, "c.txt"))
    srv = Server()
    ep = "http://127.0.0.1:%d" % srv.port
    base = ["--backup-endpoint", ep, "--backup-region", "us-east-1", "--backup-part-mb", "5"]

    rc, out = run(["--lora-out", "ref.gguf", "--loss-log", "ref.log"])
    check(rc == 0, "reference failed: " + out[-300:])
    ref_crc = crc(os.path.join(W, "ref.log"))
    ref_steps = [int(l.split()[1]) for l in open(os.path.join(W, "ref.log")) if l.startswith("step ")]
    total = max(ref_steps) if ref_steps else 90
    check(total >= 60, "expected >= 60 reference steps, got %d" % total)

    # 1. backup, async
    rc, out = run(["--lora-out", "a.gguf", "--loss-log", "a.log", "--ckpt-dir", "ck", "--save-every", "30", "--keep-last", "1", "--backup-s3", "s3://bk/run", "--backup-async"] + base)
    check(rc == 0, "backup run failed: rc=%d %s" % (rc, out[-500:]))
    no_secret(out, "the program output")
    objs = srv.objects()
    keys = sorted(k for k in objs if k.startswith("run/"))
    check(any(k.endswith("ckpt-%010d/manifest.json" % 30) for k in keys) and any(k.endswith("ckpt-%010d/manifest.json" % total) for k in keys), "checkpoints at the store: %s" % keys)
    check(crc(os.path.join(W, "a.log")) == ref_crc, "the backup changed the training result")
    # the local copy of the files at the store is byte-identical
    last = sorted(d for d in os.listdir(os.path.join(W, "ck")) if d.startswith("ckpt-"))[-1]
    sp = os.path.join(W, "ck", last, "state-rank0000.sckp")
    import hashlib
    check(objs["run/%s/state-rank0000.sckp" % last]["sha256"] == hashlib.sha256(open(sp, "rb").read()).hexdigest(), "the stored state file differs from the local one")
    for root, _, files in os.walk(os.path.join(W, "ck")):
        for f in files:
            no_secret(open(os.path.join(root, f), "rb").read().decode("latin-1"), "checkpoint file " + f)
    no_secret(open(os.path.join(W, "a.log")).read(), "the loss log")
    # --keep-last 1 pruned local checkpoints while the store keeps them all (no --backup-keep)
    check(len([d for d in os.listdir(os.path.join(W, "ck")) if d.startswith("ckpt-")]) == 1, "keep-last 1 locally")

    # 2. restore from the store into an empty directory and finish: identical to the uninterrupted run
    #    (the newest checkpoint is the final one, so first restore the middle one by name and train on from there)
    rc, out = run(["--lora-out", "r.gguf", "--loss-log", "r.log", "--ckpt-dir", "ck-restored", "--restore-s3", "s3://bk/run/ckpt-%010d" % 30] + base)
    check(rc == 0, "restore run failed: rc=%d %s" % (rc, out[-600:]))
    no_secret(out, "the restore output")
    check(crc(os.path.join(W, "r.log")) == ref_crc, "the run restored from the store did not end at the uninterrupted adapter (crc %s vs %s)" % (crc(os.path.join(W, "r.log")), ref_crc))
    check(open(os.path.join(W, "r.gguf"), "rb").read() == open(os.path.join(W, "ref.gguf"), "rb").read(), "restored run's adapter is not byte-identical")
    # restore with only the prefix: the newest checkpoint
    rc, out = run(["--lora-out", "r2.gguf", "--ckpt-dir", "ck-restored2", "--restore-s3", "s3://bk/run"] + base)
    check(rc == 0 and "restored" in out, "prefix restore: rc=%d %s" % (rc, out[-400:]))
    check(os.path.isdir(os.path.join(W, "ck-restored2", "ckpt-%010d" % total)), "the prefix restore did not pick the newest checkpoint")

    # 3. remote retention
    rc, out = run(["--lora-out", "k.gguf", "--ckpt-dir", "ck3", "--save-every", "20", "--backup-s3", "s3://bk/keep", "--backup-keep", "2"] + base)
    check(rc == 0, "keep run failed " + out[-300:])
    kept = sorted(set(k.split("/")[1] for k in srv.objects() if k.startswith("keep/")))
    check(len(kept) == 2 and kept[-1] == "ckpt-%010d" % total, "remote retention kept %s" % kept)

    # 4. failures never lose the training result
    rc, out = run(["--lora-out", "f1.gguf", "--ckpt-dir", "ck4", "--save-every", "40", "--backup-s3", "s3://bk/dead", "--backup-retries", "2", "--backup-endpoint", "http://127.0.0.1:1", "--backup-part-mb", "5"])
    check(rc == 3 and "backup" in out.lower() and os.path.exists(os.path.join(W, "f1.gguf")), "dead endpoint: rc=%d %s" % (rc, out[-400:]))
    no_secret(out, "the dead-endpoint output")
    rc, out = run(["--lora-out", "f2.gguf", "--ckpt-dir", "ck5", "--save-every", "40", "--backup-s3", "s3://bk/bad", "--backup-retries", "2"] + base, env_extra={"AWS_SECRET_ACCESS_KEY": SECRET + "-wrong"})
    check(rc == 3 and "403" in out, "wrong credentials: rc=%d %s" % (rc, out[-400:]))
    no_secret(out, "the wrong-credentials output")
    check(SECRET + "-wrong" not in out, "the wrong secret was printed")
    rc, out = run(["--lora-out", "f3.gguf", "--ckpt-dir", "ck6", "--save-every", "40", "--backup-s3", "s3://bk/none"] + base, drop_creds=True)
    check(rc == 1 and "AWS_ACCESS_KEY_ID" in out and not os.path.exists(os.path.join(W, "f3.gguf")), "missing credentials must refuse to start: rc=%d %s" % (rc, out[-300:]))
    # a credentials FILE instead of the environment
    cf = os.path.join(W, "creds")
    open(cf, "w").write("[default]\naws_access_key_id = %s\naws_secret_access_key = %s\n" % (ACCESS, SECRET))
    os.chmod(cf, 0o600)
    rc, out = run(["--lora-out", "f4.gguf", "--ckpt-dir", "ck7", "--save-every", "45", "--backup-s3", "s3://bk/file", "--backup-credentials", cf] + base, drop_creds=True)
    check(rc == 0 and any(k.startswith("file/") for k in srv.objects()), "credentials file: rc=%d %s" % (rc, out[-300:]))
    no_secret(out, "the credentials-file output")

    # 5. the same over HTTPS with a locally generated CA (nothing leaves this machine): refused without the CA, works with --backup-ca-file, restores from it
    pki = os.path.join(W, "pki")
    os.makedirs(pki)

    def sh(cmd):
        subprocess.run(cmd, shell=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    have_openssl = subprocess.run("openssl version", shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
    if have_openssl:
        sh("cd %s && openssl req -x509 -newkey rsa:2048 -nodes -keyout ca.key -out ca.pem -days 2 -subj /CN=llama-test-ca -addext basicConstraints=critical,CA:TRUE -addext keyUsage=critical,keyCertSign" % pki)
        open(os.path.join(pki, "srv.ext"), "w").write("subjectAltName=IP:127.0.0.1,DNS:localhost\n")
        sh("cd %s && openssl req -newkey rsa:2048 -nodes -keyout srv.key -out srv.csr -subj /CN=localhost && openssl x509 -req -in srv.csr -CA ca.pem -CAkey ca.key -CAcreateserial -out srv.pem -days 2 -extfile srv.ext" % pki)
        tsrv = Server(tls=(os.path.join(pki, "srv.pem"), os.path.join(pki, "srv.key")))
        try:
            tep = "https://127.0.0.1:%d" % tsrv.port
            tbase = ["--backup-endpoint", tep, "--backup-region", "us-east-1", "--backup-part-mb", "5"]
            rc, out = run(["--lora-out", "t0.gguf", "--ckpt-dir", "tck0", "--save-every", "45", "--backup-s3", "s3://bk/tls0", "--backup-retries", "3"] + tbase)
            check(rc == 3 and "certificate" in out and "--backup-ca-file" in out, "https without the CA must fail the backup with the reason: rc=%d %s" % (rc, out[-500:]))
            check(os.path.exists(os.path.join(W, "t0.gguf")), "a refused TLS backup must not lose the training result")
            no_secret(out, "the TLS-failure output")
            rc, out = run(["--lora-out", "t1.gguf", "--loss-log", "t1.log", "--ckpt-dir", "tck1", "--save-every", "30", "--backup-s3", "s3://bk/tls1", "--backup-ca-file", os.path.join(pki, "ca.pem")] + tbase)
            check(rc == 0, "https backup with the CA failed: rc=%d %s" % (rc, out[-500:]))
            no_secret(out, "the https backup output")
            check(any(k.endswith("ckpt-%010d/manifest.json" % total) for k in tsrv.objects() if k.startswith("tls1/")), "the https backup stored nothing: %s" % [k for k in tsrv.objects()][:6])
            rc, out = run(["--lora-out", "t2.gguf", "--loss-log", "t2.log", "--ckpt-dir", "tck2", "--restore-s3", "s3://bk/tls1/ckpt-%010d" % 30, "--backup-ca-file", os.path.join(pki, "ca.pem")] + tbase)
            check(rc == 0 and crc(os.path.join(W, "t2.log")) == ref_crc, "restore over https did not end at the uninterrupted adapter: rc=%d %s" % (rc, out[-500:]))
            rc, out = run(["--lora-out", "t3.gguf", "--ckpt-dir", "tck3", "--restore-s3", "s3://bk/tls1"] + tbase)
            check(rc != 0 and "certificate" in out, "an https restore without the CA must be refused: rc=%d %s" % (rc, out[-300:]))
            rc, out = run(["--lora-out", "t4.gguf", "--ckpt-dir", "tck4", "--save-every", "45", "--backup-s3", "s3://bk/tls4", "--backup-insecure"] + tbase)
            check(rc == 0 and "verification is OFF" in out, "--backup-insecure: rc=%d %s" % (rc, out[-300:]))
        finally:
            tsrv.stop()
    else:
        print("test-train-s3-cli: openssl not found, the https part is skipped")
finally:
    if srv:
        srv.stop()
    shutil.rmtree(W, ignore_errors=True)

if fails:
    print("test-train-s3-cli: %d failure(s)" % len(fails))
    sys.exit(1)
print("test-train-s3-cli: ok")
