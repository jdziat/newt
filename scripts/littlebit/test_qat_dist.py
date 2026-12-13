#!/usr/bin/env python3
"""Tests for data-parallel and sharded LittleBit QAT (scripts/littlebit/qat.py + qat_dist.py).

Run: python3 scripts/littlebit/test_qat_dist.py

Every multi-process test launches the real CLI through torchrun (CPU only, gloo, GPUs hidden) on a
tiny random Qwen3 model and compares the trained factors with a plain single-process run that uses
the same global batch. The tiny model runs in fp32 so that the only differences are the order of
floating-point sums (all-reduce, batch split); the tolerance is TOL (relative to the largest value
of each tensor). Global batch 4: world size 2 splits it 2+2, world size 3 splits it 1+1+2, so the
uneven-split weighting is exercised.

1. Sharding: rank slices are disjoint and cover the global batch; the epoch order reproduces the
   original single-process loop; the rows each rank actually trained on (trace hook) are disjoint.
2. torchrun with 1, 2 and 3 processes gives the same factors, Adam moments, losses and validation
   perplexity as the plain run, and only rank 0 writes the log.
3. Resume: stop a world-size-2 run at step 3, resume at world size 1 and 3 to step 6; both equal
   the uninterrupted run. Negative control: resuming without the Adam state does NOT match.
4. FSDP (world size 2) equals DDP.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qat_dist as qd  # noqa: E402

TOL = 1e-4  # max |a - b| / max |a| per tensor, fp32, 6 Adam steps (measured spread: see the report)
STEPS = 6
BATCH = 4


def _env():
    env = dict(os.environ)
    # CPU only: never touch a GPU from the test (it may be serving production traffic)
    env.update(CUDA_VISIBLE_DEVICES="-1", HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1",
               OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false", PYTHONWARNINGS="ignore")
    return env


def _make_fixture(d):
    """Tiny random Qwen3 (HF directory), the dense GGUF of its linears, and token id files."""
    import gguf
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=96, hidden_size=48, intermediate_size=80, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=12, tie_word_embeddings=True,
                      max_position_embeddings=64)
    m = Qwen3ForCausalLM(cfg)
    hf = os.path.join(d, "hf")
    m.save_pretrained(hf)
    names = {"self_attn.q_proj": "attn_q", "self_attn.k_proj": "attn_k", "self_attn.v_proj": "attn_v",
             "self_attn.o_proj": "attn_output", "mlp.gate_proj": "ffn_gate", "mlp.up_proj": "ffn_up",
             "mlp.down_proj": "ffn_down"}
    w = gguf.GGUFWriter(os.path.join(d, "dense.gguf"), "qwen3")
    for i, layer in enumerate(m.model.layers):
        for hf_name, g in names.items():
            w.add_tensor(f"blk.{i}.{g}.weight", layer.get_submodule(hf_name).weight.detach().numpy().astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    rng = np.random.default_rng(1)
    # a learnable stream (repeating motifs) so the loss moves
    motif = rng.integers(0, 96, size=40)
    ids = np.concatenate([np.roll(motif, int(k)) for k in rng.integers(0, 40, size=60)]).astype(np.int32)
    np.save(os.path.join(d, "train.npy"), ids[:2000])
    np.save(os.path.join(d, "val.npy"), ids[2000:2400])
    return hf


class Fixture:
    d = None

    @classmethod
    def get(cls):
        if cls.d is None or not os.path.isdir(cls.d):  # a module teardown may have removed it
            cls.d = tempfile.mkdtemp(prefix="qat_dist_")
            cls.hf = _make_fixture(cls.d)
        return cls

    @classmethod
    def run(cls, name, nproc=0, extra=(), steps=STEPS, check=True):
        """nproc 0 = plain python, else torchrun with nproc processes. Returns the out directory."""
        out = os.path.join(cls.d, name)
        cmd = [os.path.join(HERE, "qat.py"), "train", "--hf", cls.hf, "--dense-gguf", os.path.join(cls.d, "dense.gguf"),
               "--text", os.path.join(cls.d, "train.npy"), "--val-text", os.path.join(cls.d, "val.npy"),
               "--val-seqs", "6", "--out", out, "--bpw", "2.5", "--seq", "16", "--batch", str(BATCH),
               "--steps", str(steps), "--lr", "3e-3", "--dtype", "fp32", "--device", "cpu", "--log-every", "1",
               "--eval-every", "3", "--save-every", "3", "--seed", "7", *extra]
        if nproc:
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(nproc)] + cmd
        else:
            cmd = [sys.executable] + cmd
        r = subprocess.run(cmd, env=_env(), capture_output=True, text=True, timeout=600)
        if check and r.returncode != 0:
            raise RuntimeError(f"{name} failed:\n{r.stdout[-3000:]}\n{r.stderr[-6000:]}")
        return out


def _factors(out):
    return torch.load(os.path.join(out, "factors.pt"), map_location="cpu", weights_only=True)


def _state(out):
    return torch.load(os.path.join(out, "train_state.pt"), map_location="cpu", weights_only=True)


def _log(out):
    with open(os.path.join(out, "log.jsonl")) as fh:
        return [json.loads(x) for x in fh]


def _max_rel(a, b):
    """Largest per-tensor max|a-b|/max|a| over two flat {key: tensor} dicts with the same keys."""
    assert set(a) == set(b), (sorted(set(a) ^ set(b)))[:5]
    worst = 0.0
    for k in a:
        x, y = a[k].double(), b[k].double()
        assert x.shape == y.shape, k
        worst = max(worst, float((x - y).abs().max()) / max(float(x.abs().max()), 1e-30))
    return worst


def _flat_factors(out):
    ck = _factors(out)
    return {f"{g}/{n}": t for g, sd in ck["linears"].items() for n, t in sd.items()}


def _flat_optim(out):
    return {k: v for k, v in _state(out)["optim"].items() if not k.endswith("/step")}


class TestSharding(unittest.TestCase):
    def test_rank_slices_are_disjoint_and_cover_the_batch(self):
        for batch in range(1, 13):
            for world in range(1, batch + 1):
                seen = []
                for r in range(world):
                    lo, hi = qd.rank_slice(batch, world, r)
                    self.assertGreaterEqual(hi - lo, batch // world)
                    seen.extend(range(lo, hi))
                self.assertEqual(seen, list(range(batch)), (batch, world))
        with self.assertRaises(ValueError):
            qd.rank_slice(2, 3, 0)

    def test_order_reproduces_the_single_process_loop(self):
        # the loop qat.py used before distributed support: one rng, a new permutation at every wrap
        n, bsz, seed = 7, 3, 11
        rng = np.random.default_rng(seed)
        order, pos, old = rng.permutation(n), 0, []
        for _ in range(9):
            rows = []
            for _ in range(bsz):
                if pos >= n:
                    order, pos = rng.permutation(n), 0
                rows.append(int(order[pos]))
                pos += 1
            old.append(rows)
        so = qd.SeqOrder(seed, n)
        self.assertEqual([so.global_rows(s, bsz) for s in range(9)], old)
        # a fresh object (a resumed run) starting at step 5 sees the same rows, also past a wrap
        self.assertEqual([qd.SeqOrder(seed, n).global_rows(s, bsz) for s in range(5, 9)], old[5:])


class TestDistributed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = Fixture.get()
        cls.ref = cls.fx.run("plain")

    def _assert_matches_ref(self, out, what):
        f = _max_rel(_flat_factors(self.ref), _flat_factors(out))
        o = _max_rel(_flat_optim(self.ref), _flat_optim(out))
        print(f"\n{what}: factors max rel diff {f:.2e}, Adam moments {o:.2e}", flush=True)
        self.assertLessEqual(f, TOL, what)
        self.assertLessEqual(o, TOL, what)
        self.assertEqual(_factors(out)["meta"]["step"], STEPS)
        return f

    def test_reference_moved(self):
        # the comparison is meaningless if training did not change the factors
        init = torch.load(os.path.join(self.ref, "factors_init.pt"), weights_only=True)
        a = {f"{g}/{n}": t for g, sd in init["linears"].items() for n, t in sd.items()}
        self.assertGreater(_max_rel(a, _flat_factors(self.ref)), 100 * TOL)

    def test_torchrun_one_process_matches_plain(self):
        self._assert_matches_ref(self.fx.run("tr1", 1), "torchrun nproc 1")

    def test_world_2_matches_plain(self):
        self._assert_matches_ref(self.fx.run("w2", 2), "world 2")

    def test_world_3_uneven_matches_plain_and_logs_once(self):
        trace = os.path.join(self.fx.d, "trace3")
        out = self.fx.run("w3", 3, extra=["--trace-rows", trace])
        self._assert_matches_ref(out, "world 3")
        # only rank 0 logs: same records as the plain run, losses and val ppl equal within TOL
        a, b = _log(self.ref), _log(out)
        self.assertEqual([sorted(x.keys() - {"t", "tok_s"}) for x in a], [sorted(x.keys() - {"t", "tok_s"}) for x in b])
        for x, y in zip(a, b):
            for k in ("loss", "kl", "mse", "val_ppl"):
                if k in x:
                    self.assertLessEqual(abs(x[k] - y[k]), TOL * abs(x[k]), (k, x, y))
        # the rows every rank trained on: disjoint, and together the global batch of that step
        per_step = {}
        for r in range(3):
            with open(f"{trace}.rank{r}") as fh:
                for line in fh:
                    e = json.loads(line)
                    per_step.setdefault(e["step"], []).append(e["rows"])
        order = qd.SeqOrder(7, 2000 // 16)
        self.assertEqual(sorted(per_step), list(range(STEPS)))
        for s, parts in per_step.items():
            flat = [x for p in parts for x in p]
            self.assertEqual(len(flat), len(set(flat)), f"step {s}: ranks share rows {parts}")
            self.assertEqual(sorted(flat), sorted(order.global_rows(s, BATCH)), s)
            self.assertEqual(sorted(len(p) for p in parts), [1, 1, 2])

    def test_resume_from_world_2_into_world_1_and_3(self):
        half = self.fx.run("w2_half", 2, extra=["--stop-at", "3"])
        self.assertEqual(_factors(half)["meta"]["step"], 3)
        resume = ["--resume", os.path.join(half, "factors.pt")]
        self._assert_matches_ref(self.fx.run("r1", 0, extra=resume), "resume 2 -> 1")
        self._assert_matches_ref(self.fx.run("r3", 3, extra=resume), "resume 2 -> 3")
        # negative control: without the Adam state the resumed run must NOT match (the check can fail)
        bare = os.path.join(self.fx.d, "w2_half_bare")
        os.makedirs(bare, exist_ok=True)
        shutil.copy(os.path.join(half, "factors.pt"), bare)
        out = self.fx.run("r1_bare", 0, extra=["--resume", os.path.join(bare, "factors.pt")])
        self.assertGreater(_max_rel(_flat_factors(self.ref), _flat_factors(out)), 10 * TOL)

    def test_fsdp_matches_ddp(self):
        ddp = os.path.join(self.fx.d, "w2")
        if not os.path.exists(os.path.join(ddp, "factors.pt")):
            ddp = self.fx.run("w2", 2)
        fsdp = self.fx.run("fsdp2", 2, extra=["--parallel", "fsdp"])
        f = _max_rel(_flat_factors(ddp), _flat_factors(fsdp))
        o = _max_rel(_flat_optim(ddp), _flat_optim(fsdp))
        print(f"\nfsdp vs ddp: factors {f:.2e}, Adam moments {o:.2e}", flush=True)
        self.assertLessEqual(f, TOL)
        self.assertLessEqual(o, TOL)
        self._assert_matches_ref(fsdp, "fsdp world 2")

    def test_fsdp_resume_from_ddp_checkpoint_and_teacher_offload(self):
        # a world-2 DDP checkpoint continues under FSDP at world 3, with the teacher offloaded to
        # the host (FSDP CPU offload), and still equals the uninterrupted run
        half = os.path.join(self.fx.d, "w2_half")
        if not os.path.exists(os.path.join(half, "train_state.pt")):
            half = self.fx.run("w2_half", 2, extra=["--stop-at", "3"])
        out = self.fx.run("fsdp3_resume", 3, extra=["--parallel", "fsdp", "--teacher-offload",
                                                    "--resume", os.path.join(half, "factors.pt")])
        self._assert_matches_ref(out, "fsdp world 3 resumed from ddp world 2, teacher offloaded")

    def test_ddp_teacher_streaming_matches_plain(self):
        # replicated teacher kept in host memory and streamed layer by layer (no GPU here: the hooks
        # still run, the device is the CPU)
        self._assert_matches_ref(self.fx.run("w2_off", 2, extra=["--teacher-offload"]), "ddp teacher-offload")


class TestRankAgreement(unittest.TestCase):
    def test_data_mismatch_between_ranks_is_refused(self):
        prog = (
            "import os, sys; sys.path.insert(0, %r)\n"
            "import qat_dist as qd\n"
            "ctx = qd.Ctx('cpu')\n"
            "qd.check_same_on_all_ranks(ctx, [1.0, 2.0 + (ctx.rank == 1)], 'token data')\n"
            "print('NOT REFUSED')\n" % HERE)
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "agree.py")
            with open(path, "w") as fh:
                fh.write(prog)
            r = subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2", path],
                               env=_env(), capture_output=True, text=True, timeout=120)
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("NOT REFUSED", r.stdout)
        self.assertIn("token data differs between ranks", r.stderr)


def tearDownModule():
    if Fixture.d and not os.environ.get("QAT_DIST_KEEP"):
        shutil.rmtree(Fixture.d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
