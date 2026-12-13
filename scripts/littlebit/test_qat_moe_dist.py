#!/usr/bin/env python3
"""Data-parallel and sharded LittleBit QAT of a Granite MoE under torchrun (CPU, gloo, fp32, tiny random GraniteMoe).

Run: python3 scripts/littlebit/test_qat_moe_dist.py

Same method as test_qat_dist.py (read its docstring): every multi-process run launches the real CLI through torchrun with the GPUs
hidden and is compared with a plain single-process run on the same global batch (4: world 2 splits 2+2, world 3 splits 1+1+2),
tolerance TOL relative to the largest value of each tensor. What is specific to the MoE:

* the per-rank batches route their tokens to different experts, so the experts' gradients are sums over different token sets and
  an expert that no token of one rank reached has a zero gradient on that rank: the all-reduced gradient must still be the global
  one (world 2 and 3 equal the plain run for the stacked factors AND their Adam moments);
* checkpoints hold the 3D per-expert tensors and resume at another world size;
* FSDP shards the stacked expert factors (each stack is its own unit) and equals DDP.
"""
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_qat_dist as td  # noqa: E402
import test_qat_moe as tm  # noqa: E402

TOL = td.TOL
STEPS = td.STEPS
BATCH = td.BATCH


class MoeFixture(td.Fixture):
    d = None
    hf = None

    @classmethod
    def get(cls):
        if cls.d is None or not os.path.isdir(cls.d):  # a module teardown may have removed it
            cls.d = tempfile.mkdtemp(prefix="qat_moe_dist_")
            m = tm.tiny_model(0, initializer_range=0.2)
            cls.hf = os.path.join(cls.d, "hf")
            m.save_pretrained(cls.hf)
            tm.write_dense_gguf(m, os.path.join(cls.d, "dense.gguf"))
            rng = np.random.default_rng(1)
            motif = rng.integers(0, 96, size=40)
            ids = np.concatenate([np.roll(motif, int(k)) for k in rng.integers(0, 40, size=60)]).astype(np.int32)
            np.save(os.path.join(cls.d, "train.npy"), ids[:2000])
            np.save(os.path.join(cls.d, "val.npy"), ids[2000:2400])
        return cls


class TestMoeDistributed(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fx = MoeFixture.get()
        cls.ref = cls.fx.run("plain")

    def _assert_matches_ref(self, out, what):
        f = td._max_rel(td._flat_factors(self.ref), td._flat_factors(out))
        o = td._max_rel(td._flat_optim(self.ref), td._flat_optim(out))
        print(f"\n{what}: factors max rel diff {f:.2e}, Adam moments {o:.2e}", flush=True)
        self.assertLessEqual(f, TOL, what)
        self.assertLessEqual(o, TOL, what)
        self.assertEqual(td._factors(out)["meta"]["step"], STEPS)

    def test_checkpoint_holds_per_expert_tensors(self):
        sd = td._factors(self.ref)["linears"]["blk.0.ffn_up_exps.weight"]
        self.assertEqual(tuple(sd["pri_u"].shape)[0], tm.CFG["num_local_experts"])
        self.assertEqual(sd["pri_u"].ndim, 3)
        self.assertEqual(sd["pri_l"].ndim, 2)
        self.assertEqual(len([k for k in td._factors(self.ref)["linears"] if "_exps." in k]), 3 * tm.CFG["num_hidden_layers"])

    def test_reference_moved(self):
        init = torch.load(os.path.join(self.ref, "factors_init.pt"), weights_only=True)
        a = {f"{g}/{n}": t for g, sd in init["linears"].items() for n, t in sd.items() if "_exps." in g}
        b = {k: v for k, v in td._flat_factors(self.ref).items() if "_exps." in k}
        self.assertGreater(td._max_rel(a, b), 100 * TOL)   # the expert factors changed: the comparison is not vacuous

    def test_world_2_matches_plain(self):
        self._assert_matches_ref(self.fx.run("w2", 2), "moe world 2")

    def test_world_3_uneven_matches_plain(self):
        self._assert_matches_ref(self.fx.run("w3", 3), "moe world 3")

    def test_resume_from_world_2_into_world_1_and_3(self):
        half = self.fx.run("w2_half", 2, extra=["--stop-at", "3"])
        resume = ["--resume", os.path.join(half, "factors.pt")]
        self._assert_matches_ref(self.fx.run("r1", 0, extra=resume), "moe resume 2 -> 1")
        self._assert_matches_ref(self.fx.run("r3", 3, extra=resume), "moe resume 2 -> 3")
        # negative control: without the Adam state the resumed run must NOT match
        bare = os.path.join(self.fx.d, "w2_half_bare")
        os.makedirs(bare, exist_ok=True)
        shutil.copy(os.path.join(half, "factors.pt"), bare)
        out = self.fx.run("r1_bare", 0, extra=["--resume", os.path.join(bare, "factors.pt")])
        self.assertGreater(td._max_rel(td._flat_factors(self.ref), td._flat_factors(out)), 10 * TOL)

    def test_fsdp_matches_ddp(self):
        ddp = os.path.join(self.fx.d, "w2")
        if not os.path.exists(os.path.join(ddp, "factors.pt")):
            ddp = self.fx.run("w2", 2)
        fsdp = self.fx.run("fsdp2", 2, extra=["--parallel", "fsdp"])
        f = td._max_rel(td._flat_factors(ddp), td._flat_factors(fsdp))
        o = td._max_rel(td._flat_optim(ddp), td._flat_optim(fsdp))
        print(f"\nmoe fsdp vs ddp: factors {f:.2e}, Adam moments {o:.2e}", flush=True)
        self.assertLessEqual(f, TOL)
        self.assertLessEqual(o, TOL)
        self._assert_matches_ref(fsdp, "moe fsdp world 2")

    def test_fsdp_resume_from_ddp_checkpoint(self):
        half = os.path.join(self.fx.d, "w2_half")
        if not os.path.exists(os.path.join(half, "train_state.pt")):
            half = self.fx.run("w2_half", 2, extra=["--stop-at", "3"])
        out = self.fx.run("fsdp3_resume", 3, extra=["--parallel", "fsdp", "--resume", os.path.join(half, "factors.pt")])
        self._assert_matches_ref(out, "moe fsdp world 3 resumed from ddp world 2")

    def test_export_after_distributed_training(self):
        out = self.fx.run("w2_export", 2, extra=["--export-out", os.path.join(self.fx.d, "w2_export.gguf")])
        import gguf

        names = {t.name for t in gguf.GGUFReader(os.path.join(self.fx.d, "w2_export.gguf")).tensors}
        self.assertIn("blk.0.ffn_down_exps.weight.lb_res.u_sign", names)
        self.assertIn("blk.1.attn_q.weight.lb.u_sign", names)
        self.assertTrue(os.path.exists(os.path.join(out, "factors.pt")))


def tearDownModule():
    if MoeFixture.d and not os.environ.get("QAT_DIST_KEEP"):
        shutil.rmtree(MoeFixture.d, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
