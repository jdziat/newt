#!/usr/bin/env python3
"""Tests for LittleBit QAT on Granite MoE (scripts/littlebit/qat_moe.py + the hooks in qat.py).

Run: python3 scripts/littlebit/test_qat_moe.py          (CPU only, fp32, tiny random GraniteMoeForCausalLM)

1. The student's forward equals the dense model whose attention and expert weights are the reconstruction of the SAME factors
   (the identity the C++ expert op is tested against), with non-trivial mup multipliers. Mutations of the expert dispatch (the
   wrong expert, gate and up swapped) and of the multipliers must break it.
2. Training mechanics: every expert factor tensor receives a gradient (a dead path would pass a loss-only check), the router is
   frozen and unchanged by a step, an expert that no token reached gets exactly zero gradient, the loss goes down.
3. The initialisation reads the dense GGUF and refuses a GGUF whose gate and up halves are swapped relative to the HF model.
4. Export: the written GGUF holds sign(latent) and F16 scales of every expert.
"""
import copy
import os
import sys
import tempfile
import unittest

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import granite_moe as gm  # noqa: E402
import littlebit as lb  # noqa: E402
import qat  # noqa: E402
import qat_moe as qm  # noqa: E402

CFG = dict(vocab_size=96, hidden_size=48, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
           num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=64,
           tie_word_embeddings=True, embedding_multiplier=3.0, residual_multiplier=0.4, logits_scaling=2.5,
           attention_multiplier=0.2, output_router_logits=False,
           initializer_range=0.3)  # large enough that the experts dominate the logits (a weak MoE would hide expert mix-ups)


def tiny_model(seed=0, **over):
    from transformers import GraniteMoeConfig, GraniteMoeForCausalLM

    torch.manual_seed(seed)
    m = GraniteMoeForCausalLM(GraniteMoeConfig(**dict(CFG, **over))).float().eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def write_dense_gguf(model, path, swap_gate_up=False, no_permute=False):
    """The dense GGUF of the model's linears, with the names and the gate/up split of convert_hf_to_gguf.py (GraniteMoeModel)."""
    import gguf

    ffn = model.config.intermediate_size
    w = gguf.GGUFWriter(path, "granitemoe")
    w.add_head_count(model.config.num_attention_heads)       # the real converter writes these; the exporter reads them
    w.add_head_count_kv(model.config.num_key_value_heads)
    for i, layer in enumerate(model.model.layers):
        a = layer.self_attn
        for hf, g in ((a.q_proj, "attn_q"), (a.k_proj, "attn_k"), (a.v_proj, "attn_v"), (a.o_proj, "attn_output")):
            wt = hf.weight.detach().numpy().astype(np.float32)
            if g in ("attn_q", "attn_k") and not no_permute:   # convert_hf_to_gguf.py (LlamaModel.permute, used by Granite)
                wt = qm.llama_permute(wt, model.config.num_attention_heads if g == "attn_q" else model.config.num_key_value_heads)
            w.add_tensor(f"blk.{i}.{g}.weight", wt)
        moe = layer.block_sparse_moe
        inp = moe.input_linear.weight.detach().numpy().astype(np.float32)
        gate, up = inp[:, :ffn], inp[:, ffn:]
        if swap_gate_up:
            gate, up = up, gate
        w.add_tensor(f"blk.{i}.ffn_gate_exps.weight", gate)
        w.add_tensor(f"blk.{i}.ffn_up_exps.weight", up)
        w.add_tensor(f"blk.{i}.ffn_down_exps.weight", moe.output_linear.weight.detach().numpy().astype(np.float32))
        w.add_tensor(f"blk.{i}.ffn_gate_inp.weight", moe.router.layer.weight.detach().numpy().astype(np.float32))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def factor_table(model, bpw=2.0, residual=True, gguf_path=None):
    """Teacher copy turned into a student with LBLinear / LBExpertStack modules. Returns (student, table)."""
    student = copy.deepcopy(model)
    with tempfile.TemporaryDirectory() as d:
        p = gguf_path or os.path.join(d, "dense.gguf")
        if gguf_path is None:
            write_dense_gguf(model, p)
        dense = qm.read_dense(p)
        table = qm.littlebitify_moe(student, dense, bpw, residual=residual, log=lambda *_: None)
    return student, table


def reconstructed_dense_model(model, table):
    """The teacher architecture with every factored weight replaced by the dense reconstruction of the table's factors."""
    ref = copy.deepcopy(model)
    ffn = model.config.intermediate_size
    for i, layer in enumerate(ref.model.layers):
        a = layer.self_attn
        for hf, g in ((a.q_proj, "attn_q"), (a.k_proj, "attn_k"), (a.v_proj, "attn_v"), (a.o_proj, "attn_output")):
            f = table[f"blk.{i}.{g}.weight"].export_factors()
            w = lb.dense_from_factors(f)                                  # GGUF row order for q / k
            nh = qm.qk_heads(model, f"blk.{i}.{g}.weight")
            hf.weight.data = torch.as_tensor(qm.llama_unpermute(w, nh) if nh else w)   # back to the student's (HF) layout
        moe = layer.block_sparse_moe
        parts = {k: gm.dense_from_stack(table[f"blk.{i}.ffn_{k}_exps.weight"].export_factors()) for k in ("gate", "up", "down")}
        moe.input_linear.weight.data = torch.as_tensor(np.concatenate([parts["gate"], parts["up"]], axis=1))
        moe.output_linear.weight.data = torch.as_tensor(parts["down"])
    return ref


IDS = torch.tensor([[3, 17, 5, 62, 9, 41, 8, 77, 23, 1, 90, 12], [60, 2, 33, 33, 7, 19, 45, 28, 14, 66, 5, 31]])


class TestForwardEquivalence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.teacher = tiny_model()
        cls.student, cls.table = factor_table(cls.teacher)
        cls.ref = reconstructed_dense_model(cls.teacher, cls.table)
        with torch.no_grad():
            cls.s = cls.student(input_ids=IDS).logits
            cls.r = cls.ref(input_ids=IDS).logits
            cls.t = cls.teacher(input_ids=IDS).logits

    def _rel(self, a, b):
        return float((a - b).abs().max() / b.abs().max())

    def test_student_equals_dense_reconstruction_of_its_factors(self):
        self.assertLess(self._rel(self.s, self.r), 1e-5)
        self.assertGreater(float(self.r.abs().max()), 0.05)

    def test_it_is_not_the_teacher(self):
        # 2 bpw LittleBit at init is an approximation: the comparison above is not vacuous
        self.assertGreater(self._rel(self.s, self.t), 1e-2)

    def test_every_layer_has_all_three_stacks_and_attention(self):
        n_layers = CFG["num_hidden_layers"]
        self.assertEqual(len(self.table), n_layers * (4 + 3))
        for i in range(n_layers):
            for k in ("gate", "up", "down"):
                st = self.table[f"blk.{i}.ffn_{k}_exps.weight"]
                self.assertIsInstance(st, qm.LBExpertStack)
                self.assertEqual(st.pri_u.shape[0], CFG["num_local_experts"])
                self.assertIn("res", st.prefixes)
        # the HF expert modules are gone from the student: no dense expert weights are held
        moe = self.student.model.layers[0].block_sparse_moe
        self.assertIsInstance(moe.input_linear, qm.LBGateUp)
        self.assertIsInstance(moe.output_linear, qm.LBExpertStack)
        self.assertFalse(any(n.endswith("input_linear.weight") for n, _ in self.student.named_parameters()))

    def test_per_expert_rank_is_the_budget_of_the_expert_shape(self):
        st = self.table["blk.0.ffn_up_exps.weight"]
        self.assertEqual(st.pri_l.shape, (CFG["num_local_experts"], gm.expert_rank(2.0, 32, 48)))
        st = self.table["blk.0.ffn_down_exps.weight"]
        self.assertEqual(st.pri_l.shape, (CFG["num_local_experts"], gm.expert_rank(2.0, 48, 32)))

    def test_mutation_wrong_expert_is_detected(self):
        # every expert holds its neighbour's U: the equivalence must break
        st = self.student.model.layers[0].block_sparse_moe.output_linear
        sd = {k: v.clone() for k, v in st.state_dict().items()}
        with torch.no_grad():
            st.pri_u.copy_(torch.roll(st.pri_u, 1, dims=0))          # expert e now holds expert e-1's U
            self.assertGreater(self._rel(self.student(input_ids=IDS).logits, self.r), 1e-3)
        st.load_state_dict(sd)
        with torch.no_grad():
            self.assertLess(self._rel(self.student(input_ids=IDS).logits, self.r), 1e-5)   # and restored it passes again

    def test_mutation_gate_up_swap_is_detected(self):
        moe = self.student.model.layers[1].block_sparse_moe.input_linear
        g, u = moe.gate, moe.up
        moe.gate, moe.up = u, g
        try:
            with torch.no_grad():
                self.assertGreater(self._rel(self.student(input_ids=IDS).logits, self.r), 1e-3)
        finally:
            moe.gate, moe.up = g, u

    def test_mup_multipliers_are_kept_and_matter(self):
        for k in ("embedding_multiplier", "residual_multiplier", "logits_scaling", "attention_multiplier"):
            self.assertEqual(getattr(self.student.config, k), CFG[k])
        # control: with the multipliers changed in the dense reference the logits move by far more than the tolerance
        other = copy.deepcopy(self.ref)
        other.config.residual_multiplier = 1.0
        for layer in other.model.layers:
            layer.residual_multiplier = 1.0
        with torch.no_grad():
            self.assertGreater(self._rel(other(input_ids=IDS).logits, self.r), 1e-2)


class TestTrainingMechanics(unittest.TestCase):
    def setUp(self):
        self.teacher = tiny_model(1)
        self.student, self.table = factor_table(self.teacher)
        self.params = [p for m in self.table.values() for p in m.parameters()]

    def _step_grads(self, ids=IDS):
        for p in self.params:
            p.grad = None
        out = self.student(input_ids=ids, output_hidden_states=True)
        with torch.no_grad():
            t = self.teacher(input_ids=ids, output_hidden_states=True)
        loss, parts = qat.distill_loss(out.logits, out.hidden_states[1:], t.logits, t.hidden_states[1:])
        loss.backward()
        return loss

    def test_only_factors_are_trainable_and_router_is_frozen(self):
        trainable = {n for n, p in self.student.named_parameters() if p.requires_grad}
        self.assertTrue(trainable)
        self.assertTrue(all(("input_linear" in n or "output_linear" in n or "_proj" in n) for n in trainable), trainable)
        router = self.student.model.layers[0].block_sparse_moe.router.layer.weight
        self.assertFalse(router.requires_grad)

    def test_every_factor_tensor_gets_a_nonzero_gradient(self):
        self._step_grads()
        for name, m in self.table.items():
            for n, p in m.named_parameters():
                self.assertIsNotNone(p.grad, f"{name}.{n}")
                self.assertGreater(float(p.grad.abs().max()), 0.0, f"{name}.{n} has an all-zero gradient")

    def test_router_does_not_move_and_factors_do(self):
        r0 = self.student.model.layers[0].block_sparse_moe.router.layer.weight.clone()
        before = {k: v.clone() for k, v in self.table["blk.0.ffn_up_exps.weight"].state_dict().items()}
        opt = torch.optim.Adam(self.params, lr=1e-2)
        self._step_grads()
        opt.step()
        self.assertTrue(torch.equal(r0, self.student.model.layers[0].block_sparse_moe.router.layer.weight))
        after = self.table["blk.0.ffn_up_exps.weight"].state_dict()
        self.assertTrue(any(not torch.equal(before[k], after[k]) for k in before))

    def test_an_expert_no_token_reached_has_zero_gradient(self):
        # one token: top-2 of 4 experts, the other two get no tokens at all in every layer
        self._step_grads(IDS[:1, :1])
        st = self.table["blk.1.ffn_down_exps.weight"]
        used = (st.pri_u.grad.abs().sum(dim=(1, 2)) > 0)
        self.assertEqual(int(used.sum()), CFG["num_experts_per_tok"])
        for n, p in st.named_parameters():
            idle = ~used
            self.assertEqual(float(p.grad[idle].abs().max()), 0.0, n)

    def test_loss_goes_down(self):
        opt = torch.optim.Adam(self.params, lr=5e-3)
        losses = []
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            loss = self._step_grads()
            losses.append(float(loss))
            opt.step()
        self.assertLess(min(losses[-3:]), 0.85 * losses[0], losses)


class TestInitFromGguf(unittest.TestCase):
    def test_swapped_gate_up_gguf_is_refused(self):
        teacher = tiny_model(2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "swapped.gguf")
            write_dense_gguf(teacher, p, swap_gate_up=True)
            with self.assertRaisesRegex(ValueError, "not match"):
                factor_table(teacher, gguf_path=p)

    def test_unmatched_dense_tensor_is_refused(self):
        teacher = tiny_model(2)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "dense.gguf")
            write_dense_gguf(teacher, p)
            dense = qm.read_dense(p)
            dense["blk.0.ffn_extra_exps.weight"] = dense["blk.0.ffn_up_exps.weight"]
            with self.assertRaisesRegex(ValueError, "not matched"):
                qm.littlebitify_moe(copy.deepcopy(teacher), dense, 2.0, log=lambda *_: None)


class TestQkLayout(unittest.TestCase):
    """convert_hf_to_gguf.py permutes the rows of attn_q / attn_k (Llama-style RoPE layout). The trainer runs inside the HF model, so
    it must train in the HF layout and write the GGUF layout on export. A student built from the permuted tensors as if they were
    HF's is a different model (a real bug: PPL 126 in llama vs 65 in PyTorch)."""

    def test_student_q_and_k_projections_follow_the_teacher(self):
        # right layout: the LittleBit q / k outputs correlate with the teacher's; a scrambled row order is near zero
        teacher = tiny_model(5, initializer_range=0.3)
        student, _ = factor_table(teacher, bpw=8.0)
        x = torch.randn(64, teacher.config.hidden_size, generator=torch.Generator().manual_seed(0))
        a_t, a_s = teacher.model.layers[0].self_attn, student.model.layers[0].self_attn
        with torch.no_grad():
            for t_mod, s_mod in ((a_t.q_proj, a_s.q_proj), (a_t.k_proj, a_s.k_proj), (a_t.v_proj, a_s.v_proj)):
                cos = float(torch.nn.functional.cosine_similarity(s_mod(x).flatten(), t_mod(x).flatten(), dim=0))
                self.assertGreater(cos, 0.6)
                scrambled = torch.nn.functional.cosine_similarity(
                    s_mod(x).flatten(), t_mod(x).roll(3, dims=-1).flatten(), dim=0)
                self.assertLess(float(scrambled), 0.3)   # the comparison can fail

    def test_export_is_in_gguf_layout(self):
        import gguf

        teacher = tiny_model(6, initializer_range=0.3)
        student, table = factor_table(teacher, bpw=8.0)
        with tempfile.TemporaryDirectory() as d:
            ck, dense, out = (os.path.join(d, n) for n in ("f.pt", "dense.gguf", "lb.gguf"))
            qat.save_factors(table, ck, {"bpw": 8.0, "residual": True, "step": 1})
            write_dense_gguf(teacher, dense)
            qat.export(ck, dense, out, log=lambda *_: None)
            t = {x.name: x for x in gguf.GGUFReader(out).tensors}

            def bits(name):
                u = np.asarray(t[name + ".lb.u_sign"].data).view(np.uint8)
                rank = int(t[name + ".lb.l"].shape[0])
                return np.where(np.unpackbits(u, axis=1, bitorder="little")[:, :rank] == 1, 1, -1)

            for g, nh in (("attn_q", teacher.config.num_attention_heads), ("attn_k", teacher.config.num_key_value_heads)):
                name = f"blk.0.{g}.weight"
                hf_u = lb._sign(table[name].pri_u.detach().numpy())            # HF row order (what the student computes with)
                np.testing.assert_array_equal(bits(name), qm.llama_permute(hf_u, nh), err_msg=g)
                self.assertFalse(np.array_equal(bits(name), hf_u), "the permutation must actually move rows")
            np.testing.assert_array_equal(bits("blk.0.attn_v.weight"), lb._sign(table["blk.0.attn_v.weight"].pri_u.detach().numpy()))

    def test_unpermuted_gguf_is_refused(self):
        # a dense GGUF whose q/k are NOT permuted must not be silently accepted for granitemoe
        teacher = tiny_model(7)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "dense.gguf")
            write_dense_gguf(teacher, p, no_permute=True)
            with self.assertRaisesRegex(ValueError, "not match"):
                factor_table(teacher, gguf_path=p)


class TestExport(unittest.TestCase):
    def test_export_writes_sign_of_latent_and_f16_scales(self):
        teacher = tiny_model(3)
        student, table = factor_table(teacher)
        # move the latents so the export is not just the init
        rng = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for m in table.values():
                for p in m.parameters():
                    p.add_(torch.randn(p.shape, generator=rng) * 0.01)
        with tempfile.TemporaryDirectory() as d:
            ck = os.path.join(d, "factors.pt")
            qat.save_factors(table, ck, {"bpw": 2.0, "residual": True, "step": 5})
            dense = os.path.join(d, "dense.gguf")
            write_dense_gguf(teacher, dense)
            out = os.path.join(d, "lb.gguf")
            st = qat.export(ck, dense, out, log=lambda *_: None)
            self.assertEqual(st["n_factored"], len(table))
            import gguf

            t = {x.name: x for x in gguf.GGUFReader(out).tensors}
            name = "blk.1.ffn_gate_exps.weight"
            u = np.asarray(t[name + ".lb.u_sign"].data).view(np.uint8)
            lat = table[name].pri_u.detach().numpy()
            for e in range(CFG["num_local_experts"]):
                bits = np.unpackbits(u[e], axis=1, bitorder="little")[:, :lat.shape[2]]
                np.testing.assert_array_equal(np.where(bits == 1, 1, -1), lb._sign(lat[e]), err_msg=f"expert {e}")
            h = np.asarray(t[name + ".lb.h"].data, dtype=np.float32)
            np.testing.assert_array_equal(h, table[name].pri_h.detach().numpy().astype(np.float16).astype(np.float32))
            # the checkpoint round trip reproduces the same module (state dict keys, 3D tensors)
            meta, table2 = qat.load_factor_table(ck)
            self.assertEqual(meta["step"], 5)
            self.assertIsInstance(table2[name], qm.LBExpertStack)
            torch.testing.assert_close(table2[name].pri_u, table[name].pri_u)


if __name__ == "__main__":
    unittest.main()
