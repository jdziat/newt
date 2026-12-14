"""Unit tests for the multi-domain corpus builder and execution-based coding/tool-call eval harness."""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build_corpus as bc  # noqa: E402
import eval_coding_suite as ecs  # noqa: E402
import eval_suite as es  # noqa: E402


class TestBuildCorpus(unittest.TestCase):
    def test_disjoint_eval_and_dual_pt_npy_output(self):
        # Provide synthetic domain streams with intentional duplicates to verify blake2b dedup & strict disjointness
        def make_stream(tag: str, n: int):
            for i in range(n):
                txt = f"{tag} document number {i} " + (" ".join(f"{tag}_{i}_{j}" for j in range(40)))
                yield txt
                if i % 3 == 0:
                    yield txt  # duplicate must be filtered

        sources = {
            "prose": make_stream("prose", 40),
            "code": make_stream("code", 40),
        }
        # Simple deterministic char-ord tokenizer (values in 1..200)
        tok_fn = lambda s: [((ord(c) % 199) + 1) for c in s[:120]]

        with tempfile.TemporaryDirectory() as td:
            meta = bc.build_corpus(
                sources, tok_fn, eos_id=0,
                mix={"prose": 0.5, "code": 0.5},
                total_tokens=640, eval_tokens=128, seq=64, seed=7, out_dir=td,
                log=lambda *a, **kw: None,
            )
            out = Path(td)
            train_pt = torch.load(out / "train.pt", weights_only=True)
            eval_pt = torch.load(out / "eval_by_domain.pt", weights_only=True)
            train_npy = np.load(out / "train_ids.npy")
            val_npy = np.load(out / "val_ids.npy")

            self.assertEqual(tuple(train_pt.shape), (10, 64))
            self.assertEqual(set(eval_pt.keys()), {"prose", "code"})
            self.assertEqual(train_npy.size, train_pt.numel())
            self.assertEqual(val_npy.size, sum(t.numel() for t in eval_pt.values()))
            self.assertEqual(meta["total_train_tokens"], 640)

            # Verify no eval block matches any train block
            train_set = {tuple(row.tolist()) for row in train_pt}
            for dom, t in eval_pt.items():
                for row in t:
                    self.assertNotIn(tuple(row.tolist()), train_set, f"{dom} eval block leaked into train!")

    def test_extract_text_handles_chat_messages(self):
        obj = {"messages": [
            {"role": "user", "content": "Write a clean Python function to parse CSV rows safely with quoted fields." * 2},
            {"role": "assistant", "content": "Here is the implementation using csv.reader." * 3},
        ]}
        txt = bc.extract_text(obj)
        self.assertIn("<|user|>", txt)
        self.assertIn("<|assistant|>", txt)


class TestEvalCodingSuite(unittest.TestCase):
    def test_extract_code_and_run_harness(self):
        reply = "<think>Plan carefully.</think>\n```python\ndef add(a, b):\n    return a + b\n```"
        code = ecs.extract_python_code(reply)
        self.assertNotIn("<think>", code)
        ok, out = ecs.run_code_with_tests(code, "assert add(2, 3) == 5\nprint('ALL_TESTS_PASSED')")
        self.assertTrue(ok, out)
        ok_bad, _ = ecs.run_code_with_tests("def add(a, b): return a - b", "assert add(2, 3) == 5\nprint('ALL_TESTS_PASSED')")
        self.assertFalse(ok_bad)

    def test_validate_tool_json(self):
        good = '<think>calling tool</think>\n{"name": "search_files", "arguments": {"pattern": "*.py", "path": "scripts", "max_results": 25}}'
        ok, _ = ecs.validate_tool_json(good)
        self.assertTrue(ok)
        ok2, _ = ecs.validate_tool_json('{"name": "wrong_tool", "arguments": {}}')
        self.assertFalse(ok2)


class TestEvalSuiteGates(unittest.TestCase):
    def test_parse_perplexity_and_bench_json(self):
        ppl = es.parse_perplexity_output("loading...\nFinal estimate: PPL = 4.1926 +/- 0.0312\n")
        self.assertAlmostEqual(ppl, 4.1926, places=4)
        bench_out = (
            'ggml_cuda_init: found 1 CUDA devices\n'
            '[{"n_prompt": 512, "n_gen": 0, "avg_ts": 1420.5},'
            ' {"n_prompt": 2048, "n_gen": 0, "avg_ts": 1280.1},'
            ' {"n_prompt": 0, "n_gen": 128, "avg_ts": 84.3}]\n'
        )
        parsed = es.parse_bench_json(bench_out)
        self.assertAlmostEqual(parsed["pp512"], 1420.5)
        self.assertAlmostEqual(parsed["pp2048"], 1280.1)
        self.assertAlmostEqual(parsed["tg128"], 84.3)

    def test_evaluate_gates_verdict(self):
        ok = es.evaluate_gates(
            parity={"passed": True, "mxint_delta": 0.0002},
            speed={"passed": True},
            capability={"passed": True, "pass1": 5},
        )
        self.assertTrue(ok["passed"])
        fail = es.evaluate_gates(
            parity={"passed": False, "mxint_delta": 0.05},
            speed={"passed": True},
        )
        self.assertFalse(fail["passed"])


if __name__ == "__main__":
    unittest.main()
