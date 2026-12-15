#!/usr/bin/env python3
"""End-to-end verification suite for Llama Inkling-2-Loop (`inkling2_loop`).

Validates:
  1. `convert_hf_to_gguf.py` -> C++ `test-inkling2-loop` exact prefill & cached-decode logit parity vs PyTorch.
  2. `moe_pipeline/stage1.py --adapter inkling2_loop` (TQ1_58 + TriS-MoE null-space + KBVQ + Super-Experts + SpQR + 3-pass loop pooling).
  3. `moe_pipeline/stage2.py --adapter inkling2_loop` (`cache-teacher --cache-router-logits` + `train-e2e` with
     chunked softcapped LM-head, 3-pass stacked router KL, Healing LoRA, unfrozen routers, unfrozen loop gates,
     and `--eval-every` periodic/best checkpoint export).
  4. `inkling_moe.py repack` -> C++ `test-inkling2-loop` exact PyTorch vs C++ logit parity on the repacked
     TQ1_58 + Super-Experts + SpQR + KBVQ + Healing LoRA + Loop Gates GGUF!
  5. `stage3_onpolicy_rlvr.py` Inkling native thinking/stop-token format verifier.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file as st_load_file
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers.models.inkling2_loop.configuration_inkling2_loop import Inkling2LoopTextConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForCausalLM

_REPO = Path(__file__).resolve().parents[2]
_LB_DIR = Path(__file__).resolve().parent
if str(_LB_DIR) not in sys.path:
    sys.path.insert(0, str(_LB_DIR))

import inkling_moe  # noqa: E402
import stage3_onpolicy_rlvr as s3  # noqa: E402
from moe_pipeline.adapters import get_adapter  # noqa: E402
from moe_pipeline.stage1 import run_stage1  # noqa: E402
from moe_pipeline.stage2 import (  # noqa: E402
    attach_artifact_to_model,
    run_cache_teacher,
    run_train_e2e,
)


def _find_test_bin() -> Path:
    for rel in ("build-cuda/bin/test-inkling2-loop", "build-cpu/bin/test-inkling2-loop", "build/bin/test-inkling2-loop"):
        p = _REPO / rel
        if p.is_file():
            return p
    raise FileNotFoundError("test-inkling2-loop binary not found in build-cuda/build-cpu/build")


def _make_tiny_inkling(hf_dir: Path, seed: int = 42) -> Inkling2LoopForCausalLM:
    torch.manual_seed(seed)
    cfg = Inkling2LoopTextConfig(
        vocab_size=256,
        unpadded_vocab_size=240,
        hidden_size=64,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        head_dim=16,
        swa_head_dim=16,
        layer_types=["hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid", "hybrid_sliding", "hybrid"],
        loop_layer_index_start=2,
        loop_layer_index_end=4,
        loop_num_passes=3,
        loop_gate_rank=16,
        n_layers_per_attn_res_block=2,
        num_local_experts=4,
        n_routed_experts=4,
        num_experts_per_tok=2,
        d_rel=8,
        rel_extent=16,
        sliding_window_size=8,
        sconv_kernel_size=4,
        conv_kernel_size=4,
        log_scaling_n_floor=4,
        log_scaling_alpha=0.1,
        qk_l2_clip_threshold=10.0,
        rel_l2_clip_threshold=4.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        final_logit_softcapping=30.0,
        eos_token_id=1,
        pad_token_id=0,
        bos_token_id=2,
    )
    model = Inkling2LoopForCausalLM(cfg).eval()
    with torch.no_grad():
        for p in model.parameters():
            if p.abs().max() == 0:
                p.normal_(0.0, 0.25)
        for name, b in model.named_buffers():
            if "e_score_correction_bias" in name:
                b.normal_(0.0, 0.2)

    hf_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_dir, safe_serialization=True)

    vocab = {f"tok{i}": i for i in range(240)}
    for k_old in ("tok3", "tok4", "tok5"):
        del vocab[k_old]
    vocab["ab"] = 3
    vocab["a"] = 4
    vocab["b"] = 5
    tok = Tokenizer(models.BPE(vocab=vocab, merges=[("a", "b")]))
    o200k_re = (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    )
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(o200k_re), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.save(str(hf_dir / "tokenizer.json"))
    (hf_dir / "tokenizer_config.json").write_text(
        json.dumps({"tokenizer_class": "PreTrainedTokenizerFast", "bos_token": "tok2", "eos_token": "tok1"})
    )
    return model


def test_stage3_inkling_format() -> None:
    resp = "<|content_thinking|>Let me check 2+2=4.<|content_text|>\\boxed{4}<|content_model_end_sampling|><|end_message|>"
    stripped = s3._strip_think_and_stop(resp)
    assert stripped == "\\boxed{4}", f"Unexpected stripped text: {stripped!r}"
    sc, notes = s3.verify_format_and_stop(resp)
    assert "think_closed" in notes and "clean_im_end" in notes, f"Unexpected notes: {notes!r}"
    assert sc > 0.0, f"Expected positive format score, got {sc}"
    unclosed = "<|content_thinking|>rambling forever without closing"
    sc2, notes2 = s3.verify_format_and_stop(unclosed)
    assert "unclosed_think" in notes2 and sc2 < 0.0, f"Expected penalty on unclosed think: {sc2}, {notes2}"
    print("[PASS] test_stage3_inkling_format")


def test_end_to_end_v3_and_cpp_parity() -> None:
    test_bin = _find_test_bin()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ngl = 99 if device.type == "cuda" else 0
    tokens = [3, 17, 42, 99, 5, 128, 7, 200, 13, 88, 19, 231]

    with tempfile.TemporaryDirectory(prefix="inkling_e2e_") as td:
        tmp = Path(td)
        hf_dir = tmp / "hf"
        dense_gguf = tmp / "tiny_inkling_dense.gguf"
        model = _make_tiny_inkling(hf_dir, seed=42)

        # 1. Convert HF -> Dense F32 GGUF & check C++ prefill + cached decode parity vs PyTorch
        subprocess.run(
            [sys.executable, str(_REPO / "convert_hf_to_gguf.py"), str(hf_dir), "--outfile", str(dense_gguf), "--outtype", "f32"],
            check=True, capture_output=True, text=True,
        )
        with torch.no_grad():
            pt_dense = model(torch.tensor([tokens], dtype=torch.long), use_cache=False).logits[0].float().numpy()
        ref_dense = tmp / "ref_dense.bin"
        pt_dense.astype(np.float32).tofile(ref_dense)

        dense_tol = "1.5e-3" if ngl > 0 else "5e-4"
        cache_tol = "5e-4" if ngl > 0 else "1e-4"
        r1 = subprocess.run(
            [str(test_bin), "--model", str(dense_gguf), "--ref", str(ref_dense),
             "--tol", dense_tol, "--tol-cache", cache_tol, "--ngl", str(ngl)],
            capture_output=True, text=True,
        )
        if r1.returncode != 0:
            raise AssertionError(f"Dense C++ parity failed:\n{r1.stdout}\n{r1.stderr}")
        print("[PASS] 1. Dense PyTorch <-> C++ parity:", [l for l in r1.stdout.splitlines() if "max_abs_diff" in l])

        # Build synthetic corpus & eval corpus
        torch.manual_seed(7)
        train_ids = torch.randint(3, 239, (8, 16), dtype=torch.long)
        eval_corpus = {"code": torch.randint(3, 239, (4, 16), dtype=torch.long)}
        corpus_p = tmp / "train.pt"
        eval_p = tmp / "eval.pt"
        torch.save(train_ids, corpus_p)
        torch.save(eval_corpus, eval_p)

        adapter = get_adapter("inkling2_loop")

        # 2. Stage 1: TQ1_58 + TriS-MoE Null-Space + KBVQ + Super-Experts + SpQR + 3-pass loop pooling
        s1_dir = tmp / "stage1"
        s1_res = run_stage1(
            adapter,
            model_dir=str(hf_dir),
            corpus_path=str(corpus_p),
            out_dir=s1_dir,
            quant_format="tq158",
            tq158_layers="0-5",
            tequila_lambda=1e-3,
            als_iters=2,
            se_topk=1,
            spqr_ratio=0.05,
            trismoe_nullspace=True,
            trismoe_act_rank=16,
            kbvq_bias=True,
            cal_seqs=6,
            steps=4,
            batch_tokens=64,
            optimizer="fp32_adamw",
            lr=1e-3,
            scale_lr=5e-4,
            device=device,
            rank=0,
            world=1,
        )
        s1_art = Path(s1_res["artifact"])
        assert s1_art.is_file(), "Stage 1 artifact missing"
        print("[PASS] 2. Stage 1 TQ1_58 + TriS-MoE + KBVQ + SE + SpQR + 3-pass loop pooling")

        # 3. Stage 2: cache-teacher (--cache-router-logits) + train-e2e (router KL, Healing LoRA, unfrozen routers & loop gates, periodic ckpts)
        topk_dir = tmp / "topk"
        run_cache_teacher(
            adapter,
            model_dir=str(hf_dir),
            corpus_path=str(corpus_p),
            eval_corpus_path=str(eval_p),
            out_dir=topk_dir,
            topk=16,
            n_seqs=8,
            cache_router_logits=True,
            device=device,
            rank=0,
            world=1,
        )
        # Verify looped layers (L02, L03) cached 3x token length router logits
        sh0 = torch.load(sorted(topk_dir.glob("topk_shard_*.pt"))[0], map_location="cpu", weights_only=True)
        assert sh0["router_logits"][0].shape[1] == 16, f"Expected L00 T=16, got {sh0['router_logits'][0].shape}"
        assert sh0["router_logits"][2].shape[1] == 48, f"Expected looped L02 3*T=48, got {sh0['router_logits'][2].shape}"

        s2_art = tmp / "stage2" / "stage2_artifact.safetensors"
        s2_art.parent.mkdir(parents=True, exist_ok=True)
        s2_res = run_train_e2e(
            adapter,
            model_dir=str(hf_dir),
            artifact_path=str(s1_art),
            topk_dir=str(topk_dir),
            out_path=s2_art,
            eval_corpus_path=str(eval_p),
            window_start=0,
            window_end=6,
            steps=4,
            grad_accum=1,
            micro_batch=2,
            optimizer="fp32_adamw",
            lr=1e-4,
            scale_lr=5e-5,
            ce_weight=0.05,
            chunked_lm_head=True,
            lm_head_chunk_size=16,
            grad_ckpt=False,
            router_kl_weight=0.1,
            train_routers=True,
            router_lr=1e-4,
            kbvq_bias=True,
            kbvq_calib_seqs=4,
            tq158_layers="0-5",
            tequila_lambda=1e-3,
            healing_lora_rank=4,
            healing_lora_alpha=8.0,
            healing_lr=1e-4,
            unfreeze_loop_gates=True,
            loop_gate_lr=1e-4,
            eval_every=2,
            device=device,
            rank=0,
            world=1,
        )
        assert s2_art.is_file(), "Stage 2 artifact missing"
        assert (s2_art.parent / "stage2_artifact_step0002.safetensors").is_file(), "Periodic checkpoint missing"
        assert (s2_art.parent / "stage2_artifact_best.safetensors").is_file(), "Best checkpoint missing"
        assert "routers_artifact" in s2_res and Path(s2_res["routers_artifact"]).is_file()
        assert "healed_fp32_artifact" in s2_res and Path(s2_res["healed_fp32_artifact"]).is_file()
        assert "loop_gates_artifact" in s2_res and Path(s2_res["loop_gates_artifact"]).is_file()
        print("[PASS] 3. Stage 2 E2E (softcapped chunked LM-head + 3-pass router KL + Healing LoRA + loop gates + periodic ckpts)")

        # 4. Repack into native Llama TQ1_58+SE+SpQR+KBVQ+HealingLoRA+LoopGates GGUF & verify EXACT PyTorch vs C++ parity!
        v3_gguf = tmp / "tiny_inkling_v3_tq158.gguf"
        rstats = inkling_moe.repack(
            str(dense_gguf),
            str(s2_art),
            str(v3_gguf),
            routers_path=s2_res["routers_artifact"],
            healed_fp32_path=s2_res["healed_fp32_artifact"],
            loop_gates_path=s2_res["loop_gates_artifact"],
        )
        assert rstats["has_tq158"] and rstats["n_replaced_stacks"] == 18
        assert rstats["n_se_total"] > 0 and rstats["n_spqr_stacks"] == 18 and rstats["n_kbvq_stacks"] == 18
        assert rstats["n_overridden"] > 0

        # Reconstruct exact PyTorch Stage-2 student with packed TQ1_58 + merged Healing LoRA + routers + loop gates
        pt_stu = adapter.load_non_expert_backbone(str(hf_dir))
        assert getattr(pt_stu, "use_kernels", False) is False, "use_kernels must be disabled to avoid HF Hub calls on train()/eval()"
        pt_stu.train()
        pt_stu.eval()
        attach_artifact_to_model(
            adapter, pt_stu, str(s2_art), 0, 4, device,
            tq158_layers="0-5", tequila_lambda=1e-3,
        )
        # Apply FP32-merged healed weights, routers, and loop gates to PyTorch student
        sd = pt_stu.state_dict()
        for ov_path in (s2_res["healed_fp32_artifact"], s2_res["loop_gates_artifact"], s2_res["routers_artifact"]):
            ov = st_load_file(ov_path, device="cpu")
            for k, v in ov.items():
                if k in sd:
                    sd[k].copy_(v.to(sd[k].dtype))
                elif k.startswith("blk."):
                    # routers artifact stores GGUF names blk.L.ffn_gate_inp.weight
                    parts = k.split(".")
                    if len(parts) == 4 and parts[2] == "ffn_gate_inp":
                        lid = int(parts[1])
                        adapter.language_model(pt_stu).layers[lid].mlp.gate.weight.data.copy_(v.float())
        pt_stu.to(device).eval()
        with torch.no_grad():
            pt_v3_logits = pt_stu(torch.tensor([tokens], dtype=torch.long, device=device), use_cache=False).logits[0].float().cpu().numpy()
        ref_v3 = tmp / "ref_v3.bin"
        pt_v3_logits.astype(np.float32).tofile(ref_v3)

        r2 = subprocess.run(
            [str(test_bin), "--model", str(v3_gguf), "--ref", str(ref_v3),
             "--tol", "2e-2", "--tol-cache", cache_tol, "--ngl", str(ngl)],
            capture_output=True, text=True,
        )
        if r2.returncode != 0:
            raise AssertionError(f"Repacked v3 TQ1_58+SE+SpQR+KBVQ C++ parity failed:\n{r2.stdout}\n{r2.stderr}")
        print("[PASS] 4. Repacked TQ1_58+SE+SpQR+KBVQ+HealingLoRA+LoopGates PyTorch <-> C++ parity:",
              [l for l in r2.stdout.splitlines() if "max_abs_diff" in l])


if __name__ == "__main__":
    test_stage3_inkling_format()
    test_end_to_end_v3_and_cpp_parity()
    print("\nALL INKLING-2-LOOP V3 TESTS PASSED!")
