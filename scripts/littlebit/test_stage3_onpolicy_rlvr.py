"""Pytest suite for Stage-3 On-Policy Distillation (GKD/OPD), RLVR (GRPO/Dr.GRPO/DAPO),
Assistant-Masked ChatML SFT, Schulman K3 KL, Healing LoRA, and Safe Python Execution Sandbox.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from stage3_onpolicy_rlvr import (
    FormatConfig,
    HealingLoRALinear,
    LlamaServerClient,
    SilverBulletLocalization,
    Stage3Config,
    Stage3OnPolicyTrainer,
    assistant_masked_sft_loss,
    attach_healing_lora,
    build_arg_parser,
    build_assistant_mask,
    collect_router_parameters,
    combine_teacher_logprobs,
    compute_group_advantages,
    compute_eopd_fkl_alpha,
    compute_opd_loss,
    compute_opd_token_advantages,
    compute_opdvr_reward_gates,
    config_from_args,
    detect_model_arch,
    disable_healing_lora,
    dq_opd_margin_gate,
    export_stage3_artifacts,
    load_healed_fp32_weights,
    load_init_routers,
    localize_divergence_steps,
    merge_healing_lora,
    opd_divergence_loss,
    opdvr_reward_gated_rkl_loss,
    rlvr_policy_loss,
    sample_student_rollouts,
    schulman_k3_kl,
    stage3_train_step,
    verify_format_and_stop,
    verify_json_tool_call,
    verify_math_answer,
    verify_python_code,
    verify_rollout,
)


class _TinyCausalLM(nn.Module):
    """Minimal autoregressive synthetic LM for fast, deterministic unit & integration tests."""

    def __init__(self, vocab_size: int = 16, d_model: int = 16, max_pos: int = 32):
        super().__init__()
        self.vocab_size = vocab_size
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_pos, d_model)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        h = F.silu(self.proj(self.tok_emb(input_ids) + self.pos_emb(pos)))
        return self.lm_head(h)


# ---------------------------------------------------------------------------
# (a) Assistant-only ChatML masking: zero prompt grads & stop-token boost
# ---------------------------------------------------------------------------

def test_assistant_mask_zeroes_prompt_grads_and_boosts_stop_tokens():
    PAD, IM_START, USER, ASST, NL, IM_END, THINK_END = 0, 1, 2, 3, 4, 5, 6
    seq = [
        IM_START, USER, NL, 7, 8, IM_END,
        IM_START, ASST, NL, 9, THINK_END, 10, 11, IM_END,
        IM_START, USER, NL, 12, IM_END,
        IM_START, ASST, NL, 13, 14, IM_END, PAD,
    ]
    mask_1 = build_assistant_mask(
        seq, [IM_START, ASST, NL], IM_END,
        think_end_id=THINK_END, stop_token_boost=1.0, pad_id=PAD,
    )
    mask_3 = build_assistant_mask(
        seq, [IM_START, ASST, NL], IM_END,
        think_end_id=THINK_END, stop_token_boost=3.0, pad_id=PAD,
    )

    for idx in (0, 1, 2, 3, 4, 5, 6, 7, 8, 14, 15, 16, 17, 18, 19, 20, 21, 25):
        assert mask_3[idx].item() == 0.0
    for idx in (9, 11, 12, 22, 23):
        assert math.isclose(mask_3[idx].item(), 1.0, rel_tol=1e-6)
    for idx in (10, 13, 24):
        assert math.isclose(mask_3[idx].item(), 3.0, rel_tol=1e-6)

    torch.manual_seed(0)
    V = 16
    ids = torch.tensor([seq], dtype=torch.long)
    base_logits = torch.randn(1, len(seq), V)

    l1 = base_logits.clone().requires_grad_(True)
    loss1 = assistant_masked_sft_loss(l1, ids, mask_1.unsqueeze(0), normalizer=1.0)
    loss1.backward()
    g1 = l1.grad[0]

    l3 = base_logits.clone().requires_grad_(True)
    loss3 = assistant_masked_sft_loss(l3, ids, mask_3.unsqueeze(0), normalizer=1.0)
    loss3.backward()
    g3 = l3.grad[0]

    # Prompt target positions (where mask[t+1] == 0) MUST have exact zero gradient
    for t in range(len(seq) - 1):
        norm = float(g3[t].norm().item())
        if mask_3[t + 1].item() == 0.0:
            assert norm == 0.0, f"expected zero grad at prompt pos {t}, got {norm}"
        else:
            assert norm > 1e-4

    # Shifted stop/think_end target positions (9 -> seq[10]=THINK_END, 12 -> IM_END, 23 -> IM_END) scale 3.0x
    for t in (9, 12, 23):
        ratio = float(g3[t].norm().item() / g1[t].norm().item())
        assert math.isclose(ratio, 3.0, rel_tol=1e-4), f"pos {t}: expected 3.0x boost, got {ratio}"

    # Regular assistant content token (t=8 predicting seq[9]=9) scales 1.0x
    reg_ratio = float(g3[8].norm().item() / g1[8].norm().item())
    assert math.isclose(reg_ratio, 1.0, rel_tol=1e-4)


# ---------------------------------------------------------------------------
# (b) GRPO vs Dr. GRPO vs DAPO advantage math, dynamic skip & clip-higher
# ---------------------------------------------------------------------------

def test_grpo_drgrpo_dapo_advantages_and_dynamic_sampling():
    rewards = [1.0, 0.0, 0.0, 0.0]
    g_res = compute_group_advantages(rewards, algo="grpo")
    d_res = compute_group_advantages(rewards, algo="dr_grpo")
    p_res = compute_group_advantages(rewards, algo="dapo")

    assert not g_res.skipped and not d_res.skipped and not p_res.skipped
    exp_std = math.sqrt(3.0 / 16.0)
    assert math.isclose(g_res.advantages[0].item(), 0.75 / (exp_std + 1e-6), rel_tol=1e-4)
    # Dr. GRPO removes std bias: exact r_i - mean(r)
    assert torch.allclose(d_res.advantages, torch.tensor([0.75, -0.25, -0.25, -0.25]), atol=1e-6)
    assert torch.allclose(p_res.advantages, g_res.advantages, atol=1e-6)

    # DAPO dynamic sampling skips zero-variance groups (all-0 and all-1)
    for const_r in ([0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]):
        skip_res = compute_group_advantages(const_r, algo="dapo")
        assert skip_res.skipped is True
        assert torch.all(skip_res.advantages == 0.0)


def test_dapo_asymmetric_clip_higher_and_drgrpo_length_invariance():
    def _grad_at_ratio(algo: str, ratio_val: float, adv_val: float) -> float:
        old_lp = torch.tensor([[-1.0]])
        log_pi = torch.tensor([[-1.0 + math.log(ratio_val)]], requires_grad=True)
        adv = torch.tensor([adv_val])
        mask = torch.tensor([[1.0]])
        loss, _ = rlvr_policy_loss(
            log_pi, old_lp, adv, mask,
            algo=algo, clip_low=0.2, clip_high=0.28, kl_beta=0.0, dr_grpo_max_len=1,
        )
        loss.backward()
        return float(log_pi.grad.item())

    # At ratio=1.25 with A=+1: GRPO clips at 1.20 (grad=0), DAPO allows up to 1.28 (grad=-1.25)
    assert abs(_grad_at_ratio("grpo", 1.25, 1.0)) < 1e-6
    assert math.isclose(_grad_at_ratio("dapo", 1.25, 1.0), -1.25, rel_tol=1e-4)
    # At ratio=1.35 with A=+1: DAPO clips at 1.28 (grad=0)
    assert abs(_grad_at_ratio("dapo", 1.35, 1.0)) < 1e-6
    # At ratio=0.75 with A=-1: DAPO clips at 0.80 (grad=0)
    assert abs(_grad_at_ratio("dapo", 0.75, -1.0)) < 1e-6

    # Length invariance check: rollout 0 has 2 active tokens, rollout 1 has 8 active tokens
    L = 8
    mask = torch.zeros(2, L)
    mask[0, :2] = 1.0
    mask[1, :8] = 1.0
    adv = torch.tensor([1.0, -1.0])
    old_lp = torch.full((2, L), -1.0)

    lp_grpo = old_lp.clone().requires_grad_(True)
    l_g, _ = rlvr_policy_loss(lp_grpo, old_lp, adv, mask, algo="grpo", kl_beta=0.0)
    l_g.backward()
    # GRPO divides by sequence length -> rollout 0 gets 4x larger per-token gradient than rollout 1
    assert math.isclose(abs(lp_grpo.grad[0, 0].item()) / abs(lp_grpo.grad[1, 0].item()), 4.0, rel_tol=1e-4)

    lp_dr = old_lp.clone().requires_grad_(True)
    l_d, _ = rlvr_policy_loss(lp_dr, old_lp, adv, mask, algo="dr_grpo", kl_beta=0.0, dr_grpo_max_len=L)
    l_d.backward()
    # Dr. GRPO divides by constant budget G * L_max -> equal per-token gradient magnitude regardless of length!
    assert math.isclose(abs(lp_dr.grad[0, 0].item()), abs(lp_dr.grad[1, 0].item()), rel_tol=1e-5)


# ---------------------------------------------------------------------------
# (c) Schulman K3 KL estimator: non-negative, 0 at equality, exact gradient
# ---------------------------------------------------------------------------

def test_schulman_k3_kl_properties_and_grad():
    log_ref = torch.tensor([-2.0, -1.5, -0.8, -3.0, -0.5, -1.2])
    log_pi = torch.tensor([-2.0, -2.2, -0.3, -1.5, -2.0, -1.2], requires_grad=True)

    kl = schulman_k3_kl(log_pi, log_ref)
    assert torch.all(kl >= 0.0)
    assert kl[0].item() == 0.0 and kl[5].item() == 0.0
    assert torch.all(kl[[1, 2, 3, 4]] > 0.0)

    kl.sum().backward()
    # Analytical derivative d/d(log_pi) [exp(log_ref - log_pi) - (log_ref - log_pi) - 1] = 1 - exp(log_ref - log_pi)
    expected_grad = 1.0 - torch.exp(log_ref - log_pi.detach())
    assert torch.allclose(log_pi.grad, expected_grad, atol=1e-5)
    assert abs(log_pi.grad[0].item()) < 1e-6


# ---------------------------------------------------------------------------
# (d) End-to-end differentiable PyTorch loops: SFT, OPD (+Healing LoRA), RLVR
# ---------------------------------------------------------------------------

def test_healing_lora_zero_init_and_merge_equivalence():
    torch.manual_seed(7)
    model = _TinyCausalLM(vocab_size=12, d_model=16)
    x = torch.randint(0, 12, (2, 6))
    y_base = model(x).detach()

    wrapped = attach_healing_lora(model, rank=4, target_names=("proj", "lm_head"), freeze_base=True)
    assert len(wrapped) == 2
    assert isinstance(model.proj, HealingLoRALinear)
    # Zero-init B guarantees exact identity before any update
    assert torch.allclose(model(x), y_base, atol=1e-6)

    # Perturb lora_B and verify merge_healing_lora preserves forward pass bit-for-bit
    for _, hl in wrapped:
        hl.lora_B.data.normal_(0.0, 0.2)
    y_lora = model(x).detach()
    assert not torch.allclose(y_lora, y_base, atol=1e-3)

    n_merged = merge_healing_lora(model)
    assert n_merged == 2
    assert isinstance(model.proj, nn.Linear)
    assert torch.allclose(model(x), y_lora, atol=1e-5)


def test_end_to_end_sft_mode_reduces_assistant_nll():
    torch.manual_seed(11)
    PAD, IM_START, USER, ASST, NL, IM_END, THINK_END = 0, 1, 2, 3, 4, 5, 6
    seq = [IM_START, USER, NL, 7, 8, IM_END, IM_START, ASST, NL, 9, THINK_END, 10, IM_END]
    ids = torch.tensor([seq], dtype=torch.long)
    mask = build_assistant_mask(
        seq, [IM_START, ASST, NL], IM_END, think_end_id=THINK_END, stop_token_boost=2.5, pad_id=PAD,
    ).unsqueeze(0)

    model = _TinyCausalLM(vocab_size=12, d_model=16)
    cfg = Stage3Config(mode="sft", healing_lora_rank=8, lr=5e-2, stop_token_boost=2.5)
    trainer = Stage3OnPolicyTrainer(model, cfg)

    first_loss = trainer.step_sft(ids, mask)["loss"]
    last_loss = first_loss
    for _ in range(25):
        last_loss = trainer.step_sft(ids, mask)["loss"]
    assert last_loss < first_loss * 0.2, f"SFT loss failed to drop: {first_loss:.3f} -> {last_loss:.3f}"


def test_end_to_end_opd_modes_and_topk_drop_reverse_kl():
    torch.manual_seed(42)
    V = 12
    teacher = _TinyCausalLM(vocab_size=V, d_model=16)
    # Make teacher peaked so student starts with high Reverse-KL
    with torch.no_grad():
        teacher.lm_head.weight.mul_(4.0)

    prompt = torch.tensor([1, 2, 3], dtype=torch.long)

    def _eval_onpolicy_rkl(student_model: nn.Module) -> float:
        roll = sample_student_rollouts(
            student_model, prompt, group_size=16, max_new_tokens=4, temperature=0.8,
        )
        full_ids = roll["full_ids"]
        P = int(roll["prompt_len"].item())
        L = roll["completion_ids"].shape[1]
        with torch.no_grad():
            s_lg = student_model(full_ids)[:, P - 1 : P - 1 + L, :]
            t_lg = teacher(full_ids)[:, P - 1 : P - 1 + L, :]
            return float(opd_divergence_loss(s_lg, t_lg, loss_type="rkl").item())

    for loss_type in ("rkl", "jsd", "token_adv"):
        torch.manual_seed(100)
        s = _TinyCausalLM(vocab_size=V, d_model=16)
        is_mc = (loss_type == "token_adv")
        cfg = Stage3Config(
            mode="opd",
            opd_loss=loss_type,
            healing_lora_rank=8,
            group_size=16 if is_mc else 4,
            max_new_tokens=4,
            lr=5e-2,
            rollout_temperature=0.8,
        )
        trainer = Stage3OnPolicyTrainer(s, cfg, teacher=teacher)

        rkl_before = _eval_onpolicy_rkl(s)
        n_steps = 45 if is_mc else 30
        for _ in range(n_steps):
            trainer.step_opd(prompt)
        rkl_after = _eval_onpolicy_rkl(s)

        assert rkl_after < rkl_before * 0.55, f"OPD({loss_type}) failed to reduce RKL: {rkl_before:.3f} -> {rkl_after:.3f}"

    # Verify Top-K tail-preserving OPD loss matches full-vocab RKL when K == V
    torch.manual_seed(5)
    sl = torch.randn(2, 4, 8, requires_grad=True)
    tl = torch.randn(2, 4, 8)
    tlp = F.log_softmax(tl, dim=-1)
    vals, idx = torch.topk(tlp, k=8, dim=-1)
    l_full = opd_divergence_loss(sl, tl, loss_type="rkl")
    l_topk = opd_divergence_loss(sl, teacher_topk_idx=idx, teacher_topk_logp=vals, loss_type="rkl")
    assert torch.allclose(l_full, l_topk, atol=1e-5)

    # Verify compute_opd_token_advantages sign convention
    adv_tok = compute_opd_token_advantages(torch.tensor([-2.0, -0.5]), torch.tensor([-0.5, -2.0]))
    assert torch.allclose(adv_tok, torch.tensor([1.5, -1.5]))


def test_end_to_end_rlvr_drgrpo_and_dapo_increase_verifiable_reward():
    torch.manual_seed(2026)
    # Vocabulary of 8 discrete tokens; target completion is [4, 5] ("\\boxed{42}", "<|im_end|>")
    vocab = ["1", "2", "3", "4", "\\boxed{42}", "<|im_end|>", "<think>ramble", "</think>"]
    fmt_cfg = FormatConfig(require_think_close=True, require_im_end=True, think_bonus=0.0, im_end_bonus=0.25)

    def reward_fn(comp_ids: list[int]) -> float:
        text = " ".join(vocab[i] for i in comp_ids)
        return verify_math_answer(text, "42", fmt_cfg=fmt_cfg).reward

    prompt = torch.tensor([0, 1], dtype=torch.long)

    for algo in ("dr_grpo", "dapo"):
        torch.manual_seed(17)
        student = _TinyCausalLM(vocab_size=len(vocab), d_model=16)
        ref = _TinyCausalLM(vocab_size=len(vocab), d_model=16)
        ref.load_state_dict(student.state_dict())

        cfg = Stage3Config(
            mode="rlvr",
            algo=algo,
            clip_low=0.2,
            clip_high=0.28,
            kl_beta=0.02,
            group_size=8,
            max_new_tokens=2,
            dr_grpo_max_len=2,
            lr=4e-2,
            rollout_temperature=1.0,
            eos_token_id=-1,
        )
        trainer = Stage3OnPolicyTrainer(student, cfg, ref_model=ref)

        def eval_mean_reward() -> float:
            r = sample_student_rollouts(student, prompt, group_size=64, max_new_tokens=2, temperature=1.0)
            return sum(reward_fn(row.tolist()) for row in r["completion_ids"]) / 64.0

        r_before = eval_mean_reward()
        for _ in range(45):
            trainer.step_rlvr(prompt, reward_fn, ppo_epochs=2)
        r_after = eval_mean_reward()

        assert r_after > r_before + 0.45, f"RLVR({algo}) failed to raise reward: {r_before:.3f} -> {r_after:.3f}"
        assert r_after > 0.85, f"RLVR({algo}) final reward too low: {r_after:.3f}"


# ---------------------------------------------------------------------------
# (e) Verifiers & Safe Subprocess Python Execution Sandbox
# ---------------------------------------------------------------------------

def test_python_sandbox_verifier_pass_fail_syntax_and_timeout():
    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\n"
    fmt = FormatConfig(require_think_close=True, require_im_end=True, think_bonus=0.1, im_end_bonus=0.1)

    # 1. Valid Python solution passes cleanly with format bonus
    good_resp = (
        "<think>Simple addition.</think>\n"
        "```python\ndef add(a, b):\n    return a + b\n```\n<|im_end|>"
    )
    v_good = verify_python_code(good_resp, tests, timeout_s=3.0, fmt_cfg=fmt)
    assert v_good.passed is True
    assert v_good.correctness == 1.0
    assert math.isclose(v_good.format_reward, 0.2, rel_tol=1e-6)
    assert math.isclose(v_good.reward, 1.2, rel_tol=1e-6)

    # 2. Assertion failure caught cleanly
    wrong_resp = "```python\ndef add(a, b):\n    return a - b\n```"
    v_wrong = verify_python_code(wrong_resp, tests, timeout_s=3.0)
    assert v_wrong.passed is False
    assert v_wrong.correctness == 0.0
    assert "assertion_failed" in v_wrong.reason

    # 3. Syntax error caught safely before spawning subprocess
    syntax_resp = "```python\ndef add(a, b)\n    return a + b\n```"
    v_syn = verify_python_code(syntax_resp, tests, timeout_s=3.0)
    assert v_syn.passed is False
    assert v_syn.reason.startswith("syntax_error")

    # 4. Runtime exception caught safely
    err_resp = "```python\ndef add(a, b):\n    return 1 / 0\n```"
    v_err = verify_python_code(err_resp, tests, timeout_s=3.0)
    assert v_err.passed is False
    assert v_err.correctness == 0.0

    # 5. Infinite loop terminated safely within timeout without hanging
    loop_resp = "```python\ndef add(a, b):\n    while True:\n        pass\n```"
    t0 = time.monotonic()
    v_to = verify_python_code(loop_resp, tests, timeout_s=0.6)
    elapsed = time.monotonic() - t0
    assert v_to.passed is False
    assert v_to.reason == "timeout"
    assert elapsed < 3.0, f"sandbox timeout took too long ({elapsed:.2f}s)"


def test_math_json_tool_and_format_verifiers():
    fmt = FormatConfig(require_think_close=True, require_im_end=True, think_bonus=0.1, im_end_bonus=0.1)

    m1 = verify_math_answer("<think>3/6 = 1/2</think>\n\\boxed{\\frac{3}{6}}<|im_end|>", "0.5", fmt_cfg=fmt)
    assert m1.passed and math.isclose(m1.reward, 1.2, rel_tol=1e-6)

    m2 = verify_math_answer("<think>rambling forever without closing...", "42", fmt_cfg=fmt)
    assert not m2.passed and m2.format_reward < 0.0

    t_ok = verify_json_tool_call(
        '<think>call search</think><zyphra_tool_call>{"name": "search", "arguments": {"q": "llama", "k": 5}}</zyphra_tool_call><|im_end|>',
        expected_tool_name="search",
        required_arg_keys=("q", "k"),
        expected_arg_values={"q": "llama", "k": 5},
        fmt_cfg=fmt,
    )
    assert t_ok.passed and math.isclose(t_ok.reward, 1.2, rel_tol=1e-6)

    t_bad = verify_json_tool_call('<tool_call>{"name": "search", "arguments": {"q": "only_q"}}</tool_call>',
                                  expected_tool_name="search", required_arg_keys=("q", "k"))
    assert not t_bad.passed and t_bad.reason == "missing_required_arg"

    # Unified dispatcher check
    u_code = verify_rollout("```python\ndef f(x): return x * 2\n```", {"kind": "code", "tests": "assert f(3) == 6"})
    assert u_code.passed

    fmt_s, _ = verify_format_and_stop("<think>ok</think>hi<|im_end|>", fmt)
    assert math.isclose(fmt_s, 0.2, rel_tol=1e-6)


# ---------------------------------------------------------------------------
# (f) CLI & Live `llama-server` HTTP Rollout Client
# ---------------------------------------------------------------------------

def test_cli_flags_and_server_client_mock():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--mode", "rlvr",
        "--algo", "dapo",
        "--clip-low", "0.2",
        "--clip-high", "0.28",
        "--kl-beta", "0.04",
        "--stop-token-boost", "2.5",
        "--healing-lora-rank", "16",
        "--server-url", "http://127.0.0.1:8080",
    ])
    cfg = config_from_args(args)
    assert cfg.mode == "rlvr"
    assert cfg.algo == "dapo"
    assert math.isclose(cfg.clip_low, 0.2)
    assert math.isclose(cfg.clip_high, 0.28)
    assert math.isclose(cfg.kl_beta, 0.04)
    assert math.isclose(cfg.stop_token_boost, 2.5)
    assert cfg.healing_lora_rank == 16
    assert cfg.server_url == "http://127.0.0.1:8080"

    fake_body = json.dumps({
        "content": "<think>ok</think>\\boxed{42}<|im_end|>",
        "stopped_eos": True,
        "completion_probabilities": [
            {"id": 4, "logprob": -0.2, "probs": [{"id": 4, "logprob": -0.2}, {"id": 5, "logprob": -1.8}]},
            {"id": 5, "logprob": -0.1, "probs": [{"id": 5, "logprob": -0.1}, {"id": 4, "logprob": -2.3}]},
        ],
    }).encode("utf-8")

    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_body
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    client = LlamaServerClient("http://127.0.0.1:8080")
    with patch("urllib.request.urlopen", return_value=mock_resp):
        rollouts = client.generate_rollouts("What is 6*7?", n_rollouts=2, max_tokens=32, n_probs=2)

    assert len(rollouts) == 2
    assert rollouts[0].completion_ids == [4, 5]
    assert math.isclose(rollouts[0].logprobs[0], -0.2)
    assert rollouts[0].finish_reason == "stop"
    assert verify_math_answer(rollouts[0].completion, "42").passed


# ---------------------------------------------------------------------------
# (g) Step-Aware "Silver Bullet" Divergence-Step Localization
# ---------------------------------------------------------------------------

def test_silver_bullet_exact_fork_localization_and_weight_normalization():
    B, L, V = 2, 16, 8
    rollout_ids = torch.arange(L).unsqueeze(0).repeat(B, 1) % V
    t_logits = torch.zeros(B, L, V)
    t_logits[:, :, 2] = 4.0
    s_logits = t_logits.clone()
    # Inject a sharp divergence fork at exact index t=7 on rollout 0 only
    s_logits[0, 7, 2] = 0.0
    s_logits[0, 7, 5] = 4.0

    # Mark last 2 tokens as inactive padding
    token_mask = torch.ones(B, L)
    token_mask[:, 14:] = 0.0

    loc = localize_divergence_steps(
        rollout_ids,
        student_logits=s_logits,
        teacher_logits=t_logits,
        token_mask=token_mask,
        kl_thresh=0.5,
        window=2,
        silver_bullet_boost=4.0,
        silver_bullet_base=0.25,
    )
    assert isinstance(loc, SilverBulletLocalization)
    assert loc.fork_positions.tolist() == [7, -1]
    assert loc.fork_detected.tolist() == [True, False]
    assert loc.think_loop_detected.tolist() == [False, False]
    assert math.isclose(loc.fork_rate, 0.5, rel_tol=1e-6)
    assert math.isclose(loc.mean_fork_pos, 7.0, rel_tol=1e-6)
    assert math.isclose(loc.think_loop_rate, 0.0, rel_tol=1e-6)

    # Inactive positions must be exact 0.0; active tokens normalize to mean 1.0
    assert torch.all(loc.weights[:, 14:] == 0.0)
    assert math.isclose(float(loc.weights[0, :14].mean().item()), 1.0, rel_tol=1e-5)
    assert math.isclose(float(loc.weights[1, :14].mean().item()), 1.0, rel_tol=1e-5)

    # Fork window [5..9] boosted by exact boost/base = 16x over outside active tokens [0..4] and [10..13]
    in_win = float(loc.weights[0, 7].item())
    out_win = float(loc.weights[0, 1].item())
    assert math.isclose(in_win / out_win, 4.0 / 0.25, rel_tol=1e-5)
    for t in range(5, 10):
        assert math.isclose(float(loc.weights[0, t].item()), in_win, rel_tol=1e-5)
    for t in (0, 1, 2, 3, 4, 10, 11, 12, 13):
        assert math.isclose(float(loc.weights[0, t].item()), out_win, rel_tol=1e-5)


def test_silver_bullet_think_loop_detection():
    THINK_START, THINK_END = 100, 101
    # Rollout 0 enters a 3-gram repetition loop inside <think> starting at index 4
    seq_loop = [THINK_START, 10, 11, 12, 10, 11, 12, 10, 11, 12, THINK_END, 15]
    # Rollout 1 has distinct tokens inside <think>; repeat occurs only AFTER </think>
    seq_clean = [THINK_START, 10, 11, 12, 13, 14, 15, THINK_END, 8, 9, 8, 9]
    ids = torch.tensor([seq_loop, seq_clean], dtype=torch.long)

    loc = localize_divergence_steps(
        ids,
        think_start_id=THINK_START,
        think_end_id=THINK_END,
        think_loop_ngram=3,
        think_loop_repeats=2,
        window=1,
        silver_bullet_boost=4.0,
        silver_bullet_base=0.25,
    )
    assert loc.think_loop_detected.tolist() == [True, False]
    assert loc.fork_detected.tolist() == [True, False]
    assert loc.fork_positions.tolist() == [4, -1]
    assert math.isclose(loc.think_loop_rate, 0.5, rel_tol=1e-6)
    assert math.isclose(loc.fork_rate, 0.5, rel_tol=1e-6)
    assert math.isclose(float(loc.weights[0].mean().item()), 1.0, rel_tol=1e-5)
    assert loc.weights[0, 4].item() > loc.weights[0, 11].item() * 10.0


def test_silver_bullet_opd_gradient_concentration_and_live_steps():
    L, V = 16, 8
    t_logits = torch.zeros(1, L, V)
    t_logits[0, :, 2] = 3.0
    # Slight uniform mismatch everywhere (KL << 0.5) plus sharp fork at t=7 (KL >> 0.5)
    base_s = t_logits.clone()
    base_s[0, :, 1] = 0.6
    base_s[0, 7, 2] = -1.0
    base_s[0, 7, 5] = 3.5

    s_plain = base_s.clone().requires_grad_(True)
    loss_plain = compute_opd_loss(s_plain, t_logits, loss_type="rkl", silver_bullet=False)
    loss_plain.backward()
    g_plain = s_plain.grad[0]

    s_sb = base_s.clone().requires_grad_(True)
    loss_sb = compute_opd_loss(
        s_sb,
        t_logits,
        loss_type="rkl",
        silver_bullet=True,
        silver_bullet_kl_thresh=0.5,
        silver_bullet_window=2,
        silver_bullet_boost=4.0,
        silver_bullet_base=0.25,
    )
    loss_sb.backward()
    g_sb = s_sb.grad[0]

    # Relative gradient amplification at fork t=7 vs non-fork t=1 must equal exact boost/base = 16x
    amp_fork = float(g_sb[7].norm().item() / g_plain[7].norm().item())
    amp_nonfork = float(g_sb[1].norm().item() / g_plain[1].norm().item())
    assert math.isclose(amp_fork / amp_nonfork, 4.0 / 0.25, rel_tol=1e-4)

    # Live Stage-3 OPD + RLVR trainer integration with silver_bullet=True
    torch.manual_seed(31)
    student = _TinyCausalLM(vocab_size=10, d_model=16)
    teacher = _TinyCausalLM(vocab_size=10, d_model=16)
    with torch.no_grad():
        teacher.lm_head.weight.mul_(3.0)
    prompt = torch.tensor([1, 2], dtype=torch.long)

    cfg_opd = Stage3Config(
        mode="opd",
        opd_loss="rkl",
        healing_lora_rank=4,
        group_size=4,
        max_new_tokens=6,
        lr=1e-2,
        silver_bullet=True,
        silver_bullet_kl_thresh=0.2,
        silver_bullet_window=2,
        silver_bullet_boost=4.0,
    )
    tr_opd = Stage3OnPolicyTrainer(student, cfg_opd, teacher=teacher)
    m_opd = stage3_train_step(tr_opd, prompt)
    assert math.isfinite(m_opd["loss"])
    assert "fork_rate" in m_opd and "mean_fork_pos" in m_opd and "think_loop_rate" in m_opd

    cfg_rlvr = Stage3Config(
        mode="rlvr",
        algo="dapo",
        group_size=4,
        max_new_tokens=4,
        lr=1e-2,
        kl_beta=0.02,
        silver_bullet=True,
        silver_bullet_kl_thresh=0.2,
        silver_bullet_window=1,
        silver_bullet_boost=4.0,
        dynamic_sampling=False,
    )
    tr_rlvr = Stage3OnPolicyTrainer(_TinyCausalLM(vocab_size=10, d_model=16), cfg_rlvr, teacher=teacher)
    m_rlvr = stage3_train_step(tr_rlvr, prompt, lambda ids: float(ids[0] % 2))
    assert math.isfinite(m_rlvr["loss"])
    assert "fork_rate" in m_rlvr and "think_loop_rate" in m_rlvr


# ---------------------------------------------------------------------------
# (h) Joint MoE Router Retuning (--train-routers, GEMQ)
# ---------------------------------------------------------------------------

class _TinyMoECausalLM(nn.Module):
    """Minimal MoE LM containing GGUF (`ffn_gate_inp`) and HF (`gate`, `router`) router gates
    plus dense SwiGLU (`gate_proj`, `ffn_gate`) projections that must NOT be matched as routers."""

    def __init__(self, vocab_size: int = 12, d_model: int = 16, n_experts: int = 4, max_pos: int = 32):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_pos, d_model)
        self.ffn_gate_inp = nn.Linear(d_model, n_experts, bias=False)
        self.moe = nn.Module()
        self.moe.gate = nn.Linear(d_model, n_experts, bias=False)
        self.moe.router = nn.Linear(d_model, n_experts, bias=False)
        self.experts = nn.ModuleList([nn.Linear(d_model, d_model, bias=False) for _ in range(n_experts)])
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)
        self.ffn_gate = nn.Linear(d_model, d_model, bias=False)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).expand(B, T)
        h = self.tok_emb(input_ids) + self.pos_emb(pos)
        w = (
            F.softmax(self.ffn_gate_inp(h), dim=-1)
            + F.softmax(self.moe.gate(h), dim=-1)
            + F.softmax(self.moe.router(h), dim=-1)
        ) / 3.0
        exp_outs = torch.stack([F.silu(exp(h)) for exp in self.experts], dim=-2)
        routed = (exp_outs * w.unsqueeze(-1)).sum(dim=-2)
        h_out = routed + 0.1 * F.silu(self.gate_proj(h)) * self.ffn_gate(h)
        return self.lm_head(h_out)


def test_collect_router_parameters_and_stage3_opd_router_retuning():
    torch.manual_seed(55)
    model = _TinyMoECausalLM(vocab_size=12, d_model=16, n_experts=4)
    for p in model.parameters():
        p.requires_grad_(False)

    routers = collect_router_parameters(model, unfreeze=True)
    router_names = {n for n, _ in routers}
    assert router_names == {"ffn_gate_inp.weight", "moe.gate.weight", "moe.router.weight"}
    assert model.ffn_gate_inp.weight.requires_grad is True
    assert model.moe.gate.weight.requires_grad is True
    assert model.moe.router.weight.requires_grad is True
    # Dense SwiGLU gates must stay untouched/frozen
    assert model.gate_proj.weight.requires_grad is False
    assert model.ffn_gate.weight.requires_grad is False

    # Stage-3 OPD trainer with Healing LoRA + --train-routers puts routers in a dedicated param group
    torch.manual_seed(77)
    student = _TinyMoECausalLM(vocab_size=12, d_model=16, n_experts=4)
    teacher = _TinyMoECausalLM(vocab_size=12, d_model=16, n_experts=4)
    with torch.no_grad():
        teacher.lm_head.weight.mul_(3.0)

    cfg = Stage3Config(
        mode="opd",
        opd_loss="rkl",
        healing_lora_rank=4,
        train_routers=True,
        lr=2e-2,
        router_lr=5e-3,
        group_size=4,
        max_new_tokens=4,
    )
    trainer = Stage3OnPolicyTrainer(student, cfg, teacher=teacher)

    # Routers are kept as dense unfrozen nn.Linear while experts / dense projections are LoRA-wrapped
    assert isinstance(student.ffn_gate_inp, nn.Linear)
    assert isinstance(student.moe.gate, nn.Linear)
    assert isinstance(student.moe.router, nn.Linear)
    assert isinstance(student.experts[0], HealingLoRALinear)
    assert isinstance(student.gate_proj, HealingLoRALinear)

    groups_by_name = {g["name"]: g for g in trainer.optimizer.param_groups}
    assert set(groups_by_name.keys()) == {"base", "router"}
    assert math.isclose(groups_by_name["base"]["lr"], 2e-2)
    assert math.isclose(groups_by_name["router"]["lr"], 5e-3)

    router_before = {n: p.detach().clone() for n, p in trainer.router_named_params}
    frozen_base_before = student.experts[0].base.weight.detach().clone()

    prompt = torch.tensor([1, 2, 3], dtype=torch.long)
    metrics = trainer.step_opd(prompt)
    assert math.isfinite(metrics["loss"])

    for n, p in trainer.router_named_params:
        assert p.grad is not None and float(p.grad.norm().item()) > 0.0, f"router {n} got zero grad"
        assert not torch.allclose(p.detach(), router_before[n]), f"router {n} failed to update"
    assert torch.equal(student.experts[0].base.weight.detach(), frozen_base_before)


# ---------------------------------------------------------------------------
# (i) OPDVR Reward-Gated Reverse-KL & Multi-Teacher Ensemble Scoring
# ---------------------------------------------------------------------------

def test_combine_teacher_logprobs_mixture_and_geometric():
    torch.manual_seed(9)
    logits_a = torch.randn(2, 5, 8) * 1.5
    logits_b = torch.randn(2, 5, 8) * 1.5
    lp_a = F.log_softmax(logits_a, dim=-1)
    lp_b = F.log_softmax(logits_b, dim=-1)

    # Mixture mode matches exact log(w_a * p_a + w_b * p_b)
    mix = combine_teacher_logprobs([lp_a, lp_b], weights=[0.7, 0.3], mode="mixture")
    expected_mix_p = 0.7 * lp_a.exp() + 0.3 * lp_b.exp()
    assert torch.allclose(mix.exp(), expected_mix_p, atol=1e-5)
    assert torch.allclose(mix.exp().sum(dim=-1), torch.ones(2, 5), atol=1e-5)

    # Zero-weight teacher is ignored cleanly without NaNs
    mix_only_a = combine_teacher_logprobs([lp_a, lp_b], weights=[1.0, 0.0], mode="mixture")
    assert torch.allclose(mix_only_a, lp_a, atol=1e-5)

    # Geometric mode matches log_softmax(w_a * lp_a + w_b * lp_b) and supports raw logits
    geo = combine_teacher_logprobs([lp_a, lp_b], weights=[0.6, 0.4], mode="geometric")
    geo_from_logits = combine_teacher_logprobs(
        [logits_a, logits_b], weights=[0.6, 0.4], mode="geometric", inputs_are_logits=True,
    )
    expected_geo = F.log_softmax(0.6 * lp_a + 0.4 * lp_b, dim=-1)
    assert torch.allclose(geo, expected_geo, atol=1e-5)
    assert torch.allclose(geo_from_logits, expected_geo, atol=1e-5)
    assert torch.allclose(geo.exp().sum(dim=-1), torch.ones(2, 5), atol=1e-5)


def test_opdvr_reward_gated_rkl_and_multi_teacher_trainer():
    # 1. Reward gate properties
    gates = compute_opdvr_reward_gates(
        [1.0, 0.0], pass_threshold=0.5, pass_weight=2.0, fail_weight=0.5, adv_scale=0.0, normalize=True,
    )
    assert math.isclose(float(gates.mean().item()), 1.0, rel_tol=1e-6)
    assert math.isclose(float(gates[0].item() / gates[1].item()), 4.0, rel_tol=1e-5)

    gates_adv = compute_opdvr_reward_gates(
        [1.2, 0.8, 0.2, 0.0], pass_threshold=0.5, pass_weight=2.0, fail_weight=0.5, adv_scale=0.25, normalize=True,
    )
    assert gates_adv[0] > gates_adv[1] > gates_adv[2] > gates_adv[3]

    # 2. Reward-gated Reverse-KL scales verified-pass trajectory gradient 4x vs failed trajectory
    torch.manual_seed(13)
    s_base = torch.randn(1, 5, 6)
    t_lp1 = F.log_softmax(torch.randn(1, 5, 6) * 2.0, dim=-1)
    t_lp2 = F.log_softmax(torch.randn(1, 5, 6) * 2.0, dim=-1)
    t_ens = combine_teacher_logprobs([t_lp1, t_lp2], weights=[0.6, 0.4], mode="mixture").repeat(2, 1, 1)

    s_in = s_base.repeat(2, 1, 1).clone().requires_grad_(True)
    loss, m = opdvr_reward_gated_rkl_loss(
        s_in,
        teacher_logprobs=t_ens,
        rewards=[1.0, 0.0],
        pass_threshold=0.5,
        pass_weight=2.0,
        fail_weight=0.5,
        adv_scale=0.0,
    )
    loss.backward()
    grad_ratio = float(s_in.grad[0].norm().item() / s_in.grad[1].norm().item())
    assert math.isclose(grad_ratio, 4.0, rel_tol=1e-4)
    assert math.isclose(m["pass_rate"], 0.5, rel_tol=1e-6)
    assert m["pass_gate_mean"] > m["fail_gate_mean"]

    # 3. Live Stage-3 OPDVR + multi-teacher ensemble trainer steps
    torch.manual_seed(23)
    student = _TinyCausalLM(vocab_size=10, d_model=16)
    t1 = _TinyCausalLM(vocab_size=10, d_model=16)
    t2 = _TinyCausalLM(vocab_size=10, d_model=16)
    prompt = torch.tensor([1, 2], dtype=torch.long)

    cfg = Stage3Config(
        mode="rlvr",
        algo="dapo",
        opdvr=True,
        opdvr_rkl_weight=0.5,
        silver_bullet=True,
        silver_bullet_kl_thresh=0.2,
        healing_lora_rank=4,
        group_size=4,
        max_new_tokens=4,
        lr=1e-2,
        kl_beta=0.0,
        dynamic_sampling=False,
        teacher_ensemble_mode="mixture",
    )
    trainer = Stage3OnPolicyTrainer(student, cfg, teachers=[t1, t2], teacher_weights=[0.7, 0.3])
    m_opdvr = trainer.step_opdvr(prompt, lambda ids: 1.0 if (ids[0] % 2 == 0) else 0.0)
    assert math.isfinite(m_opdvr["loss"]) and math.isfinite(m_opdvr["rkl_loss"])

    m_rlvr = trainer.step_rlvr(prompt, lambda ids: 1.0 if (ids[0] % 2 == 0) else 0.0)
    assert math.isfinite(m_rlvr["loss"])
    assert "opdvr_rkl_loss" in m_rlvr and math.isfinite(m_rlvr["opdvr_rkl_loss"])


def test_new_cli_flags_silver_bullet_routers_and_opdvr():
    parser = build_arg_parser()
    args = parser.parse_args([
        "--mode", "opd",
        "--silver-bullet",
        "--silver-bullet-kl-thresh", "0.75",
        "--silver-bullet-window", "6",
        "--silver-bullet-boost", "5.0",
        "--train-routers",
        "--router-lr", "2.5e-5",
        "--opdvr",
        "--opdvr-rkl-weight", "0.75",
        "--teacher-ensemble-mode", "geometric",
        "--teacher-weights", "0.6,0.4",
    ])
    cfg = config_from_args(args)
    assert cfg.silver_bullet is True
    assert math.isclose(cfg.silver_bullet_kl_thresh, 0.75)
    assert cfg.silver_bullet_window == 6
    assert math.isclose(cfg.silver_bullet_boost, 5.0)
    assert cfg.train_routers is True
    assert math.isclose(cfg.router_lr, 2.5e-5)
    assert cfg.opdvr is True
    assert math.isclose(cfg.opdvr_rkl_weight, 0.75)
    assert cfg.teacher_ensemble_mode == "geometric"
    assert cfg.teacher_weights == (0.6, 0.4)


# ---------------------------------------------------------------------------
# (j) DQ-OPD (Direction-Guided Quantization-Aware OPD) & EOPD (Entropy-Aware OPD)
# ---------------------------------------------------------------------------

def test_dq_opd_margin_gate_and_rkl_gradient_masking():
    # 3 tokens over V=5:
    #   tok 0: teacher prefers 0 (peaked), student strengthens token 0 even more -> gate = 0.0
    #   tok 1: teacher prefers 1, student agrees on argmax=1 but weakens p(1)   -> gate = 1.0
    #   tok 2: teacher prefers 2, student flips argmax to 3                     -> gate = 1.0
    t_logits = torch.tensor([[
        [3.0, 0.5, 0.0, -0.5, -1.0],
        [0.0, 3.5, 0.5, -0.5, -1.0],
        [0.0, 0.2, 3.0, 0.5, -0.5],
    ]], dtype=torch.float32)
    s_logits_base = torch.tensor([[
        [5.0, 0.0, 0.0, -1.0, -1.0],  # argmax=0 == t_best and lp_s[0] > lp_t[0] (strengthened!)
        [0.0, 2.0, 0.8, 0.2, 0.0],    # argmax=1 == t_best but lp_s[1] < lp_t[1] (weakened!)
        [0.0, 0.2, 1.0, 3.2, -0.5],   # argmax=3 != t_best=2 (weakened/flipped!)
    ]], dtype=torch.float32)

    lp_t = F.log_softmax(t_logits, dim=-1)
    lp_s = F.log_softmax(s_logits_base, dim=-1)

    gate, m = dq_opd_margin_gate(lp_s, lp_t, preserve_weight=0.0)
    assert gate.shape == (1, 3)
    assert gate[0].tolist() == [0.0, 1.0, 1.0]
    assert math.isclose(m["dq_opd_strengthened_frac"], 1.0 / 3.0, rel_tol=1e-5)

    # Non-zero preserve_weight keeps fractional weight on strengthened token
    gate_pw, _ = dq_opd_margin_gate(lp_s, lp_t, preserve_weight=0.25)
    assert torch.allclose(gate_pw[0], torch.tensor([0.25, 1.0, 1.0]))

    # High min_teacher_margin disables masking on tok 0 if margin < threshold
    gate_hi_margin, _ = dq_opd_margin_gate(lp_s, lp_t, preserve_weight=0.0, min_teacher_margin=10.0)
    assert gate_hi_margin[0].tolist() == [1.0, 1.0, 1.0]

    # Verify exact zero gradient on strengthened token 0 and full gradient on tokens 1, 2
    s_plain = s_logits_base.clone().requires_grad_(True)
    opd_divergence_loss(s_plain, t_logits, loss_type="rkl", dq_opd=False).backward()
    g_plain = s_plain.grad[0]

    s_dq = s_logits_base.clone().requires_grad_(True)
    opd_divergence_loss(s_dq, t_logits, loss_type="rkl", dq_opd=True, dq_opd_preserve_weight=0.0).backward()
    g_dq = s_dq.grad[0]

    assert float(g_plain[0].norm().item()) > 1e-4
    assert float(g_dq[0].norm().item()) == 0.0
    assert torch.allclose(g_dq[1], g_plain[1], atol=1e-6)
    assert torch.allclose(g_dq[2], g_plain[2], atol=1e-6)


def test_eopd_entropy_blending_and_trainer_cli():
    # 2 tokens over V=6:
    #   tok 0: very low entropy teacher (code/syntax)  -> alpha ~ min_fkl (pure RKL)
    #   tok 1: uniform max-entropy teacher (planning)  -> alpha == max_fkl (pure FKL)
    t_logits = torch.tensor([[
        [20.0, -20.0, -20.0, -20.0, -20.0, -20.0],
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    ]], dtype=torch.float32)
    lp_t = F.log_softmax(t_logits, dim=-1)

    alpha, m = compute_eopd_fkl_alpha(lp_t, entropy_scale=1.0, min_fkl=0.0, max_fkl=1.0)
    assert alpha.shape == (1, 2)
    assert float(alpha[0, 0].item()) < 1e-4
    assert math.isclose(float(alpha[0, 1].item()), 1.0, rel_tol=1e-5)
    assert alpha[0, 1] > alpha[0, 0]
    assert 0.45 < m["eopd_mean_alpha"] < 0.55

    # Clamped range [0.15, 0.85]
    alpha_clamped, _ = compute_eopd_fkl_alpha(lp_t, entropy_scale=1.0, min_fkl=0.15, max_fkl=0.85)
    assert math.isclose(float(alpha_clamped[0, 0].item()), 0.15, abs_tol=1e-4)
    assert math.isclose(float(alpha_clamped[0, 1].item()), 0.85, abs_tol=1e-4)

    # Verify EOPD loss matches exact alpha_t * FKL + (1 - alpha_t) * RKL
    torch.manual_seed(71)
    s_logits = torch.randn(1, 2, 6, requires_grad=True)
    l_eopd = opd_divergence_loss(
        s_logits, t_logits, loss_type="rkl",
        eopd=True, eopd_entropy_scale=1.0, eopd_min_fkl=0.0, eopd_max_fkl=1.0,
    )
    l_rkl_tok0 = opd_divergence_loss(s_logits[:, :1, :], t_logits[:, :1, :], loss_type="rkl")
    l_fkl_tok1 = opd_divergence_loss(s_logits[:, 1:, :], t_logits[:, 1:, :], loss_type="fkl")
    assert torch.allclose(l_eopd, 0.5 * (l_rkl_tok0 + l_fkl_tok1), atol=1e-5)

    # Live Stage3OnPolicyTrainer step with both DQ-OPD and EOPD enabled
    torch.manual_seed(81)
    student = _TinyCausalLM(vocab_size=10, d_model=16)
    teacher = _TinyCausalLM(vocab_size=10, d_model=16)
    prompt = torch.tensor([1, 2, 3], dtype=torch.long)
    cfg = Stage3Config(
        mode="opd",
        opd_loss="rkl",
        healing_lora_rank=4,
        group_size=4,
        max_new_tokens=4,
        lr=2e-2,
        dq_opd=True,
        dq_opd_preserve_weight=0.0,
        eopd=True,
        eopd_entropy_scale=1.2,
        eopd_min_fkl=0.1,
        eopd_max_fkl=0.9,
    )
    trainer = Stage3OnPolicyTrainer(student, cfg, teacher=teacher)
    metrics = trainer.step_opd(prompt)
    assert math.isfinite(metrics["loss"])
    assert "dq_opd_strengthened_frac" in metrics
    assert "dq_opd_mean_gate" in metrics
    assert "eopd_mean_alpha" in metrics
    assert 0.1 - 1e-6 <= metrics["eopd_mean_alpha"] <= 0.9 + 1e-6

    # CLI flag parsing check
    parser = build_arg_parser()
    args = parser.parse_args([
        "--mode", "opd",
        "--dq-opd",
        "--dq-opd-preserve-weight", "0.1",
        "--dq-opd-min-margin", "0.25",
        "--eopd",
        "--eopd-entropy-scale", "1.5",
        "--eopd-min-fkl", "0.15",
        "--eopd-max-fkl", "0.85",
    ])
    parsed_cfg = config_from_args(args)
    assert parsed_cfg.dq_opd is True
    assert math.isclose(parsed_cfg.dq_opd_preserve_weight, 0.1)
    assert math.isclose(parsed_cfg.dq_opd_min_margin, 0.25)
    assert parsed_cfg.eopd is True
    assert math.isclose(parsed_cfg.eopd_entropy_scale, 1.5)
    assert math.isclose(parsed_cfg.eopd_min_fkl, 0.15)
    assert math.isclose(parsed_cfg.eopd_max_fkl, 0.85)


def test_eopd_rejects_conflicting_loss_types():
    torch.manual_seed(3)
    s_logits = torch.randn(1, 3, 6, requires_grad=True)
    t_logits = torch.randn(1, 3, 6)

    # Allowed: loss_type="rkl" (default) or "eopd"
    l1 = opd_divergence_loss(s_logits, t_logits, loss_type="rkl", eopd=True)
    l2 = opd_divergence_loss(s_logits, t_logits, loss_type="eopd", eopd=True)
    l3 = opd_divergence_loss(s_logits, t_logits, loss_type="eopd", eopd=False)
    assert torch.allclose(l1, l2, atol=1e-6)
    assert torch.allclose(l1, l3, atol=1e-6)

    # Conflicting loss types raise ValueError cleanly
    for bad in ("jsd", "fkl", "kl", "token_adv"):
        with pytest.raises(ValueError, match="conflicts with loss_type"):
            opd_divergence_loss(s_logits, t_logits, loss_type=bad, eopd=True)


# ---------------------------------------------------------------------------
# (k) Zero-Copy Reference Logprobs (`disable_healing_lora`) & MoE Artifacts
# ---------------------------------------------------------------------------

def test_disable_healing_lora_zero_copy_parity_and_live_rlvr_step():
    torch.manual_seed(91)
    student = _TinyCausalLM(vocab_size=12, d_model=16)
    unwrapped = _TinyCausalLM(vocab_size=12, d_model=16)
    unwrapped.load_state_dict(student.state_dict())

    x = torch.randint(0, 12, (2, 5))
    y_ref = unwrapped(x).detach()

    wrapped = attach_healing_lora(student, rank=4, freeze_base=True)
    assert len(wrapped) >= 2
    for _, hl in wrapped:
        hl.lora_B.data.normal_(0.0, 0.25)

    y_active = student(x).detach()
    assert not torch.allclose(y_active, y_ref, atol=1e-3)

    # Inside disable_healing_lora, output matches frozen base model bit-for-bit
    with disable_healing_lora(student):
        y_disabled = student(x).detach()
        assert torch.allclose(y_disabled, y_ref, atol=1e-6)
        # Nested disable keeps disabled state until outermost exits
        with disable_healing_lora(student):
            assert torch.allclose(student(x).detach(), y_ref, atol=1e-6)
        assert torch.allclose(student(x).detach(), y_ref, atol=1e-6)

    # Re-enabled cleanly after exit (even if an exception occurs inside)
    assert torch.allclose(student(x).detach(), y_active, atol=1e-6)
    with pytest.raises(RuntimeError, match="boom"):
        with disable_healing_lora(student):
            assert all(hl._disabled for _, hl in wrapped)
            raise RuntimeError("boom")
    assert all(not hl._disabled for _, hl in wrapped)
    assert torch.allclose(student(x).detach(), y_active, atol=1e-6)

    # Live Stage3OnPolicyTrainer RLVR step with ref_model=None, zero_copy_ref=True, kl_beta=0.05
    # Verify exact parity with an explicit frozen ref_model copy!
    torch.manual_seed(123)
    s_zc = _TinyCausalLM(vocab_size=10, d_model=16)
    s_ex = _TinyCausalLM(vocab_size=10, d_model=16)
    s_ex.load_state_dict(s_zc.state_dict())
    ref_ex = _TinyCausalLM(vocab_size=10, d_model=16)
    ref_ex.load_state_dict(s_zc.state_dict())

    cfg_zc = Stage3Config(
        mode="rlvr",
        algo="dr_grpo",
        kl_beta=0.05,
        zero_copy_ref=True,
        healing_lora_rank=4,
        group_size=4,
        max_new_tokens=4,
        lr=2e-2,
        dynamic_sampling=False,
    )
    cfg_ex = Stage3Config(
        mode="rlvr",
        algo="dr_grpo",
        kl_beta=0.05,
        zero_copy_ref=False,
        healing_lora_rank=4,
        group_size=4,
        max_new_tokens=4,
        lr=2e-2,
        dynamic_sampling=False,
    )

    torch.manual_seed(555)
    tr_zc = Stage3OnPolicyTrainer(s_zc, cfg_zc, ref_model=None)
    torch.manual_seed(555)
    tr_ex = Stage3OnPolicyTrainer(s_ex, cfg_ex, ref_model=ref_ex)

    # Perturb LoRA B identically on both so initial KL vs base is strictly positive
    for (_, hl_zc), (_, hl_ex) in zip(tr_zc.healed_layers, tr_ex.healed_layers):
        hl_zc.lora_B.data.fill_(0.15)
        hl_ex.lora_B.data.fill_(0.15)

    prompt = torch.tensor([1, 2, 3], dtype=torch.long)

    def _rew(ids: list[int]) -> float:
        return 1.0 if (ids[0] % 2 == 0) else 0.0

    torch.manual_seed(777)
    m_zc = tr_zc.step_rlvr(prompt, _rew)
    torch.manual_seed(777)
    m_ex = tr_ex.step_rlvr(prompt, _rew)

    assert math.isfinite(m_zc["loss"])
    assert m_zc["kl_loss"] > 0.0
    assert math.isclose(m_zc["kl_loss"], m_ex["kl_loss"], rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(m_zc["loss"], m_ex["loss"], rel_tol=1e-5, abs_tol=1e-6)


class _LayeredMoEModel(nn.Module):
    """Minimal layered HF-style MoE model for testing Stage-3 artifact export & reload."""

    def __init__(self, vocab_size: int = 12, d_model: int = 16, n_experts: int = 4, n_layers: int = 2):
        super().__init__()
        self.model = nn.Module()
        self.model.language_model = nn.Module()
        self.model.language_model.embed_tokens = nn.Embedding(vocab_size, d_model)
        layers = []
        for _ in range(n_layers):
            layer = nn.Module()
            layer.self_attn = nn.Module()
            layer.self_attn.q_proj = nn.Linear(d_model, d_model, bias=False)
            layer.mlp = nn.Module()
            layer.mlp.gate = nn.Linear(d_model, n_experts, bias=False)
            layer.mlp.gate.e_score_correction_bias = nn.Parameter(torch.zeros(n_experts))
            layers.append(layer)
        self.model.language_model.layers = nn.ModuleList(layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        h = self.model.language_model.embed_tokens(input_ids)
        for layer in self.model.language_model.layers:
            h = h + F.silu(layer.self_attn.q_proj(h))
            _ = layer.mlp.gate(h) + layer.mlp.gate.e_score_correction_bias
        return self.lm_head(h)


def test_export_stage3_artifacts_and_reload_healed_and_routers(tmp_path):
    torch.manual_seed(404)
    student = _LayeredMoEModel(vocab_size=12, d_model=16, n_experts=4, n_layers=2)
    cfg = Stage3Config(
        mode="opd",
        healing_lora_rank=4,
        train_routers=True,
        lr=1e-2,
        router_lr=5e-3,
    )
    trainer = Stage3OnPolicyTrainer(student, cfg)

    # Perturb Healing LoRA B and router parameters so exported tensors differ from initial weights
    for _, hl in trainer.healed_layers:
        hl.lora_B.data.normal_(0.0, 0.2)
    for _, rp in trainer.router_named_params:
        rp.data.add_(0.25)

    expected_q0 = student.model.language_model.layers[0].self_attn.q_proj.merged_weight_fp32().clone()
    expected_r0_w = student.model.language_model.layers[0].mlp.gate.weight.detach().float().clone()
    expected_r1_b = student.model.language_model.layers[1].mlp.gate.e_score_correction_bias.detach().float().clone()

    exported = export_stage3_artifacts(student, trainer, tmp_path)
    assert "healed_fp32" in exported and exported["healed_fp32"].name == "healed_fp32.safetensors"
    assert "trained_routers" in exported and exported["trained_routers"].name == "trained_routers.safetensors"
    assert exported["healed_fp32"].is_file()
    assert exported["trained_routers"].is_file()

    with safe_open(str(exported["healed_fp32"]), framework="pt") as sf:
        h_keys = set(sf.keys())
        assert "model.language_model.layers.0.self_attn.q_proj.weight" in h_keys
        assert "model.language_model.layers.1.self_attn.q_proj.weight" in h_keys
        assert torch.allclose(sf.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight"), expected_q0, atol=1e-6)

    with safe_open(str(exported["trained_routers"]), framework="pt") as sf:
        r_keys = set(sf.keys())
        assert r_keys == {
            "blk.0.ffn_gate_inp.weight",
            "blk.0.exp_probs_b.bias",
            "blk.1.ffn_gate_inp.weight",
            "blk.1.exp_probs_b.bias",
        }
        assert torch.allclose(sf.get_tensor("blk.0.ffn_gate_inp.weight"), expected_r0_w, atol=1e-6)
        assert torch.allclose(sf.get_tensor("blk.1.exp_probs_b.bias"), expected_r1_b, atol=1e-6)

    # Reload into a fresh model via load_healed_fp32_weights & load_init_routers
    fresh = _LayeredMoEModel(vocab_size=12, d_model=16, n_experts=4, n_layers=2)
    n_h = load_healed_fp32_weights(fresh, exported["healed_fp32"])
    n_r = load_init_routers(fresh, exported["trained_routers"])
    assert n_h == 3  # 2x q_proj + lm_head
    assert n_r == 4  # 2x (weight + e_score_correction_bias)
    assert torch.allclose(fresh.model.language_model.layers[0].self_attn.q_proj.weight, expected_q0, atol=1e-6)
    assert torch.allclose(fresh.model.language_model.layers[0].mlp.gate.weight, expected_r0_w, atol=1e-6)
    assert torch.allclose(fresh.model.language_model.layers[1].mlp.gate.e_score_correction_bias, expected_r1_b, atol=1e-6)


def test_moe_cli_flags_arch_detection_and_remote_teacher_url(tmp_path):
    # 1. detect_model_arch auto-detection from config.json
    for sub, cfg_obj, expected in (
        ("q4", {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]}, "qwen4"),
        ("g53", {"model_type": "glm5_next", "architectures": ["Glm5NextForConditionalGeneration"]}, "glm53"),
        ("ink", {"text_config": {"model_type": "inkling2_loop"}}, "inkling2_loop"),
        ("llama", {"model_type": "llama", "architectures": ["LlamaForCausalLM"]}, "causal_lm"),
    ):
        d = tmp_path / sub
        d.mkdir()
        (d / "config.json").write_text(json.dumps(cfg_obj), encoding="utf-8")
        assert detect_model_arch(d) == expected

    # 2. New CLI flag parsing
    parser = build_arg_parser()
    args = parser.parse_args([
        "--mode", "rlvr",
        "--arch", "qwen4",
        "--artifact", "/tmp/stage2.safetensors",
        "--rco-mask", "/tmp/rco_mask.pt",
        "--healed-fp32", "/tmp/healed_fp32.safetensors",
        "--init-routers", "/tmp/trained_routers.safetensors",
        "--no-zero-copy-ref",
        "--no-save-full-model",
    ])
    cfg = config_from_args(args)
    assert args.arch == "qwen4"
    assert args.artifact == "/tmp/stage2.safetensors"
    assert args.rco_mask == "/tmp/rco_mask.pt"
    assert args.healed_fp32 == "/tmp/healed_fp32.safetensors"
    assert args.init_routers == "/tmp/trained_routers.safetensors"
    assert args.save_full_model is False
    assert cfg.zero_copy_ref is False

    args_default = parser.parse_args(["--mode", "rlvr"])
    assert args_default.arch == "auto"
    assert args_default.zero_copy_ref is True
    assert args_default.save_full_model is None
    assert config_from_args(args_default).zero_copy_ref is True

    # 3. Remote --teacher-url OPD scoring via mocked LlamaServerClient (0 local teacher models)
    torch.manual_seed(66)
    student = _TinyCausalLM(vocab_size=8, d_model=16)
    cfg_remote = Stage3Config(
        mode="opd",
        opd_loss="rkl",
        healing_lora_rank=4,
        group_size=2,
        max_new_tokens=3,
        lr=1e-2,
        teacher_url="http://127.0.0.1:8089",
    )
    trainer = Stage3OnPolicyTrainer(student, cfg_remote, teacher=None)
    assert trainer.teachers == []
    assert trainer.teacher_client is not None

    fake_teacher_resp = json.dumps({
        "prompt_probs": [
            {"id": 1, "probs": [{"id": 1, "logprob": -0.2}, {"id": 2, "logprob": -2.0}]},
            {"id": 2, "probs": [{"id": 2, "logprob": -0.3}, {"id": 3, "logprob": -1.8}]},
            {"id": 3, "probs": [{"id": 3, "logprob": -0.1}, {"id": 4, "logprob": -2.5}]},
        ],
    }).encode("utf-8")
    mock_resp = MagicMock()
    mock_resp.read.return_value = fake_teacher_resp
    mock_resp.__enter__.return_value = mock_resp
    mock_resp.__exit__.return_value = False

    prompt = torch.tensor([0, 1], dtype=torch.long)
    with patch("urllib.request.urlopen", return_value=mock_resp) as mock_open:
        metrics = trainer.step_opd(prompt)
    assert mock_open.call_count == 2  # once per rollout in group_size=2
    assert math.isfinite(metrics["loss"]) and metrics["loss"] >= 0.0
