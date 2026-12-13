"""DSpark reference (ref_layers.RefDSpark) tests. Run: /tmp/dsv4venv/bin/python -I -m pytest tests/deepseek4/test_dspark_ref.py

1. RefDSpark == the ACTUAL HF classes (tests/deepseek4/hf/inference/model.py DSparkBlock / DSparkAttention / DSparkMarkovHead / DSparkConfidenceHead, run once on the
   tiny checkpoint, float32, kernel.py replaced by torch references; the HF file is read and executed, never edited). Needs the untracked tests/deepseek4/hf/ (SKIP without).
2. the reference's own invariants: ring layout (prefill + per-row writes in any split give the same draft), prefill wrap, the Markov chain.
3. mutations of the reference (the same bugs the C++ tests inject) change the draft: the fixtures can tell them apart.
"""
from __future__ import annotations

import importlib.util
import sys
import tempfile
import types
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
HF = HERE / "hf" / "inference" / "model.py"

import make_tiny_checkpoint as mtc  # noqa: E402
import make_tiny_gguf as mtg  # noqa: E402
import ref_layers  # noqa: E402
import ref_ops  # noqa: E402


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    mtg.configure()
    ck = tmp_path_factory.mktemp("ck") / "ck"
    mtc.make_checkpoint(ck, hidden=mtg.HIDDEN, vocab=mtg.VOCAB, n_experts=mtg.N_EXPERTS, moe_inter=96)
    yield ck
    mtc.make_config = mtg._ORIG_MAKE_CONFIG


def _tokens(n, vocab, seed=3):
    return torch.randint(0, vocab - 1, (n,), generator=torch.Generator().manual_seed(seed))


@pytest.fixture(scope="module")
def main(tiny):
    """the unquantized float32 reference model, the main hidden states of a 40-token sequence"""
    m = ref_layers.RefModel(tiny, torch.float32, "none")
    tok = _tokens(40, m.cfg["vocab_size"])
    _, outs = m.forward(tok)
    ds = ref_layers.RefDSpark(m, sim=True)
    return m, tok, ds.main_hidden(outs)


# ---------------------------------------------------------------------------------------------------- 1. the real HF classes
def _load_hf():
    """model.py with its `kernel` import replaced by torch references (tilelang is a GPU compiler). act_quant: the in-place fp8 simulation only (the only call a
    bf16 / float32 model makes); sparse_attn / hc_split_sinkhorn: the references the earlier tasks validated against kernel.py."""
    kernel = types.ModuleType("kernel")

    def act_quant(x, block=128, scale_fmt=None, scale_dtype=None, inplace=False):
        assert inplace, "only the in-place fp8 simulation is expected from a float32 model"
        x.copy_(ref_layers.act_quant_sim(x, block, scale_fmt is not None))
        return x

    def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
        empty = torch.zeros(q.size(0), q.size(1), 0, dtype=torch.int32)
        return ref_ops.sparse_attn(q, kv, topk_idxs, empty, attn_sink, softmax_scale)

    def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult, iters, eps):
        return ref_layers.sinkhorn_generic(mixes, hc_scale, hc_base, hc_mult, iters, eps)

    def _no(*a, **k):
        raise AssertionError("a quantized-weight kernel was called: the float32 model must not need it")
    kernel.act_quant, kernel.sparse_attn, kernel.hc_split_sinkhorn = act_quant, sparse_attn, hc_split_sinkhorn
    kernel.fp4_act_quant = kernel.fp8_gemm = kernel.fp4_gemm = _no
    sys.modules["kernel"] = kernel
    if not hasattr(torch, "float4_e2m1fn_x2"):   # older torch: only the dtype comparison in `linear()` needs the name; nothing here is fp4
        torch.float4_e2m1fn_x2 = torch.int8
    spec = importlib.util.spec_from_file_location("hf_dsv4_model", HF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _hf_stages(mod, ref, ds):
    """DSparkBlock x n_stage built by the HF constructor from the tiny config and loaded with the (unquantized) checkpoint tensors."""
    c = ref.cfg
    torch.set_default_dtype(torch.float32)
    mod.world_size, mod.rank, mod.default_dtype = 1, 0, torch.float32
    mod.scale_fmt, mod.scale_dtype = "ue8m0", torch.float32
    n = ds.n_stage
    args = mod.ModelArgs(max_batch_size=1, max_seq_len=256, temperature=0.0, dtype="bf16", expert_dtype=None, scale_dtype="fp32", vocab_size=c["vocab_size"],
                         dim=c["hidden_size"], moe_inter_dim=c["moe_intermediate_size"], n_layers=ref.n_layer, n_hash_layers=c["num_hash_layers"], n_mtp_layers=n,
                         n_heads=c["num_attention_heads"], n_routed_experts=c["n_routed_experts"], n_shared_experts=1, n_activated_experts=c["num_experts_per_tok"],
                         score_func="sqrtsoftplus", route_scale=c["routed_scaling_factor"], swiglu_limit=c["swiglu_limit"], q_lora_rank=c["q_lora_rank"],
                         head_dim=c["head_dim"], rope_head_dim=c["qk_rope_head_dim"], norm_eps=c["rms_norm_eps"], o_groups=c["o_groups"],
                         o_lora_rank=c["o_lora_rank"], window_size=c["sliding_window"], compress_ratios=tuple(c["compress_ratios"]),
                         compress_rope_theta=float(c["compress_rope_theta"]), original_seq_len=0, rope_theta=float(c["rope_theta"]), rope_factor=16,
                         beta_fast=32, beta_slow=1, index_n_heads=c["index_n_heads"], index_head_dim=c["index_head_dim"], index_topk=c["index_topk"],
                         hc_mult=c["hc_mult"], hc_sinkhorn_iters=c["hc_sinkhorn_iters"], hc_eps=c["hc_eps"], dspark_block_size=c["dspark_block_size"],
                         dspark_noise_token_id=c["dspark_noise_token_id"], dspark_target_layer_ids=tuple(c["dspark_target_layer_ids"]),
                         dspark_markov_rank=c["dspark_markov_rank"])
    embed = mod.ParallelEmbedding(args.vocab_size, args.dim)
    head = mod.ParallelHead(args.vocab_size, args.dim, args.norm_eps, args.hc_eps)
    P = lambda t: torch.nn.Parameter(t.float().clone(), requires_grad=False)
    embed.weight, head.weight = P(ref._t("embed.weight")), P(ref._t("head.weight"))
    blocks = []
    for k in range(n):
        b = mod.DSparkBlock(ref.n_layer + k, args)
        p = f"mtp.{k}."
        sd = {"attn_norm.weight": ref._t(p + "attn_norm.weight"), "ffn_norm.weight": ref._t(p + "ffn_norm.weight"),
              "attn.attn_sink": ref._t(p + "attn.attn_sink"), "attn.q_norm.weight": ref._t(p + "attn.q_norm.weight"), "attn.kv_norm.weight": ref._t(p + "attn.kv_norm.weight")}
        for nm in ("hc_attn_fn", "hc_attn_base", "hc_attn_scale", "hc_ffn_fn", "hc_ffn_base", "hc_ffn_scale"):
            sd[nm] = ref._t(p + nm)
        for nm in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
            sd[f"attn.{nm}.weight"] = ref.fp8(p + f"attn.{nm}")     # dequantized, unquantized (quant "none")
        sd["ffn.gate.weight"], sd["ffn.gate.bias"] = ref._t(p + "ffn.gate.weight"), ref._t(p + "ffn.gate.bias")
        for w in ("w1", "w2", "w3"):
            sd[f"ffn.shared_experts.{w}.weight"] = ref.fp8(p + f"ffn.shared_experts.{w}")
            for e in range(c["n_routed_experts"]):
                sd[f"ffn.experts.{e}.{w}.weight"] = ref.fp4(p + f"ffn.experts.{e}.{w}")
        if k == 0:
            sd["main_proj.weight"], sd["main_norm.weight"] = ref.fp8(p + "main_proj"), ref._t(p + "main_norm.weight")
        if k == n - 1:
            sd["norm.weight"] = ref._t(p + "norm.weight")
            for nm in ("hc_head_fn", "hc_head_base", "hc_head_scale"):
                sd[nm] = ref._t(p + nm)
            sd["markov_head.markov_w1.weight"] = ref._t(p + "markov_head.markov_w1.weight")
            sd["markov_head.markov_w2.weight"] = ref._t(p + "markov_head.markov_w2.weight")
            sd["confidence_head.proj.weight"] = ref._t(p + "confidence_head.proj.weight")
        sd = {name: t.float() for name, t in sd.items()}
        # wo_a is declared bf16 by HF (dtype=torch.bfloat16): the float32 model replaces the parameter
        b.attn.wo_a.weight = torch.nn.Parameter(torch.empty(sd["attn.wo_a.weight"].shape), requires_grad=False)
        missing, unexpected = b.load_state_dict(sd, strict=False)
        assert not unexpected, unexpected
        assert not [m for m in missing if "kv_cache" not in m and "freqs_cis" not in m and "scale" not in m], missing
        b.embed, b.head = embed, head
        blocks.append(b.float())
    return blocks, args


def _hf_draft(tiny_ck, m, tok, mh, q, anchor, n0):
    mod = _load_hf()
    blocks, args = _hf_stages(mod, m, ref_layers.RefDSpark(m, sim=True))
    # HF decode loop: prefill the ring (start_pos 0) with the first n0 rows, then one `forward_spec` call per position (each writes its ring row), the last one drafts
    with torch.inference_mode():
        x, main_x = blocks[0].forward_embed(mh[:n0].unsqueeze(0), torch.tensor([anchor]))
        for b in blocks:
            b(x, 0, torch.tensor([anchor]), main_x)
        for p in range(n0, q + 1):
            ids = torch.tensor([anchor])
            x, main_x = blocks[0].forward_embed(mh[p:p + 1].unsqueeze(0), ids)
            for b in blocks:
                x = b(x, p, ids, main_x)
            if p == q:
                out_ids, logits, conf = blocks[-1].forward_head(x, ids)
                hid = blocks[-1].hc_head(x, blocks[-1].hc_head_fn, blocks[-1].hc_head_scale, blocks[-1].hc_head_base)
    return out_ids[0], logits[0], hid[0], conf[0]


@pytest.mark.skipif(not HF.exists(), reason="tests/deepseek4/hf/inference/model.py is untracked (tests/deepseek4/fetch_config.py)")
@pytest.mark.parametrize("q", [4, 15, 16, 23, 39])
def test_ref_equals_the_hf_classes(tiny, main, q):
    """RefDSpark (from the HF text) == DSparkBlock.forward_embed / forward / forward_head run for real: draft ids, biased logits, hidden, confidence."""
    m, tok, mh = main
    anchor = int(tok[(q * 7) % len(tok)])
    n0 = max(1, q - 2)
    out_ids, logits, hid, conf = _hf_draft(tiny, m, tok, mh, q, anchor, n0)
    got = ref_layers.RefDSpark(m, sim=True).draft_at(mh, q, anchor, n_prefill=n0)
    assert torch.equal(got["ids"], out_ids), (got["ids"], out_ids)
    assert torch.allclose(got["logits"], logits, atol=2e-5, rtol=1e-5), (got["logits"] - logits).abs().max()
    assert torch.allclose(got["hidden"], hid, atol=2e-5, rtol=1e-5), (got["hidden"] - hid).abs().max()
    assert torch.allclose(got["conf"], conf, atol=2e-5, rtol=1e-5), (got["conf"] - conf).abs().max()


@pytest.mark.skipif(not HF.exists(), reason="tests/deepseek4/hf/inference/model.py is untracked (tests/deepseek4/fetch_config.py)")
@pytest.mark.parametrize("mut", ["noise", "no_markov", "causal", "conf_normed"])
def test_hf_comparison_can_fail(tiny, main, mut):
    """RED half of the test above: a reference carrying one of the bugs disagrees with the real HF classes (the comparison is not vacuous)."""
    m, tok, mh = main
    q, anchor = 23, int(tok[3])
    out_ids, logits, hid, conf = _hf_draft(tiny, m, tok, mh, q, anchor, 21)
    bad = ref_layers.RefDSpark(m, sim=True, mutate={mut}).draft_at(mh, q, anchor, n_prefill=21)
    d = max((bad["logits"] - logits).abs().max().item(), (bad["conf"] - conf).abs().max().item())
    assert d > 1e-3, (mut, d)


# ---------------------------------------------------------------------------------------------------- 2. invariants of the reference
@pytest.mark.parametrize("q", [3, 15, 16, 21, 39])
def test_any_ring_build_gives_the_same_draft(main, q):
    """prefill n0 rows + one write per later row == any other split: the ring is a function of the last win positions only."""
    m, tok, mh = main
    ds = ref_layers.RefDSpark(m)
    anchor = int(tok[5])
    ref = ds.draft_at(mh, q, anchor, n_prefill=q)            # prefill q rows, the draft writes row q itself
    for n0 in {1, max(1, q // 2), q}:
        got = ds.draft_at(mh, q, anchor, n_prefill=n0)
        assert torch.equal(got["ids"], ref["ids"])
        assert (got["logits"] - ref["logits"]).abs().max() < 1e-4, (n0, (got["logits"] - ref["logits"]).abs().max())


def test_prefill_ring_layout_wraps(main):
    """HF start_pos == 0 with seqlen > win: slot = position % win holding the LAST win rows (the cutoff split)."""
    m, tok, mh = main
    ds = ref_layers.RefDSpark(m)
    S, win = 37, ds.win
    ds.prefill(mh[:S])
    ds2 = ref_layers.RefDSpark(m)
    for p in range(S):
        ds2.write_rows(mh[p:p + 1], p)
    for k in range(ds.n_stage):
        assert torch.allclose(ds.ring[k], ds2.ring[k], atol=1e-6), k
    assert not torch.equal(ds.ring[0][0], torch.zeros(ds.hd))


# ---------------------------------------------------------------------------------------------------- 3. the reference can tell the bugs apart
@pytest.mark.parametrize("mut", ["noise", "no_markov", "causal", "wrong_target", "conf_normed"])
def test_mutated_reference_differs(main, tiny, mut):
    m, tok, mh = main
    good = ref_layers.RefDSpark(m)
    q, anchor = 30, int(tok[2])
    # the wrong-target bug lives in main_hidden (it reads the layers one below): compare the whole chain from the layer outputs
    _, outs = m.forward(tok)
    bad = ref_layers.RefDSpark(m, mutate={mut})
    if mut == "wrong_target":
        mh_bad = bad.main_hidden(outs)
        a, b = good.draft_at(mh, q, anchor), bad.draft_at(mh_bad, q, anchor)
    else:
        a, b = good.draft_at(mh, q, anchor), bad.draft_at(mh, q, anchor)
    d = max((a["logits"] - b["logits"]).abs().max().item(), (a["conf"] - b["conf"]).abs().max().item())
    assert d > 1e-3, (mut, d)
