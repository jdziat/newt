"""Reference fixtures of the full tiny model for tests/test-deepseek4-model-graph.cpp.

Usage: make_model_fixtures.py OUT_DIR     (OUT_DIR = the DSV4_TEST_GGUF directory, written by make_tiny_gguf.py; this adds model_fixtures.{json,bin})

Rebuilds the tiny checkpoint exactly as make_tiny_gguf.py does (same generator, same seed), runs ref_layers.RefModel on it (quantization-aware,
see the header of the full-model section in ref_layers.py), cross-checks the reference weights against the converted GGUF, measures the
float32-vs-float64 gap of the reference and writes the expected values.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "gguf-py"))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import gguf  # noqa: E402
import make_tiny_checkpoint as mtc  # noqa: E402
import make_tiny_gguf as mtg  # noqa: E402
import ref_layers  # noqa: E402
import ref_ops  # noqa: E402

PROMPT_N = 20
LONG_N = 150
SIM_N = 20
SIM_NOISE = 3e-7     # relative noise on the embedding: the prompt must keep its logits under it (any other float implementation adds about this much)
SIM_NOISE_SEEDS = 3
STRESS = dict(eps=1e-2, hc_eps=1e-3)      # + swiglu_limit chosen below
MARGIN = 5e-3        # every expert / indexer choice of the test prompts survives a relative score perturbation of this size
LOGIT_GAP = 1e-2     # and every position's best logit beats the runner-up by this much (the argmax test must be well posed)


def robust_prompt(models, n, seed, stress_ov, n_stress, n_all):
    """Greedy, token by token (the model is causal, so a prefix keeps its decisions): the next token is the first random candidate for which
    every discrete choice (top-k experts of the bias-routed layers, the indexer's top-k) at that position has a relative margin > MARGIN and the
    top-2 logits differ by > LOGIT_GAP. With activation quantization in the loop a near-tie flips under 1e-7 noise and moves the logits by O(1)
    (measured: float32 vs float64 reference gap 0.4 on a random prompt), so a prompt of well-separated choices is what makes a tolerance meaningful.
    models: [(reference, only_first_n)]: the first n_all positions must be robust under every model (the quantized one included) and the
    stress configuration too (n_stress); the rest only under the models flagged long."""
    gen = torch.Generator().manual_seed(seed)
    vocab = models[0][0].cfg["vocab_size"]
    toks, tried = [], 0
    while len(toks) < n:
        for cand in torch.randperm(vocab - 1, generator=gen).tolist():
            tried += 1
            trial = torch.tensor(toks + [cand])
            ok = True
            for m, long_ok in models:
                if len(toks) >= n_all and not long_ok:
                    continue
                for ov in ([None, stress_ov] if len(toks) < n_stress else [None]):
                    logits, _ = m.forward(trial, ov)
                    top = torch.topk(logits[-1], 2)[0]
                    if not (m.row_margin[-1] > MARGIN and top[0] - top[1] > LOGIT_GAP):
                        ok = False
                        break
                if not ok:
                    break
            if ok:
                toks.append(cand)
                break
        else:
            raise RuntimeError(f"no robust token at position {len(toks)}")
    print(f"robust prompt: {n} tokens, {tried} candidate forwards")
    return torch.tensor(toks)


class Out:
    def __init__(self):
        self.meta, self.chunks, self.off = {}, [], 0

    def put(self, name, t):
        a = np.ascontiguousarray(t.detach().double().numpy().astype(np.float32))
        self.meta[name] = {"offset": self.off, "shape": list(a.shape)}
        self.chunks.append(a.tobytes())
        self.off += a.size

    def write(self, d: Path, scalars):
        (d / "model_fixtures.bin").write_bytes(b"".join(self.chunks))
        (d / "model_fixtures.json").write_text(json.dumps({"tensors": self.meta, "scalars": scalars}, indent=1))


def rel(a, b):
    return ((a.double() - b.double()).abs().max() / b.double().abs().max()).item()


def gguf_deq(rd, name):
    t = next(t for t in rd.tensors if t.name == name)
    return torch.from_numpy(gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32).copy()), gguf.GGMLQuantizationType(t.tensor_type).name


def cross_check_gguf(m, gguf_path, sc):
    """the reference weights (checkpoint -> ref_ops dequant -> gguf-py codec) must equal what the loader gets out of the converted GGUF."""
    rd = gguf.GGUFReader(str(gguf_path))
    checks = [("token_embd.weight", m.embed()), ("output.weight", m.head()),
              ("blk.0.attn_q_a.weight", m.fp8("layers.0.attn.wq_a")), ("blk.0.attn_o_a.weight", m.fp8("layers.0.attn.wo_a")),
              ("blk.0.attn_o_b.weight", m.fp8("layers.0.attn.wo_b")), ("blk.4.indexer.attn_q_b.weight", None),
              ("blk.3.ffn_gate_shexp.weight", m.fp8("layers.3.ffn.shared_experts.w1")),
              ("blk.5.ffn_down_shexp.weight", m.fp8("layers.5.ffn.shared_experts.w2"))]
    worst = 0.0
    for name, ref in checks:
        if ref is None:
            continue
        got, ty = gguf_deq(rd, name)
        d = (got - ref).abs().max().item()
        print(f"  gguf vs reference weight {name:34s} {ty:5s} max |diff| {d:.3e}")
        worst = max(worst, d)
    for il, e, which, key in [(3, 2, "w1", "gate"), (3, 5, "w2", "down"), (0, 1, "w3", "up"), (5, 0, "w1", "gate")]:
        got, ty = gguf_deq(rd, f"blk.{il}.ffn_{key}_exps.weight")
        ref = m.fp4(f"layers.{il}.ffn.experts.{e}.{which}")
        d = (got[e] - ref).abs().max().item()
        print(f"  gguf vs reference weight blk.{il}.ffn_{key}_exps[{e}] {ty:5s} max |diff| {d:.3e}")
        worst = max(worst, d)
    sc["gguf_weight_max_diff"] = worst
    assert worst == 0.0, "reference weights differ from the converted GGUF"


def swiglu_stats(m, il, x, limit_candidates):
    """fraction of routed + shared pre-activations beyond each candidate limit (all experts, all rows of x)."""
    W = m.moe_weights(il)
    ups, gates = [], []
    for w1, w3, w2 in W["experts"] + [W["shared"]]:
        gates.append(ref_layers._act(x, w1) @ w1.T)
        ups.append(ref_layers._act(x, w3) @ w3.T)
    g, u = torch.cat([t.flatten() for t in gates]), torch.cat([t.flatten() for t in ups])
    return g, u


def run_set(o, sc, tag, m32, m64, mq0, runs):
    """one reference (float32), its float64 clone and the unquantized one over `runs`; stores logits and measured gaps under tag."""
    for name, tok, ov in runs:
        l32, outs = m32.forward(tok, ov)
        dec32, row = m32.decisions, m32.row_margin.min().item()
        l64, _ = m64.forward(tok, ov)
        assert len(dec32) == len(m64.decisions) and all(torch.equal(a[2], b[2]) for a, b in zip(dec32, m64.decisions)), \
            f"{tag}.{name}: float32 and float64 references make different expert / indexer choices"
        d = (l32.double() - l64).abs()
        k = f"{tag}.{name}"
        sc[k + ".ref_f32_vs_f64_max_rel"] = (d.max() / l64.abs().max()).item()
        sc[k + ".ref_f32_vs_f64_rms_rel"] = (d.square().mean().sqrt() / l64.square().mean().sqrt()).item()
        sc[k + ".min_row_margin"] = row
        top2 = torch.topk(l32, 2)[0]
        sc[k + ".min_logit_gap"] = (top2[:, 0] - top2[:, 1]).min().item()
        sc[k + ".max_abs_logit"] = l32.abs().max().item()
        lq, _ = mq0.forward(tok, ov)
        sc[k + ".quantization_effect_max_rel"] = rel(lq, l32)
        print(f"{k}: ref f32 vs f64 logits: max-rel {sc[k + '.ref_f32_vs_f64_max_rel']:.3e} rms-rel {sc[k + '.ref_f32_vs_f64_rms_rel']:.3e}; "
              f"min margin {row:.2e}; min top-2 logit gap {sc[k + '.min_logit_gap']:.3f}; quantization effect {sc[k + '.quantization_effect_max_rel']:.2e}")
        assert sc[k + ".min_logit_gap"] > LOGIT_GAP / 2
        o.put(k + ".logits", l32)
        if tag == "f32" and name != "long150":
            for i, h in enumerate(outs):
                o.put(f"{k}.layer{i}", h)


def main():
    out_dir = Path(sys.argv[1])
    mtg.configure()
    with tempfile.TemporaryDirectory() as td:
        ck = Path(td) / "ck"
        mtc.make_checkpoint(ck, hidden=mtg.HIDDEN, vocab=mtg.VOCAB, n_experts=mtg.N_EXPERTS, moe_inter=96)
        mq, mq64 = ref_layers.RefModel(ck, torch.float32, "gguf"), ref_layers.RefModel(ck, torch.float64, "gguf")
        mc, mc64 = ref_layers.RefModel(ck, torch.float32, "f32"), ref_layers.RefModel(ck, torch.float64, "f32")
        mn, mn64 = ref_layers.RefModel(ck, torch.float32, "none"), None
        o, sc = Out(), {}
        cfg = mc.cfg
        for gname, ref in (("dsv4-tiny.gguf", mq), ("dsv4-tiny-f32.gguf", mc)):
            print("cross-check against", out_dir / gname)
            cross_check_gguf(ref, out_dir / gname, sc)

        gen = torch.Generator().manual_seed(1234)
        vocab = cfg["vocab_size"]
        # ---- swiglu limit of the stress config: half of the |up| pre-activations exceed it, so the clamp binds on every side and
        # silu(gate < -limit) is far from 0 (a gate clamped from below shows)
        probe = torch.randn(32, mtg.HIDDEN, generator=gen)
        ref_layers.ACT_HOOK = mc.act_hook
        g, u = swiglu_stats(mc, 3, probe, None)
        ref_layers.ACT_HOOK = None
        lim = float(np.quantile(u.abs().numpy(), 0.5))
        stats = dict(limit=lim, up_hi=(u > lim).float().mean().item(), up_lo=(u < -lim).float().mean().item(),
                     gate_hi=(g > lim).float().mean().item(), gate_lo=(g < -lim).float().mean().item())
        print("stress swiglu limit", stats)
        assert min(stats["up_hi"], stats["up_lo"], stats["gate_hi"], stats["gate_lo"]) > 0.05, stats
        sc["stress_swiglu_limit"] = lim
        sc["stress_eps"], sc["stress_hc_eps"] = STRESS["eps"], STRESS["hc_eps"]
        sc["swiglu_stats"] = stats
        stress = dict(STRESS, swiglu_limit=lim)

        tok_long = robust_prompt([(mq, False), (mc, True)], LONG_N, 7, stress, PROMPT_N, PROMPT_N)
        tok20 = tok_long[:PROMPT_N]
        o.put("tok20", tok20)
        o.put("tok_long", tok_long)

        # ---- full model: the Q8_0 GGUF (quantization-aware reference) and the F32 control GGUF (exact dense weights)
        run_set(o, sc, "q8", mq, mq64, mn, [("base20", tok20, None), ("stress20", tok20, stress)])
        run_set(o, sc, "f32", mc, mc64, mn, [("base20", tok20, None), ("stress20", tok20, stress), ("long150", tok_long, None)])

        # ---- the activation-quantization simulations ON (Task 9C; the C++ graph default): fp8 KV + fp8 compressed entries, fp4 indexer q + keys, each alone and both.
        # An fp8 / fp4 rounding boundary hit by the 1e-7 float noise of another implementation moves one element by a whole quantization step (6 percent of it for e4m3):
        # with the simulations on, the float32 reference and its float64 clone differ by ~2e-2 on a random 20-token prompt (measured below, "tok20"), the same noise any
        # C++ graph sees. A sharp full-model test needs a prompt WITHOUT such a flip: search seeds for a 20-token prompt (5 entries > top-4)
        # robust in every discrete choice AND whose float32 / float64 references agree to SIM_GAP under each simulation (control weights; the Q8_0 model has Q8 activation flips of its own).
        for tagm, m, m64 in (("q8", mq, mq64), ("f32", mc, mc64)):
            m.sims = m64.sims = (True, True)
            l32, _ = m.forward(tok20)
            l64, _ = m64.forward(tok20)
            m.sims = m64.sims = (False, False)
            sc[f"sim.tok20.{tagm}.ref_f32_vs_f64_max_rel"] = ((l32.double() - l64).abs().max() / l64.abs().max()).item()
            print(f"sim tok20 {tagm}: reference f32 vs f64 logits with both simulations on: {sc[f'sim.tok20.{tagm}.ref_f32_vs_f64_max_rel']:.3e}")
        SIM_GAP = 2e-6
        tok_sim = None
        for seed in range(100, 200):
            cand = robust_prompt([(mq, False), (mc, True)], SIM_N, seed, None, 0, SIM_N)
            ok = True
            for tagm, m, m64 in (("f32", mc, mc64),):   # the Q8_0 model flips on its Q8 activation rounding alone (Q8_TOL): only the exact-weight control is searched
                for flags in ((True, True), (True, False), (False, True)):
                    m.sims = m64.sims = flags
                    l32, _ = m.forward(cand)
                    l64, _ = m64.forward(cand)
                    same = all(torch.equal(a[2], b[2]) for a, b in zip(m.decisions, m64.decisions))
                    gap = ((l32.double() - l64).abs().max() / l64.abs().max()).item()
                    ok = ok and same and gap < SIM_GAP
                    for ns in range(SIM_NOISE_SEEDS if ok else 0):   # and stable under embedding noise (a quantization boundary near the data would flip)
                        m.in_noise = (SIM_NOISE, 1000 + ns)
                        ln, _ = m.forward(cand)
                        m.in_noise = None
                        if ((ln.double() - l32.double()).abs().max() / l32.abs().max()).item() > 5 * SIM_GAP:
                            ok = False
                            break
                    m.sims = m64.sims = (False, False)
                    if not ok:
                        break
                if not ok:
                    break
            print(f"sim prompt seed {seed}: {'accepted' if ok else 'flip noise, next'}")
            if ok:
                tok_sim = cand
                break
        assert tok_sim is not None, "no sim-robust prompt among 100 seeds"
        o.put("tok_sim", tok_sim)
        for tagm, m, m64 in (("q8", mq, mq64), ("f32", mc, mc64)):
            lbase, _ = m.forward(tok_sim)
            for simname, flags in (("both", (True, True)), ("fp8", (True, False)), ("fp4", (False, True))):
                m.sims = m64.sims = flags
                l32, outs = m.forward(tok_sim)
                dec32, row = m.decisions, m.row_margin.min().item()
                l64, _ = m64.forward(tok_sim)
                m.sims = m64.sims = (False, False)
                k = f"sim{simname}.{tagm}.simp"
                sc[k + ".ref_f32_vs_f64_max_rel"] = ((l32.double() - l64).abs().max() / l64.abs().max()).item()
                sc[k + ".min_row_margin"] = row
                sc[k + ".effect_max_rel"] = rel(l32, lbase)
                top2 = torch.topk(l32, 2)[0]
                sc[k + ".min_logit_gap"] = (top2[:, 0] - top2[:, 1]).min().item()
                print(f"{k}: f32 vs f64 max-rel {sc[k + '.ref_f32_vs_f64_max_rel']:.3e}, min margin {row:.2e}, min logit gap {sc[k + '.min_logit_gap']:.3f}, effect of the simulation on the logits {sc[k + '.effect_max_rel']:.3e}")
                o.put(k + ".logits", l32)
                if tagm == "f32":
                    for i, h in enumerate(outs):
                        o.put(f"{k}.layer{i}", h)
            o.put(f"nosim.{tagm}.simp.logits", lbase)

        # ---- layer subset (convert --layers, make_tiny_gguf.SUBSET): the reference run over the same original layers, f32 control weights
        lsub, osub = mc.forward(tok20, layers=mtg.SUBSET_IDS)
        l64s, _ = mc64.forward(tok20, layers=mtg.SUBSET_IDS)
        o.put("sub.base20.logits", lsub)
        for i, h in enumerate(osub):
            o.put(f"sub.base20.layer{i}", h)
        sc["sub.ref_f32_vs_f64_max_rel"] = ((lsub.double() - l64s).abs().max() / l64s.abs().max()).item()
        print("layer subset", mtg.SUBSET_IDS, "reference f32 vs f64 max-rel", sc["sub.ref_f32_vs_f64_max_rel"])

        # ---- MoE unit fixtures: layer weights of the control GGUF, input u = Gaussian rows
        T = 12
        tokm = torch.randint(0, vocab - 1, (T,), generator=gen)
        m32 = mc
        bias = 0.5 * torch.sin(torch.arange(cfg["n_routed_experts"]).float() * 2.1 + 0.7)
        ref_layers.ACT_HOOK = m32.act_hook

        def draw(scale, stable_ovs=()):
            """rows whose expert choice, with the checkpoint's own bias and with the override, survives a relative perturbation of MARGIN.
            stable_ovs: configurations whose output must ALSO survive a 1e-6 relative noise of the input (16 draws) (a Q8 activation rounding flip of the MXFP4 experts moves the
            output of a config with huge activations by ~1e-3, so that reference value would depend on the float noise of the machine that generated it)"""
            for _ in range(500):
                x = torch.randn(T, mtg.HIDDEN, generator=gen) * scale
                m32.moe(3, x, tokm)
                m_own = m32.last_moe["margin"]
                m32.moe(3, x, tokm, dict(bias=bias))
                if min(m_own, m32.last_moe["margin"]) <= MARGIN:
                    continue
                stable = True
                ng = torch.Generator().manual_seed(4242)
                for _k in range(16 if stable_ovs else 0):
                    x2 = x * (1 + 1e-6 * torch.randn(x.shape, generator=ng))
                    for ov in stable_ovs:
                        if rel(m32.moe(3, x2, tokm, ov), m32.moe(3, x, tokm, ov)) > 2e-6:
                            stable = False
                if stable:
                    return x
            raise RuntimeError("no robust MoE input")
        U = draw(1.0)
        o.put("moe.u", U)
        o.put("moe.tok", tokm)
        try:
            # bias-routed layer 3 with a strong, deterministic bias so the biased top-k differs from the unbiased one
            o.put("moe.bias_ov", bias)
            y = m32.moe(3, U, tokm, dict(bias=bias))
            o.put("moe.bias.out", y)
            o.put("moe.bias.idx", m32.last_moe["idx"])
            o.put("moe.bias.weights", m32.last_moe["weights"])
            o.put("moe.bias.routed", m32.last_moe["routed"])
            o.put("moe.bias.shared", m32.last_moe["shared"])
            margin_b = m32.last_moe["margin"]
            m32.moe(3, U, tokm, dict(bias=torch.zeros_like(bias)))
            unbiased_idx = m32.last_moe["idx"]
            o.put("moe.nobias.idx", unbiased_idx)
            m32.moe(3, U, tokm, dict(bias=bias))
            n_diff = (torch.sort(unbiased_idx, -1)[0] != torch.sort(m32.last_moe["idx"], -1)[0]).any(-1).sum().item()
            sc["moe_bias_rows_with_changed_selection"] = n_diff
            sc["moe_bias_margin"] = margin_b
            print(f"moe bias: {n_diff}/{T} rows select different experts with the bias; margin {margin_b:.3e}")
            assert n_diff >= 3 and margin_b > MARGIN
            # the original bias of the checkpoint, to prove the model's own tensor is used when no override is applied
            y0 = m32.moe(3, U, tokm)
            o.put("moe.own.out", y0)
            o.put("moe.own.idx", m32.last_moe["idx"])
            o.put("moe.own.weights", m32.last_moe["weights"])
            # the weights of the selected experts must come from the UNBIASED scores: sum to route_scale
            w = m32.last_moe["weights"]
            assert torch.allclose(w.sum(-1), torch.full((T,), cfg["routed_scaling_factor"]), atol=1e-5)

            # hash layer 0
            y = m32.moe(0, U, tokm)
            tid = m32._t("layers.0.ffn.gate.tid2eid")
            assert torch.equal(m32.last_moe["idx"], tid[tokm].long())
            o.put("moe.hash.out", y)
            o.put("moe.hash.idx", m32.last_moe["idx"])
            o.put("moe.hash.weights", m32.last_moe["weights"])
            o.put("moe.hash.tid2eid", tid)
            ov0 = m32.moe(0, U, tokm, dict(route_scale=1.0))
            o.put("moe.hash.out_scale1", ov0)

            # swiglu limit on layer 3 and on the hash layer 0, wide inputs so the clamp binds
            Ub = draw(3.0, stable_ovs=(dict(bias=bias, swiglu_limit=0.0), dict(bias=bias)))
            o.put("moe.sw.u", Ub)
            g, u = swiglu_stats(m32, 3, Ub, None)
            L = float(np.quantile(u.abs().numpy(), 0.5))
            st = dict(limit=L, up_hi=(u > L).float().mean().item(), up_lo=(u < -L).float().mean().item(),
                      gate_hi=(g > L).float().mean().item(), gate_lo=(g < -L).float().mean().item())
            print("moe swiglu stats", st)
            assert min(v for k, v in st.items() if k != 'limit') > 0.05
            sc["moe_sw_stats"] = st
            y_lim = m32.moe(3, Ub, tokm, dict(bias=bias, swiglu_limit=L))
            y_nolim = m32.moe(3, Ub, tokm, dict(bias=bias, swiglu_limit=0.0))
            sc["moe_sw_limit"] = L
            sc["moe_sw_limit_effect"] = rel(y_lim, y_nolim)
            print(f"moe swiglu: limit changes the output by {sc['moe_sw_limit_effect']:.3e}")
            o.put("moe.sw.out", y_lim)
            o.put("moe.sw.out_nolimit", y_nolim)
            m32.moe(3, Ub, tokm, dict(bias=bias, swiglu_limit=L))
            o.put("moe.sw.idx", m32.last_moe["idx"])
            o.put("moe.sw.weights", m32.last_moe["weights"])
            assert m32.last_moe["margin"] > MARGIN, m32.last_moe["margin"]
            # two wrong-clamp variants as reference, only to prove the stress config distinguishes them (the C++ test requires a gap)
            def clamp_variant(variant, Ub=Ub, L=L):
                orig = ref_layers.ref_expert

                def ex(x, w1, w3, w2, limit, w=None):
                    gate, up = ref_layers._act(x, w1) @ w1.T, ref_layers._act(x, w3) @ w3.T
                    if variant == "gate_both":
                        gate = torch.clamp(gate, min=-limit, max=limit); up = torch.clamp(up, min=-limit, max=limit)
                    elif variant == "up_hi_only":
                        up = torch.clamp(up, max=limit); gate = torch.clamp(gate, max=limit)
                    elif variant == "swapped":
                        gate, up = up, gate
                        up = torch.clamp(up, min=-limit, max=limit); gate = torch.clamp(gate, max=limit)
                    y = ref_layers._act(torch.nn.functional.silu(gate) * up, w2) @ w2.T
                    return y * w if w is not None else y
                ref_layers.ref_expert = ex
                try:
                    return m32.moe(3, Ub, tokm, dict(bias=bias, swiglu_limit=L))
                finally:
                    ref_layers.ref_expert = orig
            for v in ("gate_both", "up_hi_only", "swapped"):
                sc[f"moe_sw_variant_{v}_effect"] = rel(clamp_variant(v), y_lim)
            print("moe swiglu wrong-clamp variants vs correct:", {k: f"{v:.2e}" for k, v in sc.items() if k.startswith("moe_sw_variant")})

            # ---- the PRODUCTION swiglu_limit (10.0, model.py:605-607; Task 12.5): the tiny model's activations are ~1, so at L = 10 the clamp never fires on ordinary inputs.
            # Scale the (already normalised) input until a large share of the routed + shared gate / up pre-activations is beyond +-10 on every side, then record the
            # reference with and without the limit. The limit is NOT chosen from the data: it is the production constant, and the data is chosen to bind it.
            PROD_LIMIT = 10.0
            chosen = None
            for sc_in in (8.0, 16.0, 32.0, 64.0, 128.0, 256.0, 512.0, 1024.0):
                Up = draw(sc_in)
                gp, upv = swiglu_stats(m32, 3, Up, None)
                stp = dict(limit=PROD_LIMIT, input_scale=sc_in, up_hi=(upv > PROD_LIMIT).float().mean().item(), up_lo=(upv < -PROD_LIMIT).float().mean().item(),
                           gate_hi=(gp > PROD_LIMIT).float().mean().item(), gate_lo=(gp < -PROD_LIMIT).float().mean().item())
                print("moe production-limit candidate", stp)
                if min(stp["up_hi"], stp["up_lo"], stp["gate_hi"], stp["gate_lo"]) > 0.15:
                    chosen = (Up, stp)
                    break
            assert chosen, "no input scale binds the production limit on all four sides"
            Up, stp = chosen
            sc["moe_psw_stats"] = stp
            for k in ("up_hi", "up_lo", "gate_hi", "gate_lo", "input_scale"):
                sc["moe_psw_" + k] = stp[k]
            sc["moe_psw_limit"] = PROD_LIMIT
            o.put("moe.psw.u", Up)
            y_pl = m32.moe(3, Up, tokm, dict(bias=bias, swiglu_limit=PROD_LIMIT))
            y_pn = m32.moe(3, Up, tokm, dict(bias=bias, swiglu_limit=0.0))
            o.put("moe.psw.out", y_pl)
            o.put("moe.psw.out_nolimit", y_pn)
            m32.moe(3, Up, tokm, dict(bias=bias, swiglu_limit=PROD_LIMIT))
            o.put("moe.psw.idx", m32.last_moe["idx"])
            o.put("moe.psw.weights", m32.last_moe["weights"])
            assert m32.last_moe["margin"] > MARGIN, m32.last_moe["margin"]
            sc["moe_psw_limit_effect"] = rel(y_pl, y_pn)
            for v in ("gate_both", "up_hi_only", "swapped"):
                sc[f"moe_psw_variant_{v}_effect"] = rel(clamp_variant(v, Up, PROD_LIMIT), y_pl)
            print(f"moe production swiglu limit 10: input scale {stp['input_scale']}, limit changes the output by {sc['moe_psw_limit_effect']:.3e};",
                  "wrong-clamp variants:", {k: f"{v:.2e}" for k, v in sc.items() if k.startswith("moe_psw_variant")})
        finally:
            ref_layers.ACT_HOOK = None

        # cross-check the dtype-generic gate against ref_ops.moe_gate (the file the earlier tasks validated)
        x = U
        w_, i_ = ref_ops.moe_gate(x, m32._plain("layers.3.ffn.gate.weight"), m32._plain("layers.3.ffn.gate.bias"), "sqrtsoftplus", cfg["routed_scaling_factor"], 2)
        w2_, i2_, _ = ref_layers.ref_gate(x, m32._plain("layers.3.ffn.gate.weight"), m32._plain("layers.3.ffn.gate.bias"), None, None, cfg["routed_scaling_factor"], 2)
        assert torch.equal(i_, i2_) and torch.allclose(w_, w2_, atol=1e-6)
        sc["config"] = {k: cfg[k] for k in ("rms_norm_eps", "hc_eps", "swiglu_limit", "routed_scaling_factor", "num_experts_per_tok", "n_routed_experts")}
        o.write(out_dir, sc)
        print("wrote", out_dir / "model_fixtures.json")
        print(json.dumps({k: v for k, v in sc.items() if not isinstance(v, dict)}, indent=1))


if __name__ == "__main__":
    main()
