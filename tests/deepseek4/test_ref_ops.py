"""Invariant tests for the pure-PyTorch DeepSeek V4 stand-ins in ref_ops.py."""
import math
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ref_ops  # noqa: E402

torch.manual_seed(0)


def test_sinkhorn_rows_cols_sum_to_one():
    hc = 4
    scale = torch.tensor([0.7, 1.3, 0.9])
    base = torch.randn((2 + hc) * hc) * 0.5
    # realistic logit scale at the checkpoint's 20 iterations: rows and columns both within 1e-5
    mixes = torch.randn(2, 5, (2 + hc) * hc) * 0.3
    pre, post, comb = ref_ops.hc_split_sinkhorn(mixes, hc, 20, 1e-6, hc_scale=scale, hc_base=base)
    assert pre.shape == (2, 5, hc) and post.shape == (2, 5, hc) and comb.shape == (2, 5, hc, hc)
    assert torch.allclose(comb.sum(-1), torch.ones(2, 5, hc), atol=1e-5)
    assert torch.allclose(comb.sum(-2), torch.ones(2, 5, hc), atol=1e-5)
    assert (post >= 0).all() and (post <= 2).all()
    assert (pre > 1e-6).all()
    # large logits: the kernel ends on a column step, so columns are tight at 20 iterations
    # (rows are only ~2e-2 off there, a property of the reference, not a bug); rows converge with more iterations
    big = torch.randn(2, 5, (2 + hc) * hc) * 3
    _, _, c20 = ref_ops.hc_split_sinkhorn(big, hc, 20, 1e-6, hc_scale=scale, hc_base=base)
    assert torch.allclose(c20.sum(-2), torch.ones(2, 5, hc), atol=1e-5)
    _, _, c200 = ref_ops.hc_split_sinkhorn(big, hc, 200, 1e-6, hc_scale=scale, hc_base=base)
    assert torch.allclose(c200.sum(-1), torch.ones(2, 5, hc), atol=1e-5)


def _sinkhorn_plain(mixes, scale, base, hc, iters, eps):
    """Independent plain-Python version of kernel.py:371-439 (lists and math only, no torch ops)."""
    import math
    sig = lambda v: 1.0 / (1.0 + math.exp(-v))
    pre = [sig(mixes[j] * scale[0] + base[j]) + eps for j in range(hc)]
    post = [2 * sig(mixes[hc + j] * scale[1] + base[hc + j]) for j in range(hc)]
    c = [[mixes[2 * hc + r * hc + k] * scale[2] + base[2 * hc + r * hc + k] for k in range(hc)] for r in range(hc)]
    for r in range(hc):  # row softmax + eps
        m = max(c[r])
        e = [math.exp(v - m) for v in c[r]]
        c[r] = [v / sum(e) + eps for v in e]
    cs = [sum(c[r][k] for r in range(hc)) for k in range(hc)]  # column step
    c = [[c[r][k] / (cs[k] + eps) for k in range(hc)] for r in range(hc)]
    for _ in range(iters - 1):
        rs = [sum(row) for row in c]  # row step
        c = [[c[r][k] / (rs[r] + eps) for k in range(hc)] for r in range(hc)]
        cs = [sum(c[r][k] for r in range(hc)) for k in range(hc)]  # column step
        c = [[c[r][k] / (cs[k] + eps) for k in range(hc)] for r in range(hc)]
    return pre, post, c


def test_sinkhorn_golden_small():
    # hc_mult=2, 2 iterations, eps=1e-2 (large so eps placement is visible at 1e-6): one softmax+column step,
    # then exactly one row+column round. Expected values come from the plain-Python loop above,
    # and the comb values are also pinned as hard-coded literals (computed once from that loop).
    hc, iters, eps = 2, 2, 1e-2
    mixes = [0.5, -1.0, 0.25, 1.5, 2.0, -0.5, 0.75, 1.0]
    scale = [0.8, 1.2, 1.5]
    base = [0.1, -0.2, 0.3, 0.05, 0.4, -0.3, 0.2, -0.1]
    pre, post, comb = ref_ops.hc_split_sinkhorn(torch.tensor(mixes, dtype=torch.float64).float(), hc, iters, eps,
                                                hc_scale=torch.tensor(scale), hc_base=torch.tensor(base))
    wp, wq, wc = _sinkhorn_plain(mixes, scale, base, hc, iters, eps)
    assert torch.allclose(pre, torch.tensor(wp), atol=1e-6)
    assert torch.allclose(post, torch.tensor(wq), atol=1e-6)
    assert torch.allclose(comb, torch.tensor(wc), atol=1e-6)
    GOLD = [[0.77821453, 0.06726522], [0.21343697, 0.92024061]]
    assert torch.allclose(comb, torch.tensor(GOLD), atol=1e-6)


def _dense_ref(q, kv, mask, sink, scale):
    # q [b,s,h,d], kv [b,n,d], mask [b,s,n] bool, sink [h]
    sc = torch.einsum("bshd,bnd->bshn", q, kv) * scale
    sc = sc.masked_fill(~mask[:, :, None, :], float("-inf"))
    sink_col = sink.view(1, 1, -1, 1).expand(q.size(0), q.size(1), -1, 1)
    full = torch.cat([sc, sink_col], dim=-1)
    p = full.softmax(-1)[..., :-1]
    return torch.einsum("bshn,bnd->bshd", p, kv)


def test_sparse_attn_equals_dense_with_mask():
    b, s, h, d, n = 2, 6, 3, 16, 20
    q = torch.randn(b, s, h, d)
    kv = torch.randn(b, n, d)
    sink = torch.randn(h)
    scale = d ** -0.5
    window_idx = torch.full((b, s, 4), -1, dtype=torch.int32)
    topk_idx = torch.full((b, s, 3), -1, dtype=torch.int32)
    mask = torch.zeros(b, s, n, dtype=torch.bool)
    for bi in range(b):
        for si in range(s):
            w = torch.arange(max(0, si - 3), si + 1)
            window_idx[bi, si, : len(w)] = w.int()
            mask[bi, si, w] = True
            t = torch.randperm(n - 8)[:2] + 8  # compressed region, disjoint from window
            topk_idx[bi, si, :2] = t.int()      # one -1 pad left over
            mask[bi, si, t] = True
    out = ref_ops.sparse_attn(q, kv, window_idx, topk_idx, sink, scale)
    assert torch.allclose(out, _dense_ref(q, kv, mask, sink, scale), atol=1e-5, rtol=1e-5)
    # the sink must matter: a strongly negative vs positive sink changes the output
    out2 = ref_ops.sparse_attn(q, kv, window_idx, topk_idx, sink + 5.0, scale)
    assert not torch.allclose(out, out2, atol=1e-3)


def _naive_pool(x, wkv, wgate, ape, ratio, overlap):
    s, d_in = x.shape
    coff = 2 if overlap else 1
    d = wkv.shape[0] // coff
    kv = x @ wkv.T
    sc = x @ wgate.T
    nblk = s // ratio
    out = torch.zeros(nblk, d)
    for i in range(nblk):
        rows = range(i * ratio, (i + 1) * ratio)
        cur_kv = torch.stack([kv[r, d:] if overlap else kv[r] for r in rows])
        cur_sc = torch.stack([sc[r, d:] if overlap else sc[r] for r in rows]) + (ape[:, d:] if overlap else ape)
        if overlap:
            if i == 0:
                prev_kv = torch.zeros(ratio, d)
                prev_sc = torch.full((ratio, d), float("-inf"))
            else:
                prows = range((i - 1) * ratio, i * ratio)
                prev_kv = torch.stack([kv[r, :d] for r in prows])
                prev_sc = torch.stack([sc[r, :d] for r in prows]) + ape[:, :d]
            all_kv = torch.cat([prev_kv, cur_kv])
            all_sc = torch.cat([prev_sc, cur_sc])
        else:
            all_kv, all_sc = cur_kv, cur_sc
        for c in range(d):
            w = torch.softmax(all_sc[:, c], dim=0)
            out[i, c] = (w * all_kv[:, c]).sum()
    return out


@pytest.mark.parametrize("ratio,overlap", [(4, True), (128, False)])
def test_compressor_matches_naive_pool_loop(ratio, overlap):
    dim, d = 24, 8
    coff = 2 if overlap else 1
    s = ratio * 3 + (ratio // 2)  # leaves a remainder that must be dropped
    x = torch.randn(1, s, dim)
    wkv = torch.randn(coff * d, dim) * 0.3
    wgate = torch.randn(coff * d, dim) * 0.3
    ape = torch.randn(ratio, coff * d) * 0.3
    got = ref_ops.compressor(x, wkv, wgate, ape, ratio, overlap)
    assert got.shape == (1, 3, d)
    want = _naive_pool(x[0], wkv, wgate, ape, ratio, overlap)
    assert torch.allclose(got[0], want, atol=1e-5, rtol=1e-5)


def test_dequant_fp4_known_vectors():
    # nibble table: 0..7 -> 0,.5,1,1.5,2,3,4,6 ; 8..15 -> -0.0,-.5,-1,-1.5,-2,-3,-4,-6
    # byte layout: low nibble = element 2k, high nibble = element 2k+1
    # 8 bytes = 16 elements = one scale block, so block=16 here (the real checkpoint uses 32)
    packed = torch.tensor([[0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE]], dtype=torch.uint8)
    want = torch.tensor([[0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                          -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]]) * 2.0
    for scales, kw in [(torch.tensor([[2.0]]), {}),
                       (torch.tensor([[128]], dtype=torch.uint8), {"scale_is_ue8m0": True})]:
        out = ref_ops.dequant_fp4(packed, scales, block=16, **kw)
        assert torch.equal(out, want)
        # torch.equal treats -0.0 == 0.0, so check the sign bit of the code-8 element explicitly
        assert torch.signbit(out[0, 8]) and not torch.signbit(out[0, 0])
    if hasattr(torch, "float8_e8m0fnu"):
        sc = torch.tensor([[2.0]]).to(torch.float8_e8m0fnu)
        assert torch.equal(ref_ops.dequant_fp4(packed, sc, block=16), want)


def test_dequant_fp8_block_scales():
    w = torch.arange(16, dtype=torch.float32).view(4, 4)
    s = torch.tensor([[1.0, 2.0], [4.0, 8.0]])
    out = ref_ops.dequant_fp8(w, s, block=2)
    want = torch.tensor([[0, 1, 4, 6], [4, 5, 12, 14], [32, 36, 80, 88], [48, 52, 112, 120]], dtype=torch.float32)
    assert torch.equal(out, want)


def test_moe_gate_semantics():
    n, dim, ne, k = 5, 16, 12, 3
    x = torch.randn(n, dim)
    w = torch.randn(ne, dim)
    bias = torch.randn(ne) * 5  # big bias: selection must follow bias, weights must not
    wt, idx = ref_ops.moe_gate(x, w, bias, "sqrtsoftplus", 1.5, k)
    raw = torch.nn.functional.softplus(x @ w.T).sqrt()
    assert torch.equal(idx, (raw + bias).topk(k, -1)[1])
    g = raw.gather(1, idx)
    assert torch.allclose(wt, g / g.sum(-1, keepdim=True) * 1.5, atol=1e-6)
    # hash routing: indices come from the table, weights from the scores
    tid2eid = torch.randint(0, ne, (100, k), dtype=torch.int32)
    tok = torch.randint(0, 100, (n,))
    wt2, idx2 = ref_ops.moe_gate(x, w, None, "sqrtsoftplus", 1.5, k, tid2eid=tid2eid, tok=tok)
    assert torch.equal(idx2, tid2eid[tok].long())
    g2 = raw.gather(1, idx2)
    assert torch.allclose(wt2, g2 / g2.sum(-1, keepdim=True) * 1.5, atol=1e-6)


def test_indexer_scores_relu_weighted_sum():
    b, s, h, d, t = 1, 3, 4, 8, 6
    q = torch.randn(b, s, h, d)
    k = torch.randn(b, t, d)
    w = torch.randn(b, s, h)
    got = ref_ops.indexer_scores(q, k, w)
    want = torch.zeros(b, s, t)
    for si in range(s):
        for ti in range(t):
            want[0, si, ti] = sum(max(0.0, float(q[0, si, hi] @ k[0, ti])) * float(w[0, si, hi]) for hi in range(h))
    assert torch.allclose(got, want, atol=1e-5)


def test_route_bias_override_applies_without_checkpoint_bias():
    """A bias override must reach the gate even when the checkpoint layer has no gate.bias (it used to be dropped)."""
    import ref_layers
    b = torch.tensor([0.0, 5.0, 0.0])
    assert ref_layers.route_bias({"bias": b}, None) is b
    assert ref_layers.route_bias({}, None) is None
    ck = torch.tensor([1.0, 0.0, 0.0])
    assert ref_layers.route_bias({}, ck) is ck and ref_layers.route_bias({"bias": b}, ck) is b
    x, w = torch.zeros(1, 4), torch.zeros(3, 4)          # equal scores: only the bias decides the selected expert
    _, idx, _ = ref_layers.ref_gate(x, w, ref_layers.route_bias({"bias": b}, None), None, None, 1.0, 1)
    assert idx.item() == 1
