"""Independent float64 numpy reference of Qwen3.8-Flash-Next (HF qwen4_exp) for one sequence.

Transcribed from transformers src/transformers/models/qwen4_exp/modeling_qwen4_exp.py (main, 2026-11), class by class, and
run on the HF-layout checkpoint written by make_tiny_checkpoint.py. It deliberately shares nothing with the converter or the C++
graph: it reads the safetensors in the HF layout (grouped V heads, zero-centred gammas as stored, the fused index_qk_proj, the
PLE table as row shards), uses the token-by-token gated-delta recurrence (not the chunked form), selects QSA tokens per query
the way Qwen4ExpTextQSAIndexer._select_tokens does, and computes the n-gram hash with unbounded Python integers masked to 64
bits.

forward(ck_dir, tokens) -> dict(logits [T, V], layer_out [L, T, hc*d], margins)
"""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np

MASK64 = (1 << 64) - 1


def load_safetensors(ck: Path) -> dict[str, np.ndarray]:
    out = {}
    for f in sorted(ck.glob("*.safetensors")):
        raw = f.read_bytes()
        n = struct.unpack("<Q", raw[:8])[0]
        hdr = json.loads(raw[8:8 + n])
        base = 8 + n
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            buf = raw[base + a:base + b]
            if v["dtype"] == "BF16":
                x = (np.frombuffer(buf, dtype="<u2").astype(np.uint32) << 16).view(np.float32).astype(np.float64)
            elif v["dtype"] == "F32":
                x = np.frombuffer(buf, dtype="<f4").astype(np.float64)
            elif v["dtype"] == "I64":
                x = np.frombuffer(buf, dtype="<i8").copy()
            else:
                raise ValueError(v["dtype"])
            out[k] = x.reshape(v["shape"])
    return out


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20))))


def rms(x, eps):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)


def zc_norm(x, w, eps, group=None):
    """Qwen4ExpTextRMSNorm: x * rsqrt(mean(x^2) + eps) * (1 + w), optionally per group of `group` channels."""
    if group is not None:
        sh = x.shape
        x = rms(x.reshape(*sh[:-1], -1, group), eps).reshape(sh)
    else:
        x = rms(x, eps)
    return x * (1.0 + w)


def rotate_half(x):
    h = x.shape[-1] // 2
    return np.concatenate([-x[..., h:], x[..., :h]], axis=-1)


class Ref:
    def __init__(self, ck: Path):
        self.cfg = json.loads((ck / "config.json").read_text())
        self.tc = self.cfg["text_config"]
        self.w = load_safetensors(ck)
        tc = self.tc
        self.d, self.hc, self.eps = tc["hidden_size"], tc["hc_count"], tc["rms_norm_eps"]
        self.layer_types = ["indexed_attention" if t == "full_attention" else t for t in tc["layer_types"]]
        eos = tc["eos_token_id"]
        self.eos = eos[0] if isinstance(eos, list) else eos
        rp = tc["rope_parameters"]
        hd = tc["head_dim"]
        self.rot = int(hd * rp.get("partial_rotary_factor", 1.0))
        self.inv_freq = 1.0 / (rp["rope_theta"] ** (np.arange(0, self.rot, 2, dtype=np.float64) / self.rot))
        self.mrope_section = rp["mrope_section"]

    # ---------------- rope (text: the three mrope rows are equal, the recomposition is a no-op) ----------------
    def cos_sin(self, pos):
        """pos [T] (text: the three axes are equal) or [3, T] (t, h, w of an image). Qwen4MoeTextRotaryEmbedding.recomposition_frequencies: the
        interleaved M-RoPE takes frequency slots 1, 4, 7, .. (up to 3 * section[1]) from h, slots 2, 5, 8, .. (up to 3 * section[2]) from w, the rest from t."""
        pos = np.asarray(pos, dtype=np.float64)
        if pos.ndim == 1:
            pos = np.stack([pos, pos, pos])
        freqs = pos[:, :, None] * self.inv_freq[None, None, :]         # [3, T, rot/2]
        thw = freqs[0].copy()
        for dim, offset in ((1, 1), (2, 2)):
            length = self.mrope_section[dim] * 3
            thw[..., offset:length:3] = freqs[dim][..., offset:length:3]
        emb = np.concatenate([thw, thw], axis=-1)
        return np.cos(emb), np.sin(emb)

    def apply_rope(self, x, cos, sin):
        """x [T, H, dim] (or [T, dim]) with cos/sin [T, rot]: rotate the first rot dims (NEOX / rotate_half layout)."""
        r = cos.shape[-1]
        c = cos[:, None, :] if x.ndim == 3 else cos
        s = sin[:, None, :] if x.ndim == 3 else sin
        xr, xp = x[..., :r], x[..., r:]
        return np.concatenate([xr * c + rotate_half(xr) * s, xp], axis=-1)

    # ---------------- gated residual (Qwen4ExpTextGatedResidual) ----------------
    def gated_residual(self, R, p, use_combine=True):
        w = self.w
        Rn = zc_norm(R, w[p + "hc_norm.weight"], self.eps, group=self.d)
        mix = silu(Rn @ w[p + "input_mix_weight_down.weight"].T / self.hc)
        mix = sigmoid(mix @ w[p + "input_mix_weight_up.weight"].T)
        T = R.shape[0]
        x = (mix.reshape(T, self.hc, self.d) * Rn.reshape(T, self.hc, self.d)).mean(axis=1)
        if not use_combine:
            return x, None
        inj = 2.0 * sigmoid(Rn @ w[p + "block_inject_weight.weight"].T / self.hc)
        return x, inj

    @staticmethod
    def combine(R, y, inj):
        T, hc = inj.shape
        d = y.shape[-1]
        return R + (y[:, None, :] * inj[:, :, None]).reshape(T, hc * d)

    # ---------------- gated delta net (Qwen4ExpTextGatedDeltaNet, torch_recurrent_gated_delta_rule) ----------------
    def gdn(self, x, p):
        w, tc = self.w, self.tc
        T = x.shape[0]
        nk, nv, dk, dv = tc["linear_num_key_heads"], tc["linear_num_value_heads"], tc["linear_key_head_dim"], tc["linear_value_head_dim"]
        K = tc["linear_conv_kernel_dim"]
        q = p + "linear_attn."
        qkv = x @ w[q + "in_proj_qkv.weight"].T                       # [T, C]
        z = (x @ w[q + "in_proj_z.weight"].T).reshape(T, nv, dv)
        b = x @ w[q + "in_proj_b.weight"].T
        a = x @ w[q + "in_proj_a.weight"].T
        cw = w[q + "conv1d.weight"][:, 0, :]                          # [C, K]
        pad = np.concatenate([np.zeros((K - 1, qkv.shape[1])), qkv], axis=0)
        conv = np.stack([(pad[t:t + K] * cw.T).sum(axis=0) for t in range(T)])   # out[t] = sum_k w[k] x[t-(K-1)+k]
        conv = silu(conv)
        kd = nk * dk
        qh = conv[:, :kd].reshape(T, nk, dk)
        kh = conv[:, kd:2 * kd].reshape(T, nk, dk)
        vh = conv[:, 2 * kd:].reshape(T, nv, dv)
        beta = sigmoid(b)
        g = -np.exp(w[q + "A_log"]) * softplus(a + w[q + "dt_bias"])
        rep = nv // nk
        qh = np.repeat(qh, rep, axis=1)                                # repeat_interleave: v head j <- k head j // rep
        kh = np.repeat(kh, rep, axis=1)
        l2 = lambda t: t / np.sqrt((t * t).sum(-1, keepdims=True) + 1e-6)
        qh, kh = l2(qh) / np.sqrt(dk), l2(kh)
        S = np.zeros((nv, dk, dv))
        out = np.zeros((T, nv, dv))
        for t in range(T):
            S = S * np.exp(g[t])[:, None, None]
            kv_mem = (S * kh[t][:, :, None]).sum(axis=1)               # [nv, dv]
            delta = (vh[t] - kv_mem) * beta[t][:, None]
            S = S + kh[t][:, :, None] * delta[:, None, :]
            out[t] = (S * qh[t][:, :, None]).sum(axis=1)
        # Qwen4ExpTextRMSNormGated: plain (not zero-centred) weight, sigmoid gate
        o = rms(out, self.eps) * w[q + "norm.weight"] * sigmoid(z)
        return o.reshape(T, nv * dv) @ w[q + "out_proj.weight"].T

    # ---------------- QSA attention (Qwen4ExpTextAttention + Qwen4ExpTextQSAIndexer) ----------------
    def qsa_select(self, x, p, cos, sin, margins):
        w, tc = self.w, self.tc
        T = x.shape[0]
        H, D, r = tc["indexer_n_heads"], tc["indexer_head_dim"], tc["indexer_compress_ratio"]
        topk = tc["indexer_budget"] // r
        qk = x @ w[p + "self_attn.indexer.index_qk_proj.weight"].T
        qi = zc_norm(qk[:, :H * D].reshape(T, H, D), w[p + "self_attn.indexer.q_layernorm.weight"], self.eps)
        qi = self.apply_rope(qi, cos, sin)
        kraw = qk[:, H * D:]                                           # one key head, raw (cached raw)
        sel = np.zeros((T, T), dtype=bool)
        for i in range(T):
            visible = np.arange(i + 1)
            ncb = len(visible) // r
            chosen = []
            if ncb > 0:
                blocks = visible[:ncb * r].reshape(ncb, r)
                pooled = kraw[blocks].mean(axis=1)
                pooled = zc_norm(pooled, w[p + "self_attn.indexer.k_layernorm.weight"], self.eps)
                bc, bs = cos[blocks[:, 0]], sin[blocks[:, 0]]       # the group-start token's cos / sin (3-axis for an image)
                kb = self.apply_rope(pooled, bc, bs)
                scores = np.maximum(qi[i] @ kb.T, 0.0).sum(axis=0) / np.sqrt(D)      # [ncb]
                k = min(topk, ncb)
                order = np.argsort(-scores, kind="stable")
                if ncb > k:
                    margins.append(("qsa", float(scores[order[k - 1]] - scores[order[k]]) / (abs(scores[order[k - 1]]) + 1e-12)))
                chosen = blocks[order[:k]].ravel().tolist()
            tail = visible[ncb * r:].tolist()
            sel[i, chosen + tail] = True
        return sel

    def attention(self, x, p, pos, margins, qsa=True):
        w, tc = self.w, self.tc
        T = x.shape[0]
        H, KV, hd = tc["num_attention_heads"], tc["num_key_value_heads"], tc["head_dim"]
        cos, sin = self.cos_sin(pos) if not isinstance(pos, tuple) else pos
        causal = np.tril(np.ones((T, T), dtype=bool))
        mask = causal & self.qsa_select(x, p, cos, sin, margins) if qsa else causal
        qg = (x @ w[p + "self_attn.q_proj.weight"].T).reshape(T, H, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:].reshape(T, H * hd)
        q = zc_norm(q, w[p + "self_attn.q_norm.weight"], self.eps)
        k = zc_norm((x @ w[p + "self_attn.k_proj.weight"].T).reshape(T, KV, hd), w[p + "self_attn.k_norm.weight"], self.eps)
        v = (x @ w[p + "self_attn.v_proj.weight"].T).reshape(T, KV, hd)
        q, k = self.apply_rope(q, cos, sin), self.apply_rope(k, cos, sin)
        rep = H // KV
        k, v = np.repeat(k, rep, axis=1), np.repeat(v, rep, axis=1)  # repeat_kv: head h <- kv head h // rep
        out = np.zeros((T, H, hd))
        for h in range(H):
            s = q[:, h] @ k[:, h].T / np.sqrt(hd)
            s = np.where(mask, s, -np.inf)
            s = np.exp(s - s.max(axis=1, keepdims=True))
            s /= s.sum(axis=1, keepdims=True)
            out[:, h] = s @ v[:, h]
        o = out.reshape(T, H * hd) * sigmoid(gate)
        return o @ w[p + "self_attn.o_proj.weight"].T

    # ---------------- MoE (Qwen4ExpTextSparseMoeBlock) ----------------
    def moe(self, x, p, margins):
        w, tc = self.w, self.tc
        E, k = tc["num_experts"], tc["num_experts_per_tok"]
        logits = x @ w[p + "mlp.gate.weight"].T
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        out = np.zeros_like(x)
        gu, dn = w[p + "mlp.experts.gate_up_proj"], w[p + "mlp.experts.down_proj"]
        I = gu.shape[1] // 2
        for t in range(x.shape[0]):
            order = np.argsort(-probs[t], kind="stable")
            margins.append(("moe", float(probs[t, order[k - 1]] - probs[t, order[k]]) / probs[t, order[k - 1]]))
            top = order[:k]
            wts = probs[t, top] / probs[t, top].sum()                # norm_topk_prob
            for e, we in zip(top, wts):
                h = gu[e] @ x[t]
                out[t] += we * (dn[e] @ (silu(h[:I]) * h[I:]))
        sh = (silu(x @ w[p + "mlp.shared_expert.gate_proj.weight"].T) * (x @ w[p + "mlp.shared_expert.up_proj.weight"].T)) \
            @ w[p + "mlp.shared_expert.down_proj.weight"].T
        return out + sigmoid(x @ w[p + "mlp.shared_expert_gate.weight"].T) * sh

    # ---------------- n-gram embedding + PLE layer (Qwen4ExpTextNGramEmbedding, Qwen4ExpTextPLELayer) ----------------
    def ngram_rows(self, p, tokens, prev):
        """tokens: this call's ids; prev: the 2 cached previous ids (the reference initialises them to EOS)."""
        tc, w = self.tc, self.w
        n, hpn = tc["ngram_size"], tc["heads_per_ngram"]
        e = p + "ple.ple_embedding."
        mult = [int(v) for v in w[e + "layer_multipliers"]]
        sizes = [int(v) for v in w[e + "ngram_heads_vocab_sizes"]]
        offs = [int(v) for v in w[e + "ngram_heads_offsets"]]
        hist = list(prev) + list(tokens)
        L = len(hist)
        # _shift_right_ignore_eos: the shifted id at position t is valid iff it lies in the same EOS-delimited segment
        prev_eos = [-1] * L
        last = -1
        for t in range(L):
            prev_eos[t] = last                    # the latest EOS strictly before t
            if hist[t] == self.eos:
                last = t

        def shifted(t, s):
            if s == 0:
                return hist[t]
            seg_start = prev_eos[t] + 1
            return hist[t - s] if (t - s >= 0 and t - seg_start >= s) else self.eos

        rows = []
        for t in range(len(prev), L):
            sh = [shifted(t, s) for s in range(n)]
            row = []
            for order in range(2, n + 1):
                mix = (sh[0] * mult[0]) & MASK64
                for j in range(1, order):
                    mix ^= (sh[j] * mult[j]) & MASK64
                # torch.remainder on int64: the product never exceeds 2^63 by construction (multiplier < 2^63 / vocab)
                for hh in range(hpn):
                    h = (order - 2) * hpn + hh
                    row.append(mix % sizes[h] + offs[h])
            rows.append(row)
        return np.array(rows, dtype=np.int64)

    def ple(self, R, p, tokens):
        w, tc = self.w, self.tc
        d, hc = self.d, self.hc
        T = R.shape[0]
        e = p + "ple.ple_embedding."
        nparts = tc["split_ngram_parts"]
        table = np.concatenate([w[e + f"ngram_embedding.shard_{k}.weight"] for k in range(nparts)], axis=0)
        rows = self.ngram_rows(p, tokens, [self.eos] * (tc["ngram_size"] - 1))
        emb = table[rows].reshape(T, -1)                                # heads flattened in order
        key = zc_norm(emb @ w[p + "ple.key_proj.weight"].T, w[p + "ple.norm_key.weight"], self.eps, group=d).reshape(T, hc, d)
        value = emb @ w[p + "ple.value_proj.weight"].T
        qry = zc_norm(R, w[p + "ple.norm_query.weight"], self.eps, group=d).reshape(T, hc, d)
        gate = (key * qry).sum(-1, keepdims=True) / np.sqrt(d)
        gate = np.sqrt(np.maximum(np.abs(gate), 1e-6)) * np.sign(gate)
        gv = (sigmoid(gate) * value[:, None, :]).reshape(T, hc * d)
        gvn = zc_norm(gv, w[p + "ple.norm_conv.weight"], self.eps, group=d)
        K, dil = tc["ple_conv_kernel_size"], tc["ngram_size"]
        hist = (K - 1) * dil
        cw = w[p + "ple.conv1d.weight"][:, 0, :]                       # [C, K], dilation = ngram_size
        pad = np.concatenate([np.zeros((hist, gvn.shape[1])), gvn], axis=0)
        conv = np.stack([sum(cw[:, k] * pad[t + k * dil] for k in range(K)) for t in range(T)])
        return gv + silu(conv)

    # ---------------- the model ----------------
    def rope_index(self, T, spans):
        """Qwen4MoeModel.get_rope_index for one sequence: text runs advance one position per token; an image of merged grid (h, w) starting at
        sequence index `start` takes t = current, h = current + row, w = current + col, and advances the position by max(h, w). -> [3, T]"""
        pos = np.zeros((3, T), dtype=np.int64)
        cur, i = 0, 0
        for start, h, w in sorted(spans):
            n = start - i
            pos[:, i:start] = (np.arange(n) + cur)[None, :]
            cur += n
            rows, cols = np.divmod(np.arange(h * w), w)
            pos[0, start:start + h * w] = cur
            pos[1, start:start + h * w] = cur + rows
            pos[2, start:start + h * w] = cur + cols
            cur += max(h, w)
            i = start + h * w
        pos[:, i:] = (np.arange(T - i) + cur)[None, :]
        return pos

    def forward(self, tokens, qsa=True, mm=None):
        """mm = {"spans": [(start, h, w)], "embeds": [n_image_tokens, d]}: the tokens at the spans are the image placeholder id (hashed by the n-gram
        layer), their embeddings are replaced by `embeds` (the vision tower output), and the rope positions follow rope_index."""
        w, tc = self.w, self.tc
        tokens = list(tokens)
        T = len(tokens)
        pos = np.arange(T)
        margins = []
        x = w["model.language_model.embed_tokens.weight"][tokens]
        if mm is not None:
            pos = self.rope_index(T, mm["spans"])
            x = x.copy()
            k = 0
            for start, h, ww in sorted(mm["spans"]):
                x[start:start + h * ww] = mm["embeds"][k:k + h * ww]
                k += h * ww
        R = np.tile(x, (1, self.hc))                                  # hidden_states.repeat(1, 1, hc_count)
        ple_layers = [i - 1 for i in tc.get("ple_layer_ids") or []]
        layer_out = []
        for il, lt in enumerate(self.layer_types):
            p = f"model.language_model.layers.{il}."
            if il in ple_layers:
                R = R + self.ple(R, p, tokens)
            h, inj = self.gated_residual(R, p + "attn_hyper_connection.")
            y = self.gdn(h, p) if lt == "linear_attention" else self.attention(h, p, pos, margins, qsa=qsa)
            R = self.combine(R, y, inj)
            h, inj = self.gated_residual(R, p + "mlp_hyper_connection.")
            R = self.combine(R, self.moe(h, p, margins), inj)
            layer_out.append(R.copy())
        h, _ = self.gated_residual(R, "model.language_model.hyper_connection_mixer.", use_combine=False)
        logits = h @ w["lm_head.weight"].T
        return {"logits": logits, "layer_out": np.stack(layer_out), "margins": margins}

    # ---------------- the NextN / MTP head (mtp.* of the checkpoint; formulation of llama.cpp PR #27836 / #28243) ----------------
    def mtp_forward(self, tokens, R_wide):
        """Row j consumes the target's WIDE residual R_j (the output of the last layer, before the head mixer) and the token t_{j+1}, and predicts
        t_{j+2}. One trunk-shaped block (dense attention over rows 0..j of the draft window, MoE) in between.
        Returns {"logits": [T-1, V], "R": [T-1, hc * d]} (R is what a chained second draft step would consume)."""
        w = self.w
        tokens = list(tokens)
        n = len(tokens) - 1
        d, hc = self.d, self.hc
        emb = w["model.language_model.embed_tokens.weight"][tokens[1:]]
        e = zc_norm(emb, w["mtp.pre_fc_norm_embedding.weight"], self.eps)                       # [n, d]
        h = zc_norm(R_wide[:n], w["mtp.pre_fc_norm_hidden.weight"], self.eps, group=d)          # [n, hc * d], per stream
        # eh_proj = [fc_embedding | fc_hidden] applied to every stream: stream c <- W_e e + W_h h_c
        R = (e @ w["mtp.fc_embedding.weight"].T)[:, None, :] + h.reshape(n, hc, d) @ w["mtp.fc_hidden.weight"].T
        R = R.reshape(n, hc * d)
        p = "mtp.layers.0."
        margins = []
        x, inj = self.gated_residual(R, p + "attn_hyper_connection.")
        R = self.combine(R, self.attention(x, p, np.arange(n), margins, qsa=False), inj)
        x, inj = self.gated_residual(R, p + "mlp_hyper_connection.")
        R = self.combine(R, self.moe(x, p, margins), inj)
        x, _ = self.gated_residual(R, "mtp.hyper_connection_mixer.", use_combine=False)
        return {"logits": x @ w["lm_head.weight"].T, "R": R, "margins": margins}
