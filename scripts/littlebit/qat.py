#!/usr/bin/env python3
"""LittleBit quantization-aware training (QAT) with knowledge distillation, and export to GGUF.

Clean-room implementation from arXiv 2506.13771 (Sec. 3.1-3.3, Sec. 4.1 "Training Details",
Appendix B.2, Appendix G). The CC BY-NC 4.0 reference code was not read or copied.
Format of the exported file: docs/littlebit/format.md. Recipe and what the paper leaves open:
docs/littlebit/qat.md.

What trains: for every factored linear, the F32 latent factors U (d_out x r) and V (d_in x r) and
the scales h, g, l of the primary path and of the residual path. The forward uses sign(U), sign(V)
(SmoothSign: exact sign forward, derivative of tanh(kx) backward, k = 100). Everything else
(embeddings, norms, the tied output head) is frozen.

Loss (Eq. 11): L = KL(teacher || student) on the output distribution + lam * MSE of the hidden
states of every decoder layer, lam = 10. Teacher = the dense model.

    qat.py train  --hf DIR --dense-gguf model-f16.gguf --text train.txt --bpw 1.0 --out run/
    qat.py export --ckpt run/factors.pt --dense-gguf model-f16.gguf --out model-lb-qat.gguf

The init reads the dense linears from the GGUF that the converter also reads, so step 0 is the
same Dual-SVID start as scripts/littlebit/convert_gguf.py.
"""
import argparse
import functools
import json
import math
import os
import re
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import littlebit as lb  # noqa: E402
import act_offload as ao  # noqa: E402
import fused_losses as fl  # noqa: E402
import gsq_rco as gr  # noqa: E402
import qat_opt as qo  # noqa: E402
import quest_hadamard as qh  # noqa: E402
import teacher as teacher_mod  # noqa: E402
import act_quant as aq  # noqa: E402

if __name__ == "__main__":  # qat_moe.py imports `qat`: hand it this module, not a second copy of the classes
    sys.modules.setdefault("qat", sys.modules[__name__])

SMOOTHSIGN_K = 100.0  # Sec. 4.1 and Appendix B.2


class SmoothSign(torch.autograd.Function):
    """Forward sign(x) (x >= 0 -> +1, the packing convention of littlebit.pack_signs).

    Backward: d/dx tanh(kx) = k (1 - tanh(kx)^2) (Appendix B.2, Fig. 8b).
    """

    @staticmethod
    def forward(ctx, x, k):
        ctx.save_for_backward(x)
        ctx.k = float(k)
        out = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x))
        return out if x.dtype in (torch.float32, torch.float64) else out.float()  # bf16 sign parameters (ED)

    @staticmethod
    def backward(ctx, grad):
        if ctx.k == 0.0:
            # straight-through (k = 0 marks a sign parameter that holds +-1, the latent-free ED rule): the
            # tanh derivative at |x| = 1 is 0 (k = 100), so the SmoothSign gradient would be dead; the clipped
            # identity STE (pass where |x| <= 1) is what arXiv 2610.34566 uses and is 1 everywhere on +-1
            (x,) = ctx.saved_tensors
            return grad * (x.abs() <= 1.0).to(grad.dtype), None
        (x,) = ctx.saved_tensors
        t = torch.tanh(ctx.k * x)
        return grad * (ctx.k * (1.0 - t * t)), None


def _f16(t):
    return t.to(torch.float16).to(t.dtype)


class LBLinear(nn.Module):
    """One LittleBit linear in training form: Y = sum over paths ((((X g) sign(V)) l) sign(U)^T) h."""

    def __init__(self, paths, k=SMOOTHSIGN_K, act_bits=16, latent_dtype=torch.float32):
        super().__init__()
        self.k = k
        self.noise_scale = 0.0
        self.trust_radius = 0.0
        aq.qmax_for(act_bits)  # ValueError for an unsupported precision
        self.act_bits = act_bits  # W1Ax: per-token absmax rounding of the two GEMM inputs (act_quant.py); 16 = none
        self.prefixes = []
        for prefix, p in paths:
            self.prefixes.append(prefix)
            for name in ("u", "v", "h", "g", "l"):
                src = p[name + "_lat"] if name in ("u", "v") else p[name]
                # contiguous: the SVD factors can be transposed views, and DDP needs equal strides on all ranks.
                # Scales (h, g, l) always remain float32 (~0.4% of params) to avoid bf16 ULP dead-zones.
                pdt = latent_dtype if name in ("u", "v") else torch.float32
                t = torch.as_tensor(np.ascontiguousarray(src), dtype=pdt).clone()
                setattr(self, f"{prefix}_{name}", nn.Parameter(t))

    @classmethod
    def from_dense(cls, w, rank, residual=True, k=SMOOTHSIGN_K, act_bits=16, init_device="cpu",
                   latent_dtype=torch.float32):
        w = w.detach().cpu().numpy() if isinstance(w, torch.Tensor) else np.asarray(w)
        f = lb.factorize(w.astype(np.float32), rank, residual=residual, latent=True, device=init_device)
        paths = [("pri", f)]
        if residual:
            paths.append(("res", f["res"]))
        return cls(paths, k=k, act_bits=act_bits, latent_dtype=latent_dtype)

    def _act(self, t):
        """Activation rounding with a straight-through gradient, in float32 whatever the autocast dtype."""
        if self.act_bits == 16:
            return t
        return aq.quantize_torch(t.float(), self.act_bits).to(t.dtype)

    def _path(self, prefix, x, round_scales):
        u_raw = getattr(self, f"{prefix}_u")
        v_raw = getattr(self, f"{prefix}_v")
        if self.training and not round_scales and self.trust_radius > 0.0:
            u = qh.QuestTrustSign.apply(u_raw, self.k, self.noise_scale, self.trust_radius)
            v = qh.QuestTrustSign.apply(v_raw, self.k, self.noise_scale, self.trust_radius)
        elif self.noise_scale > 0.0 and self.training and not round_scales:
            u = gr.GsqBinarySign.apply(u_raw, self.k, self.noise_scale)
            v = gr.GsqBinarySign.apply(v_raw, self.k, self.noise_scale)
        else:
            u = SmoothSign.apply(u_raw, self.k)
            v = SmoothSign.apply(v_raw, self.k)
        h, g, l = (getattr(self, f"{prefix}_{n}") for n in ("h", "g", "l"))
        if round_scales:
            h, g, l = _f16(h), _f16(g), _f16(l)
        a = self._act(x * g) @ v
        return (self._act(a * l) @ u.t()) * h

    def forward(self, x, round_scales=False):
        y = None
        for prefix in self.prefixes:
            yp = self._path(prefix, x, round_scales)
            y = yp if y is None else y + yp
        return y

    def forward_f16_scales(self, x):
        """The forward of the exported model: scales rounded to the F16 that the GGUF stores."""
        return self.forward(x, round_scales=True)

    def export_factors(self):
        """Factors in the littlebit.factorize layout (signs from the latent factors)."""

        def path(prefix):
            def get(n):
                return getattr(self, f"{prefix}_{n}").detach().float().cpu().numpy()

            return {
                "u_sign": lb._sign(get("u")),
                "v_sign": lb._sign(get("v")),
                "h": get("h").astype(np.float16).astype(np.float32),
                "g": get("g").astype(np.float16).astype(np.float32),
                "l": get("l").astype(np.float16).astype(np.float32),
            }

        f = path("pri")
        if "res" in self.prefixes:
            f["res"] = path("res")
        return f


def enable_grad_checkpointing(model, distributed=False):
    """Gradient checkpointing for a student whose embedding is frozen. The checkpointed block sees an input without grad, so
    the reentrant variant returns no gradient to the factors inside (and backward fails with 'does not require grad'):
    use the non-reentrant variant and make the embedding output require grad."""
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()


def distill_loss(s_logits, s_hidden, t_logits, t_hidden, lam=10.0, normalization="paper",
                 loss_type="kl", jsd_beta=0.5, skew_alpha=0.1, mse_mode="raw"):
    """KD loss for LittleBit QAT. `lam` weights the hidden-state MSE.

    Supports `loss_type` in `kl | rkl | jsd | skew_fkl | skew_rkl` (via `fused_losses.py`)
    and `mse_mode` in `raw` (element-mean per layer) or `relative` (RMS-normalized per layer).
    """
    if normalization not in ("official", "paper"):
        raise ValueError(f"unknown loss normalization {normalization!r}")
    if mse_mode not in ("raw", "relative"):
        raise ValueError(f"mse_mode must be 'raw' or 'relative', got {mse_mode!r}")

    if loss_type == "kl":
        s_lp = F.log_softmax(s_logits.float(), dim=-1)
        t_lp = F.log_softmax(t_logits.float(), dim=-1)
        if normalization == "official":
            kl = F.kl_div(s_lp, t_lp.exp(), reduction="batchmean")
        else:
            kl = (t_lp.exp() * (t_lp - s_lp)).sum(-1).mean()
    else:
        red = "batchmean" if normalization == "official" else "mean"
        kl = fl.full_vocab_divergence_loss(
            s_logits, t_logits, loss_type=loss_type, jsd_beta=jsd_beta, skew_alpha=skew_alpha, reduction=red,
        )

    if mse_mode == "relative":
        layer_mses = [
            torch.mean((a.float() - b.float()) ** 2) / torch.mean(b.float() ** 2).clamp_min(1e-6)
            for a, b in zip(s_hidden, t_hidden)
        ]
    else:
        layer_mses = [torch.mean((a.float() - b.float()) ** 2) for a, b in zip(s_hidden, t_hidden)]

    mse = sum(layer_mses) if normalization == "official" else torch.stack(layer_mses).mean()
    return kl + lam * mse, {"kl": kl.detach(), "mse": mse.detach()}


# HF module path -> ggml tensor name (convert_hf_to_gguf naming, qwen2/qwen3/llama families)
_HF_TO_GGML = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def ggml_name(hf_module_name):
    m = re.match(r"^model\.layers\.(\d+)\.(.+)$", hf_module_name)
    if not m or m.group(2) not in _HF_TO_GGML:
        return None
    return f"blk.{m.group(1)}.{_HF_TO_GGML[m.group(2)]}.weight"


def _read_dense_linears(gguf_path):
    import gguf

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from convert_gguf import DEFAULT_PATTERN, _dequantize

    rx = re.compile(DEFAULT_PATTERN)
    out = {}
    for t in gguf.GGUFReader(gguf_path).tensors:
        if rx.match(t.name) and len(t.shape) == 2:
            out[t.name] = _dequantize(t).reshape(tuple(int(x) for x in reversed(t.shape)))
    return out


def _layer_idx_from_ggml(gname: str) -> int | None:
    m = re.match(r"^blk\.(\d+)\.", gname)
    return int(m.group(1)) if m else None


def littlebitify(model, dense, bpw, residual=True, log=print, act_bits=16, init_device="cpu",
                 latent_dtype=torch.float32, bpw_schedule=None):
    """Replace every matched nn.Linear of an HF model by an LBLinear initialised from `dense`
    (ggml name -> float32 [d_out, d_in]). Returns {ggml name: LBLinear}."""
    table = {}
    for name, mod in list(model.named_modules()):
        gname = ggml_name(name)
        if gname is None or not isinstance(mod, nn.Linear):
            continue
        if mod.bias is not None:
            raise ValueError(f"{name}: bias is not supported")
        w = dense[gname]
        if tuple(w.shape) != tuple(mod.weight.shape):
            raise ValueError(f"{gname}: GGUF shape {w.shape} != HF {tuple(mod.weight.shape)}")
        layer_idx = _layer_idx_from_ggml(gname)
        layer_bpw = bpw_schedule.get(layer_idx, bpw) if (bpw_schedule and layer_idx is not None) else bpw
        r = lb.rank_for_bpw(layer_bpw, w.shape[0], w.shape[1], residual=residual)
        t0 = time.time()
        lbl = LBLinear.from_dense(w, r, residual=residual, act_bits=act_bits,
                                  init_device=init_device, latent_dtype=latent_dtype)
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child, lbl)
        table[gname] = lbl
        log(f"{gname}: {w.shape[0]}x{w.shape[1]} bpw {layer_bpw:g} rank {r} ({time.time() - t0:.1f}s)")
    if len(table) != len(dense):
        missing = sorted(set(dense) - set(table))
        raise ValueError(f"{len(missing)} dense linears not matched to HF modules, e.g. {missing[:3]}")
    return table


def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_factors(table, path, meta):
    _atomic_save({"meta": meta, "linears": {n: m.state_dict() for n, m in table.items()}}, path)


def _table_from_linears(linears, act_bits=16):
    table = {}
    for name, sd in linears.items():
        prefixes = sorted({k.split("_")[0] for k in sd}, key=lambda p: p != "pri")
        paths = []
        for p in prefixes:
            paths.append((p, {"u_lat": sd[f"{p}_u"].numpy(), "v_lat": sd[f"{p}_v"].numpy(),
                              "h": sd[f"{p}_h"].numpy(), "g": sd[f"{p}_g"].numpy(), "l": sd[f"{p}_l"].numpy()}))
        if paths[0][1]["u_lat"].ndim == 3:  # a stack of per-expert factors (Granite MoE, qat_moe.py)
            import qat_moe

            table[name] = qat_moe.stack_from_paths(paths)
        else:
            table[name] = LBLinear(paths, act_bits=act_bits)
    return table


def load_factor_table(path):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    return ck["meta"], _table_from_linears(ck["linears"], act_bits=ck["meta"].get("act_bits", 16))


def install_table(model, table):
    """Put the LBLinears of `table` (ggml name -> LBLinear) in place of the matching HF modules."""
    for name, _ in list(model.named_modules()):
        g = ggml_name(name)
        if g in table:
            parent, _, child = name.rpartition(".")
            setattr(model.get_submodule(parent), child, table[g])
    import qat_moe

    qat_moe.install_experts(model, table)  # no-op unless the model has MoE blocks


def export(ckpt, dense_gguf, out, log=print):
    from convert_gguf import convert

    meta, table = load_factor_table(ckpt)
    used = set()

    def factors_for(name):
        if name not in table:
            raise KeyError(f"{name} matched the factoring pattern but is not in the checkpoint")
        used.add(name)
        return table[name].export_factors()

    if any(n.endswith("_exps.weight") for n in table):  # expert stacks: the MoE writer (granite_moe.py)
        if meta.get("act_bits", 16) != 16:
            raise ValueError("act bits < 16 are not supported for expert stacks (MoE)")
        import qat_moe
        from granite_moe import convert as convert_moe

        qat_moe.wrap_qk_from_gguf(table, dense_gguf)  # q / k rows go out in the converter's permuted layout

        st = convert_moe(dense_gguf, out, meta["bpw"], residual=meta["residual"], factors_for=factors_for, log=log)
    else:
        st = convert(dense_gguf, out, meta["bpw"], residual=meta["residual"], factors_for=factors_for, log=log,
                     act_bits=meta.get("act_bits", 16))
    if used != set(table):
        raise ValueError(f"checkpoint linears not written: {sorted(set(table) - used)[:3]}")
    return st


# ---------------------------------------------------------------------------------------------
# training


def _tokens(tok, path, cache):
    """Token ids of a text file, or of a .npy file of ids (used as is). `tok` is a tokenizer or a
    zero-argument function returning one (only called when the text has to be tokenised)."""
    if path.endswith(".npy"):
        return np.load(path).astype(np.int32)
    if cache and os.path.exists(cache):
        return np.load(cache)
    if not hasattr(tok, "decode"):
        tok = tok()
    with open(path, encoding="utf-8") as fh:
        text = fh.read()
    ids = []
    # tokenise per 1 MB piece at line boundaries (keeps memory flat, same tokens up to the joins)
    step = 1 << 20
    i = 0
    while i < len(text):
        j = text.find("\n", i + step)
        j = len(text) if j < 0 else j + 1
        ids.extend(tok(text[i:j], add_special_tokens=False)["input_ids"])
        i = j
    arr = np.asarray(ids, dtype=np.int32)
    if cache:
        # temporary name and rename: ranks sharing the directory never read a partial file
        np.save(cache + ".tmp.npy", arr)
        os.replace(cache + ".tmp.npy", cache)
    return arr


def _lr_at(step, total, lr, warmup_frac):
    """Cosine decay to 0 with linear warm-up over warmup_frac of the steps (Sec. 4.1: 2 %)."""
    w = max(1, int(round(warmup_frac * total)))
    if step < w:
        return lr * (step + 1) / w
    p = (step - w) / max(1, total - w)
    return lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))


@torch.no_grad()
def eval_ppl(model, data, seq, n_seqs, batch, dev, amp=True, ctx=None):
    """Perplexity over the first n_seqs sequences of `data`. With a distributed ctx every rank scores
    a disjoint share and the sums are all-reduced. Every rank runs the same number of forwards (FSDP
    needs matching collectives): a rank with no rows left in a round scores a dummy row, uncounted."""
    dev = torch.device(dev)
    world, rank = (ctx.world, ctx.rank) if ctx is not None else (1, 0)
    model.eval()
    nll, cnt = 0.0, 0
    for i in range(0, n_seqs, batch * world):
        lo = i + rank * batch
        b = max(0, min(batch, n_seqs - lo))
        rows = range(lo, lo + b) if b else [0]
        x = torch.as_tensor(np.stack([data[j * seq:(j + 1) * seq] for j in rows])).long().to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            logits = model(input_ids=x).logits
        if b:
            lp = F.log_softmax(logits[:, :-1].float(), -1)
            nll += float(-lp.gather(-1, x[:, 1:, None]).sum())
            cnt += x[:, 1:].numel()
    model.train()
    if ctx is not None:
        nll, cnt = ctx.all_reduce_sum([nll, float(cnt)])
    return math.exp(nll / cnt)


@torch.no_grad()
def eval_chunked_ppl(model, ids, ctx, n_chunks, dev, batch=8):
    """The llama.cpp perplexity protocol: non-overlapping windows of ctx tokens, only the second
    half of every window is scored (the first half is context)."""
    model.eval()
    nll, cnt = 0.0, 0
    n = min(n_chunks, len(ids) // ctx) if n_chunks > 0 else len(ids) // ctx
    for i in range(0, n, batch):
        b = min(batch, n - i)
        x = torch.as_tensor(np.stack([ids[(i + j) * ctx:(i + j + 1) * ctx] for j in range(b)])).long().to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(input_ids=x).logits
        h = ctx // 2
        lp = F.log_softmax(logits[:, h - 1:-1].float(), -1)
        nll += float(-lp.gather(-1, x[:, h:, None]).sum())
        cnt += x[:, h:].numel()
    return math.exp(nll / cnt)


def evaluate(args):
    """PPL of the dense teacher and of the QAT student (from a factors.pt) on a text file."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.hf)
    ids = _tokens(tok, args.text, None)
    model = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.bfloat16).to(dev)
    res = {"tokens": int(len(ids))}
    for ctx in args.ctx:
        res[f"teacher_ctx{ctx}"] = eval_chunked_ppl(model, ids, ctx, args.chunks, dev)
    if args.ckpt:
        _, table = load_factor_table(args.ckpt)
        install_table(model, {g: m.to(dev) for g, m in table.items()})
        for ctx in args.ctx:
            res[f"student_ctx{ctx}"] = eval_chunked_ppl(model, ids, ctx, args.chunks, dev)
    print(json.dumps(res))


def train(args):
    """Single process (python qat.py train ...) or data parallel / sharded (torchrun ... qat.py train
    --parallel ddp|fsdp). --batch is the global batch, sequences per optimizer step over all ranks."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    import qat_dist as qd

    ctx = qd.Ctx(args.device, args.backend)
    dev = ctx.device
    mode = args.parallel if ctx.enabled else "none"
    if args.fused_update and args.micro_batch:
        raise SystemExit("--fused-update updates inside backward: it cannot accumulate over --micro-batch chunks")
    if args.fused_update and ctx.enabled:
        raise SystemExit("--fused-update needs a single process: the update runs inside backward, before any gradient all-reduce")
    if mode == "fsdp" and args.optimizer != "adamw":
        raise SystemExit(f"--optimizer {args.optimizer} is not supported with --parallel fsdp (only adamw): "
                         "its state depends on the whole-parameter layout, FSDP holds flat shards")
    amp = args.dtype == "bf16"
    dtype = torch.bfloat16 if amp else torch.float32
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)
    log_f = open(os.path.join(args.out, "log.jsonl"), "a") if ctx.is_main else None
    t_start = time.time()

    def log(msg, **kv):
        if not ctx.is_main:
            return
        if kv:
            kv["t"] = round(time.time() - t_start, 1)
            log_f.write(json.dumps(kv) + "\n")
            log_f.flush()
        print(msg, flush=True)

    if ctx.enabled:
        log(f"distributed: world {ctx.world}, backend {ctx.backend}, mode {mode}, rank 0 on {dev}")

    def load_ids():
        tok = functools.partial(AutoTokenizer.from_pretrained, args.hf)
        tr = _tokens(tok, args.text, os.path.join(args.out, "train_ids.npy"))
        va = _tokens(tok, args.val_text, os.path.join(args.out, "val_ids.npy")) if args.val_text else None
        return tr, va

    # local rank 0 of every node tokenises and caches first; the other local ranks then read the cache
    if ctx.local_rank == 0:
        train_ids, val_ids = load_ids()
    ctx.barrier()
    if ctx.local_rank != 0:
        train_ids, val_ids = load_ids()
    qd.check_same_on_all_ranks(ctx, qd.ids_fingerprint(train_ids) + (qd.ids_fingerprint(val_ids) if val_ids is not None else []),
                               "token data")
    log(f"train tokens {len(train_ids)}" + (f", val tokens {len(val_ids)}" if val_ids is not None else ""))

    with open(os.path.join(args.hf, "config.json")) as fh:
        is_moe = json.load(fh).get("model_type") == "granitemoe"
    teacher_mod.resolve(args, is_moe, mode, args.teacher_offload)
    teacher, teacher_dense, tinfo = teacher_mod.load_teacher(args, is_moe, dtype, name_fn=ggml_name, log=log)
    lb.set_default_align(args.rank_align)
    student = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=dtype)
    for p in student.parameters():
        p.requires_grad_(False)

    # rank 0 builds the factors (Dual-SVID init or the resume checkpoint) and broadcasts them
    optim_flat, step0 = None, 0
    if ctx.is_main:
        if args.resume:
            meta0, table = load_factor_table(args.resume)
            if meta0.get("act_bits", 16) != args.act_bits:
                raise SystemExit(f"checkpoint was trained with --act-bits {meta0.get('act_bits', 16)}, this run has "
                                 f"--act-bits {args.act_bits}")
            install_table(student, table)
            step0 = meta0.get("step", 0)
            st_path = os.path.join(os.path.dirname(os.path.abspath(args.resume)), "train_state.pt")
            ts = torch.load(st_path, map_location="cpu", weights_only=True) if os.path.exists(st_path) else None
            if ts is not None and ts["step"] == step0:
                if ts.get("optimizer", "adamw") != args.optimizer:
                    raise SystemExit(f"checkpoint optimizer is {ts.get('optimizer', 'adamw')}, this run is --optimizer "
                                     f"{args.optimizer}: states do not convert; resume with the same optimizer")
                optim_flat = ts["optim"]
                if ts.get("batch") != args.batch or ts.get("seed") != args.seed:
                    log(f"warning: checkpoint used batch {ts.get('batch')} seed {ts.get('seed')}; "
                        "the data order continues from step * batch with the current values")
            else:
                log("warning: no train_state.pt for this step next to the checkpoint, Adam restarts from zero moments")
        else:
            import qat_moe

            init_teacher = args.init_from == "teacher" or (
                args.init_from is None and (args.teacher_gguf is not None or args.teacher_bits in (4, 8)))
            if qat_moe.has_experts(student):  # Granite MoE: per-expert factors
                dense = qat_moe.read_dense(args.dense_gguf or args.teacher_gguf)
                if init_teacher and args.teacher_bits in (4, 8):
                    dense = {k: teacher_mod.fake_quantize(torch.from_numpy(np.asarray(v, dtype=np.float32)), args.teacher_bits).numpy()
                             if k.endswith(".weight") else v for k, v in dense.items()}
                teacher_mod.check_student_bpw(dense, args.bpw, not args.no_residual, args.allow_rank1_overshoot)
                table = qat_moe.littlebitify_moe(student, dense, args.bpw, residual=not args.no_residual, log=print)
            else:
                if init_teacher and teacher_dense is not None:
                    dense = teacher_dense
                else:
                    dense = _read_dense_linears(args.dense_gguf or args.teacher_gguf)
                teacher_mod.check_student_bpw(dense, args.bpw, not args.no_residual, args.allow_rank1_overshoot)
                lat_dt = torch.bfloat16 if getattr(args, "latent_dtype", "fp32") == "bf16" else torch.float32
                init_dev = getattr(args, "init_device", "cpu")
                bpw_sched = gr.load_bpw_schedule(args.bpw_schedule) if getattr(args, "bpw_schedule", "") else None
                table = littlebitify(student, dense, args.bpw, residual=not args.no_residual, log=print,
                                     act_bits=args.act_bits, init_device=init_dev, latent_dtype=lat_dt,
                                     bpw_schedule=bpw_sched)
            del dense, teacher_dense
            save_factors(table, os.path.join(args.out, "factors_init.pt"),
                         {"bpw": args.bpw, "residual": not args.no_residual, "step": 0, "act_bits": args.act_bits})
    if ctx.enabled:
        hdr = [(step0, optim_flat is not None)]
        torch.distributed.broadcast_object_list(hdr, src=0)
        step0, has_optim = hdr[0]
        flat = qd.broadcast_flat(ctx, qd.table_to_flat(table) if ctx.is_main else None)
        if not ctx.is_main:
            table = _table_from_linears(qd.flat_to_linears(flat), act_bits=args.act_bits)
            install_table(student, table)
        del flat
        if has_optim:
            optim_flat = qd.broadcast_flat(ctx, optim_flat if ctx.is_main else None)

    student.to(dev)
    student.config.use_cache = False
    teacher.config.use_cache = False
    if args.grad_ckpt:
        enable_grad_checkpointing(student, distributed=ctx.enabled)
    n_params = sum(p.numel() for m in table.values() for p in m.parameters())
    if args.optimizer == "ed":
        # the sign factors hold +-1 (exact in bf16), the forward uses them as they are and the backward is the
        # identity STE (k = 0); a resumed run already holds +-1, a fresh one starts from sign(latent)
        for m in table.values():
            m.k = 0.0
        qo.init_ed_signs([p for m in table.values() for n, p in m.named_parameters() if p.ndim >= 2 and not qo.is_scale(n)])
    if getattr(args, "trust_radius", 0.0) > 0.0:
        for mod in table.values():
            if hasattr(mod, "trust_radius"):
                mod.trust_radius = float(args.trust_radius)
    smodel = qd.wrap_student(ctx, student, mode, LBLinear)
    teacher = qd.wrap_teacher(ctx, teacher, mode, args.teacher_offload)
    log("teacher", teacher=teacher_mod.report(teacher, tinfo, dev, log=log))
    named = [(qd.clean_fqn(n), p) for n, p in smodel.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    params_by_fqn = dict(named)
    fqn_of = {p: n for n, p in named}
    log(f"trainable tensors {len(params)}, parameters {n_params / 1e6:.1f} M")
    opt = qo.build_optimizer(args.optimizer, named, args.lr, weight_decay=args.weight_decay, fused=args.fused_update,
                             seed=args.seed, ed_lr=args.ed_lr, ed_bits=args.ed_bits, ed_cap=args.ed_cap,
                             ed_norm=args.ed_norm, nesterov=args.nesterov, matrix_lr=args.matrix_lr,
                             resqadam_rank=args.resqadam_rank, resqadam_interval=args.resqadam_interval,
                             sr_bf16=getattr(args, "sr_bf16", False), cautious=args.cautious,
                             use_triton=getattr(args, "triton", False),
                             cpu_optim=getattr(args, "cpu_optim", False))
    for gp in opt.param_groups:
        gp["base_lr"] = gp["lr"]
    if args.fused_update and args.clip > 0:
        log("warning: --fused-update updates each tensor inside backward: no global gradient clipping (--clip ignored)")
    clip = 0.0 if args.fused_update else args.clip
    if optim_flat is not None:
        qd.load_optim(ctx, smodel, mode, opt, optim_flat, params_by_fqn)
        log(f"restored {args.optimizer} state at step {step0}")
    del optim_flat

    seq, bsz = args.seq, args.batch
    n_seq_train = len(train_ids) // seq
    order = qd.SeqOrder(args.seed, n_seq_train)
    lo, hi = qd.rank_slice(bsz, ctx.world, ctx.rank)
    # DDP and FSDP average gradients over ranks: weight the local mean so that the result is the
    # mean over the global batch also when the ranks hold different numbers of rows
    loss_w = ctx.world * (hi - lo) / bsz
    meta = {"bpw": args.bpw, "residual": not args.no_residual, "teacher_bits": tinfo["bits"], "act_bits": args.act_bits}
    eval_model = student if mode == "ddp" else smodel
    eval_ctx = ctx if ctx.enabled else None

    def batch(step):
        rows = order.global_rows(step, bsz)[lo:hi]
        if args.trace_rows:
            with open(f"{args.trace_rows}.rank{ctx.rank}", "a") as fh:
                fh.write(json.dumps({"step": step, "rank": ctx.rank, "world": ctx.world, "rows": rows}) + "\n")
        return torch.as_tensor(np.stack([train_ids[s * seq:(s + 1) * seq] for s in rows])).long().to(dev)

    def checkpoint(step):
        oflat = qd.gather_optim(ctx, smodel, mode, opt, fqn_of)
        flat = qd.gather_table(ctx, smodel, mode, table)
        if ctx.is_main:
            _atomic_save({"meta": dict(meta, step=step), "linears": qd.flat_to_linears(flat)},
                         os.path.join(args.out, "factors.pt"))
            _atomic_save({"step": step, "batch": bsz, "seed": args.seed, "world_size": ctx.world, "optim": oflat,
                          "optimizer": args.optimizer},
                         os.path.join(args.out, "train_state.pt"))
        ctx.barrier()

    def val(step, prefix=""):
        # eval rows are independent: chunk them like the training micro-batches (the F32 log-softmax of 4 x 2048 x vocab is 5 GB)
        v = eval_ppl(eval_model, val_ids, seq, args.val_seqs, min(bsz, args.micro_batch or bsz), dev, amp=amp, ctx=eval_ctx)
        log(f"{prefix}step {step} val ppl {v:.4g}", step=step, val_ppl=v)

    if val_ids is not None and step0 == 0:
        val(0)

    t_train = time.time()
    step = step0
    while step < args.steps:
        if args.stop_at and step >= args.stop_at:
            log(f"stopping at step {step} (--stop-at)")
            break
        if args.time_limit and ctx.any_true(time.time() - t_train > args.time_limit):
            log(f"time limit reached at step {step}")
            break
        for gp in opt.param_groups:
            gp["lr"] = _lr_at(step, args.steps, gp["base_lr"], args.warmup)
        if getattr(args, "gsq_anneal", False) and args.optimizer != "ed":
            cur_k, cur_noise = gr.gsq_anneal_schedule(
                step + 1, args.steps,
                k_start=args.gsq_k_start, k_end=args.gsq_k_end,
                noise_start=args.gsq_noise_start, noise_cutoff_frac=args.gsq_noise_cutoff,
            )
            for mod in smodel.modules():
                if isinstance(mod, LBLinear):
                    mod.k = cur_k
                    mod.noise_scale = cur_noise
        x = batch(step)
        t_amp = tinfo["amp"]  # teacher autocast dtype (None: fp32 teacher, no autocast)
        opt.zero_grad(set_to_none=True)
        # gradient accumulation over micro-batches: equal chunks, each loss weighted by its share of the rows,
        # so the sum of the chunk gradients is the gradient of the mean over the whole batch
        chunks = x.split(args.micro_batch) if args.micro_batch > 0 else (x,)
        loss_v, parts_v = 0.0, {"kl": 0.0, "mse": 0.0}
        skip_mse_max = getattr(args, "skip_mse_max", 0.0)
        skip_gnorm_max = getattr(args, "skip_gnorm_max", 0.0)
        skipped_step = False
        for xc in chunks:
            frac = xc.shape[0] / x.shape[0]
            with torch.no_grad(), torch.autocast(dev.type, dtype=t_amp or torch.bfloat16, enabled=t_amp is not None):
                to = teacher(input_ids=xc, output_hidden_states=True)
            act_ctx = ao.ActivationOffloadContext.for_model(
                smodel, enabled=getattr(args, "offload_activations", False),
                min_bytes=int(getattr(args, "offload_min_mb", 1.0) * 1024 * 1024),
            )
            with act_ctx, torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                so = smodel(input_ids=xc, output_hidden_states=True)
            # hidden_states[0] is the embedding output (identical, frozen): match the layer outputs
            loss, parts = distill_loss(so.logits, so.hidden_states[1:], to.logits, to.hidden_states[1:], lam=args.lam,
                                       normalization=args.loss_normalization,
                                       loss_type=getattr(args, "loss_type", "kl"),
                                       jsd_beta=getattr(args, "jsd_beta", 0.5),
                                       skew_alpha=getattr(args, "skew_alpha", 0.1),
                                       mse_mode=getattr(args, "mse_mode", "raw"))
            del to
            bad = (not torch.isfinite(loss)) or (skip_mse_max > 0 and float(parts["mse"]) > skip_mse_max)
            if ctx.any_true(bad):
                qd.fsdp_flush_skip_backward(loss)
                opt.zero_grad(set_to_none=True)
                del so, loss
                skipped_step = True
                break
            (loss * loss_w * frac if loss_w * frac != 1.0 else loss).backward()
            loss_v += float(loss.detach()) * frac
            parts_v = {k: parts_v[k] + float(parts[k]) * frac for k in parts_v}
            del so, loss
        if skipped_step:
            log(f"step {step + 1} SKIP (non-finite or mse > {skip_mse_max})")
            step += 1
            continue
        loss, parts = torch.tensor(loss_v), parts_v
        gnorm = qd.clip_grad(smodel, params, mode, ctx, clip) if clip > 0 else torch.tensor(0.0)
        if skip_gnorm_max > 0 and ctx.any_true((not math.isfinite(float(gnorm))) or float(gnorm) > skip_gnorm_max):
            opt.zero_grad(set_to_none=True)
            log(f"step {step + 1} SKIP (gnorm {float(gnorm):.3g} > {skip_gnorm_max})")
            step += 1
            continue
        opt.step()
        step += 1
        if step % args.log_every == 0 or step == 1:
            n = hi - lo
            gl, gk, gm = (v / bsz for v in ctx.all_reduce_sum([float(loss.detach()) * n, float(parts["kl"]) * n,
                                                                float(parts["mse"]) * n]))
            el = time.time() - t_train
            tok_s = (step - step0) * bsz * seq / max(el, 1e-9)
            peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0
            obytes = qo.state_bytes(opt)
            flipf = opt.pop_flip_fraction() if hasattr(opt, "pop_flip_fraction") else None
            log(f"step {step} loss {gl:.4f} kl {gk:.4f} mse {gm:.4f} "
                f"gnorm {float(gnorm):.3g} lr {opt.param_groups[0]['lr']:.3g} {el:.0f}s {tok_s:.0f} tok/s "
                f"opt state {obytes / 2**20:.0f} MiB peak {peak:.0f} MiB" + (f" flips/step {flipf:.2e}" if flipf is not None else ""),
                step=step, loss=gl, kl=gk, mse=gm, gnorm=float(gnorm), lr=opt.param_groups[0]["lr"], tok_s=tok_s,
                step_s=el / (step - step0), opt_state_bytes=obytes, peak_mib=peak, flip_frac=flipf)
        if val_ids is not None and step % args.eval_every == 0:
            val(step)
        if step % args.save_every == 0:
            checkpoint(step)
    checkpoint(step)
    if val_ids is not None:
        val(step, prefix="final ")
    if args.export_out and ctx.is_main:
        st = export(os.path.join(args.out, "factors.pt"), args.dense_gguf or args.teacher_gguf, args.export_out, log=print)
        log(f"exported {st['n_factored']} linears -> {args.export_out}")
    ctx.barrier()
    ctx.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--hf", required=True, help="Hugging Face model directory (teacher, and the student's frozen parts)")
    t.add_argument("--dense-gguf", help="dense GGUF the init reads its linears from (as convert_gguf.py); required unless --teacher-gguf")
    teacher_mod.add_cli_args(t)
    t.add_argument("--text", required=True, help="training text file")
    t.add_argument("--val-text", help="held-out text for periodic perplexity")
    t.add_argument("--val-seqs", type=int, default=16)
    t.add_argument("--out", required=True)
    t.add_argument("--bpw", type=float, default=1.0)
    t.add_argument("--no-residual", action="store_true")
    t.add_argument("--seq", type=int, default=2048, help="sequence length (paper: 2048)")
    t.add_argument("--batch", type=int, default=4,
                   help="global batch: sequences per optimizer step over all ranks (paper: not stated)")
    t.add_argument("--steps", type=int, required=True, help="total steps of the cosine schedule")
    t.add_argument("--time-limit", type=float, default=0, help="stop after this many seconds (schedule unchanged)")
    t.add_argument("--stop-at", type=int, default=0, help="stop at this step (schedule unchanged), to resume later")
    t.add_argument("--lr", type=float, default=8e-5, help="paper Table 12: 4e-5 to 2e-4")
    t.add_argument("--warmup", type=float, default=0.02, help="warm-up fraction (paper: 2 %%)")
    t.add_argument("--lam", type=float, default=10.0, help="weight of the hidden-state MSE (paper: 10)")
    t.add_argument("--loss-normalization", choices=["paper", "official"], default="official",
                   help="official: KL batchmean + hidden MSE summed over layers (the reference "
                        "implementation, utils/kd_utils.py); paper: KL mean over tokens + hidden MSE "
                        "mean over layers, ~85x stronger hidden term at 24 layers x 2048 tokens")
    t.add_argument("--loss-type", choices=list(fl.LOSS_TYPES), default="kl",
                   help="Distillation divergence: kl (forward), rkl (reverse), jsd, skew_fkl, skew_rkl")
    t.add_argument("--jsd-beta", type=float, default=0.5, help="Mixing beta for Generalized JSD")
    t.add_argument("--skew-alpha", type=float, default=0.1, help="Skew alpha for skew_fkl / skew_rkl")
    t.add_argument("--mse-mode", choices=["raw", "relative"], default="raw",
                   help="hidden-state MSE scaling: raw (paper default) or relative (per-layer RMS-normalized)")
    t.add_argument("--clip", type=float, default=1.0, help="global grad-norm clip, 0 = off (paper: not stated)")
    t.add_argument("--optimizer", choices=list(qo.RULES), default="adamw",
                   help="rule for the latent factors U, V (scale vectors always use adamw); see docs/littlebit/qat.md, Optimizers")
    t.add_argument("--weight-decay", type=float, default=0.0, help="decoupled weight decay on the latent factors")
    t.add_argument("--matrix-lr", type=float, default=None,
                   help="lr of the latent factors U, V when it should differ from --lr (the AdamW lr of the scale vectors): "
                        "Muon-family updates have another scale than Adam's")
    t.add_argument("--ed-lr", type=float, default=50.0,
                   help="--optimizer ed: flip learning rate of the sign factors (paper: 12 to 225); --lr is then the AdamW lr of the scales")
    t.add_argument("--ed-bits", type=int, default=4, help="--optimizer ed: error buffer bits per weight (paper: 2 to 8)")
    t.add_argument("--ed-cap", type=float, default=0.25, help="--optimizer ed: per-step cap of the demanded movement (paper: 0.25)")
    t.add_argument("--ed-norm", choices=["none", "rms"], default="none",
                   help="--optimizer ed: none = the paper's rule (u = -eta g / s, s = 1); rms = divide each tensor's gradient "
                        "by its running RMS (a deviation: the paper calibrates eta by a probe instead)")
    t.add_argument("--nesterov", action="store_true", help="--optimizer muon / meqmuon: Nesterov look-ahead on the momentum")
    t.add_argument("--resqadam-rank", type=int, default=32, help="--optimizer resqadam: principal subspace rank r (default 32)")
    t.add_argument("--resqadam-interval", type=int, default=400, help="--optimizer resqadam: SVD refresh interval tau in steps (default 400)")
    t.add_argument("--cautious", action="store_true", help="Cautious sign-alignment update mask (arXiv 2411.16085)")
    t.add_argument("--triton", action="store_true", help="Use single-pass fused Triton kernels on CUDA/ROCm for adamw/adamw8bit/adamw4bit")
    t.add_argument("--latent-dtype", choices=["fp32", "bf16"], default="fp32", help="Dtype of latent U/V factors (scales always stay fp32)")
    t.add_argument("--sr-bf16", action="store_true", help="Stochastic rounding write-back for bf16 latents")
    t.add_argument("--cpu-optim", action="store_true", help="GPU-streamed host-offload exact FP32-master AdamW for latents (<0.5 GiB transient VRAM)")
    t.add_argument("--init-device", choices=["cpu", "cuda", "auto"], default="cpu", help="Device for Dual-SVID factor initialization (cuda/auto uses batched GPU SVD)")
    t.add_argument("--skip-mse-max", type=float, default=0.0, help="Skip outlier batches whose hidden MSE exceeds this threshold (0 = off)")
    t.add_argument("--skip-gnorm-max", type=float, default=0.0, help="Skip outlier batches whose grad norm exceeds this threshold (0 = off)")
    t.add_argument("--gsq-anneal", action="store_true", help="Enable GSQ Gumbel-Softmax logistic noise + temperature-annealed SmoothSign (arXiv:2604.18556)")
    t.add_argument("--gsq-k-start", type=float, default=8.0, help="GSQ initial SmoothSign sharpness k")
    t.add_argument("--gsq-k-end", type=float, default=48.0, help="GSQ final SmoothSign sharpness k")
    t.add_argument("--gsq-noise-start", type=float, default=0.012, help="GSQ initial 2-class logistic noise scale")
    t.add_argument("--gsq-noise-cutoff", type=float, default=0.70, help="Fraction of training after which GSQ noise decays to 0")
    t.add_argument("--trust-radius", type=float, default=0.0, help="QuEST trust-region gradient radius (0 = off, e.g. 1.5)")
    t.add_argument("--bpw-schedule", default="", help="Optional RCO per-layer mixed-BPW JSON schedule from gsq_rco.py solve-bpw")
    t.add_argument("--micro-batch", type=int, default=0,
                   help="split each rank's batch into chunks of this many sequences (gradient accumulation; same update as one "
                        "pass, lower activation memory); 0 = no split")
    t.add_argument("--fused-update", action="store_true",
                   help="update each tensor inside backward and free its gradient (single process, no global clip)")
    t.add_argument("--grad-ckpt", action="store_true")
    t.add_argument("--offload-activations", action="store_true",
                   help="Async offload saved checkpointed activations to pinned host RAM (saved_tensors_hooks)")
    t.add_argument("--offload-min-mb", type=float, default=1.0, help="Min activation tensor size (MiB) to offload")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--log-every", type=int, default=10)
    t.add_argument("--eval-every", type=int, default=200)
    t.add_argument("--save-every", type=int, default=500)
    t.add_argument("--resume", help="factors.pt to continue from; the Adam state is read from train_state.pt "
                   "in the same directory when it is there (any world size)")
    t.add_argument("--dtype", choices=["bf16", "fp32"], default="bf16",
                   help="frozen weights and autocast: bf16 (default) or fp32 (no autocast)")
    t.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="auto: cuda:LOCAL_RANK when a GPU is visible, else cpu")
    t.add_argument("--parallel", choices=["ddp", "fsdp"], default="ddp",
                   help="under torchrun: ddp (replicated models) or fsdp (sharded student and teacher)")
    t.add_argument("--backend", choices=["auto", "nccl", "gloo"], default="auto",
                   help="auto: nccl (RCCL on ROCm) on GPUs, gloo on CPU; use gloo on every node for mixed vendors or CPU")
    t.add_argument("--teacher-offload", action="store_true",
                   help="keep the teacher in host memory (layer streaming; FSDP CPU offload under --parallel fsdp)")
    t.add_argument("--export-out", help="rank 0 exports the final factors to this GGUF (needs --dense-gguf)")
    t.add_argument("--trace-rows", help=argparse.SUPPRESS)  # test hook: per-rank JSON lines of the rows used
    v = sub.add_parser("eval")
    v.add_argument("--hf", required=True)
    v.add_argument("--text", required=True)
    v.add_argument("--ckpt", help="factors.pt; without it only the dense teacher is scored")
    v.add_argument("--ctx", type=int, nargs="+", default=[512])
    v.add_argument("--chunks", type=int, default=40, help="0 = the whole file")
    e = sub.add_parser("export")
    e.add_argument("--ckpt", required=True)
    e.add_argument("--dense-gguf", required=True)
    e.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "train":
        train(args)
    elif args.cmd == "eval":
        evaluate(args)
    else:
        st = export(args.ckpt, args.dense_gguf, args.out)
        print(f"exported {st['n_factored']} linears -> {args.out} ({st['bytes_out'] / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
