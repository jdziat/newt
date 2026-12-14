#!/usr/bin/env python3
"""Selectable teacher precision for LittleBit QAT / KD (4, 8, 16, 32 bits).

The student of `qat.py train` is a LittleBit model at any bits per weight; this module decides what the TEACHER
is. Four ways to get a teacher at a chosen precision (docs/littlebit/qat.md, "Teacher precision"):

  * --teacher-bits 32 / 16   the HF checkpoint in fp32, or bf16 / fp16 (`--teacher-fmt`).
  * --teacher-bits 8 / 4     the same checkpoint with every attention / MLP linear fake-quantized to GGUF Q8_0 / Q4_0
                             (block 32, per-block F16 scale; bit-exact to gguf-py's quantizer). On a single GPU the
                             linears are STORED in that form (int8 or packed nibbles + F16 scales) and dequantized
                             one layer at a time inside the forward, so the teacher occupies about 8.5 / 4.5 bits per
                             weight in VRAM instead of 16.
  * --teacher-gguf PATH      the linears come from a (possibly block-quantized) GGUF: Q4_0, Q4_1, Q5_0, Q5_1, Q8_0,
                             Q4_K, Q5_K, Q6_K are kept in their stored form on the GPU and dequantized per layer;
                             every other type (F16, BF16, F32, Q2_K, Q3_K, IQ*) is dequantized on load to bf16.

Everything here is a pure function of (weights, block format): the unit tests compare each torch dequantizer against
gguf-py's numpy reference on random bytes, and the quantizers against gguf.quants.quantize.
"""
import re

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QK = 32  # block size of the legacy formats
QK_K = 256  # super-block of the K formats

# qtype name -> (block elements, bytes per block, nominal bits per weight)
FORMATS = {
    "Q8_0": (32, 34), "Q4_0": (32, 18), "Q4_1": (32, 20), "Q5_0": (32, 22), "Q5_1": (32, 24),
    "Q4_K": (256, 144), "Q5_K": (256, 176), "Q6_K": (256, 210),
}
NOMINAL_BITS = {k: 8.0 * b / e for k, (e, b) in FORMATS.items()}
# which teacher-bits class a stored GGUF type belongs to (the value the user would name)
CLASS_OF = {"Q8_0": 8, "Q6_K": 8, "Q5_0": 4, "Q5_1": 4, "Q5_K": 4, "Q4_0": 4, "Q4_1": 4, "Q4_K": 4,
            "F32": 32, "F16": 16, "BF16": 16}


# --------------------------------------------------------------------------------------------------------------
# torch dequantizers: raw block bytes [..., n_blocks, type_size] (uint8) -> float32 [..., n_blocks * block]
def _f16(b):
    """Two uint8 columns [..., 2] -> float32 (little-endian IEEE half)."""
    b = b.contiguous()
    return b.view(torch.float16).to(torch.float32)


def _nib(qs, shape_last):
    """uint8 [..., n] -> int [..., 2, n]: low nibbles then high nibbles of every byte."""
    lo = qs & 0x0F
    hi = qs >> 4
    return torch.stack([lo, hi], dim=-2)


def _scale_min_k(sc):
    """The 12 packed scale bytes of Q4_K / Q5_K -> (scales [.., 8], mins [.., 8]) as float32 (gguf.Q4_K.get_scale_min)."""
    s = sc.reshape(*sc.shape[:-1], 3, 4)
    d, m, md = s[..., 0, :], s[..., 1, :], s[..., 2, :]
    scale = torch.cat([d & 0x3F, (md & 0x0F) | ((d >> 2) & 0x30)], dim=-1)
    mn = torch.cat([m & 0x3F, (md >> 4) | ((m >> 2) & 0x30)], dim=-1)
    return scale.to(torch.float32), mn.to(torch.float32)


def dequant_blocks(fmt, blocks):
    """blocks uint8 [..., n_blocks, type_size] -> float32 [..., n_blocks, block_elems]."""
    lead = blocks.shape[:-1]
    if fmt == "Q8_0":
        d = _f16(blocks[..., :2])
        return d * blocks[..., 2:].view(torch.int8).to(torch.float32)
    if fmt == "Q4_0":
        d = _f16(blocks[..., :2])
        q = _nib(blocks[..., 2:], 16).reshape(*lead, 32).to(torch.float32) - 8.0
        return d * q
    if fmt == "Q4_1":
        d = _f16(blocks[..., 0:2])
        m = _f16(blocks[..., 2:4])
        q = _nib(blocks[..., 4:], 16).reshape(*lead, 32).to(torch.float32)
        return d * q + m
    if fmt in ("Q5_0", "Q5_1"):
        off = 2 if fmt == "Q5_0" else 4
        d = _f16(blocks[..., 0:2])
        qh = blocks[..., off:off + 4].contiguous().view(torch.uint8).to(torch.int64)
        qh = qh[..., 0] | (qh[..., 1] << 8) | (qh[..., 2] << 16) | (qh[..., 3] << 24)  # uint32 as int64
        ql = _nib(blocks[..., off + 4:], 16).reshape(*lead, 32).to(torch.int64)
        bit = (qh.unsqueeze(-1) >> torch.arange(32, device=blocks.device)) & 1  # [..., 32] bit j is element j
        # element j < 16 reads bit j (low nibble), element j >= 16 reads bit j (high nibble of byte j - 16): gguf layout:
        # qh bit j  -> low nibble element j ; qh bit j+16 -> high nibble element j  (ql arranged [lo(0..15), hi(0..15)])
        q = ql | (bit << 4)
        if fmt == "Q5_0":
            return d * (q.to(torch.float32) - 16.0)
        m = _f16(blocks[..., 2:4])
        return d * q.to(torch.float32) + m
    if fmt in ("Q4_K", "Q5_K"):
        d = _f16(blocks[..., 0:2])
        dmin = _f16(blocks[..., 2:4])
        sc, mn = _scale_min_k(blocks[..., 4:16])
        dd = (d * sc).unsqueeze(-1)  # [..., 8, 1]
        dm = (dmin * mn).unsqueeze(-1)
        if fmt == "Q4_K":
            qs = blocks[..., 16:144].reshape(*lead, 4, 32)
            q = _nib(qs, 32).reshape(*lead, 8, 32).to(torch.float32)  # per 64: low nibbles of 32 bytes, then high nibbles
        else:
            qh = blocks[..., 16:48].reshape(*lead, 1, 32)
            qs = blocks[..., 48:176].reshape(*lead, 4, 32)
            ql = _nib(qs, 32).reshape(*lead, 8, 32)
            sh = torch.arange(8, device=blocks.device).reshape(8, 1)
            bit = (qh >> sh) & 1  # [..., 8, 32]
            q = (ql | (bit << 4)).to(torch.float32)
        return (dd * q - dm).reshape(*lead, 256)
    if fmt == "Q6_K":
        ql = blocks[..., :128].reshape(*lead, 2, 1, 64)
        qh = blocks[..., 128:192].reshape(*lead, 2, 1, 32)  # numpy reference: reshape (n, -1, 1, 32) with -1 = 2
        scales = blocks[..., 192:208].view(torch.int8).to(torch.float32)
        d = _f16(blocks[..., 208:210])
        dd = (d * scales).reshape(*lead, 16, 1)
        sh4 = torch.tensor([0, 4], device=blocks.device).reshape(1, 2, 1)
        qlo = ((ql.reshape(*lead, 2, 1, 64) >> sh4.reshape(1, 2, 1)) & 0x0F)  # [..., 2, 2, 64]
        qlo = qlo.reshape(*lead, 8, 32)
        sh2 = torch.tensor([0, 2, 4, 6], device=blocks.device).reshape(4, 1)
        qhi = ((qh.reshape(*lead, 2, 1, 32) >> sh2) & 0x03).reshape(*lead, 8, 32)
        q = (qlo | (qhi << 4)).to(torch.int16) - 32
        return (dd * q.reshape(*lead, 16, 16).to(torch.float32)).reshape(*lead, 256)
    raise ValueError(f"no torch dequantizer for {fmt}")


# --------------------------------------------------------------------------------------------------------------
# torch quantizers for the two on-the-fly formats (bit-exact to gguf-py)
def _roundf(x):
    """C roundf: half away from zero."""
    return torch.where(x >= 0, torch.floor(x + 0.5), -torch.floor(-x + 0.5))


def quantize_q8_0(w):
    """float [rows, cols] (cols % 32 == 0) -> uint8 blocks [rows, cols / 32, 34], as gguf.quants.quantize(Q8_0)."""
    rows, cols = w.shape
    b = w.to(torch.float32).reshape(rows, cols // QK, QK)
    d = b.abs().amax(dim=-1, keepdim=True) / 127.0
    idv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    q = _roundf(b * idv).to(torch.int8)
    dh = d.to(torch.float16).view(torch.uint8).reshape(rows, cols // QK, 2)
    return torch.cat([dh, q.view(torch.uint8)], dim=-1)


def quantize_q4_0(w):
    """float [rows, cols] -> uint8 blocks [rows, cols / 32, 18], as gguf.quants.quantize(Q4_0)."""
    rows, cols = w.shape
    b = w.to(torch.float32).reshape(rows, cols // QK, QK)
    imax = b.abs().argmax(dim=-1, keepdim=True)
    mx = torch.gather(b, -1, imax)
    d = mx / -8.0
    idv = torch.where(d == 0, torch.zeros_like(d), 1.0 / d)
    # gguf-py evaluates this product and the +8.5 in float64, then truncates
    q = torch.trunc(b.double() * idv.double() + 8.5).to(torch.float32).to(torch.uint8).clamp(0, 15)
    q = q.reshape(rows, cols // QK, 2, 16)
    packed = q[..., 0, :] | (q[..., 1, :] << 4)
    dh = d.to(torch.float16).view(torch.uint8).reshape(rows, cols // QK, 2)
    return torch.cat([dh, packed], dim=-1)


QUANTIZERS = {"Q8_0": quantize_q8_0, "Q4_0": quantize_q4_0}
BITS_TO_FORMAT = {8: "Q8_0", 4: "Q4_0"}


def fake_quantize(w, bits):
    """Dense float tensor -> the same tensor after a Q8_0 (bits 8) / Q4_0 (bits 4) round trip, float32, same shape.
    Works on any tensor whose last dim is a multiple of 32 (2-D linears and 3-D expert stacks)."""
    fmt = BITS_TO_FORMAT[bits]
    shape = w.shape
    if shape[-1] % QK:
        raise ValueError(f"cannot block-quantize a tensor with last dim {shape[-1]} (not a multiple of {QK})")
    flat = w.reshape(-1, shape[-1])
    out = dequant_blocks(fmt, QUANTIZERS[fmt](flat)).reshape(shape)
    return out


# --------------------------------------------------------------------------------------------------------------
class QLinear(nn.Module):
    """Frozen linear whose weight lives in a GGUF block format on the device and is dequantized per forward.

    `blocks` is uint8 [d_out, d_in / block, type_size] (the raw GGUF row layout). Only a layer's weight exists in
    dense form at any time (transient, in the activation dtype)."""

    def __init__(self, fmt, blocks, d_out, d_in):
        super().__init__()
        self.fmt, self.d_out, self.d_in = fmt, d_out, d_in
        self.register_buffer("blocks", blocks, persistent=False)

    @property
    def weight_bytes(self):
        return self.blocks.numel()

    def dense(self, dtype=torch.float32):
        return dequant_blocks(self.fmt, self.blocks).reshape(self.d_out, self.d_in).to(dtype)

    def forward(self, x):
        w = self.dense(x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.float32)
        return F.linear(x, w)

    def extra_repr(self):
        return f"{self.fmt}, {self.d_out}x{self.d_in}"


class FP8BlockLinear(nn.Module):
    """Frozen linear holding native HF OCP E4M3 FP8 weights + [128, 128] inverse scales on device.

    Dequantizes one layer at a time via `fp8_dequant.dequant_fp8_block`, eliminating full BF16 disk/RAM
    expansion for native FP8 checkpoints (e.g. GLM-5.3 / DeepSeek / Qwen FP8).
    """

    def __init__(self, weight_fp8: torch.Tensor, scale_inv: torch.Tensor, block_size: int = 128):
        super().__init__()
        self.d_out, self.d_in = int(weight_fp8.shape[0]), int(weight_fp8.shape[1])
        self.block_size = int(block_size)
        self.register_buffer("weight_fp8", weight_fp8, persistent=False)
        self.register_buffer("scale_inv", scale_inv.float(), persistent=False)

    @property
    def weight_bytes(self):
        return self.weight_fp8.numel() * self.weight_fp8.element_size() + self.scale_inv.numel() * self.scale_inv.element_size()

    def dense(self, dtype=torch.float32):
        import fp8_dequant as f8
        return f8.dequant_fp8(self.weight_fp8, self.scale_inv, block=(self.block_size, self.block_size)).to(dtype)

    def forward(self, x):
        w = self.dense(x.dtype if x.dtype in (torch.bfloat16, torch.float16) else torch.float32)
        return F.linear(x, w)

    def extra_repr(self):
        return f"FP8_E4M3(block={self.block_size}), {self.d_out}x{self.d_in}"


def replace_linears_with_fp8_blocks(model, fp8_tensors: dict, block_size: int = 128, log=print):
    """Replace matched `nn.Linear` modules in `model` with frozen `FP8BlockLinear` layers.

    `fp8_tensors`: `{module_name: (weight_fp8, weight_scale_inv)}` (e.g. streamed from safetensors shards).
    Returns stats dict matching `quantize_hf_linears`.
    """
    replaced = 0
    packed_bytes = 0
    for mod_name, pair in fp8_tensors.items():
        w_fp8, s_inv = pair
        parent_name, _, attr = mod_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        if not hasattr(parent, attr):
            continue
        ql = FP8BlockLinear(w_fp8, s_inv, block_size=block_size)
        setattr(parent, attr, ql)
        replaced += 1
        packed_bytes += ql.weight_bytes
    if log:
        log(f"teacher: attached {replaced} native FP8 block-scale linears ({packed_bytes / 2**20:.1f} MiB packed)")
    return {"n_packed": replaced, "packed_bytes": packed_bytes, "dense_bytes": 0, "fmt": "FP8_E4M3"}


def blocks_from_gguf(t_data, fmt, d_out, d_in):
    """GGUF tensor raw data (uint8, shape [d_out, row_bytes]) -> blocks [d_out, d_in / block, type_size]."""
    be, bs = FORMATS[fmt]
    return torch.from_numpy(np.ascontiguousarray(t_data)).reshape(d_out, d_in // be, bs)


def read_teacher_gguf(path, pattern):
    """{ggml name: (fmt or None, payload, (d_out, d_in))} for every 2-D tensor matching `pattern`.

    payload is the raw uint8 block array when the type has a torch dequantizer (kept low-bit), otherwise a float32
    array dequantized with gguf-py."""
    import gguf

    rx = re.compile(pattern)
    out = {}
    for t in gguf.GGUFReader(path).tensors:
        if not rx.match(t.name) or len(t.shape) != 2:
            continue
        shape = tuple(int(x) for x in reversed(t.shape))
        name = t.tensor_type.name
        if name in FORMATS:
            out[t.name] = (name, np.asarray(t.data).reshape(shape[0], -1), shape)
        else:
            if name in ("F32", "F16"):
                arr = np.asarray(t.data, dtype=np.float32)
            else:
                arr = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float32)
            out[t.name] = (None, arr.reshape(shape), shape)
    return out


def teacher_class_of_gguf(entries):
    """Dominant stored precision class (bits) of a GGUF teacher, by weight count."""
    cnt = {}
    for fmt, payload, shape in entries.values():
        key = fmt if fmt else ("F16" if payload.dtype != np.float32 else "F32")
        cnt[key] = cnt.get(key, 0) + shape[0] * shape[1]
    top = max(cnt, key=cnt.get)
    return CLASS_OF.get(top, 16), cnt


# --------------------------------------------------------------------------------------------------------------
def validate_teacher_args(bits, fmt, gguf_path, fake_only_bits=(4, 8, 16, 32)):
    """Reject nonsensical combinations with a clear message (returns nothing)."""
    if bits not in fake_only_bits:
        raise SystemExit(f"--teacher-bits {bits}: must be one of 4, 8, 16, 32")
    if fmt != "bf16" and bits != 16:
        raise SystemExit(f"--teacher-fmt {fmt} only applies to --teacher-bits 16 (got {bits})")


def quantize_hf_linears(model, bits, gguf_entries=None, name_fn=None, log=print):
    """Replace every matched nn.Linear of an HF model by a frozen QLinear (or, for types without a torch dequantizer,
    by the dequantized dense weight). Returns (stats dict, {ggml name: float32 dense weight} as the teacher sees it).

    gguf_entries: output of read_teacher_gguf (teacher from a GGUF); otherwise the weights of the module itself are
    fake-quantized to Q8_0 / Q4_0 (`bits` 8 / 4). The dense dict is what Dual-SVID initialises from."""
    if name_fn is None:
        from qat import ggml_name as name_fn
    ggml_name = name_fn
    dense = {}
    stats = {"packed_bytes": 0, "dense_bytes": 0, "n_packed": 0, "n_dense": 0}
    for name, mod in list(model.named_modules()):
        gname = ggml_name(name)
        if gname is None or not isinstance(mod, nn.Linear):
            continue
        if mod.bias is not None:
            raise ValueError(f"{name}: bias is not supported")
        d_out, d_in = mod.weight.shape
        if gguf_entries is not None:
            fmt, payload, shape = gguf_entries[gname]
            if tuple(shape) != (d_out, d_in):
                raise ValueError(f"{gname}: teacher GGUF shape {shape} != HF {(d_out, d_in)}")
            if fmt is not None:
                blocks = blocks_from_gguf(payload, fmt, d_out, d_in)
                q = QLinear(fmt, blocks.to(mod.weight.device), d_out, d_in)
                dense[gname] = q.dense().cpu().numpy()
                stats["packed_bytes"] += q.weight_bytes
                stats["n_packed"] += 1
                new = q
            else:
                w = torch.from_numpy(payload)
                dense[gname] = payload
                new = _dense_linear(w, mod)
                stats["dense_bytes"] += new.weight.numel() * new.weight.element_size()
                stats["n_dense"] += 1
        else:
            fmt = BITS_TO_FORMAT[bits]
            if d_in % QK:
                raise SystemExit(f"--teacher-bits {bits}: {gname} has {d_in} input columns, not a multiple of {QK} "
                                 f"(the Q{bits}_0 block); use --teacher-bits 16 / 32 for this model")
            blocks = QUANTIZERS[fmt](mod.weight.detach().to(torch.float32))
            q = QLinear(fmt, blocks, d_out, d_in)
            dense[gname] = q.dense().cpu().numpy()
            stats["packed_bytes"] += q.weight_bytes
            stats["n_packed"] += 1
            new = q
        parent, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent), child, new)
    if gguf_entries is not None and set(gguf_entries) != set(dense):
        raise ValueError(f"{len(set(gguf_entries) ^ set(dense))} teacher GGUF linears do not match the HF modules, "
                         f"e.g. {sorted(set(gguf_entries) ^ set(dense))[:3]}")
    return stats, dense


def _dense_linear(w, like):
    lin = nn.Linear(w.shape[1], w.shape[0], bias=False, dtype=like.weight.dtype)
    with torch.no_grad():
        lin.weight.copy_(w.to(like.weight.dtype))
    lin.weight.requires_grad_(False)
    return lin.to(like.weight.device)


def fake_quantize_params_(model, bits, names=None):
    """In place: replace every >= 2-D linear / expert weight whose name matches by its Q8_0 / Q4_0 round trip (no memory
    saving; used for modules that are not nn.Linear, e.g. the stacked experts of a Granite MoE)."""
    n = 0
    with torch.no_grad():
        for pname, p in model.named_parameters():
            if p.ndim >= 2 and names(pname):
                p.copy_(fake_quantize(p.detach().float(), bits).to(p.dtype))
                n += 1
    return n


def nbytes(model):
    """(parameter bytes, buffer bytes) of a model."""
    pb = sum(p.numel() * p.element_size() for p in model.parameters())
    bb = sum(b.numel() * b.element_size() for b in model.buffers())
    return pb, bb


# --------------------------------------------------------------------------------------------------------------
# CLI plumbing used by qat.py train
def add_cli_args(t):
    t.add_argument("--teacher-bits", type=int, choices=[4, 8, 16, 32], default=None,
                   help="teacher precision: 32 (fp32), 16 (bf16, or fp16 with --teacher-fmt f16), 8 (Q8_0) or 4 (Q4_0) "
                        "fake-quantized linears kept packed on the GPU. Default: the legacy bf16 teacher")
    t.add_argument("--teacher-fmt", choices=["bf16", "f16"], default="bf16", help="16-bit teacher format")
    t.add_argument("--teacher-gguf", help="teacher linears from this GGUF (any quantization, e.g. Q4_K_M); also the "
                                          "init source and the export skeleton unless --dense-gguf is given")
    t.add_argument("--init-from", choices=["teacher", "dense"], default=None,
                   help="Dual-SVID source: the teacher's own (dequantized) weights (default when the teacher is 8 / 4 bit "
                        "or from --teacher-gguf) or the full-precision --dense-gguf")
    t.add_argument("--act-bits", type=int, choices=[4, 6, 8, 16], default=16,
                   help="student activation precision (W1Ax): per-token absmax rounding of the input of both binary GEMMs "
                        "of every LittleBit linear, straight-through gradient; 16 = none (docs/littlebit/format.md, Activation bits)")
    t.add_argument("--rank-align", type=int, default=1,
                   help="round each rank down to a multiple of this; 8 removes the padding bits of the packed signs")
    t.add_argument("--allow-rank1-overshoot", action="store_true",
                   help="allow a --bpw below the minimum of some linear (its rank is clamped to 1, the file exceeds the target)")


def resolve(args, is_moe, parallel_mode, offload):
    """Validate the teacher options (clear errors) and fill in defaults. Returns the effective teacher bits (None = legacy)."""
    bits = args.teacher_bits
    if args.teacher_fmt != "bf16" and bits not in (None, 16):
        raise SystemExit(f"--teacher-fmt {args.teacher_fmt} only applies to --teacher-bits 16 (got {bits})")
    if args.teacher_gguf and is_moe:
        raise SystemExit("--teacher-gguf is not supported for Granite MoE (expert stacks and the converter's q/k permutation); "
                         "use --teacher-bits 8 / 4 (in-place fake quantization of the expert stacks) with --dense-gguf")
    if not args.teacher_gguf and not args.dense_gguf:
        raise SystemExit("need --dense-gguf (dense F16 GGUF) or --teacher-gguf")
    if bits in (4, 8) and not is_moe:
        if offload:
            raise SystemExit(f"--teacher-bits {bits} keeps the teacher packed on the GPU; --teacher-offload streams "
                             "parameters and cannot move the packed buffers (use 16 / 32 or drop --teacher-offload)")
        if parallel_mode == "fsdp":
            raise SystemExit(f"--teacher-bits {bits} (packed teacher) is not supported with --parallel fsdp")
    if args.teacher_gguf and parallel_mode == "fsdp":
        raise SystemExit("--teacher-gguf (packed teacher) is not supported with --parallel fsdp")
    if args.teacher_gguf and offload:
        raise SystemExit("--teacher-gguf keeps the teacher packed on the GPU; it cannot be combined with --teacher-offload")
    if args.init_from == "dense" and not args.dense_gguf:
        raise SystemExit("--init-from dense needs --dense-gguf")
    if args.act_bits != 16 and is_moe:
        raise SystemExit("--act-bits < 16 is not supported for Granite MoE (the expert-stack op has no activation rounding)")
    if args.bpw <= 0:
        raise SystemExit(f"--bpw must be > 0, got {args.bpw}")
    if args.rank_align < 1:
        raise SystemExit(f"--rank-align must be >= 1, got {args.rank_align}")
    return bits


def check_student_bpw(dense, bpw, residual, allow):
    """Every factored tensor must be able to reach `bpw` with rank >= 1; otherwise exit with the minimum."""
    import littlebit as lb

    if callable(bpw) or allow:
        return
    worst = None
    for name, w in dense.items():
        shp = w.shape
        d_out, d_in = shp[-2], shp[-1]
        if lb.rank_real(bpw, d_out, d_in, residual) < 1.0:
            m = lb.min_bpw(d_out, d_in, residual)
            if worst is None or m > worst[0]:
                worst = (m, name, d_out, d_in)
    if worst:
        raise SystemExit(f"--bpw {bpw} is below the minimum for {worst[1]} ({worst[2]}x{worst[3]}): {worst[0]:.4f} bpw "
                         "(the F16 scale vectors alone exceed the budget). Raise --bpw or pass --allow-rank1-overshoot")


def load_teacher(args, is_moe, run_dtype, name_fn=None, log=print):
    """Build the frozen teacher model. Returns (model, dense or None, info).

    dense: {ggml name: float32 array} the student's Dual-SVID should start from (the teacher's own weights as it sees them)
    or None to use --dense-gguf. info: dict with bits, fmt, amp dtype (None = no autocast), resident byte counts."""
    from transformers import AutoModelForCausalLM

    bits = args.teacher_bits
    gg = None
    if args.teacher_gguf:
        from convert_gguf import DEFAULT_PATTERN

        gg = read_teacher_gguf(args.teacher_gguf, DEFAULT_PATTERN)
        cls_bits, cnt = teacher_class_of_gguf(gg)
        if bits is None:
            bits = cls_bits
        elif bits != cls_bits:
            raise SystemExit(f"--teacher-bits {bits} but {args.teacher_gguf} stores its linears mostly as {sorted(cnt)} "
                             f"(a {cls_bits}-bit class); pass the matching --teacher-bits or omit it")
        log(f"teacher GGUF linear types by weight count: {cnt}")
    info = {"bits": 16 if bits is None else bits, "fmt": args.teacher_fmt}
    dense = None
    if bits is None:  # legacy
        model = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=run_dtype).eval()
        info["amp"] = torch.bfloat16 if run_dtype == torch.bfloat16 else None
    elif bits == 32:
        model = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.float32).eval()
        info["amp"] = None
    elif bits == 16 and gg is None:
        dt = torch.bfloat16 if args.teacher_fmt == "bf16" else torch.float16
        model = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=dt).eval()
        info["amp"] = dt
    else:  # 8 / 4 fake quantization, or any GGUF teacher
        model = AutoModelForCausalLM.from_pretrained(args.hf, torch_dtype=torch.float32).eval()
        if is_moe:
            n = fake_quantize_params_(model, bits, names=lambda p: ".layers." in p and "norm" not in p and "router" not in p)
            log(f"teacher: fake-quantized {n} weight tensors to {BITS_TO_FORMAT[bits]} in place (MoE: no packed storage)")
        else:
            stats, dense = quantize_hf_linears(model, bits, gguf_entries=gg, name_fn=name_fn, log=log)
            info.update(stats)
        for p in model.parameters():
            p.data = p.data.to(torch.bfloat16)  # embeddings, norms, head, unpacked linears
        info["amp"] = torch.bfloat16
    for p in model.parameters():
        p.requires_grad_(False)
    if args.teacher_gguf or (bits in (4, 8)):
        info["init_from_teacher"] = args.init_from != "dense"
    return model, dense, info


def report(model, info, dev, log=print):
    pb, bb = nbytes(model)
    lin = info.get("packed_bytes", 0) + info.get("dense_bytes", 0)
    info.update(param_bytes=pb, buffer_bytes=bb, resident_bytes=pb + bb)
    cuda = torch.cuda.memory_allocated(dev) if dev.type == "cuda" else 0
    log(f"teacher precision {info['bits']} bit: resident {(pb + bb) / 2**20:.1f} MiB "
        f"(params {pb / 2**20:.1f}, packed {bb / 2**20:.1f}); cuda allocated {cuda / 2**20:.1f} MiB")
    return {k: (str(v) if isinstance(v, torch.dtype) else v) for k, v in info.items()} | {"cuda_alloc_mib": cuda / 2**20}
