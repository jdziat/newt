#!/usr/bin/env python3
"""LittleBit slice: Dual-SVID factorizer, sign packer, reference forward, GGUF writer.

Clean-room implementation from arXiv 2506.13771 (Sec. 3.1-3.3, Eq. 1-10, Appendix D).
The CC BY-NC 4.0 reference code was not read or copied. Format: docs/littlebit/format.md.

Scope: init only (no QAT). Weights are given as dense float matrices W (d_out x d_in).
"""
import argparse
import math

import numpy as np

SCALE_BITS = 16  # FP16 scales (h, g, l)
_DEFAULT_ALIGN = 1  # rank rounding multiple used when rank_for_bpw gets no `align` (set_default_align, --rank-align)


def set_default_align(n):
    """Process-wide default for rank_for_bpw(align=None); the QAT and conversion CLIs set it from --rank-align."""
    global _DEFAULT_ALIGN
    if n < 1:
        raise ValueError(f"rank alignment must be >= 1, got {n}")
    _DEFAULT_ALIGN = int(n)


def _paths(residual):
    return 2 if residual else 1


def total_bits(r, d_out, d_in, residual=True):
    """Total stored bits, Appendix D Eq. 16 numerator.

    With residual: 2r(d_out+d_in) + 32(d_out+d_in) + 32r.
    Without:       r(d_out+d_in) + 16(d_out+d_in) + 16r  (the leading factor 2 removed).
    """
    per_path = r * (d_out + d_in) + SCALE_BITS * (d_out + d_in) + SCALE_BITS * r
    return _paths(residual) * per_path


def rank_real(b, d_out, d_in, residual=True):
    """Eq. 17 before rounding (may be below 1 when the scale vectors alone exceed the budget)."""
    f = _paths(residual)
    s = d_out + d_in
    return (b * d_out * d_in / f - SCALE_BITS * s) / (s + SCALE_BITS)


def rank_for_bpw(b, d_out, d_in, residual=True, align=None):
    """Largest integer rank whose total bits (Eq. 16) stay within b bits per weight (Eq. 17, floored), clamped to
    [1, min(d_out, d_in)].

    align > 1 rounds the rank DOWN to a multiple of `align` (when that is still >= 1). With align = 8 the packed sign
    bytes carry no padding bits, so the stored size equals Eq. 16 exactly (see stored_bits); with align = 1 (the
    default, all earlier checkpoints) a rank that is not a multiple of 8 wastes up to 7 bits per factor row.
    """
    align = _DEFAULT_ALIGN if align is None else align
    if align < 1:
        raise ValueError(f"align must be >= 1, got {align}")
    r = int(math.floor(rank_real(b, d_out, d_in, residual)))
    cap = min(d_out, d_in)
    r = max(1, min(r, cap))
    if align > 1 and r >= align:
        r -= r % align
    return r


def min_bpw(d_out, d_in, residual=True):
    """Smallest bits per weight at which rank 1 fits (Eq. 16 at r = 1)."""
    return total_bits(1, d_out, d_in, residual) / (d_out * d_in)


def check_bpw(b, d_out, d_in, residual=True, what="linear"):
    """Raise ValueError when rank_for_bpw would have to clamp UP to rank 1 (the file would exceed the target)."""
    if not b > 0:
        raise ValueError(f"bits per weight must be > 0, got {b}")
    if rank_real(b, d_out, d_in, residual) < 1.0:
        raise ValueError(f"{what} {d_out}x{d_in}: {b} bpw is below the minimum {min_bpw(d_out, d_in, residual):.4f} bpw "
                         f"(the F16 scale vectors alone cost more than the budget; rank 1 would exceed it)")


def stored_bits(r, d_out, d_in, residual=True):
    """Bits actually stored in the GGUF: like total_bits, but the signs are packed in whole bytes along the rank axis,
    so each factor row holds 8 * ceil(r / 8) bits."""
    per_path = 8 * ((r + 7) // 8) * (d_out + d_in) + SCALE_BITS * (d_out + d_in) + SCALE_BITS * r
    return _paths(residual) * per_path


def achieved_bpw(r, d_out, d_in, residual=True, stored=True):
    return (stored_bits if stored else total_bits)(r, d_out, d_in, residual) / (d_out * d_in)


def pack_signs(signs):
    """Pack a {-1,+1} matrix [rows, r] into uint8 [rows, ceil(r/8)].

    Bit k of byte j is the sign of rank 8j+k. Bit 1 means +1, bit 0 means -1.
    """
    signs = np.asarray(signs)
    bits = (signs > 0).astype(np.uint8)
    return np.packbits(bits, axis=1, bitorder="little")


def unpack_signs(packed, r):
    bits = np.unpackbits(np.asarray(packed, dtype=np.uint8), axis=1, bitorder="little")[:, :r]
    return np.where(bits == 1, 1, -1).astype(np.int8)


def _sign(x):
    return np.where(x >= 0, 1, -1).astype(np.int8)


def _svd64(m):
    """Thin SVD in float64, returned as numpy arrays. torch's LAPACK (gesdd) gives the same singular values as numpy's
    to 1e-15 and is about 30x faster on a multi-core box (numpy's float64 SVD of a 3072 x 1024 matrix took 8 s under load)."""
    import torch

    u, s, vt = torch.linalg.svd(torch.from_numpy(np.ascontiguousarray(m, dtype=np.float64)), full_matrices=False)
    return u.numpy(), s.numpy(), vt.numpy()


def _rank1(m):
    """Rank-1 approximation of a non-negative matrix m ~ a b^T. Returns (a, b), float32."""
    a_full, s, bt = _svd64(m)
    a = s[0] * a_full[:, 0]
    b = bt[0]
    if a.sum() < 0:
        a, b = -a, -b
    return a, b


def _dual_svid(w, r, latent=False):
    """Dual-SVID initialisation (Sec. 3.2, Eq. 6-8) for one path. Returns float32 factors.

    With latent=True the dict also holds u_lat (d_out x r) and v_lat (d_in x r), the SVD factors
    U', V' that QAT trains (the signs are their signs, Sec. 3.1: latent factors are initialised
    with U', V').

    W ~ U' V'^T by truncated SVD (balanced: U' = U_r sqrt(S), V' = V_r sqrt(S)).
    U_sign = sign(U'), V_sign = sign(V').
    |U'| ~ h l_u^T and |V'| ~ g l_v^T (rank-1 each). l = l_u * l_v.
    """
    u_full, s, vt = _svd64(w)
    root = np.sqrt(s[:r])
    u_p = u_full[:, :r] * root
    v_p = vt[:r].T * root
    h, l_u = _rank1(np.abs(u_p))
    g, l_v = _rank1(np.abs(v_p))
    out = {
        "u_sign": _sign(u_p),
        "v_sign": _sign(v_p),
        "h": h,
        "g": g,
        "l": l_u * l_v,
    }
    if latent:
        out["u_lat"] = u_p.astype(np.float32)
        out["v_lat"] = v_p.astype(np.float32)
    return out


def _to_f16(factors):
    out = dict(factors)
    for k in ("h", "g", "l"):
        out[k] = out[k].astype(np.float16).astype(np.float32)
    return out


def factorize(w, rank, residual=True, latent=False, device="cpu"):
    """Factor W (d_out x d_in) into LittleBit factors.

    Returns a dict with keys u_sign, v_sign (int8 +-1), h, g, l (float32 holding FP16 values).
    With residual=True, the dict also has key "res" with the same keys for the residual path,
    initialised on W - W_pri (Eq. 9-10). latent=True adds u_lat, v_lat to each path (see _dual_svid).
    Pass `device="cuda"` or `"auto"` to use the batched GPU Dual-SVID fast path (`gpu_init.py`).
    """
    if device in ("cuda", "auto"):
        import torch
        if device == "cuda" or torch.cuda.is_available():
            import gpu_init
            return gpu_init.factorize_matrix_gpu(w, rank, residual=residual, latent=latent, device="cuda")
    w = np.asarray(w, dtype=np.float32)
    d_out, d_in = w.shape
    if not 1 <= rank <= min(d_out, d_in):
        raise ValueError(f"rank {rank} out of range for shape {w.shape}")
    primary = _to_f16(_dual_svid(w, rank, latent))
    if not residual:
        return primary
    w_pri = dense_from_factors(primary, residual=False)
    res = _to_f16(_dual_svid((w - w_pri).astype(np.float32), rank, latent))
    primary["res"] = res
    return primary


def _dense_path(p):
    u = p["u_sign"].astype(np.float64)
    v = p["v_sign"].astype(np.float64)
    h = p["h"].astype(np.float64)
    g = p["g"].astype(np.float64)
    l = p["l"].astype(np.float64)
    # diag(h) U diag(l) V^T diag(g)
    return ((h[:, None] * u * l[None, :]) @ (v * g[:, None]).T).astype(np.float32)


def dense_from_factors(f, residual=True):
    """Dense float32 reconstruction W = W_pri (+ W_res when residual and present)."""
    w = _dense_path(f)
    if residual and "res" in f:
        w = w + _dense_path(f["res"])
    return w


def _forward_path(p, x):
    t = x * p["g"][None, :]
    a = t @ p["v_sign"].astype(np.float32)
    b = a * p["l"][None, :]
    return (b @ p["u_sign"].astype(np.float32).T) * p["h"][None, :]


def forward_factored(f, x):
    """Reference forward, Prop. 1 Eq. 5: Y = (((X g) V_sign) l) U_sign^T h, summed over paths."""
    x = np.asarray(x, dtype=np.float32)
    y = _forward_path(f, x)
    if "res" in f:
        y = y + _forward_path(f["res"], x)
    return y


def add_linear_to_writer(writer, name, f, d_out, d_in):
    """Write one linear layer's factors as GGUF tensors (layout in docs/littlebit/format.md)."""
    paths = [("lb", f)]
    if "res" in f:
        paths.append(("lb_res", f["res"]))
    for prefix, p in paths:
        r = p["l"].shape[0]
        base = f"{name}.{prefix}"
        # gguf-py has no U8; the packed bytes are stored as I8 with the same bit pattern.
        writer.add_tensor(f"{base}.u_sign", pack_signs(p["u_sign"]).view(np.int8))
        writer.add_tensor(f"{base}.v_sign", pack_signs(p["v_sign"]).view(np.int8))
        writer.add_tensor(f"{base}.h", p["h"].astype(np.float16))
        writer.add_tensor(f"{base}.g", p["g"].astype(np.float16))
        writer.add_tensor(f"{base}.l", p["l"].astype(np.float16))
        assert p["u_sign"].shape == (d_out, r) and p["v_sign"].shape == (d_in, r)
    writer.add_uint32(f"littlebit.{name}.rank", int(f["l"].shape[0]))
    writer.add_bool(f"littlebit.{name}.residual", "res" in f)


def main(argv=None):
    """Convert a .npz of named dense matrices (key = tensor name, e.g. blk.0.ffn_up.weight)."""
    from gguf import GGUFWriter

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--weights", required=True, help=".npz with float matrices, keys = layer names")
    ap.add_argument("--bpw", type=float, required=True, help="target bits per weight")
    ap.add_argument("--no-residual", action="store_true")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    residual = not args.no_residual
    data = np.load(args.weights)
    writer = GGUFWriter(args.out, "littlebit")
    for name in data.files:
        w = data[name].astype(np.float32)
        d_out, d_in = w.shape
        r = rank_for_bpw(args.bpw, d_out, d_in, residual=residual)
        f = factorize(w, r, residual=residual)
        add_linear_to_writer(writer, name, f, d_out, d_in)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


if __name__ == "__main__":
    main()
