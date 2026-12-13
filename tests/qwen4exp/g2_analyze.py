#!/usr/bin/env python3
"""W13 gate G2: load balance of the real router. Input: files written by bench-q4x-g2-router (top-k expert ids per window / layer / token).

    g2_analyze.py OUT.bin [OUT2.bin ...] [--json OUT.json]

For N = 2, 3, 4 ranks (EP over the experts, data parallel over the windows: each rank trains on its own window of T tokens and the routed rows of all N windows
meet at the expert owner), it reports per layer and overall:
  * per-expert token counts (one window, and all windows pooled): max / mean, share of experts at zero, entropy
  * rank load = real routed rows at a rank = sum of the counts of its local experts over the N windows of one step; max / mean over ranks
  * padded-compute fraction under the design's dispatch: the expert matmul of a rank multiplies `cap` rows, of which `real` are routed rows
        default cap = N*T*K            -> padding = 1 - real / (N*T*K)
        capacity factor c: cap = c*T*K -> must hold the busiest rank of every layer (overflow fails the step), padding = 1 - real / (c*T*K)
  * G3: padding after sorting / compacting the received rows per local expert and padding each expert's group to a block of B rows (B = 1, 8, 16, 32)
Steps are formed from consecutive windows (N windows per step); every group of N windows in the input is one step.
"""
import json
import struct
import sys

import numpy as np


def read_g2(path):
    with open(path, "rb") as f:
        magic, L, E, K, T, NW = struct.unpack("6i", f.read(24))
        assert magic == 0x47325254, "not a g2 file"
        a = np.frombuffer(f.read(), dtype=np.uint8).reshape(NW, L, T, K)
    return L, E, K, T, a


def layout(E, N, interleaved=False):
    """expert -> rank, contiguous (86/85/85 at N=3: the first E mod N ranks take one more) or interleaved (e mod N)."""
    if interleaved:
        return np.arange(E) % N
    base, rem = divmod(E, N)
    owner = np.empty(E, dtype=np.int64)
    e = 0
    for r in range(N):
        c = base + (1 if r < rem else 0)
        owner[e:e + c] = r
        e += c
    return owner


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    jpath = None
    if "--json" in sys.argv:
        jpath = sys.argv[sys.argv.index("--json") + 1]
        args = [a for a in args if a != jpath]
    parts = [read_g2(p) for p in args]
    L, E, K, T = parts[0][:4]
    for q in parts:
        assert q[:4] == (L, E, K, T)
    ids = np.concatenate([q[4] for q in parts], axis=0).astype(np.int64)   # [NW][L][T][K]
    NW = ids.shape[0]
    print(f"windows {NW} x {T} tokens = {NW * T} tokens, {L} layers, {E} experts, top {K}")
    # per window, layer, expert counts
    cnt = np.zeros((NW, L, E), dtype=np.int64)
    for w in range(NW):
        for l in range(L):
            cnt[w, l] = np.bincount(ids[w, l].ravel(), minlength=E)
    res = {"tokens": int(NW * T), "window": int(T), "layers": int(L), "experts": int(E), "k": int(K)}
    pooled = cnt.sum(0)   # [L][E]
    mean_e = NW * T * K / E
    pm = pooled.max(1) / mean_e
    print(f"\nper-expert counts, pooled over all windows (mean {mean_e:.1f} rows per expert per layer):")
    print(f"  max/mean per layer: min {pm.min():.2f} median {np.median(pm):.2f} mean {pm.mean():.2f} max {pm.max():.2f}  (worst layer {int(pm.argmax())})")
    zero = (pooled == 0).mean(1)
    print(f"  experts never chosen in a layer: mean {100 * zero.mean():.2f} %  max {100 * zero.max():.2f} %")
    p = pooled / pooled.sum(1, keepdims=True)
    ent = -(p * np.log(np.where(p > 0, p, 1.0))).sum(1) / np.log(E)
    print(f"  normalised entropy of the per-layer expert distribution: min {ent.min():.3f} mean {ent.mean():.3f}  (1.0 = uniform)")
    hot = pooled.max(1) / (NW * T)   # share of the tokens that pick the hottest expert of the layer
    print(f"  hottest expert of a layer is picked by {100 * hot.mean():.1f} % of the tokens on average (max {100 * hot.max():.1f} %, layer {int(hot.argmax())}); uniform would be {100 * K / E:.1f} %")
    res["hottest_expert_token_share_pct"] = {"mean": float(100 * hot.mean()), "max": float(100 * hot.max()), "uniform": float(100 * K / E)}
    res["expert_max_over_mean"] = {"min": float(pm.min()), "median": float(np.median(pm)), "mean": float(pm.mean()), "max": float(pm.max()), "worst_layer": int(pm.argmax())}
    res["expert_never_chosen_pct"] = {"mean": float(100 * zero.mean()), "max": float(100 * zero.max())}
    res["entropy"] = {"min": float(ent.min()), "mean": float(ent.mean())}
    # per layer table of the pooled max/mean (compact)
    res["per_layer_expert_max_over_mean"] = [round(float(x), 2) for x in pm]

    res["by_n"] = {}
    for interleaved in (False, True):
        for N in (2, 3, 4):
            if NW < N:
                continue
            owner = layout(E, N, interleaved)
            steps = NW // N
            # rank load per step, layer: sum of the counts of the local experts over the N windows of the step
            load = np.zeros((steps, L, N), dtype=np.int64)
            blocks = {B: np.zeros((steps, L, N), dtype=np.int64) for B in (8, 16, 32)}
            for s in range(steps):
                c = cnt[s * N:(s + 1) * N].sum(0)   # [L][E]
                for r in range(N):
                    cr = c[:, owner == r]
                    load[s, :, r] = cr.sum(1)
                    for B in blocks:
                        blocks[B][s, :, r] = (((cr + B - 1) // B) * B).sum(1)
            mean_rank = T * K   # rows per rank if perfectly balanced
            ratio = load.max(2) / load.mean(2)                      # [steps][L] max / mean over ranks
            # the mean over ranks is T*K*N / N = T*K only when the experts are split evenly: use the actual mean
            rmax = ratio.max(0)                                      # per layer, worst step
            rmean = ratio.mean(0)
            cap_default = N * T * K
            real = load.mean()                                       # mean real rows per rank
            pad_default = 1 - real / cap_default
            need_c_layer = load.max(2).max(0) / (T * K)              # per layer: smallest c that never overflows in these steps
            c_global = float(need_c_layer.max())
            pad_cglobal = 1 - real / (c_global * T * K)
            pad_cper = 1 - load.sum() / (np.ceil(need_c_layer * T * K).sum() * steps * N)
            tag = f"N={N}{' interleaved' if interleaved else ''}"
            print(f"\n{tag}  ({steps} steps; experts per rank {np.bincount(owner).tolist()}):")
            print(f"  rank load max/mean per layer: mean over layers {rmean.mean():.3f}, worst layer {rmax.max():.3f} (layer {int(rmax.argmax())}), worst step overall {ratio.max():.3f}")
            print(f"  padding with the default cap N*T*K = {cap_default}: {100 * pad_default:.1f} % of the expert matmul rows are padding")
            print(f"  capacity factor needed (no overflow in these steps): worst layer c = {c_global:.3f}, median layer c = {np.median(need_c_layer):.3f}")
            print(f"  padding with one global c = {c_global:.3f}: {100 * pad_cglobal:.1f} %;  with a per-layer c: {100 * pad_cper:.1f} %")
            row = {"experts_per_rank": np.bincount(owner).tolist(), "steps": int(steps),
                   "rank_max_over_mean_mean_layer": float(rmean.mean()), "rank_max_over_mean_worst_layer": float(rmax.max()), "worst_layer": int(rmax.argmax()),
                   "rank_max_over_mean_worst_step": float(ratio.max()),
                   "pad_default_pct": float(100 * pad_default), "c_global": c_global, "c_median_layer": float(np.median(need_c_layer)),
                   "pad_c_global_pct": float(100 * pad_cglobal), "pad_c_per_layer_pct": float(100 * pad_cper)}
            for B, bl in blocks.items():
                pad = 1 - load.sum() / bl.sum()
                print(f"  G3 sort+compact, each expert group padded to {B} rows: {100 * pad:.1f} % padding")
                row[f"pad_sorted_block{B}_pct"] = float(100 * pad)
            res["by_n"][tag] = row
    if jpath:
        json.dump(res, open(jpath, "w"), indent=1)


if __name__ == "__main__":
    main()
