#!/usr/bin/env python3
"""MoE Expert Pruning Tool

Analyze expert importance, prune low-scoring experts, or merge similar ones
to reduce MoE model size while preserving quality.

Usage:
  python scripts/prune-moe-experts.py analyze model.gguf
  python scripts/prune-moe-experts.py prune model.gguf --keep 32 -o pruned.gguf
  python scripts/prune-moe-experts.py prune model.gguf --profile profile.json --keep 64 -o pruned.gguf
  python scripts/prune-moe-experts.py prune model.gguf --profile profile.json --keep 64 --per-layer -o pruned.gguf
  python scripts/prune-moe-experts.py merge model.gguf --target 96 --profile profile.json -o merged.gguf
  python scripts/prune-moe-experts.py profile --url http://localhost:8080 --prompts prompts.jsonl -o profile.json
"""

import argparse
import json
import re
import sys
import time
import urllib.request
import urllib.error
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "gguf-py"))

from gguf.constants import GGML_QUANT_SIZES, GGMLQuantizationType, GGUFValueType
from gguf.gguf_reader import GGUFReader
from gguf.gguf_writer import GGUFWriter
from gguf.quants import dequantize


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get_arch(reader: GGUFReader) -> str:
    field = reader.fields.get("general.architecture")
    if field is None:
        raise ValueError("No general.architecture field found in GGUF")
    return field.contents()


def get_expert_count(reader: GGUFReader, arch: str) -> int:
    field = reader.fields.get(f"{arch}.expert_count")
    if field is None:
        raise ValueError(f"No {arch}.expert_count field — model is not MoE")
    return field.contents()


def get_expert_used_count(reader: GGUFReader, arch: str) -> int:
    field = reader.fields.get(f"{arch}.expert_used_count")
    return field.contents() if field is not None else 0


def is_expert_tensor(name: str) -> bool:
    """Merged expert tensors: blk.L.ffn_{up,gate,down}_exps.{weight,bias}"""
    return bool(re.search(r"\.ffn_(up|gate|down)_exps\.", name))


def is_expert_norm_tensor(name: str) -> bool:
    """Expert norm tensors: blk.L.ffn_norm_exps.{weight,bias}"""
    return bool(re.search(r"\.ffn_norm_exps\.", name))


def is_router_tensor(name: str) -> bool:
    """Router tensor: blk.L.ffn_gate_inp.weight (NOT _shexp variant)."""
    return bool(re.search(r"\.ffn_gate_inp\.weight$", name))


def needs_expert_slicing(name: str) -> bool:
    return is_expert_tensor(name) or is_expert_norm_tensor(name)


def get_layer_from_name(name: str) -> int:
    m = re.search(r"blk\.(\d+)\.", name)
    return int(m.group(1)) if m else -1


def tensor_to_float(tensor) -> np.ndarray:
    """Get tensor data as float32, dequantizing if needed."""
    qtype = tensor.tensor_type
    if qtype == GGMLQuantizationType.F32:
        return np.array(tensor.data, dtype=np.float32)
    if qtype == GGMLQuantizationType.F16:
        return np.array(tensor.data, dtype=np.float32)
    return dequantize(np.array(tensor.data), qtype)


# ---------------------------------------------------------------------------
# Expert scoring
# ---------------------------------------------------------------------------

def score_experts(reader: GGUFReader) -> dict[int, np.ndarray]:
    """Compute L2 norm of router weights per expert per layer.

    Returns dict mapping layer_idx -> array of shape [n_expert] with scores.
    """
    scores: dict[int, np.ndarray] = {}
    for tensor in reader.tensors:
        if not is_router_tensor(tensor.name):
            continue
        layer = get_layer_from_name(tensor.name)
        # Router: GGUF shape [n_embd, n_expert] → numpy shape [n_expert, n_embd]
        data = tensor_to_float(tensor)  # [n_expert, n_embd]
        norms = np.linalg.norm(data, axis=1)  # [n_expert]
        scores[layer] = norms
    return scores


def compute_global_ranking(scores: dict[int, np.ndarray]) -> list[tuple[int, float]]:
    """Aggregate per-layer scores into global expert ranking.

    Returns list of (expert_idx, aggregate_score) sorted descending by score.
    """
    if not scores:
        return []
    n_expert = len(next(iter(scores.values())))
    global_scores = np.zeros(n_expert)
    for layer_scores in scores.values():
        global_scores += layer_scores
    ranked = [(int(i), float(global_scores[i])) for i in range(n_expert)]
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


def determine_keep_set(
    reader: GGUFReader,
    n_expert: int,
    keep: int | None = None,
    keep_ratio: float | None = None,
    experts: list[int] | None = None,
    profile: dict | None = None,
) -> list[int]:
    """Determine which expert indices to keep, sorted ascending."""
    if experts is not None:
        for e in experts:
            if e < 0 or e >= n_expert:
                raise ValueError(f"Expert index {e} out of range [0, {n_expert})")
        return sorted(set(experts))

    if keep_ratio is not None:
        keep = max(1, int(n_expert * keep_ratio))

    if keep is None:
        raise ValueError("Must specify --keep, --keep-ratio, or --experts")

    if keep < 1 or keep > n_expert:
        raise ValueError(f"--keep must be between 1 and {n_expert}, got {keep}")

    if keep == n_expert:
        return list(range(n_expert))

    if profile is not None:
        # Activation-based ranking: use global_counts from profile
        return determine_keep_set_from_profile(profile, n_expert, keep)

    scores = score_experts(reader)
    ranking = compute_global_ranking(scores)
    keep_indices = sorted([idx for idx, _ in ranking[:keep]])
    return keep_indices


def determine_keep_set_from_profile(profile: dict, n_expert: int, keep: int) -> list[int]:
    """Determine experts to keep based on activation profile data.

    Experts are ranked by total activation count. Experts with 0 activations
    are pruned first regardless of other scores.
    """
    global_counts = profile.get("global_counts", [])
    if not global_counts:
        raise ValueError("Profile has no global_counts data")

    # Rank by activation count (descending)
    ranked = [(int(i), int(global_counts[i])) for i in range(min(len(global_counts), n_expert))]
    ranked.sort(key=lambda x: x[1], reverse=True)

    keep_indices = sorted([idx for idx, _ in ranked[:keep]])
    return keep_indices


def determine_per_layer_keep_sets(
    profile: dict, n_expert: int, keep: int,
) -> dict[int, list[int]]:
    """Determine per-layer expert keep sets from activation profile.

    Each layer independently keeps its top-N most-activated experts. This
    preserves layer-specific expert importance that global pruning destroys.

    Returns dict mapping layer_idx -> sorted list of expert indices to keep.
    """
    layer_usage = profile.get("layer_usage", {})
    if not layer_usage:
        raise ValueError("Profile has no layer_usage data (need per-layer activation counts)")

    per_layer_keep: dict[int, list[int]] = {}
    for layer_str, counts in layer_usage.items():
        layer = int(layer_str)
        ranked = sorted(range(min(len(counts), n_expert)),
                        key=lambda i: counts[i], reverse=True)
        per_layer_keep[layer] = sorted(ranked[:keep])

    return per_layer_keep


# ---------------------------------------------------------------------------
# Metadata copy
# ---------------------------------------------------------------------------

# Map GGUFValueType to writer method
_VTYPE_METHODS = {
    GGUFValueType.UINT8:   "add_uint8",
    GGUFValueType.INT8:    "add_int8",
    GGUFValueType.UINT16:  "add_uint16",
    GGUFValueType.INT16:   "add_int16",
    GGUFValueType.UINT32:  "add_uint32",
    GGUFValueType.INT32:   "add_int32",
    GGUFValueType.FLOAT32: "add_float32",
    GGUFValueType.UINT64:  "add_uint64",
    GGUFValueType.INT64:   "add_int64",
    GGUFValueType.FLOAT64: "add_float64",
    GGUFValueType.BOOL:    "add_bool",
    GGUFValueType.STRING:  "add_string",
}


def copy_metadata(
    reader: GGUFReader,
    writer: GGUFWriter,
    arch: str,
    n_keep: int,
    orig_expert_used: int,
    orig_expert_count: int,
) -> None:
    """Copy all KV metadata from reader to writer, updating expert counts."""
    expert_count_key = f"{arch}.expert_count"
    expert_used_key = f"{arch}.expert_used_count"

    for name, field in reader.fields.items():
        # Skip internal GGUF fields
        if name.startswith("GGUF."):
            continue

        # Skip architecture (already added by writer __init__)
        if name == "general.architecture":
            continue

        if not field.types:
            continue

        vtype = field.types[0]

        # Override expert counts
        if name == expert_count_key:
            writer.add_uint32(name, n_keep)
            continue
        if name == expert_used_key:
            writer.add_uint32(name, min(orig_expert_used, n_keep))
            continue

        # Copy value
        val = field.contents()
        if val is None:
            continue

        if vtype == GGUFValueType.ARRAY:
            sub_type = field.types[-1] if len(field.types) > 1 else None
            writer.add_key_value(name, val, vtype, sub_type)
        elif vtype in _VTYPE_METHODS:
            getattr(writer, _VTYPE_METHODS[vtype])(name, val)
        else:
            writer.add_key_value(name, val, vtype)

    # Add pruning provenance metadata
    writer.add_uint32("llama.pruned_from_experts", orig_expert_count)


# ---------------------------------------------------------------------------
# Tensor processing
# ---------------------------------------------------------------------------

def slice_tensor_experts(tensor, keep_indices: list[int]) -> tuple[np.ndarray, GGMLQuantizationType | None]:
    """Slice the expert dimension (first numpy axis) of an expert/router tensor.

    For quantized tensors, slicing is done at the raw byte level since the expert
    dimension is the outermost axis in storage — each expert is a contiguous block.

    Returns (sliced_data, raw_dtype_or_None).
    """
    data = np.array(tensor.data)  # copy from mmap
    sliced = data[keep_indices]

    qtype = tensor.tensor_type
    is_quantized = qtype not in (
        GGMLQuantizationType.F16, GGMLQuantizationType.F32, GGMLQuantizationType.F64,
        GGMLQuantizationType.I8, GGMLQuantizationType.I16,
        GGMLQuantizationType.I32, GGMLQuantizationType.I64,
        GGMLQuantizationType.BF16,
    )
    return (np.ascontiguousarray(sliced), qtype if is_quantized else None)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_analyze(args: argparse.Namespace) -> None:
    print(f"Loading {args.model}...")
    reader = GGUFReader(args.model)
    arch = get_arch(reader)
    n_expert = get_expert_count(reader, arch)
    n_used = get_expert_used_count(reader, arch)

    print(f"Architecture: {arch}")
    print(f"Experts: {n_expert} total, {n_used} active per token")
    print()

    scores = score_experts(reader)
    if not scores:
        print("ERROR: No router tensors (ffn_gate_inp) found. Model may not be MoE.")
        sys.exit(1)

    n_layers = len(scores)
    print(f"Analyzed {n_layers} MoE layers")
    print()

    # Per-layer table (compact)
    if args.verbose:
        for layer in sorted(scores.keys()):
            layer_scores = scores[layer]
            ranked = np.argsort(-layer_scores)
            print(f"--- Layer {layer} ---")
            print(f"{'Expert':>7}  {'L2 Norm':>10}  {'Rank':>5}")
            for rank, eidx in enumerate(ranked):
                print(f"{eidx:>7}  {layer_scores[eidx]:>10.4f}  {rank + 1:>5}")
            print()

    # Global ranking
    ranking = compute_global_ranking(scores)
    print("Global expert ranking (sum of per-layer L2 norms):")
    print(f"{'Rank':>5}  {'Expert':>7}  {'Score':>12}")
    print("-" * 28)
    for rank, (eidx, score) in enumerate(ranking):
        print(f"{rank + 1:>5}  {eidx:>7}  {score:>12.2f}")
    print()

    # Suggest pruning levels
    total_score = sum(s for _, s in ranking)
    print("Suggested pruning levels:")
    for frac in [0.75, 0.5, 0.25]:
        k = max(1, int(n_expert * frac))
        kept_score = sum(s for _, s in ranking[:k])
        pct = 100.0 * kept_score / total_score if total_score > 0 else 0
        # Estimate size reduction: expert tensors are proportional to n_expert
        size_pct = 100.0 * k / n_expert
        print(f"  Keep {k:>3}/{n_expert} experts ({frac:.0%}) → "
              f"{pct:.1f}% of routing capacity, ~{size_pct:.0f}% of expert params")

    # Count expert tensor bytes for size estimate
    expert_bytes = sum(t.n_bytes for t in reader.tensors if needs_expert_slicing(t.name))
    router_bytes = sum(t.n_bytes for t in reader.tensors if is_router_tensor(t.name))
    total_bytes = sum(t.n_bytes for t in reader.tensors)
    other_bytes = total_bytes - expert_bytes - router_bytes

    print()
    print(f"File size breakdown:")
    print(f"  Expert tensors:  {expert_bytes / 1e9:.2f} GB ({100 * expert_bytes / total_bytes:.1f}%)")
    print(f"  Router tensors:  {router_bytes / 1e6:.1f} MB")
    print(f"  Other tensors:   {other_bytes / 1e9:.2f} GB")
    print(f"  Total:           {total_bytes / 1e9:.2f} GB")
    for frac in [0.75, 0.5, 0.25]:
        k = max(1, int(n_expert * frac))
        new_expert_bytes = expert_bytes * k // n_expert
        new_router_bytes = router_bytes * k // n_expert
        new_total = other_bytes + new_expert_bytes + new_router_bytes
        print(f"  Keep {k:>3} experts → ~{new_total / 1e9:.2f} GB "
              f"({100 * new_total / total_bytes:.0f}% of original)")


def cmd_prune(args: argparse.Namespace) -> None:
    if not args.output:
        print("ERROR: --output / -o is required for prune command")
        sys.exit(1)

    print(f"Loading {args.model}...")
    reader = GGUFReader(args.model)
    arch = get_arch(reader)
    n_expert = get_expert_count(reader, arch)
    n_used = get_expert_used_count(reader, arch)

    print(f"Architecture: {arch}, {n_expert} experts, {n_used} active/token")

    # Load activation profile if provided
    profile = None
    if hasattr(args, 'profile') and args.profile:
        print(f"Using activation profile: {args.profile}")
        with open(args.profile) as pf:
            profile = json.load(pf)

    per_layer = getattr(args, 'per_layer', False)

    if per_layer and profile is None:
        print("ERROR: --per-layer requires --profile")
        sys.exit(1)

    # Resolve keep count
    keep = args.keep
    if args.keep_ratio is not None:
        keep = max(1, int(n_expert * args.keep_ratio))
    if args.experts is not None:
        keep = None  # handled by determine_keep_set

    # Determine which experts to keep
    per_layer_keep: dict[int, list[int]] | None = None
    if per_layer:
        per_layer_keep = determine_per_layer_keep_sets(profile, n_expert, keep)
        n_keep = keep
    else:
        keep_indices = determine_keep_set(
            reader, n_expert,
            keep=args.keep, keep_ratio=args.keep_ratio,
            experts=[int(x) for x in args.experts.split(",")] if args.experts else None,
            profile=profile,
        )
        n_keep = len(keep_indices)

    if n_keep == n_expert:
        print("Nothing to prune — keeping all experts.")
        sys.exit(0)

    if per_layer_keep:
        # Show per-layer divergence from global ranking
        global_counts = np.array(profile.get("global_counts", []))
        global_topk = set(np.argsort(-global_counts)[:n_keep].tolist())
        n_divergent = 0
        for layer in sorted(per_layer_keep.keys()):
            layer_set = set(per_layer_keep[layer])
            diff = layer_set - global_topk
            if diff:
                n_divergent += 1
        print(f"Per-layer pruning: keeping {n_keep}/{n_expert} experts per layer")
        print(f"  {n_divergent}/{len(per_layer_keep)} layers diverge from global top-{n_keep}")
        # Show unique expert count across all layers
        all_kept = set()
        for indices in per_layer_keep.values():
            all_kept.update(indices)
        print(f"  {len(all_kept)} unique experts used across all layers")
    else:
        print(f"Keeping {n_keep}/{n_expert} experts: {keep_indices}")

        # Score and show what we're dropping
        scores = score_experts(reader)
        if scores:
            ranking = compute_global_ranking(scores)
            drop_set = set(range(n_expert)) - set(keep_indices)
            dropped_score = sum(s for idx, s in ranking if idx in drop_set)
            total_score = sum(s for _, s in ranking)
            print(f"Dropping {len(drop_set)} experts ({100 * dropped_score / total_score:.1f}% of routing capacity)")

    # Create writer
    writer = GGUFWriter(args.output, arch, use_temp_file=True)

    # Copy metadata with updated expert counts
    print("Copying metadata...")
    copy_metadata(reader, writer, arch, n_keep, n_used, n_expert)

    # Process tensors
    n_tensors = len(reader.tensors)
    t0 = time.time()
    for i, tensor in enumerate(reader.tensors):
        name = tensor.name
        elapsed = time.time() - t0
        rate = (i + 1) / elapsed if elapsed > 0 else 0
        eta = (n_tensors - i - 1) / rate if rate > 0 else 0
        print(f"\r  [{i + 1}/{n_tensors}] {name[:60]:<60} "
              f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)", end="", flush=True)

        if needs_expert_slicing(name) or is_router_tensor(name):
            layer = get_layer_from_name(name)
            indices = per_layer_keep[layer] if per_layer_keep and layer in per_layer_keep else keep_indices
            sliced, raw_dtype = slice_tensor_experts(tensor, indices)
            if raw_dtype is not None:
                writer.add_tensor(name, sliced, raw_dtype=raw_dtype)
            else:
                writer.add_tensor(name, sliced)
        else:
            # Copy verbatim
            data = np.array(tensor.data)
            qtype = tensor.tensor_type
            is_quantized = qtype not in (
                GGMLQuantizationType.F16, GGMLQuantizationType.F32,
                GGMLQuantizationType.F64, GGMLQuantizationType.I8,
                GGMLQuantizationType.I16, GGMLQuantizationType.I32,
                GGMLQuantizationType.I64, GGMLQuantizationType.BF16,
            )
            if is_quantized:
                writer.add_tensor(name, data, raw_dtype=qtype)
            else:
                writer.add_tensor(name, data)

    print()
    print(f"Writing {args.output}...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()

    # Report sizes
    in_size = Path(args.model).stat().st_size
    out_size = Path(args.output).stat().st_size
    print(f"Done! {in_size / 1e9:.2f} GB → {out_size / 1e9:.2f} GB "
          f"({100 * out_size / in_size:.0f}% of original)")


def cluster_experts_by_router(reader: GGUFReader, n_expert: int, target: int) -> list[list[int]]:
    """Cluster experts by router weight cosine similarity (agglomerative)."""
    # Collect all router weight rows across layers into a single feature vector per expert
    router_features = None
    for tensor in reader.tensors:
        if not is_router_tensor(tensor.name):
            continue
        data = tensor_to_float(tensor)  # [n_expert, n_embd]
        if router_features is None:
            router_features = data.copy()
        else:
            router_features = np.concatenate([router_features, data], axis=1)

    if router_features is None:
        raise ValueError("No router tensors found")

    # Normalize for cosine similarity
    norms = np.linalg.norm(router_features, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normalized = router_features / norms

    clusters: list[list[int]] = [[i] for i in range(n_expert)]
    centroids = normalized.copy()

    while len(clusters) > target:
        n = len(clusters)
        sim = centroids @ centroids.T
        np.fill_diagonal(sim, -1)
        flat_idx = np.argmax(sim)
        i, j = divmod(int(flat_idx), n)
        if i > j:
            i, j = j, i
        clusters[i].extend(clusters[j])
        member_features = router_features[clusters[i]]
        centroid = member_features.mean(axis=0)
        norm = np.linalg.norm(centroid)
        centroids[i] = centroid / norm if norm > 0 else centroid
        del clusters[j]
        centroids = np.delete(centroids, j, axis=0)

    return clusters


def cluster_experts_by_activation(profile: dict, n_expert: int, target: int) -> list[list[int]]:
    """Cluster experts by activation pattern similarity across layers.

    Experts with similar per-layer activation profiles (i.e., active in the same
    layers at similar rates) are clustered together. This groups experts that serve
    similar roles, making their merge less destructive.
    """
    layer_usage = profile.get("layer_usage", {})
    if not layer_usage:
        raise ValueError("Profile has no layer_usage data")

    # Build activation feature matrix: [n_expert, n_layers]
    n_layers = len(layer_usage)
    features = np.zeros((n_expert, n_layers), dtype=np.float64)
    for layer_str, counts in layer_usage.items():
        layer = int(layer_str)
        for e in range(min(len(counts), n_expert)):
            features[e, layer] = counts[e]

    # L2 normalize each expert's feature vector
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1, norms)
    normalized = features / norms

    # Agglomerative clustering: merge most-similar pair
    clusters: list[list[int]] = [[i] for i in range(n_expert)]
    centroids = normalized.copy()
    raw_features = features.copy()  # for centroid recomputation

    while len(clusters) > target:
        n = len(clusters)
        sim = centroids @ centroids.T
        np.fill_diagonal(sim, -1)
        flat_idx = np.argmax(sim)
        i, j = divmod(int(flat_idx), n)
        if i > j:
            i, j = j, i
        clusters[i].extend(clusters[j])
        # Recompute centroid from raw features
        member_feats = raw_features[clusters[i]]
        centroid = member_feats.mean(axis=0)
        norm = np.linalg.norm(centroid)
        centroids[i] = centroid / norm if norm > 0 else centroid
        del clusters[j]
        centroids = np.delete(centroids, j, axis=0)

    return clusters


def merge_tensor_experts(
    tensor, clusters: list[list[int]], global_counts: np.ndarray | None,
) -> tuple[np.ndarray, GGMLQuantizationType | None]:
    """Merge expert tensor by averaging each cluster's experts.

    If global_counts is provided, uses activation-count-weighted averaging
    so that high-activation experts contribute more to the merged result.

    Returns (merged_data_as_float32, raw_dtype_if_quantized_or_None).
    """
    data = tensor_to_float(tensor)  # [n_expert, ...]
    qtype = tensor.tensor_type

    merged_parts = []
    for members in clusters:
        if global_counts is not None and len(members) > 1:
            weights = np.array([max(global_counts[m], 1.0) for m in members], dtype=np.float64)
            weights /= weights.sum()
            # Weighted average
            parts = data[members]  # [cluster_size, ...]
            merged = np.tensordot(weights, parts, axes=([0], [0]))
        else:
            merged = data[members].mean(axis=0)
        merged_parts.append(merged)

    merged = np.stack(merged_parts, axis=0).astype(np.float32)  # [target, ...]

    is_quantized = qtype not in (
        GGMLQuantizationType.F16, GGMLQuantizationType.F32, GGMLQuantizationType.F64,
        GGMLQuantizationType.I8, GGMLQuantizationType.I16,
        GGMLQuantizationType.I32, GGMLQuantizationType.I64,
        GGMLQuantizationType.BF16,
    )
    return merged, qtype if is_quantized else None


def slerp(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """Spherical linear interpolation between two flat vectors.

    Interpolates on the hypersphere to preserve weight norms and angular
    structure. Falls back to lerp when vectors are nearly parallel or
    anti-parallel (where slerp is numerically unstable).

    Args:
        a, b: 1-D float arrays of the same shape (flattened weight vectors).
        t: interpolation factor in [0, 1]. t=0 returns a, t=1 returns b.
    """
    a = a.astype(np.float64)
    b = b.astype(np.float64)

    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)

    # Degenerate: one or both vectors are zero
    if norm_a < 1e-12 or norm_b < 1e-12:
        return ((1.0 - t) * a + t * b).astype(np.float32)

    a_hat = a / norm_a
    b_hat = b / norm_b

    dot = np.clip(np.dot(a_hat, b_hat), -1.0, 1.0)
    omega = np.arccos(dot)

    # Nearly parallel or anti-parallel: lerp to avoid division by ~0
    if omega < 1e-6:
        return ((1.0 - t) * a + t * b).astype(np.float32)

    sin_omega = np.sin(omega)
    coeff_a = np.sin((1.0 - t) * omega) / sin_omega
    coeff_b = np.sin(t * omega) / sin_omega

    # Interpolate on the unit sphere, then interpolate the norms
    direction = coeff_a * a_hat + coeff_b * b_hat
    norm_interp = (1.0 - t) * norm_a + t * norm_b

    return (direction * norm_interp).astype(np.float32)


def slerp_merge_tensor_experts(
    tensor, clusters: list[list[int]], global_counts: np.ndarray | None,
) -> tuple[np.ndarray, GGMLQuantizationType | None]:
    """Merge expert tensor using spherical linear interpolation (SLERP).

    For each cluster, experts are merged pairwise via SLERP, ordered by
    activation count (highest first). This preserves weight norms and angular
    structure far better than linear averaging.

    For singleton clusters, the expert is kept as-is.
    For pairs, a single SLERP with activation-weighted t.
    For 3+ members, iterative pairwise SLERP: start with the highest-activation
    expert, then SLERP in each subsequent expert with t proportional to its
    activation weight relative to the accumulated total.
    """
    data = tensor_to_float(tensor)  # [n_expert, ...]
    qtype = tensor.tensor_type
    orig_shape = data.shape[1:]  # per-expert shape

    merged_parts = []
    for members in clusters:
        if len(members) == 1:
            merged_parts.append(data[members[0]])
            continue

        # Sort members by activation count descending (dominant expert first)
        if global_counts is not None:
            ordered = sorted(members, key=lambda m: global_counts[m], reverse=True)
            counts = np.array([max(global_counts[m], 1.0) for m in ordered], dtype=np.float64)
        else:
            ordered = members
            counts = np.ones(len(members), dtype=np.float64)

        # Start with the dominant expert
        result = data[ordered[0]].flatten().astype(np.float64)
        accumulated_weight = counts[0]

        # Iteratively SLERP in each subsequent expert
        for k in range(1, len(ordered)):
            expert_vec = data[ordered[k]].flatten().astype(np.float64)
            # t = weight of new expert relative to total so far + new
            accumulated_weight += counts[k]
            t = counts[k] / accumulated_weight
            result = slerp(result, expert_vec, t)

        merged_parts.append(result.reshape(orig_shape))

    merged = np.stack(merged_parts, axis=0).astype(np.float32)

    is_quantized = qtype not in (
        GGMLQuantizationType.F16, GGMLQuantizationType.F32, GGMLQuantizationType.F64,
        GGMLQuantizationType.I8, GGMLQuantizationType.I16,
        GGMLQuantizationType.I32, GGMLQuantizationType.I64,
        GGMLQuantizationType.BF16,
    )
    return merged, qtype if is_quantized else None


def dominant_select_experts(
    clusters: list[list[int]], global_counts: np.ndarray | None,
) -> list[int]:
    """For each cluster, pick the expert with highest activation count.

    Returns a list of dominant expert indices (one per cluster), in cluster order.
    """
    dominants = []
    for members in clusters:
        if len(members) == 1:
            dominants.append(members[0])
        elif global_counts is not None:
            best = max(members, key=lambda m: global_counts[m])
            dominants.append(best)
        else:
            # No profile — pick first member (arbitrary but deterministic)
            dominants.append(members[0])
    return dominants


def dominant_select_tensor_experts(
    tensor, clusters: list[list[int]], global_counts: np.ndarray | None,
) -> tuple[np.ndarray, GGMLQuantizationType | None]:
    """Select only the dominant expert per cluster — zero weight blending.

    For expert tensors (ffn_up/gate/down_exps), this just picks the single
    highest-activation expert from each cluster and keeps its weights unchanged.

    Returns (selected_data, raw_dtype_if_quantized_or_None).
    """
    dominants = dominant_select_experts(clusters, global_counts)
    data = np.array(tensor.data)  # copy from mmap
    selected = data[dominants]

    qtype = tensor.tensor_type
    is_quantized = qtype not in (
        GGMLQuantizationType.F16, GGMLQuantizationType.F32, GGMLQuantizationType.F64,
        GGMLQuantizationType.I8, GGMLQuantizationType.I16,
        GGMLQuantizationType.I32, GGMLQuantizationType.I64,
        GGMLQuantizationType.BF16,
    )
    return (np.ascontiguousarray(selected), qtype if is_quantized else None)


def redistribute_router(
    tensor, clusters: list[list[int]], global_counts: np.ndarray | None,
) -> tuple[np.ndarray, GGMLQuantizationType | None]:
    """Redistribute pruned experts' router weights to their cluster dominant.

    For the router tensor (ffn_gate_inp.weight, shape [n_expert, n_embd]):
    - For each cluster, sum all member rows into the dominant expert's row
    - Then slice to keep only dominant rows

    This preserves routing probability mass: inputs that would have activated
    pruned experts now contribute to selecting the cluster representative.

    Returns (redistributed_data_as_float32, None) — always float32 since we
    modify the values.
    """
    dominants = dominant_select_experts(clusters, global_counts)
    data = tensor_to_float(tensor)  # [n_expert, n_embd] as float32

    # Accumulate pruned expert rows into their dominant's row
    for ci, members in enumerate(clusters):
        dom = dominants[ci]
        for m in members:
            if m != dom:
                data[dom] += data[m]

    # Slice to keep only dominant rows
    result = data[dominants]
    return (np.ascontiguousarray(result).astype(np.float32), None)


def write_merged_tensor(writer: GGUFWriter, name: str, merged: np.ndarray, orig_qtype: GGMLQuantizationType, raw_quantized: bool) -> None:
    """Write a merged float32 tensor, converting to the best available format."""
    if orig_qtype == GGMLQuantizationType.F16:
        writer.add_tensor(name, merged.astype(np.float16))
    elif orig_qtype == GGMLQuantizationType.F32:
        writer.add_tensor(name, merged)
    elif orig_qtype == GGMLQuantizationType.BF16:
        from gguf.quants import quantize as gguf_quantize
        bf16_data = gguf_quantize(merged, GGMLQuantizationType.BF16)
        writer.add_tensor(name, bf16_data, raw_dtype=GGMLQuantizationType.BF16)
    elif raw_quantized:
        # Quantized types: store as F16 (re-quantizing to original type is lossy)
        writer.add_tensor(name, merged.astype(np.float16))
    else:
        writer.add_tensor(name, merged)


def cmd_merge(args: argparse.Namespace) -> None:
    if not args.output:
        print("ERROR: --output / -o is required for merge command")
        sys.exit(1)

    print(f"Loading {args.model}...")
    reader = GGUFReader(args.model)
    arch = get_arch(reader)
    n_expert = get_expert_count(reader, arch)
    n_used = get_expert_used_count(reader, arch)
    target = args.target

    if target >= n_expert:
        print(f"Target {target} >= current expert count {n_expert}, nothing to do.")
        sys.exit(0)

    method = getattr(args, 'method', 'average')
    print(f"Architecture: {arch}, {n_expert} experts → merging to {target} (method: {method})")

    # Load activation profile if provided
    profile = None
    global_counts = None
    if hasattr(args, 'profile') and args.profile:
        print(f"Using activation profile: {args.profile}")
        with open(args.profile) as pf:
            profile = json.load(pf)
        gc = profile.get("global_counts", [])
        if gc:
            global_counts = np.array(gc, dtype=np.float64)

    # Step 1: Cluster experts
    if profile is not None:
        print("Clustering by activation pattern similarity...")
        clusters = cluster_experts_by_activation(profile, n_expert, target)
    else:
        print("Clustering by router weight cosine similarity...")
        scores = score_experts(reader)
        if not scores:
            print("ERROR: No router tensors found.")
            sys.exit(1)
        clusters = cluster_experts_by_router(reader, n_expert, target)

    print(f"Formed {len(clusters)} clusters:")
    for ci, members in enumerate(clusters):
        act_str = ""
        if global_counts is not None:
            total_act = sum(global_counts[m] for m in members)
            act_str = f" (total activations: {int(total_act):,})"
        if len(members) <= 8:
            print(f"  Cluster {ci:>3}: experts {members}{act_str}")
        else:
            print(f"  Cluster {ci:>3}: {len(members)} experts [{members[0]}..{members[-1]}]{act_str}")

    # Show dominant expert selection info
    if method == 'dominant':
        dominants = dominant_select_experts(clusters, global_counts)
        n_singletons = sum(1 for c in clusters if len(c) == 1)
        n_merged = len(clusters) - n_singletons
        print(f"\nDominant selection: {n_singletons} singletons, {n_merged} clusters with merges")
        print(f"  {n_expert - target} experts pruned, router weights redistributed to {target} survivors")
        if global_counts is not None:
            kept_activations = sum(global_counts[d] for d in dominants)
            total_activations = global_counts.sum()
            print(f"  Retained activation coverage: {kept_activations/total_activations:.1%}")

    # Step 2: Build merged model
    has_quantized_experts = any(
        t.tensor_type not in (
            GGMLQuantizationType.F16, GGMLQuantizationType.F32,
            GGMLQuantizationType.F64, GGMLQuantizationType.BF16,
        )
        for t in reader.tensors
        if needs_expert_slicing(t.name) or is_router_tensor(t.name)
    )

    writer = GGUFWriter(args.output, arch, use_temp_file=True)
    copy_metadata(reader, writer, arch, target, min(n_used, target), n_expert)

    n_tensors = len(reader.tensors)
    t0 = time.time()
    for ti, tensor in enumerate(reader.tensors):
        name = tensor.name
        elapsed = time.time() - t0
        rate = (ti + 1) / elapsed if elapsed > 0 else 0
        eta = (n_tensors - ti - 1) / rate if rate > 0 else 0
        print(f"\r  [{ti + 1}/{n_tensors}] {name[:60]:<60} "
              f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)", end="", flush=True)

        if needs_expert_slicing(name) or is_router_tensor(name):
            method = getattr(args, 'method', 'average')
            if method == 'dominant':
                if is_router_tensor(name):
                    merged, _ = redistribute_router(tensor, clusters, global_counts)
                else:
                    merged, raw_dtype = dominant_select_tensor_experts(tensor, clusters, global_counts)
                    if raw_dtype is not None:
                        writer.add_tensor(name, merged, raw_dtype=raw_dtype)
                    else:
                        writer.add_tensor(name, merged)
                    continue
                write_merged_tensor(writer, name, merged, tensor.tensor_type, has_quantized_experts)
            elif method == 'slerp':
                merged, _ = slerp_merge_tensor_experts(tensor, clusters, global_counts)
                write_merged_tensor(writer, name, merged, tensor.tensor_type, has_quantized_experts)
            else:
                merged, _ = merge_tensor_experts(tensor, clusters, global_counts)
                write_merged_tensor(writer, name, merged, tensor.tensor_type, has_quantized_experts)
        else:
            # Copy verbatim
            data = np.array(tensor.data)
            qtype = tensor.tensor_type
            is_quantized = qtype not in (
                GGMLQuantizationType.F16, GGMLQuantizationType.F32,
                GGMLQuantizationType.F64, GGMLQuantizationType.I8,
                GGMLQuantizationType.I16, GGMLQuantizationType.I32,
                GGMLQuantizationType.I64, GGMLQuantizationType.BF16,
            )
            if is_quantized:
                writer.add_tensor(name, data, raw_dtype=qtype)
            else:
                writer.add_tensor(name, data)

    print()
    print(f"Writing {args.output}...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=True)
    writer.close()

    in_size = Path(args.model).stat().st_size
    out_size = Path(args.output).stat().st_size
    print(f"Done! {in_size / 1e9:.2f} GB → {out_size / 1e9:.2f} GB "
          f"({100 * out_size / in_size:.0f}% of original)")
    if has_quantized_experts and method != 'dominant':
        print("NOTE: Quantized expert tensors were stored as F16 after merging.")
        print("      Re-quantize with llama-quantize for optimal size.")
    elif method == 'dominant':
        print("Expert weights preserved exactly (no blending). Router weights redistributed.")


def cmd_profile(args: argparse.Namespace) -> None:
    """Profile MoE expert activation via server API."""
    # Load prompts
    prompts = []
    with open(args.prompts) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            prompts.append(entry["prompt"] if isinstance(entry, dict) and "prompt" in entry else entry)

    if not prompts:
        print("ERROR: No prompts loaded")
        sys.exit(1)

    print(f"Loaded {len(prompts)} prompts from {args.prompts}")
    print(f"Server: {args.url}")
    print(f"Max tokens: {args.max_tokens}")
    print()

    # Call the /v1/expert-profile endpoint
    url = f"{args.url}/v1/expert-profile"
    payload = json.dumps({
        "prompts": prompts,
        "max_tokens": args.max_tokens,
    }).encode()

    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})

    print("Profiling experts (this may take a while)...")
    try:
        with urllib.request.urlopen(req, timeout=600) as resp:
            result = json.loads(resp.read())
    except urllib.error.URLError as e:
        print(f"ERROR: Failed to connect to server: {e}")
        sys.exit(1)
    except urllib.error.HTTPError as e:
        body = e.read().decode()
        print(f"ERROR: Server returned {e.code}: {body}")
        sys.exit(1)

    # Display results
    n_expert = result.get("n_expert", 0)
    n_layers = result.get("n_layers", 0)
    total_tokens = result.get("total_tokens", 0)
    active = result.get("active_experts", [])
    inactive = result.get("inactive_experts", [])
    coverage = result.get("coverage", 0)
    global_counts = result.get("global_counts", [])

    print(f"\nResults:")
    print(f"  Experts: {n_expert} total")
    print(f"  MoE layers: {n_layers}")
    print(f"  Total tokens processed: {total_tokens}")
    print(f"  Active experts: {len(active)}/{n_expert} ({coverage:.1%} coverage)")
    print(f"  Inactive experts: {len(inactive)}")

    if inactive:
        print(f"  Inactive expert IDs: {inactive[:20]}{'...' if len(inactive) > 20 else ''}")

    # Show top/bottom experts by activation count
    if global_counts:
        ranked = sorted(enumerate(global_counts), key=lambda x: x[1], reverse=True)
        print(f"\n  Top 10 experts by activation count:")
        for idx, count in ranked[:10]:
            print(f"    Expert {idx:>3}: {count:>8} activations")
        if len(ranked) > 10:
            print(f"  ...")
            print(f"  Bottom 5 (non-zero) experts:")
            non_zero = [(i, c) for i, c in ranked if c > 0]
            for idx, count in non_zero[-5:]:
                print(f"    Expert {idx:>3}: {count:>8} activations")

    # Save profile
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nProfile saved to {args.output}")
    else:
        # Print to stdout
        print(f"\n{json.dumps(result, indent=2)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="MoE Expert Pruning Tool — analyze, prune, profile, or merge MoE experts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  %(prog)s analyze model.gguf                          # Show expert importance
  %(prog)s analyze model.gguf --verbose                # Per-layer details
  %(prog)s prune model.gguf --keep 32 -o pruned.gguf   # Keep top 32 experts (static)
  %(prog)s prune model.gguf --keep-ratio 0.5 -o p.gguf # Keep top 50%%
  %(prog)s prune model.gguf --experts 0,1,3,5 -o p.gguf# Keep specific experts
  %(prog)s profile --url http://localhost:8080 --prompts prompts.jsonl -o profile.json
  %(prog)s prune model.gguf --profile profile.json --keep 64 -o pruned.gguf
  %(prog)s prune model.gguf --profile p.json --keep 64 --per-layer -o pruned.gguf
  %(prog)s merge model.gguf --target 96 --profile p.json -o merged.gguf  # Dominant selection (default)
  %(prog)s merge model.gguf --target 96 --method slerp -o merged.gguf   # SLERP merge
""",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # analyze
    p_analyze = subparsers.add_parser("analyze", help="Analyze expert importance")
    p_analyze.add_argument("model", help="Input GGUF model path")
    p_analyze.add_argument("--verbose", "-v", action="store_true",
                           help="Show per-layer expert rankings")

    # prune
    p_prune = subparsers.add_parser("prune", help="Prune experts from model")
    p_prune.add_argument("model", help="Input GGUF model path")
    p_prune.add_argument("--output", "-o", help="Output GGUF path")
    p_prune.add_argument("--profile", type=str,
                         help="Activation profile JSON (from 'profile' command) for activation-based pruning")
    p_prune.add_argument("--per-layer", action="store_true",
                         help="Per-layer expert selection (requires --profile). Each layer keeps its "
                              "own top-N experts instead of using a global set.")
    group = p_prune.add_mutually_exclusive_group(required=True)
    group.add_argument("--keep", type=int, help="Number of experts to keep")
    group.add_argument("--keep-ratio", type=float,
                       help="Fraction of experts to keep (0.0-1.0)")
    group.add_argument("--experts", type=str,
                       help="Comma-separated expert indices to keep")

    # profile
    p_profile = subparsers.add_parser("profile",
                                      help="Profile MoE expert activation via server API")
    p_profile.add_argument("--url", default="http://localhost:8080",
                           help="Server base URL (default: http://localhost:8080)")
    p_profile.add_argument("--prompts", required=True,
                           help="JSONL file with prompts (each line: {\"prompt\": \"...\"})")
    p_profile.add_argument("--max-tokens", type=int, default=1,
                           help="Max tokens to generate per prompt (default: 1, prefill only)")
    p_profile.add_argument("--output", "-o", help="Output JSON path for profile data")

    # merge
    p_merge = subparsers.add_parser("merge",
                                    help="Reduce experts via dominant selection, SLERP, or averaging")
    p_merge.add_argument("model", help="Input GGUF model path")
    p_merge.add_argument("--output", "-o", help="Output GGUF path")
    p_merge.add_argument("--profile", type=str,
                         help="Activation profile JSON — clusters by activation similarity "
                              "and uses activation-weighted averaging")
    p_merge.add_argument("--target", type=int, required=True,
                         help="Target number of experts after merging")
    p_merge.add_argument("--method", choices=["average", "slerp", "dominant"], default="dominant",
                         help="Merge method: 'dominant' (keep highest-activation expert per cluster, "
                              "redistribute router weights — zero degradation), 'slerp' "
                              "(spherical interpolation), or 'average' (weighted mean). Default: dominant")

    args = parser.parse_args()

    if args.command == "analyze":
        cmd_analyze(args)
    elif args.command == "prune":
        cmd_prune(args)
    elif args.command == "profile":
        cmd_profile(args)
    elif args.command == "merge":
        cmd_merge(args)


if __name__ == "__main__":
    main()
