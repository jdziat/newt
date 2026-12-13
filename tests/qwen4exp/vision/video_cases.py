"""Expected tokenization of Qwen4 video clips (W8d), from the HF code the checkpoint pins:
  - smart_resize: transformers video_processing_qwen3_vl.smart_resize (imported, not re-implemented)
  - the prompt expansion: processing_qwen4.Qwen4VLProcessor.replace_video_token / _calculate_timestamps / _expand_pad_ids (transcribed below: the checkpoint's
    own module is remote code and is never executed here), spliced in TOKEN space, so the template's own <|vision_start|> ... <|vision_end|> stay around it.
  video_cases.py OUT.json [--patch 4 --merge 2 --min 4096 --max 25165824 --group-tokens 4096]
OUT.json: {"cases": [{name, n_frames, width, height, fps, frame_indices|null, target: [w, h], grid: [t, h, w], segments: [str], n_groups, tokens_per_group}]}
`segments` are the text between the image chunks: segments[0] precedes the first group, segments[g] sits between groups g-1 and g, the last follows the last one;
the C++ test tokenizes each with special-token parsing and compares them with the text chunks.
Run with python3 -P (the system transformers has the video processor; the qwen4 reference venv has no torchvision)."""
import argparse
import json
import math

from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize


def calculate_timestamps(indices, video_fps, merge_size=2):
    # processing_qwen4.py Qwen4VLProcessor._calculate_timestamps (timestamp_anchor defaults to "midpoint")
    indices = list(indices)
    if len(indices) % merge_size != 0:
        indices.extend(indices[-1] for _ in range(merge_size - len(indices) % merge_size))
    timestamps = [idx / video_fps for idx in indices]
    return [(timestamps[i] + timestamps[i + merge_size - 1]) / 2 for i in range(0, len(timestamps), merge_size)]


def expansion_segments(n_groups, stamps):
    # <|vision_start|> {<T seconds><|vision_start|> <pads> <|vision_end|>}* <|vision_end|>   (the pads are the image chunks)
    segs = ["<|vision_start|>" + f"<{stamps[0]:.1f} seconds><|vision_start|>"]
    for g in range(1, n_groups):
        segs.append("<|vision_end|>" + f"<{stamps[g]:.1f} seconds><|vision_start|>")
    segs.append("<|vision_end|><|vision_end|>")
    return segs


def case(name, n, w, h, fps, indices, a):
    factor = a.patch * a.merge
    hb, wb = smart_resize(n, h, w, temporal_factor=2, factor=factor, min_pixels=a.min, max_pixels=a.max)
    cap = a.group_tokens * factor * factor
    if wb * hb > cap:   # the runtime's own bound (not the reference's): one group keeps at most group_tokens merged tokens
        beta = math.sqrt(wb * hb / cap)
        hb, wb = max(factor, math.floor(hb / beta / factor) * factor), max(factor, math.floor(wb / beta / factor) * factor)
    g = (n + 1) // 2
    stamps = calculate_timestamps(indices if indices is not None else list(range(n)), fps)
    return dict(name=name, n_frames=n, width=w, height=h, fps=fps, frame_indices=indices, target=[wb, hb], grid=[g, hb // a.patch, wb // a.patch],
                segments=expansion_segments(g, stamps), n_groups=g, tokens_per_group=(hb // a.patch // a.merge) * (wb // a.patch // a.merge))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--patch", type=int, default=4)
    ap.add_argument("--merge", type=int, default=2)
    ap.add_argument("--min", type=int, default=4096)
    ap.add_argument("--max", type=int, default=25165824)
    ap.add_argument("--group-tokens", type=int, default=4096)
    a = ap.parse_args()
    cases = [
        case("even4_native", 4, 48, 32, 2.0, None, a),                   # t = 0.25 -> "0.2", then 1.25 ...: banker's tie in the format
        case("odd5", 5, 40, 30, 2.0, None, a),                           # the last frame repeated: group 3 is (4, 4)
        case("sampled_from_24fps", 6, 64, 48, 24.0, [0, 12, 24, 36, 48, 60], a),   # the original fps and indices (the HF metadata form)
        case("fps_fraction", 4, 33, 47, 0.5, None, a),                    # odd sizes: smart_resize rounds to the factor
        case("tie_height", 4, 40, 80, 1.0, None, a),                      # height 80 / factor 8 = 10 exact; plus a half-even tie below
        case("tie_round", 2, 8 * 5 + 4, 8 * 5 + 4, 3.0, None, a),         # 44 / 8 = 5.5: Python round() -> 6 (even), C++ std::round -> 6 as well; 52/8 = 6.5 below
        case("tie_round_down", 2, 52, 52, 3.0, None, a),                  # 52 / 8 = 6.5: Python round() -> 6, std::round -> 7
        case("upscale_small", 2, 8, 8, 2.0, None, a),                     # below min_pixels: scaled up
        case("tiny_side", 4, 6, 100, 2.0, None, a),                       # one side below the factor: scaled by max(factor/h, factor/w)
        case("wide", 8, 160, 16, 4.0, [0, 1, 2, 3, 4, 5, 6, 7], a),
        case("many_frames_budget", 8, 4000, 3000, 2.0, None, a),          # over the group token cap: bounded by the runtime
    ]
    json.dump({"patch": a.patch, "merge": a.merge, "min": a.min, "max": a.max, "group_tokens": a.group_tokens, "cases": cases}, open(a.out, "w"), indent=1)
    for c in cases:
        print(c["name"], c["target"], c["grid"], c["segments"][0], c["segments"][-2][:40] if len(c["segments"]) > 2 else "")
