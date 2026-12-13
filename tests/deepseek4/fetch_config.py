"""Download DeepSeek-V4-Flash-0731 reference files into tests/deepseek4/hf/ (gitignored)
and print the values the design spec lists as unknown. Files are untrusted data: this
script only reads them as JSON/text and never imports or executes them."""
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO = "deepseek-ai/DeepSeek-V4-Flash-0731"
BASE = f"https://huggingface.co/{REPO}/raw/main/"
FILES = ["config.json", "inference/model.py", "inference/kernel.py",
         "inference/convert.py", "model.safetensors.index.json"]
OUT = Path(__file__).resolve().parent / "hf"


def fetch(name: str) -> Path:
    dst = OUT / name
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        with urllib.request.urlopen(BASE + name, timeout=120) as r:
            dst.write_bytes(r.read())
    return dst


def main() -> int:
    for f in FILES:
        fetch(f)
    cfg = json.loads((OUT / "config.json").read_text())
    keys = ["num_hash_layers", "swiglu_limit", "routed_scaling_factor", "scoring_func", "rope_theta",
            "compress_rope_theta", "rope_scaling", "hc_mult", "hc_sinkhorn_iters", "hc_eps",
            "sliding_window", "index_n_heads", "index_head_dim", "index_topk", "o_groups",
            "o_lora_rank", "q_lora_rank", "qk_rope_head_dim", "head_dim", "dspark_block_size",
            "dspark_noise_token_id", "dspark_target_layer_ids", "dspark_markov_rank",
            "num_nextn_predict_layers", "norm_topk_prob"]
    for k in keys:
        print(f"{k} = {cfg.get(k)}")
    idx = json.loads((OUT / "model.safetensors.index.json").read_text())["weight_map"]
    print("tensors:", len(idx))
    for pat in (r"layers\.0\.", r"layers\.2\.", r"layers\.3\.", r"mtp\.0\."):
        names = sorted(k for k in idx if re.match(pat, k) and (".experts." not in k or ".experts.0." in k))
        print(f"-- {pat}: {len(names)} names (expert 0 only)")
        for n in names:
            print("  ", n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
