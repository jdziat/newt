#!/usr/bin/env python3
"""fp32 CPU oracle for the Krea-2-Turbo TEXT CONDITIONING path.

Reproduces, in float32 on the CPU, everything the reference pipeline does between
a prompt string and the fused text stream the Krea-2 DiT consumes:

  1. tokenize exactly as `Krea2Pipeline.get_text_hidden_states` does
       text   = prompt_template_encode_prefix + prompt
       tokens = tokenizer(text, truncation=True, padding="max_length",
                          max_length=512 + 34 - 5 = 541)          # right padding, PAD = <|endoftext|>
       ids    = cat([tokens.input_ids, suffix_ids])               # -> 546 ids
       mask   = cat([tokens.attention_mask, ones(5)]).bool()
     i.e. the padded layout  [prefix | prompt | PAD... | suffix].
  2. cumulative-valid mRoPE positions:
       position_ids = (mask.long().cumsum(-1) - 1).clamp(min=0)   # broadcast to the 3 axes
  3. Qwen3-VL text model forward with `output_hidden_states=True`,
     stack the taps (2, 5, ..., 35), drop the first 34 tokens from BOTH the
     hidden states and the mask.
  4. `Krea2TextFusion` in fp32 straight off the Krea-2 transformer safetensors
     (`txtfusion.*`): 2 layerwise blocks over the tap axis (NO mask -- the
     reference passes none there), the `projector` collapse, then 2 refiner
     blocks over the token axis WITH the key-padding mask.

Writes, into <out_dir>:
  meta.txt                  -- txt/rdim/taps/pad_id/... key-value pairs
  tokens.txt                -- one line per token: "<idx> <id> <mask>" (full 546)
  ref_tokens_valid.txt      -- the VALID token ids only, one per line
  ref_mask_<tag>.bin        -- float32 [T_kept] mask after the 34-token drop
  ref_fused_text_<tag>.bin  -- float32 [T_valid, 2560] fused text, VALID rows only

Usage:
  python3 tests/krea2-encoder-parity-ref.py <out_dir> \
      [--te ~/models/qwen3-vl-4b-hf] \
      [--transformer ~/models/krea2-turbo/diffusers/transformer] \
      [--prompt "a photorealistic red apple on a wooden table"]
"""

import argparse
import glob
import json
import os
import struct
import sys

import torch
import torch.nn.functional as F

PROMPT_PREFIX = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, quantity, text, "
    "spatial relationships of the objects and background:<|im_end|>\n<|im_start|>user\n"
)
PROMPT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"
START_IDX = 34            # prompt_template_encode_start_idx
NUM_SUFFIX_TOKENS = 5     # prompt_template_encode_num_suffix_tokens
MAX_SEQUENCE_LENGTH = 512
SELECT_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
DEFAULT_PROMPT = "a photorealistic red apple on a wooden table"


def write_bin(path, tensor):
    a = tensor.detach().to(torch.float32).contiguous().reshape(-1).numpy()
    with open(path, "wb") as f:
        f.write(a.tobytes())
    print(f"  wrote {path} ({a.size} floats)")


def rms_norm(x, scale, eps):
    """Krea2RMSNorm: zero-centered scale, effective multiplier is (1 + weight)."""
    return F.rms_norm(x.float(), (x.shape[-1],), weight=scale.float() + 1.0, eps=eps)


class FusionBlock:
    """Krea2TextFusionBlock straight off the checkpoint tensor names."""

    def __init__(self, sd, prefix, heads, eps):
        g = lambda n: sd[f"{prefix}.{n}"].float()
        self.prenorm = g("prenorm.scale")
        self.postnorm = g("postnorm.scale")
        self.wq = g("attn.wq.weight")
        self.wk = g("attn.wk.weight")
        self.wv = g("attn.wv.weight")
        self.wo = g("attn.wo.weight")
        self.wg = g("attn.gate.weight")
        self.qnorm = g("attn.qknorm.qnorm.scale")
        self.knorm = g("attn.qknorm.knorm.scale")
        self.mlp_gate = g("mlp.gate.weight")
        self.mlp_up = g("mlp.up.weight")
        self.mlp_down = g("mlp.down.weight")
        self.heads = heads
        self.eps = eps

    def attn(self, x, mask):
        # x: [B, S, D]; mask: [B, 1, 1, S] bool key-padding mask or None
        B, S, D = x.shape
        hd = D // self.heads
        q = F.linear(x, self.wq).unflatten(-1, (self.heads, hd))
        k = F.linear(x, self.wk).unflatten(-1, (self.heads, hd))
        v = F.linear(x, self.wv).unflatten(-1, (self.heads, hd))
        gate = F.linear(x, self.wg)
        q = rms_norm(q, self.qnorm, self.eps)
        k = rms_norm(k, self.knorm, self.eps)
        # no rotary embeddings in the fusion stage
        o = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
        )
        o = o.transpose(1, 2).flatten(2, 3)
        o = o * torch.sigmoid(gate)
        return F.linear(o, self.wo)

    def __call__(self, x, mask=None):
        x = x + self.attn(rms_norm(x, self.prenorm, self.eps), mask)
        h = rms_norm(x, self.postnorm, self.eps)
        h = F.linear(F.silu(F.linear(h, self.mlp_gate)) * F.linear(h, self.mlp_up), self.mlp_down)
        return x + h


def load_txtfusion(transformer_dir):
    from safetensors.torch import load_file

    sd = {}
    for path in sorted(glob.glob(os.path.join(transformer_dir, "*.safetensors"))):
        part = load_file(path)
        for k, v in part.items():
            if k.startswith("txtfusion."):
                sd[k] = v
    if not sd:
        raise SystemExit(f"no txtfusion.* tensors under {transformer_dir}")
    return sd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--te", default=os.path.expanduser("~/models/qwen3-vl-4b-hf"))
    ap.add_argument(
        "--transformer", default=os.path.expanduser("~/models/krea2-turbo/diffusers/transformer")
    )
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--tag", default="apple")
    ap.add_argument("--eps", type=float, default=1e-5)
    ap.add_argument("--dump-stages", action="store_true",
                    help="also dump per-stage tensors (taps/layerwise/projector) for bisecting")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_grad_enabled(False)

    from transformers import AutoTokenizer, AutoConfig, AutoModelForImageTextToText

    tok = AutoTokenizer.from_pretrained(args.te)
    print(f"pad_token={tok.pad_token!r} pad_token_id={tok.pad_token_id} padding_side={tok.padding_side}")

    # ---- 1. the padded [prefix | prompt | PAD... | suffix] layout -------------
    text = PROMPT_PREFIX + args.prompt
    max_length = MAX_SEQUENCE_LENGTH + START_IDX - NUM_SUFFIX_TOKENS  # 541
    body = tok([text], truncation=True, padding="max_length", max_length=max_length, return_tensors="pt")
    suffix = tok([PROMPT_SUFFIX], return_tensors="pt")
    assert suffix.input_ids.shape[1] == NUM_SUFFIX_TOKENS, (
        f"suffix tokenized to {suffix.input_ids.shape[1]} tokens, expected {NUM_SUFFIX_TOKENS}"
    )
    input_ids = torch.cat([body.input_ids, suffix.input_ids], dim=1)
    mask = torch.cat([body.attention_mask, suffix.attention_mask], dim=1).bool()
    n_total = input_ids.shape[1]
    print(f"total ids {n_total} (expected {max_length + NUM_SUFFIX_TOKENS}), valid {int(mask.sum())}")

    # ---- 2. cumulative-valid mRoPE positions ---------------------------------
    position_ids = (mask.long().cumsum(dim=-1) - 1).clamp(min=0)
    position_ids = position_ids.unsqueeze(0).expand(3, -1, -1)

    # ---- 3. Qwen3-VL text encoder, taps ------------------------------------
    cfg = AutoConfig.from_pretrained(args.te)
    print(f"loading {args.te} in fp32 (this needs ~16 GB RAM)")
    full = AutoModelForImageTextToText.from_pretrained(args.te, dtype=torch.float32)
    model = full.model  # Qwen3VLModel
    model.eval()
    out = model(
        input_ids=input_ids,
        attention_mask=mask,
        position_ids=position_ids,
        output_hidden_states=True,
    )
    hs = torch.stack([out.hidden_states[i] for i in SELECT_LAYERS], dim=2)  # [1, S, taps, dim]
    hs = hs[:, START_IDX:]
    kept_mask = mask[:, START_IDX:]
    n_taps = hs.shape[2]
    rdim = hs.shape[3]
    print(f"taps {tuple(hs.shape)} kept_mask valid {int(kept_mask.sum())}/{kept_mask.shape[1]}")

    # ---- 4. Krea2TextFusion ------------------------------------------------
    sd = load_txtfusion(args.transformer)
    tcfg = json.load(open(os.path.join(args.transformer, "config.json")))
    heads = tcfg["txtheads"]
    n_layerwise = sum(1 for k in sd if k.endswith("prenorm.scale") and "layerwise_blocks" in k)
    n_refiner = sum(1 for k in sd if k.endswith("prenorm.scale") and "refiner_blocks" in k)
    print(f"txtfusion: {n_layerwise} layerwise + {n_refiner} refiner blocks, heads={heads}, dim={rdim}")

    B, S, L, D = hs.shape
    h = hs.reshape(B * S, L, D)
    # Layerwise blocks: the reference calls them with NO attention mask.
    for i in range(n_layerwise):
        blk = FusionBlock(sd, f"txtfusion.layerwise_blocks.{i}", heads, args.eps)
        h = blk(h.contiguous(), None)
    if args.dump_stages:
        write_bin(os.path.join(args.out_dir, f"ref_layerwise_{args.tag}.bin"),
                  h.reshape(B, S, L, D)[0][kept_mask[0]])
    h = h.reshape(B, S, L, D).permute(0, 1, 3, 2)
    projector = sd["txtfusion.projector.weight"].float()  # [1, L]
    h = F.linear(h, projector).squeeze(-1)                # [B, S, D]
    if args.dump_stages:
        write_bin(os.path.join(args.out_dir, f"ref_projector_{args.tag}.bin"), h[0][kept_mask[0]])
    # Refiner (token) blocks: key-padding mask [B, 1, 1, S].
    tmask = kept_mask[:, None, None, :]
    for i in range(n_refiner):
        blk = FusionBlock(sd, f"txtfusion.refiner_blocks.{i}", heads, args.eps)
        h = blk(h, tmask)

    valid = h[0][kept_mask[0]]  # [T_valid, D]
    print(f"fused text (valid rows) {tuple(valid.shape)}")

    # ---- 5. dump -----------------------------------------------------------
    write_bin(os.path.join(args.out_dir, f"ref_fused_text_{args.tag}.bin"), valid)
    write_bin(os.path.join(args.out_dir, f"ref_mask_{args.tag}.bin"), kept_mask[0].float())

    ids = input_ids[0].tolist()
    mvals = mask[0].long().tolist()
    with open(os.path.join(args.out_dir, "tokens.txt"), "w") as f:
        for i, (t, m) in enumerate(zip(ids, mvals)):
            f.write(f"{i} {t} {m}\n")
    valid_ids = [t for t, m in zip(ids, mvals) if m]
    with open(os.path.join(args.out_dir, "ref_tokens_valid.txt"), "w") as f:
        for t in valid_ids:
            f.write(f"{t}\n")
    with open(os.path.join(args.out_dir, "meta.txt"), "w") as f:
        f.write(f"txt {valid.shape[0]}\n")
        f.write(f"kept {kept_mask.shape[1]}\n")
        f.write(f"total {n_total}\n")
        f.write(f"rdim {rdim}\n")
        f.write(f"taps {n_taps}\n")
        f.write(f"pad_id {tok.pad_token_id}\n")
        f.write(f"drop {START_IDX}\n")
    with open(os.path.join(args.out_dir, "prompt.txt"), "w") as f:
        f.write(args.prompt)
    print(f"valid token ids ({len(valid_ids)}): {valid_ids}")
    print("done")


if __name__ == "__main__":
    main()
