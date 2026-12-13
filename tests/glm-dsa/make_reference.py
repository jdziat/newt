#!/usr/bin/env python3
"""Generate truncated (4-layer) GLM-5.3-Flash reference hidden states.

Builds Glm5NextTextModel from the official config truncated to layers 0-3
(KDA, KDA, KDA, DSA) with RANDOM weights (torch.manual_seed(0)), runs token ids
1..16, and records each decoder layer's output (mHC streams, shape (16, 4, 4096),
float32) via forward hooks.

Usage: python make_reference.py [--config config.json] [--out layers4.safetensors]
The config defaults to a download of the official zai-org/GLM-5.3-Flash config.
"""
import argparse
import json
import re
import urllib.request
from pathlib import Path

import sys

import torch
from safetensors.torch import save_file

CONFIG_URL = "https://huggingface.co/zai-org/GLM-5.3-Flash/raw/main/config.json"
N_LAYERS = 4
N_EXPERTS = 16  # reduced from 288: wiring-test reduction so weights fit in RAM/disk
SEQ = 16
HERE = Path(__file__).parent


def build_text_config(raw: dict, index_topk: int = 0) -> dict:
    t = dict(raw["text_config"])
    if index_topk:
        t["index_topk"] = index_topk  # reduced token budget so DSA really drops tokens at short prompts
    n = N_LAYERS
    for key in ("layer_types", "mlp_layer_types", "indexer_types"):
        t[key] = t[key][:n]
    t["num_hidden_layers"] = n
    # HF modeling dispatches on "linear_attention" / "indexed_attention"; the
    # released config labels DSA layers "deepseek_sparse_attention".
    t["layer_types"] = [
        "indexed_attention" if x == "deepseek_sparse_attention" else x for x in t["layer_types"]
    ]
    lac = dict(t["linear_attn_config"])
    lac["kda_layers"] = [i for i in lac["kda_layers"] if i < n]
    lac["full_attn_layers"] = [i for i in lac["full_attn_layers"] if i < n]
    t["linear_attn_config"] = lac
    t["n_routed_experts"] = N_EXPERTS  # num_experts_per_tok stays 8
    t["dtype"] = "float32"
    t["use_cache"] = False
    return t


_RENAMES = [  # inverse of transformers conversion_mapping["glm5_next"]
    (r"self_attn\.forget_gate\.", "self_attn."),
    (r"\.attn_hc\.fn$", ".hc_attn_fn"),
    (r"\.attn_hc\.base$", ".hc_attn_base"),
    (r"\.attn_hc\.scale$", ".hc_attn_scale"),
    (r"\.ffn_hc\.fn$", ".hc_ffn_fn"),
    (r"\.ffn_hc\.base$", ".hc_ffn_base"),
    (r"\.ffn_hc\.scale$", ".hc_ffn_scale"),
]


def to_original_names(sd: dict, lm_head: torch.Tensor) -> dict:
    """Invert the HF load-time conversion so names match the released checkpoint
    (model.language_model.*): per-expert gate/up/down, split q/k/v conv1d, hc_* names."""
    out = {}
    for name, w in sd.items():
        w = w.detach().float().contiguous()
        if name.endswith("mlp.experts.gate_up_proj"):  # [E, 2I, H], gate rows first
            base = name[: -len("gate_up_proj")]
            inter = w.shape[1] // 2
            for e in range(w.shape[0]):
                out[f"{base}{e}.gate_proj.weight"] = w[e, :inter].clone()
                out[f"{base}{e}.up_proj.weight"] = w[e, inter:].clone()
            continue
        if name.endswith("mlp.experts.down_proj"):  # [E, H, I]
            base = name[: -len("down_proj")]
            for e in range(w.shape[0]):
                out[f"{base}{e}.down_proj.weight"] = w[e].clone()
            continue
        if name.endswith("self_attn.conv1d.weight"):  # q,k,v concatenated on dim 0
            base = name[: -len("conv1d.weight")]
            for tag, part in zip("qkv", w.chunk(3, dim=0)):
                out[f"{base}{tag}_conv1d.weight"] = part.clone()
            continue
        for pat, rep in _RENAMES:
            name = re.sub(pat, rep, name)
        out[name] = w
    out = {f"model.language_model.{k}": v for k, v in out.items()}
    out["lm_head.weight"] = lm_head.float().contiguous()
    return out


def make_lm_head(cfg) -> torch.Tensor:
    g = torch.Generator().manual_seed(1)  # separate stream so layer weights stay seed-0
    return torch.randn(cfg.vocab_size, cfg.hidden_size, generator=g) * cfg.initializer_range


def _f32(t):
    return t.detach().float().contiguous().clone()


def install_block_hooks(model, mod):
    """Forward hooks capturing block-level intermediates into dict B (keys "L.name").

    Nothing in transformers is edited. Where the library calls a module-level function
    (causal_conv1d_fn, chunk_kimi_delta_attention) we wrap the global for the duration of the run.
    Batch dim (1) is squeezed from every capture.
    """
    B = {}
    cur = {"L": -1}

    def put(name, t):
        B[f"{cur['L']}.{name}"] = _f32(t) if t.is_floating_point() else t.detach().contiguous().clone()

    def put_layer(L, name, t):
        B[f"{L}.{name}"] = _f32(t) if t.is_floating_point() else t.detach().contiguous().clone()

    for L, layer in enumerate(model.layers):
        layer.register_forward_pre_hook(lambda _m, a, L=L: cur.__setitem__("L", L))
        layer.input_layernorm.register_forward_hook(lambda _m, _i, o, L=L: put_layer(L, "attn_in", o[0]))
        layer.post_attention_layernorm.register_forward_hook(lambda _m, _i, o, L=L: put_layer(L, "mlp_in", o[0]))
        layer.self_attn.register_forward_hook(
            lambda _m, _i, o, L=L: put_layer(L, "attn_out", (o[0] if isinstance(o, tuple) else o)[0]))
        layer.mlp.register_forward_hook(lambda _m, _i, o, L=L: put_layer(L, "mlp_out", o[0]))

        def hc_hook(tag, L=L):
            def hook(m, args, out):
                post, comb, collapsed = out
                X = args[0]
                # "pre" is consumed inside HyperConnection.forward; recompute it with the module's own
                # parameters (identical math) and check it reproduces the collapsed output.
                flat = m.input_norm(X.view(X.shape[0], X.shape[1], -1).float())
                z = torch.nn.functional.linear(flat, m.fn.float())
                pre = torch.sigmoid(z[..., : m.hc_mult] * m.scale[0] + m.base[: m.hc_mult]) + m.hc_eps
                again = (pre.unsqueeze(-1) * X).sum(dim=2)
                assert torch.allclose(again, collapsed, atol=1e-5, rtol=1e-5), "recomputed pre mismatch"
                put_layer(L, f"{tag}_hc_pre", pre[0])
                put_layer(L, f"{tag}_hc_post", post[0])
                put_layer(L, f"{tag}_hc_C", comb[0])
            return hook

        layer.attn_hc.register_forward_hook(hc_hook("attn"))
        layer.ffn_hc.register_forward_hook(hc_hook("ffn"))

    # MoE layer (3): router logits, top-k idx/weights, shared expert output
    def gate_hook(_m, _i, out):
        logits, w, idx = out
        put_layer(3, "moe_router_logits", logits)
        put_layer(3, "moe_topk_idx", idx.to(torch.int64))
        put_layer(3, "moe_topk_w", w)

    moe = model.layers[3].mlp
    moe.gate.register_forward_hook(gate_hook)
    moe.shared_experts.register_forward_hook(lambda _m, _i, o: put_layer(3, "shared_out", o[0]))

    # DSA layer (3)
    att = model.layers[3].self_attn
    att.indexer.register_forward_hook(lambda _m, _i, o: put_layer(3, "idx_topk", o[0].to(torch.int32)))
    att.q_a_layernorm.register_forward_hook(lambda _m, _i, o: put_layer(3, "qr", o[0]))
    att.kv_a_layernorm.register_forward_hook(lambda _m, _i, o: put_layer(3, "ckv", o[0]))
    # [1, 64, S, 256] -> [S, 64, 256]
    att.q_b_proj.register_forward_hook(
        lambda _m, _i, o: put_layer(3, "q", o[0].reshape(o.shape[1], -1, att.qk_head_dim)))

    def expand_kv_hook(_m, _i, out):
        k, v = out
        put_layer(3, "k", k[0].transpose(0, 1))
        put_layer(3, "v", v[0].transpose(0, 1))
    orig_expand = att.expand_kv

    def expand_wrapped(*a, **kw):
        out = orig_expand(*a, **kw)
        expand_kv_hook(None, None, out)
        return out
    att.expand_kv = expand_wrapped

    # KDA layer 0
    kda = model.layers[0].self_attn
    kda.forget_gate.register_forward_hook(lambda _m, _i, o: put_layer(0, "kda_g", o[0]))
    kda.b_proj.register_forward_hook(lambda _m, _i, o: put_layer(0, "kda_beta", torch.sigmoid(o[0].float())))
    mod_globals = {n: getattr(mod, n) for n in ("causal_conv1d_fn", "chunk_kimi_delta_attention")}

    def conv_wrapped(*a, **kw):
        out = mod_globals["causal_conv1d_fn"](*a, **kw)
        if cur["L"] == 0:
            put_layer(0, "kda_qkv_conv", out[0].transpose(0, 1))  # [C, S] -> [S, C]
        return out

    def chunk_wrapped(*a, **kw):
        if cur["L"] == 0:
            kw["output_final_state"] = True
        out = mod_globals["chunk_kimi_delta_attention"](*a, **kw)
        if cur["L"] == 0:
            put_layer(0, "kda_state_final", out[1][0])
        return out

    mod.causal_conv1d_fn = conv_wrapped
    mod.chunk_kimi_delta_attention = chunk_wrapped

    def restore():
        for n, f in mod_globals.items():
            setattr(mod, n, f)
    return B, restore


def write_blocks(B, path, cfg, tf_version):
    for k, v in B.items():
        if v.is_floating_point():
            assert torch.isfinite(v).all(), f"non-finite values in {k}"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    save_file(dict(sorted(B.items())), path, metadata={
        "weights": "random-init seed 0, 16 experts; blocks captured by forward hooks",
        "transformers": tf_version, "torch": torch.__version__,
    })
    Path(path).with_suffix(".names.json").write_text(json.dumps(
        {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in sorted(B.items())},
        indent=1))
    print("wrote", path, len(B), "tensors")


def build_model(cfg):
    from transformers.models.glm5_next.modeling_glm5_next import Glm5NextTextModel

    cfg._attn_implementation = "eager"
    torch.manual_seed(0)
    torch.set_default_dtype(torch.float32)
    return Glm5NextTextModel(cfg).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--weights-only", action="store_true",
                    help="only (re)generate weights4.safetensors, skip the forward pass")
    ap.add_argument("--blocks-only", action="store_true",
                    help="run the forward pass and write only blocks4.safetensors (+ names json)")
    ap.add_argument("--seq", type=int, default=SEQ, help="prompt length (token ids 1..seq)")
    ap.add_argument("--index-topk", type=int, default=0, help="override index_topk (default: the official 2048)")
    ap.add_argument("--dsa-only", action="store_true",
                    help="with --blocks-only: keep only the layer-3 DSA keys (small fixture for a ragged length / reduced budget)")
    ap.add_argument("--logits-only", action="store_true",
                    help="run the forward pass and write only logits4.safetensors (logits = lm_head(final)); touches no other fixture")
    ap.add_argument("--logits-seq", type=int, default=0,
                    help="N >= 13: write logits_seq.safetensors with the LAST-position logits of the prompts 1..L for L = 13..N "
                         "(keys logits_13 .. logits_N, each [vocab]); decode-vs-full-run reference of test-glm-dsa-decode; touches no other fixture")
    ap.add_argument("--logits-seq-out", default=str(HERE / "fixtures" / "logits_seq.safetensors"))
    ap.add_argument("--logits-out", default=str(HERE / "fixtures" / "logits4.safetensors"))
    ap.add_argument("--blocks-out", default=str(HERE / "fixtures" / "blocks4.safetensors"))
    ap.add_argument("--weights-out", default=str(HERE / "fixtures" / "weights4.safetensors"))
    ap.add_argument("--out", default=str(HERE / "fixtures" / "layers4.safetensors"))
    args = ap.parse_args()

    if args.config:
        raw = json.load(open(args.config))
    else:
        raw = json.load(urllib.request.urlopen(CONFIG_URL))
    cfg_dict = build_text_config(raw, args.index_topk)

    # Text-only model: hide user-site torchvision/torchaudio builds (ABI-mismatched
    # with the CPU torch in the reference venv) from transformers.
    for mod in ("torchvision", "torchaudio"):
        sys.modules.setdefault(mod, None)
    import transformers
    from transformers.models.glm5_next.configuration_glm5_next import Glm5NextTextConfig

    cfg = Glm5NextTextConfig(**{k: v for k, v in cfg_dict.items() if k != "model_type"})
    model = build_model(cfg)
    if args.logits_seq:
        # one HF forward per prompt length (an HF pass over L tokens pools floor(L / 4) complete pools, so the last-position logits of
        # a longer pass are NOT the same computation as the shorter prompt's); same seed-0 model, seed-1 lm_head as logits4
        assert args.logits_seq >= 13
        fin = {}
        model.norm.register_forward_hook(lambda _m, _i, o: fin.__setitem__("final", o.detach().float().squeeze(0).contiguous().clone()))
        head = make_lm_head(cfg)
        out = {}
        for L in range(13, args.logits_seq + 1):
            ids = torch.arange(1, L + 1, dtype=torch.long).unsqueeze(0)
            with torch.no_grad():
                model(input_ids=ids, use_cache=False)
            lg = fin["final"][-1] @ head.t()
            assert torch.isfinite(lg).all()
            out[f"logits_{L}"] = lg.contiguous()
        save_file(out, args.logits_seq_out, metadata={
            "weights": "random-init seed 0 (lm_head seed 1); last-position logits of prompt ids 1..L, float32",
            "transformers": transformers.__version__, "torch": torch.__version__})
        print("wrote", args.logits_seq_out, sorted(out))
        return
    if args.blocks_only or args.logits_only:
        wts = None
    else:
        wts = to_original_names(model.state_dict(), make_lm_head(cfg))
    Path(args.weights_out).parent.mkdir(parents=True, exist_ok=True)
    if wts is not None:
        save_file(wts, args.weights_out, metadata={"weights": "random-init seed 0 (lm_head seed 1), float32"})
        print("wrote", args.weights_out, len(wts), "tensors")
        names_path = Path(args.weights_out).with_suffix(".names.json")
        names_path.write_text(json.dumps(
            {k: {"shape": list(v.shape), "dtype": str(v.dtype).replace("torch.", "")} for k, v in sorted(wts.items())},
            indent=1))
        print("wrote", names_path)
    if args.weights_only:
        return
    print("layer_types:", cfg.layer_types, "mlp:", cfg.mlp_layer_types)

    captured = {}

    def mk(i):
        def hook(_m, _in, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[f"layer{i}"] = h.detach().float().squeeze(0).contiguous().clone()
        return hook

    import transformers.models.glm5_next.modeling_glm5_next as hf_mod

    blocks, restore = install_block_hooks(model, hf_mod)
    for i, layer in enumerate(model.layers):
        layer.register_forward_hook(mk(i))
    final = {}
    model.norm.register_forward_hook(lambda _m, _i, o: final.__setitem__("final", o.detach().float().squeeze(0).contiguous().clone()))

    ids = torch.arange(1, args.seq + 1, dtype=torch.long).unsqueeze(0)
    with torch.no_grad():
        model(input_ids=ids, use_cache=False)
    restore()

    # logits = lm_head(final). lm_head is not part of Glm5NextTextModel: it is the separate seed-1 matrix that weights4 exports as
    # lm_head.weight (and the GGUF as `output`), so the reference logits are the plain matmul of the HF `final` with it.
    logits = final["final"] @ make_lm_head(cfg).t()
    assert torch.isfinite(logits).all()
    Path(args.logits_out).parent.mkdir(parents=True, exist_ok=True)
    save_file({"logits": logits.contiguous()}, args.logits_out, metadata={
        "weights": "random-init seed 0 (lm_head seed 1); logits = final @ lm_head.T, float32",
        "transformers": transformers.__version__, "torch": torch.__version__})
    print("wrote", args.logits_out, tuple(logits.shape))
    if args.logits_only:
        return
    if args.dsa_only:
        keep = ("attn_in", "attn_out", "idx_topk", "qr", "ckv", "q", "k", "v")
        blocks = {k: v for k, v in blocks.items() if k.startswith("3.") and k[2:] in keep}
    write_blocks(blocks, args.blocks_out, cfg, transformers.__version__)

    if args.blocks_only:
        return
    out = {**captured, **final}
    for k, v in out.items():
        assert torch.isfinite(v).all(), f"non-finite values in {k}"
        print(k, tuple(v.shape), v.dtype, float(v.abs().mean()))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    save_file(out, args.out, metadata={
        "weights": "random-init torch.manual_seed(0), NOT real GLM-5.3 weights",
        "transformers": transformers.__version__, "torch": torch.__version__,
        "layer_types": ",".join(cfg.layer_types),
    })
    print("wrote", args.out)


if __name__ == "__main__":
    main()
