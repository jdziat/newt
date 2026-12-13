#!/usr/bin/env python3
"""Build the tiny qwen4exp MTP-head GGUF (the layout of unsloth's self-contained `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`) and its reference logits.

    make_mtp_head.py OUT_DIR        (after make_fixtures.py OUT_DIR: needs OUT_DIR/ck and OUT_DIR/qwen4exp-tiny-f32.gguf, fixtures.json)

1. the checkpoint is regenerated with the MTP block as a 9th trunk layer (make_tiny_checkpoint mtp_as_layer) and converted by llama's own converter, so
   blk.8.* has exactly the trunk's names, layouts and +1 folds;
2. the head GGUF keeps blk.8.*, token_embd and output of that file, drops every other block, the PLE keys and the output mixer, sets nextn_predict_layers = 1
   and a dense (ratio 0) last block, and adds the nextn.* tensors made from mtp.* of the ORIGINAL checkpoint (zero-centred gammas folded +1 as the real
   unsloth file does: checked against the HF checkpoint by range reads, enorm / hnorm / hc_head_norm / hc_attn_norm / q_norm all = hf + 1);
3. fixtures.json gets "mtp": float64 head logits of the reference for the fixture prompt (row j: hidden of position j, token t_{j+1}).
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "gguf-py"))

import gguf  # noqa: E402
from gguf import GGUFValueType  # noqa: E402

import make_tiny_checkpoint as mtc  # noqa: E402
import make_fixtures as mf  # noqa: E402
import ref_qwen4exp as ref_mod  # noqa: E402

P = "qwen4exp."


FAMILY = "qwen4exp"   # --geometry qwen4 / qwen4tp: the Qwen4-35B-A3B layout (same options as make_fixtures.py)


def build(out: Path, geometry=None):
    ck9 = mtc.make_checkpoint(out / "ck9", mtp_as_layer=True, family=FAMILY)
    full9 = out / "qwen4exp-tiny-9layer-f32.gguf"
    mf.convert(ck9, full9, "f32")
    rd = gguf.GGUFReader(str(full9))
    n_trunk = mtc.N_LAYERS
    w = gguf.GGUFWriter(str(out / "qwen4exp-tiny-mtp-f32.gguf"), "qwen4exp")
    drop = (P + "ple.", P + "attention.compress_ratios")
    for key, f in rd.fields.items():
        if key.startswith("GGUF.") or key == "general.architecture" or key.startswith("split.") or key.startswith(drop):
            continue
        if f.types[0] == GGUFValueType.ARRAY:
            w.add_key_value(key, f.contents(), GGUFValueType.ARRAY, f.types[-1])
        else:
            w.add_key_value(key, f.contents(), f.types[0])
    # the real head file: ratio 0 on every block (dense), nextn_predict_layers 1
    w.add_key_value(P + "attention.compress_ratios", [0] * (n_trunk + 1), GGUFValueType.ARRAY, GGUFValueType.INT32)
    w.add_key_value(P + "nextn_predict_layers", 1, GGUFValueType.UINT32)
    w.add_key_value(P + "nextn_shared_target_tensors", False, GGUFValueType.BOOL)
    keep = 0
    for t in rd.tensors:
        m = re.fullmatch(r"blk\.(\d+)\.(.+)", t.name)
        if (m and int(m[1]) == n_trunk) or t.name in ("token_embd.weight", "output.weight"):
            w.add_tensor(t.name, t.data, raw_dtype=t.tensor_type)
            keep += 1
    ref = ref_mod.Ref(out / "ck")
    W = ref.w
    b = f"blk.{n_trunk}.nextn."
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    w.add_tensor(b + "enorm.weight", f32(1.0 + W["mtp.pre_fc_norm_embedding.weight"]))
    w.add_tensor(b + "hnorm.weight", f32(1.0 + W["mtp.pre_fc_norm_hidden.weight"]))
    w.add_tensor(b + "eh_proj.weight", f32(np.concatenate([W["mtp.fc_embedding.weight"], W["mtp.fc_hidden.weight"]], axis=1)))
    w.add_tensor(b + "hc_head_norm.weight", f32(1.0 + W["mtp.hyper_connection_mixer.hc_norm.weight"]))
    w.add_tensor(b + "hc_head_down.weight", f32(W["mtp.hyper_connection_mixer.input_mix_weight_down.weight"]))
    w.add_tensor(b + "hc_head_up.weight", f32(W["mtp.hyper_connection_mixer.input_mix_weight_up.weight"]))
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file(progress=False)
    w.close()
    return keep


def main(out: Path):
    n = build(out)
    fx = json.loads((out / "fixtures.json").read_text())
    ref = ref_mod.Ref(out / "ck")
    toks = fx["tokens"]
    run = ref.forward(toks)
    R = run["layer_out"][-1]
    h = ref.mtp_forward(toks, R)
    fx["mtp_hidden"] = R.tolist()
    fx["mtp_logits"] = h["logits"].tolist()
    fx["mtp_margin_min"] = float(min(m[1] for m in h["margins"])) if h["margins"] else 1.0
    # controls: the head with pooled streams / without the hidden must differ from the real one by far more than the tolerance
    pooled = np.tile(R.reshape(len(toks), ref.hc, ref.d).mean(axis=1), (1, ref.hc))
    fx["mtp_ctl_pooled_max_abs"] = float(np.abs(ref.mtp_forward(toks, pooled)["logits"] - h["logits"]).max())
    (out / "fixtures.json").write_text(json.dumps(fx))
    print(json.dumps({"head_tensors_kept": n, "mtp_margin_min": fx["mtp_margin_min"], "pooled_control": fx["mtp_ctl_pooled_max_abs"]}))


if __name__ == "__main__":
    args = sys.argv[1:]
    # the same geometry options as make_fixtures.py (the checkpoint is regenerated here): --geometry tp | mid | qwen4 | qwen4tp, --budget N
    budget = None
    if "--budget" in args:
        i = args.index("--budget")
        budget = int(args[i + 1])
        del args[i:i + 2]
    if len(args) == 3 and args[1] == "--geometry" and args[2] in ("qwen4", "qwen4tp"):
        FAMILY = "qwen4"
        mtc.use_family("qwen4")
        for k, v in (mf.QWEN4_FIXTURE_GEOMETRY if args[2] == "qwen4" else mf.QWEN4TP_FIXTURE_GEOMETRY).items():
            setattr(mtc, k, v)
        args = args[:1]
    elif len(args) == 3 and args[1] == "--geometry" and args[2] in ("tp", "mid"):
        for k, v in (mf.TP_GEOMETRY if args[2] == "tp" else mf.MID_GEOMETRY).items():
            setattr(mtc, k, v)
        args = args[:1]
    if len(args) != 1:
        sys.exit(__doc__)
    if budget is not None:
        mtc.IDX_BUDGET = budget
    main(Path(args[0]))
