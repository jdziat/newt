#!/usr/bin/env python
"""Build the 4-layer, 16-expert F32 GLM-5.3 GGUF used by test-glm-dsa-layers.

Reuses the converter harness of test_convert_names.py (official config truncated to 4 layers and
16 experts, weights from fixtures/weights4.safetensors, GlmDsaModel from convert_hf_to_gguf.py).

    ~/glm53-ref/bin/python tests/glm-dsa/make_test_gguf.py /tmp/glm-dsa-4l-f32.gguf
    GLM_DSA_TEST_GGUF=/tmp/glm-dsa-4l-f32.gguf build-glm53/bin/test-glm-dsa-layers

The GGUF has tokenizer model 'none' (the fixture has no tokenizer files) and is ~11 GB; do not commit it.
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1]).resolve()
    spec = importlib.util.spec_from_file_location("test_convert_names", HERE / "test_convert_names.py")
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    if not t.WEIGHTS4.exists():
        print(f"missing {t.WEIGHTS4}; regenerate with make_reference.py --weights-only", file=sys.stderr)
        return 1
    conv = t._load_converter()
    with tempfile.TemporaryDirectory() as td:
        model_dir = Path(td)
        cfg = t.official_config(4, 16)
        # make_model builds the model with an F16 type; rebuild here with F32 output
        import json
        (model_dir / "config.json").write_text(json.dumps(cfg))
        (model_dir / "model.safetensors").symlink_to(t.WEIGHTS4)
        cls = conv.ModelBase.from_model_architecture("Glm5NextForConditionalGeneration")
        model = cls(model_dir, t.gguf.LlamaFileType.ALL_F32, out, eager=True)
        # no tokenizer files in the fixture: tokenizer 'none' + glm-dsa.vocab_size makes the loader add
        # dummy tokens, so token_embd/output keep their [4096, 154880] shape check
        model.set_vocab = lambda: model.gguf_writer.add_tokenizer_model("none")
        model.write()
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
