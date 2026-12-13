#!/usr/bin/env python3
"""
Convert EAGLE3 HuggingFace model to Llama GGUF format.

Reads an EAGLE3 speculative decoding head checkpoint and writes a GGUF file
with tensor naming for llama_eagle3_init().

Supports pre-trained EAGLE3 heads from:
  - yuhuili/EAGLE3-LLaMA3.1-Instruct-8B
  - yuhuili/EAGLE3-Vicuna1.3-13B
  - yuhuili/EAGLE3-LLaMA3.3-Instruct-70B
  - Other EAGLE3 checkpoints following the SafeAILab/EAGLE convention

Usage:
    python scripts/convert-eagle3.py /path/to/eagle3-model -o eagle3.gguf
    python scripts/convert-eagle3.py /path/to/eagle3-model -o eagle3.gguf --target-model /path/to/target-model
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

if 'NO_LOCAL_GGUF' not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent.parent / 'gguf-py'))

from gguf import GGUFWriter, GGMLQuantizationType


def load_tensors(model_dir: str) -> dict:
    """Load tensors from safetensors or pytorch bin files."""
    model_dir = Path(model_dir)

    # Try safetensors first
    safetensors_files = sorted(model_dir.glob('*.safetensors'))
    if safetensors_files:
        # Load via torch so we can cast bf16 → f32 (numpy has no native bf16).
        import torch
        from safetensors import safe_open
        state_dict = {}
        for f in safetensors_files:
            with safe_open(str(f), framework="pt") as sf:
                for k in sf.keys():
                    t = sf.get_tensor(k)
                    if t.dtype == torch.bfloat16:
                        state_dict[k] = t.to(torch.float32).numpy()
                    elif t.dtype == torch.bool:
                        state_dict[k] = t.numpy()
                    else:
                        state_dict[k] = t.numpy()
        return state_dict

    # Fall back to pytorch bin
    bin_files = sorted(model_dir.glob('*.bin'))
    if bin_files:
        import torch
        state_dict = {}
        for f in bin_files:
            sd = torch.load(str(f), map_location='cpu', weights_only=True)
            for k, v in sd.items():
                if v.dtype == torch.bfloat16:
                    state_dict[k] = v.to(torch.float32).numpy()
                elif v.dtype == torch.bool:
                    state_dict[k] = v.numpy()
                else:
                    state_dict[k] = v.numpy()
        return state_dict

    raise FileNotFoundError(f"No safetensors or bin files found in {model_dir}")


def load_config(model_dir: str) -> dict:
    """Load config.json from model directory."""
    config_path = Path(model_dir) / 'config.json'
    if config_path.exists():
        with open(config_path) as f:
            return json.load(f)
    return {}


# Mapping from HuggingFace EAGLE3 weight names to GGUF tensor names
# EAGLE3 repos may use different naming conventions, so we try multiple patterns
HF_TO_GGUF_PATTERNS = [
    # SafeAILab/EAGLE convention (layers.0.*)
    ('fc.weight',                                      'eagle3.fc.weight'),
    ('layers.0.input_layernorm.weight',                'eagle3.decoder.blk.0.attn_norm.weight'),
    ('layers.0.self_attn.q_proj.weight',               'eagle3.decoder.blk.0.attn_q.weight'),
    ('layers.0.self_attn.k_proj.weight',               'eagle3.decoder.blk.0.attn_k.weight'),
    ('layers.0.self_attn.v_proj.weight',               'eagle3.decoder.blk.0.attn_v.weight'),
    ('layers.0.self_attn.o_proj.weight',               'eagle3.decoder.blk.0.attn_output.weight'),
    ('layers.0.post_attention_layernorm.weight',        'eagle3.decoder.blk.0.ffn_norm.weight'),
    ('layers.0.mlp.gate_proj.weight',                  'eagle3.decoder.blk.0.ffn_gate.weight'),
    ('layers.0.mlp.up_proj.weight',                    'eagle3.decoder.blk.0.ffn_up.weight'),
    ('layers.0.mlp.down_proj.weight',                  'eagle3.decoder.blk.0.ffn_down.weight'),
    ('lm_head.weight',                                 'eagle3.lm_head.weight'),
    # Also try with model. prefix (some checkpoints nest under model.)
    ('model.layers.0.input_layernorm.weight',          'eagle3.decoder.blk.0.attn_norm.weight'),
    ('model.layers.0.self_attn.q_proj.weight',         'eagle3.decoder.blk.0.attn_q.weight'),
    ('model.layers.0.self_attn.k_proj.weight',         'eagle3.decoder.blk.0.attn_k.weight'),
    ('model.layers.0.self_attn.v_proj.weight',         'eagle3.decoder.blk.0.attn_v.weight'),
    ('model.layers.0.self_attn.o_proj.weight',         'eagle3.decoder.blk.0.attn_output.weight'),
    ('model.layers.0.post_attention_layernorm.weight',  'eagle3.decoder.blk.0.ffn_norm.weight'),
    ('model.layers.0.mlp.gate_proj.weight',            'eagle3.decoder.blk.0.ffn_gate.weight'),
    ('model.layers.0.mlp.up_proj.weight',              'eagle3.decoder.blk.0.ffn_up.weight'),
    ('model.layers.0.mlp.down_proj.weight',            'eagle3.decoder.blk.0.ffn_down.weight'),
    # Tengyunw / community convention (midlayer.*)
    ('midlayer.input_layernorm.weight',                'eagle3.decoder.blk.0.attn_norm.weight'),
    ('midlayer.self_attn.q_proj.weight',               'eagle3.decoder.blk.0.attn_q.weight'),
    ('midlayer.self_attn.k_proj.weight',               'eagle3.decoder.blk.0.attn_k.weight'),
    ('midlayer.self_attn.v_proj.weight',               'eagle3.decoder.blk.0.attn_v.weight'),
    ('midlayer.self_attn.o_proj.weight',               'eagle3.decoder.blk.0.attn_output.weight'),
    ('midlayer.post_attention_layernorm.weight',        'eagle3.decoder.blk.0.ffn_norm.weight'),
    ('midlayer.mlp.gate_proj.weight',                  'eagle3.decoder.blk.0.ffn_gate.weight'),
    ('midlayer.mlp.up_proj.weight',                    'eagle3.decoder.blk.0.ffn_up.weight'),
    ('midlayer.mlp.down_proj.weight',                  'eagle3.decoder.blk.0.ffn_down.weight'),
    ('midlayer.hidden_norm.weight',                    'eagle3.decoder.blk.0.hidden_norm.weight'),
    ('norm.weight',                                    'eagle3.output_norm.weight'),
]


def map_tensor_name(hf_name: str) -> str | None:
    """Map a HuggingFace tensor name to GGUF name."""
    for pattern, gguf_name in HF_TO_GGUF_PATTERNS:
        if hf_name == pattern:
            return gguf_name
    return None


def to_f32(data: np.ndarray) -> np.ndarray:
    """Convert tensor to float32."""
    if data.dtype == np.float32:
        return data
    if data.dtype == np.float16:
        return data.astype(np.float32)
    if data.dtype == np.float64:
        return data.astype(np.float32)
    # bfloat16 stored as uint16
    if data.dtype == np.uint16:
        return (data.astype(np.uint32) << 16).view(np.float32)
    # Try direct conversion
    return data.astype(np.float32)


def convert(model_dir: str, output_path: str, target_model_dir: str | None = None):
    """Convert EAGLE3 model to GGUF."""
    print(f'Loading EAGLE3 weights from {model_dir}...')
    weights = load_tensors(model_dir)
    config = load_config(model_dir)

    if config:
        print(f'Config keys: {list(config.keys())}')

    # Extract architecture params from config
    # EAGLE3 configs may have a nested 'model' key or flat structure
    model_config = config.get('model', config)

    hidden_size = model_config.get('hidden_size', 4096)
    n_head = model_config.get('num_attention_heads', 32)
    n_head_kv = model_config.get('num_key_value_heads', n_head)
    draft_vocab_size = model_config.get('draft_vocab_size', 0)

    # Layer indices from config (EAGLE3 specific).
    # Multiple naming conventions exist in the wild:
    #   SafeAILab/EAGLE:     top-level 'layer_indices' or 'eagle_layer_ids'
    #   TW-Eagle3 / SpecForge: nested eagle_config.eagle_aux_hidden_state_layer_ids
    #   yuhuili checkpoints: top-level 'aux_hidden_state_layer_ids'
    layer_indices = (
        config.get('layer_indices')
        or config.get('eagle_layer_ids')
        or config.get('aux_hidden_state_layer_ids')
        or (config.get('eagle_config') or {}).get('eagle_aux_hidden_state_layer_ids')
        or (config.get('eagle_config') or {}).get('aux_hidden_state_layer_ids')
        or (config.get('eagle_config') or {}).get('layer_indices')
    )

    print(f'Architecture: hidden_size={hidden_size}, n_head={n_head}, n_head_kv={n_head_kv}')
    if draft_vocab_size:
        print(f'Draft vocab size: {draft_vocab_size}')
    if layer_indices:
        print(f'Layer indices: {layer_indices}')

    # Try to load lm_head from target model if not in EAGLE3 checkpoint
    has_lm_head = any('lm_head' in k for k in weights.keys())
    if not has_lm_head and target_model_dir:
        print(f'Loading lm_head from target model: {target_model_dir}')
        target_weights = load_tensors(target_model_dir)
        for k in ['lm_head.weight', 'model.lm_head.weight']:
            if k in target_weights:
                weights['lm_head.weight'] = target_weights[k]
                has_lm_head = True
                print(f'  Found {k} in target model')
                break
        if not has_lm_head:
            print('  Warning: lm_head not found in target model either')

    # Create GGUF writer
    writer = GGUFWriter(output_path, arch='eagle3')

    # Write metadata
    writer.add_uint32('eagle3.hidden_size', hidden_size)
    writer.add_uint32('eagle3.n_head', n_head)
    writer.add_uint32('eagle3.n_head_kv', n_head_kv)

    if draft_vocab_size:
        writer.add_uint32('eagle3.draft_vocab_size', draft_vocab_size)

    if layer_indices:
        # add_array infers inner type from the first element; passing a
        # Python list of ints gives INT32.  np.ndarray here has confused
        # readers in the past (`failed to read key-value pairs`).
        writer.add_array('eagle3.layer_indices', [int(x) for x in layer_indices])

    # Map and write tensors
    n_written = 0
    unmapped = []

    for hf_name, data in sorted(weights.items()):
        gguf_name = map_tensor_name(hf_name)

        if gguf_name is None:
            # Check for token_map / d2t
            if hf_name in ('token_map', 'd2t', 'eagle3.d2t'):
                gguf_name = 'eagle3.d2t.weight'
                data = data.astype(np.int32) if data.dtype != np.int32 else data
                print(f'  {hf_name} -> {gguf_name} {data.shape} {data.dtype}')
                writer.add_tensor(gguf_name, data)
                n_written += 1
                continue

            # t2d is a bool mask — skip it (we reconstruct from d2t at runtime)
            if hf_name in ('t2d',):
                print(f'  {hf_name} -> (skipped, reconstructed from d2t)')
                continue

            unmapped.append(hf_name)
            continue

        # Convert to F32
        data = to_f32(data)
        print(f'  {hf_name} -> {gguf_name} {data.shape} {data.dtype}')
        writer.add_tensor(gguf_name, data)
        n_written += 1

    if unmapped:
        print(f'\nSkipped {len(unmapped)} unmapped tensors:')
        for name in unmapped:
            shape = weights[name].shape
            print(f'  {name} {shape}')

    if n_written == 0:
        print('ERROR: No tensors were mapped! Check tensor names in the checkpoint.')
        sys.exit(1)

    print(f'\nWriting {n_written} tensors to {output_path}...')
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    file_size = os.path.getsize(output_path)
    print(f'Done! EAGLE3 GGUF saved to {output_path} ({file_size / 1024 / 1024:.1f} MB)')


def main():
    parser = argparse.ArgumentParser(
        description='Convert EAGLE3 HuggingFace model to GGUF format')
    parser.add_argument('model_dir',
        help='Path to EAGLE3 HuggingFace model directory')
    parser.add_argument('-o', '--output', required=True,
        help='Output GGUF file path')
    parser.add_argument('--target-model', default=None,
        help='Target model directory (for extracting lm_head if missing from EAGLE3 checkpoint)')
    args = parser.parse_args()

    if not os.path.isdir(args.model_dir):
        print(f'ERROR: {args.model_dir} is not a directory')
        sys.exit(1)

    convert(args.model_dir, args.output, args.target_model)


if __name__ == '__main__':
    main()
