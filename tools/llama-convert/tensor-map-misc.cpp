#include "tensor-map.h"

#include <string>

// CLIP text encoder tensor name mappings.
TensorMapper build_text_encoder_clip_mapper() {
    TensorMapper m;

    // Token embeddings
    m.add_rule("text_model.embeddings.token_embedding.{S}", "diffusion.text_encoder.token_embd.{0}");
    m.add_rule("text_model.embeddings.position_embedding.{S}", "diffusion.text_encoder.pos_embd.{0}");

    // Transformer layers
    m.add_rule("text_model.encoder.layers.{D}.self_attn.q_proj.{S}", "diffusion.text_encoder.block.{0}.self_attn.q.{1}");
    m.add_rule("text_model.encoder.layers.{D}.self_attn.k_proj.{S}", "diffusion.text_encoder.block.{0}.self_attn.k.{1}");
    m.add_rule("text_model.encoder.layers.{D}.self_attn.v_proj.{S}", "diffusion.text_encoder.block.{0}.self_attn.v.{1}");
    m.add_rule("text_model.encoder.layers.{D}.self_attn.out_proj.{S}", "diffusion.text_encoder.block.{0}.self_attn.out.{1}");
    m.add_rule("text_model.encoder.layers.{D}.layer_norm1.{S}", "diffusion.text_encoder.block.{0}.norm1.{1}");
    m.add_rule("text_model.encoder.layers.{D}.layer_norm2.{S}", "diffusion.text_encoder.block.{0}.norm2.{1}");
    m.add_rule("text_model.encoder.layers.{D}.mlp.fc1.{S}", "diffusion.text_encoder.block.{0}.ff.linear1.{1}");
    m.add_rule("text_model.encoder.layers.{D}.mlp.fc2.{S}", "diffusion.text_encoder.block.{0}.ff.linear2.{1}");

    // Final layer norm and projection
    m.add_rule("text_model.final_layer_norm.{S}", "diffusion.text_encoder.norm_out.{0}");
    m.add_rule("text_projection.{S}", "diffusion.text_encoder.text_projection.{0}");

    return m;
}

// LoRA tensor name mappings.
// LoRA mapping is complex (A1111 format detection, underscore-to-dot conversion,
// diffusers-to-CompVis block index flattening). For now, handle common diffusers patterns.
TensorMapper build_lora_mapper(ModelArch /*arch*/) {
    TensorMapper m;

    // Diffusers UNet LoRA: down_blocks
    // down_blocks.{D}.resnets.{D}.{S}.lora_down.weight -> diffusion.unet.down.{flat}.resblock.0.{rest}.lora_a
    // This is too complex for simple pattern rules -- the flat index mapping requires lookup tables.
    // We handle LoRA with custom code in the conversion pipeline instead.

    // Simple passthrough for already-prefixed names
    m.add_rule("diffusion.{S}", "diffusion.{0}");

    return m;
}

// ControlNet tensor name mappings.
// Handles CompVis format (the standard for Llama loader).
TensorMapper build_controlnet_mapper() {
    TensorMapper m;

    // Time embedding
    m.add_rule("time_embed.{S}", "controlnet.time_embed.{0}");

    // Input hint block (ControlNet conditioning)
    m.add_rule("input_hint_block.{S}", "controlnet.input_hint_block.{0}");

    // Input blocks (down path)
    m.add_rule("input_blocks.{D}.{S}", "controlnet.input_blocks.{0}.{1}");

    // Middle block
    m.add_rule("middle_block.{S}", "controlnet.middle_block.{0}");

    // Zero convolutions
    m.add_rule("zero_convs.{D}.{S}", "controlnet.zero_convs.{0}.{1}");

    // Middle block output
    m.add_rule("middle_block_out.{S}", "controlnet.middle_block_out.{0}");

    // Diffusers format: time_embedding
    m.add_rule("time_embedding.linear_1.{S}", "controlnet.time_embed.0.{0}");
    m.add_rule("time_embedding.linear_2.{S}", "controlnet.time_embed.2.{0}");

    // Diffusers format: controlnet_cond_embedding
    m.add_rule("controlnet_cond_embedding.conv_in.{S}", "controlnet.input_hint_block.0.{0}");
    m.add_rule("controlnet_cond_embedding.blocks.{D}.{S}", "controlnet.input_hint_block.{0}.{1}");
    m.add_rule("controlnet_cond_embedding.conv_out.{S}", "controlnet.input_hint_block.14.{0}");

    // Diffusers format: conv_in
    m.add_rule("conv_in.{S}", "controlnet.input_blocks.0.0.{0}");

    // Diffusers format: controlnet_down_blocks (zero convs)
    m.add_rule("controlnet_down_blocks.{D}.{S}", "controlnet.zero_convs.{0}.0.{1}");

    // Diffusers format: controlnet_mid_block
    m.add_rule("controlnet_mid_block.{S}", "controlnet.middle_block_out.0.{0}");

    return m;
}

// AnimateDiff motion module tensor name mappings.
// The canonical format uses: motion_module.temporal_transformer.{i}.{rest}
// Block-index remapping for diffusers format is handled in the conversion pipeline.
TensorMapper build_animatediff_mapper() {
    TensorMapper m;

    // Canonical format passthrough
    m.add_rule("motion_module.{S}", "motion_module.{0}");

    // Simple format: temporal_transformer.{D}.{S}
    m.add_rule("temporal_transformer.{D}.{S}", "motion_module.temporal_transformer.{0}.{1}");

    // PE tensor
    m.add_rule("pe", "motion_module.pe");

    return m;
}
