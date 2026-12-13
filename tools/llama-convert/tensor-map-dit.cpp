#include "tensor-map.h"

// ============================================================================
// FLUX DiT tensor name mappings
// Supports both BFL-original naming and HF Diffusers naming
// ============================================================================
TensorMapper build_dit_flux_mapper() {
    TensorMapper m;

    // --- BFL-original naming ---

    // Top-level embeddings
    m.add_rule("x_embedder.proj.{S}", "img_in.{0}");
    m.add_rule("time_in.in_layer.{S}", "diffusion.dit.time_embed.mlp.0.{0}");
    m.add_rule("time_in.out_layer.{S}", "diffusion.dit.time_embed.mlp.2.{0}");
    m.add_rule("vector_in.in_layer.{S}", "vector_in.in_layer.{0}");
    m.add_rule("vector_in.out_layer.{S}", "vector_in.out_layer.{0}");
    m.add_rule("guidance_in.in_layer.{S}", "diffusion.dit.guidance_embed.mlp.0.{0}");
    m.add_rule("guidance_in.out_layer.{S}", "diffusion.dit.guidance_embed.mlp.2.{0}");
    m.add_rule("txt_in.{S}", "txt_in.{0}");

    // Single blocks (pass through)
    m.add_rule("single_blocks.{D}.linear1.{S}", "single_blocks.{0}.linear1.{1}");
    m.add_rule("single_blocks.{D}.linear2.{S}", "single_blocks.{0}.linear2.{1}");
    m.add_rule("single_blocks.{D}.norm.{S}", "single_blocks.{0}.norm.{1}");
    m.add_rule("single_blocks.{D}.modulation.lin.{S}", "single_blocks.{0}.modulation.lin.{1}");

    // Double blocks (pass through)
    m.add_rule("double_blocks.{D}.img_attn.qkv.{S}", "double_blocks.{0}.img_attn.qkv.{1}");
    m.add_rule("double_blocks.{D}.img_attn.norm.{S}", "double_blocks.{0}.img_attn.norm.{1}");
    m.add_rule("double_blocks.{D}.img_attn.proj.{S}", "double_blocks.{0}.img_attn.proj.{1}");
    m.add_rule("double_blocks.{D}.img_mlp.0.{S}", "double_blocks.{0}.img_mlp.0.{1}");
    m.add_rule("double_blocks.{D}.img_mlp.2.{S}", "double_blocks.{0}.img_mlp.2.{1}");
    m.add_rule("double_blocks.{D}.img_mod.lin.{S}", "double_blocks.{0}.img_mod.lin.{1}");
    m.add_rule("double_blocks.{D}.txt_attn.qkv.{S}", "double_blocks.{0}.txt_attn.qkv.{1}");
    m.add_rule("double_blocks.{D}.txt_attn.norm.{S}", "double_blocks.{0}.txt_attn.norm.{1}");
    m.add_rule("double_blocks.{D}.txt_attn.proj.{S}", "double_blocks.{0}.txt_attn.proj.{1}");
    m.add_rule("double_blocks.{D}.txt_mlp.0.{S}", "double_blocks.{0}.txt_mlp.0.{1}");
    m.add_rule("double_blocks.{D}.txt_mlp.2.{S}", "double_blocks.{0}.txt_mlp.2.{1}");
    m.add_rule("double_blocks.{D}.txt_mod.lin.{S}", "double_blocks.{0}.txt_mod.lin.{1}");

    // Final layer
    m.add_rule("final_layer.linear.{S}", "diffusion.dit.final_layer.linear.{0}");
    m.add_rule("final_layer.adaLN_modulation.1.{S}", "diffusion.dit.final_layer.adaLN_modulation.1.{0}");

    // --- HF Diffusers naming ---

    // Top-level embeddings
    m.add_rule("context_embedder.{S}", "txt_in.{0}");
    m.add_rule("x_embedder.weight", "img_in.weight");
    m.add_rule("x_embedder.bias", "img_in.bias");
    m.add_rule("proj_out.{S}", "proj_out.{0}");

    // Double blocks - image attention (separate Q/K/V)
    m.add_rule("transformer_blocks.{D}.attn.to_q.{S}", "double_blocks.{0}.img_attn.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_k.{S}", "double_blocks.{0}.img_attn.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_v.{S}", "double_blocks.{0}.img_attn.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_q.weight", "double_blocks.{0}.img_attn.norm.query_norm.scale");
    m.add_rule("transformer_blocks.{D}.attn.norm_k.weight", "double_blocks.{0}.img_attn.norm.key_norm.scale");
    m.add_rule("transformer_blocks.{D}.attn.to_out.0.{S}", "double_blocks.{0}.img_attn.proj.{1}");

    // Double blocks - image MLP
    m.add_rule("transformer_blocks.{D}.ff.net.0.proj.{S}", "double_blocks.{0}.img_mlp.0.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.2.{S}", "double_blocks.{0}.img_mlp.2.{1}");

    // Double blocks - text attention (separate Q/K/V)
    m.add_rule("transformer_blocks.{D}.attn.add_q_proj.{S}", "double_blocks.{0}.txt_attn.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_k_proj.{S}", "double_blocks.{0}.txt_attn.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_v_proj.{S}", "double_blocks.{0}.txt_attn.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_added_q.weight", "double_blocks.{0}.txt_attn.norm.query_norm.scale");
    m.add_rule("transformer_blocks.{D}.attn.norm_added_k.weight", "double_blocks.{0}.txt_attn.norm.key_norm.scale");
    m.add_rule("transformer_blocks.{D}.attn.to_add_out.{S}", "double_blocks.{0}.txt_attn.proj.{1}");

    // Double blocks - text MLP
    m.add_rule("transformer_blocks.{D}.ff_context.net.0.proj.{S}", "double_blocks.{0}.txt_mlp.0.{1}");
    m.add_rule("transformer_blocks.{D}.ff_context.net.2.{S}", "double_blocks.{0}.txt_mlp.2.{1}");

    // Double blocks - modulation
    m.add_rule("transformer_blocks.{D}.norm1.linear.{S}", "double_blocks.{0}.img_mod.lin.{1}");
    m.add_rule("transformer_blocks.{D}.norm1_context.linear.{S}", "double_blocks.{0}.txt_mod.lin.{1}");

    // Single blocks - separate Q/K/V + proj_mlp
    m.add_rule("single_transformer_blocks.{D}.attn.to_q.{S}", "single_blocks.{0}.attn.to_q.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_k.{S}", "single_blocks.{0}.attn.to_k.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_v.{S}", "single_blocks.{0}.attn.to_v.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.norm_q.weight", "single_blocks.{0}.norm.query_norm.scale");
    m.add_rule("single_transformer_blocks.{D}.attn.norm_k.weight", "single_blocks.{0}.norm.key_norm.scale");
    m.add_rule("single_transformer_blocks.{D}.proj_mlp.{S}", "single_blocks.{0}.proj_mlp.{1}");
    m.add_rule("single_transformer_blocks.{D}.proj_out.{S}", "single_blocks.{0}.linear2.{1}");

    // Single blocks - modulation
    m.add_rule("single_transformer_blocks.{D}.norm.linear.{S}", "single_blocks.{0}.modulation.lin.{1}");

    return m;
}

// ============================================================================
// SD3 MMDiT tensor name mappings
// Supports both HF Diffusers and ComfyUI single-file format
// ============================================================================
TensorMapper build_dit_sd3_mapper() {
    TensorMapper m;

    // --- HuggingFace diffusers format ---

    // Patch embedding
    m.add_rule("pos_embed.proj.{S}", "diffusion.dit.patch_embed.proj.{0}");
    m.add_rule("pos_embed.pos_embed", "diffusion.dit.pos_embed");

    // Time/pooled embedding
    m.add_rule("time_text_embed.timestep_embedder.linear_1.{S}", "diffusion.dit.time_embed.linear1.{0}");
    m.add_rule("time_text_embed.timestep_embedder.linear_2.{S}", "diffusion.dit.time_embed.linear2.{0}");
    m.add_rule("time_text_embed.text_embedder.linear_1.{S}", "diffusion.dit.pooled_text_embed.linear1.{0}");
    m.add_rule("time_text_embed.text_embedder.linear_2.{S}", "diffusion.dit.pooled_text_embed.linear2.{0}");

    // Context projection
    m.add_rule("context_embedder.{S}", "diffusion.dit.context_embed.{0}");

    // Joint transformer blocks (diffusers naming)
    m.add_rule("transformer_blocks.{D}.norm1.linear.{S}", "diffusion.dit.block.{0}.norm1_modulation.{1}");
    m.add_rule("transformer_blocks.{D}.norm1_context.linear.{S}", "diffusion.dit.block.{0}.norm1_context_modulation.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_q.{S}", "diffusion.dit.block.{0}.attn.q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_k.{S}", "diffusion.dit.block.{0}.attn.k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_v.{S}", "diffusion.dit.block.{0}.attn.v.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_out.0.{S}", "diffusion.dit.block.{0}.attn.proj.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_q_proj.{S}", "diffusion.dit.block.{0}.attn.context_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_k_proj.{S}", "diffusion.dit.block.{0}.attn.context_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_v_proj.{S}", "diffusion.dit.block.{0}.attn.context_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_add_out.{S}", "diffusion.dit.block.{0}.attn.context_proj.{1}");

    // QK normalization (diffusers)
    m.add_rule("transformer_blocks.{D}.attn.norm_q.{S}", "diffusion.dit.block.{0}.attn.norm_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_k.{S}", "diffusion.dit.block.{0}.attn.norm_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_added_q.{S}", "diffusion.dit.block.{0}.attn.norm_added_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_added_k.{S}", "diffusion.dit.block.{0}.attn.norm_added_k.{1}");

    // FFN (diffusers)
    m.add_rule("transformer_blocks.{D}.ff.net.0.proj.{S}", "diffusion.dit.block.{0}.ff.geglu.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.2.{S}", "diffusion.dit.block.{0}.ff.linear.{1}");
    m.add_rule("transformer_blocks.{D}.ff_context.net.0.proj.{S}", "diffusion.dit.block.{0}.ff_context.geglu.{1}");
    m.add_rule("transformer_blocks.{D}.ff_context.net.2.{S}", "diffusion.dit.block.{0}.ff_context.linear.{1}");

    // Final layer (diffusers)
    m.add_rule("norm_out.linear.{S}", "diffusion.dit.norm_out_modulation.{0}");
    m.add_rule("proj_out.{S}", "diffusion.dit.proj_out.{0}");

    // --- ComfyUI single-file format ---

    // Joint blocks: image stream (x_block)
    m.add_rule("joint_blocks.{D}.x_block.adaLN_modulation.1.{S}", "diffusion.dit.block.{0}.norm1_modulation.{1}");
    m.add_rule("joint_blocks.{D}.x_block.attn.to_q.{S}", "diffusion.dit.block.{0}.attn.q.{1}");
    m.add_rule("joint_blocks.{D}.x_block.attn.to_k.{S}", "diffusion.dit.block.{0}.attn.k.{1}");
    m.add_rule("joint_blocks.{D}.x_block.attn.to_v.{S}", "diffusion.dit.block.{0}.attn.v.{1}");
    m.add_rule("joint_blocks.{D}.x_block.attn.proj.{S}", "diffusion.dit.block.{0}.attn.proj.{1}");
    m.add_rule("joint_blocks.{D}.x_block.attn.qkv.{S}", "diffusion.dit.block.{0}.attn.qkv.{1}");
    m.add_rule("joint_blocks.{D}.x_block.attn.ln_q.{S}", "diffusion.dit.block.{0}.attn.norm_q.{1}");
    m.add_rule("joint_blocks.{D}.x_block.attn.ln_k.{S}", "diffusion.dit.block.{0}.attn.norm_k.{1}");
    m.add_rule("joint_blocks.{D}.x_block.mlp.fc1.{S}", "diffusion.dit.block.{0}.ff.geglu.{1}");
    m.add_rule("joint_blocks.{D}.x_block.mlp.fc2.{S}", "diffusion.dit.block.{0}.ff.linear.{1}");

    // Joint blocks: text stream (context_block)
    m.add_rule("joint_blocks.{D}.context_block.adaLN_modulation.1.{S}", "diffusion.dit.block.{0}.norm1_context_modulation.{1}");
    m.add_rule("joint_blocks.{D}.context_block.attn.to_q.{S}", "diffusion.dit.block.{0}.attn.context_q.{1}");
    m.add_rule("joint_blocks.{D}.context_block.attn.to_k.{S}", "diffusion.dit.block.{0}.attn.context_k.{1}");
    m.add_rule("joint_blocks.{D}.context_block.attn.to_v.{S}", "diffusion.dit.block.{0}.attn.context_v.{1}");
    m.add_rule("joint_blocks.{D}.context_block.attn.proj.{S}", "diffusion.dit.block.{0}.attn.context_proj.{1}");
    m.add_rule("joint_blocks.{D}.context_block.attn.qkv.{S}", "diffusion.dit.block.{0}.attn.context_qkv.{1}");
    m.add_rule("joint_blocks.{D}.context_block.attn.ln_q.{S}", "diffusion.dit.block.{0}.attn.norm_added_q.{1}");
    m.add_rule("joint_blocks.{D}.context_block.attn.ln_k.{S}", "diffusion.dit.block.{0}.attn.norm_added_k.{1}");
    m.add_rule("joint_blocks.{D}.context_block.mlp.fc1.{S}", "diffusion.dit.block.{0}.ff_context.geglu.{1}");
    m.add_rule("joint_blocks.{D}.context_block.mlp.fc2.{S}", "diffusion.dit.block.{0}.ff_context.linear.{1}");

    // ComfyUI final layer
    m.add_rule("final_layer.adaLN_modulation.1.{S}", "diffusion.dit.norm_out_modulation.{0}");
    m.add_rule("final_layer.linear.{S}", "diffusion.dit.proj_out.{0}");

    // ComfyUI time embedding
    m.add_rule("t_embedder.mlp.0.{S}", "diffusion.dit.time_embed.linear1.{0}");
    m.add_rule("t_embedder.mlp.2.{S}", "diffusion.dit.time_embed.linear2.{0}");

    // ComfyUI pooled text embedding
    m.add_rule("y_embedder.mlp.0.{S}", "diffusion.dit.pooled_text_embed.linear1.{0}");
    m.add_rule("y_embedder.mlp.2.{S}", "diffusion.dit.pooled_text_embed.linear2.{0}");

    // ComfyUI patch embedding
    m.add_rule("x_embedder.proj.{S}", "diffusion.dit.patch_embed.proj.{0}");

    // ComfyUI position embedding (exact match, no captures)
    m.add_rule("pos_embed", "diffusion.dit.pos_embed");

    return m;
}

// ============================================================================
// Wan DiT tensor name mappings
// Matches ComfyUI-repackaged naming (model.diffusion_model.* prefix stripped)
// ============================================================================
TensorMapper build_dit_wan_mapper() {
    TensorMapper m;

    // Time embedding MLP
    m.add_rule("time_embedding.0.{S}", "diffusion_model.time_embedding.0.{0}");
    m.add_rule("time_embedding.2.{S}", "diffusion_model.time_embedding.2.{0}");

    // Time projection (extra layer in Wan)
    m.add_rule("time_projection.1.{S}", "diffusion_model.time_projection.1.{0}");

    // Patch embedding (3D conv)
    m.add_rule("patch_embedding.{S}", "diffusion_model.patch_embedding.{0}");

    // Text embedding projection (2-layer MLP)
    m.add_rule("text_embedding.0.{S}", "diffusion_model.text_embedding.0.{0}");
    m.add_rule("text_embedding.2.{S}", "diffusion_model.text_embedding.2.{0}");

    // Cross-attention blocks - self attention
    m.add_rule("blocks.{D}.self_attn.q.{S}", "diffusion_model.blocks.{0}.self_attn.q.{1}");
    m.add_rule("blocks.{D}.self_attn.k.{S}", "diffusion_model.blocks.{0}.self_attn.k.{1}");
    m.add_rule("blocks.{D}.self_attn.v.{S}", "diffusion_model.blocks.{0}.self_attn.v.{1}");
    m.add_rule("blocks.{D}.self_attn.o.{S}", "diffusion_model.blocks.{0}.self_attn.o.{1}");
    m.add_rule("blocks.{D}.self_attn.norm_q.{S}", "diffusion_model.blocks.{0}.self_attn.norm_q.{1}");
    m.add_rule("blocks.{D}.self_attn.norm_k.{S}", "diffusion_model.blocks.{0}.self_attn.norm_k.{1}");

    // Cross-attention blocks - cross attention
    m.add_rule("blocks.{D}.cross_attn.q.{S}", "diffusion_model.blocks.{0}.cross_attn.q.{1}");
    m.add_rule("blocks.{D}.cross_attn.k.{S}", "diffusion_model.blocks.{0}.cross_attn.k.{1}");
    m.add_rule("blocks.{D}.cross_attn.v.{S}", "diffusion_model.blocks.{0}.cross_attn.v.{1}");
    m.add_rule("blocks.{D}.cross_attn.o.{S}", "diffusion_model.blocks.{0}.cross_attn.o.{1}");
    m.add_rule("blocks.{D}.cross_attn.norm_q.{S}", "diffusion_model.blocks.{0}.cross_attn.norm_q.{1}");
    m.add_rule("blocks.{D}.cross_attn.norm_k.{S}", "diffusion_model.blocks.{0}.cross_attn.norm_k.{1}");

    // Cross-attention blocks - FFN and norms
    m.add_rule("blocks.{D}.norm3.{S}", "diffusion_model.blocks.{0}.norm3.{1}");
    m.add_rule("blocks.{D}.ffn.0.{S}", "diffusion_model.blocks.{0}.ffn.0.{1}");
    m.add_rule("blocks.{D}.ffn.2.{S}", "diffusion_model.blocks.{0}.ffn.2.{1}");

    // Per-block modulation (static tensor [1, 6, hidden])
    m.add_rule("blocks.{D}.modulation", "diffusion_model.blocks.{0}.modulation");

    // Final layer (head)
    m.add_rule("head.head.{S}", "diffusion_model.head.head.{0}");
    m.add_rule("head.modulation", "diffusion_model.head.modulation");

    return m;
}

// ============================================================================
// PixArt-Sigma DiT tensor name mappings
// Identity mapping -- store with HF diffusers names directly
// ============================================================================
TensorMapper build_dit_pixart_mapper() {
    TensorMapper m;

    // AdaLN-Single: shared timestep embedding for all blocks
    m.add_rule("adaln_single.{S}", "adaln_single.{0}");

    // Caption projection: T5 4096 -> hidden_size (2-layer GELU MLP)
    m.add_rule("caption_projection.{S}", "caption_projection.{0}");

    // Patch embedding and learned position embedding
    m.add_rule("pos_embed.proj.{S}", "pos_embed.proj.{0}");
    m.add_rule("pos_embed.pos_embed", "pos_embed.pos_embed");

    // Transformer blocks - self attention (attn1)
    m.add_rule("transformer_blocks.{D}.attn1.to_q.{S}", "transformer_blocks.{0}.attn1.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_k.{S}", "transformer_blocks.{0}.attn1.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_v.{S}", "transformer_blocks.{0}.attn1.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_out.0.{S}", "transformer_blocks.{0}.attn1.to_out.0.{1}");

    // Transformer blocks - cross attention (attn2)
    m.add_rule("transformer_blocks.{D}.attn2.to_q.{S}", "transformer_blocks.{0}.attn2.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_k.{S}", "transformer_blocks.{0}.attn2.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_v.{S}", "transformer_blocks.{0}.attn2.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_out.0.{S}", "transformer_blocks.{0}.attn2.to_out.0.{1}");

    // GEGLU FFN
    m.add_rule("transformer_blocks.{D}.ff.net.0.proj.{S}", "transformer_blocks.{0}.ff.net.0.proj.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.2.{S}", "transformer_blocks.{0}.ff.net.2.{1}");

    // Per-block scale_shift_table
    m.add_rule("transformer_blocks.{D}.scale_shift_table", "transformer_blocks.{0}.scale_shift_table");

    // Layer norms
    m.add_rule("transformer_blocks.{D}.norm1.{S}", "transformer_blocks.{0}.norm1.{1}");
    m.add_rule("transformer_blocks.{D}.norm2.{S}", "transformer_blocks.{0}.norm2.{1}");

    // Output
    m.add_rule("norm_out.{S}", "norm_out.{0}");
    m.add_rule("proj_out.{S}", "proj_out.{0}");

    // Top-level output scale_shift_table
    m.add_rule("scale_shift_table", "scale_shift_table");

    return m;
}

// ============================================================================
// HunyuanVideo DiT tensor name mappings
// HF diffusers -> Tencent naming for C++ loader
// ============================================================================
TensorMapper build_dit_hunyuan_video_mapper() {
    TensorMapper m;

    // Patch embedding
    m.add_rule("x_embedder.proj.{S}", "img_in.proj.{0}");

    // Text embedding projection
    m.add_rule("context_embedder.proj_in.{S}", "txt_in.input_embedder.{0}");

    // Time embedding
    m.add_rule("time_text_embed.timestep_embedder.linear_1.{S}", "time_in.mlp.0.{0}");
    m.add_rule("time_text_embed.timestep_embedder.linear_2.{S}", "time_in.mlp.2.{0}");

    // Guidance embedding
    m.add_rule("time_text_embed.guidance_embedder.linear_1.{S}", "guidance_in.mlp.0.{0}");
    m.add_rule("time_text_embed.guidance_embedder.linear_2.{S}", "guidance_in.mlp.2.{0}");

    // Pooled text embedding
    m.add_rule("time_text_embed.text_embedder.linear_1.{S}", "vector_in.in_layer.{0}");
    m.add_rule("time_text_embed.text_embedder.linear_2.{S}", "vector_in.out_layer.{0}");

    // Double blocks - image attention
    m.add_rule("transformer_blocks.{D}.attn.to_q.{S}", "double_blocks.{0}.img_attn.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_k.{S}", "double_blocks.{0}.img_attn.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_v.{S}", "double_blocks.{0}.img_attn.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_out.0.{S}", "double_blocks.{0}.img_attn.proj.{1}");

    // Double blocks - text attention
    m.add_rule("transformer_blocks.{D}.attn.add_q_proj.{S}", "double_blocks.{0}.txt_attn.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_k_proj.{S}", "double_blocks.{0}.txt_attn.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_v_proj.{S}", "double_blocks.{0}.txt_attn.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_add_out.{S}", "double_blocks.{0}.txt_attn.proj.{1}");

    // QK norms - image
    m.add_rule("transformer_blocks.{D}.attn.norm_q.{S}", "double_blocks.{0}.img_attn.q_norm.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_k.{S}", "double_blocks.{0}.img_attn.k_norm.{1}");

    // QK norms - text
    m.add_rule("transformer_blocks.{D}.attn.norm_added_q.{S}", "double_blocks.{0}.txt_attn.q_norm.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_added_k.{S}", "double_blocks.{0}.txt_attn.k_norm.{1}");

    // Image MLP
    m.add_rule("transformer_blocks.{D}.ff.net.0.proj.{S}", "double_blocks.{0}.img_mlp.0.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.2.{S}", "double_blocks.{0}.img_mlp.2.{1}");

    // Text MLP
    m.add_rule("transformer_blocks.{D}.ff_context.net.0.proj.{S}", "double_blocks.{0}.txt_mlp.0.{1}");
    m.add_rule("transformer_blocks.{D}.ff_context.net.2.{S}", "double_blocks.{0}.txt_mlp.2.{1}");

    // Image modulation
    m.add_rule("transformer_blocks.{D}.norm1.linear.{S}", "double_blocks.{0}.img_mod.lin.{1}");

    // Text modulation
    m.add_rule("transformer_blocks.{D}.norm1_context.linear.{S}", "double_blocks.{0}.txt_mod.lin.{1}");

    // Single blocks - separate Q/K/V
    m.add_rule("single_transformer_blocks.{D}.attn.to_q.{S}", "single_blocks.{0}.attn.to_q.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_k.{S}", "single_blocks.{0}.attn.to_k.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_v.{S}", "single_blocks.{0}.attn.to_v.{1}");

    // Single blocks - QK norms
    m.add_rule("single_transformer_blocks.{D}.attn.norm_q.{S}", "single_blocks.{0}.q_norm.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.norm_k.{S}", "single_blocks.{0}.k_norm.{1}");

    // Single block output and MLP
    m.add_rule("single_transformer_blocks.{D}.proj_out.{S}", "single_blocks.{0}.linear2.{1}");
    m.add_rule("single_transformer_blocks.{D}.proj_mlp.{S}", "single_blocks.{0}.proj_mlp.{1}");

    // Single block modulation
    m.add_rule("single_transformer_blocks.{D}.norm.linear.{S}", "single_blocks.{0}.modulation.lin.{1}");

    // Token refiner blocks
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.attn.to_q.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.self_attn.to_q.{1}");
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.attn.to_k.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.self_attn.to_k.{1}");
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.attn.to_v.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.self_attn.to_v.{1}");
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.attn.to_out.0.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.self_attn.proj.{1}");
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.ff.net.0.proj.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.mlp.0.{1}");
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.ff.net.2.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.mlp.2.{1}");
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.norm1.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.norm1.{1}");
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.norm2.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.norm2.{1}");
    m.add_rule("context_embedder.token_refiner.refiner_blocks.{D}.norm_out.linear.{S}",
               "txt_in.individual_token_refiner.blocks.{0}.adaLN_modulation.1.{1}");

    // Token refiner timestep embedding
    m.add_rule("context_embedder.time_text_embed.timestep_embedder.linear_1.{S}",
               "txt_in.t_embedder.mlp.0.{0}");
    m.add_rule("context_embedder.time_text_embed.timestep_embedder.linear_2.{S}",
               "txt_in.t_embedder.mlp.2.{0}");

    // Token refiner text embedding
    m.add_rule("context_embedder.time_text_embed.text_embedder.linear_1.{S}",
               "txt_in.text_embedder.linear_1.{0}");
    m.add_rule("context_embedder.time_text_embed.text_embedder.linear_2.{S}",
               "txt_in.text_embedder.linear_2.{0}");

    // Final layer
    m.add_rule("norm_out.linear.{S}", "final_layer.adaLN_modulation.1.{0}");
    m.add_rule("proj_out.{S}", "final_layer.linear.{0}");

    // Identity passthrough for already-converted Tencent naming
    m.add_rule("img_in.{S}", "img_in.{0}");
    m.add_rule("txt_in.{S}", "txt_in.{0}");
    m.add_rule("time_in.{S}", "time_in.{0}");
    m.add_rule("guidance_in.{S}", "guidance_in.{0}");
    m.add_rule("vector_in.{S}", "vector_in.{0}");
    m.add_rule("double_blocks.{S}", "double_blocks.{0}");
    m.add_rule("single_blocks.{S}", "single_blocks.{0}");
    m.add_rule("final_layer.{S}", "final_layer.{0}");
    m.add_rule("individual_token_refiner.{S}", "individual_token_refiner.{0}");

    return m;
}

// ============================================================================
// Hunyuan-DiT tensor name mappings
// Identity mapping -- store with Tencent/diffusers names
// ============================================================================
TensorMapper build_dit_hunyuan_dit_mapper() {
    TensorMapper m;

    // Time embedding
    m.add_rule("time_extra_emb.{S}", "time_extra_emb.{0}");

    // T5 text projection MLP
    m.add_rule("mlp_t5.{S}", "mlp_t5.{0}");

    // Learnable text embedding padding
    m.add_rule("text_embedding_padding", "text_embedding_padding");

    // Attention pooler for T5 features
    m.add_rule("pooler.{S}", "pooler.{0}");

    // Extra embedder
    m.add_rule("extra_embedder.{S}", "extra_embedder.{0}");

    // Patch embedding
    m.add_rule("x_embedder.{S}", "x_embedder.{0}");

    // Transformer blocks
    m.add_rule("blocks.{S}", "blocks.{0}");

    // Final layer
    m.add_rule("final_layer.{S}", "final_layer.{0}");

    return m;
}

// ============================================================================
// LTX-Video DiT tensor name mappings
// Identity mapping
// ============================================================================
TensorMapper build_dit_ltx_video_mapper() {
    TensorMapper m;

    // AdaLN-Single: shared timestep modulation
    m.add_rule("adaln_single.{S}", "adaln_single.{0}");

    // Caption projection
    m.add_rule("caption_projection.{S}", "caption_projection.{0}");

    // Input/output projections
    m.add_rule("proj_in.{S}", "proj_in.{0}");
    m.add_rule("proj_out.{S}", "proj_out.{0}");

    // Transformer blocks
    m.add_rule("transformer_blocks.{S}", "transformer_blocks.{0}");

    // Final normalization
    m.add_rule("norm_out.{S}", "norm_out.{0}");

    return m;
}

// ============================================================================
// Lumina-Image 2.0 DiT tensor name mappings
// Identity mapping -- store with original names
// ============================================================================
TensorMapper build_dit_lumina2_mapper() {
    TensorMapper m;

    // Timestep embedding
    m.add_rule("time_caption_embed.timestep_embedder.{S}", "time_caption_embed.timestep_embedder.{0}");

    // Caption embedder
    m.add_rule("time_caption_embed.caption_embedder.{S}", "time_caption_embed.caption_embedder.{0}");

    // Patch embedding
    m.add_rule("x_embedder.{S}", "x_embedder.{0}");

    // Context refiner blocks
    m.add_rule("context_refiner.{S}", "context_refiner.{0}");

    // Noise refiner blocks
    m.add_rule("noise_refiner.{S}", "noise_refiner.{0}");

    // Main transformer layers
    m.add_rule("layers.{S}", "layers.{0}");

    // Output normalization
    m.add_rule("norm_out.{S}", "norm_out.{0}");

    return m;
}

// ============================================================================
// Mochi DiT tensor name mappings
// HF diffusers -> Genmo naming for C++ loader
// ============================================================================
TensorMapper build_dit_mochi_mapper() {
    TensorMapper m;

    // Timestep embedding
    m.add_rule("time_embed.timestep_embedder.linear_1.{S}", "t_embedder.mlp.0.{0}");
    m.add_rule("time_embed.timestep_embedder.linear_2.{S}", "t_embedder.mlp.2.{0}");

    // Patch embedding
    m.add_rule("patch_embed.proj.{S}", "x_embedder.{0}");

    // T5 -> text_dim projection
    m.add_rule("time_embed.caption_proj.{S}", "t5_y_embedder.{0}");

    // T5 attention pooler
    m.add_rule("time_embed.pooler.to_q.{S}", "t5_yproj.to_q.{0}");
    m.add_rule("time_embed.pooler.to_kv.{S}", "t5_yproj.to_kv.{0}");
    m.add_rule("time_embed.pooler.to_out.{S}", "t5_yproj.to_out.{0}");

    // Learned per-head 3D RoPE frequencies
    m.add_rule("pos_frequencies", "pos_frequencies");

    // Asymmetric blocks - visual stream attention
    m.add_rule("transformer_blocks.{D}.attn1.to_q.{S}", "blocks.{0}.attn.q_x.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_k.{S}", "blocks.{0}.attn.k_x.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_v.{S}", "blocks.{0}.attn.v_x.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_out.0.{S}", "blocks.{0}.attn.proj_x.{1}");

    // Text stream attention
    m.add_rule("transformer_blocks.{D}.attn1.add_q_proj.{S}", "blocks.{0}.attn.q_y.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.add_k_proj.{S}", "blocks.{0}.attn.k_y.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.add_v_proj.{S}", "blocks.{0}.attn.v_y.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_add_out.{S}", "blocks.{0}.attn.proj_y.{1}");

    // QK norms (visual)
    m.add_rule("transformer_blocks.{D}.attn1.norm_q.{S}", "blocks.{0}.attn.q_norm_x.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.norm_k.{S}", "blocks.{0}.attn.k_norm_x.{1}");

    // QK norms (text)
    m.add_rule("transformer_blocks.{D}.attn1.norm_added_q.{S}", "blocks.{0}.attn.q_norm_y.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.norm_added_k.{S}", "blocks.{0}.attn.k_norm_y.{1}");

    // Modulation
    m.add_rule("transformer_blocks.{D}.norm1.linear.{S}", "blocks.{0}.mod_x.{1}");
    m.add_rule("transformer_blocks.{D}.norm1_context.linear.{S}", "blocks.{0}.mod_y.{1}");
    m.add_rule("transformer_blocks.{D}.norm1_context.linear_1.{S}", "blocks.{0}.mod_y.{1}");

    // Visual FFN (SwiGLU)
    m.add_rule("transformer_blocks.{D}.ff.net.0.proj.{S}", "blocks.{0}.mlp_x.w1.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.2.{S}", "blocks.{0}.mlp_x.w2.{1}");

    // Text FFN
    m.add_rule("transformer_blocks.{D}.ff_context.net.0.proj.{S}", "blocks.{0}.mlp_y.w1.{1}");
    m.add_rule("transformer_blocks.{D}.ff_context.net.2.{S}", "blocks.{0}.mlp_y.w2.{1}");

    // Final output layer
    m.add_rule("norm_out.linear.{S}", "final_layer.mod.{0}");
    m.add_rule("proj_out.{S}", "final_layer.linear.{0}");

    // Identity passthrough for already-converted Genmo naming
    m.add_rule("t_embedder.{S}", "t_embedder.{0}");
    m.add_rule("x_embedder.{S}", "x_embedder.{0}");
    m.add_rule("t5_y_embedder.{S}", "t5_y_embedder.{0}");
    m.add_rule("t5_yproj.{S}", "t5_yproj.{0}");
    m.add_rule("blocks.{S}", "blocks.{0}");
    m.add_rule("final_layer.{S}", "final_layer.{0}");

    return m;
}

// ============================================================================
// Qwen-Image MMDiT tensor name mappings
// Map to diffusion.dit prefix
// ============================================================================
TensorMapper build_dit_qwen_image_mapper() {
    TensorMapper m;

    // Patch embedding
    m.add_rule("img_in.{S}", "diffusion.dit.img_in.{0}");

    // Text embedding
    m.add_rule("txt_in.{S}", "diffusion.dit.txt_in.{0}");

    // Time + text embedder
    m.add_rule("time_text_embed.timestep_embedder.{S}", "diffusion.dit.time_text_embed.timestep_embedder.{0}");
    m.add_rule("time_text_embed.text_embedder.{S}", "diffusion.dit.time_text_embed.text_embedder.{0}");

    // Text norm
    m.add_rule("txt_norm.{S}", "diffusion.dit.txt_norm.{0}");

    // Output projection and norm
    m.add_rule("proj_out.{S}", "diffusion.dit.proj_out.{0}");
    m.add_rule("norm_out.linear.{S}", "diffusion.dit.norm_out.linear.{0}");

    // Transformer blocks
    m.add_rule("transformer_blocks.{S}", "diffusion.dit.transformer_blocks.{0}");

    return m;
}

// ============================================================================
// Chroma DiT tensor name mappings
// FLUX base + ChromaApproximator distilled guidance layer
// Supports both FLUX-original naming and HF Diffusers naming
// ============================================================================
TensorMapper build_dit_chroma_mapper() {
    TensorMapper m;

    // --- FLUX-original naming ---

    // Top-level embeddings
    m.add_rule("x_embedder.proj.{S}", "img_in.{0}");
    m.add_rule("time_in.in_layer.{S}", "diffusion.dit.time_embed.mlp.0.{0}");
    m.add_rule("time_in.out_layer.{S}", "diffusion.dit.time_embed.mlp.2.{0}");
    m.add_rule("vector_in.in_layer.{S}", "vector_in.in_layer.{0}");
    m.add_rule("vector_in.out_layer.{S}", "vector_in.out_layer.{0}");
    m.add_rule("guidance_in.in_layer.{S}", "diffusion.dit.guidance_embed.mlp.0.{0}");
    m.add_rule("guidance_in.out_layer.{S}", "diffusion.dit.guidance_embed.mlp.2.{0}");
    m.add_rule("txt_in.{S}", "txt_in.{0}");

    // Double blocks (fused QKV)
    m.add_rule("double_blocks.{D}.img_attn.qkv.{S}", "double_blocks.{0}.img_attn.qkv.{1}");
    m.add_rule("double_blocks.{D}.img_attn.norm.query_norm.{S}", "double_blocks.{0}.img_attn.norm.query_norm.{1}");
    m.add_rule("double_blocks.{D}.img_attn.norm.key_norm.{S}", "double_blocks.{0}.img_attn.norm.key_norm.{1}");
    m.add_rule("double_blocks.{D}.img_attn.proj.{S}", "double_blocks.{0}.img_attn.proj.{1}");
    m.add_rule("double_blocks.{D}.img_mlp.0.{S}", "double_blocks.{0}.img_mlp.0.{1}");
    m.add_rule("double_blocks.{D}.img_mlp.2.{S}", "double_blocks.{0}.img_mlp.2.{1}");
    m.add_rule("double_blocks.{D}.img_mod.lin.{S}", "double_blocks.{0}.img_mod.lin.{1}");
    m.add_rule("double_blocks.{D}.txt_attn.qkv.{S}", "double_blocks.{0}.txt_attn.qkv.{1}");
    m.add_rule("double_blocks.{D}.txt_attn.norm.query_norm.{S}", "double_blocks.{0}.txt_attn.norm.query_norm.{1}");
    m.add_rule("double_blocks.{D}.txt_attn.norm.key_norm.{S}", "double_blocks.{0}.txt_attn.norm.key_norm.{1}");
    m.add_rule("double_blocks.{D}.txt_attn.proj.{S}", "double_blocks.{0}.txt_attn.proj.{1}");
    m.add_rule("double_blocks.{D}.txt_mlp.0.{S}", "double_blocks.{0}.txt_mlp.0.{1}");
    m.add_rule("double_blocks.{D}.txt_mlp.2.{S}", "double_blocks.{0}.txt_mlp.2.{1}");
    m.add_rule("double_blocks.{D}.txt_mod.lin.{S}", "double_blocks.{0}.txt_mod.lin.{1}");

    // Single blocks (fused QKV+MLP)
    m.add_rule("single_blocks.{D}.linear1.{S}", "single_blocks.{0}.linear1.{1}");
    m.add_rule("single_blocks.{D}.linear2.{S}", "single_blocks.{0}.linear2.{1}");
    m.add_rule("single_blocks.{D}.norm.{S}", "single_blocks.{0}.norm.{1}");
    m.add_rule("single_blocks.{D}.modulation.lin.{S}", "single_blocks.{0}.modulation.lin.{1}");

    // Final layer
    m.add_rule("final_layer.linear.{S}", "diffusion.dit.final_layer.linear.{0}");
    m.add_rule("final_layer.adaLN_modulation.1.{S}", "diffusion.dit.final_layer.adaLN_modulation.1.{0}");

    // --- HF Diffusers naming ---

    // Top-level embeddings
    m.add_rule("context_embedder.{S}", "txt_in.{0}");
    m.add_rule("proj_out.{S}", "proj_out.{0}");

    // Double blocks - image attention (separate Q/K/V)
    m.add_rule("transformer_blocks.{D}.attn.to_q.{S}", "double_blocks.{0}.img_attn.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_k.{S}", "double_blocks.{0}.img_attn.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.to_v.{S}", "double_blocks.{0}.img_attn.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_q.weight", "double_blocks.{0}.img_attn.norm.query_norm.scale");
    m.add_rule("transformer_blocks.{D}.attn.norm_k.weight", "double_blocks.{0}.img_attn.norm.key_norm.scale");
    m.add_rule("transformer_blocks.{D}.attn.to_out.0.{S}", "double_blocks.{0}.img_attn.proj.{1}");

    // Double blocks - image MLP
    m.add_rule("transformer_blocks.{D}.ff.net.0.proj.{S}", "double_blocks.{0}.img_mlp.0.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.2.{S}", "double_blocks.{0}.img_mlp.2.{1}");

    // Double blocks - text attention (separate Q/K/V)
    m.add_rule("transformer_blocks.{D}.attn.add_q_proj.{S}", "double_blocks.{0}.txt_attn.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_k_proj.{S}", "double_blocks.{0}.txt_attn.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn.add_v_proj.{S}", "double_blocks.{0}.txt_attn.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn.norm_added_q.weight", "double_blocks.{0}.txt_attn.norm.query_norm.scale");
    m.add_rule("transformer_blocks.{D}.attn.norm_added_k.weight", "double_blocks.{0}.txt_attn.norm.key_norm.scale");
    m.add_rule("transformer_blocks.{D}.attn.to_add_out.{S}", "double_blocks.{0}.txt_attn.proj.{1}");

    // Double blocks - text MLP
    m.add_rule("transformer_blocks.{D}.ff_context.net.0.proj.{S}", "double_blocks.{0}.txt_mlp.0.{1}");
    m.add_rule("transformer_blocks.{D}.ff_context.net.2.{S}", "double_blocks.{0}.txt_mlp.2.{1}");

    // Double blocks - modulation
    m.add_rule("transformer_blocks.{D}.norm1.linear.{S}", "double_blocks.{0}.img_mod.lin.{1}");
    m.add_rule("transformer_blocks.{D}.norm1_context.linear.{S}", "double_blocks.{0}.txt_mod.lin.{1}");

    // Single blocks - separate Q/K/V + proj_mlp
    m.add_rule("single_transformer_blocks.{D}.attn.to_q.{S}", "single_blocks.{0}.attn.to_q.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_k.{S}", "single_blocks.{0}.attn.to_k.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_v.{S}", "single_blocks.{0}.attn.to_v.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.norm_q.weight", "single_blocks.{0}.norm.query_norm.scale");
    m.add_rule("single_transformer_blocks.{D}.attn.norm_k.weight", "single_blocks.{0}.norm.key_norm.scale");
    m.add_rule("single_transformer_blocks.{D}.proj_mlp.{S}", "single_blocks.{0}.proj_mlp.{1}");
    m.add_rule("single_transformer_blocks.{D}.proj_out.{S}", "single_blocks.{0}.linear2.{1}");

    // Single blocks - modulation
    m.add_rule("single_transformer_blocks.{D}.norm.linear.{S}", "single_blocks.{0}.modulation.lin.{1}");

    // ChromaApproximator distilled guidance layer
    // FLUX-original naming
    m.add_rule("distilled_guidance_layer.in_proj.{S}", "distilled_guidance_layer.in_proj.{0}");
    m.add_rule("distilled_guidance_layer.out_proj.{S}", "distilled_guidance_layer.out_proj.{0}");

    // HF naming: linear_1/linear_2 (underscore), norms separate from layers
    m.add_rule("distilled_guidance_layer.layers.{D}.linear_1.{S}", "distilled_guidance_layer.layers.{0}.linear1.{1}");
    m.add_rule("distilled_guidance_layer.layers.{D}.linear_2.{S}", "distilled_guidance_layer.layers.{0}.linear2.{1}");
    m.add_rule("distilled_guidance_layer.norms.{D}.{S}", "distilled_guidance_layer.layers.{0}.norm.{1}");

    // FLUX-original naming for distilled_guidance_layer.layers (pass through)
    m.add_rule("distilled_guidance_layer.layers.{D}.linear1.{S}", "distilled_guidance_layer.layers.{0}.linear1.{1}");
    m.add_rule("distilled_guidance_layer.layers.{D}.linear2.{S}", "distilled_guidance_layer.layers.{0}.linear2.{1}");
    m.add_rule("distilled_guidance_layer.layers.{D}.norm.{S}", "distilled_guidance_layer.layers.{0}.norm.{1}");

    // HF x_embedder (no .proj. subpath, direct weight/bias)
    m.add_rule("x_embedder.weight", "img_in.weight");
    m.add_rule("x_embedder.bias", "img_in.bias");

    return m;
}

// ============================================================================
// Z-Image S3-DiT tensor name mappings
// Map to diffusion.dit prefix
// ============================================================================
TensorMapper build_dit_z_image_mapper() {
    TensorMapper m;

    // Patch embedding (HF: all_x_embedder.{res}.* -> x_embedder.*)
    m.add_rule("all_x_embedder.{*}.{S}", "diffusion.dit.x_embedder.{1}");
    m.add_rule("x_embedder.{S}", "diffusion.dit.x_embedder.{0}");

    // Time embedding MLP
    m.add_rule("t_embedder.{S}", "diffusion.dit.t_embedder.{0}");

    // Caption embedding
    m.add_rule("cap_embedder.{S}", "diffusion.dit.cap_embedder.{0}");

    // Padding tokens
    m.add_rule("cap_pad_token", "diffusion.dit.cap_pad_token");
    m.add_rule("x_pad_token", "diffusion.dit.x_pad_token");

    // Main transformer layers
    m.add_rule("layers.{S}", "diffusion.dit.layers.{0}");

    // Noise refiner blocks
    m.add_rule("noise_refiner.{S}", "diffusion.dit.noise_refiner.{0}");

    // Context refiner blocks
    m.add_rule("context_refiner.{S}", "diffusion.dit.context_refiner.{0}");

    // Final output layer (HF: all_final_layer.{res}.* -> final_layer.*)
    m.add_rule("all_final_layer.{*}.{S}", "diffusion.dit.final_layer.{1}");
    m.add_rule("final_layer.{S}", "diffusion.dit.final_layer.{0}");

    return m;
}

// ============================================================================
// Sana DiT tensor name mappings
// GLUMBConv FFN, linear attention, per-block scale/shift table
// ============================================================================
TensorMapper build_dit_sana_mapper() {
    TensorMapper m;

    // Patch embed
    m.add_rule("patch_embed.proj.{S}", "diffusion.dit.img_in.{0}");

    // Caption projection
    m.add_rule("caption_projection.linear_1.{S}", "diffusion.dit.txt_in.0.{0}");
    m.add_rule("caption_projection.linear_2.{S}", "diffusion.dit.txt_in.2.{0}");
    m.add_rule("caption_norm.{S}", "diffusion.dit.txt_in_norm.{0}");

    // Timestep embed
    m.add_rule("time_embed.emb.timestep_embedder.linear_1.{S}", "diffusion.dit.t_embedder.mlp.0.{0}");
    m.add_rule("time_embed.emb.timestep_embedder.linear_2.{S}", "diffusion.dit.t_embedder.mlp.2.{0}");
    m.add_rule("time_embed.linear.{S}", "diffusion.dit.t_block.{0}");

    // Global scale/shift table (exact match)
    m.add_rule("scale_shift_table", "diffusion.dit.final_layer.scale_shift_table");

    // Output projection
    m.add_rule("proj_out.{S}", "diffusion.dit.final_layer.linear.{0}");

    // Transformer blocks - self attention (linear)
    m.add_rule("transformer_blocks.{D}.attn1.to_q.{S}", "diffusion.dit.blocks.{0}.attn1.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_k.{S}", "diffusion.dit.blocks.{0}.attn1.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_v.{S}", "diffusion.dit.blocks.{0}.attn1.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_out.0.{S}", "diffusion.dit.blocks.{0}.attn1.to_out.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.norm_q.{S}", "diffusion.dit.blocks.{0}.attn1.norm_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.norm_k.{S}", "diffusion.dit.blocks.{0}.attn1.norm_k.{1}");

    // Transformer blocks - cross attention
    m.add_rule("transformer_blocks.{D}.attn2.to_q.{S}", "diffusion.dit.blocks.{0}.attn2.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_k.{S}", "diffusion.dit.blocks.{0}.attn2.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_v.{S}", "diffusion.dit.blocks.{0}.attn2.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_out.0.{S}", "diffusion.dit.blocks.{0}.attn2.to_out.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.norm_q.{S}", "diffusion.dit.blocks.{0}.attn2.norm_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.norm_k.{S}", "diffusion.dit.blocks.{0}.attn2.norm_k.{1}");

    // Transformer blocks - GLUMBConv FFN
    m.add_rule("transformer_blocks.{D}.ff.conv_inverted.{S}", "diffusion.dit.blocks.{0}.ff.conv_up.{1}");
    m.add_rule("transformer_blocks.{D}.ff.conv_depth.{S}", "diffusion.dit.blocks.{0}.ff.conv_dw.{1}");
    m.add_rule("transformer_blocks.{D}.ff.conv_point.{S}", "diffusion.dit.blocks.{0}.ff.conv_down.{1}");

    // Transformer blocks - per-block scale/shift table
    m.add_rule("transformer_blocks.{D}.scale_shift_table", "diffusion.dit.blocks.{0}.scale_shift_table");

    return m;
}

// ============================================================================
// AuraFlow DiT tensor name mappings
// Hybrid MMDiT + single-stream, HF diffusers naming
// ============================================================================
TensorMapper build_dit_auraflow_mapper() {
    TensorMapper m;

    // Patch embedding
    m.add_rule("pos_embed.pos_embed", "pos_embed");
    m.add_rule("proj.{S}", "img_in.{0}");

    // Register tokens
    m.add_rule("register_tokens", "register_tokens");

    // Context embedder (text projection)
    m.add_rule("context_embedder.{S}", "context_embedder.{0}");

    // Time embedding
    m.add_rule("time_step_proj.{S}", "diffusion.dit.time_embed.mlp.0.{0}");
    m.add_rule("time_step_embed.{S}", "diffusion.dit.time_embed.mlp.2.{0}");

    // Joint (double) blocks - image attention
    m.add_rule("joint_transformer_blocks.{D}.attn.to_q.{S}", "double_blocks.{0}.img_attn.to_q.{1}");
    m.add_rule("joint_transformer_blocks.{D}.attn.to_k.{S}", "double_blocks.{0}.img_attn.to_k.{1}");
    m.add_rule("joint_transformer_blocks.{D}.attn.to_v.{S}", "double_blocks.{0}.img_attn.to_v.{1}");
    m.add_rule("joint_transformer_blocks.{D}.attn.to_out.0.{S}", "double_blocks.{0}.img_attn.proj.{1}");

    // Joint blocks - image QK norm
    m.add_rule("joint_transformer_blocks.{D}.attn.norm_q.{S}", "double_blocks.{0}.img_attn.norm.query_norm.{1}");
    m.add_rule("joint_transformer_blocks.{D}.attn.norm_k.{S}", "double_blocks.{0}.img_attn.norm.key_norm.{1}");

    // Joint blocks - image SwiGLU FFN
    m.add_rule("joint_transformer_blocks.{D}.ff.linear_1.{S}", "double_blocks.{0}.img_mlp.0.{1}");
    m.add_rule("joint_transformer_blocks.{D}.ff.linear_2.{S}", "double_blocks.{0}.img_mlp.1.{1}");
    m.add_rule("joint_transformer_blocks.{D}.ff.out_projection.{S}", "double_blocks.{0}.img_mlp.2.{1}");

    // Joint blocks - image modulation
    m.add_rule("joint_transformer_blocks.{D}.norm1.linear.{S}", "double_blocks.{0}.img_mod.lin.{1}");

    // Joint blocks - text attention
    m.add_rule("joint_transformer_blocks.{D}.attn.add_q_proj.{S}", "double_blocks.{0}.txt_attn.to_q.{1}");
    m.add_rule("joint_transformer_blocks.{D}.attn.add_k_proj.{S}", "double_blocks.{0}.txt_attn.to_k.{1}");
    m.add_rule("joint_transformer_blocks.{D}.attn.add_v_proj.{S}", "double_blocks.{0}.txt_attn.to_v.{1}");
    m.add_rule("joint_transformer_blocks.{D}.attn.to_add_out.{S}", "double_blocks.{0}.txt_attn.proj.{1}");

    // Joint blocks - text QK norm
    m.add_rule("joint_transformer_blocks.{D}.attn.norm_added_q.{S}", "double_blocks.{0}.txt_attn.norm.query_norm.{1}");
    m.add_rule("joint_transformer_blocks.{D}.attn.norm_added_k.{S}", "double_blocks.{0}.txt_attn.norm.key_norm.{1}");

    // Joint blocks - text SwiGLU FFN
    m.add_rule("joint_transformer_blocks.{D}.ff_context.linear_1.{S}", "double_blocks.{0}.txt_mlp.0.{1}");
    m.add_rule("joint_transformer_blocks.{D}.ff_context.linear_2.{S}", "double_blocks.{0}.txt_mlp.1.{1}");
    m.add_rule("joint_transformer_blocks.{D}.ff_context.out_projection.{S}", "double_blocks.{0}.txt_mlp.2.{1}");

    // Joint blocks - text modulation
    m.add_rule("joint_transformer_blocks.{D}.norm1_context.linear.{S}", "double_blocks.{0}.txt_mod.lin.{1}");

    // Single blocks - self attention
    m.add_rule("single_transformer_blocks.{D}.attn.to_q.{S}", "single_blocks.{0}.attn.to_q.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_k.{S}", "single_blocks.{0}.attn.to_k.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_v.{S}", "single_blocks.{0}.attn.to_v.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.to_out.0.{S}", "single_blocks.{0}.attn.to_out.{1}");

    // Single blocks - QK norm
    m.add_rule("single_transformer_blocks.{D}.attn.norm_q.{S}", "single_blocks.{0}.norm.query_norm.{1}");
    m.add_rule("single_transformer_blocks.{D}.attn.norm_k.{S}", "single_blocks.{0}.norm.key_norm.{1}");

    // Single blocks - SwiGLU FFN
    m.add_rule("single_transformer_blocks.{D}.ff.linear_1.{S}", "single_blocks.{0}.mlp.0.{1}");
    m.add_rule("single_transformer_blocks.{D}.ff.linear_2.{S}", "single_blocks.{0}.mlp.1.{1}");
    m.add_rule("single_transformer_blocks.{D}.ff.out_projection.{S}", "single_blocks.{0}.mlp.2.{1}");

    // Single blocks - modulation
    m.add_rule("single_transformer_blocks.{D}.norm1.linear.{S}", "single_blocks.{0}.modulation.lin.{1}");

    // Output layers
    m.add_rule("norm_out.linear.{S}", "norm_out.linear.{0}");
    m.add_rule("proj_out.{S}", "proj_out.{0}");

    return m;
}

// ============================================================================
// CogVideoX DiT tensor name mappings
// HuggingFace CogVideoXTransformer3DModel -> GGUF cogvideo.* naming
// ============================================================================
TensorMapper build_dit_cogvideo_mapper() {
    TensorMapper m;

    // Patch embedding (CogVideoXPatchEmbed)
    m.add_rule("patch_embed.proj.{S}", "cogvideo.patch_embed.proj.{0}");

    // Time embedding (TimestepEmbedding)
    m.add_rule("time_embedding.linear_1.{S}", "cogvideo.time_embed.linear_1.{0}");
    m.add_rule("time_embedding.linear_2.{S}", "cogvideo.time_embed.linear_2.{0}");

    // Text branch of the patch embedding. CogVideoX attends jointly over
    // [text; video], so this projection is not optional -- without it there is
    // no text in the sequence at all.
    m.add_rule("patch_embed.text_proj.{S}", "cogvideo.patch_embed.text_proj.{0}");

    // Transformer blocks - CogVideoXLayerNormZero x2.
    //
    // `norm{1,2}.norm` is the plain LayerNorm; `norm{1,2}.linear` is a
    // [6*dim, time_embed_dim] projection applied to silu(temb) whose six
    // chunks are (shift, scale, gate, enc_shift, enc_scale, enc_gate).
    //
    // These used to be mapped onto invented names `blocks.N.adaln.scale` and
    // `.shift`, which is a shape lie -- CogVideoX COMPUTES its modulation from
    // the time embedding and stores no per-block scale or shift. Nothing in
    // any CogVideoX checkpoint is named `adaln`. Keep it that way: a loader
    // that looks for `adaln.*` finds nothing, falls through to a bare
    // LayerNorm, and silently discards the timestep.
    m.add_rule("transformer_blocks.{D}.norm1.norm.{S}", "cogvideo.blocks.{0}.norm1.norm.{1}");
    m.add_rule("transformer_blocks.{D}.norm1.linear.{S}", "cogvideo.blocks.{0}.norm1.linear.{1}");
    m.add_rule("transformer_blocks.{D}.norm2.norm.{S}", "cogvideo.blocks.{0}.norm2.norm.{1}");
    m.add_rule("transformer_blocks.{D}.norm2.linear.{S}", "cogvideo.blocks.{0}.norm2.linear.{1}");

    // Transformer blocks - joint self-attention over [text; video].
    // attention_bias is true for every shipped CogVideoX, so the 6 QKV biases
    // per block are load-bearing, not optional.
    m.add_rule("transformer_blocks.{D}.attn1.to_q.{S}", "cogvideo.blocks.{0}.attn.q_proj.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_k.{S}", "cogvideo.blocks.{0}.attn.k_proj.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_v.{S}", "cogvideo.blocks.{0}.attn.v_proj.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_out.0.{S}", "cogvideo.blocks.{0}.attn.out_proj.{1}");

    // Per-head QK LayerNorm (eps 1e-6) over head_dim, applied after the head
    // split and before attention.
    m.add_rule("transformer_blocks.{D}.attn1.norm_q.{S}", "cogvideo.blocks.{0}.attn.norm_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.norm_k.{S}", "cogvideo.blocks.{0}.attn.norm_k.{1}");

    // Transformer blocks - feed-forward. activation_fn is "gelu-approximate",
    // a plain Linear -> tanh-GELU -> Linear. It is NOT GEGLU: `ff.net.0.proj`
    // is [4*dim, dim], not [8*dim, dim].
    m.add_rule("transformer_blocks.{D}.ff.net.0.proj.{S}", "cogvideo.blocks.{0}.ff.linear_1.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.2.{S}", "cogvideo.blocks.{0}.ff.linear_2.{1}");

    // Final normalization (nn.LayerNorm)
    m.add_rule("norm_final.{S}", "cogvideo.final_norm.{0}");

    // Output head: AdaLayerNorm(chunk_dim=1) -- linear produces (shift, scale)
    // in that order, then a LayerNorm with its own affine parameters.
    m.add_rule("norm_out.linear.{S}", "cogvideo.norm_out.linear.{0}");
    m.add_rule("norm_out.norm.{S}", "cogvideo.norm_out.norm.{0}");

    // Output projection (nn.Linear -> unpatch)
    m.add_rule("proj_out.{S}", "cogvideo.unpatch.{0}");

    // CogVideoX-1.5 I2V only: OFS (offset) embedding. Absent from 2b and 5b.
    m.add_rule("ofs_embedding.linear_1.{S}", "cogvideo.ofs_embed.linear_1.{0}");
    m.add_rule("ofs_embedding.linear_2.{S}", "cogvideo.ofs_embed.linear_2.{0}");

    // Identity passthrough for already-converted cogvideo.* naming
    m.add_rule("cogvideo.{S}", "cogvideo.{0}");

    return m;
}

// ---- OpenSora STDiT mapper ----
// OpenSora STDiT2/STDiT3 (hpcai-tech/OpenSora-STDiT-v2-stage3, v3)
// HF naming: blocks.{D}.attn.qkv.{S}, blocks.{D}.cross_attn.{S}, etc.
TensorMapper build_dit_opensora_mapper() {
    TensorMapper m;
    // Patch embedder
    m.add_rule("x_embedder.proj.weight", "diffusion.dit.x_embedder.proj.weight");
    m.add_rule("x_embedder.proj.bias",   "diffusion.dit.x_embedder.proj.bias");
    // Timestep embedder
    m.add_rule("t_embedder.mlp.{D}.{S}", "diffusion.dit.t_embedder.mlp.{0}.{1}");
    // Timestep spatial/temporal blocks
    m.add_rule("t_block.{D}.{S}", "diffusion.dit.t_block.{0}.{1}");
    m.add_rule("t_block_temp.{D}.{S}", "diffusion.dit.t_block_temp.{0}.{1}");
    // Caption/text embedder
    m.add_rule("y_embedder.y_proj.fc1.{S}", "diffusion.dit.y_embedder.y_proj.fc1.{0}");
    m.add_rule("y_embedder.y_proj.fc2.{S}", "diffusion.dit.y_embedder.y_proj.fc2.{0}");
    // Position embedding
    m.add_rule("pos_embed.{S}", "diffusion.dit.pos_embed.{0}");
    // Size/AR/frame/fps embedders
    m.add_rule("csize_embedder.{S}", "diffusion.dit.csize_embedder.{0}");
    m.add_rule("ar_embedder.{S}", "diffusion.dit.ar_embedder.{0}");
    m.add_rule("fl_embedder.{S}", "diffusion.dit.fl_embedder.{0}");
    m.add_rule("fps_embedder.{S}", "diffusion.dit.fps_embedder.{0}");
    // Blocks: spatial self-attention
    m.add_rule("blocks.{D}.scale_shift_table", "diffusion.dit.blocks.{0}.scale_shift_table");
    m.add_rule("blocks.{D}.attn.qkv.{S}", "diffusion.dit.blocks.{0}.attn.qkv.{1}");
    m.add_rule("blocks.{D}.attn.proj.{S}", "diffusion.dit.blocks.{0}.attn.proj.{1}");
    m.add_rule("blocks.{D}.attn.q_norm.{S}", "diffusion.dit.blocks.{0}.attn.q_norm.{1}");
    m.add_rule("blocks.{D}.attn.k_norm.{S}", "diffusion.dit.blocks.{0}.attn.k_norm.{1}");
    // Blocks: temporal self-attention
    m.add_rule("blocks.{D}.attn_temp.qkv.{S}", "diffusion.dit.blocks.{0}.attn_temp.qkv.{1}");
    m.add_rule("blocks.{D}.attn_temp.proj.{S}", "diffusion.dit.blocks.{0}.attn_temp.proj.{1}");
    m.add_rule("blocks.{D}.attn_temp.q_norm.{S}", "diffusion.dit.blocks.{0}.attn_temp.q_norm.{1}");
    m.add_rule("blocks.{D}.attn_temp.k_norm.{S}", "diffusion.dit.blocks.{0}.attn_temp.k_norm.{1}");
    // Blocks: cross-attention
    m.add_rule("blocks.{D}.cross_attn.q_linear.{S}", "diffusion.dit.blocks.{0}.cross_attn.q_linear.{1}");
    m.add_rule("blocks.{D}.cross_attn.kv_linear.{S}", "diffusion.dit.blocks.{0}.cross_attn.kv_linear.{1}");
    m.add_rule("blocks.{D}.cross_attn.proj.{S}", "diffusion.dit.blocks.{0}.cross_attn.proj.{1}");
    // Blocks: MLP
    m.add_rule("blocks.{D}.mlp.fc1.{S}", "diffusion.dit.blocks.{0}.mlp.fc1.{1}");
    m.add_rule("blocks.{D}.mlp.fc2.{S}", "diffusion.dit.blocks.{0}.mlp.fc2.{1}");
    // Blocks: norms
    m.add_rule("blocks.{D}.norm1.{S}", "diffusion.dit.blocks.{0}.norm1.{1}");
    m.add_rule("blocks.{D}.norm2.{S}", "diffusion.dit.blocks.{0}.norm2.{1}");
    m.add_rule("blocks.{D}.norm_temp.{S}", "diffusion.dit.blocks.{0}.norm_temp.{1}");
    // Final layer
    m.add_rule("final_layer.linear.{S}", "diffusion.dit.final_layer.linear.{0}");
    m.add_rule("final_layer.scale_shift_table", "diffusion.dit.final_layer.scale_shift_table");
    m.add_rule("final_layer.norm.{S}", "diffusion.dit.final_layer.norm.{0}");
    return m;
}

// ---- Latte DiT mapper ----
// Latte (LatteTransformer3DModel from diffusers)
// Very similar to PixArt with additional temporal_transformer_blocks
TensorMapper build_dit_latte_mapper() {
    TensorMapper m;
    // Spatial transformer blocks
    m.add_rule("transformer_blocks.{D}.norm1.emb.timestep_embedder.linear_1.{S}",
               "diffusion.dit.blocks.{0}.norm1.emb.timestep_embedder.linear_1.{1}");
    m.add_rule("transformer_blocks.{D}.norm1.emb.timestep_embedder.linear_2.{S}",
               "diffusion.dit.blocks.{0}.norm1.emb.timestep_embedder.linear_2.{1}");
    m.add_rule("transformer_blocks.{D}.norm1.linear.{S}",
               "diffusion.dit.blocks.{0}.norm1.linear.{1}");
    // Spatial: per-block scale_shift_table (diffusers format)
    m.add_rule("transformer_blocks.{D}.scale_shift_table", "diffusion.dit.blocks.{0}.scale_shift_table");
    m.add_rule("transformer_blocks.{D}.attn1.to_q.{S}", "diffusion.dit.blocks.{0}.attn1.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_k.{S}", "diffusion.dit.blocks.{0}.attn1.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_v.{S}", "diffusion.dit.blocks.{0}.attn1.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn1.to_out.0.{S}", "diffusion.dit.blocks.{0}.attn1.to_out.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_q.{S}", "diffusion.dit.blocks.{0}.attn2.to_q.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_k.{S}", "diffusion.dit.blocks.{0}.attn2.to_k.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_v.{S}", "diffusion.dit.blocks.{0}.attn2.to_v.{1}");
    m.add_rule("transformer_blocks.{D}.attn2.to_out.0.{S}", "diffusion.dit.blocks.{0}.attn2.to_out.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.0.proj.{S}", "diffusion.dit.blocks.{0}.ff.net.0.proj.{1}");
    m.add_rule("transformer_blocks.{D}.ff.net.2.{S}", "diffusion.dit.blocks.{0}.ff.net.2.{1}");
    // Temporal transformer blocks
    // Temporal: per-block scale_shift_table (diffusers format)
    m.add_rule("temporal_transformer_blocks.{D}.scale_shift_table", "diffusion.dit.temporal_blocks.{0}.scale_shift_table");
    m.add_rule("temporal_transformer_blocks.{D}.norm1.emb.timestep_embedder.linear_1.{S}",
               "diffusion.dit.temporal_blocks.{0}.norm1.emb.timestep_embedder.linear_1.{1}");
    m.add_rule("temporal_transformer_blocks.{D}.norm1.emb.timestep_embedder.linear_2.{S}",
               "diffusion.dit.temporal_blocks.{0}.norm1.emb.timestep_embedder.linear_2.{1}");
    m.add_rule("temporal_transformer_blocks.{D}.norm1.linear.{S}",
               "diffusion.dit.temporal_blocks.{0}.norm1.linear.{1}");
    m.add_rule("temporal_transformer_blocks.{D}.attn1.to_q.{S}", "diffusion.dit.temporal_blocks.{0}.attn1.to_q.{1}");
    m.add_rule("temporal_transformer_blocks.{D}.attn1.to_k.{S}", "diffusion.dit.temporal_blocks.{0}.attn1.to_k.{1}");
    m.add_rule("temporal_transformer_blocks.{D}.attn1.to_v.{S}", "diffusion.dit.temporal_blocks.{0}.attn1.to_v.{1}");
    m.add_rule("temporal_transformer_blocks.{D}.attn1.to_out.0.{S}", "diffusion.dit.temporal_blocks.{0}.attn1.to_out.{1}");
    m.add_rule("temporal_transformer_blocks.{D}.ff.net.0.proj.{S}", "diffusion.dit.temporal_blocks.{0}.ff.net.0.proj.{1}");
    m.add_rule("temporal_transformer_blocks.{D}.ff.net.2.{S}", "diffusion.dit.temporal_blocks.{0}.ff.net.2.{1}");
    // Global modules
    m.add_rule("proj_out.{S}", "diffusion.dit.proj_out.{0}");
    m.add_rule("adaln_single.emb.timestep_embedder.linear_1.{S}", "diffusion.dit.adaln_single.emb.timestep_embedder.linear_1.{0}");
    m.add_rule("adaln_single.emb.timestep_embedder.linear_2.{S}", "diffusion.dit.adaln_single.emb.timestep_embedder.linear_2.{0}");
    m.add_rule("adaln_single.linear.{S}", "diffusion.dit.adaln_single.linear.{0}");
    m.add_rule("caption_projection.linear_1.{S}", "diffusion.dit.caption_projection.linear_1.{0}");
    m.add_rule("caption_projection.linear_2.{S}", "diffusion.dit.caption_projection.linear_2.{0}");
    m.add_rule("scale_shift_table", "diffusion.dit.scale_shift_table");
    m.add_rule("temp_pos_embed", "diffusion.dit.temp_pos_embed");
    m.add_rule("pos_embed", "diffusion.dit.pos_embed");
    return m;
}
