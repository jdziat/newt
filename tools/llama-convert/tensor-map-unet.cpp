#include "tensor-map.h"

#include <string>

// SD1.5/SDXL U-Net tensor name mappings (CompVis/original checkpoint format).
TensorMapper build_unet_sd15_mapper() {
    TensorMapper m;

    // Time embedding
    m.add_rule("time_embed.0.{S}", "diffusion.unet.time_embed.linear1.{0}");
    m.add_rule("time_embed.2.{S}", "diffusion.unet.time_embed.linear2.{0}");

    // SDXL label embedding
    m.add_rule("label_emb.0.0.{S}", "diffusion.unet.label_embed.linear1.{0}");
    m.add_rule("label_emb.0.2.{S}", "diffusion.unet.label_embed.linear2.{0}");

    // Input blocks: conv_in
    m.add_rule("input_blocks.0.0.{S}", "diffusion.unet.conv_in.{0}");

    // Input blocks: resnets
    m.add_rule("input_blocks.{D}.0.in_layers.0.{S}",  "diffusion.unet.down.{0}.resblock.0.norm1.{1}");
    m.add_rule("input_blocks.{D}.0.in_layers.2.{S}",  "diffusion.unet.down.{0}.resblock.0.conv1.{1}");
    m.add_rule("input_blocks.{D}.0.emb_layers.1.{S}", "diffusion.unet.down.{0}.resblock.0.time_emb.{1}");
    m.add_rule("input_blocks.{D}.0.out_layers.0.{S}", "diffusion.unet.down.{0}.resblock.0.norm2.{1}");
    m.add_rule("input_blocks.{D}.0.out_layers.3.{S}", "diffusion.unet.down.{0}.resblock.0.conv2.{1}");
    m.add_rule("input_blocks.{D}.0.skip_connection.{S}", "diffusion.unet.down.{0}.resblock.0.skip.{1}");

    // Input blocks: spatial transformers
    m.add_rule("input_blocks.{D}.1.norm.{S}",    "diffusion.unet.down.{0}.attn.norm.{1}");
    m.add_rule("input_blocks.{D}.1.proj_in.{S}",  "diffusion.unet.down.{0}.attn.proj_in.{1}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.attn1.to_q.{S}",     "diffusion.unet.down.{0}.attn.block.{1}.self_attn.q.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.attn1.to_k.{S}",     "diffusion.unet.down.{0}.attn.block.{1}.self_attn.k.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.attn1.to_v.{S}",     "diffusion.unet.down.{0}.attn.block.{1}.self_attn.v.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.attn1.to_out.0.{S}", "diffusion.unet.down.{0}.attn.block.{1}.self_attn.out.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.attn2.to_q.{S}",     "diffusion.unet.down.{0}.attn.block.{1}.cross_attn.q.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.attn2.to_k.{S}",     "diffusion.unet.down.{0}.attn.block.{1}.cross_attn.k.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.attn2.to_v.{S}",     "diffusion.unet.down.{0}.attn.block.{1}.cross_attn.v.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.attn2.to_out.0.{S}", "diffusion.unet.down.{0}.attn.block.{1}.cross_attn.out.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.ff.net.0.proj.{S}",  "diffusion.unet.down.{0}.attn.block.{1}.ff.geglu.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.ff.net.2.{S}",       "diffusion.unet.down.{0}.attn.block.{1}.ff.linear.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.norm1.{S}", "diffusion.unet.down.{0}.attn.block.{1}.norm1.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.norm2.{S}", "diffusion.unet.down.{0}.attn.block.{1}.norm2.{2}");
    m.add_rule("input_blocks.{D}.1.transformer_blocks.{D}.norm3.{S}", "diffusion.unet.down.{0}.attn.block.{1}.norm3.{2}");
    m.add_rule("input_blocks.{D}.1.proj_out.{S}", "diffusion.unet.down.{0}.attn.proj_out.{1}");

    // Input blocks: downsample
    m.add_rule("input_blocks.{D}.0.op.{S}", "diffusion.unet.down.{0}.downsample.{1}");

    // Middle block
    m.add_rule("middle_block.0.in_layers.0.{S}",  "diffusion.unet.mid.resblock1.norm1.{0}");
    m.add_rule("middle_block.0.in_layers.2.{S}",  "diffusion.unet.mid.resblock1.conv1.{0}");
    m.add_rule("middle_block.0.emb_layers.1.{S}", "diffusion.unet.mid.resblock1.time_emb.{0}");
    m.add_rule("middle_block.0.out_layers.0.{S}", "diffusion.unet.mid.resblock1.norm2.{0}");
    m.add_rule("middle_block.0.out_layers.3.{S}", "diffusion.unet.mid.resblock1.conv2.{0}");

    m.add_rule("middle_block.1.norm.{S}",    "diffusion.unet.mid.attn.norm.{0}");
    m.add_rule("middle_block.1.proj_in.{S}",  "diffusion.unet.mid.attn.proj_in.{0}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.attn1.to_q.{S}", "diffusion.unet.mid.attn.block.{0}.self_attn.q.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.attn1.to_k.{S}", "diffusion.unet.mid.attn.block.{0}.self_attn.k.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.attn1.to_v.{S}", "diffusion.unet.mid.attn.block.{0}.self_attn.v.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.attn1.to_out.0.{S}", "diffusion.unet.mid.attn.block.{0}.self_attn.out.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.attn2.to_q.{S}", "diffusion.unet.mid.attn.block.{0}.cross_attn.q.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.attn2.to_k.{S}", "diffusion.unet.mid.attn.block.{0}.cross_attn.k.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.attn2.to_v.{S}", "diffusion.unet.mid.attn.block.{0}.cross_attn.v.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.attn2.to_out.0.{S}", "diffusion.unet.mid.attn.block.{0}.cross_attn.out.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.ff.net.0.proj.{S}", "diffusion.unet.mid.attn.block.{0}.ff.geglu.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.ff.net.2.{S}", "diffusion.unet.mid.attn.block.{0}.ff.linear.{1}");
    m.add_rule("middle_block.1.transformer_blocks.{D}.{S}", "diffusion.unet.mid.attn.block.{0}.{1}");
    m.add_rule("middle_block.1.proj_out.{S}", "diffusion.unet.mid.attn.proj_out.{0}");

    m.add_rule("middle_block.2.in_layers.0.{S}",  "diffusion.unet.mid.resblock2.norm1.{0}");
    m.add_rule("middle_block.2.in_layers.2.{S}",  "diffusion.unet.mid.resblock2.conv1.{0}");
    m.add_rule("middle_block.2.emb_layers.1.{S}", "diffusion.unet.mid.resblock2.time_emb.{0}");
    m.add_rule("middle_block.2.out_layers.0.{S}", "diffusion.unet.mid.resblock2.norm2.{0}");
    m.add_rule("middle_block.2.out_layers.3.{S}", "diffusion.unet.mid.resblock2.conv2.{0}");

    // Output blocks
    m.add_rule("output_blocks.{D}.0.in_layers.0.{S}",  "diffusion.unet.up.{0}.resblock.0.norm1.{1}");
    m.add_rule("output_blocks.{D}.0.in_layers.2.{S}",  "diffusion.unet.up.{0}.resblock.0.conv1.{1}");
    m.add_rule("output_blocks.{D}.0.emb_layers.1.{S}", "diffusion.unet.up.{0}.resblock.0.time_emb.{1}");
    m.add_rule("output_blocks.{D}.0.out_layers.0.{S}", "diffusion.unet.up.{0}.resblock.0.norm2.{1}");
    m.add_rule("output_blocks.{D}.0.out_layers.3.{S}", "diffusion.unet.up.{0}.resblock.0.conv2.{1}");
    m.add_rule("output_blocks.{D}.0.skip_connection.{S}", "diffusion.unet.up.{0}.resblock.0.skip.{1}");

    m.add_rule("output_blocks.{D}.1.norm.{S}",    "diffusion.unet.up.{0}.attn.norm.{1}");
    m.add_rule("output_blocks.{D}.1.proj_in.{S}",  "diffusion.unet.up.{0}.attn.proj_in.{1}");
    m.add_rule("output_blocks.{D}.1.transformer_blocks.{D}.{S}", "diffusion.unet.up.{0}.attn.block.{1}.{2}");
    m.add_rule("output_blocks.{D}.1.proj_out.{S}", "diffusion.unet.up.{0}.attn.proj_out.{1}");

    // Upsample (at .2.conv or .1.conv depending on whether attention is present)
    m.add_rule("output_blocks.{D}.2.conv.{S}", "diffusion.unet.up.{0}.upsample.{1}");
    m.add_rule("output_blocks.{D}.1.conv.{S}", "diffusion.unet.up.{0}.upsample.{1}");

    // Output
    m.add_rule("out.0.{S}", "diffusion.unet.norm_out.{0}");
    m.add_rule("out.2.{S}", "diffusion.unet.conv_out.{0}");

    return m;
}

// Kolors U-Net (HuggingFace diffusers naming convention).
// Kolors uses SDXL architecture but ships in diffusers format.
TensorMapper build_unet_kolors_mapper() {
    TensorMapper m;

    // Time embedding
    m.add_rule("time_embedding.linear_1.{S}", "diffusion.unet.time_embed.linear1.{0}");
    m.add_rule("time_embedding.linear_2.{S}", "diffusion.unet.time_embed.linear2.{0}");

    // Add embedding (SDXL label embed)
    m.add_rule("add_embedding.linear_1.{S}", "diffusion.unet.label_embed.linear1.{0}");
    m.add_rule("add_embedding.linear_2.{S}", "diffusion.unet.label_embed.linear2.{0}");

    // Encoder hidden projection (Kolors-specific: ChatGLM3 4096 -> 2048)
    m.add_rule("encoder_hid_proj.{S}", "diffusion.unet.encoder_hid_proj.{0}");

    // Conv in/out
    m.add_rule("conv_in.{S}",       "diffusion.unet.conv_in.{0}");
    m.add_rule("conv_norm_out.{S}",  "diffusion.unet.norm_out.{0}");
    m.add_rule("conv_out.{S}",      "diffusion.unet.conv_out.{0}");

    // Down blocks: programmatically generated flat indices.
    // Block layout: [conv_in=0] [b0r0=1, b0r1=2, b0ds=3] [b1r0=4, b1r1=5, b1ds=6]
    //               [b2r0=7, b2r1=8, b2ds=9] [b3r0=10, b3r1=11]
    const int num_res = 2;
    for (int b = 0; b < 4; b++) {
        for (int r = 0; r < num_res; r++) {
            int flat = 1 + b * 3 + r;
            std::string pfx = "down_blocks." + std::to_string(b) + ".resnets." + std::to_string(r);
            std::string dst = "diffusion.unet.down." + std::to_string(flat) + ".resblock.0";
            m.add_rule(pfx + ".norm1.{S}",         dst + ".norm1.{0}");
            m.add_rule(pfx + ".conv1.{S}",         dst + ".conv1.{0}");
            m.add_rule(pfx + ".time_emb_proj.{S}",  dst + ".time_emb.{0}");
            m.add_rule(pfx + ".norm2.{S}",         dst + ".norm2.{0}");
            m.add_rule(pfx + ".conv2.{S}",         dst + ".conv2.{0}");
            m.add_rule(pfx + ".conv_shortcut.{S}",  dst + ".skip.{0}");
        }

        // Attention at same flat indices
        for (int a = 0; a < num_res; a++) {
            int flat = 1 + b * 3 + a;
            std::string pfx = "down_blocks." + std::to_string(b) + ".attentions." + std::to_string(a);
            std::string dst = "diffusion.unet.down." + std::to_string(flat) + ".attn";
            m.add_rule(pfx + ".norm.{S}",    dst + ".norm.{0}");
            m.add_rule(pfx + ".proj_in.{S}",  dst + ".proj_in.{0}");
            m.add_rule(pfx + ".proj_out.{S}", dst + ".proj_out.{0}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn1.to_q.{S}",     dst + ".block.{0}.self_attn.q.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn1.to_k.{S}",     dst + ".block.{0}.self_attn.k.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn1.to_v.{S}",     dst + ".block.{0}.self_attn.v.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn1.to_out.0.{S}", dst + ".block.{0}.self_attn.out.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn2.to_q.{S}",     dst + ".block.{0}.cross_attn.q.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn2.to_k.{S}",     dst + ".block.{0}.cross_attn.k.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn2.to_v.{S}",     dst + ".block.{0}.cross_attn.v.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn2.to_out.0.{S}", dst + ".block.{0}.cross_attn.out.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.ff.net.0.proj.{S}",  dst + ".block.{0}.ff.geglu.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.ff.net.2.{S}",       dst + ".block.{0}.ff.linear.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.norm1.{S}", dst + ".block.{0}.norm1.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.norm2.{S}", dst + ".block.{0}.norm2.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.norm3.{S}", dst + ".block.{0}.norm3.{1}");
        }

        // Downsample (blocks 0-2 only)
        if (b < 3) {
            int ds_flat = 1 + b * 3 + 2;
            std::string pfx = "down_blocks." + std::to_string(b) + ".downsamplers.0.conv";
            m.add_rule(pfx + ".{S}", "diffusion.unet.down." + std::to_string(ds_flat) + ".downsample.{0}");
        }
    }

    // Mid block
    m.add_rule("mid_block.resnets.0.norm1.{S}",         "diffusion.unet.mid.resblock1.norm1.{0}");
    m.add_rule("mid_block.resnets.0.conv1.{S}",         "diffusion.unet.mid.resblock1.conv1.{0}");
    m.add_rule("mid_block.resnets.0.time_emb_proj.{S}",  "diffusion.unet.mid.resblock1.time_emb.{0}");
    m.add_rule("mid_block.resnets.0.norm2.{S}",         "diffusion.unet.mid.resblock1.norm2.{0}");
    m.add_rule("mid_block.resnets.0.conv2.{S}",         "diffusion.unet.mid.resblock1.conv2.{0}");
    m.add_rule("mid_block.attentions.0.norm.{S}",    "diffusion.unet.mid.attn.norm.{0}");
    m.add_rule("mid_block.attentions.0.proj_in.{S}",  "diffusion.unet.mid.attn.proj_in.{0}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn1.to_q.{S}", "diffusion.unet.mid.attn.block.{0}.self_attn.q.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn1.to_k.{S}", "diffusion.unet.mid.attn.block.{0}.self_attn.k.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn1.to_v.{S}", "diffusion.unet.mid.attn.block.{0}.self_attn.v.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn1.to_out.0.{S}", "diffusion.unet.mid.attn.block.{0}.self_attn.out.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn2.to_q.{S}", "diffusion.unet.mid.attn.block.{0}.cross_attn.q.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn2.to_k.{S}", "diffusion.unet.mid.attn.block.{0}.cross_attn.k.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn2.to_v.{S}", "diffusion.unet.mid.attn.block.{0}.cross_attn.v.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn2.to_out.0.{S}", "diffusion.unet.mid.attn.block.{0}.cross_attn.out.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.ff.net.0.proj.{S}", "diffusion.unet.mid.attn.block.{0}.ff.geglu.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.ff.net.2.{S}", "diffusion.unet.mid.attn.block.{0}.ff.linear.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.{S}", "diffusion.unet.mid.attn.block.{0}.{1}");
    m.add_rule("mid_block.attentions.0.proj_out.{S}", "diffusion.unet.mid.attn.proj_out.{0}");
    m.add_rule("mid_block.resnets.1.norm1.{S}",         "diffusion.unet.mid.resblock2.norm1.{0}");
    m.add_rule("mid_block.resnets.1.conv1.{S}",         "diffusion.unet.mid.resblock2.conv1.{0}");
    m.add_rule("mid_block.resnets.1.time_emb_proj.{S}",  "diffusion.unet.mid.resblock2.time_emb.{0}");
    m.add_rule("mid_block.resnets.1.norm2.{S}",         "diffusion.unet.mid.resblock2.norm2.{0}");
    m.add_rule("mid_block.resnets.1.conv2.{S}",         "diffusion.unet.mid.resblock2.conv2.{0}");

    // Up blocks: 3 resnets per block (num_res_blocks + 1)
    const int num_up_res = 3;
    for (int b = 0; b < 4; b++) {
        for (int r = 0; r < num_up_res; r++) {
            int flat = b * 3 + r;
            std::string pfx = "up_blocks." + std::to_string(b) + ".resnets." + std::to_string(r);
            std::string dst = "diffusion.unet.up." + std::to_string(flat) + ".resblock.0";
            m.add_rule(pfx + ".norm1.{S}",         dst + ".norm1.{0}");
            m.add_rule(pfx + ".conv1.{S}",         dst + ".conv1.{0}");
            m.add_rule(pfx + ".time_emb_proj.{S}",  dst + ".time_emb.{0}");
            m.add_rule(pfx + ".norm2.{S}",         dst + ".norm2.{0}");
            m.add_rule(pfx + ".conv2.{S}",         dst + ".conv2.{0}");
            m.add_rule(pfx + ".conv_shortcut.{S}",  dst + ".skip.{0}");
        }

        for (int a = 0; a < num_up_res; a++) {
            int flat = b * 3 + a;
            std::string pfx = "up_blocks." + std::to_string(b) + ".attentions." + std::to_string(a);
            std::string dst = "diffusion.unet.up." + std::to_string(flat) + ".attn";
            m.add_rule(pfx + ".norm.{S}",    dst + ".norm.{0}");
            m.add_rule(pfx + ".proj_in.{S}",  dst + ".proj_in.{0}");
            m.add_rule(pfx + ".proj_out.{S}", dst + ".proj_out.{0}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn1.to_q.{S}",     dst + ".block.{0}.self_attn.q.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn1.to_k.{S}",     dst + ".block.{0}.self_attn.k.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn1.to_v.{S}",     dst + ".block.{0}.self_attn.v.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn1.to_out.0.{S}", dst + ".block.{0}.self_attn.out.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn2.to_q.{S}",     dst + ".block.{0}.cross_attn.q.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn2.to_k.{S}",     dst + ".block.{0}.cross_attn.k.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn2.to_v.{S}",     dst + ".block.{0}.cross_attn.v.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.attn2.to_out.0.{S}", dst + ".block.{0}.cross_attn.out.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.ff.net.0.proj.{S}",  dst + ".block.{0}.ff.geglu.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.ff.net.2.{S}",       dst + ".block.{0}.ff.linear.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.norm1.{S}", dst + ".block.{0}.norm1.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.norm2.{S}", dst + ".block.{0}.norm2.{1}");
            m.add_rule(pfx + ".transformer_blocks.{D}.norm3.{S}", dst + ".block.{0}.norm3.{1}");
        }

        if (b < 3) {
            int us_flat = b * 3 + 2;
            std::string pfx = "up_blocks." + std::to_string(b) + ".upsamplers.0.conv";
            m.add_rule(pfx + ".{S}", "diffusion.unet.up." + std::to_string(us_flat) + ".upsample.{0}");
        }
    }

    return m;
}

// SVD 3D U-Net tensor name mappings (HuggingFace UNetSpatioTemporalConditionModel from diffusers).
// Maps diffusers safetensors names to GGUF format with "svd." prefix.
//
// Key structural differences:
//   HF SpatioTemporalResBlock has deeply nested spatial_res_block/temporal_res_block sub-blocks,
//   each containing norm1/conv1/norm2/conv2/time_emb_proj. The GGUF format flattens these into
//   a single resnet level with spatial_conv/temporal_conv/norm1/norm2 etc.
//
//   HF Transformer2DModel has transformer_blocks (spatial) and temporal_transformer_blocks,
//   which are flattened to spatial.{k} and temporal.{k} in GGUF.
TensorMapper build_svd_unet_mapper() {
    TensorMapper m;

    // Conv in
    m.add_rule("conv_in.{S}", "svd.conv_in.{0}");

    // Time embedding
    m.add_rule("time_embedding.linear_1.{S}", "svd.time_embed.linear_1.{0}");
    m.add_rule("time_embedding.linear_2.{S}", "svd.time_embed.linear_2.{0}");

    // Add embedding (motion_bucket_id, fps, noise_aug conditioning)
    m.add_rule("add_embedding.linear_1.{S}", "svd.add_embed.linear_1.{0}");
    m.add_rule("add_embedding.linear_2.{S}", "svd.add_embed.linear_2.{0}");

    // Output
    m.add_rule("conv_norm_out.{S}", "svd.norm_out.{0}");
    m.add_rule("conv_out.{S}",     "svd.conv_out.{0}");

    // --- Down blocks ---
    // Resnets: SpatioTemporalResBlock flattening
    //   HF: down_blocks.{i}.resnets.{j}.spatial_res_block.norm1/conv1/norm2/conv2/time_emb_proj/conv_shortcut
    //   HF: down_blocks.{i}.resnets.{j}.temporal_res_block.norm1/conv1/norm2/conv2
    //   HF: down_blocks.{i}.resnets.{j}.time_mixer.mix_factor
    //   GGUF: svd.down_blocks.{i}.resnets.{j}.norm1/spatial_conv/norm2/spatial_conv2/...
    //   GGUF: svd.down_blocks.{i}.resnets.{j}.temporal_norm1/temporal_conv/...
    m.add_rule("down_blocks.{D}.resnets.{D}.spatial_res_block.norm1.{S}",          "svd.down_blocks.{0}.resnets.{1}.norm1.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.spatial_res_block.conv1.{S}",          "svd.down_blocks.{0}.resnets.{1}.spatial_conv.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.spatial_res_block.norm2.{S}",          "svd.down_blocks.{0}.resnets.{1}.norm2.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.spatial_res_block.conv2.{S}",          "svd.down_blocks.{0}.resnets.{1}.spatial_conv2.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.spatial_res_block.time_emb_proj.{S}",  "svd.down_blocks.{0}.resnets.{1}.time_emb_proj.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.spatial_res_block.conv_shortcut.{S}",  "svd.down_blocks.{0}.resnets.{1}.conv_shortcut.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.temporal_res_block.norm1.{S}",         "svd.down_blocks.{0}.resnets.{1}.temporal_norm1.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.temporal_res_block.conv1.{S}",         "svd.down_blocks.{0}.resnets.{1}.temporal_conv.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.temporal_res_block.norm2.{S}",         "svd.down_blocks.{0}.resnets.{1}.temporal_norm2.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.temporal_res_block.conv2.{S}",         "svd.down_blocks.{0}.resnets.{1}.temporal_conv2.{2}");
    m.add_rule("down_blocks.{D}.resnets.{D}.time_mixer.{S}",                       "svd.down_blocks.{0}.resnets.{1}.time_mixer.{2}");

    // Attentions: Transformer2DModel with spatial + temporal transformer blocks
    //   HF: down_blocks.{i}.attentions.{j}.norm/proj_in/proj_out
    //   HF: down_blocks.{i}.attentions.{j}.transformer_blocks.{k}.*   (spatial)
    //   HF: down_blocks.{i}.attentions.{j}.temporal_transformer_blocks.{k}.*
    //   HF: down_blocks.{i}.attentions.{j}.time_pos_embed.linear_1/linear_2
    //   HF: down_blocks.{i}.attentions.{j}.time_mixer.mix_factor
    //   GGUF: svd.down_blocks.{i}.attentions.{j}.spatial.{k}.*
    //   GGUF: svd.down_blocks.{i}.attentions.{j}.temporal.{k}.*
    m.add_rule("down_blocks.{D}.attentions.{D}.norm.{S}",    "svd.down_blocks.{0}.attentions.{1}.norm.{2}");
    m.add_rule("down_blocks.{D}.attentions.{D}.proj_in.{S}", "svd.down_blocks.{0}.attentions.{1}.proj_in.{2}");
    m.add_rule("down_blocks.{D}.attentions.{D}.proj_out.{S}","svd.down_blocks.{0}.attentions.{1}.proj_out.{2}");

    // Spatial transformer blocks
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn1.to_q.{S}",     "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.self_attn.q.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn1.to_k.{S}",     "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.self_attn.k.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn1.to_v.{S}",     "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.self_attn.v.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn1.to_out.0.{S}", "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.self_attn.out.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn2.to_q.{S}",     "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.cross_attn.q.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn2.to_k.{S}",     "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.cross_attn.k.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn2.to_v.{S}",     "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.cross_attn.v.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn2.to_out.0.{S}", "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.cross_attn.out.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.ff.net.0.proj.{S}",  "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.ff.geglu.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.ff.net.2.{S}",       "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.ff.linear.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.norm1.{S}",           "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.norm1.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.norm2.{S}",           "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.norm2.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.transformer_blocks.{D}.norm3.{S}",           "svd.down_blocks.{0}.attentions.{1}.spatial.{2}.norm3.{3}");

    // Temporal transformer blocks
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn1.to_q.{S}",     "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.self_attn.q.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn1.to_k.{S}",     "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.self_attn.k.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn1.to_v.{S}",     "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.self_attn.v.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn1.to_out.0.{S}", "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.self_attn.out.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn2.to_q.{S}",     "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.cross_attn.q.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn2.to_k.{S}",     "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.cross_attn.k.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn2.to_v.{S}",     "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.cross_attn.v.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn2.to_out.0.{S}", "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.cross_attn.out.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.ff.net.0.proj.{S}",  "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.ff.geglu.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.ff.net.2.{S}",       "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.ff.linear.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.norm1.{S}",           "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.norm1.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.norm2.{S}",           "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.norm2.{3}");
    m.add_rule("down_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.norm3.{S}",           "svd.down_blocks.{0}.attentions.{1}.temporal.{2}.norm3.{3}");

    // Time positional embedding and time mixer for attention blocks
    m.add_rule("down_blocks.{D}.attentions.{D}.time_pos_embed.linear_1.{S}", "svd.down_blocks.{0}.attentions.{1}.time_pos_embed.linear_1.{2}");
    m.add_rule("down_blocks.{D}.attentions.{D}.time_pos_embed.linear_2.{S}", "svd.down_blocks.{0}.attentions.{1}.time_pos_embed.linear_2.{2}");
    m.add_rule("down_blocks.{D}.attentions.{D}.time_mixer.{S}",              "svd.down_blocks.{0}.attentions.{1}.time_mixer.{2}");

    // Downsample
    m.add_rule("down_blocks.{D}.downsamplers.0.conv.{S}", "svd.down_blocks.{0}.downsample.conv.{1}");

    // --- Mid block ---
    // Mid resnets: mid_block.resnets.0 -> resnet1, mid_block.resnets.1 -> resnet2
    m.add_rule("mid_block.resnets.0.spatial_res_block.norm1.{S}",          "svd.mid_block.resnet1.norm1.{0}");
    m.add_rule("mid_block.resnets.0.spatial_res_block.conv1.{S}",          "svd.mid_block.resnet1.spatial_conv.{0}");
    m.add_rule("mid_block.resnets.0.spatial_res_block.norm2.{S}",          "svd.mid_block.resnet1.norm2.{0}");
    m.add_rule("mid_block.resnets.0.spatial_res_block.conv2.{S}",          "svd.mid_block.resnet1.spatial_conv2.{0}");
    m.add_rule("mid_block.resnets.0.spatial_res_block.time_emb_proj.{S}",  "svd.mid_block.resnet1.time_emb_proj.{0}");
    m.add_rule("mid_block.resnets.0.spatial_res_block.conv_shortcut.{S}",  "svd.mid_block.resnet1.conv_shortcut.{0}");
    m.add_rule("mid_block.resnets.0.temporal_res_block.norm1.{S}",         "svd.mid_block.resnet1.temporal_norm1.{0}");
    m.add_rule("mid_block.resnets.0.temporal_res_block.conv1.{S}",         "svd.mid_block.resnet1.temporal_conv.{0}");
    m.add_rule("mid_block.resnets.0.temporal_res_block.norm2.{S}",         "svd.mid_block.resnet1.temporal_norm2.{0}");
    m.add_rule("mid_block.resnets.0.temporal_res_block.conv2.{S}",         "svd.mid_block.resnet1.temporal_conv2.{0}");
    m.add_rule("mid_block.resnets.0.time_mixer.{S}",                       "svd.mid_block.resnet1.time_mixer.{0}");

    m.add_rule("mid_block.resnets.1.spatial_res_block.norm1.{S}",          "svd.mid_block.resnet2.norm1.{0}");
    m.add_rule("mid_block.resnets.1.spatial_res_block.conv1.{S}",          "svd.mid_block.resnet2.spatial_conv.{0}");
    m.add_rule("mid_block.resnets.1.spatial_res_block.norm2.{S}",          "svd.mid_block.resnet2.norm2.{0}");
    m.add_rule("mid_block.resnets.1.spatial_res_block.conv2.{S}",          "svd.mid_block.resnet2.spatial_conv2.{0}");
    m.add_rule("mid_block.resnets.1.spatial_res_block.time_emb_proj.{S}",  "svd.mid_block.resnet2.time_emb_proj.{0}");
    m.add_rule("mid_block.resnets.1.spatial_res_block.conv_shortcut.{S}",  "svd.mid_block.resnet2.conv_shortcut.{0}");
    m.add_rule("mid_block.resnets.1.temporal_res_block.norm1.{S}",         "svd.mid_block.resnet2.temporal_norm1.{0}");
    m.add_rule("mid_block.resnets.1.temporal_res_block.conv1.{S}",         "svd.mid_block.resnet2.temporal_conv.{0}");
    m.add_rule("mid_block.resnets.1.temporal_res_block.norm2.{S}",         "svd.mid_block.resnet2.temporal_norm2.{0}");
    m.add_rule("mid_block.resnets.1.temporal_res_block.conv2.{S}",         "svd.mid_block.resnet2.temporal_conv2.{0}");
    m.add_rule("mid_block.resnets.1.time_mixer.{S}",                       "svd.mid_block.resnet2.time_mixer.{0}");

    // Mid attention: mid_block.attentions.0 -> attention
    m.add_rule("mid_block.attentions.0.norm.{S}",    "svd.mid_block.attention.norm.{0}");
    m.add_rule("mid_block.attentions.0.proj_in.{S}", "svd.mid_block.attention.proj_in.{0}");
    m.add_rule("mid_block.attentions.0.proj_out.{S}","svd.mid_block.attention.proj_out.{0}");

    // Mid spatial transformer blocks
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn1.to_q.{S}",     "svd.mid_block.attention.spatial.{0}.self_attn.q.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn1.to_k.{S}",     "svd.mid_block.attention.spatial.{0}.self_attn.k.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn1.to_v.{S}",     "svd.mid_block.attention.spatial.{0}.self_attn.v.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn1.to_out.0.{S}", "svd.mid_block.attention.spatial.{0}.self_attn.out.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn2.to_q.{S}",     "svd.mid_block.attention.spatial.{0}.cross_attn.q.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn2.to_k.{S}",     "svd.mid_block.attention.spatial.{0}.cross_attn.k.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn2.to_v.{S}",     "svd.mid_block.attention.spatial.{0}.cross_attn.v.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.attn2.to_out.0.{S}", "svd.mid_block.attention.spatial.{0}.cross_attn.out.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.ff.net.0.proj.{S}",  "svd.mid_block.attention.spatial.{0}.ff.geglu.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.ff.net.2.{S}",       "svd.mid_block.attention.spatial.{0}.ff.linear.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.norm1.{S}",           "svd.mid_block.attention.spatial.{0}.norm1.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.norm2.{S}",           "svd.mid_block.attention.spatial.{0}.norm2.{1}");
    m.add_rule("mid_block.attentions.0.transformer_blocks.{D}.norm3.{S}",           "svd.mid_block.attention.spatial.{0}.norm3.{1}");

    // Mid temporal transformer blocks
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.attn1.to_q.{S}",     "svd.mid_block.attention.temporal.{0}.self_attn.q.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.attn1.to_k.{S}",     "svd.mid_block.attention.temporal.{0}.self_attn.k.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.attn1.to_v.{S}",     "svd.mid_block.attention.temporal.{0}.self_attn.v.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.attn1.to_out.0.{S}", "svd.mid_block.attention.temporal.{0}.self_attn.out.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.attn2.to_q.{S}",     "svd.mid_block.attention.temporal.{0}.cross_attn.q.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.attn2.to_k.{S}",     "svd.mid_block.attention.temporal.{0}.cross_attn.k.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.attn2.to_v.{S}",     "svd.mid_block.attention.temporal.{0}.cross_attn.v.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.attn2.to_out.0.{S}", "svd.mid_block.attention.temporal.{0}.cross_attn.out.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.ff.net.0.proj.{S}",  "svd.mid_block.attention.temporal.{0}.ff.geglu.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.ff.net.2.{S}",       "svd.mid_block.attention.temporal.{0}.ff.linear.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.norm1.{S}",           "svd.mid_block.attention.temporal.{0}.norm1.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.norm2.{S}",           "svd.mid_block.attention.temporal.{0}.norm2.{1}");
    m.add_rule("mid_block.attentions.0.temporal_transformer_blocks.{D}.norm3.{S}",           "svd.mid_block.attention.temporal.{0}.norm3.{1}");

    // Mid time positional embedding and time mixer
    m.add_rule("mid_block.attentions.0.time_pos_embed.linear_1.{S}", "svd.mid_block.attention.time_pos_embed.linear_1.{0}");
    m.add_rule("mid_block.attentions.0.time_pos_embed.linear_2.{S}", "svd.mid_block.attention.time_pos_embed.linear_2.{0}");
    m.add_rule("mid_block.attentions.0.time_mixer.{S}",              "svd.mid_block.attention.time_mixer.{0}");

    // --- Up blocks ---
    // Resnets: same SpatioTemporalResBlock flattening as down blocks
    m.add_rule("up_blocks.{D}.resnets.{D}.spatial_res_block.norm1.{S}",          "svd.up_blocks.{0}.resnets.{1}.norm1.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.spatial_res_block.conv1.{S}",          "svd.up_blocks.{0}.resnets.{1}.spatial_conv.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.spatial_res_block.norm2.{S}",          "svd.up_blocks.{0}.resnets.{1}.norm2.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.spatial_res_block.conv2.{S}",          "svd.up_blocks.{0}.resnets.{1}.spatial_conv2.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.spatial_res_block.time_emb_proj.{S}",  "svd.up_blocks.{0}.resnets.{1}.time_emb_proj.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.spatial_res_block.conv_shortcut.{S}",  "svd.up_blocks.{0}.resnets.{1}.conv_shortcut.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.temporal_res_block.norm1.{S}",         "svd.up_blocks.{0}.resnets.{1}.temporal_norm1.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.temporal_res_block.conv1.{S}",         "svd.up_blocks.{0}.resnets.{1}.temporal_conv.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.temporal_res_block.norm2.{S}",         "svd.up_blocks.{0}.resnets.{1}.temporal_norm2.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.temporal_res_block.conv2.{S}",         "svd.up_blocks.{0}.resnets.{1}.temporal_conv2.{2}");
    m.add_rule("up_blocks.{D}.resnets.{D}.time_mixer.{S}",                       "svd.up_blocks.{0}.resnets.{1}.time_mixer.{2}");

    // Attentions: same structure as down blocks
    m.add_rule("up_blocks.{D}.attentions.{D}.norm.{S}",    "svd.up_blocks.{0}.attentions.{1}.norm.{2}");
    m.add_rule("up_blocks.{D}.attentions.{D}.proj_in.{S}", "svd.up_blocks.{0}.attentions.{1}.proj_in.{2}");
    m.add_rule("up_blocks.{D}.attentions.{D}.proj_out.{S}","svd.up_blocks.{0}.attentions.{1}.proj_out.{2}");

    // Up spatial transformer blocks
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn1.to_q.{S}",     "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.self_attn.q.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn1.to_k.{S}",     "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.self_attn.k.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn1.to_v.{S}",     "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.self_attn.v.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn1.to_out.0.{S}", "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.self_attn.out.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn2.to_q.{S}",     "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.cross_attn.q.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn2.to_k.{S}",     "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.cross_attn.k.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn2.to_v.{S}",     "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.cross_attn.v.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.attn2.to_out.0.{S}", "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.cross_attn.out.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.ff.net.0.proj.{S}",  "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.ff.geglu.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.ff.net.2.{S}",       "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.ff.linear.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.norm1.{S}",           "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.norm1.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.norm2.{S}",           "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.norm2.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.transformer_blocks.{D}.norm3.{S}",           "svd.up_blocks.{0}.attentions.{1}.spatial.{2}.norm3.{3}");

    // Up temporal transformer blocks
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn1.to_q.{S}",     "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.self_attn.q.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn1.to_k.{S}",     "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.self_attn.k.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn1.to_v.{S}",     "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.self_attn.v.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn1.to_out.0.{S}", "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.self_attn.out.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn2.to_q.{S}",     "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.cross_attn.q.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn2.to_k.{S}",     "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.cross_attn.k.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn2.to_v.{S}",     "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.cross_attn.v.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.attn2.to_out.0.{S}", "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.cross_attn.out.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.ff.net.0.proj.{S}",  "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.ff.geglu.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.ff.net.2.{S}",       "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.ff.linear.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.norm1.{S}",           "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.norm1.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.norm2.{S}",           "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.norm2.{3}");
    m.add_rule("up_blocks.{D}.attentions.{D}.temporal_transformer_blocks.{D}.norm3.{S}",           "svd.up_blocks.{0}.attentions.{1}.temporal.{2}.norm3.{3}");

    // Up time positional embedding and time mixer
    m.add_rule("up_blocks.{D}.attentions.{D}.time_pos_embed.linear_1.{S}", "svd.up_blocks.{0}.attentions.{1}.time_pos_embed.linear_1.{2}");
    m.add_rule("up_blocks.{D}.attentions.{D}.time_pos_embed.linear_2.{S}", "svd.up_blocks.{0}.attentions.{1}.time_pos_embed.linear_2.{2}");
    m.add_rule("up_blocks.{D}.attentions.{D}.time_mixer.{S}",              "svd.up_blocks.{0}.attentions.{1}.time_mixer.{2}");

    // Upsample
    m.add_rule("up_blocks.{D}.upsamplers.0.conv.{S}", "svd.up_blocks.{0}.upsample.conv.{1}");

    return m;
}

// ---- ModelScope 3D UNet mapper ----
// ModelScope T2V (ali-vilab/text-to-video-ms-1.7b)
// Same as SD1.5 UNet with additional temporal layers: temp_convs, temp_attentions, transformer_in
TensorMapper build_unet_modelscope_mapper() {
    TensorMapper m;
    // Same base structure as SD1.5 UNet
    m.add_rule("conv_in.{S}", "diffusion.unet.conv_in.{0}");
    m.add_rule("conv_out.{S}", "diffusion.unet.conv_out.{0}");
    m.add_rule("conv_norm_out.{S}", "diffusion.unet.conv_norm_out.{0}");
    m.add_rule("time_embedding.linear_1.{S}", "diffusion.unet.time_embedding.linear_1.{0}");
    m.add_rule("time_embedding.linear_2.{S}", "diffusion.unet.time_embedding.linear_2.{0}");
    // transformer_in (temporal transformer at input)
    m.add_rule("transformer_in.{S}", "diffusion.unet.transformer_in.{0}");
    // Down blocks with temporal layers
    m.add_rule("down_blocks.{D}.resnets.{D}.{S}", "diffusion.unet.down_blocks.{0}.resnets.{1}.{2}");
    m.add_rule("down_blocks.{D}.temp_convs.{D}.{S}", "diffusion.unet.down_blocks.{0}.temp_convs.{1}.{2}");
    m.add_rule("down_blocks.{D}.attentions.{D}.{S}", "diffusion.unet.down_blocks.{0}.attentions.{1}.{2}");
    m.add_rule("down_blocks.{D}.temp_attentions.{D}.{S}", "diffusion.unet.down_blocks.{0}.temp_attentions.{1}.{2}");
    m.add_rule("down_blocks.{D}.downsamplers.0.conv.{S}", "diffusion.unet.down_blocks.{0}.downsamplers.0.conv.{1}");
    // Mid block
    m.add_rule("mid_block.resnets.{D}.{S}", "diffusion.unet.mid_block.resnets.{0}.{1}");
    m.add_rule("mid_block.temp_convs.{D}.{S}", "diffusion.unet.mid_block.temp_convs.{0}.{1}");
    m.add_rule("mid_block.attentions.{D}.{S}", "diffusion.unet.mid_block.attentions.{0}.{1}");
    m.add_rule("mid_block.temp_attentions.{D}.{S}", "diffusion.unet.mid_block.temp_attentions.{0}.{1}");
    // Up blocks
    m.add_rule("up_blocks.{D}.resnets.{D}.{S}", "diffusion.unet.up_blocks.{0}.resnets.{1}.{2}");
    m.add_rule("up_blocks.{D}.temp_convs.{D}.{S}", "diffusion.unet.up_blocks.{0}.temp_convs.{1}.{2}");
    m.add_rule("up_blocks.{D}.attentions.{D}.{S}", "diffusion.unet.up_blocks.{0}.attentions.{1}.{2}");
    m.add_rule("up_blocks.{D}.temp_attentions.{D}.{S}", "diffusion.unet.up_blocks.{0}.temp_attentions.{1}.{2}");
    m.add_rule("up_blocks.{D}.upsamplers.0.conv.{S}", "diffusion.unet.up_blocks.{0}.upsamplers.0.conv.{1}");
    return m;
}

// ---- Stable Cascade Stage C (latent generator) mapper ----
// stabilityai/stable-cascade (Stage C = main denoiser)
// ResBlocks with depthwise conv + channelwise MLP + GRN
TensorMapper build_unet_cascade_c_mapper() {
    TensorMapper m;
    // Top-level
    m.add_rule("clip_mapper.{S}", "diffusion.unet.cascade_c.clip_mapper.{0}");
    m.add_rule("embedding.{D}.{S}", "diffusion.unet.cascade_c.embedding.{0}.{1}");
    // Down blocks
    m.add_rule("down_blocks.{D}.{D}.{S}", "diffusion.unet.cascade_c.down_blocks.{0}.{1}.{2}");
    // Up blocks
    m.add_rule("up_blocks.{D}.{D}.{S}", "diffusion.unet.cascade_c.up_blocks.{0}.{1}.{2}");
    // Down/Up samplers
    m.add_rule("down_downscalers.{D}.{S}", "diffusion.unet.cascade_c.down_downscalers.{0}.{1}");
    m.add_rule("up_upscalers.{D}.{S}", "diffusion.unet.cascade_c.up_upscalers.{0}.{1}");
    m.add_rule("down_repeat_mappers.{D}.{S}", "diffusion.unet.cascade_c.down_repeat_mappers.{0}.{1}");
    m.add_rule("up_repeat_mappers.{D}.{S}", "diffusion.unet.cascade_c.up_repeat_mappers.{0}.{1}");
    // Output
    m.add_rule("clf.{S}", "diffusion.unet.cascade_c.clf.{0}");
    return m;
}

// ---- Stable Cascade Stage B (latent decoder) mapper ----
TensorMapper build_unet_cascade_b_mapper() {
    TensorMapper m;
    m.add_rule("effnet_mapper.{D}.{S}", "diffusion.unet.cascade_b.effnet_mapper.{0}.{1}");
    m.add_rule("embedding.{D}.{S}", "diffusion.unet.cascade_b.embedding.{0}.{1}");
    m.add_rule("down_blocks.{D}.{D}.{S}", "diffusion.unet.cascade_b.down_blocks.{0}.{1}.{2}");
    m.add_rule("up_blocks.{D}.{D}.{S}", "diffusion.unet.cascade_b.up_blocks.{0}.{1}.{2}");
    m.add_rule("down_downscalers.{D}.{S}", "diffusion.unet.cascade_b.down_downscalers.{0}.{1}");
    m.add_rule("up_upscalers.{D}.{S}", "diffusion.unet.cascade_b.up_upscalers.{0}.{1}");
    m.add_rule("down_repeat_mappers.{D}.{S}", "diffusion.unet.cascade_b.down_repeat_mappers.{0}.{1}");
    m.add_rule("up_repeat_mappers.{D}.{S}", "diffusion.unet.cascade_b.up_repeat_mappers.{0}.{1}");
    m.add_rule("clf.{S}", "diffusion.unet.cascade_b.clf.{0}");
    return m;
}

// ---- DeepFloyd IF UNet mapper ----
// DeepFloyd/IF-I-XL-v1.0, IF-II-L-v1.0 (Imagen-style UNet)
// Same basic structure as SD UNet but pixel-space
TensorMapper build_unet_if_mapper() {
    TensorMapper m;
    m.add_rule("conv_in.{S}", "diffusion.unet.conv_in.{0}");
    m.add_rule("conv_out.{S}", "diffusion.unet.conv_out.{0}");
    m.add_rule("conv_norm_out.{S}", "diffusion.unet.conv_norm_out.{0}");
    m.add_rule("time_embedding.linear_1.{S}", "diffusion.unet.time_embedding.linear_1.{0}");
    m.add_rule("time_embedding.linear_2.{S}", "diffusion.unet.time_embedding.linear_2.{0}");
    m.add_rule("down_blocks.{D}.resnets.{D}.{S}", "diffusion.unet.down_blocks.{0}.resnets.{1}.{2}");
    m.add_rule("down_blocks.{D}.attentions.{D}.{S}", "diffusion.unet.down_blocks.{0}.attentions.{1}.{2}");
    m.add_rule("down_blocks.{D}.downsamplers.0.conv.{S}", "diffusion.unet.down_blocks.{0}.downsamplers.0.conv.{1}");
    m.add_rule("mid_block.resnets.{D}.{S}", "diffusion.unet.mid_block.resnets.{0}.{1}");
    m.add_rule("mid_block.attentions.{D}.{S}", "diffusion.unet.mid_block.attentions.{0}.{1}");
    m.add_rule("up_blocks.{D}.resnets.{D}.{S}", "diffusion.unet.up_blocks.{0}.resnets.{1}.{2}");
    m.add_rule("up_blocks.{D}.attentions.{D}.{S}", "diffusion.unet.up_blocks.{0}.attentions.{1}.{2}");
    m.add_rule("up_blocks.{D}.upsamplers.0.conv.{S}", "diffusion.unet.up_blocks.{0}.upsamplers.0.conv.{1}");
    return m;
}

// ---- Kandinsky 3 UNet mapper ----
// kandinsky-community/kandinsky-3 (Kandinsky3UNet)
TensorMapper build_unet_kandinsky3_mapper() {
    TensorMapper m;
    m.add_rule("conv_in.{S}", "diffusion.unet.conv_in.{0}");
    m.add_rule("conv_out.{S}", "diffusion.unet.conv_out.{0}");
    m.add_rule("conv_norm_out.{S}", "diffusion.unet.conv_norm_out.{0}");
    m.add_rule("conv_act_out.{S}", "diffusion.unet.conv_act_out.{0}");
    m.add_rule("time_proj.{S}", "diffusion.unet.time_proj.{0}");
    m.add_rule("time_embedding.{S}", "diffusion.unet.time_embedding.{0}");
    m.add_rule("add_time_condition.{S}", "diffusion.unet.add_time_condition.{0}");
    m.add_rule("encoder_hid_proj.{S}", "diffusion.unet.encoder_hid_proj.{0}");
    m.add_rule("down_blocks.{D}.resnets_in.{D}.{S}", "diffusion.unet.down_blocks.{0}.resnets_in.{1}.{2}");
    m.add_rule("down_blocks.{D}.resnets_out.{D}.{S}", "diffusion.unet.down_blocks.{0}.resnets_out.{1}.{2}");
    m.add_rule("down_blocks.{D}.attentions.{D}.{S}", "diffusion.unet.down_blocks.{0}.attentions.{1}.{2}");
    m.add_rule("up_blocks.{D}.resnets_in.{D}.{S}", "diffusion.unet.up_blocks.{0}.resnets_in.{1}.{2}");
    m.add_rule("up_blocks.{D}.resnets_out.{D}.{S}", "diffusion.unet.up_blocks.{0}.resnets_out.{1}.{2}");
    m.add_rule("up_blocks.{D}.attentions.{D}.{S}", "diffusion.unet.up_blocks.{0}.attentions.{1}.{2}");
    return m;
}

// ---- Stable Cascade Stage A (VQGAN) mapper ----
TensorMapper build_vae_cascade_a_mapper() {
    TensorMapper m;
    // Encoder
    m.add_rule("encoder.{S}", "diffusion.vae.cascade_a.encoder.{0}");
    // Decoder
    m.add_rule("decoder.{S}", "diffusion.vae.cascade_a.decoder.{0}");
    // VQ
    m.add_rule("vquantizer.{S}", "diffusion.vae.cascade_a.vquantizer.{0}");
    return m;
}

// ---- Kandinsky 3 MoVQ VAE mapper ----
TensorMapper build_vae_movq_mapper() {
    TensorMapper m;
    m.add_rule("encoder.{S}", "diffusion.vae.encoder.{0}");
    m.add_rule("decoder.{S}", "diffusion.vae.decoder.{0}");
    m.add_rule("quantize.{S}", "diffusion.vae.quantize.{0}");
    m.add_rule("quant_conv.{S}", "diffusion.vae.quant_conv.{0}");
    m.add_rule("post_quant_conv.{S}", "diffusion.vae.post_quant_conv.{0}");
    return m;
}
