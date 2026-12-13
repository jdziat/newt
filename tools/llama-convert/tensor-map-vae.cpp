#include "tensor-map.h"

// VAE encoder tensor name mappings (common across SD1.5/SDXL/FLUX/SD3).
TensorMapper build_vae_encoder_mapper() {
    TensorMapper m;

    // Input convolution
    m.add_rule("encoder.conv_in.{S}", "diffusion.vae.encoder.conv_in.{0}");

    // Down blocks
    m.add_rule("encoder.down.{D}.block.{D}.norm1.{S}", "diffusion.vae.encoder.down.{0}.block.{1}.norm1.{2}");
    m.add_rule("encoder.down.{D}.block.{D}.conv1.{S}", "diffusion.vae.encoder.down.{0}.block.{1}.conv1.{2}");
    m.add_rule("encoder.down.{D}.block.{D}.norm2.{S}", "diffusion.vae.encoder.down.{0}.block.{1}.norm2.{2}");
    m.add_rule("encoder.down.{D}.block.{D}.conv2.{S}", "diffusion.vae.encoder.down.{0}.block.{1}.conv2.{2}");
    m.add_rule("encoder.down.{D}.block.{D}.nin_shortcut.{S}", "diffusion.vae.encoder.down.{0}.block.{1}.skip.{2}");
    m.add_rule("encoder.down.{D}.downsample.conv.{S}", "diffusion.vae.encoder.down.{0}.downsample.{1}");

    // Mid block
    m.add_rule("encoder.mid.block_1.norm1.{S}", "diffusion.vae.encoder.mid.block1.norm1.{0}");
    m.add_rule("encoder.mid.block_1.conv1.{S}", "diffusion.vae.encoder.mid.block1.conv1.{0}");
    m.add_rule("encoder.mid.block_1.norm2.{S}", "diffusion.vae.encoder.mid.block1.norm2.{0}");
    m.add_rule("encoder.mid.block_1.conv2.{S}", "diffusion.vae.encoder.mid.block1.conv2.{0}");
    m.add_rule("encoder.mid.attn_1.norm.{S}",     "diffusion.vae.encoder.mid.attn.norm.{0}");
    m.add_rule("encoder.mid.attn_1.q.{S}",        "diffusion.vae.encoder.mid.attn.q.{0}");
    m.add_rule("encoder.mid.attn_1.k.{S}",        "diffusion.vae.encoder.mid.attn.k.{0}");
    m.add_rule("encoder.mid.attn_1.v.{S}",        "diffusion.vae.encoder.mid.attn.v.{0}");
    m.add_rule("encoder.mid.attn_1.proj_out.{S}",  "diffusion.vae.encoder.mid.attn.proj_out.{0}");
    m.add_rule("encoder.mid.block_2.norm1.{S}", "diffusion.vae.encoder.mid.block2.norm1.{0}");
    m.add_rule("encoder.mid.block_2.conv1.{S}", "diffusion.vae.encoder.mid.block2.conv1.{0}");
    m.add_rule("encoder.mid.block_2.norm2.{S}", "diffusion.vae.encoder.mid.block2.norm2.{0}");
    m.add_rule("encoder.mid.block_2.conv2.{S}", "diffusion.vae.encoder.mid.block2.conv2.{0}");

    // Output
    m.add_rule("encoder.norm_out.{S}", "diffusion.vae.encoder.norm_out.{0}");
    m.add_rule("encoder.conv_out.{S}", "diffusion.vae.encoder.conv_out.{0}");

    // Quant conv
    m.add_rule("quant_conv.{S}", "diffusion.vae.quant_conv.{0}");

    return m;
}

// VAE decoder tensor name mappings.
TensorMapper build_vae_decoder_mapper() {
    TensorMapper m;

    // Post-quant convolution
    m.add_rule("post_quant_conv.{S}", "diffusion.vae.post_quant_conv.{0}");

    // Input convolution
    m.add_rule("decoder.conv_in.{S}", "diffusion.vae.decoder.conv_in.{0}");

    // Mid block
    m.add_rule("decoder.mid.block_1.norm1.{S}", "diffusion.vae.decoder.mid.block1.norm1.{0}");
    m.add_rule("decoder.mid.block_1.conv1.{S}", "diffusion.vae.decoder.mid.block1.conv1.{0}");
    m.add_rule("decoder.mid.block_1.norm2.{S}", "diffusion.vae.decoder.mid.block1.norm2.{0}");
    m.add_rule("decoder.mid.block_1.conv2.{S}", "diffusion.vae.decoder.mid.block1.conv2.{0}");
    m.add_rule("decoder.mid.attn_1.norm.{S}",     "diffusion.vae.decoder.mid.attn.norm.{0}");
    m.add_rule("decoder.mid.attn_1.q.{S}",        "diffusion.vae.decoder.mid.attn.q.{0}");
    m.add_rule("decoder.mid.attn_1.k.{S}",        "diffusion.vae.decoder.mid.attn.k.{0}");
    m.add_rule("decoder.mid.attn_1.v.{S}",        "diffusion.vae.decoder.mid.attn.v.{0}");
    m.add_rule("decoder.mid.attn_1.proj_out.{S}",  "diffusion.vae.decoder.mid.attn.proj_out.{0}");
    m.add_rule("decoder.mid.block_2.norm1.{S}", "diffusion.vae.decoder.mid.block2.norm1.{0}");
    m.add_rule("decoder.mid.block_2.conv1.{S}", "diffusion.vae.decoder.mid.block2.conv1.{0}");
    m.add_rule("decoder.mid.block_2.norm2.{S}", "diffusion.vae.decoder.mid.block2.norm2.{0}");
    m.add_rule("decoder.mid.block_2.conv2.{S}", "diffusion.vae.decoder.mid.block2.conv2.{0}");

    // Up blocks
    m.add_rule("decoder.up.{D}.block.{D}.norm1.{S}", "diffusion.vae.decoder.up.{0}.block.{1}.norm1.{2}");
    m.add_rule("decoder.up.{D}.block.{D}.conv1.{S}", "diffusion.vae.decoder.up.{0}.block.{1}.conv1.{2}");
    m.add_rule("decoder.up.{D}.block.{D}.norm2.{S}", "diffusion.vae.decoder.up.{0}.block.{1}.norm2.{2}");
    m.add_rule("decoder.up.{D}.block.{D}.conv2.{S}", "diffusion.vae.decoder.up.{0}.block.{1}.conv2.{2}");
    m.add_rule("decoder.up.{D}.block.{D}.nin_shortcut.{S}", "diffusion.vae.decoder.up.{0}.block.{1}.skip.{2}");
    m.add_rule("decoder.up.{D}.upsample.conv.{S}", "diffusion.vae.decoder.up.{0}.upsample.{1}");

    // Output
    m.add_rule("decoder.norm_out.{S}", "diffusion.vae.decoder.norm_out.{0}");
    m.add_rule("decoder.conv_out.{S}", "diffusion.vae.decoder.conv_out.{0}");

    return m;
}

// DC-AE (Deep Compression Autoencoder) for Sana.
TensorMapper build_vae_dcae_mapper() {
    TensorMapper m;
    // DC-AE uses different naming — pass through with diffusion.vae prefix
    m.add_rule("encoder.{S}",    "diffusion.vae.encoder.{0}");
    m.add_rule("decoder.{S}",    "diffusion.vae.decoder.{0}");
    return m;
}
