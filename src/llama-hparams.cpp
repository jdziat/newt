#include "llama-hparams.h"

#include "ggml.h"

#include <algorithm>
#include <cassert>
#include <cstdlib>
#include <cstring>

void llama_hparams::set_swa_pattern(uint32_t n_pattern, bool dense_first) {
    if (dense_first) {
        for (uint32_t il = 0; il < n_layer(); ++il) {
            is_swa_impl[il] = n_pattern == 0 || (il % n_pattern != 0);
        }
    } else {
        for (uint32_t il = 0; il < n_layer(); ++il) {
            is_swa_impl[il] = n_pattern == 0 || (il % n_pattern < (n_pattern - 1));
        }
    }

    for (uint32_t il = n_layer(); il < n_layer_all; ++il) {
        is_swa_impl[il] = false;
    }
}

void llama_hparams::set_recr_pattern(uint32_t n_pattern, bool dense_first) {
    if (dense_first) {
        for (uint32_t il = 0; il < n_layer(); ++il) {
            is_recr_impl[il] = n_pattern == 0 || (il % n_pattern != 0);
        }
    } else {
        for (uint32_t il = 0; il < n_layer(); ++il) {
            is_recr_impl[il] = n_pattern == 0 || (il % n_pattern < (n_pattern - 1));
        }
    }

    for (uint32_t il = n_layer(); il < n_layer_all; ++il) {
        is_recr_impl[il] = false;
    }
}

bool llama_hparams::is_swa_any() const {
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        if (is_swa_impl[il]) {
            return true;
        }
    }

    return false;
}

uint32_t llama_hparams::n_head(uint32_t il) const {
    const uint32_t pil = physical_layer(il);
    if (pil < n_layer_all) {
        return n_head_arr[pil];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_head_kv(uint32_t il) const {
    const uint32_t pil = physical_layer(il);
    if (pil < n_layer_all) {
        return n_head_kv_arr[pil];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_ff(uint32_t il) const {
    if (il < n_layer_all) {
        return n_ff_arr[il];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_ff_exp(uint32_t il) const {
    if (il < n_layer_all) {
        return n_ff_exp_arr[il];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_expert_used(uint32_t il) const {
    if (il < n_layer_all) {
        return n_expert_used_arr[il];
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_expert_used_max() const {
    uint32_t val = 0;
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        val = std::max(val, n_expert_used(il));
    }

    return val;
}

uint32_t llama_hparams::n_gqa(uint32_t il) const {
    const uint32_t n_head    = this->n_head(il);
    const uint32_t n_head_kv = this->n_head_kv(il);

    if (n_head_kv == 0) {
        return 0;
    }

    return n_head/n_head_kv;
}

uint32_t llama_hparams::n_rot(uint32_t il) const {
    if (il < n_layer_all) {
        return is_swa(il) ? n_rot_swa : n_rot_full;
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_embd_inp() const {
    if (n_embd_inp_impl > 0) {
        return n_embd_inp_impl;
    }

    uint32_t n_embd_inp = n_embd;

    if (n_deepstack_layers > 0) {
        n_embd_inp += n_embd * n_deepstack_layers;
    }

    return n_embd_inp;
}

uint32_t llama_hparams::n_embd_inp_enc() const {
    return n_embd_inp_enc_impl > 0 ? n_embd_inp_enc_impl : n_embd_inp();
}

uint32_t llama_hparams::n_embd_out() const {
    return n_embd_out_impl > 0 ? n_embd_out_impl : n_embd;
}

uint32_t llama_hparams::n_embd_nextn() const {
    return n_embd_nextn_impl > 0 ? n_embd_nextn_impl : n_embd_out();
}

uint32_t llama_hparams::n_embd_head_k(uint32_t il) const {
    const uint32_t pil = physical_layer(il);
    if (pil < n_layer_all) {
        return (is_swa(pil) && n_embd_head_k_swa > 0) ? n_embd_head_k_swa : n_embd_head_k_full;
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_embd_head_v(uint32_t il) const {
    const uint32_t pil = physical_layer(il);
    if (pil < n_layer_all) {
        return (is_swa(pil) && n_embd_head_v_swa > 0) ? n_embd_head_v_swa : n_embd_head_v_full;
    }

    GGML_ABORT("fatal error");
}

uint32_t llama_hparams::n_embd_k_gqa(uint32_t il) const {
    // glm-dsa DSA layers cache the MLA latent ckv (not per-head keys): n_lora_kv floats per token
    if (il < n_layer_all && dsa_layer_arr[il]) {
        return n_lora_kv;
    }
    const uint32_t n_head_kv = this->n_head_kv(il);
    // qwen4exp QSA layers: the raw indexer key rides behind the attention keys of the same cell
    if (is_q4x_qsa(il)) {
        return n_embd_head_k(il) * n_head_kv + indexer_head_dim;
    }
    return n_embd_head_k(il) * n_head_kv;
}

static int g_glm_pool_cache = -1;
void glm_dsa_set_pool_cache(int mode) { g_glm_pool_cache = mode; }
bool glm_dsa_pool_cache_enabled() {
    if (g_glm_pool_cache >= 0) {
        return g_glm_pool_cache != 0;
    }
    const char * v = getenv("LLAMA_GLM_POOL_KEY_CACHE");
    return v == nullptr || v[0] == '\0' || strcmp(v, "0") != 0;
}

uint32_t llama_hparams::n_embd_v_gqa(uint32_t il) const {
    // glm-dsa DSA layers: the "V" cache holds the indexer's per-token pack [ik | gate | valid (| pk)] (see glm-dsa.cpp)
    if (il < n_layer_all && dsa_layer_arr[il]) {
        return (glm_dsa_pool_cache_enabled() ? 3 : 2) * indexer_head_dim + 1;
    }
    const uint32_t n_head_kv = this->n_head_kv(il);

    return n_embd_head_v(il) * n_head_kv;
}

bool llama_hparams::is_n_embd_k_gqa_variable() const {
    const uint32_t val = n_embd_k_gqa();
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        if (val != n_embd_k_gqa(il)) {
            return true;
        }
    }

    return false;
}

bool llama_hparams::is_n_embd_v_gqa_variable() const {
    const uint32_t val = n_embd_v_gqa();
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        if (val != n_embd_v_gqa(il)) {
            return true;
        }
    }

    return false;
}

uint32_t llama_hparams::n_embd_k_gqa_max() const {
    uint32_t val = n_embd_k_gqa();
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        val = std::max(val, n_embd_k_gqa(il));
    }

    return val;
}

uint32_t llama_hparams::n_embd_v_gqa_max() const {
    uint32_t val = n_embd_v_gqa();
    for (uint32_t il = 0; il < n_layer_all; ++il) {
        val = std::max(val, n_embd_v_gqa(il));
    }

    return val;
}

uint32_t llama_hparams::n_embd_r() const {
    if (inkling_d_rel != 0 && n_shortconv_l_cache > 1) {
        // Inkling-2-Loop: 4 short causal convolutions per effective cache layer
        // [K_sconv (n_embd_k_gqa), V_sconv (n_embd_v_gqa), post_attn_sconv (n_embd), post_mlp_sconv (n_embd)]
        return (n_shortconv_l_cache - 1) * (n_embd_k_gqa_max() + n_embd_v_gqa_max() + 2 * n_embd);
    }

    if (wkv_head_size != 0) {
        // for RWKV models
        return token_shift_count * n_embd;
    }

    if (n_sconv_channels != 0) {
        // for Inkling2 models, checked before LFM2 as they set n_shortconv_l_cache too
        return n_sconv_channels * (n_shortconv_l_cache - 1);
    }

    if (n_shortconv_l_cache != 0) {
        // for LFM2 models
        return n_embd * (n_shortconv_l_cache - 1);
    }

    if (zaya_cca_time0 != 0) {
        // ZAYA1.5 CCA causal conv history: conv_k = (cca_time0 - 1) + (cca_time1 - 1) tokens of [q; k]
        const uint32_t conv_k = (zaya_cca_time0 > 0 ? zaya_cca_time0 - 1 : 0) +
                                (zaya_cca_time1 > 0 ? zaya_cca_time1 - 1 : 0);
        const uint32_t conv_ch = n_head(0) * n_embd_head_k(0) + n_head_kv(0) * n_embd_head_k(0);
        return conv_k * conv_ch;
    }

    if (n_cca_qk != 0) {
        // for ZAYA1 CCA layers: depthwise + grouped conv, each with d_conv - 1 columns of history
        return 2 * (ssm_d_conv - 1) * n_cca_qk;
    }

    if (n_embd_head_kda != 0) {
        // for Kimi KDA layers
        // Conv state for Q, K, V: 3 * (d_conv - 1) * n_head * head_dim
        const uint32_t d_inner = tp_n_head_kda() * n_embd_head_kda;  // 32 * 128 = 4096 (this rank's heads under TP)
        return 3 * (ssm_d_conv > 0 ? ssm_d_conv - 1 : 3) * d_inner;
    }

    if (ssm_householder_count) {
        const uint32_t h = tp_q4x_gdn_k_heads();
        const uint32_t v_inner = ssm_n_group ? h * (ssm_d_inner / ssm_n_group) : ssm_d_inner;
        const uint32_t q = h * ssm_d_state;
        return (ssm_d_conv - 1) * (q + ssm_householder_count * (q + v_inner));
    }

    // TODO: maybe support other convolution strides than 1
    // NOTE: since the first column of the conv_state is shifted out each time, it's not actually needed
    // Corresponds to Mamba's conv_states size
    // qwen4exp: the PLE layer's dilated-conv history follows the GDN conv state in the same row when using Newt's q4x_ple_layer
    return (ssm_d_conv > 0 ? ssm_d_conv - 1 : 0) * (tp_q4x_gdn_d_inner() + 2*tp_q4x_gdn_k_heads()*ssm_d_state) + q4x_ple_conv_state();
}

uint32_t llama_hparams::n_embd_s() const {
    if (wkv_head_size != 0) {
        // corresponds to RWKV's wkv_states size
        return n_embd * wkv_head_size;
    }

    if (zaya_cca_time0 != 0) {
        // ZAYA1.5 CCA delayed value state: previous token's v_proj_delayed (half of n_embd_v_gqa)
        return (n_head_kv(0) * n_embd_head_v(0)) / 2;
    }

    if (n_cca_qk != 0) {
        // for ZAYA1 CCA layers: the delayed value of the previous token
        return n_embd_v_gqa() / 2;
    }

    if (n_embd_head_kda != 0) {
        // for Kimi KDA layers
        // Full recurrent state: head_dim * head_dim * n_head
        // h tensor shape for delta attention: [head_dim, head_dim, n_head]
        return n_embd_head_kda * n_embd_head_kda * tp_n_head_kda();  // 128 * 128 * 32 = 524288 (this rank's heads under TP)
    }

    if (n_embd_head_la != 0) {
        // for MiniMax-Text-01 linear attention layers
        // Full recurrent state: head_dim * head_dim * n_head
        // tensor shape for linear attention: [head_dim, head_dim, n_head]
        return n_embd_head_la * n_embd_head_la * n_head();  // 128 * 128 * 64 = 1048576
    }

    if (ssm_householder_count) {
        return ssm_d_state * ssm_d_state * tp_q4x_gdn_k_heads();
    }

    // corresponds to Mamba's ssm_states size (qwen4exp under TP: this rank's value heads)
    return ssm_d_state * tp_q4x_gdn_d_inner();
}

bool llama_hparams::is_recr(uint32_t il) const {
    const uint32_t pil = physical_layer(il);
    if (pil < n_layer_all) {
        return is_recr_impl[pil] || recurrent_layer_arr[pil];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

uint32_t llama_hparams::ple_conv_state() const {
    if (ple_n_heads == 0 || ple_conv_kernel == 0) {
        return 0;
    }

    // dilation equals the n-gram size, matching the reference module
    return (ple_conv_kernel - 1) * ple_ngram_size * dsv4_hc_mult * n_embd;
}

bool llama_hparams::is_ple(uint32_t il) const {
    if (il < n_layer_all) {
        return is_ple_impl[il];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

uint32_t llama_hparams::n_pos_per_embd() const {
    return (rope_type == LLAMA_ROPE_TYPE_MROPE || rope_type == LLAMA_ROPE_TYPE_IMROPE)
            ? GGML_MROPE_SECTIONS : 1;
}

bool llama_hparams::is_swa(uint32_t il) const {
    const uint32_t pil = physical_layer(il);
    if (pil < n_layer_all) {
        return is_swa_impl[pil];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

bool llama_hparams::is_mla() const {
    assert((n_embd_head_k_mla_impl == 0 && n_embd_head_v_mla_impl == 0) ||
           (n_embd_head_k_mla_impl != 0 && n_embd_head_v_mla_impl != 0));

    return n_embd_head_k_mla_impl != 0 && n_embd_head_v_mla_impl != 0;
}

bool llama_hparams::is_indexer_full(uint32_t il) const {
    if (il < n_layer()) {
        return is_indexer_full_impl[il];
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer: %u)\n", __func__, il, n_layer());
}

uint32_t llama_hparams::n_embd_head_k_mla() const {
    return is_mla() ? n_embd_head_k_mla_impl : n_embd_head_k();
}

uint32_t llama_hparams::n_embd_head_v_mla() const {
    return is_mla() ? n_embd_head_v_mla_impl : n_embd_head_v();
}

bool llama_hparams::has_kv(uint32_t il) const {
    return kv_source(il) == il;
}

uint32_t llama_hparams::kv_source(uint32_t il) const {
    if (il < n_layer_all) {
        return kv_source_impl[il];
    }
    if (il < n_layer_cache()) {
        return il;
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

bool llama_hparams::has_rope(uint32_t il) const {
    // the router layer stores adapter routing signal, not positional info,
    // so it must not be RoPE-shifted
    if (router_layer >= 0 && (int32_t) il == router_layer) {
        return false;
    }

    const uint32_t pil = physical_layer(il);
    if (pil < n_layer_all) {
        return rope_pattern[pil] != 0;
    }

    GGML_ABORT("%s: il (%u) out of bounds (n_layer_all: %u)\n", __func__, il, n_layer_all);
}

uint32_t llama_hparams::n_layer() const {
    return n_layer_all - n_layer_nextn;
}

bool llama_hparams::use_mrope() const {
    return rope_sections[0] > 0 && rope_sections[1] > 0;
}
